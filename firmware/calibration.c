#include "calibration.h"

#include <string.h>

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(
    sizeof(cal_config_t) + sizeof(cal_state_t) + sizeof(cal_reg_accum_t) + sizeof(cal_gravity_result_t) <= CAL_MAX_RAM_BUDGET_BYTES,
    "Calibration module RAM footprint exceeds 32 KB budget"
);
#endif

static int32_t clamp_q16(int64_t v, int32_t lo, int32_t hi) {
    if (v < (int64_t)lo) return lo;
    if (v > (int64_t)hi) return hi;
    return (int32_t)v;
}

static int32_t abs32(int32_t v) {
    return v < 0 ? -v : v;
}

static uint32_t isqrt64(uint64_t x) {
    if (x == 0) {
        return 0;
    }
    uint64_t res = 0;
    uint64_t bit = (uint64_t)1 << 62;
    while (bit > x) {
        bit >>= 2;
    }
    while (bit != 0) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (uint32_t)res;
}

static int32_t predict_bias_q16(const cal_state_t *s, int32_t temp_c_q16) {
    int64_t dt = (int64_t)temp_c_q16 - (int64_t)s->temp_ref_c_q16;
    return (int32_t)((int64_t)s->bias_0_q16 + (((int64_t)s->bias_temp_coeff_q16 * dt) >> 16));
}

static int32_t predict_scale_q16(const cal_state_t *s, int32_t temp_c_q16) {
    int64_t dt = (int64_t)temp_c_q16 - (int64_t)s->temp_ref_c_q16;
    int64_t sc = (int64_t)s->scale_0_q16 + (((int64_t)s->scale_temp_coeff_q16 * dt) >> 16);
    return clamp_q16(sc, 1 << 14, 4 << 16); /* [0.25, 4.0] */
}

uint32_t cal_ram_usage_bytes(void) {
    return (uint32_t)(
        sizeof(cal_config_t)
        + sizeof(cal_state_t)
        + sizeof(cal_reg_accum_t)
        + sizeof(cal_gravity_result_t)
    );
}

void cal_default_config(cal_config_t *cfg) {
    if (!cfg) return;
    cfg->temp_ref_c_q16      = 25 << 16;
    cfg->gravity_ref_g_q16   = 0;
    cfg->idle_max_ac_rms_q16 = (int32_t)(0.25 * 65536.0);
    cfg->gravity_tol_q16     = (int32_t)(0.05 * 65536.0);
    cfg->lr_bias_q16         = (int32_t)(0.35 * 65536.0);
    cfg->lr_scale_q16        = (int32_t)(0.25 * 65536.0);
    cfg->max_bias_step_q16   = (int32_t)(0.05 * 65536.0);
    cfg->max_scale_step_q16  = (int32_t)(0.03 * 65536.0);
    cfg->min_scale_q16       = (int32_t)(0.50 * 65536.0);
    cfg->max_scale_q16       = (int32_t)(2.00 * 65536.0);
    cfg->max_abs_bias_q16    = (int32_t)(2.00 * 65536.0);
}

void cal_init(cal_state_t *state, const cal_config_t *cfg) {
    if (!state) return;
    memset(state, 0, sizeof(*state));
    state->scale_0_q16 = 1 << 16;
    state->temp_ref_c_q16 = cfg ? cfg->temp_ref_c_q16 : (25 << 16);
}

void cal_reg_reset(cal_reg_accum_t *acc, int32_t temp_ref_c_q16) {
    if (!acc) return;
    memset(acc, 0, sizeof(*acc));
    acc->temp_ref_c_q16 = temp_ref_c_q16;
}

void cal_reg_add(
    cal_reg_accum_t *acc,
    int32_t temp_c_q16,
    int32_t obs_bias_q16,
    int32_t obs_scale_q16
) {
    if (!acc) return;
    int64_t x = (int64_t)temp_c_q16 - (int64_t)acc->temp_ref_c_q16;
    acc->count += 1;
    acc->sum_x_q16   += x;
    acc->sum_x2_q32  += x * x;
    acc->sum_yb_q16  += (int64_t)obs_bias_q16;
    acc->sum_xyb_q32 += x * (int64_t)obs_bias_q16;
    acc->sum_ys_q16  += (int64_t)obs_scale_q16;
    acc->sum_xys_q32 += x * (int64_t)obs_scale_q16;
}

int32_t cal_reg_solve(
    const cal_reg_accum_t *acc,
    const cal_config_t *cfg,
    cal_state_t *state
) {
    if (!acc || !cfg || !state || acc->count <= 0) {
        return -1;
    }
    int64_t n = (int64_t)acc->count;
    int64_t mean_yb = acc->sum_yb_q16 / n;
    int64_t mean_ys = acc->sum_ys_q16 / n;

    /* denom = n * sum(x^2) - (sum(x))^2 in Q32 */
    int64_t denom_q32 = n * acc->sum_x2_q32 - acc->sum_x_q16 * acc->sum_x_q16;

    int32_t b0 = (int32_t)mean_yb;
    int32_t alpha_b = 0;
    int32_t s0 = (int32_t)mean_ys;
    int32_t alpha_s = 0;

    if (acc->count >= 2 && denom_q32 > (1LL << 16)) {
        int64_t num_b_q32 = n * acc->sum_xyb_q32 - acc->sum_x_q16 * acc->sum_yb_q16;
        int64_t num_s_q32 = n * acc->sum_xys_q32 - acc->sum_x_q16 * acc->sum_ys_q16;

        /* Divide by (denom_q32 >> 16) to keep slope in Q16.16 */
        int64_t denom_q16 = denom_q32 >> 16;
        if (denom_q16 > 0) {
            alpha_b = (int32_t)(num_b_q32 / denom_q16);
            alpha_s = (int32_t)(num_s_q32 / denom_q16);
            int64_t mean_x_q16 = acc->sum_x_q16 / n;
            b0 = (int32_t)(mean_yb - (((int64_t)alpha_b * mean_x_q16) >> 16));
            s0 = (int32_t)(mean_ys - (((int64_t)alpha_s * mean_x_q16) >> 16));
        }
    }

    state->bias_0_q16 = clamp_q16(b0, -cfg->max_abs_bias_q16, cfg->max_abs_bias_q16);
    state->bias_temp_coeff_q16 = alpha_b;
    state->scale_0_q16 = clamp_q16(s0, cfg->min_scale_q16, cfg->max_scale_q16);
    state->scale_temp_coeff_q16 = alpha_s;
    state->temp_ref_c_q16 = acc->temp_ref_c_q16;
    state->updates_applied = 0;
    return 0;
}

void cal_apply_q16(
    const cal_state_t *state,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    int32_t *out_q16
) {
    if (!state || !raw_q16 || !out_q16 || n <= 0) return;
    int32_t b_q16 = predict_bias_q16(state, mean_temp_c_q16);
    int32_t s_q16 = predict_scale_q16(state, mean_temp_c_q16);

    for (int32_t i = 0; i < n; i++) {
        int64_t diff_q16 = (int64_t)raw_q16[i] - (int64_t)b_q16;
        out_q16[i] = (int32_t)((diff_q16 << 16) / (int64_t)s_q16);
    }
}

/* Compute calibrated DC mean and AC RMS in Q16.16 without allocating an array. */
static void compute_calibrated_stats(
    const cal_state_t *state,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    int32_t *out_dc_mean_q16,
    int32_t *out_ac_rms_q16
) {
    int32_t b_q16 = predict_bias_q16(state, mean_temp_c_q16);
    int32_t s_q16 = predict_scale_q16(state, mean_temp_c_q16);

    int64_t sum = 0;
    for (int32_t i = 0; i < n; i++) {
        int64_t diff_q16 = (int64_t)raw_q16[i] - (int64_t)b_q16;
        sum += (diff_q16 << 16) / (int64_t)s_q16;
    }
    int32_t dc_mean = (int32_t)(sum / n);

    uint64_t sum_sq_q32 = 0;
    for (int32_t i = 0; i < n; i++) {
        int64_t diff_q16 = (int64_t)raw_q16[i] - (int64_t)b_q16;
        int64_t cal_q16 = (diff_q16 << 16) / (int64_t)s_q16;
        int64_t ac_q16 = cal_q16 - (int64_t)dc_mean;
        sum_sq_q32 += (uint64_t)(ac_q16 * ac_q16);
    }
    uint32_t ac_rms = isqrt64(sum_sq_q32 / (uint64_t)n);

    *out_dc_mean_q16 = dc_mean;
    *out_ac_rms_q16 = (int32_t)ac_rms;
}

int32_t cal_idle_gravity_check(
    const cal_state_t *state,
    const cal_config_t *cfg,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    cal_gravity_result_t *res
) {
    if (!state || !cfg || !raw_q16 || !res || n <= 0) {
        return -1;
    }
    int32_t dc_mean_q16 = 0;
    int32_t ac_rms_q16 = 0;
    compute_calibrated_stats(state, raw_q16, mean_temp_c_q16, n, &dc_mean_q16, &ac_rms_q16);

    int32_t dc_error_q16 = dc_mean_q16 - cfg->gravity_ref_g_q16;
    int32_t is_idle = (ac_rms_q16 <= cfg->idle_max_ac_rms_q16) ? 1 : 0;
    int32_t gravity_ok = (is_idle && abs32(dc_error_q16) <= cfg->gravity_tol_q16) ? 1 : 0;

    res->is_idle = is_idle;
    res->gravity_ok = gravity_ok;
    res->ac_rms_q16 = ac_rms_q16;
    res->dc_mean_q16 = dc_mean_q16;
    res->dc_error_q16 = dc_error_q16;
    return 0;
}

int32_t cal_online_update(
    cal_state_t *state,
    const cal_config_t *cfg,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    int32_t ref_ac_rms_q16,
    cal_gravity_result_t *res
) {
    if (!state || !cfg || !raw_q16 || !res || n <= 0) {
        return -1;
    }
    cal_idle_gravity_check(state, cfg, raw_q16, mean_temp_c_q16, n, res);

    int32_t cur_scale_q16 = predict_scale_q16(state, mean_temp_c_q16);
    int32_t updated = 0;

    if (res->is_idle) {
        int64_t scaled_err_q16 = ((int64_t)res->dc_error_q16 * (int64_t)cur_scale_q16) >> 16;
        int64_t raw_step_b = ((int64_t)cfg->lr_bias_q16 * scaled_err_q16) >> 16;
        int32_t step_b = clamp_q16(raw_step_b, -cfg->max_bias_step_q16, cfg->max_bias_step_q16);
        state->bias_0_q16 = clamp_q16(
            (int64_t)state->bias_0_q16 + (int64_t)step_b,
            -cfg->max_abs_bias_q16,
            cfg->max_abs_bias_q16
        );
        updated = 1;
    }

    if (ref_ac_rms_q16 > 64) {
        /* ratio_q16 = (ac_rms_q16 << 16) / ref_ac_rms_q16 */
        int64_t ratio_q16 = ((int64_t)res->ac_rms_q16 << 16) / (int64_t)ref_ac_rms_q16;
        int64_t err_s_q16 = ((ratio_q16 - (1LL << 16)) * (int64_t)cur_scale_q16) >> 16;
        int64_t raw_step_s = ((int64_t)cfg->lr_scale_q16 * err_s_q16) >> 16;
        int32_t step_s = clamp_q16(raw_step_s, -cfg->max_scale_step_q16, cfg->max_scale_step_q16);
        state->scale_0_q16 = clamp_q16(
            (int64_t)state->scale_0_q16 + (int64_t)step_s,
            cfg->min_scale_q16,
            cfg->max_scale_q16
        );
        updated = 1;
    }

    if (updated) {
        state->updates_applied += 1;
    }
    return 0;
}
