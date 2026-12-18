#include "self_health.h"

#include <string.h>

static uint32_t sh_isqrt64(uint64_t x) {
    if (x == 0) return 0;
    uint64_t res = 0;
    uint64_t bit = (uint64_t)1 << 62;
    while (bit > x) bit >>= 2;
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

void sh_default_config(sh_config_t *cfg) {
    if (!cfg) return;
    cfg->min_ptp_q15        = 4;
    cfg->sat_thresh_q15     = 32700;
    cfg->max_sat_pct_q16    = 2 << 16;
    cfg->max_diff_rms_q15   = 16384; /* 0.5 * full_scale */
    cfg->min_temp_c_q16     = -(40 << 16);
    cfg->max_temp_c_q16     = 150 << 16;
    cfg->active_current_q16 = 1 << 16; /* 1.0 A */
    cfg->min_active_ac_q15  = 16;
}

int32_t sh_check_q15(
    const sh_config_t *cfg,
    const int16_t *samples_q15,
    int32_t n_samples,
    int32_t temp_c_q16,
    int32_t current_amps_q16,
    uint8_t current_enabled,
    sh_result_t *out
) {
    if (!cfg || !samples_q15 || !out || n_samples <= 1) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    int32_t vmin = samples_q15[0];
    int32_t vmax = samples_q15[0];
    int32_t sat_cnt = 0;
    uint64_t diff_sq_sum = 0;

    for (int32_t i = 0; i < n_samples; i++) {
        int32_t v = (int32_t)samples_q15[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        int32_t av = v < 0 ? -v : v;
        if (av >= cfg->sat_thresh_q15) {
            sat_cnt++;
        }
        if (i > 0) {
            int64_t d = (int64_t)v - (int64_t)samples_q15[i - 1];
            diff_sq_sum += (uint64_t)(d * d);
        }
    }

    int32_t ptp = vmax - vmin;
    int32_t diff_rms = (int32_t)sh_isqrt64(diff_sq_sum / (uint64_t)(n_samples - 1));
    int32_t sat_pct_q16 = (int32_t)(((int64_t)sat_cnt * 100LL << 16) / (int64_t)n_samples);

    uint32_t flags = 0;
    if (ptp < cfg->min_ptp_q15) {
        flags |= SH_FLAG_STUCK;
    }
    if (sat_pct_q16 > cfg->max_sat_pct_q16) {
        flags |= SH_FLAG_SATURATED;
    }
    if (diff_rms > cfg->max_diff_rms_q15) {
        flags |= SH_FLAG_EXCESS_NOISE;
    }
    if (temp_c_q16 < cfg->min_temp_c_q16 || temp_c_q16 > cfg->max_temp_c_q16) {
        flags |= SH_FLAG_TEMP_RANGE;
    }
    if (current_enabled && current_amps_q16 >= cfg->active_current_q16 && ptp < cfg->min_active_ac_q15) {
        flags |= SH_FLAG_CROSS_SENSOR;
    }

    out->ptp_q15 = ptp;
    out->sat_count = sat_cnt;
    out->diff_rms_q15 = diff_rms;
    out->flags = flags;
    out->status = (flags != 0U) ? SH_SENSOR_FAULT : SH_OK;
    return 0;
}
