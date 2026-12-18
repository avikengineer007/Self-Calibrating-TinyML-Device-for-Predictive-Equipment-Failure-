#ifndef CALIBRATION_H
#define CALIBRATION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define CAL_API __declspec(dllexport)
#else
#define CAL_API
#endif

#define CAL_MAX_RAM_BUDGET_BYTES 32768U

typedef struct {
    int32_t temp_ref_c_q16;
    int32_t gravity_ref_g_q16;
    int32_t idle_max_ac_rms_q16;
    int32_t gravity_tol_q16;
    int32_t lr_bias_q16;
    int32_t lr_scale_q16;
    int32_t max_bias_step_q16;
    int32_t max_scale_step_q16;
    int32_t min_scale_q16;
    int32_t max_scale_q16;
    int32_t max_abs_bias_q16;
} cal_config_t;

typedef struct {
    int32_t bias_0_q16;
    int32_t bias_temp_coeff_q16;
    int32_t scale_0_q16;
    int32_t scale_temp_coeff_q16;
    int32_t temp_ref_c_q16;
    int32_t updates_applied;
} cal_state_t;

typedef struct {
    int32_t count;
    int32_t temp_ref_c_q16;
    int64_t sum_x_q16;
    int64_t sum_x2_q32;
    int64_t sum_yb_q16;
    int64_t sum_xyb_q32;
    int64_t sum_ys_q16;
    int64_t sum_xys_q32;
} cal_reg_accum_t;

typedef struct {
    int32_t is_idle;
    int32_t gravity_ok;
    int32_t ac_rms_q16;
    int32_t dc_mean_q16;
    int32_t dc_error_q16;
} cal_gravity_result_t;

CAL_API uint32_t cal_ram_usage_bytes(void);
CAL_API void cal_default_config(cal_config_t *cfg);
CAL_API void cal_init(cal_state_t *state, const cal_config_t *cfg);

CAL_API void cal_reg_reset(cal_reg_accum_t *acc, int32_t temp_ref_c_q16);
CAL_API void cal_reg_add(
    cal_reg_accum_t *acc,
    int32_t temp_c_q16,
    int32_t obs_bias_q16,
    int32_t obs_scale_q16
);
CAL_API int32_t cal_reg_solve(
    const cal_reg_accum_t *acc,
    const cal_config_t *cfg,
    cal_state_t *state
);

CAL_API void cal_apply_q16(
    const cal_state_t *state,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    int32_t *out_q16
);

CAL_API int32_t cal_idle_gravity_check(
    const cal_state_t *state,
    const cal_config_t *cfg,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    cal_gravity_result_t *res
);

CAL_API int32_t cal_online_update(
    cal_state_t *state,
    const cal_config_t *cfg,
    const int32_t *raw_q16,
    int32_t mean_temp_c_q16,
    int32_t n,
    int32_t ref_ac_rms_q16,
    cal_gravity_result_t *res
);

#ifdef __cplusplus
}
#endif

#endif /* CALIBRATION_H */
