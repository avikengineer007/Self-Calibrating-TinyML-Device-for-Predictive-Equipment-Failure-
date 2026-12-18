#ifndef SELF_HEALTH_H
#define SELF_HEALTH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define SH_API __declspec(dllexport)
#else
#define SH_API
#endif

typedef enum {
    SH_OK = 0,
    SH_SENSOR_FAULT = 1
} sh_status_t;

#define SH_FLAG_STUCK              (1U << 0)
#define SH_FLAG_SATURATED          (1U << 1)
#define SH_FLAG_EXCESS_NOISE       (1U << 2)
#define SH_FLAG_TEMP_RANGE         (1U << 3)
#define SH_FLAG_CROSS_SENSOR       (1U << 4)

typedef struct {
    int32_t min_ptp_q15;          /* Minimum peak-to-peak Q15 to not be stuck (e.g. 4) */
    int32_t sat_thresh_q15;       /* Saturation threshold in Q15 (e.g. 32700) */
    int32_t max_sat_pct_q16;      /* Max saturated sample % in Q16.16 (e.g. 2.0 << 16) */
    int32_t max_diff_rms_q15;     /* Max 1st-difference RMS in Q15 (noise floor limit) */
    int32_t min_temp_c_q16;       /* -40 degC */
    int32_t max_temp_c_q16;       /* 150 degC */
    int32_t active_current_q16;   /* Motor current threshold indicating running load */
    int32_t min_active_ac_q15;    /* Minimum accel AC ptp expected when current > active */
} sh_config_t;

typedef struct {
    sh_status_t status;
    uint32_t flags;
    int32_t ptp_q15;
    int32_t sat_count;
    int32_t diff_rms_q15;
} sh_result_t;

SH_API void sh_default_config(sh_config_t *cfg);
SH_API int32_t sh_check_q15(
    const sh_config_t *cfg,
    const int16_t *samples_q15,
    int32_t n_samples,
    int32_t temp_c_q16,
    int32_t current_amps_q16,
    uint8_t current_enabled,
    sh_result_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* SELF_HEALTH_H */
