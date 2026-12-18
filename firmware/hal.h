#ifndef HAL_H
#define HAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define HAL_API __declspec(dllexport)
#else
#define HAL_API
#endif

#define HAL_MIN_BANDWIDTH_HZ    6000U
#define HAL_DEFAULT_FS_HZ       16000U
#define HAL_DEFAULT_FULL_SCALE_G 8U

typedef struct {
    uint32_t fs_hz;             /* Sampling rate (>= 12800 Hz for >= 6 kHz BW) */
    uint32_t bandwidth_hz;      /* Analog/digital anti-alias bandwidth (>= 6000 Hz) */
    uint8_t full_scale_g;       /* Accelerometer range in g */
    uint8_t enable_mic;         /* Optional acoustic microphone channel */
    uint8_t enable_current;     /* Optional motor phase current channel */
    uint8_t reserved;
} hal_config_t;

typedef struct {
    int16_t accel_q15[3];       /* 3-axis vibration (X, Y, Z) in Q15 */
    int32_t temp_c_q16;         /* Housing temperature in degC (Q16.16) */
    int16_t mic_q15;            /* Optional microphone sample in Q15 (0 if disabled) */
    int32_t current_amps_q16;   /* Optional motor current in A, Q16.16 (0 if disabled) */
    uint32_t timestamp_us;      /* Microsecond hardware timestamp */
} hal_frame_t;

HAL_API void hal_default_config(hal_config_t *cfg);
HAL_API int32_t hal_init(const hal_config_t *cfg);
HAL_API int32_t hal_validate_bandwidth(const hal_config_t *cfg);
HAL_API int32_t hal_read_frame(
    const hal_config_t *cfg,
    const hal_frame_t *mock_input,
    hal_frame_t *out_frame
);

#ifdef __cplusplus
}
#endif

#endif /* HAL_H */
