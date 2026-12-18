#include "hal.h"

#include <string.h>

static int32_t g_hal_initialized = 0;

void hal_default_config(hal_config_t *cfg) {
    if (!cfg) return;
    cfg->fs_hz = HAL_DEFAULT_FS_HZ;
    cfg->bandwidth_hz = HAL_MIN_BANDWIDTH_HZ;
    cfg->full_scale_g = HAL_DEFAULT_FULL_SCALE_G;
    cfg->enable_mic = 0;
    cfg->enable_current = 0;
    cfg->reserved = 0;
}

int32_t hal_validate_bandwidth(const hal_config_t *cfg) {
    if (!cfg) return -1;
    if (cfg->bandwidth_hz < HAL_MIN_BANDWIDTH_HZ) {
        return -1;
    }
    /* Nyquist requirement: fs >= 2 * bandwidth */
    if (cfg->fs_hz < 2U * cfg->bandwidth_hz) {
        return -1;
    }
    if (cfg->full_scale_g == 0) {
        return -1;
    }
    return 0;
}

int32_t hal_init(const hal_config_t *cfg) {
    if (hal_validate_bandwidth(cfg) != 0) {
        g_hal_initialized = 0;
        return -1;
    }
    g_hal_initialized = 1;
    return 0;
}

int32_t hal_read_frame(
    const hal_config_t *cfg,
    const hal_frame_t *mock_input,
    hal_frame_t *out_frame
) {
    if (!g_hal_initialized || !cfg || !out_frame) {
        return -1;
    }
    if (mock_input) {
        memcpy(out_frame, mock_input, sizeof(*out_frame));
    } else {
        memset(out_frame, 0, sizeof(*out_frame));
    }
    if (!cfg->enable_mic) {
        out_frame->mic_q15 = 0;
    }
    if (!cfg->enable_current) {
        out_frame->current_amps_q16 = 0;
    }
    return 0;
}
