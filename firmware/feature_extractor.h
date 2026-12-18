#ifndef FEATURE_EXTRACTOR_H
#define FEATURE_EXTRACTOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define FE_API __declspec(dllexport)
#else
#define FE_API
#endif

#define FE_N_FFT      4096
#define FE_LOG2_N_FFT 12
#define FE_NUM_BANDS  4
#define FE_NUM_PEAKS  3

typedef struct {
    int32_t fs_hz;
    int32_t full_scale_g_q16;
    int16_t cos_q15[FE_N_FFT / 2];
    int16_t sin_q15[FE_N_FFT / 2];
    int16_t hann_q15[FE_N_FFT];
    int32_t fft_re[FE_N_FFT];
    int32_t fft_im[FE_N_FFT];
    uint32_t mag2_buf[FE_N_FFT / 2 + 1];
    int16_t work_q15[FE_N_FFT];
} fe_context_t;

typedef struct {
    int32_t rms_q16;                        /* RMS in g (Q16.16) */
    int32_t kurtosis_q16;                   /* Pearson kurtosis (Q16.16) */
    int32_t crest_factor_q16;               /* Crest factor (Q16.16) */
    int32_t band_energies_q24[FE_NUM_BANDS]; /* Band energies in g^2 (Q8.24) */
    int32_t env_peak_mags_q24[FE_NUM_PEAKS]; /* Top envelope magnitudes in g (Q8.24) */
    int32_t env_peak_freqs_q16[FE_NUM_PEAKS];/* Top envelope frequencies in Hz (Q16.16) */
} fe_features_t;

/**
 * Initialize twiddle and Hann window lookup tables once at boot.
 * @param ctx              Pointer to feature extractor context.
 * @param fs_hz            Sampling frequency in Hz (e.g. 10000).
 * @param full_scale_g_q16 Full-scale accelerometer range in g, Q16.16 (e.g. 8 << 16).
 */
FE_API void fe_init(fe_context_t *ctx, int32_t fs_hz, int32_t full_scale_g_q16);

/**
 * Extract vibration features using pure fixed-point integer arithmetic.
 * @param ctx         Initialized context.
 * @param samples_q15 Input vibration window in Q15 (scaled by full_scale_g).
 * @param n_samples   Number of samples (1 .. FE_N_FFT).
 * @param out         Output fixed-point feature struct.
 * @return 0 on success, -1 on invalid arguments.
 */
FE_API int32_t fe_extract_q15(
    fe_context_t *ctx,
    const int16_t *samples_q15,
    int32_t n_samples,
    fe_features_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* FEATURE_EXTRACTOR_H */
