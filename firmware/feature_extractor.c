#include "feature_extractor.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static int32_t abs32(int32_t v) {
    return v < 0 ? -v : v;
}

static uint32_t bit_reverse(uint32_t x, int32_t log2_n) {
    uint32_t r = 0;
    for (int32_t i = 0; i < log2_n; i++) {
        r = (r << 1) | (x & 1U);
        x >>= 1;
    }
    return r;
}

void fe_init(fe_context_t *ctx, int32_t fs_hz, int32_t full_scale_g_q16) {
    if (!ctx) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->fs_hz = fs_hz;
    ctx->full_scale_g_q16 = full_scale_g_q16;

    for (int32_t k = 0; k < FE_N_FFT / 2; k++) {
        double angle = 2.0 * M_PI * (double)k / (double)FE_N_FFT;
        double c = cos(angle) * 32767.0;
        double s = sin(angle) * 32767.0;
        ctx->cos_q15[k] = (int16_t)(c >= 0.0 ? c + 0.5 : c - 0.5);
        ctx->sin_q15[k] = (int16_t)(s >= 0.0 ? s + 0.5 : s - 0.5);
    }

    for (int32_t n = 0; n < FE_N_FFT; n++) {
        double w = 0.5 * (1.0 - cos(2.0 * M_PI * (double)n / (double)FE_N_FFT)) * 32767.0;
        ctx->hann_q15[n] = (int16_t)(w + 0.5);
    }
}

/* Fixed-point radix-2 DIT FFT on ctx->fft_re / ctx->fft_im (Q21 input, >>1 per stage). */
static void fft_fixed_q21(fe_context_t *ctx) {
    for (uint32_t i = 0; i < FE_N_FFT; i++) {
        uint32_t j = bit_reverse(i, FE_LOG2_N_FFT);
        if (i < j) {
            int32_t tr = ctx->fft_re[i];
            int32_t ti = ctx->fft_im[i];
            ctx->fft_re[i] = ctx->fft_re[j];
            ctx->fft_im[i] = ctx->fft_im[j];
            ctx->fft_re[j] = tr;
            ctx->fft_im[j] = ti;
        }
    }

    for (int32_t stage = 1; stage <= FE_LOG2_N_FFT; stage++) {
        int32_t m = 1 << stage;
        int32_t half_m = m >> 1;
        int32_t step = FE_N_FFT >> stage;

        for (int32_t k = 0; k < FE_N_FFT; k += m) {
            for (int32_t j = 0; j < half_m; j++) {
                int32_t tw_idx = j * step;
                int32_t wr = (int32_t)ctx->cos_q15[tw_idx];
                int32_t wi = -(int32_t)ctx->sin_q15[tw_idx]; /* exp(-j*2*pi*k/N) */

                int32_t idx1 = k + j;
                int32_t idx2 = idx1 + half_m;

                int32_t xr = ctx->fft_re[idx2];
                int32_t xi = ctx->fft_im[idx2];

                int32_t tr = (int32_t)(((int64_t)wr * xr - (int64_t)wi * xi) >> 15);
                int32_t ti = (int32_t)(((int64_t)wr * xi + (int64_t)wi * xr) >> 15);

                int32_t ur = ctx->fft_re[idx1];
                int32_t ui = ctx->fft_im[idx1];

                ctx->fft_re[idx1] = (ur + tr) >> 1;
                ctx->fft_im[idx1] = (ui + ti) >> 1;
                ctx->fft_re[idx2] = (ur - tr) >> 1;
                ctx->fft_im[idx2] = (ui - ti) >> 1;
            }
        }
    }
}

/* Compute Hann-windowed single-sided power spectrum in Q30 (normalized units: full_scale = 1.0). */
static void compute_power_q30(fe_context_t *ctx, const int16_t *x_q15, int32_t n) {
    memset(ctx->fft_re, 0, sizeof(ctx->fft_re));
    memset(ctx->fft_im, 0, sizeof(ctx->fft_im));

    for (int32_t i = 0; i < n; i++) {
        int32_t w;
        if (n == FE_N_FFT) {
            w = (int32_t)ctx->hann_q15[i];
        } else {
            int32_t idx = (int32_t)(((int64_t)i * FE_N_FFT) / n);
            if (idx >= FE_N_FFT) {
                idx = FE_N_FFT - 1;
            }
            w = (int32_t)ctx->hann_q15[idx];
        }
        /* x_q15 * w_q15 = Q30 -> >> 9 gives Q21 */
        ctx->fft_re[i] = ((int32_t)x_q15[i] * w) >> 9;
    }

    fft_fixed_q21(ctx);

    /* X_q21[k] = (1 / N_FFT) * sum(xw_q21).
     * Desired single-sided power = 2 * |X|^2 / (0.5 * n)^2 = 8 * (|X| / n)^2.
     * Since X_q21 is scaled by 1/N_FFT, (|X_q21|^2 >> 12) is in Q30 for n == N_FFT. */
    for (int32_t k = 0; k <= FE_N_FFT / 2; k++) {
        int64_t re = (int64_t)ctx->fft_re[k];
        int64_t im = (int64_t)ctx->fft_im[k];
        uint64_t mag2_q42 = (uint64_t)(re * re + im * im);
        /* Multiply by 4 for 1 / 0.5^2 (Hann coherent gain), >> 12 -> Q30 */
        uint64_t p_q30 = (mag2_q42 << 2) >> 12;
        if (k > 0 && k < FE_N_FFT / 2) {
            p_q30 <<= 1; /* Single-sided factor of 2 */
        }
        if (n < FE_N_FFT) {
            p_q30 = (p_q30 * (uint64_t)FE_N_FFT / (uint64_t)n) * (uint64_t)FE_N_FFT / (uint64_t)n;
        }
        ctx->mag2_buf[k] = p_q30 > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (uint32_t)p_q30;
    }
}

int32_t fe_extract_q15(
    fe_context_t *ctx,
    const int16_t *samples_q15,
    int32_t n_samples,
    fe_features_t *out
) {
    if (!ctx || !samples_q15 || !out || n_samples <= 0) {
        return -1;
    }
    int32_t n = n_samples > FE_N_FFT ? FE_N_FFT : n_samples;
    memset(out, 0, sizeof(*out));

    /* 1. Mean, RMS, Peak, Crest Factor */
    int64_t sum = 0;
    uint64_t sum_sq = 0;
    int32_t peak_q15 = 0;

    for (int32_t i = 0; i < n; i++) {
        int32_t v = (int32_t)samples_q15[i];
        sum += v;
        sum_sq += (uint64_t)((int64_t)v * v);
        int32_t av = abs32(v);
        if (av > peak_q15) {
            peak_q15 = av;
        }
    }

    int32_t mean_q15 = (int32_t)(sum / n);
    uint64_t mean_sq_q30 = sum_sq / (uint64_t)n;
    uint32_t rms_q15 = isqrt64(mean_sq_q30);

    out->rms_q16 = (int32_t)(((int64_t)rms_q15 * ctx->full_scale_g_q16) >> 15);
    if (rms_q15 > 0) {
        out->crest_factor_q16 = (int32_t)(((int64_t)peak_q15 << 16) / (int64_t)rms_q15);
    }

    /* 2. Centered signal & scale-invariant Kurtosis */
    int32_t max_dev = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t c = (int32_t)samples_q15[i] - mean_q15;
        if (c > 32767) c = 32767;
        if (c < -32768) c = -32768;
        ctx->work_q15[i] = (int16_t)c;
        int32_t ac = abs32(c);
        if (ac > max_dev) {
            max_dev = ac;
        }
    }

    if (max_dev > 0) {
        /* Shift centered values up so max_dev sits in [8192, 16383] for full precision */
        int32_t shift = 0;
        while ((max_dev << shift) < 8192 && shift < 14) {
            shift++;
        }
        uint64_t m2_acc = 0;
        uint64_t m4_acc = 0;
        for (int32_t i = 0; i < n; i++) {
            int64_t d = (int64_t)ctx->work_q15[i] << shift;
            uint64_t d2 = (uint64_t)(d * d);         /* <= 2^28 */
            uint64_t d2_s = d2 >> 10;                /* <= 2^18 */
            uint64_t d4 = d2_s * d2_s;               /* <= 2^36 */
            m2_acc += d2;
            m4_acc += d4;
        }
        uint64_t m2 = m2_acc / (uint64_t)n;          /* Q(2*shift) */
        uint64_t m4 = m4_acc / (uint64_t)n;          /* Q(4*shift - 20) */
        uint64_t m2_sq = (m2 >> 10) * (m2 >> 10);    /* Q(4*shift - 20) */
        if (m2_sq > 0) {
            out->kurtosis_q16 = (int32_t)((m4 << 16) / m2_sq);
        }
    }

    /* 3. Spectral Band Energies */
    compute_power_q30(ctx, ctx->work_q15, n);

    static const int32_t band_lo_hz[FE_NUM_BANDS] = {5, 200, 1000, 3500};
    static const int32_t band_hi_hz[FE_NUM_BANDS] = {200, 1000, 3500, 5000};
    /* full_scale^2 in Q0 (e.g. 8^2 = 64) */
    int64_t fs_g = (int64_t)(ctx->full_scale_g_q16 >> 16);
    int64_t fs_g_sq = fs_g * fs_g;

    for (int32_t b = 0; b < FE_NUM_BANDS; b++) {
        int32_t k_lo = (int32_t)(((int64_t)band_lo_hz[b] * FE_N_FFT + ctx->fs_hz - 1) / ctx->fs_hz);
        int32_t k_hi = (int32_t)(((int64_t)band_hi_hz[b] * FE_N_FFT) / ctx->fs_hz);
        if (k_lo < 1) k_lo = 1;
        if (k_hi > FE_N_FFT / 2) k_hi = FE_N_FFT / 2;

        uint64_t band_q30 = 0;
        for (int32_t k = k_lo; k <= k_hi; k++) {
            band_q30 += (uint64_t)ctx->mag2_buf[k];
        }
        /* Parseval 0.5 factor (>> 1), scale by fs_g^2, convert Q30 -> Q24 (>> 6) */
        uint64_t energy_q24 = ((band_q30 >> 1) * (uint64_t)fs_g_sq) >> 6;
        out->band_energies_q24[b] = energy_q24 > 0x7FFFFFFFULL ? 0x7FFFFFFF : (int32_t)energy_q24;
    }

    /* 4. Envelope Spectrum Peaks (full-wave rectified zero-mean -> DC removed -> FFT) */
    int64_t rect_sum = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t r = abs32((int32_t)ctx->work_q15[i]);
        ctx->work_q15[i] = (int16_t)(r > 32767 ? 32767 : r);
        rect_sum += r;
    }
    int32_t rect_mean = (int32_t)(rect_sum / n);
    for (int32_t i = 0; i < n; i++) {
        int32_t rz = (int32_t)ctx->work_q15[i] - rect_mean;
        if (rz > 32767) rz = 32767;
        if (rz < -32768) rz = -32768;
        ctx->work_q15[i] = (int16_t)rz;
    }

    compute_power_q30(ctx, ctx->work_q15, n);

    int32_t k_env_lo = (int32_t)(((int64_t)5 * FE_N_FFT + ctx->fs_hz - 1) / ctx->fs_hz);
    int32_t k_env_hi = (int32_t)(((int64_t)300 * FE_N_FFT) / ctx->fs_hz);
    if (k_env_lo < 1) k_env_lo = 1;
    if (k_env_hi > FE_N_FFT / 2) k_env_hi = FE_N_FFT / 2;

    uint32_t top_p[FE_NUM_PEAKS] = {0, 0, 0};
    int32_t top_k[FE_NUM_PEAKS] = {0, 0, 0};

    for (int32_t k = k_env_lo; k <= k_env_hi; k++) {
        uint32_t cur = ctx->mag2_buf[k];
        uint32_t left = (k > k_env_lo) ? ctx->mag2_buf[k - 1] : 0;
        uint32_t right = (k < k_env_hi) ? ctx->mag2_buf[k + 1] : 0;
        if (cur >= left && cur >= right && cur > 0) {
            for (int32_t p = 0; p < FE_NUM_PEAKS; p++) {
                if (cur > top_p[p]) {
                    for (int32_t s = FE_NUM_PEAKS - 1; s > p; s--) {
                        top_p[s] = top_p[s - 1];
                        top_k[s] = top_k[s - 1];
                    }
                    top_p[p] = cur;
                    top_k[p] = k;
                    break;
                }
            }
        }
    }

    for (int32_t p = 0; p < FE_NUM_PEAKS; p++) {
        /* sqrt(power_q30) -> mag_q15, then * full_scale_g_q16 -> Q31, >> 7 -> Q24 */
        uint32_t mag_q15 = isqrt64((uint64_t)top_p[p]);
        int64_t mag_g_q24 = ((int64_t)mag_q15 * (int64_t)ctx->full_scale_g_q16) >> 7;
        out->env_peak_mags_q24[p] = (int32_t)mag_g_q24;
        out->env_peak_freqs_q16[p] = (int32_t)((((int64_t)top_k[p] * (int64_t)ctx->fs_hz) << 16) / FE_N_FFT);
    }

    return 0;
}
