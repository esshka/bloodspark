#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile float g_sink = 0.0f;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t median_ns(uint64_t *samples, size_t n) {
    qsort(samples, n, sizeof(uint64_t), cmp_u64);
    return samples[n / 2];
}

static double checksum_slice(const float *s, size_t len) {
    double acc = 0.0;
    for (size_t i = 0; i < len; i++) {
        acc += (double)s[i] * (double)((i % 17) + 1);
    }
    return acc / (double)len;
}

__attribute__((noinline))
static void add_contig(const float * restrict a, const float * restrict b, float * restrict out, size_t len) {
    for (size_t i = 0; i < len; i++) {
        out[i] = a[i] + b[i];
    }
}

__attribute__((noinline))
static void add_bias_rows(const float * restrict a, const float * restrict bias, float * restrict out, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const float * restrict a_row = a + r * cols;
        float * restrict o_row = out + r * cols;
        for (size_t c = 0; c < cols; c++) {
            o_row[c] = a_row[c] + bias[c];
        }
    }
}

__attribute__((noinline))
static void exp_contig(const float * restrict a, float * restrict out, size_t len) {
    for (size_t i = 0; i < len; i++) {
        out[i] = expf(a[i]);
    }
}

__attribute__((noinline))
static void sum_axis0(const float * restrict a, float * restrict out, size_t rows, size_t cols) {
    memset(out, 0, cols * sizeof(float));
    for (size_t r = 0; r < rows; r++) {
        const float * restrict a_row = a + r * cols;
        for (size_t c = 0; c < cols; c++) {
            out[c] += a_row[c];
        }
    }
}

__attribute__((noinline))
static void relu_contig(const float * restrict a, float * restrict out, size_t len) {
    for (size_t i = 0; i < len; i++) {
        float v = a[i];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

__attribute__((noinline))
static void softmax_rows(const float * restrict a, float * restrict out, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const float * restrict a_row = a + r * cols;
        float * restrict o_row = out + r * cols;

        float max_v = a_row[0];
        for (size_t c = 1; c < cols; c++) {
            if (a_row[c] > max_v) {
                max_v = a_row[c];
            }
        }

        float sum = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            float e = expf(a_row[c] - max_v);
            o_row[c] = e;
            sum += e;
        }

        float inv_sum = 1.0f / sum;
        for (size_t c = 0; c < cols; c++) {
            o_row[c] *= inv_sum;
        }
    }
}

__attribute__((noinline))
static void matmul_blocked(const float * restrict a, const float * restrict b, float * restrict out, size_t n) {
    const size_t BLOCK = 32;
    memset(out, 0, n * n * sizeof(float));

    for (size_t ii = 0; ii < n; ii += BLOCK) {
        size_t i_end = ii + BLOCK < n ? ii + BLOCK : n;
        for (size_t kk = 0; kk < n; kk += BLOCK) {
            size_t k_end = kk + BLOCK < n ? kk + BLOCK : n;
            for (size_t jj = 0; jj < n; jj += BLOCK) {
                size_t j_end = jj + BLOCK < n ? jj + BLOCK : n;
                for (size_t i = ii; i < i_end; i++) {
                    const float * restrict a_row = a + i * n;
                    float * restrict c_row = out + i * n;
                    for (size_t k = kk; k < k_end; k++) {
                        float aik = a_row[k];
                        const float * restrict b_row = b + k * n;
                        for (size_t j = jj; j < j_end; j++) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

static void print_result(const char *op, const char *shape, const char *regime, double median_us, double checksum) {
    printf("{\"op\":\"%s\",\"shape\":\"%s\",\"regime\":\"%s\",\"median_us\":%.6f,\"checksum\":%.17g}\n",
           op, shape, regime, median_us, checksum);
}

int main(void) {
    const size_t n512 = 512;
    const size_t len512 = n512 * n512;
    const size_t n64 = 64;
    const size_t len64 = n64 * n64;
    const size_t n256 = 256;
    const size_t len256 = n256 * n256;

    float *a512 = (float *)malloc(len512 * sizeof(float));
    float *b512 = (float *)malloc(len512 * sizeof(float));
    float *bias512 = (float *)malloc(n512 * sizeof(float));
    float *a64 = (float *)malloc(len64 * sizeof(float));
    float *b64 = (float *)malloc(len64 * sizeof(float));
    float *a256 = (float *)malloc(len256 * sizeof(float));
    float *b256 = (float *)malloc(len256 * sizeof(float));

    float *out512 = (float *)malloc(len512 * sizeof(float));
    float *out512_vec = (float *)malloc(n512 * sizeof(float));
    float *out64 = (float *)malloc(len64 * sizeof(float));
    float *out256 = (float *)malloc(len256 * sizeof(float));

    if (!a512 || !b512 || !bias512 || !a64 || !b64 || !a256 || !b256 ||
        !out512 || !out512_vec || !out64 || !out256) {
        free(a512);
        free(b512);
        free(bias512);
        free(a64);
        free(b64);
        free(a256);
        free(b256);
        free(out512);
        free(out512_vec);
        free(out64);
        free(out256);
        return 1;
    }

    for (size_t i = 0; i < len512; i++) {
        a512[i] = ((float)((i * 31 + 7) % 1024) - 512.0f) * 0.001f;
        b512[i] = ((float)((i * 17 + 11) % 1024) - 512.0f) * 0.001f;
    }
    for (size_t i = 0; i < n512; i++) {
        bias512[i] = ((float)((i * 13 + 3) % 256) - 128.0f) * 0.01f;
    }
    for (size_t i = 0; i < len64; i++) {
        a64[i] = ((float)((i * 31 + 7) % 1024) - 512.0f) * 0.002f;
        b64[i] = ((float)((i * 17 + 11) % 1024) - 512.0f) * 0.002f;
    }
    for (size_t i = 0; i < len256; i++) {
        a256[i] = ((float)((i * 31 + 7) % 1024) - 512.0f) * 0.001f;
        b256[i] = ((float)((i * 17 + 11) % 1024) - 512.0f) * 0.001f;
    }

    uint64_t ts[21];

    /* 1. add_contig_262k */
    {
        const size_t samples_n = 21;
        const size_t inner = 40;
        add_contig(a512, b512, out512, len512);
        double chk = checksum_slice(out512, len512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                add_contig(a512, b512, out512, len512);
                g_sink = out512[0] + out512[len512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("add_contig_262k", "512x512 f32", "memory/elemwise", med_us, chk);
    }

    /* 2. add_bias_512 */
    {
        const size_t samples_n = 21;
        const size_t inner = 40;
        add_bias_rows(a512, bias512, out512, n512, n512);
        double chk = checksum_slice(out512, len512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                add_bias_rows(a512, bias512, out512, n512, n512);
                g_sink = out512[0] + out512[len512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("add_bias_512", "512x512 + 512 f32", "memory/broadcast", med_us, chk);
    }

    /* 3. exp_262k */
    {
        const size_t samples_n = 21;
        const size_t inner = 10;
        exp_contig(a512, out512, len512);
        double chk = checksum_slice(out512, len512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                exp_contig(a512, out512, len512);
                g_sink = out512[0] + out512[len512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("exp_262k", "512x512 f32", "compute/transcendental", med_us, chk);
    }

    /* 4. sum_axis0_512 */
    {
        const size_t samples_n = 21;
        const size_t inner = 40;
        sum_axis0(a512, out512_vec, n512, n512);
        double chk = checksum_slice(out512_vec, n512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                sum_axis0(a512, out512_vec, n512, n512);
                g_sink = out512_vec[0] + out512_vec[n512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("sum_axis0_512", "512x512 -> 512 f32", "memory/reduce-col", med_us, chk);
    }

    /* 5. relu_262k */
    {
        const size_t samples_n = 21;
        const size_t inner = 40;
        relu_contig(a512, out512, len512);
        double chk = checksum_slice(out512, len512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                relu_contig(a512, out512, len512);
                g_sink = out512[0] + out512[len512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("relu_262k", "512x512 f32", "memory/activation", med_us, chk);
    }

    /* 6. softmax_512 */
    {
        const size_t samples_n = 21;
        const size_t inner = 8;
        softmax_rows(a512, out512, n512, n512);
        double chk = checksum_slice(out512, len512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                softmax_rows(a512, out512, n512, n512);
                g_sink = out512[0] + out512[len512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("softmax_512", "512x512 f32", "compute/softmax", med_us, chk);
    }

    /* 7. matmul_64 */
    {
        const size_t samples_n = 21;
        const size_t inner = 40;
        matmul_blocked(a64, b64, out64, n64);
        double chk = checksum_slice(out64, len64);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                matmul_blocked(a64, b64, out64, n64);
                g_sink = out64[0] + out64[len64 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("matmul_64", "64x64 f32", "compute/gemm-L1", med_us, chk);
    }

    /* 8. matmul_256 */
    {
        const size_t samples_n = 15;
        const size_t inner = 5;
        matmul_blocked(a256, b256, out256, n256);
        double chk = checksum_slice(out256, len256);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                matmul_blocked(a256, b256, out256, n256);
                g_sink = out256[0] + out256[len256 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("matmul_256", "256x256 f32", "compute/gemm-L2", med_us, chk);
    }

    /* 9. matmul_512 */
    {
        const size_t samples_n = 9;
        const size_t inner = 2;
        matmul_blocked(a512, b512, out512, n512);
        double chk = checksum_slice(out512, len512);
        for (size_t s = 0; s < samples_n; s++) {
            uint64_t t0 = now_ns();
            for (size_t r = 0; r < inner; r++) {
                matmul_blocked(a512, b512, out512, n512);
                g_sink = out512[0] + out512[len512 - 1];
            }
            ts[s] = now_ns() - t0;
        }
        double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
        print_result("matmul_512", "512x512 f32", "compute/gemm-L3", med_us, chk);
    }

    free(a512);
    free(b512);
    free(bias512);
    free(a64);
    free(b64);
    free(a256);
    free(b256);
    free(out512);
    free(out512_vec);
    free(out64);
    free(out256);
    return 0;
}
