#define _POSIX_C_SOURCE 199309L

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
    return acc;
}

static void transpose_contig(const float *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            dst[i * n + j] = src[j * n + i];
        }
    }
}

static void slice_contig(const float *src, float *dst, size_t n) {
    const size_t rows = n / 2;
    for (size_t r = 0; r < rows; r++) {
        memcpy(dst + r * n, src + (r * 2) * n, n * sizeof(float));
    }
}

static void bcast_contig(const float *col, float *dst, size_t n) {
    for (size_t r = 0; r < n; r++) {
        float v = col[r];
        float *row = dst + r * n;
        for (size_t c = 0; c < n; c++) {
            row[c] = v;
        }
    }
}

int main(void) {
    const size_t n = 512;
    const size_t total = n * n;
    const size_t samples_n = 21;
    const size_t inner_tr = 15;
    const size_t inner_sl = 40;
    const size_t inner_bc = 40;

    float *mat = (float *)malloc(total * sizeof(float));
    float *col = (float *)malloc(n * sizeof(float));
    float *out = (float *)malloc(total * sizeof(float));
    if (!mat || !col || !out) {
        return 1;
    }

    for (size_t i = 0; i < total; i++) {
        mat[i] = (float)((int)((i * 31 + 7) % 1024) - 512) * 0.001f;
    }
    for (size_t i = 0; i < n; i++) {
        col[i] = (float)((int)((i * 13 + 3) % 256) - 128) * 0.01f;
    }

    uint64_t ts[21];

    /* 1. transpose_contig_512 */
    transpose_contig(mat, out, n);
    double chk_tr = checksum_slice(out, total);
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner_tr; r++) {
            transpose_contig(mat, out, n);
            g_sink = out[0] + out[total - 1];
        }
        ts[s] = now_ns() - t0;
    }
    double med_tr_us = (double)median_ns(ts, samples_n) / ((double)inner_tr * 1000.0);

    /* 2. slice_contig_512 */
    slice_contig(mat, out, n);
    double chk_sl = checksum_slice(out, total / 2);
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner_sl; r++) {
            slice_contig(mat, out, n);
            g_sink = out[0] + out[(total / 2) - 1];
        }
        ts[s] = now_ns() - t0;
    }
    double med_sl_us = (double)median_ns(ts, samples_n) / ((double)inner_sl * 1000.0);

    /* 3. bcast_contig_512 */
    bcast_contig(col, out, n);
    double chk_bc = checksum_slice(out, total);
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner_bc; r++) {
            bcast_contig(col, out, n);
            g_sink = out[0] + out[total - 1];
        }
        ts[s] = now_ns() - t0;
    }
    double med_bc_us = (double)median_ns(ts, samples_n) / ((double)inner_bc * 1000.0);

    free(mat);
    free(col);
    free(out);

    printf("{\"op\":\"transpose_contig_512\",\"median_us\":%.6f,\"checksum\":%.17g}\n", med_tr_us, chk_tr);
    printf("{\"op\":\"slice_contig_512\",\"median_us\":%.6f,\"checksum\":%.17g}\n", med_sl_us, chk_sl);
    printf("{\"op\":\"bcast_contig_512\",\"median_us\":%.6f,\"checksum\":%.17g}\n", med_bc_us, chk_bc);
    return 0;
}
