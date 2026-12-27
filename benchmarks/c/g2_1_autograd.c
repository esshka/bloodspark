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
    return acc / (double)len;
}

static void fill_f32(float *dst, size_t n, size_t mul, size_t add, size_t mod, float shift, float scale) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = ((float)((i * mul + add) % mod) - shift) * scale;
    }
}

/* C[M, N] = A[M, K] @ B[K, N] + bias[N] (ikj loop order) */
static void gemm_nn_bias(
    const float * restrict a,
    const float * restrict b,
    const float * restrict bias,
    float * restrict c,
    size_t m,
    size_t k,
    size_t n
) {
    memset(c, 0, m * n * sizeof(float));
    for (size_t i = 0; i < m; i++) {
        float * restrict ci = c + i * n;
        const float * restrict ai = a + i * k;
        for (size_t p = 0; p < k; p++) {
            float aip = ai[p];
            const float * restrict bp = b + p * n;
            for (size_t j = 0; j < n; j++) {
                ci[j] += aip * bp[j];
            }
        }
        for (size_t j = 0; j < n; j++) {
            ci[j] += bias[j];
        }
    }
}

/* C[M, N] = A^T[M, K] @ B[K, N], where A is [K, M] (kij loop order, unit-stride j) */
static void gemm_tn(
    const float * restrict a,
    const float * restrict b,
    float * restrict c,
    size_t k,
    size_t m,
    size_t n
) {
    memset(c, 0, m * n * sizeof(float));
    for (size_t p = 0; p < k; p++) {
        const float * restrict ap = a + p * m;
        const float * restrict bp = b + p * n;
        for (size_t i = 0; i < m; i++) {
            float api = ap[i];
            float * restrict ci = c + i * n;
            for (size_t j = 0; j < n; j++) {
                ci[j] += api * bp[j];
            }
        }
    }
}

/* C[M, N] = A[M, K] @ B^T[K, N], where B is [N, K] (ijk dot product, unit-stride k) */
static void gemm_nt(
    const float * restrict a,
    const float * restrict b,
    float * restrict c,
    size_t m,
    size_t k,
    size_t n
) {
    for (size_t i = 0; i < m; i++) {
        const float * restrict ai = a + i * k;
        float * restrict ci = c + i * n;
        for (size_t j = 0; j < n; j++) {
            const float * restrict bj = b + j * k;
            float acc = 0.0f;
            for (size_t p = 0; p < k; p++) {
                acc += ai[p] * bj[p];
            }
            ci[j] = acc;
        }
    }
}

static void sum_axis0(const float * restrict a, float * restrict out, size_t rows, size_t cols) {
    memset(out, 0, cols * sizeof(float));
    for (size_t i = 0; i < rows; i++) {
        const float * restrict ai = a + i * cols;
        for (size_t j = 0; j < cols; j++) {
            out[j] += ai[j];
        }
    }
}

typedef struct {
    size_t b;
    size_t d_in;
    size_t h;
    size_t d_out;
    /* Parameters & inputs */
    float *x;
    float *w1;
    float *b1;
    float *w2;
    float *b2;
    /* Forward scratch */
    float *z1;
    float *h1;
    float *logits;
    /* Backward scratch & grads */
    float *d_logits;
    float *dw2;
    float *db2;
    float *dh1;
    float *dz1;
    float *dw1;
    float *db1;
} MlpBufs;

static int mlp_bufs_init(MlpBufs *m, size_t b, size_t d_in, size_t h, size_t d_out) {
    memset(m, 0, sizeof(*m));
    m->b = b;
    m->d_in = d_in;
    m->h = h;
    m->d_out = d_out;

    m->x = (float *)malloc(b * d_in * sizeof(float));
    m->w1 = (float *)malloc(d_in * h * sizeof(float));
    m->b1 = (float *)malloc(h * sizeof(float));
    m->w2 = (float *)malloc(h * d_out * sizeof(float));
    m->b2 = (float *)malloc(d_out * sizeof(float));

    m->z1 = (float *)malloc(b * h * sizeof(float));
    m->h1 = (float *)malloc(b * h * sizeof(float));
    m->logits = (float *)malloc(b * d_out * sizeof(float));

    m->d_logits = (float *)malloc(b * d_out * sizeof(float));
    m->dw2 = (float *)malloc(h * d_out * sizeof(float));
    m->db2 = (float *)malloc(d_out * sizeof(float));
    m->dh1 = (float *)malloc(b * h * sizeof(float));
    m->dz1 = (float *)malloc(b * h * sizeof(float));
    m->dw1 = (float *)malloc(d_in * h * sizeof(float));
    m->db1 = (float *)malloc(h * sizeof(float));

    if (!m->x || !m->w1 || !m->b1 || !m->w2 || !m->b2 ||
        !m->z1 || !m->h1 || !m->logits ||
        !m->d_logits || !m->dw2 || !m->db2 || !m->dh1 || !m->dz1 || !m->dw1 || !m->db1) {
        return 0;
    }

    fill_f32(m->x,  b * d_in,  31, 7,  1024, 512.0f, 0.002f);
    fill_f32(m->w1, d_in * h,  17, 11, 1024, 512.0f, 0.002f);
    fill_f32(m->b1, h,         13, 3,  256,  128.0f, 0.005f);
    fill_f32(m->w2, h * d_out, 23, 5,  1024, 512.0f, 0.002f);
    fill_f32(m->b2, d_out,     19, 1,  256,  128.0f, 0.005f);
    return 1;
}

static void mlp_bufs_free(MlpBufs *m) {
    free(m->x);
    free(m->w1);
    free(m->b1);
    free(m->w2);
    free(m->b2);
    free(m->z1);
    free(m->h1);
    free(m->logits);
    free(m->d_logits);
    free(m->dw2);
    free(m->db2);
    free(m->dh1);
    free(m->dz1);
    free(m->dw1);
    free(m->db1);
}

__attribute__((noinline))
static float mlp_fwd_bwd_step(MlpBufs *m) {
    const size_t b = m->b;
    const size_t d_in = m->d_in;
    const size_t h = m->h;
    const size_t d_out = m->d_out;
    const size_t bh = b * h;
    const size_t bo = b * d_out;

    /* 1. Forward */
    gemm_nn_bias(m->x, m->w1, m->b1, m->z1, b, d_in, h);

    for (size_t i = 0; i < bh; i++) {
        float v = m->z1[i];
        m->h1[i] = v > 0.0f ? v : 0.0f;
    }

    gemm_nn_bias(m->h1, m->w2, m->b2, m->logits, b, h, d_out);

    float loss_sum = 0.0f;
    for (size_t i = 0; i < bo; i++) {
        float v = m->logits[i];
        loss_sum += v * v;
    }
    float loss = loss_sum / (float)bo;

    /* 2. Backward */
    float scale = 2.0f / (float)bo;
    for (size_t i = 0; i < bo; i++) {
        m->d_logits[i] = m->logits[i] * scale;
    }

    gemm_tn(m->h1, m->d_logits, m->dw2, b, h, d_out);
    sum_axis0(m->d_logits, m->db2, b, d_out);

    gemm_nt(m->d_logits, m->w2, m->dh1, b, d_out, h);

    for (size_t i = 0; i < bh; i++) {
        m->dz1[i] = m->z1[i] > 0.0f ? m->dh1[i] : 0.0f;
    }

    gemm_tn(m->x, m->dz1, m->dw1, b, d_in, h);
    sum_axis0(m->dz1, m->db1, b, h);

    return loss;
}

static double mlp_checksum(const MlpBufs *m) {
    return checksum_slice(m->dw1, m->d_in * m->h)
         + checksum_slice(m->db1, m->h)
         + checksum_slice(m->dw2, m->h * m->d_out)
         + checksum_slice(m->db2, m->d_out);
}

static void print_result(const char *op, const char *shape, const char *regime, double median_us, double checksum) {
    printf("{\"op\":\"%s\",\"shape\":\"%s\",\"regime\":\"%s\",\"median_us\":%.6f,\"checksum\":%.17g}\n",
           op, shape, regime, median_us, checksum);
}

static int run_mlp_bench(
    const char *op,
    const char *shape,
    size_t b,
    size_t d_in,
    size_t h,
    size_t d_out,
    size_t samples_n,
    size_t inner
) {
    MlpBufs m;
    if (!mlp_bufs_init(&m, b, d_in, h, d_out)) {
        mlp_bufs_free(&m);
        return 1;
    }

    uint64_t ts[64];
    float loss = mlp_fwd_bwd_step(&m);
    double chk = mlp_checksum(&m);
    g_sink = loss;

    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner; r++) {
            float l = mlp_fwd_bwd_step(&m);
            g_sink = l + m.dw1[0] + m.db1[0] + m.dw2[0] + m.db2[0];
        }
        ts[s] = now_ns() - t0;
    }

    double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
    print_result(op, shape, "autograd/mlp-2layer", med_us, chk);

    mlp_bufs_free(&m);
    return 0;
}

int main(void) {
    if (run_mlp_bench("mlp_bwd_b32_h64", "B32 D64->H64->O16 f32", 32, 64, 64, 16, 25, 20) != 0) {
        return 1;
    }
    if (run_mlp_bench("mlp_bwd_b64_h128", "B64 D128->H128->O32 f32", 64, 128, 128, 32, 25, 5) != 0) {
        return 1;
    }
    return 0;
}
