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

static void adamw_update_param(
    float * restrict param,
    const float * restrict grad,
    float * restrict m,
    float * restrict v,
    size_t n,
    float beta1,
    float beta2,
    float one_minus_b1,
    float one_minus_b2,
    float decay,
    float step_size,
    float inv_bc2_sqrt,
    float eps
) {
    for (size_t i = 0; i < n; i++) {
        float g = grad[i];
        float mi = beta1 * m[i] + one_minus_b1 * g;
        float vi = beta2 * v[i] + one_minus_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        float p = param[i] * decay;
        float denom = sqrtf(vi) * inv_bc2_sqrt + eps;
        param[i] = p - step_size * (mi / denom);
    }
}

typedef struct {
    size_t b;
    size_t d_in;
    size_t h;
    size_t d_out;
    uint64_t step;
    /* Inputs & targets */
    float *x;
    float *y;
    /* Parameters */
    float *w1;
    float *b1;
    float *w2;
    float *b2;
    /* Forward scratch */
    float *z1;
    float *h1;
    float *logits;
    float *diff;
    /* Backward scratch & grads */
    float *d_logits;
    float *dw2;
    float *db2;
    float *dh1;
    float *dz1;
    float *dw1;
    float *db1;
    /* AdamW moment buffers */
    float *m_w1;
    float *v_w1;
    float *m_b1;
    float *v_b1;
    float *m_w2;
    float *v_w2;
    float *m_b2;
    float *v_b2;
} MlpTrainBufs;

static int mlp_train_init(MlpTrainBufs *m, size_t b, size_t d_in, size_t h, size_t d_out) {
    memset(m, 0, sizeof(*m));
    m->b = b;
    m->d_in = d_in;
    m->h = h;
    m->d_out = d_out;
    m->step = 0;

    m->x = (float *)malloc(b * d_in * sizeof(float));
    m->y = (float *)malloc(b * d_out * sizeof(float));
    m->w1 = (float *)malloc(d_in * h * sizeof(float));
    m->b1 = (float *)malloc(h * sizeof(float));
    m->w2 = (float *)malloc(h * d_out * sizeof(float));
    m->b2 = (float *)malloc(d_out * sizeof(float));

    m->z1 = (float *)malloc(b * h * sizeof(float));
    m->h1 = (float *)malloc(b * h * sizeof(float));
    m->logits = (float *)malloc(b * d_out * sizeof(float));
    m->diff = (float *)malloc(b * d_out * sizeof(float));

    m->d_logits = (float *)malloc(b * d_out * sizeof(float));
    m->dw2 = (float *)malloc(h * d_out * sizeof(float));
    m->db2 = (float *)malloc(d_out * sizeof(float));
    m->dh1 = (float *)malloc(b * h * sizeof(float));
    m->dz1 = (float *)malloc(b * h * sizeof(float));
    m->dw1 = (float *)malloc(d_in * h * sizeof(float));
    m->db1 = (float *)malloc(h * sizeof(float));

    m->m_w1 = (float *)calloc(d_in * h, sizeof(float));
    m->v_w1 = (float *)calloc(d_in * h, sizeof(float));
    m->m_b1 = (float *)calloc(h, sizeof(float));
    m->v_b1 = (float *)calloc(h, sizeof(float));
    m->m_w2 = (float *)calloc(h * d_out, sizeof(float));
    m->v_w2 = (float *)calloc(h * d_out, sizeof(float));
    m->m_b2 = (float *)calloc(d_out, sizeof(float));
    m->v_b2 = (float *)calloc(d_out, sizeof(float));

    if (!m->x || !m->y || !m->w1 || !m->b1 || !m->w2 || !m->b2 ||
        !m->z1 || !m->h1 || !m->logits || !m->diff ||
        !m->d_logits || !m->dw2 || !m->db2 || !m->dh1 || !m->dz1 || !m->dw1 || !m->db1 ||
        !m->m_w1 || !m->v_w1 || !m->m_b1 || !m->v_b1 ||
        !m->m_w2 || !m->v_w2 || !m->m_b2 || !m->v_b2) {
        return 0;
    }

    fill_f32(m->x,  b * d_in,  31, 7,  1024, 512.0f, 0.002f);
    fill_f32(m->w1, d_in * h,  17, 11, 1024, 512.0f, 0.002f);
    fill_f32(m->b1, h,         13, 3,  256,  128.0f, 0.005f);
    fill_f32(m->w2, h * d_out, 23, 5,  1024, 512.0f, 0.002f);
    fill_f32(m->b2, d_out,     19, 1,  256,  128.0f, 0.005f);
    fill_f32(m->y,  b * d_out, 29, 9,  512,  256.0f, 0.004f);
    return 1;
}

static void mlp_train_free(MlpTrainBufs *m) {
    free(m->x);
    free(m->y);
    free(m->w1);
    free(m->b1);
    free(m->w2);
    free(m->b2);
    free(m->z1);
    free(m->h1);
    free(m->logits);
    free(m->diff);
    free(m->d_logits);
    free(m->dw2);
    free(m->db2);
    free(m->dh1);
    free(m->dz1);
    free(m->dw1);
    free(m->db1);
    free(m->m_w1);
    free(m->v_w1);
    free(m->m_b1);
    free(m->v_b1);
    free(m->m_w2);
    free(m->v_w2);
    free(m->m_b2);
    free(m->v_b2);
}

__attribute__((noinline))
static float mlp_train_step(MlpTrainBufs *m) {
    const size_t b = m->b;
    const size_t d_in = m->d_in;
    const size_t h = m->h;
    const size_t d_out = m->d_out;
    const size_t bh = b * h;
    const size_t bo = b * d_out;

    /* 1. Forward + MSE loss */
    gemm_nn_bias(m->x, m->w1, m->b1, m->z1, b, d_in, h);

    for (size_t i = 0; i < bh; i++) {
        float v = m->z1[i];
        m->h1[i] = v > 0.0f ? v : 0.0f;
    }

    gemm_nn_bias(m->h1, m->w2, m->b2, m->logits, b, h, d_out);

    float loss_sum = 0.0f;
    for (size_t i = 0; i < bo; i++) {
        float d = m->logits[i] - m->y[i];
        m->diff[i] = d;
        loss_sum += d * d;
    }
    float loss = loss_sum / (float)bo;

    /* 2. Backward */
    float scale = 2.0f / (float)bo;
    for (size_t i = 0; i < bo; i++) {
        m->d_logits[i] = m->diff[i] * scale;
    }

    gemm_tn(m->h1, m->d_logits, m->dw2, b, h, d_out);
    sum_axis0(m->d_logits, m->db2, b, d_out);

    gemm_nt(m->d_logits, m->w2, m->dh1, b, d_out, h);

    for (size_t i = 0; i < bh; i++) {
        m->dz1[i] = m->z1[i] > 0.0f ? m->dh1[i] : 0.0f;
    }

    gemm_tn(m->x, m->dz1, m->dw1, b, d_in, h);
    sum_axis0(m->dz1, m->db1, b, h);

    /* 3. AdamW step (decoupled weight decay, exact PyTorch formula) */
    m->step += 1;
    const float lr = 0.001f;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    const float weight_decay = 0.01f;

    const double bc1 = 1.0 - pow((double)beta1, (double)m->step);
    const double bc2 = 1.0 - pow((double)beta2, (double)m->step);
    const float step_size = (float)((double)lr / bc1);
    const float inv_bc2_sqrt = (float)(1.0 / sqrt(bc2));
    const float decay = 1.0f - lr * weight_decay;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    adamw_update_param(m->w1, m->dw1, m->m_w1, m->v_w1, d_in * h,
                       beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps);
    adamw_update_param(m->b1, m->db1, m->m_b1, m->v_b1, h,
                       beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps);
    adamw_update_param(m->w2, m->dw2, m->m_w2, m->v_w2, h * d_out,
                       beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps);
    adamw_update_param(m->b2, m->db2, m->m_b2, m->v_b2, d_out,
                       beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps);

    return loss;
}

static double mlp_params_checksum(const MlpTrainBufs *m) {
    return checksum_slice(m->w1, m->d_in * m->h)
         + checksum_slice(m->b1, m->h)
         + checksum_slice(m->w2, m->h * m->d_out)
         + checksum_slice(m->b2, m->d_out);
}

static void print_result(const char *op, const char *shape, const char *regime, double median_us, double checksum) {
    printf("{\"op\":\"%s\",\"shape\":\"%s\",\"regime\":\"%s\",\"median_us\":%.6f,\"checksum\":%.17g}\n",
           op, shape, regime, median_us, checksum);
}

static int run_mlp_train_bench(
    const char *op,
    const char *shape,
    size_t b,
    size_t d_in,
    size_t h,
    size_t d_out,
    size_t samples_n,
    size_t inner
) {
    MlpTrainBufs m;
    if (!mlp_train_init(&m, b, d_in, h, d_out)) {
        mlp_train_free(&m);
        return 1;
    }

    /* Step 1 parity checksum from deterministic initial weights & zero m/v */
    float loss = mlp_train_step(&m);
    double chk = mlp_params_checksum(&m);
    g_sink = loss;

    /* Warmup */
    g_sink = mlp_train_step(&m);

    uint64_t ts[64];
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner; r++) {
            float l = mlp_train_step(&m);
            g_sink = l + m.w1[0] + m.b1[0] + m.w2[0] + m.b2[0];
        }
        ts[s] = now_ns() - t0;
    }

    double med_us = (double)median_ns(ts, samples_n) / ((double)inner * 1000.0);
    print_result(op, shape, "train/mlp-2layer-adamw", med_us, chk);

    mlp_train_free(&m);
    return 0;
}

int main(void) {
    if (run_mlp_train_bench("mlp_train_b32_h64", "B32 D64->H64->O16 f32", 32, 64, 64, 16, 25, 20) != 0) {
        return 1;
    }
    if (run_mlp_train_bench("mlp_train_b64_h128", "B64 D128->H128->O32 f32", 64, 128, 128, 32, 25, 5) != 0) {
        return 1;
    }
    return 0;
}
