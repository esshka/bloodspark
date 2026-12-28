#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static volatile double g_sink = 0.0;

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

static double bench_arena_step_50(void) {
    const size_t n = 256;
    float weights[256];
    float scratch[256];
    for (size_t i = 0; i < n; i++) {
        weights[i] = 1.0f;
    }
    float loss = 0.0f;
    for (size_t step = 0; step < 50; step++) {
        for (size_t k = 0; k < n; k++) {
            scratch[k] = 2.0f * weights[k];
        }
        float acc = 0.0f;
        for (size_t j = 0; j < n; j++) {
            acc += weights[j] * weights[j];
            weights[j] = weights[j] - 0.1f * scratch[j];
        }
        loss = acc;
    }
    return (double)loss;
}

static double bench_dot_f64_256(const double *a, const double *b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

static inline double poly_f(double x) {
    return x * x * x - 2.0 * x;
}

static double bench_poly_gradcheck_250(void) {
    const double h = 1e-6;
    double max_err = 0.0;
    for (size_t i = 0; i < 250; i++) {
        double x = -10.0 + ((double)i * 20.0) / 249.0;
        double analytic = 3.0 * x * x - 2.0;
        double numeric = (poly_f(x + h) - poly_f(x - h)) / (2.0 * h);
        double diff = analytic - numeric;
        double err = diff < 0.0 ? -diff : diff;
        if (err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}

int main(void) {
    const size_t samples_n = 21;
    const size_t inner_arena = 50;
    const size_t inner_dot = 2000;
    const size_t inner_grad = 200;

    uint64_t ts[21];

    /* 1. arena_step_50 */
    g_sink = bench_arena_step_50();
    double out_arena = 0.0;
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner_arena; r++) {
            out_arena = bench_arena_step_50();
            g_sink = out_arena;
        }
        ts[s] = now_ns() - t0;
    }
    double med_arena_us = (double)median_ns(ts, samples_n) / ((double)inner_arena * 1000.0);

    /* 2. dot_f64_256 */
    double a[256];
    double b[256];
    for (size_t k = 0; k < 256; k++) {
        a[k] = ((double)k + 1.0) * 0.01;
        b[k] = (256.0 - (double)k) * 0.01;
    }
    g_sink = bench_dot_f64_256(a, b, 256);
    double out_dot = 0.0;
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner_dot; r++) {
            out_dot = bench_dot_f64_256(a, b, 256);
            g_sink = out_dot;
        }
        ts[s] = now_ns() - t0;
    }
    double med_dot_us = (double)median_ns(ts, samples_n) / ((double)inner_dot * 1000.0);

    /* 3. poly_gradcheck_250 */
    g_sink = bench_poly_gradcheck_250();
    double out_grad = 0.0;
    for (size_t s = 0; s < samples_n; s++) {
        uint64_t t0 = now_ns();
        for (size_t r = 0; r < inner_grad; r++) {
            out_grad = bench_poly_gradcheck_250();
            g_sink = out_grad;
        }
        ts[s] = now_ns() - t0;
    }
    double med_grad_us = (double)median_ns(ts, samples_n) / ((double)inner_grad * 1000.0);

    printf("{\"op\":\"arena_step_50\",\"median_us\":%.6f,\"checksum\":%.17g}\n", med_arena_us, out_arena);
    printf("{\"op\":\"dot_f64_256\",\"median_us\":%.6f,\"checksum\":%.17g}\n", med_dot_us, out_dot);
    printf("{\"op\":\"poly_gradcheck_250\",\"median_us\":%.6f,\"checksum\":%.17g}\n", med_grad_us, out_grad);
    return 0;
}
