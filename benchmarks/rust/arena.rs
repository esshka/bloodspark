// Arena & Scalar Baseline Benchmark (Rust, max opt: rustc -C opt-level=3 -C target-cpu=native)
// Workloads (all deterministic, 1T):
//   1. arena_step_50     : 50 steps of w = w - 0.1*(2*w) over 256 f32s with scratch buffer
//   2. dot_f64_256       : 256-element f64 dot product (sum a[i]*b[i])
//   3. poly_gradcheck_250: 250-point f64 central finite-diff vs analytic derivative of x^3 - 2x

use std::hint::black_box;
use std::time::Instant;

fn bench_arena_step_50() -> f64 {
    let mut weights: Vec<f32> = vec![1.0_f32; 256];
    let mut loss: f32 = 0.0_f32;
    let mut scratch: Vec<f32> = Vec::with_capacity(256);
    for _step in 0..50 {
        let n = weights.len();
        scratch.clear();
        scratch.resize(n, 0.0_f32);
        for k in 0..n {
            scratch[k] = 2.0_f32 * weights[k];
        }
        let mut acc: f32 = 0.0_f32;
        for j in 0..n {
            acc += weights[j] * weights[j];
            weights[j] = weights[j] - 0.1_f32 * scratch[j];
        }
        loss = acc;
    }
    loss as f64
}

fn bench_dot_f64_256(a: &[f64], b: &[f64]) -> f64 {
    let mut acc: f64 = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

#[inline(always)]
fn poly_f(x: f64) -> f64 {
    x * x * x - 2.0 * x
}

fn bench_poly_gradcheck_250() -> f64 {
    let h: f64 = 1e-6;
    let mut max_err: f64 = 0.0;
    for i in 0..250 {
        let x = -10.0 + (i as f64 * 20.0) / 249.0;
        let analytic = 3.0 * x * x - 2.0;
        let numeric = (poly_f(x + h) - poly_f(x - h)) / (2.0 * h);
        let diff = analytic - numeric;
        let err = if diff < 0.0 { -diff } else { diff };
        if err > max_err {
            max_err = err;
        }
    }
    max_err
}

fn median_ns(mut samples: Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn main() {
    let samples_n: usize = 21;
    let inner_arena: usize = 50;
    let inner_dot: usize = 2000;
    let inner_grad: usize = 200;

    // --- 1. arena_step_50 ---
    let _ = black_box(bench_arena_step_50());
    let mut ts_arena: Vec<u128> = Vec::with_capacity(samples_n);
    let mut out_arena: f64 = 0.0;
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner_arena {
            out_arena = black_box(bench_arena_step_50());
        }
        ts_arena.push(t0.elapsed().as_nanos());
    }
    let med_arena_us = median_ns(ts_arena) as f64 / (inner_arena as f64 * 1000.0);

    // --- 2. dot_f64_256 ---
    let a: Vec<f64> = (0..256).map(|k| (k as f64 + 1.0) * 0.01).collect();
    let b: Vec<f64> = (0..256).map(|k| (256.0 - k as f64) * 0.01).collect();
    let _ = black_box(bench_dot_f64_256(black_box(&a), black_box(&b)));
    let mut ts_dot: Vec<u128> = Vec::with_capacity(samples_n);
    let mut out_dot: f64 = 0.0;
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner_dot {
            out_dot = black_box(bench_dot_f64_256(black_box(&a), black_box(&b)));
        }
        ts_dot.push(t0.elapsed().as_nanos());
    }
    let med_dot_us = median_ns(ts_dot) as f64 / (inner_dot as f64 * 1000.0);

    // --- 3. poly_gradcheck_250 ---
    let _ = black_box(bench_poly_gradcheck_250());
    let mut ts_grad: Vec<u128> = Vec::with_capacity(samples_n);
    let mut out_grad: f64 = 0.0;
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner_grad {
            out_grad = black_box(bench_poly_gradcheck_250());
        }
        ts_grad.push(t0.elapsed().as_nanos());
    }
    let med_grad_us = median_ns(ts_grad) as f64 / (inner_grad as f64 * 1000.0);

    println!(
        "{{\"op\":\"arena_step_50\",\"median_us\":{:.6},\"checksum\":{}}}",
        med_arena_us, out_arena
    );
    println!(
        "{{\"op\":\"dot_f64_256\",\"median_us\":{:.6},\"checksum\":{}}}",
        med_dot_us, out_dot
    );
    println!(
        "{{\"op\":\"poly_gradcheck_250\",\"median_us\":{:.6},\"checksum\":{}}}",
        med_grad_us, out_grad
    );
}
