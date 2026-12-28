// Core Tensor Ops & GEMM Benchmark (Rust, max opt: rustc -C opt-level=3 -C target-cpu=native -C lto=fat)
// Workloads (all deterministic, 1T, pre-allocated output buffers):
//   1. add_contig_262k : (512, 512) f32 elementwise add
//   2. add_bias_512    : (512, 512) + (512,) f32 row-broadcast add
//   3. exp_262k        : (512, 512) f32 elementwise exp
//   4. sum_axis0_512   : (512, 512) -> (512,) f32 axis-0 reduction
//   5. relu_262k       : (512, 512) f32 elementwise relu
//   6. softmax_512     : (512, 512) f32 row-wise softmax (axis=1)
//   7. matmul_64       : (64, 64) @ (64, 64) f32 gemm (L1)
//   8. matmul_256      : (256, 256) @ (256, 256) f32 gemm (L2)
//   9. matmul_512      : (512, 512) @ (512, 512) f32 gemm (L3)

use std::hint::black_box;
use std::time::Instant;

fn median_ns(mut samples: Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn checksum_slice(s: &[f32]) -> f64 {
    let mut acc: f64 = 0.0;
    for (i, &v) in s.iter().enumerate() {
        acc += (v as f64) * (((i % 17) + 1) as f64);
    }
    acc / (s.len() as f64)
}

#[inline(always)]
fn bench_median_us<F: FnMut()>(samples_n: usize, inner: usize, mut f: F) -> f64 {
    let mut ts: Vec<u128> = Vec::with_capacity(samples_n);
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner {
            f();
        }
        ts.push(t0.elapsed().as_nanos());
    }
    median_ns(ts) as f64 / (inner as f64 * 1000.0)
}

fn print_result(op: &str, shape: &str, regime: &str, median_us: f64, checksum: f64) {
    println!(
        "{{\"op\":\"{}\",\"shape\":\"{}\",\"regime\":\"{}\",\"median_us\":{:.6},\"checksum\":{}}}",
        op, shape, regime, median_us, checksum
    );
}

fn add_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((d, &av), &bv) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = av + bv;
    }
}

fn add_bias(a: &[f32], bias: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let a_row = &a[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols..(r + 1) * cols];
        for ((d, &av), &bv) in out_row.iter_mut().zip(a_row.iter()).zip(bias.iter()) {
            *d = av + bv;
        }
    }
}

fn exp_contig(a: &[f32], out: &mut [f32]) {
    for (d, &v) in out.iter_mut().zip(a.iter()) {
        *d = v.exp();
    }
}

fn sum_axis0(a: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    out.fill(0.0_f32);
    for r in 0..rows {
        let row = &a[r * cols..(r + 1) * cols];
        for (d, &v) in out.iter_mut().zip(row.iter()) {
            *d += v;
        }
    }
}

fn relu_contig(a: &[f32], out: &mut [f32]) {
    for (d, &v) in out.iter_mut().zip(a.iter()) {
        *d = if v > 0.0_f32 { v } else { 0.0_f32 };
    }
}

fn softmax_axis1(a: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let a_row = &a[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols..(r + 1) * cols];
        let mut max_val = f32::NEG_INFINITY;
        for &v in a_row {
            if v > max_val {
                max_val = v;
            }
        }
        let mut sum = 0.0_f32;
        for (d, &v) in out_row.iter_mut().zip(a_row.iter()) {
            let e = (v - max_val).exp();
            *d = e;
            sum += e;
        }
        let inv_sum = 1.0_f32 / sum;
        for d in out_row.iter_mut() {
            *d *= inv_sum;
        }
    }
}

fn matmul_blocked(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    const BLOCK: usize = 64;
    c.fill(0.0_f32);
    for ii in (0..n).step_by(BLOCK) {
        let i_end = (ii + BLOCK).min(n);
        for kk in (0..n).step_by(BLOCK) {
            let k_end = (kk + BLOCK).min(n);
            for jj in (0..n).step_by(BLOCK) {
                let j_end = (jj + BLOCK).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    let a_slice = &a[i * n + kk..i * n + k_end];
                    for (k_off, &a_ik) in a_slice.iter().enumerate() {
                        let k = kk + k_off;
                        let b_row = &b[k * n + jj..k * n + j_end];
                        for (cv, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                            *cv += a_ik * bv;
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let n512: usize = 512;
    let total512: usize = n512 * n512;
    let n256: usize = 256;
    let total256: usize = n256 * n256;
    let n64: usize = 64;
    let total64: usize = n64 * n64;

    let a512: Vec<f32> = (0..total512)
        .map(|i| (((i * 31 + 7) % 1024) as f32 - 512.0) * 0.001_f32)
        .collect();
    let b512: Vec<f32> = (0..total512)
        .map(|i| (((i * 17 + 11) % 1024) as f32 - 512.0) * 0.001_f32)
        .collect();
    let bias512: Vec<f32> = (0..n512)
        .map(|i| (((i * 13 + 3) % 256) as f32 - 128.0) * 0.01_f32)
        .collect();
    let a64: Vec<f32> = (0..total64)
        .map(|i| (((i * 31 + 7) % 1024) as f32 - 512.0) * 0.002_f32)
        .collect();
    let b64: Vec<f32> = (0..total64)
        .map(|i| (((i * 17 + 11) % 1024) as f32 - 512.0) * 0.002_f32)
        .collect();
    let a256: Vec<f32> = (0..total256)
        .map(|i| (((i * 31 + 7) % 1024) as f32 - 512.0) * 0.001_f32)
        .collect();
    let b256: Vec<f32> = (0..total256)
        .map(|i| (((i * 17 + 11) % 1024) as f32 - 512.0) * 0.001_f32)
        .collect();

    // Pre-allocate output buffers once before timed loops (1-to-1 match with warmed StoragePool)
    let mut out512: Vec<f32> = vec![0.0_f32; total512];
    let mut out_vec512: Vec<f32> = vec![0.0_f32; n512];
    let mut out64: Vec<f32> = vec![0.0_f32; total64];
    let mut out256: Vec<f32> = vec![0.0_f32; total256];

    // --- 1. add_contig_262k ---
    add_contig(&a512, &b512, &mut out512);
    let chk_add = checksum_slice(&out512);
    let med_add = bench_median_us(21, 40, || {
        add_contig(black_box(&a512[..]), black_box(&b512[..]), black_box(&mut out512[..]));
        let _ = black_box(out512[0] + out512[total512 - 1]);
    });
    print_result("add_contig_262k", "512x512 f32", "memory/elemwise", med_add, chk_add);

    // --- 2. add_bias_512 ---
    add_bias(&a512, &bias512, &mut out512, n512, n512);
    let chk_bias = checksum_slice(&out512);
    let med_bias = bench_median_us(21, 40, || {
        add_bias(
            black_box(&a512[..]),
            black_box(&bias512[..]),
            black_box(&mut out512[..]),
            n512,
            n512,
        );
        let _ = black_box(out512[0] + out512[total512 - 1]);
    });
    print_result("add_bias_512", "512x512 + 512 f32", "memory/broadcast", med_bias, chk_bias);

    // --- 3. exp_262k ---
    exp_contig(&a512, &mut out512);
    let chk_exp = checksum_slice(&out512);
    let med_exp = bench_median_us(21, 10, || {
        exp_contig(black_box(&a512[..]), black_box(&mut out512[..]));
        let _ = black_box(out512[0] + out512[total512 - 1]);
    });
    print_result("exp_262k", "512x512 f32", "compute/transcendental", med_exp, chk_exp);

    // --- 4. sum_axis0_512 ---
    sum_axis0(&a512, &mut out_vec512, n512, n512);
    let chk_sum = checksum_slice(&out_vec512);
    let med_sum = bench_median_us(21, 40, || {
        sum_axis0(black_box(&a512[..]), black_box(&mut out_vec512[..]), n512, n512);
        let _ = black_box(out_vec512[0] + out_vec512[n512 - 1]);
    });
    print_result("sum_axis0_512", "512x512 -> 512 f32", "memory/reduce-col", med_sum, chk_sum);

    // --- 5. relu_262k ---
    relu_contig(&a512, &mut out512);
    let chk_relu = checksum_slice(&out512);
    let med_relu = bench_median_us(21, 40, || {
        relu_contig(black_box(&a512[..]), black_box(&mut out512[..]));
        let _ = black_box(out512[0] + out512[total512 - 1]);
    });
    print_result("relu_262k", "512x512 f32", "memory/activation", med_relu, chk_relu);

    // --- 6. softmax_512 ---
    softmax_axis1(&a512, &mut out512, n512, n512);
    let chk_sm = checksum_slice(&out512);
    let med_sm = bench_median_us(21, 8, || {
        softmax_axis1(black_box(&a512[..]), black_box(&mut out512[..]), n512, n512);
        let _ = black_box(out512[0] + out512[total512 - 1]);
    });
    print_result("softmax_512", "512x512 f32", "compute/softmax", med_sm, chk_sm);

    // --- 7. matmul_64 ---
    matmul_blocked(&a64, &b64, &mut out64, n64);
    let chk_mm64 = checksum_slice(&out64);
    let med_mm64 = bench_median_us(21, 40, || {
        matmul_blocked(black_box(&a64[..]), black_box(&b64[..]), black_box(&mut out64[..]), n64);
        let _ = black_box(out64[0] + out64[total64 - 1]);
    });
    print_result("matmul_64", "64x64 f32", "compute/gemm-L1", med_mm64, chk_mm64);

    // --- 8. matmul_256 ---
    matmul_blocked(&a256, &b256, &mut out256, n256);
    let chk_mm256 = checksum_slice(&out256);
    let med_mm256 = bench_median_us(15, 5, || {
        matmul_blocked(
            black_box(&a256[..]),
            black_box(&b256[..]),
            black_box(&mut out256[..]),
            n256,
        );
        let _ = black_box(out256[0] + out256[total256 - 1]);
    });
    print_result("matmul_256", "256x256 f32", "compute/gemm-L2", med_mm256, chk_mm256);

    // --- 9. matmul_512 ---
    matmul_blocked(&a512, &b512, &mut out512, n512);
    let chk_mm512 = checksum_slice(&out512);
    let med_mm512 = bench_median_us(9, 2, || {
        matmul_blocked(
            black_box(&a512[..]),
            black_box(&b512[..]),
            black_box(&mut out512[..]),
            n512,
        );
        let _ = black_box(out512[0] + out512[total512 - 1]);
    });
    print_result("matmul_512", "512x512 f32", "compute/gemm-L3", med_mm512, chk_mm512);
}
