// Reverse-Mode Autograd Benchmark (Rust, max opt: rustc -C opt-level=3 -C target-cpu=native -C lto=fat)
// Workloads (all deterministic, 1T, pre-allocated scratch buffers, strict IEEE-754):
//   1. mlp_bwd_b32_h64  : 2-layer MLP fwd+bwd (B=32, D_in=64, H=64, D_out=16) f32
//   2. mlp_bwd_b64_h128 : 2-layer MLP fwd+bwd (B=64, D_in=128, H=128, D_out=32) f32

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

fn make_f32(n: usize, mul: usize, add: usize, modulo: usize, shift: f32, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((((i * mul + add) % modulo) as f32 - shift) * scale);
    }
    out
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

// C[M, N] = A[M, K] @ B[K, N] + bias[N] (ikj loop order)
fn gemm_nn_bias(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c.fill(0.0);
    for i in 0..m {
        let ci = &mut c[i * n..(i + 1) * n];
        let ai = &a[i * k..(i + 1) * k];
        for p in 0..k {
            let aip = ai[p];
            let bp = &b[p * n..(p + 1) * n];
            for j in 0..n {
                ci[j] += aip * bp[j];
            }
        }
        for j in 0..n {
            ci[j] += bias[j];
        }
    }
}

// C[M, N] = A^T[M, K] @ B[K, N], where A is [K, M] (kij loop order, unit-stride j)
fn gemm_tn(a: &[f32], b: &[f32], c: &mut [f32], k: usize, m: usize, n: usize) {
    c.fill(0.0);
    for p in 0..k {
        let ap = &a[p * m..(p + 1) * m];
        let bp = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let api = ap[i];
            let ci = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                ci[j] += api * bp[j];
            }
        }
    }
}

// C[M, N] = A[M, K] @ B^T[K, N], where B is [N, K] (ijk dot product, unit-stride k)
fn gemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let ai = &a[i * k..(i + 1) * k];
        let ci = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let bj = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += ai[p] * bj[p];
            }
            ci[j] = acc;
        }
    }
}

fn sum_axis0(a: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    out.fill(0.0);
    for i in 0..rows {
        let ai = &a[i * cols..(i + 1) * cols];
        for j in 0..cols {
            out[j] += ai[j];
        }
    }
}

struct MlpBufs {
    b: usize,
    d_in: usize,
    h: usize,
    d_out: usize,
    x: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    logits: Vec<f32>,
    d_logits: Vec<f32>,
    dw2: Vec<f32>,
    db2: Vec<f32>,
    dh1: Vec<f32>,
    dz1: Vec<f32>,
    dw1: Vec<f32>,
    db1: Vec<f32>,
}

impl MlpBufs {
    fn new(b: usize, d_in: usize, h: usize, d_out: usize) -> Self {
        Self {
            b,
            d_in,
            h,
            d_out,
            x: make_f32(b * d_in, 31, 7, 1024, 512.0, 0.002),
            w1: make_f32(d_in * h, 17, 11, 1024, 512.0, 0.002),
            b1: make_f32(h, 13, 3, 256, 128.0, 0.005),
            w2: make_f32(h * d_out, 23, 5, 1024, 512.0, 0.002),
            b2: make_f32(d_out, 19, 1, 256, 128.0, 0.005),
            z1: vec![0.0; b * h],
            h1: vec![0.0; b * h],
            logits: vec![0.0; b * d_out],
            d_logits: vec![0.0; b * d_out],
            dw2: vec![0.0; h * d_out],
            db2: vec![0.0; d_out],
            dh1: vec![0.0; b * h],
            dz1: vec![0.0; b * h],
            dw1: vec![0.0; d_in * h],
            db1: vec![0.0; h],
        }
    }

    #[inline(never)]
    fn fwd_bwd_step(&mut self) -> f32 {
        let b = self.b;
        let d_in = self.d_in;
        let h = self.h;
        let d_out = self.d_out;
        let bh = b * h;
        let bo = b * d_out;

        // 1. Forward
        gemm_nn_bias(&self.x, &self.w1, &self.b1, &mut self.z1, b, d_in, h);

        for i in 0..bh {
            let v = self.z1[i];
            self.h1[i] = if v > 0.0 { v } else { 0.0 };
        }

        gemm_nn_bias(&self.h1, &self.w2, &self.b2, &mut self.logits, b, h, d_out);

        let mut loss_sum = 0.0f32;
        for i in 0..bo {
            let v = self.logits[i];
            loss_sum += v * v;
        }
        let loss = loss_sum / (bo as f32);

        // 2. Backward
        let scale = 2.0f32 / (bo as f32);
        for i in 0..bo {
            self.d_logits[i] = self.logits[i] * scale;
        }

        gemm_tn(&self.h1, &self.d_logits, &mut self.dw2, b, h, d_out);
        sum_axis0(&self.d_logits, &mut self.db2, b, d_out);

        gemm_nt(&self.d_logits, &self.w2, &mut self.dh1, b, d_out, h);

        for i in 0..bh {
            self.dz1[i] = if self.z1[i] > 0.0 { self.dh1[i] } else { 0.0 };
        }

        gemm_tn(&self.x, &self.dz1, &mut self.dw1, b, d_in, h);
        sum_axis0(&self.dz1, &mut self.db1, b, h);

        loss
    }

    fn checksum(&self) -> f64 {
        checksum_slice(&self.dw1)
            + checksum_slice(&self.db1)
            + checksum_slice(&self.dw2)
            + checksum_slice(&self.db2)
    }
}

fn run_mlp_bench(
    op: &str,
    shape: &str,
    b: usize,
    d_in: usize,
    h: usize,
    d_out: usize,
    samples_n: usize,
    inner: usize,
) {
    let mut m = MlpBufs::new(b, d_in, h, d_out);
    let _ = black_box(m.fwd_bwd_step());
    let chk = m.checksum();

    let med_us = bench_median_us(samples_n, inner, || {
        let loss = black_box(&mut m).fwd_bwd_step();
        let _ = black_box(loss + m.dw1[0] + m.db1[0] + m.dw2[0] + m.db2[0]);
    });
    print_result(op, shape, "autograd/mlp-2layer", med_us, chk);
}

fn main() {
    run_mlp_bench("mlp_bwd_b32_h64", "B32 D64->H64->O16 f32", 32, 64, 64, 16, 25, 20);
    run_mlp_bench("mlp_bwd_b64_h128", "B64 D128->H128->O32 f32", 64, 128, 128, 32, 25, 5);
}
