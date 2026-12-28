// Full 2-Layer MLP Training Step Benchmark (Rust, max opt: rustc -C opt-level=3 -C target-cpu=native -C lto=fat)
// Workloads (all deterministic, 1T, pre-allocated scratch buffers, strict IEEE-754):
//   1. mlp_train_b32_h64  : 2-layer MLP fwd+MSE+bwd+AdamW (B=32, D_in=64, H=64, D_out=16) f32
//   2. mlp_train_b64_h128 : 2-layer MLP fwd+MSE+bwd+AdamW (B=64, D_in=128, H=128, D_out=32) f32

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

#[allow(clippy::too_many_arguments)]
fn adamw_update_param(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    beta1: f32,
    beta2: f32,
    one_minus_b1: f32,
    one_minus_b2: f32,
    decay: f32,
    step_size: f32,
    inv_bc2_sqrt: f32,
    eps: f32,
) {
    for i in 0..param.len() {
        let g = grad[i];
        let mi = beta1 * m[i] + one_minus_b1 * g;
        let vi = beta2 * v[i] + one_minus_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        let p = param[i] * decay;
        let denom = vi.sqrt() * inv_bc2_sqrt + eps;
        param[i] = p - step_size * (mi / denom);
    }
}

struct MlpTrainBufs {
    b: usize,
    d_in: usize,
    h: usize,
    d_out: usize,
    step: u64,
    x: Vec<f32>,
    y: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    logits: Vec<f32>,
    diff: Vec<f32>,
    d_logits: Vec<f32>,
    dw2: Vec<f32>,
    db2: Vec<f32>,
    dh1: Vec<f32>,
    dz1: Vec<f32>,
    dw1: Vec<f32>,
    db1: Vec<f32>,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
}

impl MlpTrainBufs {
    fn new(b: usize, d_in: usize, h: usize, d_out: usize) -> Self {
        Self {
            b,
            d_in,
            h,
            d_out,
            step: 0,
            x: make_f32(b * d_in, 31, 7, 1024, 512.0, 0.002),
            y: make_f32(b * d_out, 29, 9, 512, 256.0, 0.004),
            w1: make_f32(d_in * h, 17, 11, 1024, 512.0, 0.002),
            b1: make_f32(h, 13, 3, 256, 128.0, 0.005),
            w2: make_f32(h * d_out, 23, 5, 1024, 512.0, 0.002),
            b2: make_f32(d_out, 19, 1, 256, 128.0, 0.005),
            z1: vec![0.0; b * h],
            h1: vec![0.0; b * h],
            logits: vec![0.0; b * d_out],
            diff: vec![0.0; b * d_out],
            d_logits: vec![0.0; b * d_out],
            dw2: vec![0.0; h * d_out],
            db2: vec![0.0; d_out],
            dh1: vec![0.0; b * h],
            dz1: vec![0.0; b * h],
            dw1: vec![0.0; d_in * h],
            db1: vec![0.0; h],
            m_w1: vec![0.0; d_in * h],
            v_w1: vec![0.0; d_in * h],
            m_b1: vec![0.0; h],
            v_b1: vec![0.0; h],
            m_w2: vec![0.0; h * d_out],
            v_w2: vec![0.0; h * d_out],
            m_b2: vec![0.0; d_out],
            v_b2: vec![0.0; d_out],
        }
    }

    #[inline(never)]
    fn train_step(&mut self) -> f32 {
        let b = self.b;
        let d_in = self.d_in;
        let h = self.h;
        let d_out = self.d_out;
        let bh = b * h;
        let bo = b * d_out;

        // 1. Forward + MSE loss
        gemm_nn_bias(&self.x, &self.w1, &self.b1, &mut self.z1, b, d_in, h);

        for i in 0..bh {
            let v = self.z1[i];
            self.h1[i] = if v > 0.0 { v } else { 0.0 };
        }

        gemm_nn_bias(&self.h1, &self.w2, &self.b2, &mut self.logits, b, h, d_out);

        let mut loss_sum = 0.0f32;
        for i in 0..bo {
            let d = self.logits[i] - self.y[i];
            self.diff[i] = d;
            loss_sum += d * d;
        }
        let loss = loss_sum / (bo as f32);

        // 2. Backward
        let scale = 2.0f32 / (bo as f32);
        for i in 0..bo {
            self.d_logits[i] = self.diff[i] * scale;
        }

        gemm_tn(&self.h1, &self.d_logits, &mut self.dw2, b, h, d_out);
        sum_axis0(&self.d_logits, &mut self.db2, b, d_out);

        gemm_nt(&self.d_logits, &self.w2, &mut self.dh1, b, d_out, h);

        for i in 0..bh {
            self.dz1[i] = if self.z1[i] > 0.0 { self.dh1[i] } else { 0.0 };
        }

        gemm_tn(&self.x, &self.dz1, &mut self.dw1, b, d_in, h);
        sum_axis0(&self.dz1, &mut self.db1, b, h);

        // 3. AdamW step (decoupled weight decay, exact PyTorch formula)
        self.step += 1;
        let lr = 0.001f32;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let weight_decay = 0.01f32;

        let step_f64 = self.step as f64;
        let bc1 = 1.0f64 - (beta1 as f64).powf(step_f64);
        let bc2 = 1.0f64 - (beta2 as f64).powf(step_f64);
        let step_size = ((lr as f64) / bc1) as f32;
        let inv_bc2_sqrt = (1.0f64 / bc2.sqrt()) as f32;
        let decay = 1.0f32 - lr * weight_decay;
        let one_minus_b1 = 1.0f32 - beta1;
        let one_minus_b2 = 1.0f32 - beta2;

        adamw_update_param(
            &mut self.w1, &self.dw1, &mut self.m_w1, &mut self.v_w1,
            beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps,
        );
        adamw_update_param(
            &mut self.b1, &self.db1, &mut self.m_b1, &mut self.v_b1,
            beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps,
        );
        adamw_update_param(
            &mut self.w2, &self.dw2, &mut self.m_w2, &mut self.v_w2,
            beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps,
        );
        adamw_update_param(
            &mut self.b2, &self.db2, &mut self.m_b2, &mut self.v_b2,
            beta1, beta2, one_minus_b1, one_minus_b2, decay, step_size, inv_bc2_sqrt, eps,
        );

        loss
    }

    fn params_checksum(&self) -> f64 {
        checksum_slice(&self.w1)
            + checksum_slice(&self.b1)
            + checksum_slice(&self.w2)
            + checksum_slice(&self.b2)
    }
}

fn run_mlp_train_bench(
    op: &str,
    shape: &str,
    b: usize,
    d_in: usize,
    h: usize,
    d_out: usize,
    samples_n: usize,
    inner: usize,
) {
    let mut m = MlpTrainBufs::new(b, d_in, h, d_out);

    // Step 1 parity checksum from deterministic initial weights & zero m/v
    let _ = black_box(m.train_step());
    let chk = m.params_checksum();

    // Warmup
    let _ = black_box(m.train_step());

    let med_us = bench_median_us(samples_n, inner, || {
        let loss = black_box(&mut m).train_step();
        let _ = black_box(loss + m.w1[0] + m.b1[0] + m.w2[0] + m.b2[0]);
    });
    print_result(op, shape, "train/mlp-2layer-adamw", med_us, chk);
}

fn main() {
    run_mlp_train_bench("mlp_train_b32_h64", "B32 D64->H64->O16 f32", 32, 64, 64, 16, 25, 20);
    run_mlp_train_bench("mlp_train_b64_h128", "B64 D128->H128->O32 f32", 64, 128, 128, 32, 25, 5);
}
