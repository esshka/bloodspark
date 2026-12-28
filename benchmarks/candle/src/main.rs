//! Rust `candle` (candle-core + candle-nn, CPU, 1T) operator and MLP step benchmark.
//!
//! Matches BloodSpark's exact deterministic inputs, shapes, and checksums from
//! `benchmarks/blood/ops.blood` and `benchmarks/blood/mlp_step.blood`:
//!   - Core Ops: add_contig_262k, add_bias_512, exp_262k, sum_axis0_512,
//!               relu_262k, softmax_512, matmul_64, matmul_256, matmul_512
//!   - Training: mlp_train_b32_h64, mlp_train_b64_h128 (2-layer ReLU MLP + MSE + AdamW)
//!
//! Build: `RUSTFLAGS="-C target-cpu=native" cargo build --release`
//! Run  : `RAYON_NUM_THREADS=1 ./target/release/bloodspark_candle_bench`

use candle_core::{Device, Tensor, Var};
use candle_nn::{ops as nn_ops, Optimizer, ParamsAdamW};
use std::hint::black_box;
use std::time::Instant;

fn median_ns(mut samples: Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn checksum_slice(s: &[f32]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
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

fn bench_median_us<F: FnMut()>(samples_n: usize, inner: usize, mut f: F) -> f64 {
    f(); // warmup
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
        "{{\"op\":\"{}\",\"shape\":\"{}\",\"regime\":\"{}\",\"median_us\":{:.6},\"checksum\":{:.12}}}",
        op, shape, regime, median_us, checksum
    );
}

fn run_mlp_train(
    dev: &Device,
    op: &str,
    b: usize,
    d_in: usize,
    h: usize,
    d_out: usize,
    samples_n: usize,
    inner: usize,
) -> candle_core::Result<()> {
    let x = Tensor::from_vec(make_f32(b * d_in, 31, 7, 1024, 512.0, 0.002), (b, d_in), dev)?;
    let y = Tensor::from_vec(make_f32(b * d_out, 29, 9, 512, 256.0, 0.004), (b, d_out), dev)?;

    // Separate deterministic run for step-1 checksum parity
    let w1_chk = Var::from_tensor(&Tensor::from_vec(
        make_f32(d_in * h, 17, 11, 1024, 512.0, 0.002),
        (d_in, h),
        dev,
    )?)?;
    let b1_chk = Var::from_tensor(&Tensor::from_vec(
        make_f32(h, 13, 3, 256, 128.0, 0.005),
        h,
        dev,
    )?)?;
    let w2_chk = Var::from_tensor(&Tensor::from_vec(
        make_f32(h * d_out, 23, 5, 1024, 512.0, 0.002),
        (h, d_out),
        dev,
    )?)?;
    let b2_chk = Var::from_tensor(&Tensor::from_vec(
        make_f32(d_out, 19, 1, 256, 128.0, 0.005),
        d_out,
        dev,
    )?)?;
    let params = ParamsAdamW {
        lr: 0.001,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let mut opt_chk = candle_nn::AdamW::new(
        vec![w1_chk.clone(), b1_chk.clone(), w2_chk.clone(), b2_chk.clone()],
        params.clone(),
    )?;
    {
        let h1 = x.matmul(w1_chk.as_tensor())?.broadcast_add(b1_chk.as_tensor())?.relu()?;
        let pred = h1.matmul(w2_chk.as_tensor())?.broadcast_add(b2_chk.as_tensor())?;
        let diff = pred.sub(&y)?;
        let loss = diff.sqr()?.mean_all()?;
        opt_chk.backward_step(&loss)?;
    }
    let w1_flat = w1_chk.as_tensor().flatten_all()?.to_vec1::<f32>()?;
    let b1_flat = b1_chk.as_tensor().flatten_all()?.to_vec1::<f32>()?;
    let w2_flat = w2_chk.as_tensor().flatten_all()?.to_vec1::<f32>()?;
    let b2_flat = b2_chk.as_tensor().flatten_all()?.to_vec1::<f32>()?;
    let checksum = checksum_slice(&w1_flat)
        + checksum_slice(&b1_flat)
        + checksum_slice(&w2_flat)
        + checksum_slice(&b2_flat);

    // Timed training loop
    let w1 = Var::from_tensor(&Tensor::from_vec(
        make_f32(d_in * h, 17, 11, 1024, 512.0, 0.002),
        (d_in, h),
        dev,
    )?)?;
    let b1 = Var::from_tensor(&Tensor::from_vec(
        make_f32(h, 13, 3, 256, 128.0, 0.005),
        h,
        dev,
    )?)?;
    let w2 = Var::from_tensor(&Tensor::from_vec(
        make_f32(h * d_out, 23, 5, 1024, 512.0, 0.002),
        (h, d_out),
        dev,
    )?)?;
    let b2 = Var::from_tensor(&Tensor::from_vec(
        make_f32(d_out, 19, 1, 256, 128.0, 0.005),
        d_out,
        dev,
    )?)?;
    let mut opt = candle_nn::AdamW::new(
        vec![w1.clone(), b1.clone(), w2.clone(), b2.clone()],
        params,
    )?;

    let med_us = bench_median_us(samples_n, inner, || {
        let h1 = x
            .matmul(w1.as_tensor())
            .unwrap()
            .broadcast_add(b1.as_tensor())
            .unwrap()
            .relu()
            .unwrap();
        let pred = h1
            .matmul(w2.as_tensor())
            .unwrap()
            .broadcast_add(b2.as_tensor())
            .unwrap();
        let diff = pred.sub(&y).unwrap();
        let loss = diff.sqr().unwrap().mean_all().unwrap();
        opt.backward_step(&loss).unwrap();
        black_box(loss.to_scalar::<f32>().unwrap());
    });

    let shape = format!("{}x{}->{}->{}", b, d_in, h, d_out);
    let regime = if b <= 32 { "L1/L2 (1T)" } else { "L2 (1T)" };
    print_result(op, &shape, regime, med_us, checksum);
    Ok(())
}

fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu;
    let n512 = 512usize;
    let len512 = n512 * n512;
    let n256 = 256usize;
    let len256 = n256 * n256;
    let n64 = 64usize;
    let len64 = n64 * n64;

    let a512 = Tensor::from_vec(make_f32(len512, 31, 7, 1024, 512.0, 0.001), (n512, n512), &dev)?;
    let b512 = Tensor::from_vec(make_f32(len512, 17, 11, 1024, 512.0, 0.001), (n512, n512), &dev)?;
    let bias512 = Tensor::from_vec(make_f32(n512, 13, 3, 256, 128.0, 0.01), n512, &dev)?;
    let a64 = Tensor::from_vec(make_f32(len64, 31, 7, 1024, 512.0, 0.002), (n64, n64), &dev)?;
    let b64 = Tensor::from_vec(make_f32(len64, 17, 11, 1024, 512.0, 0.002), (n64, n64), &dev)?;
    let a256 = Tensor::from_vec(make_f32(len256, 31, 7, 1024, 512.0, 0.001), (n256, n256), &dev)?;
    let b256 = Tensor::from_vec(make_f32(len256, 17, 11, 1024, 512.0, 0.001), (n256, n256), &dev)?;

    // 1. add_contig_262k
    let chk = checksum_slice(&a512.add(&b512)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 40, || {
        let out = a512.add(&b512).unwrap();
        black_box(out);
    });
    print_result("add_contig_262k", "512x512 f32", "memory/elemwise (1T)", us, chk);

    // 2. add_bias_512
    let chk = checksum_slice(&a512.broadcast_add(&bias512)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 40, || {
        let out = a512.broadcast_add(&bias512).unwrap();
        black_box(out);
    });
    print_result("add_bias_512", "512x512 + 512 f32", "memory/broadcast (1T)", us, chk);

    // 3. exp_262k
    let chk = checksum_slice(&a512.exp()?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 10, || {
        let out = a512.exp().unwrap();
        black_box(out);
    });
    print_result("exp_262k", "512x512 f32", "compute/transcendental (1T)", us, chk);

    // 4. sum_axis0_512
    let chk = checksum_slice(&a512.sum(0)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 40, || {
        let out = a512.sum(0).unwrap();
        black_box(out);
    });
    print_result("sum_axis0_512", "512x512 -> 512 f32", "memory/reduce-col (1T)", us, chk);

    // 5. relu_262k
    let chk = checksum_slice(&a512.relu()?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 40, || {
        let out = a512.relu().unwrap();
        black_box(out);
    });
    print_result("relu_262k", "512x512 f32", "memory/activation (1T)", us, chk);

    // 6. softmax_512
    let chk = checksum_slice(&nn_ops::softmax(&a512, 1)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 10, || {
        let out = nn_ops::softmax(&a512, 1).unwrap();
        black_box(out);
    });
    print_result("softmax_512", "512x512 f32", "compute/softmax (1T)", us, chk);

    // 7. matmul_64
    let chk = checksum_slice(&a64.matmul(&b64)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(21, 50, || {
        let out = a64.matmul(&b64).unwrap();
        black_box(out);
    });
    print_result("matmul_64", "64x64 f32", "compute/gemm-L1 (1T)", us, chk);

    // 8. matmul_256
    let chk = checksum_slice(&a256.matmul(&b256)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(15, 5, || {
        let out = a256.matmul(&b256).unwrap();
        black_box(out);
    });
    print_result("matmul_256", "256x256 f32", "compute/gemm-L2 (1T)", us, chk);

    // 9. matmul_512
    let chk = checksum_slice(&a512.matmul(&b512)?.flatten_all()?.to_vec1::<f32>()?);
    let us = bench_median_us(11, 2, || {
        let out = a512.matmul(&b512).unwrap();
        black_box(out);
    });
    print_result("matmul_512", "512x512 f32", "compute/gemm-L3 (1T)", us, chk);

    // 10-11. Full MLP training steps (2-layer ReLU MLP + MSE + AdamW)
    run_mlp_train(&dev, "mlp_train_b32_h64", 32, 64, 64, 16, 21, 20)?;
    run_mlp_train(&dev, "mlp_train_b64_h128", 64, 128, 128, 32, 15, 5)?;

    Ok(())
}
