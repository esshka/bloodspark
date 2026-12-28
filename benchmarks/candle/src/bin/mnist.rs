//! G3.2 / S3.2.2: Rust `candle` 5-epoch MNIST 784->128->10 MLP Benchmark (1T)
//!
//! Matches `examples/mnist.blood` identically:
//!   - 60,000 train / 10,000 test raw IDX files from `data/mnist`
//!   - 784 -> 128 -> 10 ReLU MLP, fused cross_entropy, AdamW (lr=1e-3, wd=1e-4)
//!   - batch_size = 64, epochs = 5, deterministic SplitMix64 epoch shuffle

use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{loss as nn_loss, Optimizer, ParamsAdamW};
use std::env;
use std::fs;
use std::time::Instant;

fn read_be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn load_idx_images(path: &str) -> (usize, usize, Vec<f32>) {
    let raw = fs::read(path).expect("failed to read IDX images");
    assert_eq!(read_be_u32(&raw, 0), 2051);
    let count = read_be_u32(&raw, 4) as usize;
    let rows = read_be_u32(&raw, 8) as usize;
    let cols = read_be_u32(&raw, 12) as usize;
    let feat = rows * cols;
    let inv = 1.0f32 / 255.0;
    let pixels: Vec<f32> = raw[16..16 + count * feat]
        .iter()
        .map(|&p| (p as f32) * inv)
        .collect();
    (count, feat, pixels)
}

fn load_idx_labels(path: &str) -> Vec<u32> {
    let raw = fs::read(path).expect("failed to read IDX labels");
    assert_eq!(read_be_u32(&raw, 0), 2049);
    let count = read_be_u32(&raw, 4) as usize;
    raw[8..8 + count].iter().map(|&v| v as u32).collect()
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn shuffle_indices(perm: &mut [usize], state: &mut u64) {
    for i in (1..perm.len()).rev() {
        let r = (splitmix64_next(state) as usize) % (i + 1);
        perm.swap(i, r);
    }
}

fn init_normal(n: usize, scale: f32, state: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((splitmix64_next(state) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((splitmix64_next(state) >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32 * scale);
        if out.len() < n {
            out.push((r * theta.sin()) as f32 * scale);
        }
    }
    out
}

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = env::args().collect();
    let data_dir = args.get(1).map(|s| s.as_str()).unwrap_or("data/mnist");
    let epochs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let batch_size: usize = 64;
    let hidden: usize = 128;
    let classes: usize = 10;

    let (n_train, feat, train_x) = load_idx_images(&format!("{}/train-images-idx3-ubyte", data_dir));
    let train_y = load_idx_labels(&format!("{}/train-labels-idx1-ubyte", data_dir));
    let (n_test, _, test_x) = load_idx_images(&format!("{}/t10k-images-idx3-ubyte", data_dir));
    let test_y = load_idx_labels(&format!("{}/t10k-labels-idx1-ubyte", data_dir));

    let dev = Device::Cpu;
    let mut rng_state: u64 = 42;
    let w1 = Var::from_tensor(&Tensor::from_vec(
        init_normal(feat * hidden, (1.0f32 / feat as f32).sqrt(), &mut rng_state),
        (feat, hidden),
        &dev,
    )?)?;
    let b1 = Var::from_tensor(&Tensor::zeros(hidden, DType::F32, &dev)?)?;
    let w2 = Var::from_tensor(&Tensor::from_vec(
        init_normal(hidden * classes, (1.0f32 / hidden as f32).sqrt(), &mut rng_state),
        (hidden, classes),
        &dev,
    )?)?;
    let b2 = Var::from_tensor(&Tensor::zeros(classes, DType::F32, &dev)?)?;

    let mut opt = candle_nn::AdamW::new(
        vec![w1.clone(), b1.clone(), w2.clone(), b2.clone()],
        ParamsAdamW {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
        },
    )?;

    let mut perm: Vec<usize> = (0..n_train).collect();
    let mut bx_buf = vec![0.0f32; batch_size * feat];
    let mut by_buf = vec![0u32; batch_size];
    let test_x_t = Tensor::from_vec(test_x, (n_test, feat), &dev)?;

    let t0 = Instant::now();
    let mut last_correct: usize = 0;
    let mut shuffle_state: u64 = 42;

    for _ep in 0..epochs {
        shuffle_indices(&mut perm, &mut shuffle_state);
        let mut i = 0;
        while i < n_train {
            let bs = (n_train - i).min(batch_size);
            for r in 0..bs {
                let idx = perm[i + r];
                by_buf[r] = train_y[idx];
                bx_buf[r * feat..(r + 1) * feat]
                    .copy_from_slice(&train_x[idx * feat..(idx + 1) * feat]);
            }
            let bx = Tensor::from_slice(&bx_buf[..bs * feat], (bs, feat), &dev)?;
            let by = Tensor::from_slice(&by_buf[..bs], bs, &dev)?;

            let h1 = bx.matmul(w1.as_tensor())?.broadcast_add(b1.as_tensor())?.relu()?;
            let logits = h1.matmul(w2.as_tensor())?.broadcast_add(b2.as_tensor())?;
            let loss = nn_loss::cross_entropy(&logits, &by)?;
            opt.backward_step(&loss)?;
            i += bs;
        }

        // Held-out 10k test accuracy
        let h1 = test_x_t.matmul(w1.as_tensor())?.broadcast_add(b1.as_tensor())?.relu()?;
        let logits = h1.matmul(w2.as_tensor())?.broadcast_add(b2.as_tensor())?;
        let preds = logits.argmax(1)?.to_vec1::<u32>()?;
        last_correct = preds.iter().zip(test_y.iter()).filter(|(a, b)| a == b).count();
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let acc_pct = 100.0 * (last_correct as f64) / (n_test as f64);
    println!(
        "{{\"engine\":\"candle\",\"threads\":\"1T\",\"epochs\":{},\"elapsed_s\":{:.6},\"ms_per_epoch\":{:.3},\"test_acc_pct\":{:.2},\"correct\":{},\"total\":{}}}",
        epochs,
        elapsed_s,
        elapsed_s * 1000.0 / (epochs as f64),
        acc_pct,
        last_correct,
        n_test
    );
    Ok(())
}
