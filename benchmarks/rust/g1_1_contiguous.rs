// G1.1 Contiguous / Strided Materialization Benchmark (Rust, max opt)
// Workloads (all deterministic, 1T, pre-allocated output buffer):
//   1. transpose_contig_512 : (512, 512) f32 transpose -> contiguous
//   2. slice_contig_512     : (512, 512) f32 row-step=2 slice -> contiguous
//   3. bcast_contig_512     : (512, 1) -> (512, 512) f32 broadcast -> contiguous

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
    acc
}

fn transpose_contig(src: &[f32], dst: &mut [f32], n: usize) {
    for i in 0..n {
        for j in 0..n {
            dst[i * n + j] = src[j * n + i];
        }
    }
}

fn slice_contig(src: &[f32], dst: &mut [f32], n: usize) {
    let rows = n / 2;
    for r in 0..rows {
        let s_off = (r * 2) * n;
        let d_off = r * n;
        dst[d_off..d_off + n].copy_from_slice(&src[s_off..s_off + n]);
    }
}

fn bcast_contig(col: &[f32], dst: &mut [f32], n: usize) {
    for r in 0..n {
        let v = col[r];
        let row = &mut dst[r * n..(r + 1) * n];
        row.fill(v);
    }
}

fn main() {
    let n: usize = 512;
    let total: usize = n * n;
    let samples_n: usize = 21;
    let inner_tr: usize = 15;
    let inner_sl: usize = 40;
    let inner_bc: usize = 40;

    let mat: Vec<f32> = (0..total)
        .map(|i| (((i * 31 + 7) % 1024) as f32 - 512.0) * 0.001_f32)
        .collect();
    let col: Vec<f32> = (0..n)
        .map(|i| (((i * 13 + 3) % 256) as f32 - 128.0) * 0.01_f32)
        .collect();
    let mut out: Vec<f32> = vec![0.0_f32; total];

    // --- 1. transpose_contig_512 ---
    transpose_contig(&mat, &mut out, n);
    let chk_tr = checksum_slice(&out[..total]);
    let mut ts_tr: Vec<u128> = Vec::with_capacity(samples_n);
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner_tr {
            transpose_contig(black_box(&mat), black_box(&mut out), n);
            let _ = black_box(out[0] + out[total - 1]);
        }
        ts_tr.push(t0.elapsed().as_nanos());
    }
    let med_tr_us = median_ns(ts_tr) as f64 / (inner_tr as f64 * 1000.0);

    // --- 2. slice_contig_512 ---
    slice_contig(&mat, &mut out[..total / 2], n);
    let chk_sl = checksum_slice(&out[..total / 2]);
    let mut ts_sl: Vec<u128> = Vec::with_capacity(samples_n);
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner_sl {
            slice_contig(black_box(&mat), black_box(&mut out[..total / 2]), n);
            let _ = black_box(out[0] + out[(total / 2) - 1]);
        }
        ts_sl.push(t0.elapsed().as_nanos());
    }
    let med_sl_us = median_ns(ts_sl) as f64 / (inner_sl as f64 * 1000.0);

    // --- 3. bcast_contig_512 ---
    bcast_contig(&col, &mut out, n);
    let chk_bc = checksum_slice(&out[..total]);
    let mut ts_bc: Vec<u128> = Vec::with_capacity(samples_n);
    for _ in 0..samples_n {
        let t0 = Instant::now();
        for _ in 0..inner_bc {
            bcast_contig(black_box(&col), black_box(&mut out), n);
            let _ = black_box(out[0] + out[total - 1]);
        }
        ts_bc.push(t0.elapsed().as_nanos());
    }
    let med_bc_us = median_ns(ts_bc) as f64 / (inner_bc as f64 * 1000.0);

    println!(
        "{{\"op\":\"transpose_contig_512\",\"median_us\":{:.6},\"checksum\":{}}}",
        med_tr_us, chk_tr
    );
    println!(
        "{{\"op\":\"slice_contig_512\",\"median_us\":{:.6},\"checksum\":{}}}",
        med_sl_us, chk_sl
    );
    println!(
        "{{\"op\":\"bcast_contig_512\",\"median_us\":{:.6},\"checksum\":{}}}",
        med_bc_us, chk_bc
    );
}
