//! GhostZero v1.0.0 Native Robotics LiDAR / RGB-D GPU CLI (DX12 / Vulkan / Metal via wgpu)

mod gpu_engine;
mod receipts;

use clap::{Parser, Subcommand};
use gpu_engine::{save_error_compare_png, save_rgba_png, GpuEngine};
use receipts::{
    generate_proof_card_svg, seal_and_write_receipt, verify_receipt_file, BenchReceipt, ModeMetrics, WinsSummary,
};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "ghostzero", version = "1.0.0", about = "Zero-neural-weight Active Solid-State LiDAR & RGB-D Perception Engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show detected hardware GPU adapter, backend, and 10 ns timestamp query support
    Info,
    /// Run live bare-metal GPU benchmark vs Joint-Bilateral & SE(3) Ego-Warp against exact 3D ground truth
    Bench {
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 12)]
        frames: u32,
        #[arg(long, default_value = "bench_out")]
        out_dir: PathBuf,
        #[arg(long)]
        brief: bool,
    },
    /// Verify a canonical SHA-256 hardware benchmark receipt offline
    VerifyReceipt {
        receipt_path: PathBuf,
        #[arg(long)]
        brief: bool,
    },
}

fn eval_sequence(
    pred_seq: &[Vec<[f32; 4]>], // [final_z, hl, was_ghost, is_dyn]
    gt_seq: &[Vec<[f32; 4]>],   // [gt_z, gt_oid, gt_is_ghost, gt_nx]
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut sq_err = 0.0f64;
    let mut n_tot = 0.0f64;
    let mut dis_sum = 0.0f64;
    let mut dis_cnt = 0.0f64;
    let mut fly_hit = 0.0f64;
    let mut fly_cnt = 0.0f64;
    let mut pole_sum = 0.0f64;
    let mut pole_cnt = 0.0f64;
    let mut ghost_sum = 0.0f64;
    let mut ghost_cnt = 0.0f64;
    let mut road_sum = 0.0f64;
    let mut road_cnt = 0.0f64;
    let mut tp = 0u64;
    let mut fp = 0u64;
    let mut fn_ = 0u64;

    for t in 2..gt_seq.len() {
        let p = &pred_seq[t];
        let g = &gt_seq[t];
        let gp = &gt_seq[t - 1];
        for i in 0..g.len() {
            let err = (p[i][0] - g[i][0]).abs() as f64;
            let oid = g[i][1].round() as u32;
            let oid_prev = gp[i][1].round() as u32;
            let is_g = g[i][2] > 0.5;
            let pred_g = p[i][2] > 0.5;

            sq_err += err * err;
            n_tot += 1.0;

            if oid_prev == 7 && oid != 7 {
                dis_sum += err;
                dis_cnt += 1.0;
            }
            if oid == 6 || oid == 7 {
                if err > 0.25 {
                    fly_hit += 1.0;
                }
                fly_cnt += 1.0;
            }
            if oid == 6 {
                pole_sum += err;
                pole_cnt += 1.0;
            }
            if is_g {
                ghost_sum += err;
                ghost_cnt += 1.0;
            }
            if oid == 1 {
                road_sum += err;
                road_cnt += 1.0;
            }
            if pred_g && is_g {
                tp += 1;
            } else if pred_g && !is_g {
                fp += 1;
            } else if !pred_g && is_g {
                fn_ += 1;
            }
        }
    }

    let rmse_cm = (sq_err / n_tot.max(1.0)).sqrt() * 100.0;
    let dis_cm = if dis_cnt > 0.0 { (dis_sum / dis_cnt) * 100.0 } else { 0.0 };
    let fly_pct = if fly_cnt > 0.0 { (fly_hit / fly_cnt) * 100.0 } else { 0.0 };
    let pole_cm = if pole_cnt > 0.0 { (pole_sum / pole_cnt) * 100.0 } else { 0.0 };
    let ghost_cm = if ghost_cnt > 0.0 { (ghost_sum / ghost_cnt) * 100.0 } else { 0.0 };
    let road_cm = if road_cnt > 0.0 { (road_sum / road_cnt) * 100.0 } else { 0.0 };
    let f1 = (2.0 * tp as f64) / ((2 * tp + fp + fn_).max(1) as f64);
    (rmse_cm, dis_cm, fly_pct, pole_cm, ghost_cm, road_cm, f1)
}

fn r2(v: f64) -> f64 { (v * 100.0).round() / 100.0 }
fn r3(v: f64) -> f64 { (v * 1000.0).round() / 1000.0 }

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info => {
            let eng = GpuEngine::new(256, 144).expect("GPU init failed");
            println!(
                "ghostzero v1.0.0 | GPU: {} | Backend: {} | HardwareTimestamps: {} (period={:.2} ns)",
                eng.adapter_name, eng.backend_name, eng.has_timestamps, eng.timestamp_period_ns
            );
        }
        Cmd::VerifyReceipt { receipt_path, brief } => {
            match verify_receipt_file(&receipt_path) {
                Ok((valid, schema, rec, comp)) => {
                    let st = if valid { "VALID" } else { "INVALID" };
                    if brief {
                        println!("ghostzero verify-receipt | {} | {} | {}...", st, schema, &rec[..rec.len().min(16)]);
                    } else {
                        println!("status: {st}\nschema: {schema}\nrecorded: {rec}\ncomputed: {comp}");
                    }
                    if !valid {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("verify-receipt error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Cmd::Bench {
            width,
            height,
            frames,
            out_dir,
            brief,
        } => {
            let eng = GpuEngine::new(width, height).expect("GPU init failed");
            fs::create_dir_all(&out_dir).expect("create out_dir");

            if !brief {
                println!(
                    "GhostZero v1.0.0 Robotics GPU Benchmark | {} ({}) | {}x{} x {}f Blind SE(3)",
                    eng.adapter_name, eng.backend_name, width, height, frames
                );
            }

            // Warm up RDNA boost clocks cleanly (8 frames)
            eng.reset_temporal_state();
            for w in 0..8u32 {
                let _ = eng.render_frame(w, 4, w as f32, 0.20, 0);
            }

            let mode_defs: [(&str, u32); 5] = [
                ("0_raw_1pulse_lidar", 0),
                ("1_joint_bilateral_sdk", 1),
                ("2_temporal_se3_ego_warp", 2),
                ("3_ghostzero_passive_1pulse", 3),
                ("4_ghostzero_active_closed_loop", 4),
            ];

            let px_total = (width as f64) * (height as f64);
            let show_frame = (frames - 3).max(2);
            let mut mode_metrics = Vec::new();
            let mut jb_err_img: Option<Vec<[f32; 4]>> = None;
            let mut gz_err_img: Option<Vec<[f32; 4]>> = None;

            for (name, mid) in mode_defs {
                eng.reset_temporal_state();
                let mut pred_seq = Vec::with_capacity(frames as usize);
                let mut gt_seq = Vec::with_capacity(frames as usize);
                let mut total_pulses: u64 = 0;
                let mut s_ms_sum = 0.0f64;
                let mut g_ms_sum = 0.0f64;
                let mut steady = 0u32;
                let mut p_skip: f32 = 0.22;

                for t in 0..frames {
                    let fr = eng.render_frame(t, mid, t as f32, p_skip, 0);
                    total_pulses += fr.total_pulses as u64;
                    if mid == 4 && fr.calm_px > 100 {
                        let extra = 3.0 * (fr.disocc_px as f32) + 1.0 * (fr.edge_px as f32);
                        p_skip = ((extra / (fr.calm_px as f32)) * 1.18).clamp(0.04, 0.55);
                    }
                    if t >= 2 {
                        s_ms_sum += fr.sensor_ms;
                        g_ms_sum += fr.ghostzero_ms;
                        steady += 1;
                    }
                    if t == show_frame {
                        save_rgba_png(&out_dir.join(format!("{name}.png")), width, height, &fr.rgba).unwrap();
                        if mid == 0 {
                            let gt_rgba = eng.render_view_only(t, 5, t as f32, 0);
                            save_rgba_png(&out_dir.join("gt_depth.png"), width, height, &gt_rgba).unwrap();
                        } else if mid == 1 {
                            jb_err_img = Some(eng.render_view_only(t, 1, t as f32, 1));
                        } else if mid == 4 {
                            // Capture rich Ghost-Sensor visual telemetry on the exact showcase frame (zero state mutation!)
                            gz_err_img = Some(eng.render_view_only(t, 4, t as f32, 1));
                            let bm = eng.render_view_only(t, 4, t as f32, 2);
                            save_rgba_png(&out_dir.join("ghostzero_active_beam_map.png"), width, height, &bm).unwrap();
                            let gm = eng.render_view_only(t, 4, t as f32, 3);
                            save_rgba_png(&out_dir.join("ghostzero_ghost_mask.png"), width, height, &gm).unwrap();
                            let s3 = eng.render_view_only(t, 4, t as f32, 4);
                            save_rgba_png(&out_dir.join("ghostzero_shaded_3d.png"), width, height, &s3).unwrap();
                        }
                    }
                    pred_seq.push(fr.depth_meta);
                    gt_seq.push(fr.gt_meta);
                }

                let (rmse, dis, fly, pole, ghost, road, f1) = eval_sequence(&pred_seq, &gt_seq);
                let mean_pulses = (total_pulses as f64) / (px_total * (frames as f64));
                let s_ms = s_ms_sum / (steady.max(1) as f64);
                let g_ms = g_ms_sum / (steady.max(1) as f64);
                let tot_ms = s_ms + g_ms;
                let fps = 1000.0 / tot_ms.max(0.01);

                let mm = ModeMetrics {
                    name: name.to_string(),
                    mean_pulses: (mean_pulses * 10000.0).round() / 10000.0,
                    rmse_cm: r2(rmse),
                    disocc_mae_cm: r2(dis),
                    flying_pixel_pct: r2(fly),
                    thin_pole_mae_cm: r2(pole),
                    ghost_surface_mae_cm: r2(ghost),
                    grazing_road_mae_cm: r2(road),
                    ghost_f1: r3(f1),
                    sensor_ms: r3(s_ms),
                    ghostzero_ms: r3(g_ms),
                    total_ms: r3(tot_ms),
                    fps: (fps * 10.0).round() / 10.0,
                };
                if !brief {
                    println!(
                        "  {:32} | pulse={:.4} | RMSE={:6.2}cm | Disocc={:6.2}cm | Fly={:5.2}% | Pole={:5.2}cm | Ghost={:6.2}cm (F1={:.3}) | Road={:5.2}cm | Filter={:.2}ms ({:.1} FPS)",
                        mm.name, mm.mean_pulses, mm.rmse_cm, mm.disocc_mae_cm, mm.flying_pixel_pct, mm.thin_pole_mae_cm, mm.ghost_surface_mae_cm, mm.ghost_f1, mm.grazing_road_mae_cm, mm.ghostzero_ms, mm.fps
                    );
                }
                mode_metrics.push(mm);
            }

            if let (Some(jb_e), Some(gz_e)) = (&jb_err_img, &gz_err_img) {
                save_error_compare_png(&out_dir.join("error_compare_1p5m.png"), width, height, jb_e, gz_e).unwrap();
            }

            let jb = &mode_metrics[1];
            let gz = &mode_metrics[4];
            let wins = WinsSummary {
                rmse_reduction_x: r2(jb.rmse_cm / gz.rmse_cm.max(0.1)),
                ghost_error_reduction_x: r2(jb.ghost_surface_mae_cm / gz.ghost_surface_mae_cm.max(0.1)),
                disocc_reduction_x: r2(jb.disocc_mae_cm / gz.disocc_mae_cm.max(0.1)),
                flying_pixel_cut_pct: r2((1.0 - gz.flying_pixel_pct / jb.flying_pixel_pct.max(1e-6)) * 100.0),
                pole_error_cut_pct: r2((1.0 - gz.thin_pole_mae_cm / jb.thin_pole_mae_cm.max(1e-6)) * 100.0),
                road_error_cut_pct: r2((1.0 - gz.grazing_road_mae_cm / jb.grazing_road_mae_cm.max(1e-6)) * 100.0),
                blind_ghost_f1: gz.ghost_f1,
                ghostzero_mean_pulses: gz.mean_pulses,
                ghostzero_ms: gz.ghostzero_ms,
                ghostzero_total_ms: gz.total_ms,
                ghostzero_fps: gz.fps,
            };

            let mut receipt = BenchReceipt {
                schema_version: "ghostzero.gpu_bench.v1".to_string(),
                version: "1.0.0".to_string(),
                gpu_adapter: eng.adapter_name.clone(),
                gpu_backend: eng.backend_name.clone(),
                timestamp_source: if eng.has_timestamps { "gpu_hardware_query".to_string() } else { "host_wall_clock".to_string() },
                width,
                height,
                frames,
                neural_weights_mb: 0.0,
                world_hash_mb: 1.0,
                blind_zero_oracle: true,
                modes: mode_metrics,
                wins_vs_bilateral: wins,
                sha256: None,
            };

            let rec_path = out_dir.join("ghostzero_gpu_bench_receipt.json");
            let sha = seal_and_write_receipt(&mut receipt, &rec_path).expect("seal receipt");
            let card_svg = generate_proof_card_svg(&receipt);
            fs::write(out_dir.join("ghostzero_gpu_proof_card.svg"), card_svg).expect("write proof card");

            println!(
                "ghostzero bench v1.0 | {} ({}) | {}x{}x{}f | RMSE {:.1}x | Ghost {:.1}x (F1={:.3}) | Disocc {:.1}x | Fly -{:.1}% | Filter {:.2} ms ({:.1} FPS) | pulse={:.4} | sha256={}...",
                receipt.gpu_adapter,
                receipt.gpu_backend,
                width,
                height,
                frames,
                receipt.wins_vs_bilateral.rmse_reduction_x,
                receipt.wins_vs_bilateral.ghost_error_reduction_x,
                receipt.wins_vs_bilateral.blind_ghost_f1,
                receipt.wins_vs_bilateral.disocc_reduction_x,
                receipt.wins_vs_bilateral.flying_pixel_cut_pct,
                receipt.wins_vs_bilateral.ghostzero_ms,
                receipt.wins_vs_bilateral.ghostzero_fps,
                receipt.wins_vs_bilateral.ghostzero_mean_pulses,
                &sha[..16]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_receipt_canonical_seal_and_tamper_rejection() {
        let mut r = BenchReceipt {
            schema_version: "ghostzero.gpu_bench.v1".to_string(),
            version: "1.0.0".to_string(),
            gpu_adapter: "TestGPU".to_string(),
            gpu_backend: "Dx12".to_string(),
            timestamp_source: "gpu_hardware_query".to_string(),
            width: 160,
            height: 90,
            frames: 4,
            neural_weights_mb: 0.0,
            world_hash_mb: 1.0,
            blind_zero_oracle: true,
            modes: vec![],
            wins_vs_bilateral: WinsSummary {
                rmse_reduction_x: 4.0,
                ghost_error_reduction_x: 30.0,
                disocc_reduction_x: 3.5,
                flying_pixel_cut_pct: 50.0,
                pole_error_cut_pct: 28.0,
                road_error_cut_pct: 40.0,
                blind_ghost_f1: 0.88,
                ghostzero_mean_pulses: 0.985,
                ghostzero_ms: 2.1,
                ghostzero_total_ms: 3.2,
                ghostzero_fps: 312.5,
            },
            sha256: None,
        };
        let p = std::env::temp_dir().join("ghostzero_unit_receipt.json");
        let sha = seal_and_write_receipt(&mut r, &p).unwrap();
        assert_eq!(sha.len(), 64);
        let (ok, _, _, _) = verify_receipt_file(&p).unwrap();
        assert!(ok);
        let tampered = fs::read_to_string(&p).unwrap().replace("30.0", "99.9");
        fs::write(&p, tampered).unwrap();
        let (ok2, _, _, _) = verify_receipt_file(&p).unwrap();
        assert!(!ok2);
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn test_gpu_shaders_compile_and_enforce_iec_pulse_cap() {
        let eng = GpuEngine::new(160, 90).expect("GPU adapter required");
        eng.reset_temporal_state();
        let mut p_skip = 0.22f32;
        let mut total_pulses = 0u64;
        for t in 0..6u32 {
            let fr = eng.render_frame(t, 4, t as f32, p_skip, 0);
            total_pulses += fr.total_pulses as u64;
            if fr.calm_px > 50 {
                let extra = 3.0 * (fr.disocc_px as f32) + 1.0 * (fr.edge_px as f32);
                p_skip = ((extra / (fr.calm_px as f32)) * 1.18).clamp(0.04, 0.55);
            }
            for dm in &fr.depth_meta {
                assert!(dm[0].is_finite() && dm[0] > 0.05, "Invalid depth output!");
            }
        }
        let mean_p = (total_pulses as f64) / (160.0 * 90.0 * 6.0);
        println!("test_ghostzero_gpu mean_pulses={mean_p:.4}");
        assert!(mean_p <= 1.005, "IEC pulse cap exceeded: {mean_p}");
    }
}
