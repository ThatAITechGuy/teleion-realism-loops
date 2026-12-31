//! teleion-autolearn-moe-rs:
//! Zero-dependency Rust Autonomous Self-Learning Semi-Supervised Multi-Council MoE Engine.
//!
//! Combines:
//!   - 16-D Perceptual Reference Embeddings + Public-Domain Real-Photo Setpoint Matching
//!   - 3-Tier 18-Agency Multi-Council with Cross-Council Debate & Binding VETO Arbitration
//!   - Wave-25-Compatible 8-Expert Sparse Top-K MoE Weight Evolution (Gen 0 -> Gen 8)
//!     with Strictly Disjoint 4/6/4 Semi-Supervised Splitting, Automatic Atomic Rollback,
//!     SHA-256 Chain-Hashed JSONL Ledger, Signed Dossier, and 2x2 Held-Out Proof Sheet.

mod multi_council;
mod reference_embed;
mod self_learner;

use std::env;
use std::path::PathBuf;
use std::process;

use teleion_core::json::parse_json;
use teleion_core::png_io::ImageBuf;
use teleion_core::sha256::sha256_hex;

use multi_council::{
    build_signed_18_agency_dossier, evaluate_18_agency_council, verify_dossier_sha256,
    SplitAuditContext, VetoStatus,
};
use reference_embed::{
    build_reference_centroid, extract_optical_profile, match_against_centroid, RealPhotoSetpoints,
    EMBED_DIM,
};
use self_learner::{
    evaluate_atomic_rollback_gate, grade_image_with_genome_full, run_autonomous_self_learning,
    MoeRouterGenome, RollbackDecision, NUM_EXPERTS,
};

fn print_usage() {
    eprintln!(
        "teleion-autolearn-moe-rs v0.27.0 — Autonomous Semi-Supervised Multi-Council MoE Engine\n\n\
         USAGE:\n\
         \x20 teleion-autolearn-moe-rs --self-test\n\
         \x20 teleion-autolearn-moe-rs --run-autolearn --wave23-dir <DIR> --out-dir <DIR> [--setpoints-json <FILE>]"
    );
}

// =========================================================================
// Deterministic Synthetic Generators for --self-test
// =========================================================================

#[inline]
fn hash2d(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let xf = x - xi as f32;
    let yf = y - yi as f32;
    let ux = xf * xf * (3.0 - 2.0 * xf);
    let uy = yf * yf * (3.0 - 2.0 * yf);
    let n00 = hash2d(xi, yi, seed);
    let n10 = hash2d(xi + 1, yi, seed);
    let n01 = hash2d(xi, yi + 1, seed);
    let n11 = hash2d(xi + 1, yi + 1, seed);
    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    a + (b - a) * uy
}

fn fbm_noise(x: f32, y: f32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.50f32;
    let mut freq = 1.0f32;
    for oct in 0..5 {
        sum += amp * value_noise(x * freq, y * freq, seed.wrapping_add(oct * 97));
        freq *= 2.03;
        amp *= 0.52;
    }
    sum
}

/// High-craft photographic architectural mineral frame (natural OKLab chroma, multi-scale detail).
fn synth_photoreal_frame(seed: u32) -> ImageBuf {
    let w = 320usize;
    let h = 180usize;
    let mut img = ImageBuf::new(w, h);
    for y in 0..h {
        let ny = y as f32 / h as f32;
        for x in 0..w {
            let nx = x as f32 / w as f32;
            let xf = x as f32;
            let yf = y as f32;

            let dx1 = nx - 0.34;
            let dy1 = ny - 0.36;
            let r1 = (dx1 * dx1 + dy1 * dy1).sqrt();
            let ang1 = dy1.atan2(dx1);

            let dx2 = nx - 0.68;
            let dy2 = ny - 0.62;
            let r2 = (dx2 * dx2 + dy2 * dy2).sqrt();
            let ang2 = dy2.atan2(dx2);

            let ribs = (r1 * 26.0 + (ang1 * 5.0).sin() * 0.7).sin() * 0.11
                + (r2 * 20.0 + (ang2 * 4.0).cos() * 0.6).cos() * 0.09;
            let macro_n = fbm_noise(xf * 0.03, yf * 0.03, seed.wrapping_add(11));
            let meso_n = fbm_noise(xf * 0.12, yf * 0.12, seed.wrapping_add(47));
            let micro_n = hash2d(x as i32, y as i32, seed.wrapping_add(103));

            let sun = (-((nx - 0.33).powi(2) * 10.0 + (ny - 0.34).powi(2) * 14.0)).exp() * 0.52;
            let ground_shadow = (ny * 0.22).clamp(0.0, 0.22);
            let lum = (0.12 + 0.34 * macro_n + 0.18 * meso_n + 0.08 * micro_n + ribs + sun
                - ground_shadow)
                .clamp(0.02, 0.96);

            // Warm limestone highlights, cool mineral slate shadows (OKLab P90 ~ 0.05..0.09)
            let warm = (lum * 1.15).clamp(0.0, 1.0);
            let r = (lum * (0.94 + 0.14 * warm)).clamp(0.0, 1.0);
            let g = (lum * (0.96 + 0.05 * warm)).clamp(0.0, 1.0);
            let b = (lum * (1.06 - 0.14 * warm)).clamp(0.0, 1.0);
            img.set_rgb(x, y, [r, g, b]);
        }
    }
    img
}

/// Adversarial flat-shaded neon cartoon image (guaranteed VETOED by Council I & Council III).
fn synth_flat_neon_cartoon() -> ImageBuf {
    let w = 256usize;
    let h = 144usize;
    let mut img = ImageBuf::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let rgb = if y < h / 2 {
                if x < w / 2 {
                    [0.02, 0.98, 0.96]
                } else {
                    [0.98, 0.04, 0.88]
                }
            } else if x < w / 2 {
                [0.10, 0.98, 0.06]
            } else {
                [0.98, 0.94, 0.04]
            };
            img.set_rgb(x, y, rgb);
        }
    }
    img
}

fn run_self_test() -> Result<(), String> {
    println!("[SELF-TEST] teleion-autolearn-moe-rs v0.27.0");

    // 1. 16-D Perceptual Embedding & Reference Centroid Matcher
    let setpoints = RealPhotoSetpoints::builtin_calibrated();
    let anchors: Vec<_> = [11u32, 29, 53, 89]
        .iter()
        .enumerate()
        .map(|(i, &seed)| {
            let img = synth_photoreal_frame(seed);
            let lbl = format!("synth_anchor_{}.png", i);
            let h = sha256_hex(lbl.as_bytes());
            extract_optical_profile(&lbl, &h, &img, None, 320)
        })
        .collect();
    assert_eq!(anchors[0].raw_16.len(), EMBED_DIM);
    let centroid = build_reference_centroid(&anchors, setpoints);

    let photo_probe = synth_photoreal_frame(137);
    let photo_prof = extract_optical_profile("synth_photo_probe.png", "h_photo", &photo_probe, None, 320);
    let photo_match = match_against_centroid(&photo_prof, &centroid);

    let cartoon_probe = synth_flat_neon_cartoon();
    let cartoon_prof = extract_optical_profile("synth_neon_cartoon.png", "h_cartoon", &cartoon_probe, None, 320);
    let cartoon_match = match_against_centroid(&cartoon_prof, &centroid);

    if photo_match.cosine_similarity <= cartoon_match.cosine_similarity + 0.15 {
        return Err(format!(
            "16-D embedding failed to separate photo ({:.4}) vs cartoon ({:.4})",
            photo_match.cosine_similarity, cartoon_match.cosine_similarity
        ));
    }
    if photo_match.mahalanobis_z_rms >= cartoon_match.mahalanobis_z_rms {
        return Err(format!(
            "Mahalanobis z failed separation: photo={:.3} vs cartoon={:.3}",
            photo_match.mahalanobis_z_rms, cartoon_match.mahalanobis_z_rms
        ));
    }
    println!(
        "  [PASS] 16-D Reference Embedding: photo cos={:.4} (mahal_z={:.2}) vs cartoon cos={:.4} (mahal_z={:.2})",
        photo_match.cosine_similarity,
        photo_match.mahalanobis_z_rms,
        cartoon_match.cosine_similarity,
        cartoon_match.mahalanobis_z_rms
    );

    // 2. 3-Tier 18-Agency Multi-Council Arbitration & Binding VETO Enforcement
    let photo_verdict = evaluate_18_agency_council(photo_prof.clone(), &centroid, None);
    let cartoon_verdict = evaluate_18_agency_council(cartoon_prof.clone(), &centroid, None);

    let total_agencies: usize = photo_verdict.councils.iter().map(|c| c.agencies.len()).sum();
    if total_agencies != 18 {
        return Err(format!("Expected 18 agencies, found {}", total_agencies));
    }
    if photo_verdict.overall_verdict == VetoStatus::Vetoed || photo_verdict.consensus_score < 84.0 {
        return Err(format!(
            "Photoreal synthetic probe unexpectedly failed: {:.2} ({})",
            photo_verdict.consensus_score,
            photo_verdict.overall_verdict.as_str()
        ));
    }
    if cartoon_verdict.overall_verdict != VetoStatus::Vetoed || cartoon_verdict.veto_reasons.is_empty() {
        return Err("Adversarial flat neon cartoon was NOT vetoed by 18-Agency Council!".into());
    }
    println!(
        "  [PASS] 18-Agency Multi-Council: photo={:.2} ({}, std={:.2}, w={:.3}) | cartoon={:.2} ({}, vetoes={})",
        photo_verdict.consensus_score,
        photo_verdict.overall_verdict.as_str(),
        photo_verdict.inter_council_std,
        photo_verdict.consensus_confidence,
        cartoon_verdict.consensus_score,
        cartoon_verdict.overall_verdict.as_str(),
        cartoon_verdict.veto_reasons.len()
    );

    // 3. Wave 25 Genome Compatibility & Sparse Top-K Grading Parity
    let g0 = MoeRouterGenome::wave25_baseline();
    let (graded, act_pct) = grade_image_with_genome_full(&photo_probe, &g0);
    let pct_sum: f64 = act_pct.iter().sum();
    if (pct_sum - 100.0).abs() > 0.05 || graded.width != photo_probe.width {
        return Err(format!("MoE activation sum invalid: {:.4}", pct_sum));
    }
    let graded_prof = extract_optical_profile(
        "synth_photo_graded.png",
        "h_graded",
        &graded,
        Some(&photo_probe),
        320,
    );
    let graded_v = evaluate_18_agency_council(graded_prof, &centroid, None);
    let id_corr = graded_v.profile.identity_luma_corr.unwrap_or(0.0);
    if id_corr < 0.90 {
        return Err(format!("Wave 25 Gen 0 MoE identity correlation too low: {:.4}", id_corr));
    }
    let model_json = g0.to_json(&g0, 90.0, 89.5);
    let reparsed = parse_json(&model_json.to_json_pretty())?;
    let n_exp = reparsed
        .get("experts")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if n_exp != NUM_EXPERTS {
        return Err(format!("Exported genome JSON expected 8 experts, found {}", n_exp));
    }
    println!(
        "  [PASS] Wave 25 MoE Router Compatibility: 8 experts active sum={:.2}%, identity_corr={:.4}, graded_score={:.2}",
        pct_sum, id_corr, graded_v.consensus_score
    );

    // 4. Atomic Rollback Gate & C3_03_HeldOutOverfitGuard Verification
    let d_ok = evaluate_atomic_rollback_gate(88.0, 87.5, 0, 0, 89.2, 88.4, 0, 0);
    let d_reg = evaluate_atomic_rollback_gate(88.0, 87.5, 0, 0, 89.6, 87.2, 0, 0);
    let d_gap = evaluate_atomic_rollback_gate(88.0, 87.5, 0, 0, 92.4, 87.8, 0, 0);
    let d_veto = evaluate_atomic_rollback_gate(88.0, 87.5, 0, 0, 89.5, 88.5, 0, 1);
    if d_ok != RollbackDecision::Accepted
        || d_reg != RollbackDecision::RolledBack("HELDOUT_VALIDATION_REGRESSION")
        || d_gap != RollbackDecision::RolledBack("OVERFIT_GAP_BREACHED_C3_03")
        || d_veto != RollbackDecision::RolledBack("BINDING_VETO_TRIGGERED")
    {
        return Err("Atomic rollback gate failed one or more safety invariants!".into());
    }
    // Verify C3_03_HeldOutOverfitGuard emits binding VETO when split_ctx regresses
    let bad_split = SplitAuditContext {
        generation: 3,
        train_score: 94.0,
        heldout_score: 88.0, // gap = 6.0 > 3.5!
        baseline_train_score: 89.0,
        baseline_heldout_score: 88.5, // regressed!
        pseudo_labels_active: 3,
        unlabeled_pool_size: 6,
        rollbacks_triggered: 1,
    };
    let overfit_v = evaluate_18_agency_council(photo_prof.clone(), &centroid, Some(&bad_split));
    if overfit_v.overall_verdict != VetoStatus::Vetoed {
        return Err("C3_03_HeldOutOverfitGuard failed to VETO overfitted split context!".into());
    }
    println!(
        "  [PASS] Atomic Rollback & C3_03 Overfit Guard: accepted/regression/overfit/veto gates verified"
    );

    // 5. FIPS-180-4 Signed 18-Agency Dossier Roundtrip & Path-Leak Audit
    let ok_split = SplitAuditContext {
        generation: 8,
        train_score: 91.2,
        heldout_score: 90.4,
        baseline_train_score: 88.5,
        baseline_heldout_score: 88.0,
        pseudo_labels_active: 4,
        unlabeled_pool_size: 6,
        rollbacks_triggered: 1,
    };
    let (d_json, d_md, d_sig) = build_signed_18_agency_dossier(
        &centroid,
        &ok_split,
        &[photo_verdict.clone()],
        &[graded_v.clone()],
        &[photo_verdict.clone()],
        &[(graded_v.clone(), true, 0.91)],
        "autolearn_gen0_vs_gen8_proof.png",
        "evolved_moe_router_gen8.json",
        "autolearn_evolution_ledger.jsonl",
    );
    let parsed_d = parse_json(&d_json.to_json_pretty())?;
    if !verify_dossier_sha256(&parsed_d) {
        return Err("Signed 18-Agency dossier SHA-256 verification failed!".into());
    }
    let forbidden_home_prefix = ["/", "Users", "/"].concat();
    if d_json.to_json_pretty().contains(&forbidden_home_prefix)
        || d_md.contains(&forbidden_home_prefix)
    {
        return Err("Path leak check failed in synthetic dossier!".into());
    }
    println!(
        "  [PASS] Signed 18-Agency Dossier SHA-256 verified ({}..) & 0 home-path leaks",
        &d_sig[..16]
    );

    println!("[SELF-TEST] ALL 5 SUBSYSTEM GATES PASSED (100%)");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(2);
    }

    let mut do_self_test = false;
    let mut do_autolearn = false;
    let mut wave23_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut setpoints_json: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--self-test" => do_self_test = true,
            "--run-autolearn" => do_autolearn = true,
            "--wave23-dir" => {
                i += 1;
                if i < args.len() {
                    wave23_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--out-dir" => {
                i += 1;
                if i < args.len() {
                    out_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--setpoints-json" => {
                i += 1;
                if i < args.len() {
                    setpoints_json = Some(PathBuf::from(&args[i]));
                }
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    if do_self_test {
        if let Err(e) = run_self_test() {
            eprintln!("[SELF-TEST FAILED] {}", e);
            process::exit(1);
        }
    }

    if do_autolearn {
        let Some(w23) = wave23_dir else {
            eprintln!("Missing --wave23-dir <DIR>");
            process::exit(2);
        };
        let Some(od) = out_dir else {
            eprintln!("Missing --out-dir <DIR>");
            process::exit(2);
        };
        match run_autonomous_self_learning(&w23, &od, setpoints_json.as_deref()) {
            Ok(s) => {
                println!("==================================================================");
                println!("TELEION WAVE 27 AUTONOMOUS SEMI-SUPERVISED MOE EVOLUTION COMPLETE");
                println!("==================================================================");
                println!("Elapsed Time           : {:.2} s", s.elapsed_secs);
                println!("Real-Photo Setpoints   : {}", s.setpoints_source);
                println!(
                    "Train Score (Gen0->8)  : {:.3} -> {:.3} ({:+.3})",
                    s.train_gen0,
                    s.train_gen8,
                    s.train_gen8 - s.train_gen0
                );
                println!(
                    "Held-Out Evo (Gen0->8) : {:.3} -> {:.3} ({:+.3})",
                    s.heldout_gen0_evo,
                    s.heldout_gen8_evo,
                    s.heldout_gen8_evo - s.heldout_gen0_evo
                );
                println!(
                    "Held-Out 1280p FullRes : {:.2} -> {:.2} ({:+.2})",
                    s.heldout_gen0_fullres,
                    s.heldout_gen8_fullres,
                    s.heldout_gen8_fullres - s.heldout_gen0_fullres
                );
                println!(
                    "18-Agency Consensus    : std={:.3} | conf_w={:.4} | verdict={}",
                    s.heldout_inter_council_std,
                    s.heldout_consensus_conf,
                    s.overall_verdict.as_str()
                );
                println!(
                    "Pseudo-Labels Promoted : {}/{} (>=88.0 & std<=4.0)",
                    s.pseudo_labels_promoted, s.unlabeled_pool_size
                );
                println!(
                    "Accepted / Rollbacks   : {} accepted / {} rollbacks",
                    s.accepted_generations, s.rollbacks_triggered
                );
                println!("Ledger Chain Tip SHA256: {}", s.ledger_chain_tip_sha256);
                println!("Dossier SHA-256        : {}", s.dossier_sha256);
                println!("Proof Sheet SHA-256    : {}", s.proof_sheet_sha256);
            }
            Err(e) => {
                eprintln!("[AUTOLEARN FAILED] {}", e);
                process::exit(1);
            }
        }
    }
}
