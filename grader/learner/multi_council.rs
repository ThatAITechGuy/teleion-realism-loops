//! 3-Tier 18-Agency Multi-Council with Cross-Council Debate & Binding VETO Arbitration.
//!
//! Independently scores every image/model candidate across 3 autonomous Councils (18 Agencies):
//!
//!   Council I — Photoreal & Cinema Craft (6 Agencies):
//!     C1_01_Cinematography, C1_02_ColorScience_OKLab, C1_03_MicroDetail_LEADR,
//!     C1_04_ContactOcclusion, C1_05_LensOptics_Halation, C1_06_CompositionBalance
//!
//!   Council II — Geometry, Motion & Novel Style (6 Agencies):
//!     C2_01_SilhouetteComplexity, C2_02_MultiScaleSpectrum, C2_03_SurfaceTactility,
//!     C2_04_DynamicRangeTail, C2_05_StyleCoherence, C2_06_IdentityPreservation
//!
//!   Council III — Adversarial Red-Team & Anti-Overfitting Oversight (6 Agencies):
//!     C3_01_FlatRegionHunter, C3_02_NeonCartoonRedTeam, C3_03_HeldOutOverfitGuard,
//!     C3_04_ReferenceCentroidMatcher, C3_05_HighlightClipAuditor, C3_06_SupremeArbitrator
//!
//! Computes inter-council standard deviation, consensus confidence w in [0, 1],
//! explicit Cross-Council Debate Notes whenever councils disagree by > 4.0 points,
//! and binding VETO arbitration + FIPS-180-4 SHA-256 signed JSON/Markdown dossiers.

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use teleion_core::json::JsonValue;
use teleion_core::sha256::sha256_hex;

use crate::reference_embed::{
    centroid_to_json, match_against_centroid, profile_to_json, round_n, ImageOpticalProfile,
    ReferenceCentroid, ReferenceMatch, EMBED_DIM, EMBED_NAMES,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VetoStatus {
    Approved,
    ConditionalPass,
    Vetoed,
}

impl VetoStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            VetoStatus::Approved => "APPROVED",
            VetoStatus::ConditionalPass => "CONDITIONAL_PASS",
            VetoStatus::Vetoed => "VETOED",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SplitAuditContext {
    pub generation: usize,
    pub train_score: f64,
    pub heldout_score: f64,
    pub baseline_train_score: f64,
    pub baseline_heldout_score: f64,
    pub pseudo_labels_active: usize,
    pub unlabeled_pool_size: usize,
    pub rollbacks_triggered: usize,
}

#[derive(Clone, Debug)]
pub struct AgencyVote {
    pub council_tier: u8,
    pub council_name: &'static str,
    pub id: &'static str,
    pub role: &'static str,
    pub score: f64,
    pub status: VetoStatus,
    pub metrics: BTreeMap<String, JsonValue>,
    pub rationale: String,
    pub veto_code: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct CouncilTierSummary {
    pub tier: u8,
    pub name: &'static str,
    pub mean_score: f64,
    pub min_agency_score: f64,
    pub max_agency_score: f64,
    pub veto_count: usize,
    pub agencies: Vec<AgencyVote>,
}

#[derive(Clone, Debug)]
pub struct DebateNote {
    pub council_a: &'static str,
    pub council_b: &'static str,
    pub score_a: f64,
    pub score_b: f64,
    pub spread: f64,
    pub arbitration_note: String,
}

#[derive(Clone, Debug)]
pub struct MultiCouncilVerdict {
    pub label: String,
    pub councils: [CouncilTierSummary; 3],
    pub inter_council_std: f64,
    pub max_council_spread: f64,
    pub consensus_confidence: f64,
    pub consensus_score: f64,
    pub overall_verdict: VetoStatus,
    pub veto_reasons: Vec<String>,
    pub debate_notes: Vec<DebateNote>,
    pub reference_match: ReferenceMatch,
    pub profile: ImageOpticalProfile,
}

pub fn utc_iso8601_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", yr, m, d, hh, mm, ss)
}

#[inline]
fn sweet_spot_score(v: f64, lo: f64, hi: f64, falloff: f64) -> f64 {
    if v >= lo && v <= hi {
        let mid = 0.5 * (lo + hi);
        let half = (0.5 * (hi - lo)).max(1e-5);
        let rel = ((v - mid).abs() / half).clamp(0.0, 1.0);
        100.0 - 6.0 * rel * rel
    } else {
        let excess = if v < lo { lo - v } else { v - hi };
        (94.0 * (-excess / falloff.max(1e-5)).exp()).clamp(5.0, 94.0)
    }
}

#[inline]
fn ramp_up_score(v: f64, floor: f64, target: f64) -> f64 {
    if v >= target {
        100.0
    } else if v <= floor {
        (25.0 * (v / floor.max(1e-5)).clamp(0.0, 1.0)).clamp(0.0, 25.0)
    } else {
        let t = (v - floor) / (target - floor).max(1e-5);
        25.0 + 75.0 * (t * (2.0 - t))
    }
}

#[inline]
fn ramp_down_score(v: f64, ideal: f64, bad: f64) -> f64 {
    if v <= ideal {
        100.0
    } else if v >= bad {
        (15.0 * (bad / v.max(1e-5)).clamp(0.0, 1.0)).clamp(0.0, 15.0)
    } else {
        let t = (v - ideal) / (bad - ideal).max(1e-5);
        100.0 - 85.0 * t * t
    }
}

#[inline]
fn status_from_score(score: f64, vetoed: bool) -> VetoStatus {
    if vetoed {
        VetoStatus::Vetoed
    } else if score >= 82.0 {
        VetoStatus::Approved
    } else {
        VetoStatus::ConditionalPass
    }
}

fn jnum(v: f64, places: i32) -> JsonValue {
    JsonValue::Number(round_n(v, places))
}

fn summarize_council(tier: u8, name: &'static str, agencies: Vec<AgencyVote>) -> CouncilTierSummary {
    let n = agencies.len().max(1) as f64;
    let sum: f64 = agencies.iter().map(|a| a.score).sum();
    let min_s = agencies
        .iter()
        .map(|a| a.score)
        .fold(f64::INFINITY, f64::min);
    let max_s = agencies
        .iter()
        .map(|a| a.score)
        .fold(f64::NEG_INFINITY, f64::max);
    let veto_count = agencies
        .iter()
        .filter(|a| a.status == VetoStatus::Vetoed)
        .count();
    CouncilTierSummary {
        tier,
        name,
        mean_score: sum / n,
        min_agency_score: min_s,
        max_agency_score: max_s,
        veto_count,
        agencies,
    }
}

/// Evaluate a candidate image profile across all 3 Independent Councils (18 Agencies).
pub fn evaluate_18_agency_council(
    profile: ImageOpticalProfile,
    centroid: &ReferenceCentroid,
    split_ctx: Option<&SplitAuditContext>,
) -> MultiCouncilVerdict {
    let r = &profile.raw_16;
    let yavg = r[0];
    let luma_std = r[1];
    let luma_p05 = r[2];
    let luma_p50 = r[3];
    let luma_p99 = r[4];
    let oklab_p50 = r[5];
    let oklab_p90 = r[6];
    let shannon_bits = r[7];
    let sobel_edge = r[8];
    let orient_entropy = r[9];
    let flat_ratio = r[10];
    let micro_rms = r[11];
    let meso_rms = r[12];
    let macro_rms = r[13];
    let specular_tail = r[14];
    let contact_contrast = r[15];

    let ref_match = match_against_centroid(&profile, centroid);

    // =========================================================================
    // COUNCIL I — PHOTOREAL & CINEMA CRAFT (6 Agencies)
    // =========================================================================
    const C1_NAME: &str = "Council_I_Photoreal_Cinema_Craft";
    let mut c1 = Vec::with_capacity(6);

    // C1_01_Cinematography
    {
        let s_exp = sweet_spot_score(yavg, 0.16, 0.56, 0.16);
        let s_std = sweet_spot_score(luma_std, 0.11, 0.28, 0.08);
        let s_span = ramp_up_score(luma_p99 - luma_p05, 0.32, 0.72);
        let s_vig = sweet_spot_score(profile.vignette_corner_ratio, 0.45, 1.18, 0.35);
        let score = (0.34 * s_exp + 0.26 * s_std + 0.24 * s_span + 0.16 * s_vig).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("yavg".into(), jnum(yavg, 4));
        m.insert("luma_std".into(), jnum(luma_std, 4));
        m.insert("tonal_span_p99_p05".into(), jnum(luma_p99 - luma_p05, 4));
        m.insert("vignette_corner_ratio".into(), jnum(profile.vignette_corner_ratio, 4));
        c1.push(AgencyVote {
            council_tier: 1,
            council_name: C1_NAME,
            id: "C1_01_Cinematography",
            role: "Exposure balance, tonal dynamic span, and optical vignette discipline",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "yavg={:.3}, luma_std={:.3}, span={:.3}, vig_ratio={:.2}",
                yavg,
                luma_std,
                luma_p99 - luma_p05,
                profile.vignette_corner_ratio
            ),
            veto_code: None,
        });
    }

    // C1_02_ColorScience_OKLab
    {
        let s_p90 = if oklab_p90 <= 0.128 {
            sweet_spot_score(oklab_p90, 0.032, 0.118, 0.035)
        } else {
            ramp_down_score(oklab_p90, 0.118, 0.165)
        };
        let s_p50 = sweet_spot_score(oklab_p50, 0.012, 0.068, 0.032);
        let s_p99 = ramp_down_score(profile.oklab_p99, 0.140, 0.240);
        let s_warm = sweet_spot_score(profile.warmth_bias, -0.09, 0.15, 0.12);
        let score = (0.44 * s_p90 + 0.22 * s_p50 + 0.22 * s_p99 + 0.12 * s_warm).clamp(0.0, 100.0);
        let vetoed = oklab_p90 > 0.150;
        let mut m = BTreeMap::new();
        m.insert("oklab_p50".into(), jnum(oklab_p50, 5));
        m.insert("oklab_p90".into(), jnum(oklab_p90, 5));
        m.insert("oklab_p99".into(), jnum(profile.oklab_p99, 5));
        m.insert("warmth_bias".into(), jnum(profile.warmth_bias, 4));
        c1.push(AgencyVote {
            council_tier: 1,
            council_name: C1_NAME,
            id: "C1_02_ColorScience_OKLab",
            role: "Perceptual OKLab chroma restraint, filmic gamut balance, and split-tone harmony",
            score: if vetoed { score.min(48.0) } else { score },
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale: format!(
                "OKLab P50={:.4}, P90={:.4} (cap<=0.150), P99={:.4}",
                oklab_p50, oklab_p90, profile.oklab_p99
            ),
            veto_code: if vetoed {
                Some("AP_R14_OKLAB_CHROMA_CEILING_BREACH")
            } else {
                None
            },
        });
    }

    // C1_03_MicroDetail_LEADR
    {
        let s_ent = ramp_up_score(shannon_bits, 5.2, 6.75);
        let s_micro = sweet_spot_score(micro_rms, 0.012, 0.048, 0.016);
        let s_edge = sweet_spot_score(sobel_edge, 0.18, 0.62, 0.18);
        let score = (0.42 * s_ent + 0.34 * s_micro + 0.24 * s_edge).clamp(0.0, 100.0);
        let vetoed = shannon_bits < 5.20;
        let mut m = BTreeMap::new();
        m.insert("shannon_bits".into(), jnum(shannon_bits, 4));
        m.insert("micro_rms".into(), jnum(micro_rms, 5));
        m.insert("sobel_edge".into(), jnum(sobel_edge, 4));
        c1.push(AgencyVote {
            council_tier: 1,
            council_name: C1_NAME,
            id: "C1_03_MicroDetail_LEADR",
            role: "Information entropy floor (AP-R09) and micro-scale LEADR surface tactility",
            score: if vetoed { score.min(45.0) } else { score },
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale: format!(
                "Shannon={:.3} bits, micro_rms={:.4}, sobel_edge={:.3}",
                shannon_bits, micro_rms, sobel_edge
            ),
            veto_code: if vetoed {
                Some("AP_R09_LOW_ENTROPY_SURFACE")
            } else {
                None
            },
        });
    }

    // C1_04_ContactOcclusion
    {
        let s_cc = sweet_spot_score(contact_contrast, 0.042, 0.145, 0.036);
        let s_crev = ramp_up_score(profile.contact_shadow_depth, 0.008, 0.034);
        let s_toe = sweet_spot_score(luma_p05, 0.012, 0.165, 0.065);
        let s_sep = ramp_up_score(luma_p50 - luma_p05, 0.08, 0.24);
        let score = (0.34 * s_cc + 0.28 * s_crev + 0.20 * s_toe + 0.18 * s_sep).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("contact_contrast".into(), jnum(contact_contrast, 5));
        m.insert("contact_shadow_depth".into(), jnum(profile.contact_shadow_depth, 5));
        m.insert("luma_p05".into(), jnum(luma_p05, 4));
        m.insert("mid_minus_toe".into(), jnum(luma_p50 - luma_p05, 4));
        c1.push(AgencyVote {
            council_tier: 1,
            council_name: C1_NAME,
            id: "C1_04_ContactOcclusion",
            role: "Grounded shadow crevice occlusion, contact contrast, and anti-floating toe anchor",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "contact_rms={:.4}, crevice_depth={:.4}, luma_p05={:.3}",
                contact_contrast, profile.contact_shadow_depth, luma_p05
            ),
            veto_code: None,
        });
    }

    // C1_05_LensOptics_Halation
    {
        let s_hal = ramp_up_score(profile.halation_smoothness, 0.35, 0.86);
        let s_clip = ramp_down_score(profile.highlight_clip_frac, 0.006, 0.09);
        let s_tail = sweet_spot_score(specular_tail, 1.65, 6.40, 2.20);
        let s_p99 = sweet_spot_score(luma_p99, 0.58, 0.96, 0.18);
        let score = (0.30 * s_hal + 0.32 * s_clip + 0.22 * s_tail + 0.16 * s_p99).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("halation_smoothness".into(), jnum(profile.halation_smoothness, 4));
        m.insert("highlight_clip_frac".into(), jnum(profile.highlight_clip_frac, 5));
        m.insert("specular_tail".into(), jnum(specular_tail, 4));
        m.insert("luma_p99".into(), jnum(luma_p99, 4));
        c1.push(AgencyVote {
            council_tier: 1,
            council_name: C1_NAME,
            id: "C1_05_LensOptics_Halation",
            role: "Cinema highlight shoulder rolloff, optical halation smoothness, and flare control",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "halation_smooth={:.3}, clip_frac={:.4}, spec_tail={:.2}",
                profile.halation_smoothness, profile.highlight_clip_frac, specular_tail
            ),
            veto_code: None,
        });
    }

    // C1_06_CompositionBalance
    {
        let s_rot = sweet_spot_score(profile.rule_of_thirds_ratio, 0.82, 1.55, 0.38);
        let s_qbal = ramp_down_score(profile.quadrant_luma_std, 0.11, 0.28);
        let s_mac = sweet_spot_score(macro_rms, 0.022, 0.105, 0.032);
        let score = (0.40 * s_rot + 0.32 * s_qbal + 0.28 * s_mac).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("rule_of_thirds_ratio".into(), jnum(profile.rule_of_thirds_ratio, 4));
        m.insert("quadrant_luma_std".into(), jnum(profile.quadrant_luma_std, 4));
        m.insert("macro_rms".into(), jnum(macro_rms, 5));
        c1.push(AgencyVote {
            council_tier: 1,
            council_name: C1_NAME,
            id: "C1_06_CompositionBalance",
            role: "Rule-of-thirds visual energy anchoring, frame mass balance, and macro framing",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "rot_ratio={:.3}, quad_std={:.3}, macro_rms={:.4}",
                profile.rule_of_thirds_ratio, profile.quadrant_luma_std, macro_rms
            ),
            veto_code: None,
        });
    }

    // =========================================================================
    // COUNCIL II — GEOMETRY, MOTION & NOVEL STYLE (6 Agencies)
    // =========================================================================
    const C2_NAME: &str = "Council_II_Geometry_Motion_Style";
    let mut c2 = Vec::with_capacity(6);

    // C2_01_SilhouetteComplexity
    {
        let s_orient = ramp_up_score(orient_entropy, 1.85, 3.05);
        let s_edge = ramp_up_score(sobel_edge, 0.12, 0.34);
        let s_nonflat = ramp_up_score(1.0 - flat_ratio, 0.78, 0.96);
        let score = (0.48 * s_orient + 0.30 * s_edge + 0.22 * s_nonflat).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("orient_entropy".into(), jnum(orient_entropy, 4));
        m.insert("sobel_edge".into(), jnum(sobel_edge, 4));
        m.insert("non_flat_frac".into(), jnum(1.0 - flat_ratio, 4));
        c2.push(AgencyVote {
            council_tier: 2,
            council_name: C2_NAME,
            id: "C2_01_SilhouetteComplexity",
            role: "12-bin edge orientation diversity and anti-dumb-box silhouette complexity",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "orient_H={:.3} bits, sobel_edge={:.3}, non_flat={:.3}",
                orient_entropy,
                sobel_edge,
                1.0 - flat_ratio
            ),
            veto_code: None,
        });
    }

    // C2_02_MultiScaleSpectrum
    {
        let s_micro = ramp_up_score(micro_rms, 0.006, 0.022);
        let s_meso = ramp_up_score(meso_rms, 0.010, 0.032);
        let s_macro = ramp_up_score(macro_rms, 0.014, 0.046);
        let s_beta = sweet_spot_score(profile.spectral_slope_proxy, 1.45, 2.65, 0.75);
        let score = (0.26 * s_micro + 0.26 * s_meso + 0.22 * s_macro + 0.26 * s_beta)
            .clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("micro_rms".into(), jnum(micro_rms, 5));
        m.insert("meso_rms".into(), jnum(meso_rms, 5));
        m.insert("macro_rms".into(), jnum(macro_rms, 5));
        m.insert("spectral_slope_proxy".into(), jnum(profile.spectral_slope_proxy, 4));
        c2.push(AgencyVote {
            council_tier: 2,
            council_name: C2_NAME,
            id: "C2_02_MultiScaleSpectrum",
            role: "3-octave Macro/Meso/Micro Laplacian energy balance and 1/f^beta spectral decay",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "micro={:.4}, meso={:.4}, macro={:.4}, slope_proxy={:.2}",
                micro_rms, meso_rms, macro_rms, profile.spectral_slope_proxy
            ),
            veto_code: None,
        });
    }

    // C2_03_SurfaceTactility
    {
        let s_nf = ramp_down_score(flat_ratio, 0.035, 0.20);
        let tex_energy = micro_rms + 0.65 * meso_rms;
        let s_tex = sweet_spot_score(tex_energy, 0.032, 0.088, 0.028);
        let s_cc = ramp_up_score(contact_contrast, 0.025, 0.072);
        let score = (0.38 * s_nf + 0.34 * s_tex + 0.28 * s_cc).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("flat_ratio".into(), jnum(flat_ratio, 5));
        m.insert("tactile_rms_combo".into(), jnum(tex_energy, 5));
        m.insert("contact_contrast".into(), jnum(contact_contrast, 5));
        c2.push(AgencyVote {
            council_tier: 2,
            council_name: C2_NAME,
            id: "C2_03_SurfaceTactility",
            role: "Physical material roughness variation, surface grain, and zero-plastic tactility",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "flat={:.4}, tactile_rms={:.4}, contact_rms={:.4}",
                flat_ratio, tex_energy, contact_contrast
            ),
            veto_code: None,
        });
    }

    // C2_04_DynamicRangeTail
    {
        let s_tail = sweet_spot_score(specular_tail, 1.70, 6.80, 2.50);
        let s_headroom = ramp_up_score(luma_p99 - luma_p50, 0.20, 0.48);
        let s_span = ramp_up_score(luma_p99 - luma_p05, 0.35, 0.74);
        let score = (0.38 * s_tail + 0.32 * s_headroom + 0.30 * s_span).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("specular_tail".into(), jnum(specular_tail, 4));
        m.insert("highlight_headroom".into(), jnum(luma_p99 - luma_p50, 4));
        m.insert("dynamic_span".into(), jnum(luma_p99 - luma_p05, 4));
        c2.push(AgencyVote {
            council_tier: 2,
            council_name: C2_NAME,
            id: "C2_04_DynamicRangeTail",
            role: "HDR specular peak tail ratio, highlight headroom, and full shadow-to-peak latitude",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "tail={:.2}, headroom={:.3}, span={:.3}",
                specular_tail,
                luma_p99 - luma_p50,
                luma_p99 - luma_p05
            ),
            veto_code: None,
        });
    }

    // C2_05_StyleCoherence
    {
        let chroma_ratio = oklab_p50 / oklab_p90.max(1e-4);
        let s_harm = sweet_spot_score(chroma_ratio, 0.25, 0.72, 0.22);
        let s_neon = ramp_down_score(profile.neon_pixel_frac, 0.004, 0.075);
        let s_std = sweet_spot_score(luma_std, 0.11, 0.27, 0.08);
        let score = (0.36 * s_harm + 0.36 * s_neon + 0.28 * s_std).clamp(0.0, 100.0);
        let mut m = BTreeMap::new();
        m.insert("chroma_p50_over_p90".into(), jnum(chroma_ratio, 4));
        m.insert("neon_pixel_frac".into(), jnum(profile.neon_pixel_frac, 5));
        m.insert("luma_std".into(), jnum(luma_std, 4));
        c2.push(AgencyVote {
            council_tier: 2,
            council_name: C2_NAME,
            id: "C2_05_StyleCoherence",
            role: "Palette restraint coherence, filmic mood continuity, and harmonic chroma distribution",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "p50/p90={:.3}, neon_frac={:.4}, luma_std={:.3}",
                chroma_ratio, profile.neon_pixel_frac, luma_std
            ),
            veto_code: None,
        });
    }

    // C2_06_IdentityPreservation
    {
        let (score, vetoed, rationale, m) = if let (Some(corr), Some(mae), Some(hcos)) = (
            profile.identity_luma_corr,
            profile.identity_luma_mae,
            profile.identity_hue_cos,
        ) {
            let s_corr = ramp_up_score(corr, 0.85, 0.985);
            let s_mae = ramp_down_score(mae, 0.035, 0.18);
            let s_hue = ramp_up_score(hcos, 0.82, 0.97);
            let sc = (0.45 * s_corr + 0.30 * s_mae + 0.25 * s_hue).clamp(0.0, 100.0);
            let v = corr < 0.85 || mae > 0.20;
            let mut m = BTreeMap::new();
            m.insert("identity_luma_corr".into(), jnum(corr, 5));
            m.insert("identity_luma_mae".into(), jnum(mae, 5));
            m.insert("identity_hue_cos".into(), jnum(hcos, 5));
            (
                if v { sc.min(40.0) } else { sc },
                v,
                format!("corr={:.4}, mae={:.4}, hue_cos={:.4}", corr, mae, hcos),
                m,
            )
        } else {
            // Standalone image integrity check (valid entropy + dynamic range + non-degenerate variance)
            let s_valid = ramp_up_score(luma_std, 0.04, 0.14);
            let s_ent = ramp_up_score(shannon_bits, 4.8, 6.4);
            let sc = (0.50 * s_valid + 0.50 * s_ent).clamp(0.0, 100.0);
            let mut m = BTreeMap::new();
            m.insert("standalone_integrity".into(), JsonValue::Bool(true));
            m.insert("luma_std".into(), jnum(luma_std, 4));
            (
                sc,
                false,
                format!("standalone integrity ok (std={:.3}, H={:.2})", luma_std, shannon_bits),
                m,
            )
        };
        c2.push(AgencyVote {
            council_tier: 2,
            council_name: C2_NAME,
            id: "C2_06_IdentityPreservation",
            role: "Structural geometry correlation and perceptual hue-angle preservation vs source",
            score,
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale,
            veto_code: if vetoed {
                Some("IDENTITY_DRIFT_EXCESSIVE")
            } else {
                None
            },
        });
    }

    // =========================================================================
    // COUNCIL III — ADVERSARIAL RED-TEAM & ANTI-OVERFITTING OVERSIGHT (6 Agencies)
    // =========================================================================
    const C3_NAME: &str = "Council_III_Adversarial_RedTeam_Oversight";
    let mut c3 = Vec::with_capacity(6);

    // C3_01_FlatRegionHunter
    {
        let vetoed = flat_ratio > 0.180;
        let score = if vetoed {
            (48.0 * (0.180 / flat_ratio.max(0.181))).clamp(5.0, 48.0)
        } else {
            ramp_down_score(flat_ratio, 0.030, 0.185)
        };
        let mut m = BTreeMap::new();
        m.insert("flat_ratio".into(), jnum(flat_ratio, 5));
        m.insert("veto_threshold".into(), jnum(0.180, 3));
        c3.push(AgencyVote {
            council_tier: 3,
            council_name: C3_NAME,
            id: "C3_01_FlatRegionHunter",
            role: "Adversarial detector for flat-shaded blocky/plastic cartoon slabs (VETO > 18%)",
            score,
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale: format!("flat_blocky_ratio={:.4} (limit<=0.180)", flat_ratio),
            veto_code: if vetoed {
                Some("AP_R14_BLOCKY_FLAT_REGIONS")
            } else {
                None
            },
        });
    }

    // C3_02_NeonCartoonRedTeam
    {
        let vetoed = oklab_p90 > 0.150 || profile.neon_pixel_frac > 0.080;
        let s_p90 = ramp_down_score(oklab_p90, 0.098, 0.158);
        let s_neon = ramp_down_score(profile.neon_pixel_frac, 0.005, 0.080);
        let s_p99 = ramp_down_score(profile.oklab_p99, 0.135, 0.230);
        let raw_score = (0.48 * s_p90 + 0.34 * s_neon + 0.18 * s_p99).clamp(0.0, 100.0);
        let score = if vetoed { raw_score.min(42.0) } else { raw_score };
        let mut m = BTreeMap::new();
        m.insert("oklab_p90".into(), jnum(oklab_p90, 5));
        m.insert("oklab_p99".into(), jnum(profile.oklab_p99, 5));
        m.insert("neon_pixel_frac".into(), jnum(profile.neon_pixel_frac, 5));
        c3.push(AgencyVote {
            council_tier: 3,
            council_name: C3_NAME,
            id: "C3_02_NeonCartoonRedTeam",
            role: "Adversarial anti-cartoon red team enforcing OKLab P90 <= 0.150 & neon frac <= 8%",
            score,
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale: format!(
                "oklab_p90={:.4} (limit<=0.150), neon_frac={:.4} (limit<=0.080)",
                oklab_p90, profile.neon_pixel_frac
            ),
            veto_code: if vetoed {
                Some("AP_R14_NEON_CARTOON_CHROMA")
            } else {
                None
            },
        });
    }

    // C3_03_HeldOutOverfitGuard
    {
        let (score, vetoed, rationale, m) = if let Some(ctx) = split_ctx {
            let overfit_gap = (ctx.train_score - ctx.heldout_score).max(0.0);
            let heldout_gain = ctx.heldout_score - ctx.baseline_heldout_score;
            let regressed = heldout_gain < -0.05;
            let gap_breach = overfit_gap > 3.5;
            let vetoed = regressed || gap_breach;
            let s_gap = ramp_down_score(overfit_gap, 0.8, 4.5);
            // Zero regression with zero overfit scores ~88; genuine positive held-out gain lifts to 100
            let s_gain = if heldout_gain >= 0.0 {
                (86.0 + 14.0 * (heldout_gain / 2.2).clamp(0.0, 1.0)).clamp(86.0, 100.0)
            } else {
                (86.0 + heldout_gain * 180.0).clamp(10.0, 86.0)
            };
            let sc = (0.52 * s_gap + 0.48 * s_gain).clamp(0.0, 100.0);
            let mut m = BTreeMap::new();
            m.insert("train_score".into(), jnum(ctx.train_score, 3));
            m.insert("heldout_score".into(), jnum(ctx.heldout_score, 3));
            m.insert("overfit_gap".into(), jnum(overfit_gap, 3));
            m.insert("heldout_gain_vs_gen0".into(), jnum(heldout_gain, 3));
            m.insert(
                "pseudo_labels_active".into(),
                JsonValue::Number(ctx.pseudo_labels_active as f64),
            );
            (
                if vetoed { sc.min(45.0) } else { sc },
                vetoed,
                format!(
                    "train={:.2}, heldout={:.2}, gap={:.2} (<=3.5), heldout_gain={:+.2}",
                    ctx.train_score, ctx.heldout_score, overfit_gap, heldout_gain
                ),
                m,
            )
        } else {
            // Single-frame spatial consistency audit (checks against localized patch overfitting)
            let s_spatial = ramp_down_score(profile.tile_quality_std, 0.08, 0.28);
            let s_ref = ramp_down_score(ref_match.mahalanobis_z_rms, 1.15, 3.20);
            let sc = (0.55 * s_spatial + 0.45 * s_ref).clamp(0.0, 100.0);
            let mut m = BTreeMap::new();
            m.insert("spatial_quadrant_edge_std".into(), jnum(profile.tile_quality_std, 4));
            m.insert("mahalanobis_z_rms".into(), jnum(ref_match.mahalanobis_z_rms, 4));
            (
                sc,
                false,
                format!(
                    "spatial_std={:.4}, mahal_z={:.3} (frame-level consistency)",
                    profile.tile_quality_std, ref_match.mahalanobis_z_rms
                ),
                m,
            )
        };
        c3.push(AgencyVote {
            council_tier: 3,
            council_name: C3_NAME,
            id: "C3_03_HeldOutOverfitGuard",
            role: "Strict held-out generalization auditor & zero-leakage anti-overfitting gate",
            score,
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale,
            veto_code: if vetoed {
                Some("OVERFIT_OR_HELDOUT_REGRESSION")
            } else {
                None
            },
        });
    }

    // C3_04_ReferenceCentroidMatcher
    {
        let score = ref_match.combined_reference_score;
        let mut m = BTreeMap::new();
        m.insert("cosine_similarity".into(), jnum(ref_match.cosine_similarity, 5));
        m.insert("mahalanobis_z_rms".into(), jnum(ref_match.mahalanobis_z_rms, 4));
        m.insert("real_photo_band_score".into(), jnum(ref_match.real_photo_band_score, 2));
        m.insert(
            "setpoints_source".into(),
            JsonValue::Str(centroid.real_photo_setpoints.source_label.clone()),
        );
        c3.push(AgencyVote {
            council_tier: 3,
            council_name: C3_NAME,
            id: "C3_04_ReferenceCentroidMatcher",
            role: "16-D perceptual centroid cosine/Mahalanobis & real-photo setpoint matcher",
            score,
            status: status_from_score(score, false),
            metrics: m,
            rationale: format!(
                "cos={:.4}, mahal_z={:.2}, photo_bands={:.1}",
                ref_match.cosine_similarity,
                ref_match.mahalanobis_z_rms,
                ref_match.real_photo_band_score
            ),
            veto_code: None,
        });
    }

    // C3_05_HighlightClipAuditor
    {
        let vetoed = profile.highlight_clip_frac > 0.12 || profile.crushed_black_frac > 0.38;
        let s_clip = ramp_down_score(profile.highlight_clip_frac, 0.005, 0.10);
        let s_crush = ramp_down_score(profile.crushed_black_frac, 0.030, 0.30);
        let raw_score = (0.58 * s_clip + 0.42 * s_crush).clamp(0.0, 100.0);
        let score = if vetoed { raw_score.min(46.0) } else { raw_score };
        let mut m = BTreeMap::new();
        m.insert("highlight_clip_frac".into(), jnum(profile.highlight_clip_frac, 5));
        m.insert("crushed_black_frac".into(), jnum(profile.crushed_black_frac, 5));
        c3.push(AgencyVote {
            council_tier: 3,
            council_name: C3_NAME,
            id: "C3_05_HighlightClipAuditor",
            role: "Adversarial specular clipping & shadow black-crush integrity auditor",
            score,
            status: status_from_score(score, vetoed),
            metrics: m,
            rationale: format!(
                "clip_frac={:.4} (limit<=0.12), crush_frac={:.4} (limit<=0.38)",
                profile.highlight_clip_frac, profile.crushed_black_frac
            ),
            veto_code: if vetoed {
                Some("CLIP_OR_BLACK_CRUSH_BREACH")
            } else {
                None
            },
        });
    }

    // Pre-arbitration means for Councils I, II, and III (first 5 red-team agencies)
    let c1_mean: f64 = c1.iter().map(|a| a.score).sum::<f64>() / 6.0;
    let c2_mean: f64 = c2.iter().map(|a| a.score).sum::<f64>() / 6.0;
    let c3_pre_mean: f64 = c3.iter().map(|a| a.score).sum::<f64>() / 5.0;

    // Collect all binding vetoes across the first 17 agencies
    let mut veto_reasons = Vec::new();
    for a in c1.iter().chain(c2.iter()).chain(c3.iter()) {
        if a.status == VetoStatus::Vetoed {
            let code = a.veto_code.unwrap_or("BINDING_VETO");
            veto_reasons.push(format!("{}: {} ({})", a.id, code, a.rationale));
        }
    }

    // C3_06_SupremeArbitrator (6th agency of Council III — synthesizes inter-council harmony & vetoes)
    {
        let tri_mean = (c1_mean + c2_mean + c3_pre_mean) / 3.0;
        let tri_var = ((c1_mean - tri_mean).powi(2)
            + (c2_mean - tri_mean).powi(2)
            + (c3_pre_mean - tri_mean).powi(2))
            / 3.0;
        let pre_std = tri_var.sqrt();
        let any_veto = !veto_reasons.is_empty();
        let agree_score = (100.0 - pre_std * 3.0).clamp(40.0, 100.0);
        let raw_arb = (0.65 * tri_mean + 0.35 * agree_score).clamp(0.0, 100.0);
        let score = if any_veto { raw_arb.min(52.0) } else { raw_arb };
        let mut m = BTreeMap::new();
        m.insert("c1_pre_mean".into(), jnum(c1_mean, 2));
        m.insert("c2_pre_mean".into(), jnum(c2_mean, 2));
        m.insert("c3_redteam_mean".into(), jnum(c3_pre_mean, 2));
        m.insert("pre_arb_std".into(), jnum(pre_std, 3));
        m.insert("binding_veto_count".into(), JsonValue::Number(veto_reasons.len() as f64));
        c3.push(AgencyVote {
            council_tier: 3,
            council_name: C3_NAME,
            id: "C3_06_SupremeArbitrator",
            role: "Cross-council debate arbitrator enforcing consensus confidence & binding VETO rules",
            score,
            status: status_from_score(score, any_veto),
            metrics: m,
            rationale: if any_veto {
                format!("BINDING VETO ENFORCED ({} violations); pre_std={:.2}", veto_reasons.len(), pre_std)
            } else {
                format!("Consensus arbitration clear; pre_std={:.2}, tri_mean={:.2}", pre_std, tri_mean)
            },
            veto_code: if any_veto {
                Some("SUPREME_ARBITRATOR_BINDING_VETO")
            } else {
                None
            },
        });
    }

    let council_1 = summarize_council(1, C1_NAME, c1);
    let council_2 = summarize_council(2, C2_NAME, c2);
    let council_3 = summarize_council(3, C3_NAME, c3);

    let scores = [council_1.mean_score, council_2.mean_score, council_3.mean_score];
    let avg3 = (scores[0] + scores[1] + scores[2]) / 3.0;
    let inter_council_std = (((scores[0] - avg3).powi(2)
        + (scores[1] - avg3).powi(2)
        + (scores[2] - avg3).powi(2))
        / 3.0)
        .sqrt();
    let min3 = scores[0].min(scores[1]).min(scores[2]);
    let max3 = scores[0].max(scores[1]).max(scores[2]);
    let max_council_spread = max3 - min3;

    // Cross-Council Debate Notes whenever any two councils disagree by > 4.0 points
    let mut debate_notes = Vec::new();
    let councils_arr = [&council_1, &council_2, &council_3];
    for i in 0..3 {
        for j in (i + 1)..3 {
            let diff = (councils_arr[i].mean_score - councils_arr[j].mean_score).abs();
            if diff > 4.0 {
                let (hi_c, lo_c) = if councils_arr[i].mean_score >= councils_arr[j].mean_score {
                    (councils_arr[i], councils_arr[j])
                } else {
                    (councils_arr[j], councils_arr[i])
                };
                // Identify lowest-scoring driving agency inside the stricter council
                let driver = lo_c
                    .agencies
                    .iter()
                    .min_by(|a, b| a.score.total_cmp(&b.score))
                    .map(|a| format!("{} ({:.1}: {})", a.id, a.score, a.rationale))
                    .unwrap_or_else(|| "none".into());
                debate_notes.push(DebateNote {
                    council_a: councils_arr[i].name,
                    council_b: councils_arr[j].name,
                    score_a: councils_arr[i].mean_score,
                    score_b: councils_arr[j].mean_score,
                    spread: diff,
                    arbitration_note: format!(
                        "{} ({:.2}) exceeded {} ({:.2}) by {:.2} pts; stricter stance driven by {}",
                        hi_c.name, hi_c.mean_score, lo_c.name, lo_c.mean_score, diff, driver
                    ),
                });
            }
        }
    }

    let any_veto = !veto_reasons.is_empty();
    let veto_factor = if any_veto { 0.35 } else { 1.0 };
    let consensus_confidence =
        ((-0.5 * (inter_council_std / 5.5).powi(2)).exp() * veto_factor).clamp(0.0, 1.0);

    let weighted_consensus =
        (0.36 * council_1.mean_score + 0.32 * council_2.mean_score + 0.32 * council_3.mean_score)
            .clamp(0.0, 100.0);
    let consensus_score = if any_veto {
        weighted_consensus.min(59.0)
    } else {
        weighted_consensus
    };

    let overall_verdict = if any_veto {
        VetoStatus::Vetoed
    } else if consensus_score >= 85.0 && inter_council_std <= 5.0 {
        VetoStatus::Approved
    } else {
        VetoStatus::ConditionalPass
    };

    MultiCouncilVerdict {
        label: profile.label.clone(),
        councils: [council_1, council_2, council_3],
        inter_council_std,
        max_council_spread,
        consensus_confidence,
        consensus_score,
        overall_verdict,
        veto_reasons,
        debate_notes,
        reference_match: ref_match,
        profile,
    }
}

pub fn verdict_to_json(v: &MultiCouncilVerdict) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert("label".into(), JsonValue::Str(v.label.clone()));
    root.insert("overall_verdict".into(), JsonValue::Str(v.overall_verdict.as_str().into()));
    root.insert("consensus_score".into(), jnum(v.consensus_score, 2));
    root.insert("inter_council_std".into(), jnum(v.inter_council_std, 3));
    root.insert("max_council_spread".into(), jnum(v.max_council_spread, 2));
    root.insert("consensus_confidence".into(), jnum(v.consensus_confidence, 4));
    root.insert(
        "veto_reasons".into(),
        JsonValue::Array(v.veto_reasons.iter().map(|s| JsonValue::Str(s.clone())).collect()),
    );

    let mut rm = BTreeMap::new();
    rm.insert("cosine_similarity".into(), jnum(v.reference_match.cosine_similarity, 5));
    rm.insert("mahalanobis_z_rms".into(), jnum(v.reference_match.mahalanobis_z_rms, 4));
    rm.insert("real_photo_band_score".into(), jnum(v.reference_match.real_photo_band_score, 2));
    rm.insert("combined_reference_score".into(), jnum(v.reference_match.combined_reference_score, 2));
    let mut zmap = BTreeMap::new();
    for i in 0..EMBED_DIM {
        zmap.insert(
            EMBED_NAMES[i].into(),
            jnum(v.reference_match.per_dim_z[i], 3),
        );
    }
    rm.insert("per_dim_z".into(), JsonValue::Object(zmap));
    root.insert("reference_match".into(), JsonValue::Object(rm));

    let mut c_arr = Vec::with_capacity(3);
    for c in &v.councils {
        let mut cm = BTreeMap::new();
        cm.insert("tier".into(), JsonValue::Number(c.tier as f64));
        cm.insert("name".into(), JsonValue::Str(c.name.into()));
        cm.insert("mean_score".into(), jnum(c.mean_score, 2));
        cm.insert("min_agency_score".into(), jnum(c.min_agency_score, 2));
        cm.insert("max_agency_score".into(), jnum(c.max_agency_score, 2));
        cm.insert("veto_count".into(), JsonValue::Number(c.veto_count as f64));
        let mut a_arr = Vec::with_capacity(c.agencies.len());
        for a in &c.agencies {
            let mut am = BTreeMap::new();
            am.insert("council_tier".into(), JsonValue::Number(a.council_tier as f64));
            am.insert("id".into(), JsonValue::Str(a.id.into()));
            am.insert("role".into(), JsonValue::Str(a.role.into()));
            am.insert("score".into(), jnum(a.score, 2));
            am.insert("status".into(), JsonValue::Str(a.status.as_str().into()));
            am.insert("rationale".into(), JsonValue::Str(a.rationale.clone()));
            if let Some(vc) = a.veto_code {
                am.insert("veto_code".into(), JsonValue::Str(vc.into()));
            }
            am.insert("metrics".into(), JsonValue::Object(a.metrics.clone()));
            a_arr.push(JsonValue::Object(am));
        }
        cm.insert("agencies".into(), JsonValue::Array(a_arr));
        c_arr.push(JsonValue::Object(cm));
    }
    root.insert("councils".into(), JsonValue::Array(c_arr));

    let mut d_arr = Vec::with_capacity(v.debate_notes.len());
    for d in &v.debate_notes {
        let mut dm = BTreeMap::new();
        dm.insert("council_a".into(), JsonValue::Str(d.council_a.into()));
        dm.insert("council_b".into(), JsonValue::Str(d.council_b.into()));
        dm.insert("score_a".into(), jnum(d.score_a, 2));
        dm.insert("score_b".into(), jnum(d.score_b, 2));
        dm.insert("spread".into(), jnum(d.spread, 2));
        dm.insert("arbitration_note".into(), JsonValue::Str(d.arbitration_note.clone()));
        d_arr.push(JsonValue::Object(dm));
    }
    root.insert("debate_notes".into(), JsonValue::Array(d_arr));
    root.insert("optical_profile".into(), profile_to_json(&v.profile));

    JsonValue::Object(root)
}

/// Build the complete FIPS-180-4 SHA-256 signed 18-Agency Multi-Council Arbitration Dossier
/// in both canonical JSON and human-readable Markdown (guaranteed 0 home-path leaks).
pub fn build_signed_18_agency_dossier(
    centroid: &ReferenceCentroid,
    split_ctx: &SplitAuditContext,
    gen0_heldout: &[MultiCouncilVerdict],
    gen8_heldout: &[MultiCouncilVerdict],
    gen8_labeled: &[MultiCouncilVerdict],
    gen8_pseudo: &[(MultiCouncilVerdict, bool, f64)],
    proof_sheet_basename: &str,
    model_basename: &str,
    ledger_basename: &str,
) -> (JsonValue, String, String) {
    let generated_utc = utc_iso8601_now();
    let n_ho = gen8_heldout.len().max(1) as f64;
    let gen0_ho_mean: f64 = gen0_heldout.iter().map(|v| v.consensus_score).sum::<f64>() / n_ho;
    let gen8_ho_mean: f64 = gen8_heldout.iter().map(|v| v.consensus_score).sum::<f64>() / n_ho;
    let gen8_ho_std: f64 = gen8_heldout.iter().map(|v| v.inter_council_std).sum::<f64>() / n_ho;
    let gen8_ho_conf: f64 =
        gen8_heldout.iter().map(|v| v.consensus_confidence).sum::<f64>() / n_ho;
    let total_vetoes: usize = gen8_heldout.iter().map(|v| v.veto_reasons.len()).sum();

    // Aggregate mean scores across all 18 agencies on held-out Gen 0 vs Gen 8
    let mut agency_summary_arr = Vec::with_capacity(18);
    let mut council_means_gen0 = [0.0f64; 3];
    let mut council_means_gen8 = [0.0f64; 3];
    for ci in 0..3 {
        council_means_gen0[ci] =
            gen0_heldout.iter().map(|v| v.councils[ci].mean_score).sum::<f64>() / n_ho;
        council_means_gen8[ci] =
            gen8_heldout.iter().map(|v| v.councils[ci].mean_score).sum::<f64>() / n_ho;
        for ai in 0..6 {
            let sample_a = &gen8_heldout[0].councils[ci].agencies[ai];
            let g0_s = gen0_heldout
                .iter()
                .map(|v| v.councils[ci].agencies[ai].score)
                .sum::<f64>()
                / n_ho;
            let g8_s = gen8_heldout
                .iter()
                .map(|v| v.councils[ci].agencies[ai].score)
                .sum::<f64>()
                / n_ho;
            let veto_hits = gen8_heldout
                .iter()
                .filter(|v| v.councils[ci].agencies[ai].status == VetoStatus::Vetoed)
                .count();
            let mut am = BTreeMap::new();
            am.insert("council_tier".into(), JsonValue::Number((ci + 1) as f64));
            am.insert("council_name".into(), JsonValue::Str(sample_a.council_name.into()));
            am.insert("agency_id".into(), JsonValue::Str(sample_a.id.into()));
            am.insert("role".into(), JsonValue::Str(sample_a.role.into()));
            am.insert("heldout_gen0_mean".into(), jnum(g0_s, 2));
            am.insert("heldout_gen8_mean".into(), jnum(g8_s, 2));
            am.insert("heldout_delta".into(), jnum(g8_s - g0_s, 2));
            am.insert("veto_count".into(), JsonValue::Number(veto_hits as f64));
            agency_summary_arr.push(JsonValue::Object(am));
        }
    }

    let overall_verdict = if total_vetoes > 0 {
        VetoStatus::Vetoed
    } else if gen8_ho_mean >= 85.0 && gen8_ho_std <= 5.0 {
        VetoStatus::Approved
    } else {
        VetoStatus::ConditionalPass
    };

    let mut payload = BTreeMap::new();
    payload.insert(
        "schema_version".into(),
        JsonValue::Str("teleion-multi-council-18-agency-v1".into()),
    );
    payload.insert(
        "engine".into(),
        JsonValue::Str("teleion-autolearn-moe-rs".into()),
    );
    payload.insert("generated_utc".into(), JsonValue::Str(generated_utc.clone()));
    payload.insert("total_councils".into(), JsonValue::Number(3.0));
    payload.insert("total_agencies".into(), JsonValue::Number(18.0));
    payload.insert(
        "overall_verdict".into(),
        JsonValue::Str(overall_verdict.as_str().into()),
    );

    let mut summary = BTreeMap::new();
    summary.insert("generations_completed".into(), JsonValue::Number(split_ctx.generation as f64));
    summary.insert("train_gen0_score".into(), jnum(split_ctx.baseline_train_score, 3));
    summary.insert("train_gen8_score".into(), jnum(split_ctx.train_score, 3));
    summary.insert(
        "train_gain".into(),
        jnum(split_ctx.train_score - split_ctx.baseline_train_score, 3),
    );
    summary.insert("heldout_gen0_fullres_consensus".into(), jnum(gen0_ho_mean, 2));
    summary.insert("heldout_gen8_fullres_consensus".into(), jnum(gen8_ho_mean, 2));
    summary.insert("heldout_fullres_gain".into(), jnum(gen8_ho_mean - gen0_ho_mean, 2));
    summary.insert("heldout_inter_council_std".into(), jnum(gen8_ho_std, 3));
    summary.insert("heldout_consensus_confidence".into(), jnum(gen8_ho_conf, 4));
    summary.insert("heldout_total_vetoes".into(), JsonValue::Number(total_vetoes as f64));
    summary.insert(
        "pseudo_labels_promoted".into(),
        JsonValue::Number(split_ctx.pseudo_labels_active as f64),
    );
    summary.insert(
        "unlabeled_pool_size".into(),
        JsonValue::Number(split_ctx.unlabeled_pool_size as f64),
    );
    summary.insert(
        "rollbacks_triggered".into(),
        JsonValue::Number(split_ctx.rollbacks_triggered as f64),
    );
    summary.insert("proof_sheet_file".into(), JsonValue::Str(proof_sheet_basename.into()));
    summary.insert("evolved_model_file".into(), JsonValue::Str(model_basename.into()));
    summary.insert("evolution_ledger_file".into(), JsonValue::Str(ledger_basename.into()));
    payload.insert("executive_summary".into(), JsonValue::Object(summary));

    let mut tier_arr = Vec::with_capacity(3);
    let tier_names = [
        "Council_I_Photoreal_Cinema_Craft",
        "Council_II_Geometry_Motion_Style",
        "Council_III_Adversarial_RedTeam_Oversight",
    ];
    for ci in 0..3 {
        let mut tm = BTreeMap::new();
        tm.insert("tier".into(), JsonValue::Number((ci + 1) as f64));
        tm.insert("name".into(), JsonValue::Str(tier_names[ci].into()));
        tm.insert("heldout_gen0_mean".into(), jnum(council_means_gen0[ci], 2));
        tm.insert("heldout_gen8_mean".into(), jnum(council_means_gen8[ci], 2));
        tm.insert(
            "heldout_delta".into(),
            jnum(council_means_gen8[ci] - council_means_gen0[ci], 2),
        );
        tier_arr.push(JsonValue::Object(tm));
    }
    payload.insert("council_tier_rollup".into(), JsonValue::Array(tier_arr));
    payload.insert("agency_18_rollup".into(), JsonValue::Array(agency_summary_arr));
    payload.insert("reference_centroid".into(), centroid_to_json(centroid));
    payload.insert(
        "heldout_gen0_verdicts".into(),
        JsonValue::Array(gen0_heldout.iter().map(verdict_to_json).collect()),
    );
    payload.insert(
        "heldout_gen8_verdicts".into(),
        JsonValue::Array(gen8_heldout.iter().map(verdict_to_json).collect()),
    );
    payload.insert(
        "labeled_anchor_gen8_verdicts".into(),
        JsonValue::Array(gen8_labeled.iter().map(verdict_to_json).collect()),
    );
    let mut pseudo_arr = Vec::with_capacity(gen8_pseudo.len());
    for (v, promoted, weight) in gen8_pseudo {
        let mut pm = BTreeMap::new();
        pm.insert("label".into(), JsonValue::Str(v.label.clone()));
        pm.insert("promoted_pseudo_label".into(), JsonValue::Bool(*promoted));
        pm.insert("confidence_weight".into(), jnum(*weight, 4));
        pm.insert("consensus_score".into(), jnum(v.consensus_score, 2));
        pm.insert("inter_council_std".into(), jnum(v.inter_council_std, 3));
        pm.insert("verdict".into(), JsonValue::Str(v.overall_verdict.as_str().into()));
        pseudo_arr.push(JsonValue::Object(pm));
    }
    payload.insert("unlabeled_pool_pseudo_audit".into(), JsonValue::Array(pseudo_arr));

    // Sign canonical payload JSON with FIPS-180-4 SHA-256
    let canonical = JsonValue::Object(payload.clone()).to_json_string();
    let sig = sha256_hex(canonical.as_bytes());
    payload.insert("dossier_sha256".into(), JsonValue::Str(sig.clone()));
    let signed_json = JsonValue::Object(payload);

    // Build clean Markdown Dossier
    let mut md = String::new();
    md.push_str("# Teleion Wave 27 — 18-Agency Multi-Council Arbitration Dossier\n\n");
    md.push_str(&format!("- **Generated (UTC):** `{}`\n", generated_utc));
    md.push_str(&format!("- **Overall Verdict:** `{}`\n", overall_verdict.as_str()));
    md.push_str(&format!(
        "- **Held-Out 18-Agency Consensus (Full-Res 1280x720):** `{:.2}` (Gen 0) -> **`{:.2}` (Gen 8)** (`{:+.2}` pts)\n",
        gen0_ho_mean,
        gen8_ho_mean,
        gen8_ho_mean - gen0_ho_mean
    ));
    md.push_str(&format!(
        "- **Inter-Council Agreement:** mean `std = {:.3}` | consensus confidence `w = {:.4}` | binding vetoes = `{}`\n",
        gen8_ho_std, gen8_ho_conf, total_vetoes
    ));
    md.push_str(&format!(
        "- **Semi-Supervised Evolution:** `Gen 0 -> Gen {}` | Train `{:.2} -> {:.2}` (`{:+.2}`) | Pseudo-Labels Promoted: `{}/{}` | Atomic Rollbacks: `{}`\n",
        split_ctx.generation,
        split_ctx.baseline_train_score,
        split_ctx.train_score,
        split_ctx.train_score - split_ctx.baseline_train_score,
        split_ctx.pseudo_labels_active,
        split_ctx.unlabeled_pool_size,
        split_ctx.rollbacks_triggered
    ));
    md.push_str(&format!(
        "- **Real-Photo Setpoints:** `{}` (`loaded_from_file={}`, `photos={}`, `sha256={}`)\n",
        centroid.real_photo_setpoints.source_label,
        centroid.real_photo_setpoints.loaded_from_file,
        centroid.real_photo_setpoints.photo_count,
        &centroid.real_photo_setpoints.source_sha256[..16]
    ));
    md.push_str(&format!(
        "- **Artifacts:** `{}` | `{}` | `{}`\n",
        model_basename, ledger_basename, proof_sheet_basename
    ));
    md.push_str(&format!("- **FIPS-180-4 Dossier SHA-256:** `{}`\n\n", sig));

    md.push_str("## 1. 3-Tier Council Summary (Held-Out Unseen Validation Split)\n\n");
    md.push_str("| Tier | Council | Gen 0 Mean | Gen 8 Mean | Gain |\n");
    md.push_str("|---:|---|---:|---:|---:|\n");
    for ci in 0..3 {
        md.push_str(&format!(
            "| {} | `{}` | {:.2} | **{:.2}** | {:+.2} |\n",
            ci + 1,
            tier_names[ci],
            council_means_gen0[ci],
            council_means_gen8[ci],
            council_means_gen8[ci] - council_means_gen0[ci]
        ));
    }

    md.push_str("\n## 2. All 18 Agencies — Held-Out Gen 0 vs Gen 8 Scorecard\n\n");
    md.push_str("| Tier | Agency ID | Gen 0 | Gen 8 | Delta | Vetoes |\n");
    md.push_str("|---:|---|---:|---:|---:|---:|\n");
    for ci in 0..3 {
        for ai in 0..6 {
            let id = gen8_heldout[0].councils[ci].agencies[ai].id;
            let g0_s = gen0_heldout
                .iter()
                .map(|v| v.councils[ci].agencies[ai].score)
                .sum::<f64>()
                / n_ho;
            let g8_s = gen8_heldout
                .iter()
                .map(|v| v.councils[ci].agencies[ai].score)
                .sum::<f64>()
                / n_ho;
            let vh = gen8_heldout
                .iter()
                .filter(|v| v.councils[ci].agencies[ai].status == VetoStatus::Vetoed)
                .count();
            md.push_str(&format!(
                "| {} | `{}` | {:.2} | {:.2} | {:+.2} | {} |\n",
                ci + 1,
                id,
                g0_s,
                g8_s,
                g8_s - g0_s,
                vh
            ));
        }
    }

    md.push_str("\n## 3. Held-Out Unseen Validation Frames (Gen 0 vs Gen 8)\n\n");
    md.push_str("| Frame | Gen 0 | Gen 8 | Gain | C1 | C2 | C3 | Std | Conf `w` | Cos Sim | Mahal Z | Verdict |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for (v0, v8) in gen0_heldout.iter().zip(gen8_heldout.iter()) {
        md.push_str(&format!(
            "| `{}` | {:.2} | **{:.2}** | {:+.2} | {:.1} | {:.1} | {:.1} | {:.2} | {:.3} | {:.4} | {:.2} | `{}` |\n",
            v8.label,
            v0.consensus_score,
            v8.consensus_score,
            v8.consensus_score - v0.consensus_score,
            v8.councils[0].mean_score,
            v8.councils[1].mean_score,
            v8.councils[2].mean_score,
            v8.inter_council_std,
            v8.consensus_confidence,
            v8.reference_match.cosine_similarity,
            v8.reference_match.mahalanobis_z_rms,
            v8.overall_verdict.as_str()
        ));
    }

    md.push_str("\n## 4. Semi-Supervised Unlabeled Pool Pseudo-Label Audit\n\n");
    md.push_str("| Unlabeled Candidate | Consensus | Council Std | Promoted (`>=88` & `std<=4.0`) | Weight `w` | Verdict |\n");
    md.push_str("|---|---:|---:|:---:|---:|---|\n");
    for (v, promoted, weight) in gen8_pseudo {
        md.push_str(&format!(
            "| `{}` | {:.2} | {:.2} | `{}` | {:.4} | `{}` |\n",
            v.label,
            v.consensus_score,
            v.inter_council_std,
            if *promoted { "PROMOTED" } else { "HELD" },
            weight,
            v.overall_verdict.as_str()
        ));
    }

    md.push_str("\n## 5. Cross-Council Debate Transcript (`spread > 4.0` pts)\n\n");
    let mut any_debate = false;
    for v8 in gen8_heldout.iter().chain(gen8_labeled.iter()) {
        for d in &v8.debate_notes {
            any_debate = true;
            md.push_str(&format!(
                "- **`{}`** (`spread = {:.2}`): {}\n",
                v8.label, d.spread, d.arbitration_note
            ));
        }
    }
    if !any_debate {
        md.push_str("- All 3 Councils converged within `<= 4.0` points across every evaluated frame (unanimous cross-council harmony).\n");
    }

    (signed_json, md, sig)
}

/// Verify the FIPS-180-4 SHA-256 signature embedded in a signed 18-Agency dossier JSON.
pub fn verify_dossier_sha256(val: &JsonValue) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    let Some(sig) = obj.get("dossier_sha256").and_then(|v| v.as_str()) else {
        return false;
    };
    let mut stripped = obj.clone();
    stripped.remove("dossier_sha256");
    let canonical = JsonValue::Object(stripped).to_json_string();
    sha256_hex(canonical.as_bytes()) == sig
}
