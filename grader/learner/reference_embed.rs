//! 16-Dimensional Perceptual Reference Embedding & Real-Photo Setpoint Matcher.
//!
//! Extracts a deterministic 16-D optical/perceptual fingerprint from any PNG frame:
//!   [0]  yavg             - BT.709 mean luminance [0, 1]
//!   [1]  luma_std         - BT.709 luminance standard deviation [0, 0.5]
//!   [2]  luma_p05         - 5th percentile luminance (shadow floor) [0, 1]
//!   [3]  luma_p50         - 50th percentile luminance (midtone anchor) [0, 1]
//!   [4]  luma_p99         - 99th percentile luminance (highlight peak) [0, 1]
//!   [5]  oklab_p50        - OKLab perceptual chroma P50
//!   [6]  oklab_p90        - OKLab perceptual chroma P90 (AP-R14 anti-cartoon ceiling)
//!   [7]  shannon_bits     - 8-bit luma Shannon entropy (bits, AP-R09 floor)
//!   [8]  sobel_edge       - Sobel gradient edge density (> 0.045)
//!   [9]  orient_entropy   - 12-bin strong-edge orientation entropy (bits)
//!   [10] flat_ratio       - 9x9 local-variance flat-blocky pixel ratio (AP-R14 ceiling)
//!   [11] micro_rms        - Micro-scale Laplacian octave RMS
//!   [12] meso_rms         - Meso-scale Laplacian octave RMS
//!   [13] macro_rms        - Macro-scale Laplacian octave RMS
//!   [14] specular_tail    - Dynamic range tail ratio (luma_p99 / max(luma_p50, 0.05))
//!   [15] contact_contrast - 5x5 local RMS contact-occlusion micro-contrast
//!
//! Computes cosine similarity, Mahalanobis-style z-score RMS distance against a
//! labeled reference centroid, and real-world public-domain photo setpoint band fidelity.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use teleion_core::color::{luma_rec709, oklab_chroma, srgb_to_oklab};
use teleion_core::json::{parse_json, JsonValue};
use teleion_core::optics::box_blur_plane;
use teleion_core::png_io::ImageBuf;
use teleion_core::sha256::sha256_hex;

pub const EMBED_DIM: usize = 16;

pub const EMBED_NAMES: [&str; EMBED_DIM] = [
    "yavg",
    "luma_std",
    "luma_p05",
    "luma_p50",
    "luma_p99",
    "oklab_p50",
    "oklab_p90",
    "shannon_bits",
    "sobel_edge",
    "orient_entropy",
    "flat_ratio",
    "micro_rms",
    "meso_rms",
    "macro_rms",
    "specular_tail",
    "contact_contrast",
];

/// Canonical positive scaling factors placing all 16 perceptual dimensions on a
/// comparable dimensionless unit scale for L2-normalized cosine similarity.
const COSINE_SCALE_16: [f64; EMBED_DIM] = [
    0.38,  // yavg
    0.18,  // luma_std
    0.08,  // luma_p05
    0.36,  // luma_p50
    0.85,  // luma_p99
    0.045, // oklab_p50
    0.085, // oklab_p90
    6.80,  // shannon_bits
    0.36,  // sobel_edge
    3.10,  // orient_entropy
    0.12,  // flat_ratio
    0.026, // micro_rms
    0.036, // meso_rms
    0.056, // macro_rms
    3.40,  // specular_tail
    0.075, // contact_contrast
];

/// Regularization floor on per-dimension standard deviations so Mahalanobis z-scores
/// stay well-conditioned across a 4-anchor reference set.
const MIN_SIGMA_16: [f64; EMBED_DIM] = [
    0.11,  // yavg
    0.055, // luma_std
    0.045, // luma_p05
    0.12,  // luma_p50
    0.12,  // luma_p99
    0.022, // oklab_p50
    0.028, // oklab_p90
    0.45,  // shannon_bits
    0.12,  // sobel_edge
    0.28,  // orient_entropy
    0.045, // flat_ratio
    0.011, // micro_rms
    0.015, // meso_rms
    0.024, // macro_rms
    1.55,  // specular_tail
    0.025, // contact_contrast
];

#[inline]
pub fn round_n(v: f64, places: i32) -> f64 {
    let f = 10f64.powi(places);
    (v * f).round() / f
}

pub fn portable_basename(p: &Path) -> String {
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

#[derive(Clone, Debug)]
pub struct RealPhotoBand {
    pub median: f64,
    pub p20: f64,
    pub p80: f64,
}

#[derive(Clone, Debug)]
pub struct RealPhotoSetpoints {
    pub source_label: String,
    pub source_sha256: String,
    pub loaded_from_file: bool,
    pub photo_count: usize,
    pub bands: BTreeMap<String, RealPhotoBand>,
}

impl RealPhotoSetpoints {
    /// Built-in public-domain real-photo empirical reference bands (calibrated from NASA/Wikimedia
    /// aerospace + natural daylight photography and AP-R09/AP-R14 cinema guardrails).
    pub fn builtin_calibrated() -> Self {
        let mut bands = BTreeMap::new();
        bands.insert(
            "oklab_p50".into(),
            RealPhotoBand {
                median: 0.032,
                p20: 0.016,
                p80: 0.056,
            },
        );
        bands.insert(
            "oklab_p90".into(),
            RealPhotoBand {
                median: 0.072,
                p20: 0.042,
                p80: 0.118,
            },
        );
        bands.insert(
            "shannon_bits".into(),
            RealPhotoBand {
                median: 6.75,
                p20: 5.80,
                p80: 7.55,
            },
        );
        bands.insert(
            "sobel_edge".into(),
            RealPhotoBand {
                median: 0.34,
                p20: 0.22,
                p80: 0.56,
            },
        );
        bands.insert(
            "orient_entropy".into(),
            RealPhotoBand {
                median: 3.12,
                p20: 2.65,
                p80: 3.54,
            },
        );
        bands.insert(
            "specular_tail".into(),
            RealPhotoBand {
                median: 3.45,
                p20: 1.85,
                p80: 6.80,
            },
        );
        bands.insert(
            "luma_p05".into(),
            RealPhotoBand {
                median: 0.075,
                p20: 0.020,
                p80: 0.175,
            },
        );
        bands.insert(
            "contact_contrast".into(),
            RealPhotoBand {
                median: 0.084,
                p20: 0.052,
                p80: 0.135,
            },
        );
        bands.insert(
            "flat_ratio".into(),
            RealPhotoBand {
                median: 0.035,
                p20: 0.002,
                p80: 0.115,
            },
        );
        let sig = sha256_hex(b"teleion-builtin-public-domain-photo-setpoints-v27");
        Self {
            source_label: "builtin_public_domain_photo_setpoints_v27".into(),
            source_sha256: sig,
            loaded_from_file: false,
            photo_count: 20,
            bands,
        }
    }

    /// Parse real public-domain photo setpoint bands from a local JSON file
    /// (compatible with `real_photo_aerospace_setpoints.json`).
    pub fn load_from_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading setpoints {}: {}", portable_basename(path), e))?;
        let digest = sha256_hex(raw.as_bytes());
        let val = parse_json(&raw)?;
        let mut out = Self::builtin_calibrated();
        out.source_label = portable_basename(path);
        out.source_sha256 = digest;
        out.loaded_from_file = true;

        if let Some(cnt) = val
            .get("summary")
            .and_then(|s| s.get("total_verified_real_photos"))
            .and_then(|v| v.as_usize())
        {
            out.photo_count = cnt;
        }

        // Aggregate p20/median/p80 across all aircraft_setpoints.*.targets
        if let Some(ac_map) = val.get("aircraft_setpoints").and_then(|v| v.as_object()) {
            let mappings: [(&str, &str, f64); 7] = [
                ("oklab_chroma_median", "oklab_p50", 1.0),
                ("oklab_chroma_p90", "oklab_p90", 1.0),
                ("edge_density_fine", "sobel_edge", 1.0),
                ("eoh_entropy_bits", "orient_entropy", 1.12), // 8-bin -> 12-bin entropy scale
                ("p99_to_p50_luma_ratio", "specular_tail", 1.0),
                ("shadow_depth_p05", "luma_p05", 1.0),
                ("rms_local_contrast", "contact_contrast", 1.0),
            ];
            for &(json_key, band_key, scale) in &mappings {
                let mut meds = Vec::new();
                let mut p20s = Vec::new();
                let mut p80s = Vec::new();
                for ac in ac_map.values() {
                    if let Some(t) = ac.get("targets").and_then(|x| x.get(json_key)) {
                        if let (Some(m), Some(lo), Some(hi)) = (
                            t.get_f64("median"),
                            t.get_f64("p20"),
                            t.get_f64("p80"),
                        ) {
                            meds.push(m * scale);
                            p20s.push(lo * scale);
                            p80s.push(hi * scale);
                        }
                    }
                }
                if !meds.is_empty() {
                    let nf = meds.len() as f64;
                    let med = meds.iter().sum::<f64>() / nf;
                    let lo = p20s.iter().copied().fold(f64::INFINITY, f64::min);
                    let hi = p80s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    // Blend real-photo aerospace empirical bounds with broad cinema envelope
                    if let Some(base) = out.bands.get(band_key).cloned() {
                        out.bands.insert(
                            band_key.into(),
                            RealPhotoBand {
                                median: 0.55 * med + 0.45 * base.median,
                                p20: lo.min(base.p20),
                                p80: hi.max(base.p80).min(if band_key == "oklab_p90" {
                                    0.132
                                } else {
                                    100.0
                                }),
                            },
                        );
                    }
                }
            }
        }
        Ok(out)
    }

    /// Discover local read-only real-photo setpoints via explicit CLI path or relative sibling
    /// workspace path (zero hardcoded user home paths!), falling back to calibrated built-ins.
    pub fn discover_or_builtin(explicit: Option<&Path>, wave23_dir: Option<&Path>) -> Self {
        if let Some(p) = explicit {
            if let Ok(loaded) = Self::load_from_json(p) {
                return loaded;
            }
        }
        if let Some(w23) = wave23_dir {
            if let Some(projects_root) = w23.parent() {
                let candidates: [PathBuf; 2] = [
                    projects_root
                        .join("teleion-quadtree-hyperrealism")
                        .join("benchmarks")
                        .join("real_photo_aerospace_setpoints.json"),
                    projects_root
                        .join(".understory-delivery")
                        .join("qa")
                        .join("real_photo_aerospace_setpoints.json"),
                ];
                for c in &candidates {
                    if c.is_file() {
                        if let Ok(loaded) = Self::load_from_json(c) {
                            return loaded;
                        }
                    }
                }
            }
        }
        Self::builtin_calibrated()
    }
}

#[derive(Clone, Debug)]
pub struct ImageOpticalProfile {
    pub label: String,
    pub width: usize,
    pub height: usize,
    pub sha256: String,
    /// Exact 16-D raw perceptual/optical embedding.
    pub raw_16: [f64; EMBED_DIM],
    /// L2-normalized scaled 16-D embedding for cosine similarity.
    pub norm_16: [f64; EMBED_DIM],
    // Auxiliary diagnostics for 18-Agency Multi-Council
    pub oklab_p99: f64,
    pub highlight_clip_frac: f64,
    pub crushed_black_frac: f64,
    pub neon_pixel_frac: f64,
    pub rule_of_thirds_ratio: f64,
    pub vignette_corner_ratio: f64,
    pub quadrant_luma_std: f64,
    pub halation_smoothness: f64,
    pub contact_shadow_depth: f64,
    pub warmth_bias: f64,
    pub spectral_slope_proxy: f64,
    pub tile_quality_std: f64,
    pub identity_luma_corr: Option<f64>,
    pub identity_luma_mae: Option<f64>,
    pub identity_hue_cos: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct ReferenceCentroid {
    pub anchor_labels: Vec<String>,
    pub mean_16: [f64; EMBED_DIM],
    pub std_16: [f64; EMBED_DIM],
    pub norm_centroid_16: [f64; EMBED_DIM],
    pub real_photo_setpoints: RealPhotoSetpoints,
}

#[derive(Clone, Debug)]
pub struct ReferenceMatch {
    pub cosine_similarity: f64,
    pub mahalanobis_z_rms: f64,
    pub real_photo_band_score: f64,
    pub combined_reference_score: f64,
    pub per_dim_z: [f64; EMBED_DIM],
}

fn percentiles_f64(data: &[f64], qs: &[f64]) -> Vec<f64> {
    if data.is_empty() {
        return vec![0.0; qs.len()];
    }
    let mut buf = data.to_vec();
    let n = buf.len();
    let mut indexed: Vec<(usize, f64)> = qs.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out = vec![0.0f64; qs.len()];
    let mut upper = n;
    for (orig_i, q) in indexed {
        let pos = (q.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
        let lo = (pos.floor() as usize).min(n - 1);
        let hi = (pos.ceil() as usize).min(n - 1);
        let frac = pos - lo as f64;
        let end = upper.max(hi + 1).min(n);
        let slice = &mut buf[..end];
        let (_, lo_v, after) = slice.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
        let lv = *lo_v;
        let v = if hi == lo {
            lv
        } else {
            let hv = after.iter().copied().fold(f64::INFINITY, f64::min);
            lv + (hv - lv) * frac
        };
        out[orig_i] = v;
        upper = lo + 1;
    }
    out
}

fn box_mean_f64(src: &[f64], w: usize, h: usize, k: usize) -> Vec<f64> {
    let pad = k / 2;
    let r = pad as isize;
    let inv_diam = 1.0 / ((2 * pad + 1) as f64);
    let mut tmp = vec![0.0f64; w * h];
    let mut dst = vec![0.0f64; w * h];

    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        let mut acc = 0.0f64;
        for dx in -r..=r {
            acc += row[dx.clamp(0, (w - 1) as isize) as usize];
        }
        out_row[0] = acc * inv_diam;
        for x in 1..w {
            let rem_x = (x as isize - 1 - r).clamp(0, (w - 1) as isize) as usize;
            let add_x = (x as isize + r).clamp(0, (w - 1) as isize) as usize;
            acc += row[add_x] - row[rem_x];
            out_row[x] = acc * inv_diam;
        }
    }

    let mut acc = vec![0.0f64; w];
    for dy in -r..=r {
        let sy = dy.clamp(0, (h - 1) as isize) as usize;
        let row = &tmp[sy * w..(sy + 1) * w];
        for x in 0..w {
            acc[x] += row[x];
        }
    }
    for x in 0..w {
        dst[x] = acc[x] * inv_diam;
    }
    for y in 1..h {
        let rem_y = (y as isize - 1 - r).clamp(0, (h - 1) as isize) as usize;
        let add_y = (y as isize + r).clamp(0, (h - 1) as isize) as usize;
        let rem_row = &tmp[rem_y * w..(rem_y + 1) * w];
        let add_row = &tmp[add_y * w..(add_y + 1) * w];
        let dst_row = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            acc[x] += add_row[x] - rem_row[x];
            dst_row[x] = acc[x] * inv_diam;
        }
    }
    dst
}

pub fn normalize_embedding_l2(raw: &[f64; EMBED_DIM]) -> [f64; EMBED_DIM] {
    let mut scaled = [0.0f64; EMBED_DIM];
    let mut norm2 = 0.0f64;
    for i in 0..EMBED_DIM {
        let v = (raw[i] / COSINE_SCALE_16[i]).clamp(-6.0, 6.0);
        scaled[i] = v;
        norm2 += v * v;
    }
    let inv = 1.0 / norm2.sqrt().max(1e-12);
    for v in &mut scaled {
        *v *= inv;
    }
    scaled
}

/// Extract the full 16-D perceptual reference embedding and auxiliary optical metrics.
pub fn extract_optical_profile(
    label: &str,
    sha256: &str,
    img: &ImageBuf,
    source_ref: Option<&ImageBuf>,
    max_eval_width: usize,
) -> ImageOpticalProfile {
    let work = if img.width > max_eval_width && max_eval_width >= 64 {
        let nh = ((img.height as f64 * max_eval_width as f64) / img.width as f64)
            .round()
            .max(16.0) as usize;
        img.crop_resize(
            0.0,
            0.0,
            img.width as f32,
            img.height as f32,
            max_eval_width,
            nh,
        )
    } else {
        img.clone()
    };

    let w = work.width;
    let h = work.height;
    let n = w * h;
    let nf = n.max(1) as f64;

    let mut luma01 = vec![0.0f64; n];
    let mut luma255 = vec![0.0f64; n];
    let mut chroma = vec![0.0f64; n];
    let mut lab_a = vec![0.0f32; n];
    let mut lab_b = vec![0.0f32; n];
    let mut hist256 = [0u64; 256];
    let mut sum_l = 0.0f64;
    let mut sum_l2 = 0.0f64;
    let mut sum_warm = 0.0f64;
    let mut clip_cnt = 0u64;
    let mut crush_cnt = 0u64;
    let mut neon_cnt = 0u64;

    for i in 0..n {
        let rgb = [work.data[i * 3], work.data[i * 3 + 1], work.data[i * 3 + 2]];
        let l = luma_rec709(rgb) as f64;
        let l255 = l * 255.0;
        luma01[i] = l;
        luma255[i] = l255;
        sum_l += l;
        sum_l2 += l * l;
        sum_warm += (rgb[0] - rgb[2]) as f64;

        let bin = (l255.floor() as isize).clamp(0, 255) as usize;
        hist256[bin] += 1;

        if rgb[0] >= 0.992 || rgb[1] >= 0.992 || rgb[2] >= 0.992 {
            clip_cnt += 1;
        }
        if l < 0.008 {
            crush_cnt += 1;
        }
        let lab = srgb_to_oklab(rgb);
        lab_a[i] = lab[1];
        lab_b[i] = lab[2];
        let c = oklab_chroma(lab) as f64;
        chroma[i] = c;
        if c > 0.18 {
            neon_cnt += 1;
        }
    }

    let yavg = sum_l / nf;
    let luma_std = ((sum_l2 / nf) - yavg * yavg).max(0.0).sqrt();
    let warmth_bias = sum_warm / nf;

    // Shannon entropy (8-bit luma)
    let mut shannon_bits = 0.0f64;
    for &c in &hist256 {
        if c > 0 {
            let p = (c as f64) / nf;
            shannon_bits -= p * p.log2();
        }
    }

    let lp = percentiles_f64(&luma01, &[5.0, 50.0, 99.0]);
    let cp = percentiles_f64(&chroma, &[50.0, 90.0, 99.0]);
    let luma_p05 = lp[0];
    let luma_p50 = lp[1];
    let luma_p99 = lp[2];
    let oklab_p50 = cp[0];
    let oklab_p90 = cp[1];
    let oklab_p99 = cp[2];
    let specular_tail = (luma_p99 / luma_p50.max(0.05)).clamp(0.5, 25.0);

    // Vignette corner ratio & 4-quadrant luminance balance
    let cw = (w as f64 * 0.14).round().max(4.0) as usize;
    let ch = (h as f64 * 0.14).round().max(4.0) as usize;
    let mut corner_sum = 0.0f64;
    let mut corner_cnt = 0usize;
    for (cx0, cy0) in [
        (0, 0),
        (w.saturating_sub(cw), 0),
        (0, h.saturating_sub(ch)),
        (w.saturating_sub(cw), h.saturating_sub(ch)),
    ] {
        for y in cy0..(cy0 + ch).min(h) {
            let row = y * w;
            for x in cx0..(cx0 + cw).min(w) {
                corner_sum += luma01[row + x];
                corner_cnt += 1;
            }
        }
    }
    let mut center_sum = 0.0f64;
    let mut center_cnt = 0usize;
    let xa = (w as f64 * 0.28) as usize;
    let xb = (w as f64 * 0.72) as usize;
    let ya = (h as f64 * 0.28) as usize;
    let yb = (h as f64 * 0.72) as usize;
    for y in ya..yb.min(h) {
        let row = y * w;
        for x in xa..xb.min(w) {
            center_sum += luma01[row + x];
            center_cnt += 1;
        }
    }
    let vignette_corner_ratio =
        (corner_sum / corner_cnt.max(1) as f64) / (center_sum / center_cnt.max(1) as f64).max(0.04);

    let mut q_sums = [0.0f64; 4];
    let mut q_cnts = [0u64; 4];
    let hw = w / 2;
    let hh = h / 2;
    for y in 0..h {
        let qy = usize::from(y >= hh);
        let row = y * w;
        for x in 0..w {
            let qi = qy * 2 + usize::from(x >= hw);
            q_sums[qi] += luma01[row + x];
            q_cnts[qi] += 1;
        }
    }
    let q_means: [f64; 4] = [
        q_sums[0] / q_cnts[0].max(1) as f64,
        q_sums[1] / q_cnts[1].max(1) as f64,
        q_sums[2] / q_cnts[2].max(1) as f64,
        q_sums[3] / q_cnts[3].max(1) as f64,
    ];
    let q_avg = q_means.iter().sum::<f64>() * 0.25;
    let quadrant_luma_std = (q_means
        .iter()
        .map(|&v| (v - q_avg).powi(2))
        .sum::<f64>()
        * 0.25)
        .sqrt();

    // Sobel edge + orientation entropy + rule-of-thirds + halation smoothness
    let mut gx = vec![0.0f64; n];
    let mut gy = vec![0.0f64; n];
    let mut mag = vec![0.0f64; n];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let rm = ym * w;
        let r0 = y * w;
        let rp = yp * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let dx = (-luma01[rm + xm] + luma01[rm + xp] - 2.0 * luma01[r0 + xm]
                + 2.0 * luma01[r0 + xp]
                - luma01[rp + xm]
                + luma01[rp + xp])
                * 0.25;
            let dy = (-luma01[rm + xm] - 2.0 * luma01[rm + x] - luma01[rm + xp]
                + luma01[rp + xm]
                + 2.0 * luma01[rp + x]
                + luma01[rp + xp])
                * 0.25;
            gx[r0 + x] = dx;
            gy[r0 + x] = dy;
            mag[r0 + x] = (dx * dx + dy * dy).sqrt();
        }
    }
    let thr = percentiles_f64(&mag, &[80.0])[0].max(0.025);
    let mut hist12 = [0u64; 12];
    let mut strong = 0u64;
    let mut edge_cnt = 0u64;
    let mut global_mag = 0.0f64;
    let mut rot_sum = 0.0f64;
    let mut rot_cnt = 0u64;
    let mut hi_grad_sum = 0.0f64;
    let mut hi_grad_cnt = 0u64;
    let mut q_edge_cnt = [0u64; 4];

    let pts = [
        (w as f64 / 3.0, h as f64 / 3.0),
        (2.0 * w as f64 / 3.0, h as f64 / 3.0),
        (w as f64 / 3.0, 2.0 * h as f64 / 3.0),
        (2.0 * w as f64 / 3.0, 2.0 * h as f64 / 3.0),
    ];
    let r_zone2 = ((w.min(h) as f64) * 0.16).powi(2);

    for y in 0..h {
        let row = y * w;
        let yf = y as f64;
        let qy = usize::from(y >= hh);
        for x in 0..w {
            let i = row + x;
            let m = mag[i];
            global_mag += m;
            if m > 0.045 {
                edge_cnt += 1;
                let qi = qy * 2 + usize::from(x >= hw);
                q_edge_cnt[qi] += 1;
            }
            if m >= thr {
                strong += 1;
                let deg = gy[i].atan2(gx[i]).to_degrees().rem_euclid(180.0);
                let b12 = ((deg / 15.0) as usize).min(11);
                hist12[b12] += 1;
            }
            if luma01[i] > 0.72 {
                hi_grad_sum += m;
                hi_grad_cnt += 1;
            }
            let xf = x as f64;
            if pts.iter().any(|&(px, py)| {
                let dx = xf - px;
                let dy = yf - py;
                dx * dx + dy * dy <= r_zone2
            }) {
                rot_sum += m;
                rot_cnt += 1;
            }
        }
    }
    let orient_entropy = if strong < 50 {
        0.0
    } else {
        let sc = strong as f64;
        hist12
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = (c as f64) / sc;
                -p * p.log2()
            })
            .sum()
    };
    let sobel_edge = (edge_cnt as f64) / nf;
    let rule_of_thirds_ratio =
        (rot_sum / rot_cnt.max(1) as f64) / (global_mag / nf).max(1e-5);
    // Smooth optical highlight shoulder/halation transitions avoid harsh 0->1 binary clip steps
    let hi_mean_grad = if hi_grad_cnt > 16 {
        hi_grad_sum / hi_grad_cnt as f64
    } else {
        0.045
    };
    let halation_smoothness = (1.0 - ((hi_mean_grad - 0.045).abs() / 0.18)).clamp(0.0, 1.0);

    let q_edge_dens: [f64; 4] = [
        q_edge_cnt[0] as f64 / q_cnts[0].max(1) as f64,
        q_edge_cnt[1] as f64 / q_cnts[1].max(1) as f64,
        q_edge_cnt[2] as f64 / q_cnts[2].max(1) as f64,
        q_edge_cnt[3] as f64 / q_cnts[3].max(1) as f64,
    ];
    let qe_avg = q_edge_dens.iter().sum::<f64>() * 0.25;
    let tile_quality_std = (q_edge_dens
        .iter()
        .map(|&v| (v - qe_avg).powi(2))
        .sum::<f64>()
        * 0.25)
        .sqrt();

    // Flat-blocky ratio (9x9) + 5x5 local RMS contact contrast + shadow crevice depth
    let mut l2_255 = vec![0.0f64; n];
    let mut l2_01 = vec![0.0f64; n];
    let mut rg = vec![0.0f64; n];
    let mut rg2 = vec![0.0f64; n];
    let mut yb = vec![0.0f64; n];
    let mut yb2 = vec![0.0f64; n];
    for i in 0..n {
        let l255 = luma255[i];
        l2_255[i] = l255 * l255;
        l2_01[i] = luma01[i] * luma01[i];
        let r = (work.data[i * 3] as f64) * 255.0;
        let g = (work.data[i * 3 + 1] as f64) * 255.0;
        let b = (work.data[i * 3 + 2] as f64) * 255.0;
        let drg = r - g;
        let dyb = 0.5 * (r + g) - b;
        rg[i] = drg;
        rg2[i] = drg * drg;
        yb[i] = dyb;
        yb2[i] = dyb * dyb;
    }
    let ml = box_mean_f64(&luma255, w, h, 9);
    let ml2 = box_mean_f64(&l2_255, w, h, 9);
    let mrg = box_mean_f64(&rg, w, h, 9);
    let mrg2 = box_mean_f64(&rg2, w, h, 9);
    let myb = box_mean_f64(&yb, w, h, 9);
    let myb2 = box_mean_f64(&yb2, w, h, 9);
    let ml5 = box_mean_f64(&luma01, w, h, 5);
    let ml5_2 = box_mean_f64(&l2_01, w, h, 5);

    let mut vis = 0u64;
    let mut flat = 0u64;
    let mut rms5_sum = 0.0f64;
    let mut crevice_sum = 0.0f64;
    let mut shadow_cnt = 0u64;
    for i in 0..n {
        let local_std5 = (ml5_2[i] - ml5[i] * ml5[i]).max(0.0).sqrt();
        rms5_sum += local_std5;
        if luma01[i] < 0.35 {
            let env9 = ml[i] / 255.0;
            crevice_sum += (env9 - luma01[i]).max(0.0);
            shadow_cnt += 1;
        }
        if luma255[i] >= 8.0 {
            vis += 1;
            let sl = (ml2[i] - ml[i] * ml[i]).max(0.0).sqrt();
            let srg = (mrg2[i] - mrg[i] * mrg[i]).max(0.0).sqrt();
            let syb = (myb2[i] - myb[i] * myb[i]).max(0.0).sqrt();
            let sc = 0.5 * (srg + syb);
            if sl < 3.5 && sc < 2.5 {
                flat += 1;
            }
        }
    }
    let flat_ratio = (flat as f64) / (vis.max(1) as f64);
    let contact_contrast = rms5_sum / nf;
    let contact_shadow_depth = if shadow_cnt > 16 {
        crevice_sum / shadow_cnt as f64
    } else {
        0.025
    };

    // 3-Octave Laplacian Pyramid RMS (micro / meso / macro)
    let mut base = vec![0.0f32; n];
    for i in 0..n {
        base[i] = luma01[i] as f32;
    }
    let m1 = box_blur_plane(&base, w, h, 1);
    let b_micro = box_blur_plane(&m1, w, h, 1);
    let me1 = box_blur_plane(&base, w, h, 3);
    let me2 = box_blur_plane(&me1, w, h, 3);
    let b_meso = box_blur_plane(&me2, w, h, 3);
    let ma1 = box_blur_plane(&base, w, h, 9);
    let ma2 = box_blur_plane(&ma1, w, h, 9);
    let b_macro = box_blur_plane(&ma2, w, h, 9);

    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    for i in 0..n {
        let d1 = (base[i] - b_micro[i]) as f64;
        let d2 = (b_micro[i] - b_meso[i]) as f64;
        let d3 = (b_meso[i] - b_macro[i]) as f64;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let micro_rms = (s1 / nf).sqrt();
    let meso_rms = (s2 / nf).sqrt();
    let macro_rms = (s3 / nf).sqrt();

    // Empirical 1/f^beta decay proxy from macro -> micro octave RMS ratio
    // Ideal natural imagery decays roughly as macro > meso > micro with beta ~ 1.6..2.4
    let spectral_slope_proxy = if micro_rms > 1e-5 && macro_rms > 1e-5 {
        let ratio = (macro_rms / micro_rms).clamp(0.2, 20.0);
        (1.0 + ratio.log2()).clamp(0.5, 4.0)
    } else {
        0.5
    };

    // Optional identity preservation against ungraded source image
    let (identity_luma_corr, identity_luma_mae, identity_hue_cos) = if let Some(src) = source_ref {
        let src_work = if src.width != w || src.height != h {
            src.crop_resize(0.0, 0.0, src.width as f32, src.height as f32, w, h)
        } else {
            src.clone()
        };
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut syy = 0.0f64;
        let mut sxy = 0.0f64;
        let mut mae = 0.0f64;
        let mut hue_sum = 0.0f64;
        let mut hue_cnt = 0u64;
        for i in 0..n {
            let srgb = [
                src_work.data[i * 3],
                src_work.data[i * 3 + 1],
                src_work.data[i * 3 + 2],
            ];
            let sl = luma_rec709(srgb) as f64;
            let ol = luma01[i];
            sx += sl;
            sy += ol;
            sxx += sl * sl;
            syy += ol * ol;
            sxy += sl * ol;
            mae += (ol - sl).abs();

            let slab = srgb_to_oklab(srgb);
            let sc = oklab_chroma(slab) as f64;
            let oc = chroma[i];
            if sc > 0.015 && oc > 0.015 {
                let dot = (slab[1] as f64) * (lab_a[i] as f64)
                    + (slab[2] as f64) * (lab_b[i] as f64);
                hue_sum += (dot / (sc * oc)).clamp(-1.0, 1.0);
                hue_cnt += 1;
            }
        }
        let mx = sx / nf;
        let my = sy / nf;
        let vx = (sxx / nf - mx * mx).max(1e-12);
        let vy = (syy / nf - my * my).max(1e-12);
        let cov = sxy / nf - mx * my;
        let corr = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
        let hcos = if hue_cnt > 16 {
            hue_sum / hue_cnt as f64
        } else {
            1.0
        };
        (Some(corr), Some(mae / nf), Some(hcos))
    } else {
        (None, None, None)
    };

    let raw_16 = [
        yavg,
        luma_std,
        luma_p05,
        luma_p50,
        luma_p99,
        oklab_p50,
        oklab_p90,
        shannon_bits,
        sobel_edge,
        orient_entropy,
        flat_ratio,
        micro_rms,
        meso_rms,
        macro_rms,
        specular_tail,
        contact_contrast,
    ];
    let norm_16 = normalize_embedding_l2(&raw_16);

    ImageOpticalProfile {
        label: label.to_string(),
        width: img.width,
        height: img.height,
        sha256: sha256.to_string(),
        raw_16,
        norm_16,
        oklab_p99,
        highlight_clip_frac: clip_cnt as f64 / nf,
        crushed_black_frac: crush_cnt as f64 / nf,
        neon_pixel_frac: neon_cnt as f64 / nf,
        rule_of_thirds_ratio,
        vignette_corner_ratio,
        quadrant_luma_std,
        halation_smoothness,
        contact_shadow_depth,
        warmth_bias,
        spectral_slope_proxy,
        tile_quality_std,
        identity_luma_corr,
        identity_luma_mae,
        identity_hue_cos,
    }
}

/// Build the immutable 16-D reference target centroid from the Labeled Reference Anchors
/// fused with public-domain real-photo setpoint bands.
pub fn build_reference_centroid(
    anchors: &[ImageOpticalProfile],
    setpoints: RealPhotoSetpoints,
) -> ReferenceCentroid {
    let mut mean_16 = [0.0f64; EMBED_DIM];
    let mut std_16 = MIN_SIGMA_16;
    let anchor_labels: Vec<String> = anchors.iter().map(|a| a.label.clone()).collect();

    if !anchors.is_empty() {
        let nf = anchors.len() as f64;
        for a in anchors {
            for i in 0..EMBED_DIM {
                mean_16[i] += a.raw_16[i];
            }
        }
        for i in 0..EMBED_DIM {
            mean_16[i] /= nf;
        }
        for i in 0..EMBED_DIM {
            let var = anchors
                .iter()
                .map(|a| (a.raw_16[i] - mean_16[i]).powi(2))
                .sum::<f64>()
                / nf;
            std_16[i] = var.sqrt().max(MIN_SIGMA_16[i]);
        }
    } else {
        mean_16 = COSINE_SCALE_16;
    }

    // Lightly anchor perceptual safety targets toward real-photo medians (15% prior)
    let mut blend_prior = |idx: usize, key: &str, w_prior: f64| {
        if let Some(b) = setpoints.bands.get(key) {
            mean_16[idx] = mean_16[idx] * (1.0 - w_prior) + b.median * w_prior;
        }
    };
    blend_prior(5, "oklab_p50", 0.15);
    blend_prior(6, "oklab_p90", 0.15);
    blend_prior(7, "shannon_bits", 0.10);
    blend_prior(9, "orient_entropy", 0.10);
    blend_prior(15, "contact_contrast", 0.15);
    // Keep reference target strictly inside anti-cartoon safety ceiling
    mean_16[6] = mean_16[6].min(0.115);
    mean_16[10] = mean_16[10].min(0.065);

    let norm_centroid_16 = normalize_embedding_l2(&mean_16);

    ReferenceCentroid {
        anchor_labels,
        mean_16,
        std_16,
        norm_centroid_16,
        real_photo_setpoints: setpoints,
    }
}

fn score_in_band(val: f64, band: &RealPhotoBand) -> f64 {
    let span = (band.p80 - band.p20).max(1e-4);
    if val >= band.p20 && val <= band.p80 {
        let half = (span * 0.5).max(1e-4);
        let dist_med = (val - band.median).abs() / half;
        (100.0 - 12.0 * dist_med.clamp(0.0, 1.0)).clamp(86.0, 100.0)
    } else {
        let excess = if val < band.p20 {
            band.p20 - val
        } else {
            val - band.p80
        };
        let norm_ex = excess / span;
        (86.0 * (-0.95 * norm_ex).exp()).clamp(5.0, 86.0)
    }
}

/// Compute cosine similarity, Mahalanobis-style z-score RMS distance, and real-photo band match.
pub fn match_against_centroid(
    profile: &ImageOpticalProfile,
    centroid: &ReferenceCentroid,
) -> ReferenceMatch {
    let mut cos = 0.0f64;
    let mut z2_sum = 0.0f64;
    let mut per_dim_z = [0.0f64; EMBED_DIM];
    for i in 0..EMBED_DIM {
        cos += profile.norm_16[i] * centroid.norm_centroid_16[i];
        let z = (profile.raw_16[i] - centroid.mean_16[i]) / centroid.std_16[i].max(1e-5);
        per_dim_z[i] = z;
        z2_sum += z * z;
    }
    let cosine_similarity = cos.clamp(-1.0, 1.0);
    let mahalanobis_z_rms = (z2_sum / EMBED_DIM as f64).sqrt();

    let band_checks: [(&str, usize); 9] = [
        ("oklab_p50", 5),
        ("oklab_p90", 6),
        ("shannon_bits", 7),
        ("sobel_edge", 8),
        ("orient_entropy", 9),
        ("flat_ratio", 10),
        ("specular_tail", 14),
        ("luma_p05", 2),
        ("contact_contrast", 15),
    ];
    let mut band_sum = 0.0f64;
    let mut band_cnt = 0usize;
    for &(key, idx) in &band_checks {
        if let Some(band) = centroid.real_photo_setpoints.bands.get(key) {
            band_sum += score_in_band(profile.raw_16[idx], band);
            band_cnt += 1;
        }
    }
    let real_photo_band_score = if band_cnt > 0 {
        band_sum / band_cnt as f64
    } else {
        80.0
    };

    // Map cosine [0.55..1.0] and Mahalanobis RMS z [0..3.5] into clean 0..100 fidelity score
    let cos_score = (((cosine_similarity - 0.55) / 0.45).clamp(0.0, 1.0)).powf(1.25) * 100.0;
    let mahal_score = (100.0 * (-0.30 * mahalanobis_z_rms).exp()).clamp(0.0, 100.0);
    let combined_reference_score =
        (0.38 * cos_score + 0.30 * mahal_score + 0.32 * real_photo_band_score).clamp(0.0, 100.0);

    ReferenceMatch {
        cosine_similarity,
        mahalanobis_z_rms,
        real_photo_band_score,
        combined_reference_score,
        per_dim_z,
    }
}

pub fn profile_to_json(profile: &ImageOpticalProfile) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert("label".into(), JsonValue::Str(profile.label.clone()));
    root.insert("width".into(), JsonValue::Number(profile.width as f64));
    root.insert("height".into(), JsonValue::Number(profile.height as f64));
    root.insert("sha256".into(), JsonValue::Str(profile.sha256.clone()));

    let mut emb = BTreeMap::new();
    for i in 0..EMBED_DIM {
        emb.insert(
            EMBED_NAMES[i].into(),
            JsonValue::Number(round_n(profile.raw_16[i], 5)),
        );
    }
    root.insert("embedding_16d_raw".into(), JsonValue::Object(emb));
    root.insert(
        "embedding_16d_l2_norm".into(),
        JsonValue::Array(
            profile
                .norm_16
                .iter()
                .map(|&v| JsonValue::Number(round_n(v, 5)))
                .collect(),
        ),
    );
    root.insert(
        "oklab_p99".into(),
        JsonValue::Number(round_n(profile.oklab_p99, 5)),
    );
    root.insert(
        "highlight_clip_frac".into(),
        JsonValue::Number(round_n(profile.highlight_clip_frac, 5)),
    );
    root.insert(
        "crushed_black_frac".into(),
        JsonValue::Number(round_n(profile.crushed_black_frac, 5)),
    );
    root.insert(
        "neon_pixel_frac".into(),
        JsonValue::Number(round_n(profile.neon_pixel_frac, 5)),
    );
    root.insert(
        "rule_of_thirds_ratio".into(),
        JsonValue::Number(round_n(profile.rule_of_thirds_ratio, 4)),
    );
    root.insert(
        "vignette_corner_ratio".into(),
        JsonValue::Number(round_n(profile.vignette_corner_ratio, 4)),
    );
    root.insert(
        "halation_smoothness".into(),
        JsonValue::Number(round_n(profile.halation_smoothness, 4)),
    );
    root.insert(
        "spectral_slope_proxy".into(),
        JsonValue::Number(round_n(profile.spectral_slope_proxy, 4)),
    );
    if let Some(corr) = profile.identity_luma_corr {
        root.insert(
            "identity_luma_corr".into(),
            JsonValue::Number(round_n(corr, 5)),
        );
    }
    if let Some(mae) = profile.identity_luma_mae {
        root.insert(
            "identity_luma_mae".into(),
            JsonValue::Number(round_n(mae, 5)),
        );
    }
    if let Some(hcos) = profile.identity_hue_cos {
        root.insert(
            "identity_hue_cos".into(),
            JsonValue::Number(round_n(hcos, 5)),
        );
    }
    JsonValue::Object(root)
}

pub fn centroid_to_json(centroid: &ReferenceCentroid) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert(
        "anchor_labels".into(),
        JsonValue::Array(
            centroid
                .anchor_labels
                .iter()
                .map(|s| JsonValue::Str(s.clone()))
                .collect(),
        ),
    );
    root.insert(
        "setpoints_source".into(),
        JsonValue::Str(centroid.real_photo_setpoints.source_label.clone()),
    );
    root.insert(
        "setpoints_sha256".into(),
        JsonValue::Str(centroid.real_photo_setpoints.source_sha256.clone()),
    );
    root.insert(
        "setpoints_loaded_from_file".into(),
        JsonValue::Bool(centroid.real_photo_setpoints.loaded_from_file),
    );
    root.insert(
        "real_photo_count".into(),
        JsonValue::Number(centroid.real_photo_setpoints.photo_count as f64),
    );

    let mut mean_m = BTreeMap::new();
    let mut std_m = BTreeMap::new();
    for i in 0..EMBED_DIM {
        mean_m.insert(
            EMBED_NAMES[i].into(),
            JsonValue::Number(round_n(centroid.mean_16[i], 5)),
        );
        std_m.insert(
            EMBED_NAMES[i].into(),
            JsonValue::Number(round_n(centroid.std_16[i], 5)),
        );
    }
    root.insert("centroid_mean_16d".into(), JsonValue::Object(mean_m));
    root.insert("centroid_std_16d".into(), JsonValue::Object(std_m));
    JsonValue::Object(root)
}
