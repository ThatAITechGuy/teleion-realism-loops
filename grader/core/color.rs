//! Photorealistic Cinema Color Science in pure Rust:
//! - Exact sRGB <-> Linear transfer
//! - Exact OKLab perceptual space (Lightness L, a, b, Chroma C, Hue)
//! - AgX Filmic Tone Mapping (Blender 4/5 inset/outset perceptual matrix + sigmoid)
//! - Analytic Kodak 2383 Print Film LUT (warm highlight rolloff, slate-cyan shadows)
//! - Anti-Cartoon OKLab Chroma Ceiling Guard (AP-R14: P90 <= 0.145)

use crate::png_io::ImageBuf;

#[inline]
pub fn srgb_to_linear_ch(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_ch(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    [srgb_to_linear_ch(rgb[0]), srgb_to_linear_ch(rgb[1]), srgb_to_linear_ch(rgb[2])]
}

#[inline]
pub fn linear_to_srgb(rgb: [f32; 3]) -> [f32; 3] {
    [linear_to_srgb_ch(rgb[0]), linear_to_srgb_ch(rgb[1]), linear_to_srgb_ch(rgb[2])]
}

#[inline]
pub fn luma_rec709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Convert sRGB [0,1] pixel to OKLab (L, a, b). Matches anti_cartoon_guard_graph.py exactly.
#[inline]
pub fn srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let lin = srgb_to_linear(rgb);
    linear_to_oklab(lin)
}

#[inline]
pub fn linear_to_oklab(lin: [f32; 3]) -> [f32; 3] {
    let r = lin[0].max(0.0) as f64;
    let g = lin[1].max(0.0) as f64;
    let b = lin[2].max(0.0) as f64;

    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.0).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.0).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.0).cbrt();

    let ll = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    let aa = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    let bb = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
    [ll as f32, aa as f32, bb as f32]
}

#[inline]
pub fn oklab_to_linear(lab: [f32; 3]) -> [f32; 3] {
    let ll = lab[0] as f64;
    let a = lab[1] as f64;
    let b = lab[2] as f64;
    let l_ = ll + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = ll - 0.1055613458 * a - 0.0638541728 * b;
    let s_ = ll - 0.0894841775 * a - 1.2914855480 * b;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let bv = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    [r.clamp(0.0, 1.0) as f32, g.clamp(0.0, 1.0) as f32, bv.clamp(0.0, 1.0) as f32]
}

#[inline]
pub fn oklab_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    linear_to_srgb(oklab_to_linear(lab))
}

#[inline]
pub fn oklab_chroma(lab: [f32; 3]) -> f32 {
    (lab[1] * lab[1] + lab[2] * lab[2]).sqrt()
}

/// AgX Filmic Tone Mapper (Troy Sobotka / Blender 4-5 perceptual inset + 6th-order sigmoid).
#[inline]
pub fn agx_tonemap_linear(rgb: [f32; 3], exposure_ev: f32) -> [f32; 3] {
    let gain = 2.0f32.powf(exposure_ev);
    let r = (rgb[0] * gain).max(1e-6);
    let g = (rgb[1] * gain).max(1e-6);
    let b = (rgb[2] * gain).max(1e-6);

    // AgX inset matrix (gentle cross-channel attenuation to prevent hue skew on highlights)
    let ir = 0.84247906 * r + 0.07843360 * g + 0.07922375 * b;
    let ig = 0.04232824 * r + 0.87846864 * g + 0.07916613 * b;
    let ib = 0.04237565 * r + 0.07843360 * g + 0.87914297 * b;

    const MIN_EV: f32 = -12.47393;
    const MAX_EV: f32 = 4.026069;
    let log_norm = |v: f32| -> f32 {
        let lv = v.max(1e-6).log2().clamp(MIN_EV, MAX_EV);
        (lv - MIN_EV) / (MAX_EV - MIN_EV)
    };
    let agx_curve = |x: f32| -> f32 {
        let x2 = x * x;
        let x4 = x2 * x2;
        (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232)
            .clamp(0.0, 1.0)
    };

    let cr = agx_curve(log_norm(ir));
    let cg = agx_curve(log_norm(ig));
    let cb = agx_curve(log_norm(ib));

    // AgX outset matrix back to display sRGB-encoded space, then convert to linear
    let or = (1.19687900 * cr - 0.09802088 * cg - 0.09902974 * cb).clamp(0.0, 1.0);
    let og = (-0.05289685 * cr + 1.15190313 * cg - 0.09896118 * cb).clamp(0.0, 1.0);
    let ob = (-0.05297163 * cr - 0.09804345 * cg + 1.15107367 * cb).clamp(0.0, 1.0);
    [or, og, ob]
}

/// Analytic Kodak 2383 Print Film LUT (matches cinema_core_v2.js).
/// Adds cool slate-cyan shadows, warm ivory highlights, subtle S-curve contrast, and toe anchor.
#[inline]
pub fn kodak_2383_grade(srgb: [f32; 3], strength: f32, warmth: f32, shadow_cyan: f32, contrast: f32) -> [f32; 3] {
    let lum = luma_rec709(srgb);
    let shadow_w = (1.0 - lum).powf(2.1);
    let mid_w = (4.0 * lum * (1.0 - lum)).clamp(0.0, 1.0);
    let high_w = lum.powf(1.8);

    // Filmic S-curve anchored to preserve toe detail
    let scurve = |v: f32| -> f32 {
        let centered = v - 0.5;
        let curved = 0.5 + centered * (1.0 + (contrast - 1.0) * (1.0 - 2.6 * centered * centered));
        // Gentle print toe & highlight shoulder
        let toe = 0.012 * (1.0 - curved).powf(3.0);
        (curved + toe).clamp(0.0, 1.0)
    };

    let mut r = scurve(srgb[0]);
    let mut g = scurve(srgb[1]);
    let mut b = scurve(srgb[2]);

    // Kodak 2383 split toning: cool shadows, subtle warm gold highlights, filmic skin/midtone density
    r += shadow_w * (-0.022 * shadow_cyan) + high_w * (0.036 * warmth) + mid_w * (0.008 * warmth);
    g += shadow_w * (0.004 * shadow_cyan) + high_w * (0.016 * warmth);
    b += shadow_w * (0.034 * shadow_cyan) - high_w * (0.026 * warmth);

    // Subtle filmic subtractive saturation (richer shadows/mids without neon spikes)
    let nl = luma_rec709([r, g, b]);
    let sat_boost = 1.0 + 0.06 * mid_w - 0.14 * high_w;
    r = (nl + (r - nl) * sat_boost).clamp(0.0, 1.0);
    g = (nl + (g - nl) * sat_boost).clamp(0.0, 1.0);
    b = (nl + (b - nl) * sat_boost).clamp(0.0, 1.0);

    let t = strength.clamp(0.0, 1.0);
    [
        srgb[0] + (r - srgb[0]) * t,
        srgb[1] + (g - srgb[1]) * t,
        srgb[2] + (b - srgb[2]) * t,
    ]
}

/// Soft-shoulder OKLab chroma ceiling enforcer (AP-R14: ensures OKLab P90 <= 0.145, zero neon cartoon).
pub fn apply_oklab_chroma_ceiling(img: &mut ImageBuf, soft_cap: f32, hard_cap: f32) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let chunk_floats = ((img.data.len() / 3 + threads - 1) / threads) * 3;
    std::thread::scope(|s| {
        for chunk in img.data.chunks_mut(chunk_floats) {
            s.spawn(move || {
                for px in chunk.chunks_exact_mut(3) {
                    let mut lab = srgb_to_oklab([px[0], px[1], px[2]]);
                    let c = oklab_chroma(lab);
                    if c > soft_cap {
                        let excess = c - soft_cap;
                        let span = (hard_cap - soft_cap).max(1e-4);
                        let new_c = soft_cap + span * (excess / span).tanh();
                        let scale = new_c / c;
                        lab[1] *= scale;
                        lab[2] *= scale;
                        let out = oklab_to_srgb(lab);
                        px[0] = out[0];
                        px[1] = out[1];
                        px[2] = out[2];
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_oklab_roundtrip() {
        let orig = [0.62, 0.44, 0.31];
        let lab = srgb_to_oklab(orig);
        let back = oklab_to_srgb(lab);
        for i in 0..3 {
            assert!((orig[i] - back[i]).abs() < 1e-3);
        }
    }
    #[test]
    fn test_chroma_cap() {
        let mut img = ImageBuf::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                img.set_rgb(x, y, [0.0, 1.0, 1.0]); // harsh neon cyan
            }
        }
        apply_oklab_chroma_ceiling(&mut img, 0.11, 0.14);
        let lab = srgb_to_oklab(img.get_rgb(4, 4));
        assert!(oklab_chroma(lab) <= 0.141);
    }
}
