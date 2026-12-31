//! Photographic Optical Layers & Edge-Preserving Filters in pure multi-threaded Rust:
//! - O(N) Box & Integral-Image Guided Edge-Preserving Filter (forked from omnilayer.py)
//! - Optical Film Halation (red-orange emulsion scatter)
//! - Micro-Contrast LEADR Local Detail Restoration
//! - Anamorphic Highlight Streak & Depth-of-Field Bokeh
//! - 35mm Organic Luminance-Weighted Film Grain + Lens Vignette + Subtle Chromatic Edge

use crate::color::luma_rec709;
use crate::png_io::ImageBuf;

/// Separable O(N) sliding-window box blur on a single-channel f32 plane.
pub fn box_blur_plane(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as isize;
    let diam = (2 * radius + 1) as f32;

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        let mut acc = 0.0f32;
        for dx in -r..=r {
            let sx = dx.clamp(0, (w - 1) as isize) as usize;
            acc += src[row + sx];
        }
        tmp[row] = acc / diam;
        for x in 1..w {
            let rem_x = (x as isize - 1 - r).clamp(0, (w - 1) as isize) as usize;
            let add_x = (x as isize + r).clamp(0, (w - 1) as isize) as usize;
            acc += src[row + add_x] - src[row + rem_x];
            tmp[row + x] = acc / diam;
        }
    }

    // Vertical pass
    for x in 0..w {
        let mut acc = 0.0f32;
        for dy in -r..=r {
            let sy = dy.clamp(0, (h - 1) as isize) as usize;
            acc += tmp[sy * w + x];
        }
        dst[x] = acc / diam;
        for y in 1..h {
            let rem_y = (y as isize - 1 - r).clamp(0, (h - 1) as isize) as usize;
            let add_y = (y as isize + r).clamp(0, (h - 1) as isize) as usize;
            acc += tmp[add_y * w + x] - tmp[rem_y * w + x];
            dst[y * w + x] = acc / diam;
        }
    }
    dst
}

/// 3-pass box blur approximates Gaussian with sigma ~= radius * 0.85 in O(N) time.
pub fn gaussian_approx_rgb(img: &ImageBuf, radius: usize) -> ImageBuf {
    let n = img.width * img.height;
    let mut planes = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for i in 0..n {
        planes[0][i] = img.data[i * 3];
        planes[1][i] = img.data[i * 3 + 1];
        planes[2][i] = img.data[i * 3 + 2];
    }
    let w = img.width;
    let h = img.height;
    let blurred: Vec<Vec<f32>> = std::thread::scope(|s| {
        let h0 = s.spawn(|| {
            let a = box_blur_plane(&planes[0], w, h, radius);
            let b = box_blur_plane(&a, w, h, radius);
            box_blur_plane(&b, w, h, radius)
        });
        let h1 = s.spawn(|| {
            let a = box_blur_plane(&planes[1], w, h, radius);
            let b = box_blur_plane(&a, w, h, radius);
            box_blur_plane(&b, w, h, radius)
        });
        let h2 = s.spawn(|| {
            let a = box_blur_plane(&planes[2], w, h, radius);
            let b = box_blur_plane(&a, w, h, radius);
            box_blur_plane(&b, w, h, radius)
        });
        vec![h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap()]
    });
    let mut out = ImageBuf::new(w, h);
    for i in 0..n {
        out.data[i * 3] = blurred[0][i];
        out.data[i * 3 + 1] = blurred[1][i];
        out.data[i * 3 + 2] = blurred[2][i];
    }
    out
}

/// Fast O(N) Guided Filter (He et al. 2010) — forked & rewritten from omnilayer.py!
/// Smooths flat regions while keeping crisp structural edges (zero haloing).
pub fn guided_filter_plane(guide: &[f32], src: &[f32], w: usize, h: usize, radius: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    let mean_i = box_blur_plane(guide, w, h, radius);
    let mean_p = box_blur_plane(src, w, h, radius);
    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for idx in 0..n {
        ii[idx] = guide[idx] * guide[idx];
        ip[idx] = guide[idx] * src[idx];
    }
    let mean_ii = box_blur_plane(&ii, w, h, radius);
    let mean_ip = box_blur_plane(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for idx in 0..n {
        let var_i = (mean_ii[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = mean_ip[idx] - mean_i[idx] * mean_p[idx];
        a[idx] = cov_ip / (var_i + eps);
        b[idx] = mean_p[idx] - a[idx] * mean_i[idx];
    }
    let mean_a = box_blur_plane(&a, w, h, radius);
    let mean_b = box_blur_plane(&b, w, h, radius);
    let mut q = vec![0.0f32; n];
    for idx in 0..n {
        q[idx] = (mean_a[idx] * guide[idx] + mean_b[idx]).clamp(0.0, 1.0);
    }
    q
}

/// Edge-preserving micro-detail enhancement (Guided Detail Restore + LEADR micro-contrast).
/// Boosts tactile Meso/Micro surface texture (stone pores, concrete grain, brushed steel)
/// without creating ringing halos around bright silhouettes.
pub fn apply_guided_detail_restore(img: &mut ImageBuf, radius: usize, eps: f32, boost: f32) {
    let w = img.width;
    let h = img.height;
    let n = w * h;
    let mut luma = vec![0.0f32; n];
    for i in 0..n {
        luma[i] = luma_rec709([img.data[i * 3], img.data[i * 3 + 1], img.data[i * 3 + 2]]);
    }
    let base = guided_filter_plane(&luma, &luma, w, h, radius, eps);
    for i in 0..n {
        let detail = luma[i] - base[i];
        // Attenuate boost in extreme crushed blacks/highlights to prevent digital noise amplification
        let mid_mask = (4.0 * luma[i] * (1.0 - luma[i])).clamp(0.15, 1.0);
        let delta = detail * boost * mid_mask;
        for c in 0..3 {
            img.data[i * 3 + c] = (img.data[i * 3 + c] + delta).clamp(0.0, 1.0);
        }
    }
}

/// Physical 35mm Film Halation: bright highlights scatter warm red-orange glow through film base.
pub fn apply_film_halation(img: &mut ImageBuf, threshold: f32, strength: f32, radius: usize) {
    let w = img.width;
    let h = img.height;
    let n = w * h;
    let mut bright = ImageBuf::new(w, h);
    for i in 0..n {
        let r = img.data[i * 3];
        let g = img.data[i * 3 + 1];
        let b = img.data[i * 3 + 2];
        let l = luma_rec709([r, g, b]);
        if l > threshold {
            let k = ((l - threshold) / (1.0 - threshold).max(0.05)).powf(1.4);
            bright.data[i * 3] = r * k * 1.15;
            bright.data[i * 3 + 1] = g * k * 0.48;
            bright.data[i * 3 + 2] = b * k * 0.16;
        }
    }
    let glow = gaussian_approx_rgb(&bright, radius);
    for i in 0..n {
        for c in 0..3 {
            let base = img.data[i * 3 + c];
            let add = glow.data[i * 3 + c] * strength;
            // Screen-like highlight blend avoids clipping into harsh neon
            img.data[i * 3 + c] = (1.0 - (1.0 - base) * (1.0 - add.clamp(0.0, 0.85))).clamp(0.0, 1.0);
        }
    }
}

/// Subtle horizontal anamorphic lens streak on specular peaks.
pub fn apply_anamorphic_streak(img: &mut ImageBuf, threshold: f32, strength: f32, radius_x: usize) {
    let w = img.width;
    let h = img.height;
    let n = w * h;
    let mut hr = vec![0.0f32; n];
    let mut hg = vec![0.0f32; n];
    let mut hb = vec![0.0f32; n];
    for i in 0..n {
        let r = img.data[i * 3];
        let g = img.data[i * 3 + 1];
        let b = img.data[i * 3 + 2];
        let l = luma_rec709([r, g, b]);
        if l > threshold {
            let k = ((l - threshold) / (1.0 - threshold).max(0.05)).powf(1.8);
            // Restrained cool-amber cinema anamorphic coating (non-cartoon)
            hr[i] = k * (0.65 * r + 0.25);
            hg[i] = k * (0.75 * g + 0.30);
            hb[i] = k * (0.95 * b + 0.40);
        }
    }
    // Purely horizontal multi-pass blur for classic cinema streak
    let blur_h = |src: &[f32]| -> Vec<f32> {
        let mut cur = src.to_vec();
        let mut nxt = vec![0.0f32; n];
        let r = radius_x as isize;
        let diam = (2 * radius_x + 1) as f32;
        for _ in 0..2 {
            for y in 0..h {
                let row = y * w;
                let mut acc = 0.0f32;
                for dx in -r..=r {
                    acc += cur[row + dx.clamp(0, (w - 1) as isize) as usize];
                }
                nxt[row] = acc / diam;
                for x in 1..w {
                    let rem = (x as isize - 1 - r).clamp(0, (w - 1) as isize) as usize;
                    let add = (x as isize + r).clamp(0, (w - 1) as isize) as usize;
                    acc += cur[row + add] - cur[row + rem];
                    nxt[row + x] = acc / diam;
                }
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        cur
    };
    let sr = blur_h(&hr);
    let sg = blur_h(&hg);
    let sb = blur_h(&hb);
    for i in 0..n {
        img.data[i * 3] = (img.data[i * 3] + sr[i] * strength).clamp(0.0, 1.0);
        img.data[i * 3 + 1] = (img.data[i * 3 + 1] + sg[i] * strength).clamp(0.0, 1.0);
        img.data[i * 3 + 2] = (img.data[i * 3 + 2] + sb[i] * strength).clamp(0.0, 1.0);
    }
}

/// Optical cinema depth-of-field tilt/focus-band bokeh.
pub fn apply_optical_dof_band(img: &mut ImageBuf, focus_y: f32, band_half: f32, blur_radius: usize, mix: f32) {
    if blur_radius == 0 || mix <= 0.001 {
        return;
    }
    let blurred = gaussian_approx_rgb(img, blur_radius);
    let w = img.width;
    let h = img.height;
    for y in 0..h {
        let ny = y as f32 / (h.max(1) as f32);
        let dist = ((ny - focus_y).abs() - band_half).max(0.0);
        let t = (dist / (0.35f32)).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t) * mix;
        if smooth <= 0.001 {
            continue;
        }
        for x in 0..w {
            let idx = (y * w + x) * 3;
            for c in 0..3 {
                img.data[idx + c] = img.data[idx + c] * (1.0 - smooth) + blurred.data[idx + c] * smooth;
            }
        }
    }
}

/// Subtle physical lens chromatic micro-dispersion at frame edges.
pub fn apply_chromatic_edge(img: &mut ImageBuf, shift_px: f32) {
    if shift_px.abs() < 0.05 {
        return;
    }
    let src = img.clone();
    let w = img.width as f32;
    let h = img.height as f32;
    let cx = 0.5 * w;
    let cy = 0.5 * h;
    let max_r = (cx * cx + cy * cy).sqrt().max(1.0);
    for y in 0..img.height {
        for x in 0..img.width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r_norm = (dx * dx + dy * dy).sqrt() / max_r;
            let amount = r_norm * r_norm * shift_px;
            let ux = (x as f32 + (dx / max_r) * amount) / (w - 1.0).max(1.0);
            let uy = (y as f32 + (dy / max_r) * amount) / (h - 1.0).max(1.0);
            let bx = (x as f32 - (dx / max_r) * amount) / (w - 1.0).max(1.0);
            let by = (y as f32 - (dy / max_r) * amount) / (h - 1.0).max(1.0);
            let r_sample = src.sample_bilinear(ux, uy)[0];
            let g_sample = src.get_rgb(x, y)[1];
            let b_sample = src.sample_bilinear(bx, by)[2];
            img.set_rgb(x, y, [r_sample, g_sample, b_sample]);
        }
    }
}

/// Restrained physical lens vignette (clamped <= 0.25 per cinema-quality-and-antipatterns!).
pub fn apply_vignette(img: &mut ImageBuf, strength: f32) {
    let s = strength.clamp(0.0, 0.25);
    let w = img.width as f32;
    let h = img.height as f32;
    for y in 0..img.height {
        let dy = (y as f32 / h - 0.5) * 2.0;
        for x in 0..img.width {
            let dx = (x as f32 / w - 0.5) * 2.0;
            let r2 = (dx * dx + dy * dy) * 0.5;
            let atten = (1.0 - s * r2.powf(1.35)).clamp(0.72, 1.0);
            let idx = (y * img.width + x) * 3;
            img.data[idx] *= atten;
            img.data[idx + 1] *= atten;
            img.data[idx + 2] *= atten;
        }
    }
}

/// Organic 35mm emulsion film micro-grain (luminance-bell weighted, subtle multi-channel correlation).
pub fn apply_film_grain_35mm(img: &mut ImageBuf, amount: f32, frame_seed: u64) {
    if amount <= 0.0001 {
        return;
    }
    let w = img.width;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let rows_per_chunk = (img.height + threads - 1) / threads;
    std::thread::scope(|s| {
        for (ti, chunk) in img.data.chunks_mut(rows_per_chunk * w * 3).enumerate() {
            let y_start = ti * rows_per_chunk;
            s.spawn(move || {
                let rows = chunk.len() / (w * 3);
                for ly in 0..rows {
                    let y = (y_start + ly) as u64;
                    for x in 0..w {
                        // Fast deterministic spatial+temporal splitmix hash -> triangular bell noise
                        let mut z = (x as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ y.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                            ^ frame_seed.wrapping_mul(0x94D0_49BB_1331_11EB);
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        let u1 = ((z & 0xFFFF) as f32) / 65535.0;
                        let u2 = (((z >> 16) & 0xFFFF) as f32) / 65535.0;
                        let u3 = (((z >> 32) & 0xFFFF) as f32) / 65535.0;
                        let mono = (u1 + u2 - 1.0) * amount; // triangular distribution in [-amount, amount]
                        let chroma = (u3 - 0.5) * amount * 0.28;

                        let idx = (ly * w + x) * 3;
                        let l = luma_rec709([chunk[idx], chunk[idx + 1], chunk[idx + 2]]);
                        // Film grain peaks in midtones, rolls off in deep blacks and bright highlights
                        let weight = (0.32 + 1.45 * l * (1.0 - l)).clamp(0.18, 1.0);
                        chunk[idx] = (chunk[idx] + (mono + chroma) * weight).clamp(0.0, 1.0);
                        chunk[idx + 1] = (chunk[idx + 1] + (mono - 0.5 * chroma) * weight).clamp(0.0, 1.0);
                        chunk[idx + 2] = (chunk[idx + 2] + (mono - chroma) * weight).clamp(0.0, 1.0);
                    }
                }
            });
        }
    });
}
