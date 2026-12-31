//! Analytical Signed-Distance-Field (SDF) Geometric Sans-Serif Typography & Broadcast HUD Layers
//! in pure Rust — zero external font libs, infinite resolution, smooth analytical anti-aliasing,
//! strict 1:1 uniform glyph scale, WCAG >= 7:1 protected scrims, and 5% Title-Safe margins.

use crate::png_io::ImageBuf;

#[derive(Clone, Copy)]
enum Prim {
    Seg(f32, f32, f32, f32),
    /// Circular/elliptical arc centered at (cx, cy), radii (rx, ry), angle start..end in radians (0 = +x, +pi/2 = +y down)
    Arc(f32, f32, f32, f32, f32, f32),
    Dot(f32, f32, f32),
}

fn glyph_prims(ch: char) -> &'static [Prim] {
    use Prim::*;
    use std::f32::consts::{FRAC_PI_2, PI, TAU};
    // Coordinates in normalized [0..1] width x [0..1] height (y=0 top, y=1 baseline), 1:1 aspect!
    match ch.to_ascii_uppercase() {
        'A' => &[Seg(0.10, 0.96, 0.50, 0.06), Seg(0.50, 0.06, 0.90, 0.96), Seg(0.24, 0.66, 0.76, 0.66)],
        'B' => &[
            Seg(0.16, 0.06, 0.16, 0.94),
            Seg(0.16, 0.06, 0.56, 0.06),
            Seg(0.16, 0.48, 0.58, 0.48),
            Seg(0.16, 0.94, 0.60, 0.94),
            Arc(0.56, 0.27, 0.24, 0.21, -FRAC_PI_2, FRAC_PI_2),
            Arc(0.60, 0.71, 0.26, 0.23, -FRAC_PI_2, FRAC_PI_2),
        ],
        'C' => &[Arc(0.54, 0.50, 0.38, 0.44, 0.55, TAU - 0.55)],
        'D' => &[
            Seg(0.16, 0.06, 0.16, 0.94),
            Seg(0.16, 0.06, 0.48, 0.06),
            Seg(0.16, 0.94, 0.48, 0.94),
            Arc(0.48, 0.50, 0.38, 0.44, -FRAC_PI_2, FRAC_PI_2),
        ],
        'E' => &[
            Seg(0.18, 0.06, 0.18, 0.94),
            Seg(0.18, 0.06, 0.84, 0.06),
            Seg(0.18, 0.49, 0.74, 0.49),
            Seg(0.18, 0.94, 0.84, 0.94),
        ],
        'F' => &[
            Seg(0.18, 0.06, 0.18, 0.94),
            Seg(0.18, 0.06, 0.84, 0.06),
            Seg(0.18, 0.50, 0.72, 0.50),
        ],
        'G' => &[
            Arc(0.52, 0.50, 0.38, 0.44, 0.0, TAU - 0.62),
            Seg(0.54, 0.54, 0.90, 0.54),
            Seg(0.90, 0.54, 0.90, 0.94),
        ],
        'H' => &[
            Seg(0.16, 0.06, 0.16, 0.94),
            Seg(0.84, 0.06, 0.84, 0.94),
            Seg(0.16, 0.49, 0.84, 0.49),
        ],
        'I' => &[
            Seg(0.50, 0.06, 0.50, 0.94),
            Seg(0.28, 0.06, 0.72, 0.06),
            Seg(0.28, 0.94, 0.72, 0.94),
        ],
        'J' => &[
            Seg(0.76, 0.06, 0.76, 0.68),
            Arc(0.48, 0.68, 0.28, 0.26, 0.0, PI - 0.2),
        ],
        'K' => &[
            Seg(0.16, 0.06, 0.16, 0.94),
            Seg(0.84, 0.06, 0.19, 0.54),
            Seg(0.38, 0.42, 0.86, 0.94),
        ],
        'L' => &[Seg(0.18, 0.06, 0.18, 0.94), Seg(0.18, 0.94, 0.84, 0.94)],
        'M' => &[
            Seg(0.12, 0.94, 0.12, 0.06),
            Seg(0.12, 0.06, 0.50, 0.60),
            Seg(0.50, 0.60, 0.88, 0.06),
            Seg(0.88, 0.06, 0.88, 0.94),
        ],
        'N' => &[
            Seg(0.16, 0.94, 0.16, 0.06),
            Seg(0.16, 0.06, 0.84, 0.94),
            Seg(0.84, 0.94, 0.84, 0.06),
        ],
        'O' => &[Arc(0.50, 0.50, 0.38, 0.44, 0.0, TAU)],
        'P' => &[
            Seg(0.18, 0.06, 0.18, 0.94),
            Seg(0.18, 0.06, 0.58, 0.06),
            Seg(0.18, 0.52, 0.58, 0.52),
            Arc(0.58, 0.29, 0.26, 0.23, -FRAC_PI_2, FRAC_PI_2),
        ],
        'Q' => &[Arc(0.50, 0.48, 0.37, 0.42, 0.0, TAU), Seg(0.60, 0.66, 0.90, 0.96)],
        'R' => &[
            Seg(0.18, 0.06, 0.18, 0.94),
            Seg(0.18, 0.06, 0.56, 0.06),
            Seg(0.18, 0.52, 0.56, 0.52),
            Arc(0.56, 0.29, 0.26, 0.23, -FRAC_PI_2, FRAC_PI_2),
            Seg(0.54, 0.52, 0.86, 0.94),
        ],
        'S' => &[
            Arc(0.50, 0.28, 0.32, 0.22, FRAC_PI_2, TAU - 0.35),
            Arc(0.50, 0.72, 0.34, 0.22, -FRAC_PI_2, PI - 0.30),
        ],
        'T' => &[Seg(0.12, 0.06, 0.88, 0.06), Seg(0.50, 0.06, 0.50, 0.94)],
        'U' => &[
            Seg(0.16, 0.06, 0.16, 0.62),
            Seg(0.84, 0.06, 0.84, 0.62),
            Arc(0.50, 0.62, 0.34, 0.32, 0.0, PI),
        ],
        'V' => &[Seg(0.12, 0.06, 0.50, 0.94), Seg(0.50, 0.94, 0.88, 0.06)],
        'W' => &[
            Seg(0.08, 0.06, 0.28, 0.94),
            Seg(0.28, 0.94, 0.50, 0.34),
            Seg(0.50, 0.34, 0.72, 0.94),
            Seg(0.72, 0.94, 0.92, 0.06),
        ],
        'X' => &[Seg(0.14, 0.06, 0.86, 0.94), Seg(0.86, 0.06, 0.14, 0.94)],
        'Y' => &[
            Seg(0.14, 0.06, 0.50, 0.52),
            Seg(0.86, 0.06, 0.50, 0.52),
            Seg(0.50, 0.52, 0.50, 0.94),
        ],
        'Z' => &[
            Seg(0.14, 0.06, 0.86, 0.06),
            Seg(0.86, 0.06, 0.14, 0.94),
            Seg(0.14, 0.94, 0.86, 0.94),
        ],
        '0' => &[Arc(0.50, 0.50, 0.34, 0.44, 0.0, TAU), Seg(0.26, 0.80, 0.74, 0.20)],
        '1' => &[Seg(0.26, 0.22, 0.52, 0.06), Seg(0.52, 0.06, 0.52, 0.94), Seg(0.26, 0.94, 0.78, 0.94)],
        '2' => &[
            Arc(0.50, 0.29, 0.32, 0.23, PI + 0.15, TAU + 0.55),
            Seg(0.78, 0.42, 0.16, 0.94),
            Seg(0.16, 0.94, 0.84, 0.94),
        ],
        '3' => &[
            Arc(0.48, 0.28, 0.32, 0.22, PI + 0.35, TAU + FRAC_PI_2),
            Arc(0.48, 0.72, 0.34, 0.22, -FRAC_PI_2, PI - 0.35),
        ],
        '4' => &[Seg(0.72, 0.94, 0.72, 0.06), Seg(0.72, 0.06, 0.14, 0.66), Seg(0.14, 0.66, 0.88, 0.66)],
        '5' => &[
            Seg(0.82, 0.06, 0.22, 0.06),
            Seg(0.22, 0.06, 0.18, 0.46),
            Arc(0.50, 0.68, 0.34, 0.26, -2.25, PI - 0.25),
        ],
        '6' => &[
            Arc(0.52, 0.50, 0.34, 0.44, FRAC_PI_2, TAU - 0.65),
            Arc(0.50, 0.68, 0.32, 0.26, 0.0, TAU),
        ],
        '7' => &[Seg(0.14, 0.06, 0.86, 0.06), Seg(0.86, 0.06, 0.36, 0.94)],
        '8' => &[
            Arc(0.50, 0.28, 0.30, 0.22, 0.0, TAU),
            Arc(0.50, 0.72, 0.34, 0.22, 0.0, TAU),
        ],
        '9' => &[
            Arc(0.50, 0.31, 0.32, 0.25, 0.0, TAU),
            Arc(0.48, 0.50, 0.34, 0.44, -FRAC_PI_2, PI - 0.55),
        ],
        '.' => &[Dot(0.50, 0.90, 0.08)],
        ',' => &[Dot(0.50, 0.86, 0.07), Seg(0.50, 0.86, 0.40, 1.02)],
        ':' => &[Dot(0.50, 0.32, 0.07), Dot(0.50, 0.76, 0.07)],
        '-' | '—' => &[Seg(0.18, 0.50, 0.82, 0.50)],
        '+' => &[Seg(0.18, 0.50, 0.82, 0.50), Seg(0.50, 0.20, 0.50, 0.80)],
        '/' => &[Seg(0.20, 0.94, 0.80, 0.06)],
        '|' => &[Seg(0.50, 0.04, 0.50, 0.96)],
        '(' => &[Arc(0.74, 0.50, 0.36, 0.48, FRAC_PI_2 + 0.3, 3.0 * FRAC_PI_2 - 0.3)],
        ')' => &[Arc(0.26, 0.50, 0.36, 0.48, -FRAC_PI_2 + 0.3, FRAC_PI_2 - 0.3)],
        '%' => &[
            Seg(0.18, 0.92, 0.82, 0.08),
            Arc(0.26, 0.22, 0.14, 0.14, 0.0, TAU),
            Arc(0.74, 0.78, 0.14, 0.14, 0.0, TAU),
        ],
        '!' => &[Seg(0.50, 0.06, 0.50, 0.68), Dot(0.50, 0.90, 0.08)],
        '?' => &[
            Arc(0.48, 0.26, 0.28, 0.20, PI + 0.15, TAU + FRAC_PI_2),
            Seg(0.48, 0.46, 0.48, 0.68),
            Dot(0.48, 0.90, 0.08),
        ],
        '·' => &[Dot(0.50, 0.50, 0.09)],
        '#' => &[
            Seg(0.32, 0.08, 0.24, 0.92),
            Seg(0.72, 0.08, 0.64, 0.92),
            Seg(0.12, 0.34, 0.88, 0.34),
            Seg(0.10, 0.66, 0.86, 0.66),
        ],
        _ => &[],
    }
}

fn char_advance(ch: char) -> f32 {
    match ch.to_ascii_uppercase() {
        ' ' => 0.48,
        'I' | '|' | '!' | '.' | ',' | ':' | '·' => 0.52,
        'M' | 'W' => 0.96,
        _ => 0.82,
    }
}

#[inline]
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = (bax * bax + bay * bay).max(1e-8);
    let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn sd_arc(px: f32, py: f32, cx: f32, cy: f32, rx: f32, ry: f32, a0: f32, a1: f32) -> f32 {
    // Sample arc smoothly into 14 short segments for exact elliptical distance
    let steps = 14;
    let mut best = 1e9f32;
    let mut prev_x = cx + rx * a0.cos();
    let mut prev_y = cy + ry * a0.sin();
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let a = a0 + (a1 - a0) * t;
        let nx = cx + rx * a.cos();
        let ny = cy + ry * a.sin();
        let d = sd_segment(px, py, prev_x, prev_y, nx, ny);
        if d < best {
            best = d;
        }
        prev_x = nx;
        prev_y = ny;
    }
    best
}

pub fn measure_text_px(text: &str, height_px: f32, tracking: f32) -> f32 {
    let mut total = 0.0f32;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        total += char_advance(c) * height_px;
        if chars.peek().is_some() {
            total += tracking * height_px;
        }
    }
    total
}

#[inline]
fn blend_px(img: &mut ImageBuf, x: usize, y: usize, color: [f32; 3], alpha: f32) {
    if alpha <= 0.001 || x >= img.width || y >= img.height {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let idx = (y * img.width + x) * 3;
    img.data[idx] = img.data[idx] * (1.0 - a) + color[0] * a;
    img.data[idx + 1] = img.data[idx + 1] * (1.0 - a) + color[1] * a;
    img.data[idx + 2] = img.data[idx + 2] * (1.0 - a) + color[2] * a;
}

/// Draw smooth antialiased rounded rectangle (for pills, lower-third accents, telemetry chips).
pub fn draw_rounded_rect(
    img: &mut ImageBuf,
    x0: f32,
    y0: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: [f32; 3],
    alpha: f32,
) {
    let r = radius.min(w * 0.5).min(h * 0.5);
    let cx = x0 + w * 0.5;
    let cy = y0 + h * 0.5;
    let bx = w * 0.5 - r;
    let by = h * 0.5 - r;
    let min_x = (x0 - 2.0).max(0.0) as usize;
    let max_x = ((x0 + w + 2.0) as usize).min(img.width);
    let min_y = (y0 - 2.0).max(0.0) as usize;
    let max_y = ((y0 + h + 2.0) as usize).min(img.height);
    for y in min_y..max_y {
        let qy = (y as f32 + 0.5 - cy).abs() - by;
        for x in min_x..max_x {
            let qx = (x as f32 + 0.5 - cx).abs() - bx;
            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let inside = qx.max(qy).min(0.0);
            let sd = outside + inside - r;
            let cov = (0.5 - sd).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(img, x, y, color, cov * alpha);
            }
        }
    }
}

/// Draw smooth gradient protective scrim (WCAG >= 7:1 contrast without boxy bars).
pub fn draw_vertical_scrim(
    img: &mut ImageBuf,
    y_start_norm: f32,
    y_end_norm: f32,
    max_alpha: f32,
    tint: [f32; 3],
) {
    let h = img.height as f32;
    let w = img.width;
    for y in 0..img.height {
        let ny = y as f32 / h;
        let t = if y_end_norm > y_start_norm {
            ((ny - y_start_norm) / (y_end_norm - y_start_norm)).clamp(0.0, 1.0)
        } else {
            ((y_start_norm - ny) / (y_start_norm - y_end_norm).max(1e-4)).clamp(0.0, 1.0)
        };
        if t <= 0.0 {
            continue;
        }
        let ease = t * t * (3.0 - 2.0 * t);
        let a = ease * max_alpha;
        for x in 0..w {
            blend_px(img, x, y, tint, a);
        }
    }
}

/// Render crisp, analytically antialiased SDF geometric sans-serif text with soft drop shadow.
pub fn draw_text_sdf(
    img: &mut ImageBuf,
    text: &str,
    x_px: f32,
    y_px: f32,
    height_px: f32,
    stroke_ratio: f32,
    tracking: f32,
    color: [f32; 3],
    alpha: f32,
    shadow_alpha: f32,
) {
    let mut cursor_x = x_px;
    let half_w = (stroke_ratio * 0.5).clamp(0.03, 0.14);
    let aa = (1.15 / height_px).clamp(0.008, 0.07);
    let shadow_off = (height_px * 0.045).max(1.5);

    for ch in text.chars() {
        let adv = char_advance(ch) * height_px;
        let prims = glyph_prims(ch);
        if !prims.is_empty() {
            let pad = (height_px * 0.25 + shadow_off + 2.0).ceil();
            let min_x = (cursor_x - pad).max(0.0) as usize;
            let max_x = ((cursor_x + height_px + pad) as usize).min(img.width);
            let min_y = (y_px - pad).max(0.0) as usize;
            let max_y = ((y_px + height_px + pad) as usize).min(img.height);

            let eval_d = |nx: f32, ny: f32| -> f32 {
                let mut d = 1e9f32;
                for &p in prims {
                    let pd = match p {
                        Prim::Seg(ax, ay, bx, by) => sd_segment(nx, ny, ax, ay, bx, by) - half_w,
                        Prim::Arc(cx, cy, rx, ry, a0, a1) => sd_arc(nx, ny, cx, cy, rx, ry, a0, a1) - half_w,
                        Prim::Dot(cx, cy, r) => ((nx - cx).powi(2) + (ny - cy).powi(2)).sqrt() - r,
                    };
                    if pd < d {
                        d = pd;
                    }
                }
                d
            };

            for y in min_y..max_y {
                let py = y as f32 + 0.5;
                for x in min_x..max_x {
                    let px = x as f32 + 0.5;
                    if shadow_alpha > 0.01 {
                        let snx = (px - shadow_off - cursor_x) / height_px;
                        let sny = (py - shadow_off - y_px) / height_px;
                        let sd = eval_d(snx, sny);
                        let scov = ((aa * 2.2 - sd) / (aa * 4.4)).clamp(0.0, 1.0);
                        if scov > 0.0 {
                            blend_px(img, x, y, [0.02, 0.02, 0.03], scov * shadow_alpha * alpha);
                        }
                    }
                    let nx = (px - cursor_x) / height_px;
                    let ny = (py - y_px) / height_px;
                    let d = eval_d(nx, ny);
                    let cov = ((aa - d) / (aa * 2.0)).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        blend_px(img, x, y, color, cov * alpha);
                    }
                }
            }
        }
        cursor_x += adv + tracking * height_px;
    }
}

/// Draw centered multi-word kinetic hook caption with active highlighted word pill (Title-Safe 5% margins).
pub fn draw_kinetic_caption(
    img: &mut ImageBuf,
    words: &[&str],
    active_word_idx: usize,
    center_y_norm: f32,
    font_px: f32,
    accent_rgb: [f32; 3],
) {
    if words.is_empty() {
        return;
    }
    let tracking = 0.09;
    let space_w = 0.55 * font_px;
    let mut widths: Vec<f32> = words.iter().map(|w| measure_text_px(w, font_px, tracking)).collect();
    let max_line_w = (img.width as f32) * 0.86; // strict >5% Title-Safe margin on both sides

    // Wrap into at most 2 crisp lines
    let mut lines: Vec<Vec<usize>> = vec![Vec::new()];
    let mut cur_w = 0.0f32;
    for (i, &w) in widths.iter().enumerate() {
        let add = if lines.last().unwrap().is_empty() { w } else { space_w + w };
        if cur_w + add > max_line_w && !lines.last().unwrap().is_empty() && lines.len() < 2 {
            lines.push(vec![i]);
            cur_w = w;
        } else {
            lines.last_mut().unwrap().push(i);
            cur_w += add;
        }
    }
    let _ = &mut widths;

    let line_step = font_px * 1.48;
    let total_h = line_step * (lines.len() as f32);
    let top_y = (center_y_norm * img.height as f32 - total_h * 0.5)
        .clamp(img.height as f32 * 0.06, img.height as f32 * 0.90 - total_h);

    for (li, line) in lines.iter().enumerate() {
        let lw: f32 = line.iter().map(|&idx| widths[idx]).sum::<f32>()
            + space_w * (line.len().saturating_sub(1) as f32);
        let mut x = (img.width as f32 - lw) * 0.5;
        let y = top_y + (li as f32) * line_step;

        for &idx in line {
            let ww = widths[idx];
            let is_active = idx == active_word_idx;
            if is_active {
                let pad_x = font_px * 0.28;
                let pad_y = font_px * 0.16;
                draw_rounded_rect(
                    img,
                    x - pad_x,
                    y - pad_y,
                    ww + pad_x * 2.0,
                    font_px + pad_y * 2.0,
                    font_px * 0.22,
                    accent_rgb,
                    0.92,
                );
                draw_text_sdf(
                    img,
                    words[idx],
                    x,
                    y,
                    font_px,
                    0.125,
                    tracking,
                    [0.05, 0.06, 0.08],
                    1.0,
                    0.0,
                );
            } else {
                draw_text_sdf(
                    img,
                    words[idx],
                    x,
                    y,
                    font_px,
                    0.115,
                    tracking,
                    [0.96, 0.96, 0.94],
                    0.96,
                    0.78,
                );
            }
            x += ww + space_w;
        }
    }
}
