//! Pure-Rust SVG path (`d="..."`) parser and curve flattener for continuous touch strokes.
//!
//! Supports all standard W3C SVG 1.1 / SVG 2 path commands (`M/m`, `L/l`, `H/h`, `V/v`,
//! `C/c`, `S/s`, `Q/q`, `T/t`, `A/a`, `Z/z`), splitting multi-subpath inputs into individual
//! polylines suitable for [`crate::ProtocolSession::hid_strokes`].

use crate::error::{ProtocolError, ProtocolResult};

/// Optional coordinate transform applied to flattened SVG path sub-polylines.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgPathTransform {
    /// Uniform scale multiplier (default `1.0` when `fit_box` is not provided).
    pub scale: Option<f64>,
    /// X offset in target coordinates (default `0.0`).
    pub offset_x: f64,
    /// Y offset in target coordinates (default `0.0`).
    pub offset_y: f64,
    /// Optional target bounding box `(x, y, width, height)` to fit & center the SVG path into
    /// while preserving aspect ratio. Overrides `scale`/`offset_x`/`offset_y` when set.
    pub fit_box: Option<(f64, f64, f64, f64)>,
    /// Curve subdivisions per cubic/quadratic Bezier or arc segment (default `16`, clamped `4..=64`).
    pub curve_steps: Option<usize>,
}

/// Parse an SVG `d` attribute string into one or more continuous polylines `(x, y)`.
///
/// Each `M`/`m` subpath with at least 2 distinct points produces one polyline in the output.
/// Curves (`C/S/Q/T/A`) are flattened into smooth point sequences, while sharp corners between
/// straight commands (`L/H/V/Z`) remain exact vertices so downstream sharp-corner resampling
/// preserves crisp geometric angles.
pub fn flatten_svg_path(
    d: &str,
    transform: SvgPathTransform,
) -> ProtocolResult<Vec<Vec<(f64, f64)>>> {
    let tokens = tokenize_svg_path(d)?;
    if tokens.is_empty() {
        return Err(ProtocolError::InvalidArgument("svg_path is empty".into()));
    }
    let curve_steps = transform.curve_steps.unwrap_or(16).clamp(4, 64);

    let mut subpaths: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();

    let mut idx = 0usize;
    let mut cmd: Option<char> = None;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut start_x = 0.0f64;
    let mut start_y = 0.0f64;
    let mut last_cubic_ctrl: Option<(f64, f64)> = None;
    let mut last_quad_ctrl: Option<(f64, f64)> = None;

    let flush = |cur: &mut Vec<(f64, f64)>, out: &mut Vec<Vec<(f64, f64)>>| {
        if cur.len() >= 2 {
            out.push(std::mem::take(cur));
        } else {
            cur.clear();
        }
    };

    while idx < tokens.len() {
        match tokens[idx] {
            Token::Cmd(c) => {
                cmd = Some(c);
                idx += 1;
                if matches!(c, 'Z' | 'z') {
                    if !current.is_empty()
                        && ((cx - start_x).abs() > 1e-6 || (cy - start_y).abs() > 1e-6)
                    {
                        current.push((start_x, start_y));
                    }
                    cx = start_x;
                    cy = start_y;
                    last_cubic_ctrl = None;
                    last_quad_ctrl = None;
                    flush(&mut current, &mut subpaths);
                    cmd = None;
                    continue;
                }
            }
            Token::Num(_) => {
                if cmd.is_none() {
                    return Err(ProtocolError::InvalidArgument(
                        "svg_path must start with a path command (e.g. M)".into(),
                    ));
                }
            }
        }

        let Some(active_cmd) = cmd else {
            continue;
        };

        // Ensure at least one number follows non-Z commands when the command was just read.
        if idx >= tokens.len() || matches!(tokens[idx], Token::Cmd(_)) {
            continue;
        }

        match active_cmd {
            'M' | 'm' => {
                let (x, y) = read_pair(&tokens, &mut idx)?;
                flush(&mut current, &mut subpaths);
                if active_cmd == 'm' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                start_x = cx;
                start_y = cy;
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                // Per SVG spec, subsequent coordinate pairs after M/m are implicit L/l.
                cmd = Some(if active_cmd == 'm' { 'l' } else { 'L' });
            }
            'L' | 'l' => {
                let (x, y) = read_pair(&tokens, &mut idx)?;
                if active_cmd == 'l' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                if current.is_empty() {
                    current.push((start_x, start_y));
                }
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'H' | 'h' => {
                let x = read_num(&tokens, &mut idx)?;
                if active_cmd == 'h' {
                    cx += x;
                } else {
                    cx = x;
                }
                if current.is_empty() {
                    current.push((start_x, start_y));
                }
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'V' | 'v' => {
                let y = read_num(&tokens, &mut idx)?;
                if active_cmd == 'v' {
                    cy += y;
                } else {
                    cy = y;
                }
                if current.is_empty() {
                    current.push((start_x, start_y));
                }
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'C' | 'c' => {
                let (x1, y1) = read_pair(&tokens, &mut idx)?;
                let (x2, y2) = read_pair(&tokens, &mut idx)?;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y, c2x, c2y, ex, ey) = if active_cmd == 'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x1, y1, x2, y2, x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * u * cx
                        + 3.0 * u * u * t * c1x
                        + 3.0 * u * t * t * c2x
                        + t * t * t * ex;
                    let py = u * u * u * cy
                        + 3.0 * u * u * t * c1y
                        + 3.0 * u * t * t * c2y
                        + t * t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_cubic_ctrl = Some((c2x, c2y));
                last_quad_ctrl = None;
            }
            'S' | 's' => {
                let (x2, y2) = read_pair(&tokens, &mut idx)?;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y) = match last_cubic_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let (c2x, c2y, ex, ey) = if active_cmd == 's' {
                    (cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x2, y2, x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * u * cx
                        + 3.0 * u * u * t * c1x
                        + 3.0 * u * t * t * c2x
                        + t * t * t * ex;
                    let py = u * u * u * cy
                        + 3.0 * u * u * t * c1y
                        + 3.0 * u * t * t * c2y
                        + t * t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_cubic_ctrl = Some((c2x, c2y));
                last_quad_ctrl = None;
            }
            'Q' | 'q' => {
                let (x1, y1) = read_pair(&tokens, &mut idx)?;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y, ex, ey) = if active_cmd == 'q' {
                    (cx + x1, cy + y1, cx + x, cy + y)
                } else {
                    (x1, y1, x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * cx + 2.0 * u * t * c1x + t * t * ex;
                    let py = u * u * cy + 2.0 * u * t * c1y + t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_quad_ctrl = Some((c1x, c1y));
                last_cubic_ctrl = None;
            }
            'T' | 't' => {
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y) = match last_quad_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let (ex, ey) = if active_cmd == 't' {
                    (cx + x, cy + y)
                } else {
                    (x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * cx + 2.0 * u * t * c1x + t * t * ex;
                    let py = u * u * cy + 2.0 * u * t * c1y + t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_quad_ctrl = Some((c1x, c1y));
                last_cubic_ctrl = None;
            }
            'A' | 'a' => {
                let rx = read_num(&tokens, &mut idx)?;
                let ry = read_num(&tokens, &mut idx)?;
                let x_rot_deg = read_num(&tokens, &mut idx)?;
                let large_arc = read_num(&tokens, &mut idx)? != 0.0;
                let sweep = read_num(&tokens, &mut idx)? != 0.0;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (ex, ey) = if active_cmd == 'a' {
                    (cx + x, cy + y)
                } else {
                    (x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                flatten_svg_arc(
                    cx,
                    cy,
                    rx,
                    ry,
                    x_rot_deg,
                    large_arc,
                    sweep,
                    ex,
                    ey,
                    curve_steps,
                    &mut current,
                );
                cx = ex;
                cy = ey;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            other => {
                return Err(ProtocolError::InvalidArgument(format!(
                    "unsupported SVG path command '{other}'"
                )));
            }
        }
    }
    flush(&mut current, &mut subpaths);

    if subpaths.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "svg_path produced no drawable subpaths with >= 2 points".into(),
        ));
    }

    if let Some((bx, by, bw, bh)) = transform.fit_box {
        if !bx.is_finite()
            || !by.is_finite()
            || !bw.is_finite()
            || !bh.is_finite()
            || bw <= 0.0
            || bh <= 0.0
        {
            return Err(ProtocolError::InvalidArgument(
                "svg_path fit_box width and height must be finite and > 0".into(),
            ));
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for path in &subpaths {
            for &(px, py) in path {
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }
        let src_w = (max_x - min_x).max(1e-6);
        let src_h = (max_y - min_y).max(1e-6);
        let scale = (bw / src_w).min(bh / src_h);
        let pad_x = bx + (bw - src_w * scale) * 0.5;
        let pad_y = by + (bh - src_h * scale) * 0.5;
        for path in &mut subpaths {
            for pt in path.iter_mut() {
                pt.0 = pad_x + (pt.0 - min_x) * scale;
                pt.1 = pad_y + (pt.1 - min_y) * scale;
            }
        }
    } else {
        let s = transform.scale.unwrap_or(1.0);
        if !s.is_finite() || s <= 0.0 {
            return Err(ProtocolError::InvalidArgument(
                "svg_path scale must be finite and > 0".into(),
            ));
        }
        if (s - 1.0).abs() > 1e-9
            || transform.offset_x.abs() > 1e-9
            || transform.offset_y.abs() > 1e-9
        {
            for path in &mut subpaths {
                for pt in path.iter_mut() {
                    pt.0 = transform.offset_x + pt.0 * s;
                    pt.1 = transform.offset_y + pt.1 * s;
                }
            }
        }
    }

    Ok(subpaths)
}

#[derive(Debug, Clone, Copy)]
enum Token {
    Cmd(char),
    Num(f64),
}

fn tokenize_svg_path(d: &str) -> ProtocolResult<Vec<Token>> {
    let bytes = d.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() {
            out.push(Token::Cmd(b as char));
            i += 1;
            continue;
        }
        // Parse number: optional sign, digits, optional '.', optional exponent.
        let start = i;
        if b == b'+' || b == b'-' {
            i += 1;
        }
        let mut saw_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                saw_digit = true;
                i += 1;
            }
        }
        if !saw_digit {
            return Err(ProtocolError::InvalidArgument(format!(
                "unexpected character '{}' in svg_path at byte {start}",
                bytes[start] as char
            )));
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let exp_start = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let mut exp_digits = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                exp_digits = true;
                i += 1;
            }
            if !exp_digits {
                i = exp_start;
            }
        }
        let num_str = &d[start..i];
        let val: f64 = num_str.parse().map_err(|_| {
            ProtocolError::InvalidArgument(format!("invalid number '{num_str}' in svg_path"))
        })?;
        if !val.is_finite() {
            return Err(ProtocolError::InvalidArgument(
                "non-finite number in svg_path".into(),
            ));
        }
        out.push(Token::Num(val));
    }
    Ok(out)
}

fn read_num(tokens: &[Token], idx: &mut usize) -> ProtocolResult<f64> {
    match tokens.get(*idx) {
        Some(Token::Num(v)) => {
            *idx += 1;
            Ok(*v)
        }
        _ => Err(ProtocolError::InvalidArgument(
            "unexpected end of numeric arguments in svg_path".into(),
        )),
    }
}

fn read_pair(tokens: &[Token], idx: &mut usize) -> ProtocolResult<(f64, f64)> {
    let x = read_num(tokens, idx)?;
    let y = read_num(tokens, idx)?;
    Ok((x, y))
}

/// Flatten an SVG elliptical arc command using W3C SVG 1.1 Appendix F.6.5 endpoint-to-center math.
#[allow(clippy::too_many_arguments)]
fn flatten_svg_arc(
    x1: f64,
    y1: f64,
    rx_in: f64,
    ry_in: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep: bool,
    x2: f64,
    y2: f64,
    steps: usize,
    out: &mut Vec<(f64, f64)>,
) {
    if (x1 - x2).abs() < 1e-9 && (y1 - y2).abs() < 1e-9 {
        return;
    }
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1e-9 || ry < 1e-9 {
        out.push((x2, y2));
        return;
    }

    let phi = x_rot_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();

    let dx2 = (x1 - x2) * 0.5;
    let dy2 = (y1 - y2) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    // Correct radii if too small
    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-12);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * -(ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) * 0.5;

    let angle_between = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy))
            .sqrt()
            .max(1e-12);
        let a = (dot / len).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 { -a } else { a }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = angle_between(1.0, 0.0, ux, uy);
    let mut dtheta = angle_between(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= std::f64::consts::TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += std::f64::consts::TAU;
    }

    let segs = ((dtheta.abs() / (std::f64::consts::FRAC_PI_2)).ceil() as usize).max(1)
        * (steps / 2).max(4);
    let segs = segs.clamp(4, 128);
    for i in 1..=segs {
        let theta = theta1 + dtheta * (i as f64 / segs as f64);
        let (st, ct) = theta.sin_cos();
        let px = cos_phi * rx * ct - sin_phi * ry * st + cx;
        let py = sin_phi * rx * ct + cos_phi * ry * st + cy;
        out.push((px, py));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flattens_multi_subpath_lines_beziers_arcs_and_fit_box() {
        // Two subpaths: a closed triangle + a cubic Bezier wave
        let d = "M0 10 L10 0 L20 10 Z M0 20 C5 10 15 30 20 20";
        let paths = flatten_svg_path(
            d,
            SvgPathTransform {
                fit_box: Some((100.0, 200.0, 200.0, 200.0)),
                curve_steps: Some(8),
                ..Default::default()
            },
        )
        .expect("svg_path should parse");
        assert_eq!(paths.len(), 2);
        // First subpath is a closed triangle (4 points)
        assert_eq!(paths[0].len(), 4);
        assert!((paths[0][0].0 - paths[0][3].0).abs() < 1e-6);
        assert!((paths[0][0].1 - paths[0][3].1).abs() < 1e-6);
        // All coordinates must lie inside the target fit_box (100..300, 200..400)
        for p in paths.iter().flatten() {
            assert!(p.0 >= 99.9 && p.0 <= 300.1, "x out of fit_box: {}", p.0);
            assert!(p.1 >= 199.9 && p.1 <= 400.1, "y out of fit_box: {}", p.1);
        }

        // Elliptical arc circle (two 180-degree arcs)
        let circle = flatten_svg_path(
            "M 50 10 A 40 40 0 1 1 50 90 A 40 40 0 1 1 50 10 Z",
            SvgPathTransform::default(),
        )
        .expect("arc circle should parse");
        assert_eq!(circle.len(), 1);
        assert!(circle[0].len() >= 16);
    }

    #[test]
    fn rejects_empty_or_invalid_svg_path() {
        assert!(flatten_svg_path("   ", SvgPathTransform::default()).is_err());
        assert!(flatten_svg_path("10 20", SvgPathTransform::default()).is_err());
        assert!(flatten_svg_path("M 0 0", SvgPathTransform::default()).is_err());
    }
}
