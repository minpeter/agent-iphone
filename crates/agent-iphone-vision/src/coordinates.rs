//! Coordinate conversion between pixels, logical points, normalized `[0, 1]`,
//! and CoreDevice HID `(0..65535)`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{VisionError, VisionResult};

pub const HID_MAX: u16 = 65_535;
pub const HID_MAX_F64: f64 = 65_535.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    #[default]
    Pixel,
    Point,
    Normalized,
    Hid,
}

impl CoordinateSpace {
    pub fn parse(raw: &str) -> VisionResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pixel" | "pixels" | "px" => Ok(Self::Pixel),
            "point" | "points" | "pt" | "pts" => Ok(Self::Point),
            "normalized" | "norm" => Ok(Self::Normalized),
            "hid" => Ok(Self::Hid),
            other => Err(VisionError::InvalidParams(format!(
                "unsupported coord_space {other:?}; expected pixel, point, normalized, or hid"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pixel => "pixel",
            Self::Point => "point",
            Self::Normalized => "normalized",
            Self::Hid => "hid",
        }
    }
}

/// Device orientation compatible with external host embedders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    #[default]
    Portrait,
    LandscapeRight,
    PortraitUpsideDown,
    LandscapeLeft,
}

impl Orientation {
    pub fn rotation_degrees(&self) -> u16 {
        match self {
            Self::Portrait => 0,
            Self::LandscapeRight => 90,
            Self::PortraitUpsideDown => 180,
            Self::LandscapeLeft => 270,
        }
    }

    pub fn hid_rotation(&self) -> &'static str {
        match self {
            Self::Portrait => "rot0",
            Self::LandscapeRight => "rot90",
            Self::PortraitUpsideDown => "rot180",
            Self::LandscapeLeft => "rot270",
        }
    }

    pub fn as_canonical_str(&self) -> &'static str {
        match self {
            Self::Portrait => "portrait",
            Self::LandscapeRight => "landscape_right",
            Self::PortraitUpsideDown => "portrait_upside_down",
            Self::LandscapeLeft => "landscape_left",
        }
    }

    pub fn as_legacy_str(&self) -> &'static str {
        match self {
            Self::Portrait | Self::PortraitUpsideDown => "portrait",
            Self::LandscapeLeft | Self::LandscapeRight => "landscape",
        }
    }

    pub fn parse_rot(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rot0" | "portrait" | "0" => Some(Self::Portrait),
            "rot90" | "landscape_right" | "landscaperight" | "90" => Some(Self::LandscapeRight),
            "rot180" | "portrait_upside_down" | "portraitupsidedown" | "180" => {
                Some(Self::PortraitUpsideDown)
            }
            "rot270" | "landscape_left" | "landscapeleft" | "landscape" | "270" => {
                Some(Self::LandscapeLeft)
            }
            _ => None,
        }
    }
}

/// Rotate normalized `[0.0, 1.0]` screen coordinates into physical panel HID shares.
pub fn transform_hid_point(sx: f64, sy: f64, orientation: Orientation) -> VisionResult<(f64, f64)> {
    if !sx.is_finite()
        || !sy.is_finite()
        || !(0.0..=1.0).contains(&sx)
        || !(0.0..=1.0).contains(&sy)
    {
        return Err(VisionError::InvalidParams(format!(
            "normalized coordinates out of range [0.0, 1.0]: ({sx}, {sy})"
        )));
    }
    Ok(match orientation {
        Orientation::Portrait => (sx, sy),
        Orientation::LandscapeRight => (sy, 1.0 - sx),
        Orientation::PortraitUpsideDown => (1.0 - sx, 1.0 - sy),
        Orientation::LandscapeLeft => (1.0 - sy, sx),
    })
}

/// Inverse of [`transform_hid_point`]: recover logical normalized `[0.0, 1.0]`
/// screen coordinates from physical panel HID shares.
pub fn inverse_transform_hid_point(
    hx: f64,
    hy: f64,
    orientation: Orientation,
) -> VisionResult<(f64, f64)> {
    if !hx.is_finite()
        || !hy.is_finite()
        || !(0.0..=1.0).contains(&hx)
        || !(0.0..=1.0).contains(&hy)
    {
        return Err(VisionError::InvalidParams(format!(
            "normalized HID coordinates out of range [0.0, 1.0]: ({hx}, {hy})"
        )));
    }
    Ok(match orientation {
        Orientation::Portrait => (hx, hy),
        Orientation::LandscapeRight => (1.0 - hy, hx),
        Orientation::PortraitUpsideDown => (1.0 - hx, 1.0 - hy),
        Orientation::LandscapeLeft => (hy, 1.0 - hx),
    })
}

/// Display pixel dimensions used to convert pixel/point coordinates to 16-bit HID coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenGeometry {
    pub width: u32,
    pub height: u32,
    pub orientation: String,
    pub scale: f64,
}

impl ScreenGeometry {
    pub fn new(
        width: u32,
        height: u32,
        orientation: impl Into<String>,
        scale: f64,
    ) -> VisionResult<Self> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidParams(format!(
                "Invalid screen dimensions: {width}x{height}"
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(VisionError::InvalidParams(format!(
                "Invalid display scale: {scale}"
            )));
        }
        Ok(Self {
            width,
            height,
            orientation: orientation.into(),
            scale,
        })
    }

    pub fn point_width(&self) -> u32 {
        (f64::from(self.width) / self.scale).round().max(1.0) as u32
    }

    pub fn point_height(&self) -> u32 {
        (f64::from(self.height) / self.scale).round().max(1.0) as u32
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "width": self.width,
            "height": self.height,
            "point_width": self.point_width(),
            "point_height": self.point_height(),
            "scale": self.scale,
            "orientation": self.orientation,
        })
    }
}

fn clamp_hid(value: f64) -> u16 {
    value.round().clamp(0.0, HID_MAX_F64) as u16
}

/// Convert `(x, y)` in `coord_space` into CoreDevice mainTouchscreen `(0..65535, 0..65535)`.
pub fn to_hid_point(
    x: f64,
    y: f64,
    coord_space: CoordinateSpace,
    geometry: Option<&ScreenGeometry>,
) -> VisionResult<(u16, u16)> {
    if !x.is_finite() || !y.is_finite() {
        return Err(VisionError::InvalidParams(format!(
            "Coordinates must be finite, got ({x}, {y})"
        )));
    }
    match coord_space {
        CoordinateSpace::Hid => {
            if !(0.0..=HID_MAX_F64).contains(&x) || !(0.0..=HID_MAX_F64).contains(&y) {
                return Err(VisionError::InvalidParams(format!(
                    "HID coordinates out of range (0..={HID_MAX}): ({x}, {y})"
                )));
            }
            Ok((clamp_hid(x), clamp_hid(y)))
        }
        CoordinateSpace::Normalized => {
            if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                return Err(VisionError::InvalidParams(format!(
                    "Normalized coordinates must be in [0.0, 1.0], got ({x}, {y})"
                )));
            }
            Ok((clamp_hid(x * HID_MAX_F64), clamp_hid(y * HID_MAX_F64)))
        }
        CoordinateSpace::Point => {
            let geom = geometry.ok_or_else(|| {
                VisionError::InvalidParams(
                    "ScreenGeometry (width, height, scale) is required for point coordinates."
                        .to_string(),
                )
            })?;
            let pw = f64::from(geom.point_width());
            let ph = f64::from(geom.point_height());
            if !(0.0..=pw).contains(&x) || !(0.0..=ph).contains(&y) {
                return Err(VisionError::InvalidParams(format!(
                    "Point coordinates ({x}, {y}) out of logical bounds {}x{}.",
                    geom.point_width(),
                    geom.point_height()
                )));
            }
            // Convert consistently through Pixel space so Point(x, y) and Pixel(x * scale, y * scale)
            // map to identical HID coordinates without edge drift.
            let px = (x * geom.scale).min(f64::from(geom.width));
            let py = (y * geom.scale).min(f64::from(geom.height));
            let w = f64::from(geom.width);
            let h = f64::from(geom.height);
            let hx = if geom.width > 1 {
                (px / (w - 1.0).max(1.0)) * HID_MAX_F64
            } else {
                0.0
            };
            let hy = if geom.height > 1 {
                (py / (h - 1.0).max(1.0)) * HID_MAX_F64
            } else {
                0.0
            };
            Ok((clamp_hid(hx), clamp_hid(hy)))
        }
        CoordinateSpace::Pixel => {
            let geom = geometry.ok_or_else(|| {
                VisionError::InvalidParams(
                    "ScreenGeometry (width, height) is required for pixel coordinates.".to_string(),
                )
            })?;
            let w = f64::from(geom.width);
            let h = f64::from(geom.height);
            if !(0.0..=w).contains(&x) || !(0.0..=h).contains(&y) {
                return Err(VisionError::InvalidParams(format!(
                    "Pixel coordinates ({x}, {y}) out of screen bounds {}x{}.",
                    geom.width, geom.height
                )));
            }
            let hx = if geom.width > 1 {
                (x / (w - 1.0).max(1.0)) * HID_MAX_F64
            } else {
                0.0
            };
            let hy = if geom.height > 1 {
                (y / (h - 1.0).max(1.0)) * HID_MAX_F64
            } else {
                0.0
            };
            Ok((clamp_hid(hx), clamp_hid(hy)))
        }
    }
}

/// Convert logical coordinates into physical-panel HID `(0..=65535)` coordinates
/// applying `geometry.orientation` rotation via [`transform_hid_point`].
pub fn to_oriented_hid_point(
    x: f64,
    y: f64,
    coord_space: CoordinateSpace,
    geometry: Option<&ScreenGeometry>,
) -> VisionResult<(u16, u16)> {
    let (hx, hy) = to_hid_point(x, y, coord_space, geometry)?;
    if matches!(coord_space, CoordinateSpace::Hid) {
        return Ok((hx, hy));
    }
    let orient = geometry
        .and_then(|g| Orientation::parse_rot(&g.orientation))
        .unwrap_or(Orientation::Portrait);
    if orient == Orientation::Portrait {
        return Ok((hx, hy));
    }
    let (rx, ry) = transform_hid_point(
        f64::from(hx) / HID_MAX_F64,
        f64::from(hy) / HID_MAX_F64,
        orient,
    )?;
    Ok((clamp_hid(rx * HID_MAX_F64), clamp_hid(ry * HID_MAX_F64)))
}

/// Inverse conversion from physical-panel HID `(hx, hy)` back into logical coordinates
/// in the requested `coord_space` (undoing `geometry.orientation` when provided).
pub fn from_hid_point(
    hx: u16,
    hy: u16,
    coord_space: CoordinateSpace,
    geometry: Option<&ScreenGeometry>,
) -> VisionResult<(f64, f64)> {
    if matches!(coord_space, CoordinateSpace::Hid) {
        return Ok((f64::from(hx), f64::from(hy)));
    }
    let orient = geometry
        .and_then(|g| Orientation::parse_rot(&g.orientation))
        .unwrap_or(Orientation::Portrait);
    let (nx, ny) = inverse_transform_hid_point(
        f64::from(hx) / HID_MAX_F64,
        f64::from(hy) / HID_MAX_F64,
        orient,
    )?;
    match coord_space {
        CoordinateSpace::Normalized => Ok((nx, ny)),
        CoordinateSpace::Pixel => {
            let geom = geometry.ok_or_else(|| {
                VisionError::InvalidParams(
                    "ScreenGeometry (width, height) is required for pixel coordinates.".to_string(),
                )
            })?;
            let px = if geom.width > 1 {
                nx * (f64::from(geom.width) - 1.0)
            } else {
                0.0
            };
            let py = if geom.height > 1 {
                ny * (f64::from(geom.height) - 1.0)
            } else {
                0.0
            };
            Ok((px, py))
        }
        CoordinateSpace::Point => {
            let geom = geometry.ok_or_else(|| {
                VisionError::InvalidParams(
                    "ScreenGeometry (width, height, scale) is required for point coordinates."
                        .to_string(),
                )
            })?;
            let px = if geom.width > 1 {
                nx * (f64::from(geom.width) - 1.0)
            } else {
                0.0
            };
            let py = if geom.height > 1 {
                ny * (f64::from(geom.height) - 1.0)
            } else {
                0.0
            };
            Ok((px / geom.scale, py / geom.scale))
        }
        CoordinateSpace::Hid => unreachable!(),
    }
}

/// Extract primary display pixel dimensions from CoreDevice `getdisplayinfo` JSON/plist value.
///
/// Handles both real iOS 27 list format (`size: [1179.0, 2556.0]`), `bounds: [[0,0],[1179,2556]]`,
/// and dict format (`size: {"width": 1179, "height": 2556}`).
pub fn parse_display_geometry(display_info: &Value) -> Option<ScreenGeometry> {
    let displays = display_info.get("displays")?.as_array()?;
    if displays.is_empty() {
        return None;
    }
    let primary = displays
        .iter()
        .find(|d| d.get("primary").and_then(Value::as_bool) == Some(true))
        .or_else(|| {
            displays
                .iter()
                .find(|d| d.get("active").and_then(Value::as_bool) == Some(true))
        })
        .unwrap_or(&displays[0]);

    let current_mode = primary.get("currentMode");
    let size = current_mode
        .and_then(|m| m.get("size"))
        .or_else(|| primary.get("nativeSize"));

    let (width, height) = if let Some(arr) = size.and_then(Value::as_array) {
        if arr.len() >= 2 {
            (arr[0].as_f64()?, arr[1].as_f64()?)
        } else {
            return None;
        }
    } else if let Some(obj) = size.and_then(Value::as_object) {
        (obj.get("width")?.as_f64()?, obj.get("height")?.as_f64()?)
    } else if let Some(bounds) = primary.get("bounds").and_then(Value::as_array) {
        if bounds.len() >= 2 {
            let sz = bounds[1].as_array()?;
            if sz.len() >= 2 {
                (sz[0].as_f64()?, sz[1].as_f64()?)
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else {
        (
            primary.get("width")?.as_f64()?,
            primary.get("height")?.as_f64()?,
        )
    };

    let (mut width, mut height) = (width, height);
    if !(width.is_finite()
        && height.is_finite()
        && width > 0.0
        && height > 0.0
        && width <= f64::from(u32::MAX)
        && height <= f64::from(u32::MAX))
    {
        return None;
    }

    let mut parsed_orientation = if width > height {
        Orientation::LandscapeLeft
    } else {
        Orientation::Portrait
    };

    if let Some(raw_o) = display_info
        .get("orientation")
        .and_then(|o| o.get("currentDeviceOrientation"))
        .and_then(Value::as_str)
        .or_else(|| primary.get("currentOrientation").and_then(Value::as_str))
    {
        if let Some(orient) = Orientation::parse_rot(raw_o) {
            parsed_orientation = orient;
        } else {
            let lowered = raw_o.to_ascii_lowercase();
            if lowered.contains("landscaperight") || lowered.contains("landscape_right") {
                parsed_orientation = Orientation::LandscapeRight;
            } else if lowered.contains("landscape") {
                parsed_orientation = Orientation::LandscapeLeft;
            } else if lowered.contains("upsidedown") || lowered.contains("upside_down") {
                parsed_orientation = Orientation::PortraitUpsideDown;
            } else if lowered.contains("portrait") {
                parsed_orientation = Orientation::Portrait;
            }
        }
    }

    // CoreDevice often reports native panel portrait size [1179, 2556] even while rotated
    // to landscape; swap logical width/height so bounds checks align with the active frame.
    if matches!(
        parsed_orientation,
        Orientation::LandscapeLeft | Orientation::LandscapeRight
    ) && width < height
    {
        std::mem::swap(&mut width, &mut height);
    }

    let orientation = parsed_orientation.as_canonical_str().to_string();

    let raw_scale = current_mode
        .and_then(|m| m.get("scale"))
        .and_then(Value::as_f64)
        .or_else(|| primary.get("scale").and_then(Value::as_f64))
        .or_else(|| primary.get("scaleFactor").and_then(Value::as_f64))
        .or_else(|| primary.get("pointScale").and_then(Value::as_f64));

    let scale = match raw_scale {
        Some(s) if s.is_finite() && s > 0.0 => s,
        _ => {
            // Distinguish @3x iPhones (1080..=1400 short side, aspect >= 1.65) from @2x iPads
            // (short side >= 1488 or tablet aspect ~1.33..1.53).
            let short_side = width.min(height);
            let long_side = width.max(height);
            let aspect = long_side / short_side.max(1.0);
            if (1080.0..=1400.0).contains(&short_side) && aspect >= 1.65 {
                3.0
            } else {
                2.0
            }
        }
    };

    ScreenGeometry::new(
        width.round() as u32,
        height.round() as u32,
        orientation,
        scale,
    )
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_point_normalized_hid_roundtrips() {
        let geom = ScreenGeometry::new(1179, 2556, "portrait", 3.0).unwrap();
        assert_eq!(geom.point_width(), 393);
        assert_eq!(geom.point_height(), 852);

        assert_eq!(
            to_hid_point(0.0, 0.0, CoordinateSpace::Pixel, Some(&geom)).unwrap(),
            (0, 0)
        );
        assert_eq!(
            to_hid_point(1178.0, 2555.0, CoordinateSpace::Pixel, Some(&geom)).unwrap(),
            (HID_MAX, HID_MAX)
        );
        assert_eq!(
            to_hid_point(0.5, 0.5, CoordinateSpace::Normalized, None).unwrap(),
            (32768, 32768)
        );
        assert_eq!(
            to_hid_point(393.0, 852.0, CoordinateSpace::Point, Some(&geom)).unwrap(),
            (HID_MAX, HID_MAX)
        );
        // Point(x, y) and Pixel(x * scale, y * scale) must produce identical HID coordinates.
        assert_eq!(
            to_hid_point(150.0, 400.0, CoordinateSpace::Point, Some(&geom)).unwrap(),
            to_hid_point(450.0, 1200.0, CoordinateSpace::Pixel, Some(&geom)).unwrap()
        );
        assert!(to_hid_point(-0.5, 0.0, CoordinateSpace::Hid, None).is_err());
        assert!(to_hid_point(65536.0, 0.0, CoordinateSpace::Hid, None).is_err());
        assert_eq!(
            to_hid_point(12345.0, 54321.0, CoordinateSpace::Hid, None).unwrap(),
            (12345, 54321)
        );
        assert!(to_hid_point(1200.0, 0.0, CoordinateSpace::Pixel, Some(&geom)).is_err());
        assert!(to_hid_point(1.1, 0.5, CoordinateSpace::Normalized, None).is_err());
        assert_eq!(
            CoordinateSpace::parse("points").unwrap(),
            CoordinateSpace::Point
        );
        assert_eq!(
            CoordinateSpace::parse("pixels").unwrap(),
            CoordinateSpace::Pixel
        );
        assert_eq!(
            CoordinateSpace::parse("pts").unwrap(),
            CoordinateSpace::Point
        );
    }

    #[test]
    fn parses_ios27_list_and_dict_display_info() {
        let list_info = serde_json::json!({
            "displays": [
                {"primary": true, "currentMode": {"size": [1179.0, 2556.0], "scale": 3.0}}
            ]
        });
        let g = parse_display_geometry(&list_info).unwrap();
        assert_eq!(
            (g.width, g.height, g.point_width(), g.point_height()),
            (1179, 2556, 393, 852)
        );

        let bounds_info = serde_json::json!({
            "displays": [
                {"active": true, "bounds": [[0.0, 0.0], [1179.0, 2556.0]], "pointScale": 3.0, "currentOrientation": "rot0"}
            ]
        });
        let g2 = parse_display_geometry(&bounds_info).unwrap();
        assert_eq!(g2, g);
    }

    #[test]
    fn orientation_hid_transforms_match_reference() {
        assert_eq!(
            transform_hid_point(0.25, 0.5, Orientation::Portrait).unwrap(),
            (0.25, 0.5)
        );
        assert_eq!(
            transform_hid_point(0.25, 0.5, Orientation::LandscapeRight).unwrap(),
            (0.5, 0.75)
        );
        assert_eq!(
            transform_hid_point(0.25, 0.5, Orientation::PortraitUpsideDown).unwrap(),
            (0.75, 0.5)
        );
        assert_eq!(
            transform_hid_point(0.25, 0.5, Orientation::LandscapeLeft).unwrap(),
            (0.5, 0.25)
        );
    }

    #[test]
    fn parse_display_geometry_preserves_4_orientations_swaps_landscape_and_classifies_ipads_2x() {
        let rot90 = serde_json::json!({
            "displays": [{"primary": true, "currentMode": {"size": [1179.0, 2556.0]}, "currentOrientation": "rot90"}]
        });
        let g90 = parse_display_geometry(&rot90).unwrap();
        assert_eq!(
            Orientation::parse_rot(&g90.orientation),
            Some(Orientation::LandscapeRight)
        );
        assert_eq!((g90.width, g90.height, g90.scale), (2556, 1179, 3.0));

        let rot180 = serde_json::json!({
            "displays": [{"primary": true, "currentMode": {"size": [1179.0, 2556.0]}, "currentOrientation": "rot180"}]
        });
        let g180 = parse_display_geometry(&rot180).unwrap();
        assert_eq!(
            Orientation::parse_rot(&g180.orientation),
            Some(Orientation::PortraitUpsideDown)
        );
        assert_eq!((g180.width, g180.height), (1179, 2556));

        for (w, h) in [(1488.0, 2266.0), (1640.0, 2360.0), (2048.0, 2732.0)] {
            let ipad = serde_json::json!({
                "displays": [{"primary": true, "currentMode": {"size": [w, h]}}]
            });
            let g = parse_display_geometry(&ipad).unwrap();
            assert_eq!(g.scale, 2.0, "expected @2x for iPad {w}x{h}");
        }
    }

    #[test]
    fn oriented_hid_roundtrips_across_all_orientations() {
        for orient in [
            Orientation::Portrait,
            Orientation::LandscapeRight,
            Orientation::PortraitUpsideDown,
            Orientation::LandscapeLeft,
        ] {
            let (w, h) = match orient {
                Orientation::LandscapeLeft | Orientation::LandscapeRight => (2556, 1179),
                Orientation::Portrait | Orientation::PortraitUpsideDown => (1179, 2556),
            };
            let geom = ScreenGeometry::new(w, h, orient.as_canonical_str(), 3.0).unwrap();
            let (hx, hy) =
                to_oriented_hid_point(300.0, 700.0, CoordinateSpace::Pixel, Some(&geom)).unwrap();
            let (rx, ry) = from_hid_point(hx, hy, CoordinateSpace::Pixel, Some(&geom)).unwrap();
            assert!(
                (rx - 300.0).abs() <= 1.0 && (ry - 700.0).abs() <= 1.0,
                "roundtrip failed for {orient:?}: ({rx}, {ry})"
            );
        }
    }
}
