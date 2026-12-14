//! Multi-device `--canvas` observation, auto-tiling composite renderer, namespaced ref routing,
//! failure-isolated concurrent batch actions, and `lucy-vd/canvas-event/v1` spatial events.
//!
//! Wire-compatible with `agent-android`'s `agent-canvas/v1` contract without coupling the two
//! codebases into a forced monolithic crate.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_iphone_vision::InlineImageBlock;
use base64::Engine as _;
use chrono::Utc;
use image::imageops::FilterType;
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::error::{CoreError, CoreResult};
use crate::fleet::{DeviceFleetRouter, validate_udid};
use crate::service::{ObserveOptions, PhoneAction, PhoneObservation};

/// Canonical wire schema shared identically by `agent-iphone` and `agent-android`.
pub const CANVAS_SCHEMA_VERSION: &str = "agent-canvas/v1";
/// Lightweight spatial canvas JSON/WebSocket event schema for `lucy-vd` integration.
pub const LUCY_VD_EVENT_SCHEMA: &str = "lucy-vd/canvas-event/v1";

pub const DEFAULT_CANVAS_TILE_MAX_DIM: u32 = 720;
pub const DEFAULT_CANVAS_PADDING_PX: u32 = 16;
pub const DEFAULT_CANVAS_HEADER_PX: u32 = 36;
pub const DEFAULT_CANVAS_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_CANVAS_MAX_CONCURRENCY: usize = 4;

const PLACEHOLDER_TILE_WIDTH: u32 = 360;
const PLACEHOLDER_TILE_HEIGHT: u32 = 640;

/// Canonical platform family on the multi-device canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasPlatform {
    Ios,
    IosSimulator,
    Android,
    AndroidEmulator,
}

impl CanvasPlatform {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ios => "ios",
            Self::IosSimulator => "ios_simulator",
            Self::Android => "android",
            Self::AndroidEmulator => "android_emulator",
        }
    }

    pub const fn default_alias_prefix(self) -> &'static str {
        match self {
            Self::Ios => "iphone",
            Self::IosSimulator => "sim",
            Self::Android | Self::AndroidEmulator => "android",
        }
    }

    pub const fn is_ios(self) -> bool {
        matches!(self, Self::Ios | Self::IosSimulator)
    }

    pub const fn is_android(self) -> bool {
        matches!(self, Self::Android | Self::AndroidEmulator)
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match norm.as_str() {
            "ios" | "iphone" | "ipad" | "physical_ios" => Some(Self::Ios),
            "ios_simulator" | "simulator" | "sim" | "ios_sim" => Some(Self::IosSimulator),
            "android" | "adb" | "android_adb" => Some(Self::Android),
            "android_emulator" | "emulator" | "avd" => Some(Self::AndroidEmulator),
            _ => None,
        }
    }

    fn matches_family(self, other: Self) -> bool {
        (self.is_ios() && other.is_ios()) || (self.is_android() && other.is_android())
    }
}

/// Target device specification inside a multi-device canvas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasDeviceSpec {
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
}

impl CanvasDeviceSpec {
    /// Validate alias (`[A-Za-z0-9_-]{1,32}`) and device_id (`[A-Za-z0-9._:-]{3,64}`).
    pub fn new(
        alias: impl Into<String>,
        platform: CanvasPlatform,
        device_id: impl Into<String>,
    ) -> CoreResult<Self> {
        let alias_str = validate_canvas_alias(&alias.into())?;
        let device_str = validate_udid(&device_id.into())?;
        Ok(Self {
            alias: alias_str,
            platform,
            device_id: device_str,
        })
    }

    /// Format a canonical namespaced element ref (`ios:<udid>:e1`).
    pub fn canonical_ref(&self, ref_num: u32) -> String {
        format!("{}:{}:e{ref_num}", self.platform.as_str(), self.device_id)
    }

    /// Format a short alias element ref (`iphone:e1`).
    pub fn alias_ref(&self, ref_num: u32) -> String {
        format!("{}:e{ref_num}", self.alias)
    }
}

/// Validate a short canvas device alias (`[A-Za-z0-9_-]{1,32}`).
pub fn validate_canvas_alias(raw: &str) -> CoreResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 32 {
        return Err(CoreError::coded(
            "INVALID_CANVAS_ALIAS",
            format!("Invalid canvas alias {raw:?}: expected 1..=32 chars [A-Za-z0-9_-]."),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return Err(CoreError::coded(
            "INVALID_CANVAS_ALIAS",
            format!("Invalid canvas alias {raw:?}: only [A-Za-z0-9_-] are permitted."),
        ));
    }
    Ok(trimmed.to_string())
}

/// Parse a comma-separated list of canvas device specs:
/// `[<alias>=][<platform>:]<device_id>` (e.g., `iphone=ios:00008140-AAAA,android:192.168.1.10:5555`).
pub fn parse_canvas_device_specs(
    raw_specs: &[String],
    default_platform: CanvasPlatform,
) -> CoreResult<Vec<CanvasDeviceSpec>> {
    let mut flat: Vec<String> = Vec::new();
    for item in raw_specs {
        for part in item.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                flat.push(trimmed.to_string());
            }
        }
    }
    if flat.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(flat.len());
    let mut used_aliases: HashSet<String> = HashSet::new();
    let mut seen_devices: HashSet<(String, String)> = HashSet::new();
    let mut prefix_counts: HashMap<&'static str, usize> = HashMap::new();

    for token in flat {
        let (explicit_alias, remainder) = match token.split_once('=') {
            Some((lhs, rhs)) => (Some(validate_canvas_alias(lhs)?), rhs.trim()),
            None => (None, token.as_str()),
        };

        let (platform, device_id_raw) = match remainder.split_once(':') {
            Some((maybe_plat, rest)) if CanvasPlatform::parse(maybe_plat).is_some() => {
                (CanvasPlatform::parse(maybe_plat).unwrap(), rest.trim())
            }
            _ => (default_platform, remainder),
        };

        let device_id = validate_udid(device_id_raw)?;
        let dedup_key = (
            platform.as_str().to_string(),
            device_id.to_ascii_lowercase(),
        );
        if !seen_devices.insert(dedup_key) {
            return Err(CoreError::coded(
                "DUPLICATE_CANVAS_DEVICE",
                format!(
                    "Duplicate device '{}:{}' in canvas target list.",
                    platform.as_str(),
                    device_id
                ),
            ));
        }

        let alias = match explicit_alias {
            Some(a) => {
                let lower = a.to_ascii_lowercase();
                if !used_aliases.insert(lower) {
                    return Err(CoreError::coded(
                        "DUPLICATE_CANVAS_ALIAS",
                        format!("Duplicate canvas alias '{a}'."),
                    ));
                }
                a
            }
            None => {
                let base = platform.default_alias_prefix();
                let count = prefix_counts.entry(base).or_insert(0);
                loop {
                    *count += 1;
                    let candidate = if *count == 1 {
                        base.to_string()
                    } else {
                        format!("{base}-{}", *count)
                    };
                    if used_aliases.insert(candidate.to_ascii_lowercase()) {
                        break candidate;
                    }
                }
            }
        };

        out.push(CanvasDeviceSpec {
            alias,
            platform,
            device_id,
        });
    }

    Ok(out)
}

/// Target selector component of a parsed [`CanvasRef`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CanvasRefTarget {
    Canonical {
        platform: CanvasPlatform,
        device_id: String,
    },
    Alias {
        alias: String,
    },
}

/// Parsed namespaced element reference (`ios:<udid>:e5`, `android:192.168.1.10:5555:e2`, or `iphone:e5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasRef {
    pub target: CanvasRefTarget,
    /// Positive 1-based element number (`5` for `e5` / `@e5`).
    pub element_index: u32,
}

impl CanvasRef {
    /// Parse a namespaced ref string (`<platform>:<device_id>:eN` or `<alias>:eN`, allowing optional `@` before `eN`).
    pub fn parse(raw: &str) -> CoreResult<Self> {
        let trimmed = raw.trim();
        let Some((prefix, elem_raw)) = trimmed.rsplit_once(':') else {
            return Err(CoreError::coded(
                "INVALID_CANVAS_REF",
                format!(
                    "Invalid canvas ref {raw:?}: expected `<alias>:eN` or `<platform>:<device_id>:eN`."
                ),
            ));
        };

        let element_index = parse_element_number(elem_raw).ok_or_else(|| {
            CoreError::coded(
                "INVALID_CANVAS_REF",
                format!(
                    "Invalid element token {elem_raw:?} in canvas ref {raw:?}: expected `e1`..`e999999` (optional leading `@`)."
                ),
            )
        })?;

        let prefix_trimmed = prefix.trim();
        if prefix_trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_CANVAS_REF",
                format!("Invalid canvas ref {raw:?}: missing device target before ':'."),
            ));
        }

        if let Some((plat_str, dev_raw)) = prefix_trimmed.split_once(':') {
            if let Some(platform) = CanvasPlatform::parse(plat_str) {
                let device_id = validate_udid(dev_raw).map_err(|_| {
                    CoreError::coded(
                        "INVALID_CANVAS_REF",
                        format!("Invalid device_id {dev_raw:?} in canvas ref {raw:?}."),
                    )
                })?;
                return Ok(Self {
                    target: CanvasRefTarget::Canonical {
                        platform,
                        device_id,
                    },
                    element_index,
                });
            }
        }

        let alias = validate_canvas_alias(prefix_trimmed).map_err(|_| {
            CoreError::coded(
                "INVALID_CANVAS_REF",
                format!("Invalid device alias {prefix_trimmed:?} in canvas ref {raw:?}."),
            )
        })?;
        Ok(Self {
            target: CanvasRefTarget::Alias { alias },
            element_index,
        })
    }

    /// Device-local element ref string (`"@e5"`).
    pub fn device_ref(&self) -> String {
        format!("@e{}", self.element_index)
    }

    /// Short element token without `@` (`"e5"`).
    pub fn ref_token(&self) -> String {
        format!("e{}", self.element_index)
    }

    /// Resolve this parsed reference against a list of active canvas devices.
    pub fn resolve_device<'a>(
        &self,
        devices: &'a [CanvasDeviceSpec],
    ) -> CoreResult<&'a CanvasDeviceSpec> {
        match &self.target {
            CanvasRefTarget::Canonical {
                platform,
                device_id,
            } => {
                let exact: Vec<&CanvasDeviceSpec> = devices
                    .iter()
                    .filter(|d| {
                        d.platform == *platform && d.device_id.eq_ignore_ascii_case(device_id)
                    })
                    .collect();
                if exact.len() == 1 {
                    return Ok(exact[0]);
                }
                let family: Vec<&CanvasDeviceSpec> = devices
                    .iter()
                    .filter(|d| {
                        d.platform.matches_family(*platform)
                            && d.device_id.eq_ignore_ascii_case(device_id)
                    })
                    .collect();
                match family.len() {
                    1 => Ok(family[0]),
                    0 => Err(CoreError::coded(
                        "UNKNOWN_CANVAS_DEVICE",
                        format!(
                            "Canvas device '{}:{}' not found in active canvas.",
                            platform.as_str(),
                            device_id
                        ),
                    )),
                    _ => Err(CoreError::coded(
                        "AMBIGUOUS_CANVAS_REF",
                        format!(
                            "Canvas device '{}:{}' matched multiple active devices.",
                            platform.as_str(),
                            device_id
                        ),
                    )),
                }
            }
            CanvasRefTarget::Alias { alias } => resolve_device_target(alias, devices),
        }
    }
}

/// Parse `e12` or `@e12` (case-insensitive `e`, strictly >= 1, <= 999_999).
pub fn parse_element_number(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let digits = stripped
        .strip_prefix('e')
        .or_else(|| stripped.strip_prefix('E'))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num: u32 = digits.parse().ok()?;
    if (1..=999_999).contains(&num) {
        Some(num)
    } else {
        None
    }
}

/// Resolve a target string (`alias`, `platform:device_id`, or `device_id`) against `devices`.
pub fn resolve_device_target<'a>(
    target: &str,
    devices: &'a [CanvasDeviceSpec],
) -> CoreResult<&'a CanvasDeviceSpec> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded(
            "INVALID_CANVAS_TARGET",
            "Canvas target cannot be empty.",
        ));
    }

    // 1. Exact alias match (case-insensitive).
    let by_alias: Vec<&CanvasDeviceSpec> = devices
        .iter()
        .filter(|d| d.alias.eq_ignore_ascii_case(trimmed))
        .collect();
    if by_alias.len() == 1 {
        return Ok(by_alias[0]);
    }
    if by_alias.len() > 1 {
        return Err(CoreError::coded(
            "AMBIGUOUS_CANVAS_REF",
            format!("Canvas target {trimmed:?} matched multiple aliases."),
        ));
    }

    // 2. Canonical `platform:device_id` match.
    if let Some((plat_str, dev_id)) = trimmed.split_once(':')
        && let Some(platform) = CanvasPlatform::parse(plat_str)
    {
        let by_canon: Vec<&CanvasDeviceSpec> = devices
            .iter()
            .filter(|d| {
                d.platform.matches_family(platform) && d.device_id.eq_ignore_ascii_case(dev_id)
            })
            .collect();
        if by_canon.len() == 1 {
            return Ok(by_canon[0]);
        }
        if by_canon.len() > 1 {
            return Err(CoreError::coded(
                "AMBIGUOUS_CANVAS_REF",
                format!("Canvas target {trimmed:?} matched multiple devices."),
            ));
        }
    }

    // 3. Fallback unique `device_id` match.
    let by_id: Vec<&CanvasDeviceSpec> = devices
        .iter()
        .filter(|d| d.device_id.eq_ignore_ascii_case(trimmed))
        .collect();
    match by_id.len() {
        1 => Ok(by_id[0]),
        0 => Err(CoreError::coded(
            "UNKNOWN_CANVAS_DEVICE",
            format!("Canvas target {trimmed:?} does not match any device in active canvas."),
        )),
        _ => Err(CoreError::coded(
            "AMBIGUOUS_CANVAS_REF",
            format!("Canvas target {trimmed:?} matched multiple device IDs."),
        )),
    }
}

/// Auto-tiling layout modes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasLayoutMode {
    #[default]
    Auto,
    Horizontal,
    Vertical,
    Grid,
}

impl CanvasLayoutMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
            Self::Grid => "grid",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "horizontal" | "row" | "strip" => Some(Self::Horizontal),
            "vertical" | "col" | "column" | "stack" => Some(Self::Vertical),
            "grid" => Some(Self::Grid),
            _ => None,
        }
    }
}

/// Overall canvas layout geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasLayoutInfo {
    pub mode: CanvasLayoutMode,
    pub columns: u32,
    pub rows: u32,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub padding: u32,
    pub header_height: u32,
}

/// Exact pixel geometry of a single device tile on the composite canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasTileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub content_x: u32,
    pub content_y: u32,
    pub content_width: u32,
    pub content_height: u32,
    pub scale_x: f64,
    pub scale_y: f64,
}

/// Axis-aligned bounding rectangle (`x, y, width, height`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl CanvasRect {
    pub fn center(&self) -> (i32, i32) {
        (self.x + self.width / 2, self.y + self.height / 2)
    }
}

/// Scale a native `(w, h)` proportionally so `max(w, h) <= max_dim`.
pub fn scale_tile_dimensions(src_w: u32, src_h: u32, max_dim: u32) -> (u32, u32) {
    let w = src_w.max(1);
    let h = src_h.max(1);
    let cap = max_dim.max(64);
    let longest = w.max(h);
    if longest <= cap {
        return (w, h);
    }
    let ratio = cap as f64 / longest as f64;
    let nw = ((w as f64 * ratio).round() as u32).max(1);
    let nh = ((h as f64 * ratio).round() as u32).max(1);
    (nw, nh)
}

/// Compute deterministic auto-tiling layout and per-tile rectangles.
pub fn compute_canvas_layout(
    tile_native_sizes: &[(u32, u32)],
    mode: CanvasLayoutMode,
    columns_override: Option<u32>,
    tile_max_dim: u32,
    padding: u32,
    header_height: u32,
) -> (CanvasLayoutInfo, Vec<CanvasTileRect>) {
    let n = tile_native_sizes.len();
    if n == 0 {
        return (
            CanvasLayoutInfo {
                mode,
                columns: 0,
                rows: 0,
                canvas_width: padding * 2,
                canvas_height: padding * 2,
                padding,
                header_height,
            },
            Vec::new(),
        );
    }

    let n_u32 = n as u32;
    let columns = match mode {
        CanvasLayoutMode::Horizontal => n_u32,
        CanvasLayoutMode::Vertical => 1,
        CanvasLayoutMode::Auto => {
            if n_u32 <= 3 {
                n_u32
            } else {
                (n as f64).sqrt().ceil() as u32
            }
        }
        CanvasLayoutMode::Grid => columns_override
            .unwrap_or_else(|| (n as f64).sqrt().ceil() as u32)
            .clamp(1, n_u32),
    };
    let rows = n_u32.div_ceil(columns);

    let scaled: Vec<(u32, u32)> = tile_native_sizes
        .iter()
        .map(|&(w, h)| scale_tile_dimensions(w, h, tile_max_dim))
        .collect();

    let mut col_widths = vec![0u32; columns as usize];
    let mut row_heights = vec![0u32; rows as usize];
    for (idx, &(sw, sh)) in scaled.iter().enumerate() {
        let c = idx % (columns as usize);
        let r = idx / (columns as usize);
        col_widths[c] = col_widths[c].max(sw);
        row_heights[r] = row_heights[r].max(sh + header_height);
    }

    let mut col_x = vec![0u32; columns as usize];
    let mut cur_x = padding;
    for c in 0..(columns as usize) {
        col_x[c] = cur_x;
        cur_x = cur_x.saturating_add(col_widths[c]).saturating_add(padding);
    }
    let canvas_width = cur_x;

    let mut row_y = vec![0u32; rows as usize];
    let mut cur_y = padding;
    for r in 0..(rows as usize) {
        row_y[r] = cur_y;
        cur_y = cur_y.saturating_add(row_heights[r]).saturating_add(padding);
    }
    let canvas_height = cur_y;

    let mut rects = Vec::with_capacity(n);
    for (idx, (&(nw, nh), &(sw, sh))) in tile_native_sizes.iter().zip(scaled.iter()).enumerate() {
        let c = idx % (columns as usize);
        let r = idx / (columns as usize);
        let x = col_x[c];
        let y = row_y[r];
        let content_x = x;
        let content_y = y.saturating_add(header_height);
        let denom_w = nw.max(1) as f64;
        let denom_h = nh.max(1) as f64;
        let scale_x = ((sw as f64 / denom_w) * 10_000.0).round() / 10_000.0;
        let scale_y = ((sh as f64 / denom_h) * 10_000.0).round() / 10_000.0;

        rects.push(CanvasTileRect {
            x,
            y,
            width: sw,
            height: sh + header_height,
            content_x,
            content_y,
            content_width: sw,
            content_height: sh,
            scale_x,
            scale_y,
        });
    }

    (
        CanvasLayoutInfo {
            mode,
            columns,
            rows,
            canvas_width,
            canvas_height,
            padding,
            header_height,
        },
        rects,
    )
}

/// Project a device-native element rectangle into composite canvas pixel space, clamped inside
/// the tile's content rectangle.
pub fn project_bounds_to_canvas(
    device_bounds: CanvasRect,
    device_width: u32,
    device_height: u32,
    tile: &CanvasTileRect,
) -> CanvasRect {
    let dw = device_width.max(1) as f64;
    let dh = device_height.max(1) as f64;
    let sx = tile.content_width as f64 / dw;
    let sy = tile.content_height as f64 / dh;

    let min_x = tile.content_x as i32;
    let min_y = tile.content_y as i32;
    let max_x = (tile.content_x + tile.content_width) as i32;
    let max_y = (tile.content_y + tile.content_height) as i32;

    let x0 = (min_x + (device_bounds.x as f64 * sx).round() as i32).clamp(min_x, max_x);
    let y0 = (min_y + (device_bounds.y as f64 * sy).round() as i32).clamp(min_y, max_y);
    let x1 = (min_x + ((device_bounds.x + device_bounds.width) as f64 * sx).round() as i32)
        .clamp(x0, max_x);
    let y1 = (min_y + ((device_bounds.y + device_bounds.height) as f64 * sy).round() as i32)
        .clamp(y0, max_y);

    CanvasRect {
        x: x0,
        y: y0,
        width: (x1 - x0).max(0),
        height: (y1 - y0).max(0),
    }
}

/// Per-tile status inside a [`CanvasObservation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasTileStatus {
    Ok,
    Timeout,
    Error,
}

/// Per-device tile metadata in [`CanvasObservation`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasTile {
    pub index: usize,
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub status: CanvasTileStatus,
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    pub duration_ms: u64,
    pub device_width: u32,
    pub device_height: u32,
    pub element_count: usize,
    pub tile_rect: CanvasTileRect,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

/// Unified element node in [`CanvasObservation::elements`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasElement {
    pub canvas_ref: String,
    pub alias_ref: String,
    pub device_ref: String,
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub role: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    pub source: String,
    pub device_bounds: CanvasRect,
    pub canvas_bounds: CanvasRect,
    pub clickable: bool,
    pub enabled: bool,
}

/// Options for [`CanvasOrchestrator::observe`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasObserveOptions {
    #[serde(default)]
    pub devices: Vec<CanvasDeviceSpec>,
    #[serde(default)]
    pub layout: CanvasLayoutMode,
    pub columns: Option<u32>,
    pub tile_max_dim: Option<u32>,
    pub per_device_timeout_ms: Option<u64>,
    pub max_concurrency: Option<usize>,
    pub output_path: Option<String>,
    #[serde(default)]
    pub restrict_output_to_runtime: bool,
    #[serde(default = "default_true")]
    pub include_image: bool,
    pub elements_mode: Option<String>,
    #[serde(default)]
    pub som: bool,
    #[serde(default)]
    pub grid: bool,
    pub session_key: Option<String>,
    #[serde(default)]
    pub include_lucy_vd_events: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for CanvasObserveOptions {
    fn default() -> Self {
        Self {
            devices: Vec::new(),
            layout: CanvasLayoutMode::Auto,
            columns: None,
            tile_max_dim: Some(DEFAULT_CANVAS_TILE_MAX_DIM),
            per_device_timeout_ms: Some(DEFAULT_CANVAS_TIMEOUT_MS),
            max_concurrency: Some(DEFAULT_CANVAS_MAX_CONCURRENCY),
            output_path: None,
            restrict_output_to_runtime: false,
            include_image: true,
            elements_mode: None,
            som: false,
            grid: false,
            session_key: None,
            include_lucy_vd_events: false,
        }
    }
}

/// Complete multi-device canvas observation (`agent-canvas/v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasObservation {
    pub schema: String,
    pub ok: bool,
    pub all_ok: bool,
    pub partial_failure: bool,
    pub outcome: String,
    pub canvas_id: String,
    pub timestamp: String,
    pub duration_ms: u64,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub layout: CanvasLayoutInfo,
    pub tiles: Vec<CanvasTile>,
    pub element_count: usize,
    pub elements: Vec<CanvasElement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_image: Option<InlineImageBlock>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lucy_vd_events: Vec<LucyVdCanvasEvent>,
}

/// Single action inside a multi-device [`CanvasActRequest`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CanvasActionItem {
    /// Explicit device target (`alias` or `platform:device_id`); optional when `ref` is namespaced.
    pub target: Option<String>,
    pub action: String,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub selector: Option<Value>,
    pub label: Option<String>,
    pub text: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    pub direction: Option<String>,
    pub key: Option<String>,
    pub button: Option<String>,
    pub bundle_id: Option<String>,
    pub package: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub submit: bool,
    #[serde(default)]
    pub confirm_risky: bool,
    #[serde(default)]
    pub coord_space: Option<String>,
    #[serde(default)]
    pub identifier: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub approval_card_id: Option<String>,
    #[serde(default)]
    pub require_human_approval: bool,
    pub request_id: Option<String>,
    pub observation_id: Option<String>,
    pub session_key: Option<String>,
}

/// Batch multi-device action request (`canvas act`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CanvasActRequest {
    #[serde(default)]
    pub devices: Vec<CanvasDeviceSpec>,
    #[serde(default)]
    pub actions: Vec<CanvasActionItem>,
    pub per_device_timeout_ms: Option<u64>,
    pub max_concurrency: Option<usize>,
    #[serde(default)]
    pub observe_after: bool,
    pub session_key: Option<String>,
    #[serde(default)]
    pub include_lucy_vd_events: bool,
}

/// Per-action outcome inside [`CanvasActReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasActionResult {
    pub index: usize,
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canvas_ref: Option<String>,
    pub ok: bool,
    pub outcome: String,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

/// Aggregate multi-device action report (`agent-canvas/v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasActReport {
    pub schema: String,
    pub ok: bool,
    pub partial_ok: bool,
    pub outcome: String,
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub duration_ms: u64,
    pub results: Vec<CanvasActionResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observe_after: Option<CanvasObservation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lucy_vd_events: Vec<LucyVdCanvasEvent>,
}

/// Per-device status summary for `canvas status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasDeviceStatus {
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub ok: bool,
    pub status: CanvasTileStatus,
    pub control_enabled: bool,
    pub estopped: bool,
    pub tainted: bool,
    pub quarantined: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock_owner: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

/// Multi-device canvas status response (`canvas status`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasStatusReport {
    pub schema: String,
    pub ok: bool,
    pub outcome: String,
    pub device_count: usize,
    pub devices: Vec<CanvasDeviceStatus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lucy_vd_events: Vec<LucyVdCanvasEvent>,
}

/// Lightweight JSON/WebSocket event envelope for `lucy-vd` spatial canvas integration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LucyVdCanvasEvent {
    pub schema: String,
    pub event_id: String,
    pub seq: u64,
    pub timestamp: String,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canvas_id: Option<String>,
    pub payload: Value,
}

impl CanvasObservation {
    /// Emit a `lucy-vd/canvas-event/v1` `canvas.snapshot` event representing this observation.
    pub fn to_lucy_vd_snapshot_event(&self, seq: u64) -> LucyVdCanvasEvent {
        LucyVdCanvasEvent {
            schema: LUCY_VD_EVENT_SCHEMA.to_string(),
            event_id: format!("evt-{}", Uuid::new_v4().simple()),
            seq,
            timestamp: self.timestamp.clone(),
            event_type: "canvas.snapshot".to_string(),
            canvas_id: Some(self.canvas_id.clone()),
            payload: json!({
                "ok": self.ok,
                "partial_failure": self.partial_failure,
                "layout": self.layout,
                "tiles": self.tiles,
                "element_count": self.element_count,
                "screenshot_path": self.screenshot_path,
                "screenshot_sha256": self.screenshot_sha256,
            }),
        }
    }
}

impl CanvasActReport {
    /// Emit per-action `lucy-vd/canvas-event/v1` `tile.action` overlay events.
    pub fn to_lucy_vd_action_events(&self, start_seq: u64) -> Vec<LucyVdCanvasEvent> {
        let ts = Utc::now().to_rfc3339();
        self.results
            .iter()
            .enumerate()
            .map(|(i, res)| LucyVdCanvasEvent {
                schema: LUCY_VD_EVENT_SCHEMA.to_string(),
                event_id: format!("evt-{}", Uuid::new_v4().simple()),
                seq: start_seq + i as u64,
                timestamp: ts.clone(),
                event_type: "tile.action".to_string(),
                canvas_id: self.observe_after.as_ref().map(|o| o.canvas_id.clone()),
                payload: json!({
                    "index": res.index,
                    "alias": res.alias,
                    "platform": res.platform,
                    "device_id": res.device_id,
                    "action": res.action,
                    "canvas_ref": res.canvas_ref,
                    "ok": res.ok,
                    "outcome": res.outcome,
                    "duration_ms": res.duration_ms,
                    "error_code": res.error_code,
                }),
            })
            .collect()
    }
}

impl CanvasStatusReport {
    /// Emit per-device `lucy-vd/canvas-event/v1` `tile.status` events.
    pub fn to_lucy_vd_status_events(&self, start_seq: u64) -> Vec<LucyVdCanvasEvent> {
        let ts = Utc::now().to_rfc3339();
        self.devices
            .iter()
            .enumerate()
            .map(|(i, dev)| LucyVdCanvasEvent {
                schema: LUCY_VD_EVENT_SCHEMA.to_string(),
                event_id: format!("evt-{}", Uuid::new_v4().simple()),
                seq: start_seq + i as u64,
                timestamp: ts.clone(),
                event_type: "tile.status".to_string(),
                canvas_id: None,
                payload: json!({
                    "alias": dev.alias,
                    "platform": dev.platform,
                    "device_id": dev.device_id,
                    "status": dev.status,
                    "control_enabled": dev.control_enabled,
                    "estopped": dev.estopped,
                    "tainted": dev.tainted,
                    "quarantined": dev.quarantined,
                    "lock_owner": dev.lock_owner,
                }),
            })
            .collect()
    }
}

#[cfg(unix)]
fn ensure_private_dir_0700(dir: &Path) -> CoreResult<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

#[cfg(not(unix))]
fn ensure_private_dir_0700(dir: &Path) -> CoreResult<()> {
    fs::create_dir_all(dir)?;
    Ok(())
}

fn write_private_file_0600_with_runtime(
    path: &Path,
    bytes: &[u8],
    runtime_dir: Option<&Path>,
) -> CoreResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if runtime_dir.is_some_and(|rt| parent.starts_with(rt)) {
            ensure_private_dir_0700(parent)?;
        } else {
            fs::create_dir_all(parent)?;
        }
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_OUTPUT_PATH",
            format!("Refusing symlink canvas output path: {}", path.display()),
        ));
    }
    let tmp_name = format!(
        ".tmp-canvas-{}-{}.png",
        std::process::id(),
        Uuid::new_v4().simple()
    );
    let tmp_path = path
        .parent()
        .map(|p| p.join(&tmp_name))
        .unwrap_or_else(|| PathBuf::from(&tmp_name));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))?;
    }
    fs::rename(&tmp_path, path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
fn write_private_file_0600(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    write_private_file_0600_with_runtime(path, bytes, None)
}

fn resolve_canvas_output_path(
    runtime_dir: &Path,
    canvas_id: &str,
    requested: Option<&str>,
    restrict_to_runtime: bool,
) -> CoreResult<PathBuf> {
    let canvas_dir = runtime_dir.join("canvas");
    ensure_private_dir_0700(&canvas_dir)?;

    let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(canvas_dir.join(format!("{canvas_id}.png")));
    };

    if restrict_to_runtime {
        let req_path = Path::new(raw);
        if req_path.is_absolute()
            || raw.contains("..")
            || raw.contains('/')
            || raw.contains('\\')
            || !raw.to_ascii_lowercase().ends_with(".png")
        {
            return Err(CoreError::coded(
                "UNSAFE_OUTPUT_PATH",
                format!(
                    "Canvas MCP output_path {raw:?} must be a bare .png filename inside the private runtime directory."
                ),
            ));
        }
        Ok(canvas_dir.join(raw))
    } else {
        Ok(PathBuf::from(raw))
    }
}

fn fill_rect(img: &mut RgbaImage, x: u32, y: u32, w: u32, h: u32, color: Rgba<u8>) {
    let max_x = x.saturating_add(w).min(img.width());
    let max_y = y.saturating_add(h).min(img.height());
    for py in y..max_y {
        for px in x..max_x {
            img.put_pixel(px, py, color);
        }
    }
}

fn stroke_rect(
    img: &mut RgbaImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    color: Rgba<u8>,
) {
    if w == 0 || h == 0 || thickness == 0 {
        return;
    }
    fill_rect(img, x, y, w, thickness, color);
    fill_rect(
        img,
        x,
        y.saturating_add(h).saturating_sub(thickness),
        w,
        thickness,
        color,
    );
    fill_rect(img, x, y, thickness, h, color);
    fill_rect(
        img,
        x.saturating_add(w).saturating_sub(thickness),
        y,
        thickness,
        h,
        color,
    );
}

fn accent_color(platform: CanvasPlatform, status: CanvasTileStatus) -> Rgba<u8> {
    match status {
        CanvasTileStatus::Timeout => Rgba([245, 158, 11, 255]), // Amber
        CanvasTileStatus::Error => Rgba([239, 68, 68, 255]),    // Crimson
        CanvasTileStatus::Ok => {
            if platform.is_ios() {
                Rgba([58, 92, 255, 255]) // Cobalt #3A5CFF
            } else {
                Rgba([16, 185, 129, 255]) // Emerald #10B981
            }
        }
    }
}

fn render_canvas_composite_image(
    layout: &CanvasLayoutInfo,
    tiles: &[CanvasTile],
    tile_images: &[Option<RgbaImage>],
) -> RgbaImage {
    let cw = layout.canvas_width.max(1);
    let ch = layout.canvas_height.max(1);
    let mut canvas = RgbaImage::from_pixel(cw, ch, Rgba([17, 19, 24, 255]));

    for (idx, tile) in tiles.iter().enumerate() {
        let r = &tile.tile_rect;
        let accent = accent_color(tile.platform, tile.status);
        // Header bar background
        fill_rect(
            &mut canvas,
            r.x,
            r.y,
            r.width,
            layout.header_height,
            Rgba([28, 33, 44, 255]),
        );
        // Platform / status indicator pill on header left
        fill_rect(
            &mut canvas,
            r.x + 8,
            r.y + 10,
            10,
            layout.header_height.saturating_sub(20).max(8),
            accent,
        );

        if let Some(Some(src_img)) = tile_images.get(idx) {
            let resized =
                if src_img.width() == r.content_width && src_img.height() == r.content_height {
                    src_img.clone()
                } else {
                    image::imageops::resize(
                        src_img,
                        r.content_width.max(1),
                        r.content_height.max(1),
                        FilterType::Triangle,
                    )
                };
            image::imageops::overlay(
                &mut canvas,
                &resized,
                i64::from(r.content_x),
                i64::from(r.content_y),
            );
        } else {
            // Explicit error/timeout placeholder surface
            let bg = match tile.status {
                CanvasTileStatus::Timeout => Rgba([44, 34, 18, 255]),
                CanvasTileStatus::Error => Rgba([48, 22, 26, 255]),
                CanvasTileStatus::Ok => Rgba([30, 34, 42, 255]),
            };
            fill_rect(
                &mut canvas,
                r.content_x,
                r.content_y,
                r.content_width,
                r.content_height,
                bg,
            );
            // Crossbar marker in center
            let bar_w = (r.content_width / 2).max(20);
            let bar_x = r.content_x + (r.content_width.saturating_sub(bar_w)) / 2;
            let bar_y = r.content_y + r.content_height / 2;
            fill_rect(
                &mut canvas,
                bar_x,
                bar_y.saturating_sub(3),
                bar_w,
                6,
                accent,
            );
        }

        // Crisp 2px tile border
        stroke_rect(&mut canvas, r.x, r.y, r.width, r.height, 2, accent);
    }

    canvas
}

/// Composite all device tile screenshots into one auto-tiled PNG byte buffer.
pub fn render_canvas_composite_png(
    layout: &CanvasLayoutInfo,
    tiles: &[CanvasTile],
    tile_images: &[Option<RgbaImage>],
) -> CoreResult<Vec<u8>> {
    let canvas = render_canvas_composite_image(layout, tiles, tile_images);
    let mut png_bytes = Vec::new();
    let mut cursor = Cursor::new(&mut png_bytes);
    image::DynamicImage::ImageRgba8(canvas)
        .write_to(&mut cursor, ImageFormat::Png)
        .map_err(|e| CoreError::coded("CANVAS_ENCODE_FAILED", format!("PNG encode failed: {e}")))?;
    Ok(png_bytes)
}

fn rgba_to_rgb_image(img: &RgbaImage) -> image::RgbImage {
    let mut rgb = image::RgbImage::new(img.width(), img.height());
    for (x, y, px) in img.enumerate_pixels() {
        rgb.put_pixel(x, y, image::Rgb([px[0], px[1], px[2]]));
    }
    rgb
}

fn encode_inline_jpeg_from_rgba(canvas: &RgbaImage) -> Option<Vec<u8>> {
    let mut jpg = Vec::new();
    let mut cursor = Cursor::new(&mut jpg);
    rgba_to_rgb_image(canvas)
        .write_to(&mut cursor, ImageFormat::Jpeg)
        .ok()?;
    if jpg.is_empty() { None } else { Some(jpg) }
}

fn load_observation_rgba(obs: &PhoneObservation) -> Option<RgbaImage> {
    if !obs.screenshot_path.trim().is_empty()
        && let Ok(img) = image::open(&obs.screenshot_path)
    {
        return Some(img.to_rgba8());
    }
    if let Some(ref inline) = obs.inline_image
        && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(&inline.data)
        && let Ok(img) = image::load_from_memory(&raw)
    {
        return Some(img.to_rgba8());
    }
    None
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn is_canvas_hid_touch_or_key_action(action: &str) -> bool {
    matches!(
        crate::policy::normalize_action_name(action),
        "tap"
            | "double_tap"
            | "long_press"
            | "drag"
            | "swipe"
            | "slider"
            | "scroll"
            | "pinch"
            | "press_key"
            | "type_text"
            | "fill"
            | "fill_secret"
            | "ax_press"
    )
}

fn classify_error_outcome(err: &CoreError) -> &'static str {
    match err.code() {
        "TIMEOUT" | "AX_TIMEOUT" | "PROTOCOL_ERROR" | "IO_ERROR" => "unknown",
        _ => "not_sent",
    }
}

/// Multi-device `--canvas` orchestrator layered cleanly atop [`DeviceFleetRouter`].
pub struct CanvasOrchestrator {
    fleet: Arc<DeviceFleetRouter>,
}

impl CanvasOrchestrator {
    pub fn new(fleet: Arc<DeviceFleetRouter>) -> Self {
        Self { fleet }
    }

    pub fn fleet(&self) -> &Arc<DeviceFleetRouter> {
        &self.fleet
    }

    /// Resolve the effective device roster: explicit `requested` list or the fleet's active UDIDs.
    pub fn resolve_devices(
        &self,
        requested: &[CanvasDeviceSpec],
    ) -> CoreResult<Vec<CanvasDeviceSpec>> {
        if !requested.is_empty() {
            return Ok(requested.to_vec());
        }
        let active = self.fleet.list_active_udids();
        if active.is_empty() {
            let platform = match self.fleet.default_client().backend().platform() {
                "android" => CanvasPlatform::Android,
                "ios_simulator" => CanvasPlatform::IosSimulator,
                _ => CanvasPlatform::Ios,
            };
            return Ok(vec![CanvasDeviceSpec {
                alias: platform.default_alias_prefix().to_string(),
                platform,
                device_id: "default-device".to_string(),
            }]);
        }
        let specs: Vec<String> = active
            .into_iter()
            .map(|u| {
                let plat = self
                    .fleet
                    .resolve(Some(&u))
                    .map(|c| c.backend().platform())
                    .unwrap_or("ios");
                format!("{plat}:{u}")
            })
            .collect();
        parse_canvas_device_specs(&specs, CanvasPlatform::Ios)
    }

    /// Observe all target devices concurrently with per-device timeout & strict failure isolation.
    pub async fn observe(&self, opts: &CanvasObserveOptions) -> CoreResult<CanvasObservation> {
        let started = Instant::now();
        let devices = self.resolve_devices(&opts.devices)?;
        let timeout_ms = opts
            .per_device_timeout_ms
            .unwrap_or(DEFAULT_CANVAS_TIMEOUT_MS)
            .max(10);
        let max_conc = opts
            .max_concurrency
            .unwrap_or(DEFAULT_CANVAS_MAX_CONCURRENCY)
            .max(1);
        let tile_max_dim = opts
            .tile_max_dim
            .unwrap_or(DEFAULT_CANVAS_TILE_MAX_DIM)
            .max(64);
        let sem = Arc::new(Semaphore::new(max_conc));

        let mut per_dev_opts = ObserveOptions {
            elements_mode: opts.elements_mode.clone(),
            som: opts.som,
            grid: opts.grid,
            include_image: false,
            session_key: opts.session_key.clone(),
            ..Default::default()
        };
        if per_dev_opts.max_dim.is_none() {
            per_dev_opts.max_dim = Some(tile_max_dim);
        }

        enum TileFetch {
            Ok {
                obs: Box<PhoneObservation>,
                image: Option<RgbaImage>,
                duration_ms: u64,
            },
            Timeout {
                duration_ms: u64,
            },
            Err {
                code: String,
                message: String,
                outcome: &'static str,
                duration_ms: u64,
            },
        }

        let mut join_set: JoinSet<(usize, TileFetch)> = JoinSet::new();
        for (idx, spec) in devices.iter().enumerate() {
            let fleet = Arc::clone(&self.fleet);
            let sem = Arc::clone(&sem);
            let spec_owned = spec.clone();
            let dev_opts = per_dev_opts.clone();
            join_set.spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return (
                        idx,
                        TileFetch::Err {
                            code: "CANVAS_SEMAPHORE_CLOSED".into(),
                            message: "Canvas concurrency semaphore closed.".into(),
                            outcome: "not_sent",
                            duration_ms: 0,
                        },
                    );
                };
                let dev_started = Instant::now();
                let target_udid = if spec_owned.device_id == "default-device" {
                    None
                } else {
                    Some(spec_owned.device_id.as_str())
                };
                let client = match fleet.resolve(target_udid) {
                    Ok(c) => c,
                    Err(e) => {
                        return (
                            idx,
                            TileFetch::Err {
                                code: e.code().to_string(),
                                message: e.to_string(),
                                outcome: "not_sent",
                                duration_ms: dev_started.elapsed().as_millis() as u64,
                            },
                        );
                    }
                };
                match tokio::time::timeout(
                    Duration::from_millis(timeout_ms),
                    client.observe(&dev_opts),
                )
                .await
                {
                    Ok(Ok(obs)) => {
                        let image = load_observation_rgba(&obs);
                        (
                            idx,
                            TileFetch::Ok {
                                obs: Box::new(obs),
                                image,
                                duration_ms: dev_started.elapsed().as_millis() as u64,
                            },
                        )
                    }
                    Ok(Err(e)) => (
                        idx,
                        TileFetch::Err {
                            code: e.code().to_string(),
                            message: e.to_string(),
                            outcome: classify_error_outcome(&e),
                            duration_ms: dev_started.elapsed().as_millis() as u64,
                        },
                    ),
                    Err(_) => (
                        idx,
                        TileFetch::Timeout {
                            duration_ms: dev_started.elapsed().as_millis() as u64,
                        },
                    ),
                }
            });
        }

        let mut fetched: Vec<Option<TileFetch>> = (0..devices.len()).map(|_| None).collect();
        while let Some(res) = join_set.join_next().await {
            if let Ok((idx, item)) = res {
                fetched[idx] = Some(item);
            }
        }

        let mut native_sizes = Vec::with_capacity(devices.len());
        for item in &fetched {
            match item {
                Some(TileFetch::Ok { obs, image, .. }) => {
                    let w = image
                        .as_ref()
                        .map(RgbaImage::width)
                        .unwrap_or(obs.geometry.width)
                        .max(1);
                    let h = image
                        .as_ref()
                        .map(RgbaImage::height)
                        .unwrap_or(obs.geometry.height)
                        .max(1);
                    native_sizes.push((w, h));
                }
                _ => native_sizes.push((PLACEHOLDER_TILE_WIDTH, PLACEHOLDER_TILE_HEIGHT)),
            }
        }

        let (layout, tile_rects) = compute_canvas_layout(
            &native_sizes,
            opts.layout,
            opts.columns,
            tile_max_dim,
            DEFAULT_CANVAS_PADDING_PX,
            DEFAULT_CANVAS_HEADER_PX,
        );

        let mut tiles = Vec::with_capacity(devices.len());
        let mut tile_images: Vec<Option<RgbaImage>> = Vec::with_capacity(devices.len());
        let mut elements = Vec::new();
        let mut succeeded_count = 0usize;
        let mut failed_count = 0usize;

        for (idx, (spec, rect)) in devices.iter().zip(tile_rects).enumerate() {
            match fetched[idx].take() {
                Some(TileFetch::Ok {
                    obs,
                    image,
                    duration_ms,
                }) => {
                    succeeded_count += 1;
                    let dev_w = obs.geometry.width.max(1);
                    let dev_h = obs.geometry.height.max(1);
                    for (el_idx, el) in obs.elements.iter().enumerate() {
                        let ref_num =
                            parse_element_number(&el.ref_id).unwrap_or((el_idx + 1) as u32);
                        let dev_bounds = CanvasRect {
                            x: el.bounds.x,
                            y: el.bounds.y,
                            width: el.bounds.width,
                            height: el.bounds.height,
                        };
                        let canvas_bounds =
                            project_bounds_to_canvas(dev_bounds, dev_w, dev_h, &rect);
                        elements.push(CanvasElement {
                            canvas_ref: spec.canonical_ref(ref_num),
                            alias_ref: spec.alias_ref(ref_num),
                            device_ref: format!("@e{ref_num}"),
                            alias: spec.alias.clone(),
                            platform: spec.platform,
                            device_id: spec.device_id.clone(),
                            role: el.role.clone(),
                            label: el.label.clone(),
                            value: el.value.clone(),
                            identifier: el.identifier.clone(),
                            source: el.source.clone(),
                            device_bounds: dev_bounds,
                            canvas_bounds,
                            clickable: true,
                            enabled: true,
                        });
                    }
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Ok,
                        outcome: "done".to_string(),
                        observation_id: Some(obs.observation_id.clone()),
                        duration_ms,
                        device_width: dev_w,
                        device_height: dev_h,
                        element_count: obs.elements.len(),
                        tile_rect: rect,
                        screenshot_path: Some(obs.screenshot_path.clone()),
                        screenshot_sha256: Some(obs.screenshot_sha256.clone()),
                        error_code: None,
                        error_message: None,
                    });
                    tile_images.push(image);
                }
                Some(TileFetch::Timeout { duration_ms }) => {
                    failed_count += 1;
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Timeout,
                        outcome: "unknown".to_string(),
                        observation_id: None,
                        duration_ms,
                        device_width: PLACEHOLDER_TILE_WIDTH,
                        device_height: PLACEHOLDER_TILE_HEIGHT,
                        element_count: 0,
                        tile_rect: rect,
                        screenshot_path: None,
                        screenshot_sha256: None,
                        error_code: Some("CANVAS_DEVICE_TIMEOUT".to_string()),
                        error_message: Some(format!(
                            "Device '{}' timed out after {}ms during canvas observe.",
                            spec.alias, timeout_ms
                        )),
                    });
                    tile_images.push(None);
                }
                Some(TileFetch::Err {
                    code,
                    message,
                    outcome,
                    duration_ms,
                }) => {
                    failed_count += 1;
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Error,
                        outcome: outcome.to_string(),
                        observation_id: None,
                        duration_ms,
                        device_width: PLACEHOLDER_TILE_WIDTH,
                        device_height: PLACEHOLDER_TILE_HEIGHT,
                        element_count: 0,
                        tile_rect: rect,
                        screenshot_path: None,
                        screenshot_sha256: None,
                        error_code: Some(code),
                        error_message: Some(message),
                    });
                    tile_images.push(None);
                }
                None => {
                    failed_count += 1;
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Error,
                        outcome: "unknown".to_string(),
                        observation_id: None,
                        duration_ms: 0,
                        device_width: PLACEHOLDER_TILE_WIDTH,
                        device_height: PLACEHOLDER_TILE_HEIGHT,
                        element_count: 0,
                        tile_rect: rect,
                        screenshot_path: None,
                        screenshot_sha256: None,
                        error_code: Some("CANVAS_TASK_ABORTED".to_string()),
                        error_message: Some("Canvas observe worker task aborted.".to_string()),
                    });
                    tile_images.push(None);
                }
            }
        }

        let canvas_id = format!("canvas-{}", Uuid::new_v4().simple());
        let include_image = opts.include_image;
        let layout_for_render = layout.clone();
        let tiles_for_render = tiles.clone();
        let (png_bytes, screenshot_sha256, inline_image) = tokio::task::spawn_blocking(move || {
            let canvas =
                render_canvas_composite_image(&layout_for_render, &tiles_for_render, &tile_images);
            let inline_jpg = if include_image {
                encode_inline_jpeg_from_rgba(&canvas)
            } else {
                None
            };
            let mut png_bytes = Vec::new();
            let mut cursor = Cursor::new(&mut png_bytes);
            image::DynamicImage::ImageRgba8(canvas)
                .write_to(&mut cursor, ImageFormat::Png)
                .map_err(|e| {
                    CoreError::coded("CANVAS_ENCODE_FAILED", format!("PNG encode failed: {e}"))
                })?;
            let sha = sha256_hex(&png_bytes);
            let inline = if include_image {
                Some(match inline_jpg {
                    Some(jpg) => InlineImageBlock {
                        block_type: "image".to_string(),
                        data: base64::engine::general_purpose::STANDARD.encode(&jpg),
                        mime_type: "image/jpeg".to_string(),
                    },
                    None => InlineImageBlock {
                        block_type: "image".to_string(),
                        data: base64::engine::general_purpose::STANDARD.encode(&png_bytes),
                        mime_type: "image/png".to_string(),
                    },
                })
            } else {
                None
            };
            Ok::<_, CoreError>((png_bytes, sha, inline))
        })
        .await
        .map_err(|e| {
            CoreError::coded(
                "CANVAS_ENCODE_FAILED",
                format!("Canvas render task failed: {e}"),
            )
        })??;

        let out_path = resolve_canvas_output_path(
            self.fleet.base_runtime_dir(),
            &canvas_id,
            opts.output_path.as_deref(),
            opts.restrict_output_to_runtime,
        )?;
        write_private_file_0600_with_runtime(
            &out_path,
            &png_bytes,
            Some(self.fleet.base_runtime_dir()),
        )?;

        let all_ok = failed_count == 0;
        let ok = succeeded_count > 0 || devices.is_empty();
        let partial_failure = succeeded_count > 0 && failed_count > 0;
        let outcome = if all_ok {
            "done"
        } else if tiles.iter().any(|t| t.outcome == "unknown") {
            "unknown"
        } else {
            "not_sent"
        };

        let mut obs = CanvasObservation {
            schema: CANVAS_SCHEMA_VERSION.to_string(),
            ok,
            all_ok,
            partial_failure,
            outcome: outcome.to_string(),
            canvas_id,
            timestamp: Utc::now().to_rfc3339(),
            duration_ms: started.elapsed().as_millis() as u64,
            succeeded_count,
            failed_count,
            layout,
            tiles,
            element_count: elements.len(),
            elements,
            screenshot_path: Some(out_path.display().to_string()),
            screenshot_sha256: Some(screenshot_sha256),
            inline_image,
            lucy_vd_events: Vec::new(),
        };
        if opts.include_lucy_vd_events {
            obs.lucy_vd_events.push(obs.to_lucy_vd_snapshot_event(1));
        }
        Ok(obs)
    }

    /// Execute targeted actions across multiple devices concurrently with per-device ordering and
    /// strict failure isolation.
    pub async fn act(&self, req: &CanvasActRequest) -> CoreResult<CanvasActReport> {
        let started = Instant::now();
        let devices = self.resolve_devices(&req.devices)?;
        if req.actions.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "canvas act requires at least one action in `actions`.",
            ));
        }

        let timeout_ms = req
            .per_device_timeout_ms
            .unwrap_or(DEFAULT_CANVAS_TIMEOUT_MS)
            .max(10);
        let max_conc = req
            .max_concurrency
            .unwrap_or(DEFAULT_CANVAS_MAX_CONCURRENCY)
            .max(1);

        struct ResolvedAction {
            index: usize,
            spec: CanvasDeviceSpec,
            canvas_ref_raw: Option<String>,
            phone_action: PhoneAction,
        }

        // Resolve target + strip canvas namespace from ref for each item; collect validation errors
        // without blocking valid actions on other devices.
        let mut results: Vec<Option<CanvasActionResult>> =
            (0..req.actions.len()).map(|_| None).collect();
        let mut per_device_queues: BTreeMap<String, Vec<ResolvedAction>> = BTreeMap::new();

        for (idx, item) in req.actions.iter().enumerate() {
            let resolution: CoreResult<(CanvasDeviceSpec, Option<String>, Option<String>)> =
                (|| {
                    let parsed_ref = match item.element_ref.as_deref() {
                        Some(raw) if raw.contains(':') => {
                            Some((raw.to_string(), CanvasRef::parse(raw)?))
                        }
                        _ => None,
                    };

                    let spec_from_ref = match &parsed_ref {
                        Some((_, cref)) => Some(cref.resolve_device(&devices)?.clone()),
                        None => None,
                    };
                    let spec_from_target = match item.target.as_deref() {
                        Some(t) if !t.trim().is_empty() => {
                            Some(resolve_device_target(t, &devices)?.clone())
                        }
                        _ => None,
                    };

                    let spec = match (spec_from_target, spec_from_ref) {
                        (Some(t), Some(r)) => {
                            if !t.device_id.eq_ignore_ascii_case(&r.device_id)
                                || !t.alias.eq_ignore_ascii_case(&r.alias)
                            {
                                return Err(CoreError::coded(
                                    "CANVAS_TARGET_MISMATCH",
                                    format!(
                                        "Action target '{}' disagrees with namespaced ref device '{}'.",
                                        t.alias, r.alias
                                    ),
                                ));
                            }
                            t
                        }
                        (Some(t), None) => t,
                        (None, Some(r)) => r,
                        (None, None) => {
                            if devices.len() == 1 {
                                devices[0].clone()
                            } else {
                                return Err(CoreError::coded(
                                    "MISSING_CANVAS_TARGET",
                                    "Canvas action must specify `target` or a namespaced `ref` (e.g. `iphone:e1`) when multiple devices are active.",
                                ));
                            }
                        }
                    };

                    let local_ref = match parsed_ref {
                        Some((_, cref)) => Some(cref.device_ref()),
                        None => item.element_ref.clone(),
                    };
                    let raw_canvas_ref = item
                        .element_ref
                        .as_deref()
                        .filter(|r| r.contains(':'))
                        .map(ToString::to_string);
                    Ok((spec, local_ref, raw_canvas_ref))
                })();

            match resolution {
                Ok((spec, local_ref, raw_canvas_ref)) => {
                    let phone_action = PhoneAction {
                        action: Some(item.action.clone()),
                        element_ref: local_ref,
                        selector: item.selector.clone(),
                        label: item.label.clone(),
                        identifier: item.identifier.clone(),
                        role: item.role.clone(),
                        text: item.text.clone(),
                        x: item.x,
                        y: item.y,
                        x2: item.x2,
                        y2: item.y2,
                        coord_space: item.coord_space.clone(),
                        direction: item.direction.clone(),
                        key: item.key.clone(),
                        button: item.button.clone(),
                        bundle_id: item.bundle_id.clone().or_else(|| item.package.clone()),
                        duration: item.duration,
                        hold: item.hold,
                        clear: item.clear,
                        submit: item.submit,
                        confirm_risky: item.confirm_risky,
                        approval_card_id: item.approval_card_id.clone(),
                        require_human_approval: item.require_human_approval,
                        request_id: item.request_id.clone(),
                        observation_id: item.observation_id.clone(),
                        session_key: item.session_key.clone().or_else(|| req.session_key.clone()),
                        ..Default::default()
                    };
                    let queue_key = format!(
                        "{}:{}",
                        spec.platform.as_str(),
                        spec.device_id.to_ascii_lowercase()
                    );
                    per_device_queues
                        .entry(queue_key)
                        .or_default()
                        .push(ResolvedAction {
                            index: idx,
                            spec,
                            canvas_ref_raw: raw_canvas_ref,
                            phone_action,
                        });
                }
                Err(err) => {
                    results[idx] = Some(CanvasActionResult {
                        index: idx,
                        alias: item.target.clone().unwrap_or_else(|| "unresolved".into()),
                        platform: CanvasPlatform::Ios,
                        device_id: "unresolved".into(),
                        action: item.action.clone(),
                        canvas_ref: item.element_ref.clone(),
                        ok: false,
                        outcome: "not_sent".to_string(),
                        duration_ms: 0,
                        result: None,
                        error_code: Some(err.code().to_string()),
                        error_message: Some(err.to_string()),
                    });
                }
            }
        }

        let sem = Arc::new(Semaphore::new(max_conc));
        let mut join_set: JoinSet<Vec<CanvasActionResult>> = JoinSet::new();

        for (_key, queue) in per_device_queues {
            let fleet = Arc::clone(&self.fleet);
            let sem = Arc::clone(&sem);
            join_set.spawn(async move {
                let mut dev_out = Vec::with_capacity(queue.len());
                let Ok(_permit) = sem.acquire_owned().await else {
                    for item in queue {
                        dev_out.push(CanvasActionResult {
                            index: item.index,
                            alias: item.spec.alias,
                            platform: item.spec.platform,
                            device_id: item.spec.device_id,
                            action: item.phone_action.action.unwrap_or_default(),
                            canvas_ref: item.canvas_ref_raw,
                            ok: false,
                            outcome: "not_sent".to_string(),
                            duration_ms: 0,
                            result: None,
                            error_code: Some("CANVAS_SEMAPHORE_CLOSED".into()),
                            error_message: Some("Canvas semaphore closed.".into()),
                        });
                    }
                    return dev_out;
                };

                let mut queue_iter = queue.into_iter();
                while let Some(item) = queue_iter.next() {
                    let act_started = Instant::now();
                    let action_name = item.phone_action.action.clone().unwrap_or_default();
                    let target_udid = if item.spec.device_id == "default-device" {
                        None
                    } else {
                        Some(item.spec.device_id.as_str())
                    };
                    let client = match fleet.resolve(target_udid) {
                        Ok(c) => c,
                        Err(e) => {
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias,
                                platform: item.spec.platform,
                                device_id: item.spec.device_id,
                                action: action_name,
                                canvas_ref: item.canvas_ref_raw,
                                ok: false,
                                outcome: "not_sent".to_string(),
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: None,
                                error_code: Some(e.code().to_string()),
                                error_message: Some(e.to_string()),
                            });
                            continue;
                        }
                    };

                    let mut abort_reason: Option<String> = None;
                    match tokio::time::timeout(
                        Duration::from_millis(timeout_ms),
                        client.act(&item.phone_action),
                    )
                    .await
                    {
                        Ok(Ok(val)) => {
                            let ok_val = val.get("ok").and_then(Value::as_bool).unwrap_or(true);
                            let outcome_str = val
                                .get("outcome")
                                .and_then(Value::as_str)
                                .unwrap_or(if ok_val { "done" } else { "not_sent" })
                                .to_string();
                            if outcome_str == "unknown" {
                                abort_reason = Some(format!(
                                    "Canvas action '{}' on '{}' ended with outcome=unknown.",
                                    action_name, item.spec.alias
                                ));
                            }
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias.clone(),
                                platform: item.spec.platform,
                                device_id: item.spec.device_id.clone(),
                                action: action_name.clone(),
                                canvas_ref: item.canvas_ref_raw,
                                ok: ok_val,
                                outcome: outcome_str,
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: Some(val),
                                error_code: None,
                                error_message: None,
                            });
                        }
                        Ok(Err(e)) => {
                            let outcome_str = classify_error_outcome(&e);
                            if outcome_str == "unknown" {
                                abort_reason = Some(format!(
                                    "Canvas action '{}' on '{}' failed with uncertain outcome ({}): {}",
                                    action_name,
                                    item.spec.alias,
                                    e.code(),
                                    e
                                ));
                            }
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias.clone(),
                                platform: item.spec.platform,
                                device_id: item.spec.device_id.clone(),
                                action: action_name.clone(),
                                canvas_ref: item.canvas_ref_raw,
                                ok: false,
                                outcome: outcome_str.to_string(),
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: None,
                                error_code: Some(e.code().to_string()),
                                error_message: Some(e.to_string()),
                            });
                        }
                        Err(_) => {
                            // Mid-flight timeout on a mutating action MUST report `unknown`,
                            // mark taint + HID quarantine, and abort all remaining queued items!
                            let msg = format!(
                                "Device '{}' timed out after {}ms during canvas act.",
                                item.spec.alias, timeout_ms
                            );
                            abort_reason = Some(msg.clone());
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias.clone(),
                                platform: item.spec.platform,
                                device_id: item.spec.device_id.clone(),
                                action: action_name.clone(),
                                canvas_ref: item.canvas_ref_raw,
                                ok: false,
                                outcome: "unknown".to_string(),
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: None,
                                error_code: Some("CANVAS_DEVICE_TIMEOUT".to_string()),
                                error_message: Some(msg),
                            });
                        }
                    }

                    if let Some(reason) = abort_reason {
                        client.taint_tracker().mark_tainted(reason.clone(), None);
                        if is_canvas_hid_touch_or_key_action(&action_name) {
                            let _ = client
                                .quarantine()
                                .mark_quarantined(&item.spec.device_id, reason.clone());
                        }
                        for rem in queue_iter {
                            dev_out.push(CanvasActionResult {
                                index: rem.index,
                                alias: rem.spec.alias,
                                platform: rem.spec.platform,
                                device_id: rem.spec.device_id,
                                action: rem.phone_action.action.unwrap_or_default(),
                                canvas_ref: rem.canvas_ref_raw,
                                ok: false,
                                outcome: "not_sent".to_string(),
                                duration_ms: 0,
                                result: None,
                                error_code: Some("CANVAS_ABORTED_AFTER_UNKNOWN".to_string()),
                                error_message: Some(format!(
                                    "Aborted queued action after prior '{}' on '{}' ended with outcome=unknown.",
                                    action_name, item.spec.alias
                                )),
                            });
                        }
                        break;
                    }
                }
                dev_out
            });
        }

        while let Some(joined) = join_set.join_next().await {
            if let Ok(dev_results) = joined {
                for r in dev_results {
                    let r_idx = r.index;
                    results[r_idx] = Some(r);
                }
            }
        }

        let ordered: Vec<CanvasActionResult> = results
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.unwrap_or_else(|| CanvasActionResult {
                    index: i,
                    alias: "unknown".into(),
                    platform: CanvasPlatform::Ios,
                    device_id: "unknown".into(),
                    action: req.actions[i].action.clone(),
                    canvas_ref: req.actions[i].element_ref.clone(),
                    ok: false,
                    outcome: "unknown".to_string(),
                    duration_ms: 0,
                    result: None,
                    error_code: Some("CANVAS_TASK_ABORTED".into()),
                    error_message: Some("Canvas act worker aborted.".into()),
                })
            })
            .collect();

        let total = ordered.len();
        let succeeded = ordered.iter().filter(|r| r.ok).count();
        let failed = total.saturating_sub(succeeded);
        let any_unknown = ordered.iter().any(|r| r.outcome == "unknown");
        let outcome = if any_unknown {
            "unknown"
        } else if failed == 0 {
            "done"
        } else {
            "not_sent"
        };

        let observe_after = if req.observe_after {
            let obs_opts = CanvasObserveOptions {
                devices: devices.clone(),
                per_device_timeout_ms: req.per_device_timeout_ms,
                max_concurrency: req.max_concurrency,
                session_key: req.session_key.clone(),
                include_image: false,
                ..Default::default()
            };
            self.observe(&obs_opts).await.ok()
        } else {
            None
        };

        let mut report = CanvasActReport {
            schema: CANVAS_SCHEMA_VERSION.to_string(),
            ok: failed == 0,
            partial_ok: succeeded > 0 && failed > 0,
            outcome: outcome.to_string(),
            total,
            succeeded,
            failed,
            duration_ms: started.elapsed().as_millis() as u64,
            results: ordered,
            observe_after,
            lucy_vd_events: Vec::new(),
        };
        if req.include_lucy_vd_events {
            report.lucy_vd_events = report.to_lucy_vd_action_events(1);
        }
        Ok(report)
    }

    /// Inspect status, safety locks, taint, quarantine, and E-STOP state across all canvas devices.
    pub async fn status(
        &self,
        requested: &[CanvasDeviceSpec],
        per_device_timeout_ms: Option<u64>,
        include_lucy_vd_events: bool,
    ) -> CoreResult<CanvasStatusReport> {
        let devices = self.resolve_devices(requested)?;
        let timeout_ms = per_device_timeout_ms
            .unwrap_or(DEFAULT_CANVAS_TIMEOUT_MS)
            .max(10);

        let mut join_set: JoinSet<(usize, CanvasDeviceStatus)> = JoinSet::new();
        for (idx, spec) in devices.iter().enumerate() {
            let fleet = Arc::clone(&self.fleet);
            let spec_owned = spec.clone();
            join_set.spawn(async move {
                let target_udid = if spec_owned.device_id == "default-device" {
                    None
                } else {
                    Some(spec_owned.device_id.as_str())
                };
                let client = match fleet.resolve(target_udid) {
                    Ok(c) => c,
                    Err(e) => {
                        return (
                            idx,
                            CanvasDeviceStatus {
                                alias: spec_owned.alias,
                                platform: spec_owned.platform,
                                device_id: spec_owned.device_id,
                                ok: false,
                                status: CanvasTileStatus::Error,
                                control_enabled: false,
                                estopped: false,
                                tainted: false,
                                quarantined: false,
                                lock_owner: None,
                                details: None,
                                error_code: Some(e.code().to_string()),
                                error_message: Some(e.to_string()),
                            },
                        );
                    }
                };
                let estopped = client.estop_status().map_or(true, |e| e.active);
                let tainted = client.taint_tracker().state().tainted;
                let quarantined = client.quarantine().is_quarantined(&spec_owned.device_id);
                let control_enabled = client.policy().allow_control;
                let lock_owner = client
                    .control_lock("status", None, None, None, None, false)
                    .await
                    .ok()
                    .and_then(|r| r.control_lock.map(|l| l.owner));

                match tokio::time::timeout(Duration::from_millis(timeout_ms), client.status()).await
                {
                    Ok(Ok(val)) => (
                        idx,
                        CanvasDeviceStatus {
                            alias: spec_owned.alias,
                            platform: spec_owned.platform,
                            device_id: spec_owned.device_id,
                            ok: true,
                            status: CanvasTileStatus::Ok,
                            control_enabled,
                            estopped,
                            tainted,
                            quarantined,
                            lock_owner,
                            details: Some(val),
                            error_code: None,
                            error_message: None,
                        },
                    ),
                    Ok(Err(e)) => (
                        idx,
                        CanvasDeviceStatus {
                            alias: spec_owned.alias,
                            platform: spec_owned.platform,
                            device_id: spec_owned.device_id,
                            ok: false,
                            status: CanvasTileStatus::Error,
                            control_enabled,
                            estopped,
                            tainted,
                            quarantined,
                            lock_owner,
                            details: None,
                            error_code: Some(e.code().to_string()),
                            error_message: Some(e.to_string()),
                        },
                    ),
                    Err(_) => {
                        let msg = format!(
                            "Device '{}' timed out after {}ms during canvas status.",
                            spec_owned.alias, timeout_ms
                        );
                        (
                            idx,
                            CanvasDeviceStatus {
                                alias: spec_owned.alias,
                                platform: spec_owned.platform,
                                device_id: spec_owned.device_id,
                                ok: false,
                                status: CanvasTileStatus::Timeout,
                                control_enabled,
                                estopped,
                                tainted,
                                quarantined,
                                lock_owner,
                                details: None,
                                error_code: Some("CANVAS_DEVICE_TIMEOUT".to_string()),
                                error_message: Some(msg),
                            },
                        )
                    }
                }
            });
        }

        let mut slots: Vec<Option<CanvasDeviceStatus>> = (0..devices.len()).map(|_| None).collect();
        while let Some(res) = join_set.join_next().await {
            if let Ok((idx, st)) = res {
                slots[idx] = Some(st);
            }
        }
        let ordered: Vec<CanvasDeviceStatus> = slots.into_iter().flatten().collect();
        let all_ok = ordered.iter().all(|d| d.ok);
        let mut report = CanvasStatusReport {
            schema: CANVAS_SCHEMA_VERSION.to_string(),
            ok: all_ok,
            outcome: if all_ok { "done" } else { "not_sent" }.to_string(),
            device_count: ordered.len(),
            devices: ordered,
            lucy_vd_events: Vec::new(),
        };
        if include_lucy_vd_events {
            report.lucy_vd_events = report.to_lucy_vd_status_events(1);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{MockPhoneBackend, PhoneBackend};
    use crate::fleet::device_runtime_dir_for;
    use crate::policy::ControlPolicy;
    use crate::service::PhoneClient;
    use agent_iphone_protocol::{
        AppInfoEntry, AxScreen, DiscoveredDevice, FileDomain, FileTransport, HardwareButton,
        IconEntry, PhysicalDeviceInfo, RecordingStatus, SyslogEntry, SyslogFilter, SyslogStatus,
    };
    use async_trait::async_trait;

    struct HangingBackend {
        inner: MockPhoneBackend,
        delay: Duration,
    }

    #[async_trait]
    impl PhoneBackend for HangingBackend {
        fn platform(&self) -> &'static str {
            "mock"
        }
        fn is_mock(&self) -> bool {
            true
        }
        async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
            self.inner.list_devices().await
        }
        async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
            tokio::time::sleep(self.delay).await;
            self.inner.status().await
        }
        async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
            tokio::time::sleep(self.delay).await;
            self.inner.screenshot(jpeg).await
        }
        async fn list_apps(
            &self,
            include_hidden: bool,
            include_internal: bool,
            query: Option<&str>,
        ) -> CoreResult<Vec<AppInfoEntry>> {
            self.inner
                .list_apps(include_hidden, include_internal, query)
                .await
        }
        async fn launch_app(
            &self,
            bundle_id: &str,
            arguments: &[String],
            kill_existing: bool,
            environment: Option<&HashMap<String, String>>,
        ) -> CoreResult<u32> {
            self.inner
                .launch_app(bundle_id, arguments, kill_existing, environment)
                .await
        }
        async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
            self.inner.terminate_app(bundle_id).await
        }
        async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
            self.inner.icons().await
        }
        async fn rotate(&self, direction: &str) -> CoreResult<String> {
            self.inner.rotate(direction).await
        }
        async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
            tokio::time::sleep(self.delay).await;
            self.inner.tap(hx, hy).await
        }
        async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
            self.inner.double_tap(hx, hy).await
        }
        async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
            self.inner.long_press(hx, hy, hold_secs).await
        }
        async fn drag(
            &self,
            x1: u16,
            y1: u16,
            x2: u16,
            y2: u16,
            duration_secs: f64,
            steps: usize,
        ) -> CoreResult<()> {
            self.inner.drag(x1, y1, x2, y2, duration_secs, steps).await
        }
        async fn pinch(
            &self,
            cx: u16,
            cy: u16,
            scale: f64,
            rotate_deg: f64,
            duration_secs: f64,
            steps: usize,
        ) -> CoreResult<()> {
            self.inner
                .pinch(cx, cy, scale, rotate_deg, duration_secs, steps)
                .await
        }
        async fn type_text(
            &self,
            text: &str,
            type_method: &str,
            clear: bool,
            submit: bool,
        ) -> CoreResult<String> {
            self.inner.type_text(text, type_method, clear, submit).await
        }
        async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
            self.inner.press_key(key_spec, count).await
        }
        async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
            tokio::time::sleep(self.delay).await;
            self.inner.press_button(button, hold_ms).await
        }
        async fn keep_awake_pulse(&self) -> CoreResult<()> {
            self.inner.keep_awake_pulse().await
        }
        async fn sleep_hid_and_display(&self) -> CoreResult<()> {
            self.inner.sleep_hid_and_display().await
        }
        async fn display_status(&self) -> CoreResult<Value> {
            self.inner.display_status().await
        }
        async fn read_ax(
            &self,
            max_age: Option<Duration>,
            full: bool,
            include_offscreen: bool,
            raw: bool,
        ) -> CoreResult<(u64, AxScreen)> {
            tokio::time::sleep(self.delay).await;
            self.inner
                .read_ax(max_age, full, include_offscreen, raw)
                .await
        }
        async fn push_file(
            &self,
            local_path: &Path,
            remote_path: &str,
            domain: FileDomain,
            identifier: Option<&str>,
            transport: FileTransport,
        ) -> CoreResult<u64> {
            self.inner
                .push_file(local_path, remote_path, domain, identifier, transport)
                .await
        }
        async fn pull_file(
            &self,
            remote_path: &str,
            local_path: &Path,
            overwrite: bool,
            domain: FileDomain,
            identifier: Option<&str>,
            transport: FileTransport,
        ) -> CoreResult<u64> {
            self.inner
                .pull_file(
                    remote_path,
                    local_path,
                    overwrite,
                    domain,
                    identifier,
                    transport,
                )
                .await
        }
        async fn syslog_start(&self, pid: Option<u32>) -> CoreResult<SyslogStatus> {
            self.inner.syslog_start(pid).await
        }
        async fn syslog_read(&self, filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
            self.inner.syslog_read(filter).await
        }
        async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
            self.inner.syslog_stop().await
        }
        async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
            self.inner.syslog_status().await
        }
        async fn record_start(
            &self,
            output_path: std::path::PathBuf,
            display_id: i64,
            rotation: u16,
            max_seconds: Option<f64>,
        ) -> CoreResult<RecordingStatus> {
            self.inner
                .record_start(output_path, display_id, rotation, max_seconds)
                .await
        }
        async fn record_stop(&self) -> CoreResult<RecordingStatus> {
            self.inner.record_stop().await
        }
        async fn record_status(&self) -> CoreResult<RecordingStatus> {
            self.inner.record_status().await
        }
    }

    fn make_mock_client(runtime_dir: PathBuf, allow_control: bool) -> Arc<PhoneClient> {
        let mut policy = ControlPolicy::new(allow_control, false);
        policy.min_action_interval_ms = 0.0;
        Arc::new(
            PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
                .with_runtime_dir(runtime_dir),
        )
    }

    #[test]
    fn parses_canonical_and_alias_refs_including_wireless_host_port() {
        let specs = parse_canvas_device_specs(
            &[
                "iphone=ios:00008140-AAAA".into(),
                "galaxy=android:192.168.1.10:5555".into(),
                "ios:00008140-BBBB".into(),
            ],
            CanvasPlatform::Ios,
        )
        .unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].alias, "iphone");
        assert_eq!(specs[1].device_id, "192.168.1.10:5555");
        assert_eq!(specs[2].alias, "iphone-2");

        let r1 = CanvasRef::parse("iphone:e5").unwrap();
        assert_eq!(r1.device_ref(), "@e5");
        assert_eq!(
            r1.resolve_device(&specs).unwrap().device_id,
            "00008140-AAAA"
        );

        let r2 = CanvasRef::parse("android:192.168.1.10:5555:@e2").unwrap();
        assert_eq!(r2.element_index, 2);
        assert_eq!(r2.resolve_device(&specs).unwrap().alias, "galaxy");

        let r3 = CanvasRef::parse("ios:00008140-bbbb:e1").unwrap();
        assert_eq!(r3.resolve_device(&specs).unwrap().alias, "iphone-2");

        for bad in [
            "e5",
            "iphone:e0",
            "iphone:foo",
            "../evil:e1",
            ":e1",
            "iphone:",
        ] {
            assert_eq!(
                CanvasRef::parse(bad).unwrap_err().code(),
                "INVALID_CANVAS_REF",
                "expected rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn layout_projection_stays_inside_tile_content_rect() {
        let (layout, rects) = compute_canvas_layout(
            &[(393, 852), (1080, 2400), (1024, 1366), (412, 915)],
            CanvasLayoutMode::Auto,
            None,
            720,
            16,
            36,
        );
        assert_eq!(layout.columns, 2);
        assert_eq!(layout.rows, 2);
        assert_eq!(rects.len(), 4);

        let proj = project_bounds_to_canvas(
            CanvasRect {
                x: 20,
                y: 100,
                width: 350,
                height: 60,
            },
            393,
            852,
            &rects[0],
        );
        assert!(proj.x >= rects[0].content_x as i32);
        assert!(proj.y >= rects[0].content_y as i32);
        assert!(proj.x + proj.width <= (rects[0].content_x + rects[0].content_width) as i32);
        assert!(proj.y + proj.height <= (rects[0].content_y + rects[0].content_height) as i32);
    }

    #[tokio::test]
    async fn canvas_observe_and_act_with_failure_isolation() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let default_client = make_mock_client(base.join("default"), true);

        let fast_client = make_mock_client(
            device_runtime_dir_for(&base, "00008140-FAST").unwrap(),
            true,
        );
        let mut slow_policy = ControlPolicy::new(true, false);
        slow_policy.min_action_interval_ms = 0.0;
        let slow_client = Arc::new(
            PhoneClient::new(
                Arc::new(HangingBackend {
                    inner: MockPhoneBackend::default(),
                    delay: Duration::from_secs(15),
                }),
                slow_policy,
            )
            .with_runtime_dir(device_runtime_dir_for(&base, "00008140-SLOW").unwrap()),
        );

        let router = Arc::new(
            DeviceFleetRouter::new(default_client, None).with_base_runtime_dir(base.clone()),
        );
        router.register_client("00008140-FAST", fast_client);
        router.register_client("00008140-SLOW", slow_client);

        let orch = CanvasOrchestrator::new(router);
        let devices = parse_canvas_device_specs(
            &[
                "fast=ios:00008140-FAST".into(),
                "slow=ios:00008140-SLOW".into(),
            ],
            CanvasPlatform::Ios,
        )
        .unwrap();

        let obs_started = Instant::now();
        let obs = orch
            .observe(&CanvasObserveOptions {
                devices: devices.clone(),
                tile_max_dim: Some(256),
                per_device_timeout_ms: Some(5000),
                include_image: false,
                elements_mode: Some("ax".into()),
                include_lucy_vd_events: true,
                ..Default::default()
            })
            .await
            .unwrap();
        // Must complete promptly despite 15s hung device.
        assert!(
            obs_started.elapsed() < Duration::from_secs(12),
            "canvas observe must not block on 15s hung device (elapsed={:?})",
            obs_started.elapsed()
        );
        assert_eq!(obs.schema, CANVAS_SCHEMA_VERSION);
        assert!(obs.ok);
        assert!(!obs.all_ok);
        assert!(obs.partial_failure);
        assert_eq!(obs.succeeded_count, 1);
        assert_eq!(obs.failed_count, 1);
        assert_eq!(obs.tiles[0].status, CanvasTileStatus::Ok);
        assert_eq!(obs.tiles[1].status, CanvasTileStatus::Timeout);
        assert!(obs.element_count > 0);
        assert!(obs.elements.iter().all(|e| e.alias == "fast"));
        assert!(obs.elements[0].alias_ref.starts_with("fast:e"));
        assert!(
            obs.elements[0]
                .canvas_ref
                .starts_with("ios:00008140-FAST:e")
        );
        assert!(Path::new(obs.screenshot_path.as_deref().unwrap()).is_file());
        assert_eq!(obs.lucy_vd_events.len(), 1);
        assert_eq!(obs.lucy_vd_events[0].event_type, "canvas.snapshot");

        // Concurrent act: fast device succeeds while slow device times out -> outcome = "unknown"
        let first_ref = obs.elements[0].alias_ref.clone();
        let act_report = orch
            .act(&CanvasActRequest {
                devices,
                actions: vec![
                    CanvasActionItem {
                        action: "tap".into(),
                        element_ref: Some(first_ref),
                        ..Default::default()
                    },
                    CanvasActionItem {
                        target: Some("slow".into()),
                        action: "home".into(),
                        ..Default::default()
                    },
                ],
                per_device_timeout_ms: Some(5000),
                include_lucy_vd_events: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!act_report.ok);
        assert!(act_report.partial_ok);
        assert_eq!(act_report.outcome, "unknown");
        assert_eq!(act_report.succeeded, 1);
        assert_eq!(act_report.failed, 1);
        assert!(act_report.results[0].ok);
        assert_eq!(
            act_report.results[1].error_code.as_deref(),
            Some("CANVAS_DEVICE_TIMEOUT")
        );
        assert_eq!(act_report.lucy_vd_events.len(), 2);
    }

    #[tokio::test]
    async fn canvas_act_enforces_read_only_by_default() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let ro_client = make_mock_client(base.join("ro"), false);
        let router = Arc::new(
            DeviceFleetRouter::new(Arc::clone(&ro_client), Some("00008140-RO".into()))
                .with_base_runtime_dir(base),
        );
        let orch = CanvasOrchestrator::new(router);
        let devices =
            parse_canvas_device_specs(&["iphone=ios:00008140-RO".into()], CanvasPlatform::Ios)
                .unwrap();

        let report = orch
            .act(&CanvasActRequest {
                devices,
                actions: vec![CanvasActionItem {
                    target: Some("iphone".into()),
                    action: "home".into(),
                    ..Default::default()
                }],
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!report.ok);
        assert_eq!(report.outcome, "not_sent");
        assert_eq!(
            report.results[0].error_code.as_deref(),
            Some("CONTROL_DISABLED")
        );
    }

    #[tokio::test]
    async fn canvas_midflight_timeout_taints_quarantines_and_aborts_remaining_queue() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let default_client = make_mock_client(base.join("default"), true);

        let mut slow_policy = ControlPolicy::new(true, false);
        slow_policy.min_action_interval_ms = 0.0;
        let slow_rt = device_runtime_dir_for(&base, "00008140-HANG").unwrap();
        let slow_client = Arc::new(
            PhoneClient::new(
                Arc::new(HangingBackend {
                    inner: MockPhoneBackend::default(),
                    delay: Duration::from_secs(5),
                }),
                slow_policy,
            )
            .with_runtime_dir(slow_rt),
        );

        let router =
            Arc::new(DeviceFleetRouter::new(default_client, None).with_base_runtime_dir(base));
        router.register_client("00008140-HANG", Arc::clone(&slow_client));
        let orch = CanvasOrchestrator::new(router);
        let devices =
            parse_canvas_device_specs(&["slow=ios:00008140-HANG".into()], CanvasPlatform::Ios)
                .unwrap();

        let report = orch
            .act(&CanvasActRequest {
                devices,
                actions: vec![
                    CanvasActionItem {
                        target: Some("slow".into()),
                        action: "tap".into(),
                        x: Some(0.5),
                        y: Some(0.5),
                        coord_space: Some("normalized".into()),
                        ..Default::default()
                    },
                    CanvasActionItem {
                        target: Some("slow".into()),
                        action: "tap".into(),
                        x: Some(0.2),
                        y: Some(0.2),
                        coord_space: Some("normalized".into()),
                        ..Default::default()
                    },
                ],
                per_device_timeout_ms: Some(120),
                ..Default::default()
            })
            .await
            .unwrap();

        assert_eq!(report.results.len(), 2);
        assert_eq!(report.results[0].outcome, "unknown");
        assert_eq!(
            report.results[0].error_code.as_deref(),
            Some("CANVAS_DEVICE_TIMEOUT")
        );
        assert_eq!(report.results[1].outcome, "not_sent");
        assert_eq!(
            report.results[1].error_code.as_deref(),
            Some("CANVAS_ABORTED_AFTER_UNKNOWN")
        );
        assert!(
            slow_client.taint_tracker().state().tainted,
            "timed-out device must be marked tainted"
        );
        assert!(
            slow_client.quarantine().is_quarantined("00008140-HANG"),
            "timed-out HID touch action must quarantine device"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_private_file_0600_preserves_external_parent_dir_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let ext_dir = tmp.path().join("external");
        fs::create_dir_all(&ext_dir).unwrap();
        fs::set_permissions(&ext_dir, fs::Permissions::from_mode(0o755)).unwrap();

        let out_file = ext_dir.join("canvas.png");
        write_private_file_0600(&out_file, b"png-bytes").unwrap();

        let file_mode = fs::metadata(&out_file).unwrap().permissions().mode() & 0o777;
        let dir_mode = fs::metadata(&ext_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600);
        assert_eq!(
            dir_mode, 0o755,
            "external parent dir must NOT be chmod 0700"
        );
    }

    #[tokio::test]
    async fn canvas_status_fails_closed_on_corrupt_estop_and_forwards_action_fields() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let dev_rt = device_runtime_dir_for(&base, "00008140-FIELD").unwrap();
        let client = make_mock_client(dev_rt.clone(), true);
        let default_client = make_mock_client(base.join("default"), true);

        let router = Arc::new(
            DeviceFleetRouter::new(default_client, None).with_base_runtime_dir(base.clone()),
        );
        router.register_client("00008140-FIELD", Arc::clone(&client));
        let orch = CanvasOrchestrator::new(router);
        let devices =
            parse_canvas_device_specs(&["dev=ios:00008140-FIELD".into()], CanvasPlatform::Ios)
                .unwrap();

        // 1. Forward coord_space + require_human_approval + approval_card_id + identifier/role.
        let report = orch
            .act(&CanvasActRequest {
                devices: devices.clone(),
                actions: vec![
                    CanvasActionItem {
                        target: Some("dev".into()),
                        action: "tap".into(),
                        x: Some(0.5),
                        y: Some(0.5),
                        coord_space: Some("normalized".into()),
                        ..Default::default()
                    },
                    CanvasActionItem {
                        target: Some("dev".into()),
                        action: "tap".into(),
                        x: Some(0.5),
                        y: Some(0.5),
                        label: Some("Delete Account".into()),
                        confirm_risky: true,
                        coord_space: Some("normalized".into()),
                        require_human_approval: true,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(report.results[0].ok, "normalized tap should succeed");
        assert!(
            !report.results[1].ok
                && report.results[1].error_code.as_deref() == Some("APPROVAL_REQUIRED"),
            "require_human_approval must be forwarded into PhoneAction: {:?}",
            report.results[1]
        );

        // 2. Corrupt estop.json (and corrupt epoch.json -> Err) must fail closed (`estopped == true`).
        let mock_ctrl_dir = dev_rt.join("mock-control");
        fs::create_dir_all(&mock_ctrl_dir).unwrap();
        fs::write(mock_ctrl_dir.join("estop.json"), b"{not valid json").unwrap();
        let status = orch.status(&devices, Some(2000), false).await.unwrap();
        assert_eq!(status.devices.len(), 1);
        assert!(
            status.devices[0].estopped,
            "corrupt estop.json must fail closed as estopped=true"
        );
        let _ = fs::remove_file(mock_ctrl_dir.join("estop.json"));
        fs::write(mock_ctrl_dir.join("epoch.json"), b"{corrupt epoch").unwrap();
        let status_corrupt_epoch = orch.status(&devices, Some(2000), false).await.unwrap();
        assert!(
            status_corrupt_epoch.devices[0].estopped,
            "unreadable/corrupt epoch.json error must also fail closed as estopped=true"
        );
    }
}
