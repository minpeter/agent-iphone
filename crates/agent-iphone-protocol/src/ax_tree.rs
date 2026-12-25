// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HyunSeob (adapted from HyunSeob/iphone-cli; remains under the MIT License)

//! Accessibility tree dumps from `remoteAXService` and screen element builder.
//!
//! 1:1 Rust port of `src/agent_iphone/ax_tree.py` / `HyunSeob/iphone-cli` (MIT),
//! verified against the real iPhone 16 Pro LockScreen & Calculator binary fixtures
//! in `tests/fixtures/ax/` and `tests/fixtures/iphone_cli/`.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as JsonValue};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::ax_archive::{self, KaValue};
use crate::error::{ProtocolError, ProtocolResult};

// Numbered accessibility attributes observed on iOS 27.x.
pub const ATTR_LABEL: i64 = 3;
pub const ATTR_CHILDREN: i64 = 8;
pub const ATTR_VISIBLE_CHILDREN: i64 = 9;
pub const ATTR_FRAME: i64 = 21;
pub const ATTR_HINT: i64 = 23;
pub const ATTR_IDENTIFIER: i64 = 25;
pub const ATTR_IS_ELEMENT: i64 = 26;
pub const ATTR_LABEL_PLAIN: i64 = 33;
pub const ATTR_ROLE: i64 = 45;
pub const ATTR_ROLE_DESCRIPTION: i64 = 46;
pub const ATTR_VALUE: i64 = 53;
pub const ATTR_TRAITS: i64 = 77;

// UIAccessibilityTraits bits.
pub const BUTTON_TRAIT: u64 = 1 << 0;
pub const LINK_TRAIT: u64 = 1 << 1;
pub const IMAGE_TRAIT: u64 = 1 << 2;
pub const SELECTED_TRAIT: u64 = 1 << 3;
pub const PLAYS_SOUND_TRAIT: u64 = 1 << 4;
pub const KEYBOARD_KEY_TRAIT: u64 = 1 << 5;
pub const STATIC_TEXT_TRAIT: u64 = 1 << 6;
pub const SUMMARY_TRAIT: u64 = 1 << 7;
pub const NOT_ENABLED_TRAIT: u64 = 1 << 8;
pub const UPDATES_FREQUENTLY_TRAIT: u64 = 1 << 9;
pub const SEARCH_FIELD_TRAIT: u64 = 1 << 10;
pub const STARTS_MEDIA_TRAIT: u64 = 1 << 11;
pub const ADJUSTABLE_TRAIT: u64 = 1 << 12;
pub const DIRECT_INTERACTION_TRAIT: u64 = 1 << 13;
pub const CAUSES_PAGE_TURN_TRAIT: u64 = 1 << 14;
pub const TAB_BAR_TRAIT: u64 = 1 << 15;
pub const HEADER_TRAIT: u64 = 1 << 16;
pub const TEXT_ENTRY_TRAIT: u64 = 1 << 18;
pub const IS_EDITING_TRAIT: u64 = 1 << 21;
pub const SECURE_TEXT_TRAIT: u64 = 1 << 24;
pub const BACK_BUTTON_TRAIT: u64 = 1 << 27;
pub const TAB_BUTTON_TRAIT: u64 = 1 << 28;
pub const TOGGLE_TRAIT: u64 = 1 << 53;

const TRAIT_NAMES: &[(u64, &str)] = &[
    (BUTTON_TRAIT, "button"),
    (LINK_TRAIT, "link"),
    (IMAGE_TRAIT, "image"),
    (SELECTED_TRAIT, "selected"),
    (PLAYS_SOUND_TRAIT, "plays_sound"),
    (KEYBOARD_KEY_TRAIT, "keyboard_key"),
    (STATIC_TEXT_TRAIT, "static_text"),
    (SUMMARY_TRAIT, "summary"),
    (NOT_ENABLED_TRAIT, "not_enabled"),
    (UPDATES_FREQUENTLY_TRAIT, "updates_frequently"),
    (SEARCH_FIELD_TRAIT, "search_field"),
    (STARTS_MEDIA_TRAIT, "starts_media"),
    (ADJUSTABLE_TRAIT, "adjustable"),
    (DIRECT_INTERACTION_TRAIT, "direct_interaction"),
    (CAUSES_PAGE_TURN_TRAIT, "causes_page_turn"),
    (TAB_BAR_TRAIT, "tab_bar"),
    (HEADER_TRAIT, "header"),
    (TEXT_ENTRY_TRAIT, "text_entry"),
    (IS_EDITING_TRAIT, "editing"),
    (SECURE_TEXT_TRAIT, "secure_text"),
    (BACK_BUTTON_TRAIT, "back_button"),
    (TAB_BUTTON_TRAIT, "tab_button"),
    (TOGGLE_TRAIT, "toggle"),
];

pub const REQUEST_GLOBAL: i64 = 2;
pub const REQUEST_SINGLE: i64 = 3;
pub const REQUEST_APPLICATION: i64 = 4;
pub const REQUEST_BATCH: i64 = 5;
/// Native AX `Action` request type (`AXPTranslatorRequest.requestType = 7`).
pub const REQUEST_ACTION: i64 = 7;
/// Native AX `SetAttribute` request type (`AXPTranslatorRequest.requestType = 8`).
pub const REQUEST_SET_ATTRIBUTE: i64 = 8;

/// Standard iOS Accessibility actions supported by `AXPTranslatorRequest` (`requestType = 7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxAction {
    Activate,
    Increment,
    Decrement,
    ScrollToVisible,
    ShowMenu,
    MagicTap,
    Custom(i64),
}

impl AxAction {
    pub const fn action_type_code(self) -> i64 {
        match self {
            Self::Activate => 1,
            Self::Increment => 2,
            Self::Decrement => 3,
            Self::ScrollToVisible => 4,
            Self::ShowMenu => 5,
            Self::MagicTap => 6,
            Self::Custom(code) => code,
        }
    }
}

/// Known UIAccessibilityTrait names set in `bits`, in bit order.
pub fn trait_names(bits: u64) -> Vec<String> {
    TRAIT_NAMES
        .iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|(_, name)| (*name).to_string())
        .collect()
}

/// Canonical role name for an accessibility element.
pub fn role_name(
    role: Option<i64>,
    bits: u64,
    is_application: bool,
    has_text: bool,
) -> &'static str {
    if is_application || role == Some(1) {
        return "application";
    }
    if bits & SECURE_TEXT_TRAIT != 0 {
        return "secure_text_field";
    }
    if bits & SEARCH_FIELD_TRAIT != 0 {
        return "search_field";
    }
    if bits & TEXT_ENTRY_TRAIT != 0 {
        return "text_field";
    }
    if bits & TOGGLE_TRAIT != 0 || role == Some(3) {
        return "switch";
    }
    if bits & KEYBOARD_KEY_TRAIT != 0 {
        return "key";
    }
    if bits & TAB_BUTTON_TRAIT != 0 {
        return "tab";
    }
    if bits & ADJUSTABLE_TRAIT != 0 {
        return "adjustable";
    }
    if bits & LINK_TRAIT != 0 {
        return "link";
    }
    if bits & BUTTON_TRAIT != 0 || role == Some(2) {
        return "button";
    }
    if bits & HEADER_TRAIT != 0 {
        return "header";
    }
    if bits & IMAGE_TRAIT != 0 {
        return "image";
    }
    if bits & STATIC_TEXT_TRAIT != 0 {
        return "text";
    }
    if bits & TAB_BAR_TRAIT != 0 {
        return "tab_bar";
    }
    if has_text { "text" } else { "other" }
}

/// Kind of accessibility tree dump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DumpKind {
    Initial,
    Additional,
    Other,
}

/// Element key `(pid, object_id)` assigned by iOS's accessibility translator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ObjKey {
    pub pid: i64,
    pub object_id: u64,
}

impl ObjKey {
    pub fn from_ka(value: &KaValue) -> Option<Self> {
        let KaValue::Object(obj) = value else {
            return None;
        };
        if obj.class_name != "AXPTranslationObject" {
            return None;
        }
        let pid = obj.get("pid").and_then(KaValue::as_i64)?;
        let object_id = obj.get("objectID").and_then(KaValue::as_u64)?;
        Some(Self { pid, object_id })
    }
}

/// Raw attributes for one element inside a dump.
#[derive(Debug, Clone, Default)]
pub struct RawElement {
    pub is_application: bool,
    pub attrs: BTreeMap<i64, KaValue>,
    pub singles: BTreeMap<i64, KaValue>,
}

impl RawElement {
    /// Returns the raw `ATTR_IS_ELEMENT` (`26`) flag if present in this element's attributes.
    pub fn is_accessibility_element(&self) -> Option<bool> {
        self.attrs.get(&ATTR_IS_ELEMENT).and_then(KaValue::as_bool)
    }
}

/// One parsed accessibility tree dump preserving first-appearance element order.
#[derive(Debug, Clone)]
pub struct Dump {
    pub kind: DumpKind,
    pub dump_type: String,
    pub applications: Vec<ObjKey>,
    pub order: Vec<ObjKey>,
    pub elements: BTreeMap<ObjKey, RawElement>,
}

impl Dump {
    pub fn new(kind: DumpKind, dump_type: String) -> Self {
        Self {
            kind,
            dump_type,
            applications: Vec::new(),
            order: Vec::new(),
            elements: BTreeMap::new(),
        }
    }

    pub fn touch(&mut self, key: ObjKey) -> &mut RawElement {
        if !self.elements.contains_key(&key) {
            self.order.push(key);
            self.elements.insert(key, RawElement::default());
        }
        self.elements.get_mut(&key).unwrap()
    }

    /// Merge missing attributes from an `Additional` dump into this dump.
    pub fn absorb(&mut self, other: &Dump) {
        for (key, more) in &other.elements {
            let Some(raw) = self.elements.get_mut(key) else {
                continue;
            };
            for (n, v) in &more.attrs {
                raw.attrs.entry(*n).or_insert_with(|| v.clone());
            }
            for (n, v) in &more.singles {
                raw.singles.entry(*n).or_insert_with(|| v.clone());
            }
        }
    }

    /// True when `other` describes the exact same set of element keys.
    pub fn same_elements(&self, other: &Dump) -> bool {
        self.elements.len() == other.elements.len()
            && self.elements.keys().all(|k| other.elements.contains_key(k))
    }

    /// True when at least one element already carries a non-empty `ATTR_IDENTIFIER` (`25`),
    /// allowing `read_dump` to skip waiting for a redundant `Additional` second pass.
    pub fn has_identifiers(&self) -> bool {
        self.elements
            .values()
            .any(|raw| trimmed_text(raw.attrs.get(&ATTR_IDENTIFIER)).is_some())
    }

    pub fn from_response(result: &KaValue) -> ProtocolResult<Self> {
        let entries = result
            .get("treeDump")
            .and_then(KaValue::as_array)
            .ok_or_else(|| ProtocolError::AxParse("payload has no treeDump".to_string()))?;
        let dump_type = result
            .get("treeDumpType")
            .and_then(KaValue::as_str)
            .unwrap_or("")
            .to_string();
        let kind = match dump_type.as_str() {
            "AXPTreeDumpTypeInitialDump" => DumpKind::Initial,
            "AXPTreeDumpTypeAdditionalData" => DumpKind::Additional,
            _ => DumpKind::Other,
        };
        let mut dump = Dump::new(kind, dump_type);
        for entry in entries {
            let request = entry.get("associatedRequestType").and_then(KaValue::as_i64);
            let attribute = entry
                .get("attribute")
                .and_then(KaValue::as_i64)
                .unwrap_or(0);
            let data = entry.get("resultData");
            let subject = entry
                .get("associatedTranslationObject")
                .and_then(ObjKey::from_ka);

            match request {
                Some(REQUEST_APPLICATION) => {
                    if let Some(key) = data.and_then(ObjKey::from_ka) {
                        dump.touch(key).is_application = true;
                        if !dump.applications.contains(&key) {
                            dump.applications.push(key);
                        }
                    }
                }
                Some(REQUEST_BATCH) => {
                    if let (Some(subj), Some(KaValue::Dict(pairs))) = (subject, data) {
                        let raw = dump.touch(subj);
                        for (k, v) in pairs {
                            if let Some(n) = k.as_i64() {
                                raw.attrs.insert(n, v.clone());
                            }
                        }
                    }
                }
                Some(REQUEST_SINGLE) => {
                    if let (Some(subj), Some(val)) = (subject, data) {
                        dump.touch(subj).singles.insert(attribute, val.clone());
                    }
                }
                _ => {}
            }
        }
        Ok(dump)
    }
}

/// Answer to a single-attribute `processDataFromHost:` request.
#[derive(Debug, Clone)]
pub struct AxAnswer {
    pub key: Option<ObjKey>,
    pub attribute: i64,
    pub value: KaValue,
}

/// Decoded payload from `processDataFromRemoteDevice:`.
#[derive(Debug, Clone)]
pub enum AxPayload {
    Dump(Dump),
    Answer(AxAnswer),
    Notification(i64),
}

fn unwrap_layers(data: &[u8]) -> ProtocolResult<KaValue> {
    let mut current = ax_archive::decode(data)?;
    for _ in 0..4 {
        if let KaValue::Data(bytes) = &current {
            if ax_archive::looks_like_archive(bytes) {
                current = ax_archive::decode(bytes)?;
                continue;
            }
        }
        return Ok(current);
    }
    Err(ProtocolError::AxParse(
        "too many nested archive layers".to_string(),
    ))
}

/// Parse one `processDataFromRemoteDevice:` payload buffer.
pub fn parse_payload(data: &[u8]) -> ProtocolResult<AxPayload> {
    let root = unwrap_layers(data)?;
    if !root.has("resultData") {
        return Err(ProtocolError::AxParse(
            "payload is not a translator response".to_string(),
        ));
    }
    let result = root.get("resultData").unwrap();
    if !result.has("treeDump") {
        let notif = root
            .get("notification")
            .and_then(KaValue::as_i64)
            .unwrap_or(0);
        if notif != 0 {
            return Ok(AxPayload::Notification(notif));
        }
        return Ok(AxPayload::Answer(AxAnswer {
            key: root
                .get("associatedTranslationObject")
                .and_then(ObjKey::from_ka),
            attribute: root.get("attribute").and_then(KaValue::as_i64).unwrap_or(0),
            value: result.clone(),
        }));
    }
    Ok(AxPayload::Dump(Dump::from_response(result)?))
}

/// Parse a payload that must be a tree dump.
pub fn parse_dump(data: &[u8]) -> ProtocolResult<Dump> {
    match parse_payload(data)? {
        AxPayload::Dump(d) => Ok(d),
        AxPayload::Notification(code) => Err(ProtocolError::AxParse(format!(
            "payload is notification {code}, not a tree dump"
        ))),
        AxPayload::Answer(_) => Err(ProtocolError::AxParse(
            "payload is a translator answer, not a tree dump".to_string(),
        )),
    }
}

/// Logical-point frame `{x, y, w, h}`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AxRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn parse_numbers(s: &str) -> Option<Vec<f64>> {
    let replaced = s.replace(['{', '}', ','], " ");
    let mut nums = Vec::new();
    for part in replaced.split_whitespace() {
        let v: f64 = part.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        nums.push(v);
    }
    Some(nums)
}

impl AxRect {
    /// Parse `NSStringFromCGRect` `"{{x, y}, {w, h}}"` rounded to 0.1 point.
    pub fn parse(s: &str) -> Option<Self> {
        let nums = parse_numbers(s)?;
        if nums.len() != 4 {
            return None;
        }
        Some(Self {
            x: round1(nums[0]),
            y: round1(nums[1]),
            w: round1(nums[2]),
            h: round1(nums[3]),
        })
    }

    pub fn center(&self) -> (f64, f64) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }

    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x && x <= self.x + self.w && y >= self.y && y <= self.y + self.h
    }

    pub fn area(&self) -> f64 {
        self.w.max(0.0) * self.h.max(0.0)
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.w).min(other.x + other.w);
        let y2 = (self.y + self.h).min(other.y + other.h);
        if x2 > x1 && y2 > y1 {
            Some(Self {
                x: x1,
                y: y1,
                w: x2 - x1,
                h: y2 - y1,
            })
        } else {
            None
        }
    }
}

/// Parse an `NSStringFromCGPoint` string `"{x, y}"`.
pub fn parse_point_string(s: &str) -> Option<(f64, f64)> {
    let nums = parse_numbers(s)?;
    if nums.len() != 2 {
        return None;
    }
    Some((nums[0], nums[1]))
}

/// Stable 8-hex-digit element handle matching `ax_tree.py::element_handle`.
pub fn element_handle(key: ObjKey) -> String {
    let oid = key.object_id;
    let h = (oid ^ (oid >> 32) ^ ((key.pid as u64).wrapping_shl(17)))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!("{:08x}", h >> 32)
}

fn serde_default_true() -> bool {
    true
}

fn serde_is_true(v: &bool) -> bool {
    *v
}

fn serde_is_false(v: &bool) -> bool {
    !*v
}

/// One accessibility element in a built screen reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxElement {
    pub id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<AxRect>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub traits: Vec<String>,
    #[serde(default = "serde_default_true", skip_serializing_if = "serde_is_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub selected: bool,
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub focused: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default)]
    pub depth: usize,
    #[serde(default)]
    pub pid: i64,
    /// Owning application PID propagated from the enclosing `application` ancestor across
    /// frameless/offscreen containers so out-of-process `WKWebView` (`WebContent`) elements
    /// stay associated with the foreground app under `app_only` filtering.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub app_pid: Option<i64>,
    #[serde(default = "serde_default_true", skip_serializing_if = "serde_is_true")]
    pub on_screen: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<Map<String, JsonValue>>,
    #[serde(skip)]
    pub key: Option<ObjKey>,
}

impl AxElement {
    /// Owning application PID (`app_pid` propagated from enclosing application root, falling back
    /// to `pid` for orphan elements).
    pub const fn owner_pid(&self) -> i64 {
        match self.app_pid {
            Some(pid) => pid,
            None => self.pid,
        }
    }

    /// Reads `ATTR_IS_ELEMENT` (`26`) from `self.raw` when raw attributes were captured.
    pub fn is_accessibility_element(&self) -> Option<bool> {
        let val = self.raw.as_ref()?.get("26")?;
        val.as_bool()
            .or_else(|| val.as_i64().map(|n| n != 0))
            .or_else(|| val.as_u64().map(|n| n != 0))
    }
}

/// Application root element in an accessibility reading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxAppInfo {
    pub name: Option<String>,
    pub pid: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
}

/// Complete accessibility screen reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxScreen {
    pub width: f64,
    pub height: f64,
    pub apps: Vec<AxAppInfo>,
    pub elements: Vec<AxElement>,
    pub element_count: usize,
}

pub type ElementSignature = (
    String,
    Option<String>,
    Option<String>,
    Option<(i64, i64, i64, i64)>,
);

impl AxScreen {
    pub fn by_id(&self, id: &str) -> Option<&AxElement> {
        self.elements.iter().find(|e| e.id == id)
    }

    /// Detect and rotate iOS/iPadOS `remoteAXService` child frames emitted in hardware portrait
    /// coordinates (`0..height` × `0..width`) inside a landscape `application` root (`width > height`).
    ///
    /// On iPadOS 27+ in landscape orientation (`1180×820`), `remoteAXService` reports the
    /// `application` root in landscape points while all child `AXFrame`s remain in hardware
    /// portrait points (`x ∈ [0, 820]`, `y ∈ [0, 1180]`). Without rotating child frames into
    /// interface orientation space (`landscape_left` / `landscape_right`), `ax_fast` overlays,
    /// `read`/`find` frames, and AX-resolved taps land 90° rotated (or off-screen).
    ///
    /// Returns `true` if child frames were rotated; strictly a no-op on portrait screens and on
    /// landscape screens whose child frames are already in landscape coordinates.
    pub fn normalize_orientation_frames(&mut self, orientation: &str) -> bool {
        if self.width <= self.height || self.height <= 0.0 || self.elements.is_empty() {
            return false;
        }
        let panel_w = self.height;
        let panel_h = self.width;
        let is_right = orientation.eq_ignore_ascii_case("landscape_right");
        let is_left = orientation.eq_ignore_ascii_case("landscape_left")
            || orientation.is_empty()
            || orientation.eq_ignore_ascii_case("portrait");
        if !is_left && !is_right {
            return false;
        }

        let mut any_exceeds_landscape_h = false;
        let mut any_exceeds_portrait_w = false;
        let mut tall_labeled = 0usize;
        let mut wide_labeled = 0usize;
        for el in &self.elements {
            if el.role == "application" || el.role == "window" {
                continue;
            }
            let Some(f) = el.frame else { continue };
            if f.w <= 0.0 || f.h <= 0.0 {
                continue;
            }
            if f.y >= -32.0 && f.y < panel_h + 32.0 && f.x + f.w > panel_w + 8.0 {
                any_exceeds_portrait_w = true;
            }
            if f.x >= -32.0
                && f.x + f.w <= panel_w + 16.0
                && f.y >= -32.0
                && f.y + f.h <= panel_h + 32.0
            {
                if f.y + f.h > panel_w + 4.0 {
                    any_exceeds_landscape_h = true;
                }
                if f.w.max(f.h) >= 48.0
                    && f.w.min(f.h) >= 12.0
                    && el
                        .label
                        .as_deref()
                        .is_some_and(|l| l.trim().chars().count() >= 4)
                {
                    if f.h >= f.w * 1.6 {
                        tall_labeled += 1;
                    } else if f.w >= f.h * 1.6 {
                        wide_labeled += 1;
                    }
                }
            }
        }
        let sparse_portrait_strips = tall_labeled >= 2 && wide_labeled == 0;
        if any_exceeds_portrait_w || (!any_exceeds_landscape_h && !sparse_portrait_strips) {
            return false;
        }

        let logical_bounds = AxRect {
            x: 0.0,
            y: 0.0,
            w: self.width,
            h: self.height,
        };
        for el in &mut self.elements {
            if el.role == "application" || el.role == "window" {
                continue;
            }
            let Some(f) = el.frame else { continue };
            let rotated = if is_right {
                AxRect {
                    x: panel_h - (f.y + f.h),
                    y: f.x,
                    w: f.h,
                    h: f.w,
                }
            } else {
                // `landscape_left` (matches `inverse_transform_hid_point`: (hx, hy) -> (hy, 1 - hx))
                AxRect {
                    x: f.y,
                    y: panel_w - (f.x + f.w),
                    w: f.h,
                    h: f.w,
                }
            };
            el.frame = Some(rotated);
            el.on_screen = rotated.intersection(&logical_bounds).is_some();
        }
        true
    }

    pub fn element_at(&self, x: f64, y: f64) -> Option<&AxElement> {
        let mut best: Option<&AxElement> = None;
        let mut best_area = f64::INFINITY;
        for el in &self.elements {
            if el.role == "application" {
                continue;
            }
            let Some(f) = el.frame else { continue };
            if !(f.w > 0.0 && f.h > 0.0) {
                continue;
            }
            if !f.contains(x, y) {
                continue;
            }
            let area = f.area();
            if area < best_area {
                best = Some(el);
                best_area = area;
            }
        }
        best
    }

    pub fn signature(&self) -> Vec<ElementSignature> {
        self.elements
            .iter()
            .map(|el| {
                let rounded = el.frame.map(|f| {
                    (
                        f.x.round() as i64,
                        f.y.round() as i64,
                        f.w.round() as i64,
                        f.h.round() as i64,
                    )
                });
                (el.role.clone(), el.label.clone(), el.value.clone(), rounded)
            })
            .collect()
    }

    pub fn summary(&self, max_labels: usize) -> JsonValue {
        let labels: Vec<&str> = self
            .elements
            .iter()
            .filter(|e| e.role != "application")
            .filter_map(|e| e.label.as_deref())
            .take(max_labels)
            .collect();
        let apps: Vec<&str> = self.apps.iter().filter_map(|a| a.name.as_deref()).collect();
        serde_json::json!({
            "apps": apps,
            "element_count": self.elements.len(),
            "labels": labels,
        })
    }
}

pub fn same_screen(a: &AxScreen, b: &AxScreen) -> bool {
    a.signature() == b.signature()
}

fn nfc(s: Option<String>) -> Option<String> {
    s.map(|v| v.nfc().collect())
}

fn value_text(v: Option<&KaValue>) -> Option<String> {
    match v? {
        KaValue::String(s) => Some(s.clone()),
        KaValue::Object(_) => v?.plain_text().map(ToString::to_string),
        KaValue::Int(n) => Some(n.to_string()),
        KaValue::UInt(n) => Some(n.to_string()),
        KaValue::Float(f) => Some(format!("{f}")),
        _ => None,
    }
}

fn trimmed_text(v: Option<&KaValue>) -> Option<String> {
    let s = value_text(v)?;
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

fn frame_of(raw: &RawElement) -> Option<AxRect> {
    let rect_str = raw
        .attrs
        .get(&ATTR_FRAME)
        .and_then(|v| v.get("NS.rectval"))
        .and_then(KaValue::as_str)?;
    AxRect::parse(rect_str)
}

fn children_of(raw: &RawElement, include_offscreen: bool) -> Vec<ObjKey> {
    let pick = |attr: i64| -> Vec<ObjKey> {
        raw.attrs
            .get(&attr)
            .and_then(KaValue::as_array)
            .map(|items| items.iter().filter_map(ObjKey::from_ka).collect())
            .unwrap_or_default()
    };
    let (first, second) = if include_offscreen {
        (ATTR_CHILDREN, ATTR_VISIBLE_CHILDREN)
    } else {
        (ATTR_VISIBLE_CHILDREN, ATTR_CHILDREN)
    };
    let res = pick(first);
    if !res.is_empty() { res } else { pick(second) }
}

fn raw_json(raw: &RawElement) -> Map<String, JsonValue> {
    let mut map = Map::new();
    for (n, v) in &raw.attrs {
        map.insert(n.to_string(), ax_archive::to_json(v));
    }
    for (n, v) in &raw.singles {
        map.insert(format!("single_{n}"), ax_archive::to_json(v));
    }
    map
}

/// Build an ordered `AxScreen` from a parsed `Dump`.
pub fn build_screen(dump: &Dump, include_offscreen: bool, include_raw: bool) -> AxScreen {
    let mut width = 0.0f64;
    let mut height = 0.0f64;
    for key in &dump.applications {
        if let Some(app_raw) = dump.elements.get(key) {
            if let Some(f) = frame_of(app_raw) {
                width = width.max(f.x + f.w);
                height = height.max(f.y + f.h);
            }
        }
    }
    let mut bounds = AxRect {
        x: 0.0,
        y: 0.0,
        w: width,
        h: height,
    };
    let has_bounds = bounds.area() > 0.0;

    // On iPadOS 27+ in landscape (`width > height`, e.g. `1180×820`), `remoteAXService` reports
    // the `application` frame in landscape points while child `AXFrame`s remain in hardware
    // portrait space (`0..height` × `0..width`). Detect that mismatch before `on_screen` clipping
    // so elements in the right third of the landscape screen (`y ∈ [height, width]`) are not
    // silently dropped.
    if has_bounds && width > height {
        let mut any_exceeds_landscape_h = false;
        let mut any_exceeds_portrait_w = false;
        let mut tall_labeled = 0usize;
        let mut wide_labeled = 0usize;
        for el in dump.elements.values() {
            if el.is_application {
                continue;
            }
            let Some(f) = frame_of(el) else { continue };
            if f.w <= 0.0 || f.h <= 0.0 {
                continue;
            }
            if f.y >= -32.0 && f.y < width + 32.0 && f.x + f.w > height + 8.0 {
                any_exceeds_portrait_w = true;
            }
            if f.x >= -32.0
                && f.x + f.w <= height + 16.0
                && f.y >= -32.0
                && f.y + f.h <= width + 32.0
            {
                if f.y + f.h > height + 4.0 {
                    any_exceeds_landscape_h = true;
                }
                let lbl = trimmed_text(el.attrs.get(&ATTR_LABEL))
                    .or_else(|| trimmed_text(el.attrs.get(&ATTR_LABEL_PLAIN)));
                if f.w.max(f.h) >= 48.0
                    && f.w.min(f.h) >= 12.0
                    && lbl.as_deref().is_some_and(|l| l.chars().count() >= 4)
                {
                    if f.h >= f.w * 1.6 {
                        tall_labeled += 1;
                    } else if f.w >= f.h * 1.6 {
                        wide_labeled += 1;
                    }
                }
            }
        }
        let sparse_portrait_strips = tall_labeled >= 2 && wide_labeled == 0;
        if !any_exceeds_portrait_w && (any_exceeds_landscape_h || sparse_portrait_strips) {
            bounds = AxRect {
                x: 0.0,
                y: 0.0,
                w: height,
                h: width,
            };
        }
    }

    let mut seen: HashSet<ObjKey> = HashSet::new();
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut stack: Vec<(ObjKey, Option<String>, usize, Option<i64>)> = dump
        .applications
        .iter()
        .rev()
        .copied()
        .map(|k| (k, None, 0, Some(k.pid)))
        .collect();
    let mut orphans_checked = false;

    let mut apps = Vec::new();
    let mut elements = Vec::new();

    loop {
        if stack.is_empty() {
            if orphans_checked {
                break;
            }
            orphans_checked = true;
            let orphans: Vec<ObjKey> = dump
                .order
                .iter()
                .copied()
                .filter(|k| !seen.contains(k))
                .collect();
            if orphans.is_empty() {
                break;
            }
            for k in orphans.into_iter().rev() {
                stack.push((k, None, 1, None));
            }
            continue;
        }

        let (key, parent, depth, inherited_app_pid) = stack.pop().unwrap();
        if !seen.insert(key) {
            continue;
        }
        let Some(element) = dump.elements.get(&key) else {
            continue;
        };
        let cur_app_pid = if element.is_application {
            Some(key.pid)
        } else {
            inherited_app_pid
        };

        let bits = element
            .attrs
            .get(&ATTR_TRAITS)
            .and_then(KaValue::as_u64)
            .unwrap_or(0);
        let role_num = element.attrs.get(&ATTR_ROLE).and_then(KaValue::as_i64);
        let frame = frame_of(element);

        let mut handle = element_handle(key);
        while used_ids.contains(&handle) {
            handle.push('x');
        }
        used_ids.insert(handle.clone());

        for child in children_of(element, include_offscreen).into_iter().rev() {
            stack.push((child, Some(handle.clone()), depth + 1, cur_app_pid));
        }

        let label = nfc(trimmed_text(element.attrs.get(&ATTR_LABEL))
            .or_else(|| trimmed_text(element.attrs.get(&ATTR_LABEL_PLAIN))));
        if element.is_application {
            apps.push(AxAppInfo {
                name: label.clone(),
                pid: key.pid,
                bundle_id: None,
            });
        }

        let on_screen = match frame {
            Some(f) => {
                if has_bounds {
                    f.intersection(&bounds).is_some()
                } else {
                    f.area() > 0.0
                }
            }
            None => element.is_application,
        };
        if !on_screen && !include_offscreen && !element.is_application {
            continue;
        }

        let value = nfc(value_text(element.attrs.get(&ATTR_VALUE)));
        let has_text = label.is_some()
            || value
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);

        elements.push(AxElement {
            id: handle,
            role: role_name(role_num, bits, element.is_application, has_text).to_string(),
            label,
            value,
            identifier: nfc(trimmed_text(element.attrs.get(&ATTR_IDENTIFIER))),
            hint: nfc(trimmed_text(element.attrs.get(&ATTR_HINT))),
            frame,
            traits: trait_names(bits),
            enabled: (bits & NOT_ENABLED_TRAIT) == 0,
            selected: (bits & SELECTED_TRAIT) != 0,
            focused: (bits & IS_EDITING_TRAIT) != 0,
            parent,
            depth,
            pid: key.pid,
            app_pid: cur_app_pid,
            on_screen,
            raw: if include_raw {
                Some(raw_json(element))
            } else {
                None
            },
            key: Some(key),
        });
    }

    let element_count = elements.len();
    AxScreen {
        width,
        height,
        apps,
        elements,
        element_count,
    }
}

fn class_entry(name: &str, chain: &[&str]) -> plist::Value {
    let mut dict = plist::Dictionary::new();
    dict.insert("$classname".into(), plist::Value::String(name.into()));
    dict.insert(
        "$classes".into(),
        plist::Value::Array(
            chain
                .iter()
                .map(|c| plist::Value::String((*c).into()))
                .collect(),
        ),
    );
    plist::Value::Dictionary(dict)
}

fn encode_keyed_archive(objects: Vec<plist::Value>) -> ProtocolResult<Vec<u8>> {
    let mut top = plist::Dictionary::new();
    top.insert("root".into(), plist::Value::Uid(plist::Uid::new(1)));

    let mut archive = plist::Dictionary::new();
    archive.insert("$version".into(), plist::Value::Integer(100_000.into()));
    archive.insert(
        "$archiver".into(),
        plist::Value::String("NSKeyedArchiver".into()),
    );
    archive.insert("$top".into(), plist::Value::Dictionary(top));
    archive.insert("$objects".into(), plist::Value::Array(objects));

    let mut buf = Vec::new();
    plist::to_writer_binary(&mut buf, &plist::Value::Dictionary(archive))?;
    Ok(buf)
}

/// Build the `AXPTranslatorRequest` binary payload for `processDataFromHost:`
/// asking the phone for a single attribute of one element.
pub fn attribute_request(key: ObjKey, attribute: i64) -> ProtocolResult<Vec<u8>> {
    let mut request = plist::Dictionary::new();
    request.insert("requestType".into(), plist::Value::Integer(2.into()));
    request.insert(
        "attributeType".into(),
        plist::Value::Integer(attribute.into()),
    );
    request.insert("actionType".into(), plist::Value::Integer(0.into()));
    request.insert("clientType".into(), plist::Value::Integer(0.into()));
    request.insert("translation".into(), plist::Value::Uid(plist::Uid::new(2)));
    request.insert("parameters".into(), plist::Value::Uid(plist::Uid::new(0)));
    request.insert("$class".into(), plist::Value::Uid(plist::Uid::new(5)));

    let mut translation = plist::Dictionary::new();
    translation.insert("pid".into(), plist::Value::Integer(key.pid.into()));
    translation.insert("objectID".into(), plist::Value::Uid(plist::Uid::new(3)));
    translation.insert("isApplicationElement".into(), plist::Value::Boolean(false));
    translation.insert("didPopuldateAppInfo".into(), plist::Value::Boolean(true));
    translation.insert(
        "rawElementData".into(),
        plist::Value::Uid(plist::Uid::new(0)),
    );
    translation.insert(
        "bridgeDelegateToken".into(),
        plist::Value::Uid(plist::Uid::new(0)),
    );
    translation.insert("$class".into(), plist::Value::Uid(plist::Uid::new(4)));

    let inner = encode_keyed_archive(vec![
        plist::Value::String("$null".into()),
        plist::Value::Dictionary(request),
        plist::Value::Dictionary(translation),
        plist::Value::Integer(key.object_id.into()),
        class_entry(
            "AXPTranslationObject",
            &["AXPTranslationObject", "NSObject"],
        ),
        class_entry(
            "AXPTranslatorRequest",
            &["AXPTranslatorRequest", "NSObject"],
        ),
    ])?;

    let mut wrapper = plist::Dictionary::new();
    wrapper.insert("NS.data".into(), plist::Value::Data(inner));
    wrapper.insert("$class".into(), plist::Value::Uid(plist::Uid::new(2)));

    encode_keyed_archive(vec![
        plist::Value::String("$null".into()),
        plist::Value::Dictionary(wrapper),
        class_entry("NSMutableData", &["NSMutableData", "NSData", "NSObject"]),
    ])
}

/// Build an `AXPTranslatorRequest` binary payload with `requestType = 7` (`Action`)
/// to invoke a native accessibility action on one element (`processDataFromHost:`).
pub fn action_request(
    key: ObjKey,
    action: AxAction,
    parameters: Option<plist::Value>,
) -> ProtocolResult<Vec<u8>> {
    build_translator_request(
        key,
        REQUEST_ACTION,
        0,
        action.action_type_code(),
        parameters,
    )
}

/// Build an `AXPTranslatorRequest` binary payload with `requestType = 8` (`SetAttribute`)
/// to mutate an accessibility attribute (e.g. `ATTR_VALUE`) directly on one element.
pub fn set_attribute_request(
    key: ObjKey,
    attribute: i64,
    value: plist::Value,
) -> ProtocolResult<Vec<u8>> {
    let mut params = plist::Dictionary::new();
    params.insert("value".into(), value);
    build_translator_request(
        key,
        REQUEST_SET_ATTRIBUTE,
        attribute,
        0,
        Some(plist::Value::Dictionary(params)),
    )
}

fn build_translator_request(
    key: ObjKey,
    request_type: i64,
    attribute_type: i64,
    action_type: i64,
    parameters: Option<plist::Value>,
) -> ProtocolResult<Vec<u8>> {
    let mut objects = vec![plist::Value::String("$null".into())];
    // Indices:
    // 1 = request, 2 = translation, 3 = object_id, 4 = AXPTranslationObject class,
    // 5 = AXPTranslatorRequest class, 6.. = NSKeyedArchiver-encoded parameters (if any).
    let mut request = plist::Dictionary::new();
    request.insert(
        "requestType".into(),
        plist::Value::Integer(request_type.into()),
    );
    request.insert(
        "attributeType".into(),
        plist::Value::Integer(attribute_type.into()),
    );
    request.insert(
        "actionType".into(),
        plist::Value::Integer(action_type.into()),
    );
    request.insert("clientType".into(), plist::Value::Integer(0.into()));
    request.insert("translation".into(), plist::Value::Uid(plist::Uid::new(2)));
    request.insert("parameters".into(), plist::Value::Uid(plist::Uid::new(0)));
    request.insert("$class".into(), plist::Value::Uid(plist::Uid::new(5)));

    let mut translation = plist::Dictionary::new();
    translation.insert("pid".into(), plist::Value::Integer(key.pid.into()));
    translation.insert("objectID".into(), plist::Value::Uid(plist::Uid::new(3)));
    translation.insert("isApplicationElement".into(), plist::Value::Boolean(false));
    translation.insert("didPopuldateAppInfo".into(), plist::Value::Boolean(true));
    translation.insert(
        "rawElementData".into(),
        plist::Value::Uid(plist::Uid::new(0)),
    );
    translation.insert(
        "bridgeDelegateToken".into(),
        plist::Value::Uid(plist::Uid::new(0)),
    );
    translation.insert("$class".into(), plist::Value::Uid(plist::Uid::new(4)));

    objects.push(plist::Value::Dictionary(request));
    objects.push(plist::Value::Dictionary(translation));
    objects.push(plist::Value::Integer(key.object_id.into()));
    objects.push(class_entry(
        "AXPTranslationObject",
        &["AXPTranslationObject", "NSObject"],
    ));
    objects.push(class_entry(
        "AXPTranslatorRequest",
        &["AXPTranslatorRequest", "NSObject"],
    ));
    if let Some(p) = parameters {
        let params_uid = archive_plist_value(&mut objects, p);
        if let Some(plist::Value::Dictionary(req)) = objects.get_mut(1) {
            req.insert(
                "parameters".into(),
                plist::Value::Uid(plist::Uid::new(params_uid)),
            );
        }
    }

    let inner = encode_keyed_archive(objects)?;

    let mut wrapper = plist::Dictionary::new();
    wrapper.insert("NS.data".into(), plist::Value::Data(inner));
    wrapper.insert("$class".into(), plist::Value::Uid(plist::Uid::new(2)));

    encode_keyed_archive(vec![
        plist::Value::String("$null".into()),
        plist::Value::Dictionary(wrapper),
        class_entry("NSMutableData", &["NSMutableData", "NSData", "NSObject"]),
    ])
}

/// Recursively encodes a `plist::Value` into an `NSKeyedArchiver` `$objects`
/// table, wrapping dictionaries as `NSDictionary` (`$class`, `NS.keys`,
/// `NS.objects`) and arrays as `NSArray` (`$class`, `NS.objects`) so iOS
/// `NSKeyedUnarchiver` accepts them.
fn archive_plist_value(objects: &mut Vec<plist::Value>, val: plist::Value) -> u64 {
    match val {
        plist::Value::Dictionary(dict) => {
            let mut key_uids = Vec::with_capacity(dict.len());
            let mut val_uids = Vec::with_capacity(dict.len());
            for (k, v) in dict {
                let k_uid = objects.len() as u64;
                objects.push(plist::Value::String(k));
                key_uids.push(plist::Value::Uid(plist::Uid::new(k_uid)));

                let v_uid = archive_plist_value(objects, v);
                val_uids.push(plist::Value::Uid(plist::Uid::new(v_uid)));
            }
            let cls_uid =
                intern_class_entry(objects, "NSDictionary", &["NSDictionary", "NSObject"]);
            let mut archived = plist::Dictionary::new();
            archived.insert("$class".into(), plist::Value::Uid(plist::Uid::new(cls_uid)));
            archived.insert("NS.keys".into(), plist::Value::Array(key_uids));
            archived.insert("NS.objects".into(), plist::Value::Array(val_uids));
            let uid = objects.len() as u64;
            objects.push(plist::Value::Dictionary(archived));
            uid
        }
        plist::Value::Array(items) => {
            let mut item_uids = Vec::with_capacity(items.len());
            for item in items {
                let item_uid = archive_plist_value(objects, item);
                item_uids.push(plist::Value::Uid(plist::Uid::new(item_uid)));
            }
            let cls_uid = intern_class_entry(objects, "NSArray", &["NSArray", "NSObject"]);
            let mut archived = plist::Dictionary::new();
            archived.insert("$class".into(), plist::Value::Uid(plist::Uid::new(cls_uid)));
            archived.insert("NS.objects".into(), plist::Value::Array(item_uids));
            let uid = objects.len() as u64;
            objects.push(plist::Value::Dictionary(archived));
            uid
        }
        scalar => {
            let uid = objects.len() as u64;
            objects.push(scalar);
            uid
        }
    }
}

fn intern_class_entry(objects: &mut Vec<plist::Value>, name: &str, chain: &[&str]) -> u64 {
    if let Some(existing) = objects.iter().position(|entry| {
        entry
            .as_dictionary()
            .and_then(|d| d.get("$classname"))
            .and_then(plist::Value::as_string)
            == Some(name)
    }) {
        return existing as u64;
    }
    let uid = objects.len() as u64;
    objects.push(class_entry(name, chain));
    uid
}

type InFlightFragments = (u16, Vec<Option<Vec<u8>>>);

/// Reassembles multi-chunk / fragmented DTX `remoteAXService` payloads keyed by DTX message ID.
#[derive(Debug, Default)]
pub struct MultiChunkAxAssembler {
    in_flight: BTreeMap<u32, InFlightFragments>,
}

impl MultiChunkAxAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one fragment (`fragment_id` in `0..fragment_count`).
    ///
    /// Returns `Some(complete_bytes)` once all fragments for `message_id` have arrived.
    pub fn push_fragment(
        &mut self,
        message_id: u32,
        fragment_id: u16,
        fragment_count: u16,
        payload: Vec<u8>,
    ) -> Option<Vec<u8>> {
        if fragment_count <= 1 {
            return Some(payload);
        }
        let idx = fragment_id as usize;
        let total = fragment_count as usize;
        if idx >= total {
            return None;
        }
        let entry = self
            .in_flight
            .entry(message_id)
            .or_insert_with(|| (fragment_count, vec![None; total]));
        if entry.0 != fragment_count || entry.1.len() != total {
            *entry = (fragment_count, vec![None; total]);
        }
        entry.1[idx] = Some(payload);
        if entry.1.iter().all(Option::is_some) {
            let (_, parts) = self.in_flight.remove(&message_id)?;
            let total_len: usize = parts.iter().flatten().map(Vec::len).sum();
            let mut assembled = Vec::with_capacity(total_len);
            for part in parts.into_iter().flatten() {
                assembled.extend_from_slice(&part);
            }
            Some(assembled)
        } else {
            None
        }
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn clear(&mut self) {
        self.in_flight.clear();
    }
}

/// Row-anchored, scroll-surviving accessibility element reference (`#8b`).
///
/// Survives table/list scroll shifts even when `ObjKey`, element handles (`id`),
/// array indices, and vertical `AxRect` coordinates all change, by anchoring on
/// `(role, identifier, label)` plus a hash of the element's same-row sibling context.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RowAnchorRef {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub sibling_context_hash: String,
}

impl RowAnchorRef {
    /// Capture a scroll-surviving [`RowAnchorRef`] for `element` within `screen`.
    pub fn from_element(screen: &AxScreen, element: &AxElement) -> Self {
        Self {
            role: element.role.clone(),
            identifier: element.identifier.clone(),
            label: element.label.clone(),
            sibling_context_hash: compute_sibling_context_hash(screen, element),
        }
    }
}

/// Compute a stable 16-hex-char SHA-256 fingerprint of an element's sibling context
/// (siblings sharing the same `parent` and `depth`, excluding the element itself).
pub fn compute_sibling_context_hash(screen: &AxScreen, element: &AxElement) -> String {
    let mut hasher = Sha256::new();
    let mut sibling_count = 0usize;

    if let Some(parent_id) = element.parent.as_deref() {
        for sib in &screen.elements {
            if sib.id == element.id || sib.depth != element.depth {
                continue;
            }
            if sib.parent.as_deref() != Some(parent_id) {
                continue;
            }
            sibling_count += 1;
            hasher.update(sib.role.as_bytes());
            hasher.update([0x1f]);
            if let Some(id) = sib.identifier.as_deref() {
                hasher.update(id.as_bytes());
            }
            hasher.update([0x1f]);
            if let Some(label) = sib.label.as_deref() {
                hasher.update(label.as_bytes());
            }
            hasher.update([0x1e]);
        }
    }

    if sibling_count == 0 {
        hasher.update(b"no-siblings:");
        hasher.update(element.role.as_bytes());
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Resolve a [`RowAnchorRef`] against a freshly captured [`AxScreen`], matching stably
/// across scroll shifts and tree re-indexing.
///
/// Matching priority:
/// 1. Exact `role` + `identifier` + `label` + `sibling_context_hash`
/// 2. Exact `role` + non-empty `identifier` + `sibling_context_hash` (e.g. dynamic label text)
/// 3. Exact `role` + non-empty `label` + `sibling_context_hash` (disambiguates identical controls
///    across rows using sibling labels)
/// 4. Exact `role` + non-empty `identifier` + `label` when sibling context changed slightly
pub fn resolve_row_anchor<'a>(
    screen: &'a AxScreen,
    anchor: &RowAnchorRef,
) -> Option<&'a AxElement> {
    let mut best: Option<(u32, &'a AxElement)> = None;

    for el in &screen.elements {
        if el.role != anchor.role {
            continue;
        }

        let id_match = match (&anchor.identifier, &el.identifier) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        let label_match = match (&anchor.label, &el.label) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        let sib_hash = compute_sibling_context_hash(screen, el);
        let sib_match = sib_hash == anchor.sibling_context_hash;

        let score = if id_match && label_match && sib_match {
            400
        } else if anchor.identifier.is_some() && id_match && sib_match {
            300
        } else if anchor.label.is_some() && label_match && sib_match {
            250
        } else if anchor.identifier.is_some() && id_match && label_match {
            200
        } else if anchor.identifier.is_some() && id_match {
            150
        } else {
            continue;
        };

        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, el));
        }
    }

    best.map(|(_, el)| el)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tests/fixtures")
    }

    #[test]
    fn parses_calculator_initial_and_additional_fixtures() {
        let dir = fixtures_dir().join("iphone_cli");
        let init_bytes = std::fs::read(dir.join("calculator-initial.bin")).unwrap();
        let add_bytes = std::fs::read(dir.join("calculator-additional.bin")).unwrap();

        let mut init = parse_dump(&init_bytes).unwrap();
        let add = parse_dump(&add_bytes).unwrap();
        assert_eq!(init.kind, DumpKind::Initial);
        assert_eq!(add.kind, DumpKind::Additional);
        assert!(init.same_elements(&add));

        let screen_initial = build_screen(&init, false, false);
        assert!(screen_initial.width > 0.0 && screen_initial.height > 0.0);
        assert!(screen_initial.element_count > 15);
        assert!(
            screen_initial
                .elements
                .iter()
                .any(|e| e.role == "key" || e.role == "button")
        );

        init.absorb(&add);
        let screen_full = build_screen(&init, false, false);
        let ids_count = screen_full
            .elements
            .iter()
            .filter(|e| e.identifier.is_some())
            .count();
        assert!(
            ids_count > 0,
            "additional pass should populate accessibilityIdentifiers"
        );
        assert!(same_screen(&screen_initial, &screen_full));
    }

    #[test]
    fn parses_iphone16pro_lockscreen_fixtures() {
        let dir = fixtures_dir().join("ax");
        let init_bytes = std::fs::read(dir.join("iphone16pro-lockscreen-initial.bin")).unwrap();
        let add_bytes = std::fs::read(dir.join("iphone16pro-lockscreen-additional.bin")).unwrap();

        let mut init = parse_dump(&init_bytes).unwrap();
        let add = parse_dump(&add_bytes).unwrap();
        assert_eq!(init.kind, DumpKind::Initial);
        assert_eq!(add.kind, DumpKind::Additional);
        init.absorb(&add);

        let screen = build_screen(&init, false, true);
        assert!(screen.width > 0.0 && screen.height > 0.0);
        assert!(screen.element_count > 0);
        assert!(screen.elements.iter().all(|e| e.raw.is_some()));
    }

    #[test]
    fn builds_and_roundtrips_attribute_request_archive() {
        let key = ObjKey {
            pid: 4242,
            object_id: 0x1234_5678_9ABC_DEF0,
        };
        let bytes = attribute_request(key, ATTR_VALUE).unwrap();
        assert!(ax_archive::looks_like_archive(&bytes));
        let outer = ax_archive::decode(&bytes).unwrap();
        let inner_bytes = outer.as_data().expect("outer NSMutableData");
        let inner = ax_archive::decode(inner_bytes).unwrap();
        assert_eq!(inner.get("requestType").and_then(KaValue::as_i64), Some(2));
        assert_eq!(
            inner.get("attributeType").and_then(KaValue::as_i64),
            Some(ATTR_VALUE)
        );
        let tr = inner.get("translation").unwrap();
        assert_eq!(ObjKey::from_ka(tr), Some(key));
    }

    #[test]
    fn builds_action_and_set_attribute_requests_and_assembles_multi_chunk_payloads() {
        let key = ObjKey {
            pid: 99,
            object_id: 0xABCD,
        };
        let act_bytes = action_request(key, AxAction::Activate, None).unwrap();
        let outer = ax_archive::decode(&act_bytes).unwrap();
        let inner = ax_archive::decode(outer.as_data().unwrap()).unwrap();
        assert_eq!(
            inner.get("requestType").and_then(KaValue::as_i64),
            Some(REQUEST_ACTION)
        );
        assert_eq!(inner.get("actionType").and_then(KaValue::as_i64), Some(1));

        let set_bytes =
            set_attribute_request(key, ATTR_VALUE, plist::Value::String("hello".into())).unwrap();
        let outer2 = ax_archive::decode(&set_bytes).unwrap();
        let inner_raw_bytes = outer2.as_data().unwrap();
        let inner2 = ax_archive::decode(inner_raw_bytes).unwrap();
        assert_eq!(
            inner2.get("requestType").and_then(KaValue::as_i64),
            Some(REQUEST_SET_ATTRIBUTE)
        );
        assert_eq!(
            inner2.get("attributeType").and_then(KaValue::as_i64),
            Some(ATTR_VALUE)
        );
        assert_eq!(
            inner2
                .get("parameters")
                .and_then(|p| p.get("value"))
                .and_then(KaValue::as_str),
            Some("hello")
        );

        // Verify raw NSKeyedArchiver wire layout for `parameters`: must be a proper
        // archived NSDictionary with `$class`, `NS.keys`, and `NS.objects`.
        let raw_plist: plist::Value = plist::from_bytes(inner_raw_bytes).unwrap();
        let objects = raw_plist
            .as_dictionary()
            .and_then(|d| d.get("$objects"))
            .and_then(plist::Value::as_array)
            .unwrap();
        let req_dict = objects[1].as_dictionary().unwrap();
        let params_uid = req_dict
            .get("parameters")
            .and_then(plist::Value::as_uid)
            .unwrap()
            .get() as usize;
        let params_obj = objects[params_uid].as_dictionary().unwrap();
        let cls_uid = params_obj
            .get("$class")
            .and_then(plist::Value::as_uid)
            .expect("parameters must carry $class UID")
            .get() as usize;
        assert_eq!(
            objects[cls_uid]
                .as_dictionary()
                .and_then(|c| c.get("$classname"))
                .and_then(plist::Value::as_string),
            Some("NSDictionary")
        );
        assert_eq!(
            params_obj
                .get("NS.keys")
                .and_then(plist::Value::as_array)
                .map(Vec::len),
            Some(1)
        );
        assert_eq!(
            params_obj
                .get("NS.objects")
                .and_then(plist::Value::as_array)
                .map(Vec::len),
            Some(1)
        );

        let mut asm = MultiChunkAxAssembler::new();
        assert!(asm.push_fragment(42, 1, 3, b"world".to_vec()).is_none());
        assert!(asm.push_fragment(42, 0, 3, b"hello ".to_vec()).is_none());
        assert_eq!(asm.in_flight_count(), 1);
        let full = asm.push_fragment(42, 2, 3, b"!".to_vec()).unwrap();
        assert_eq!(full, b"hello world!");
        assert_eq!(asm.in_flight_count(), 0);
    }

    fn mk_el(
        id: &str,
        role: &str,
        label: Option<&str>,
        identifier: Option<&str>,
        parent: Option<&str>,
        depth: usize,
        y: f64,
    ) -> AxElement {
        AxElement {
            id: id.to_string(),
            role: role.to_string(),
            label: label.map(ToString::to_string),
            value: None,
            identifier: identifier.map(ToString::to_string),
            hint: None,
            frame: Some(AxRect {
                x: 16.0,
                y,
                w: 360.0,
                h: 44.0,
            }),
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: parent.map(ToString::to_string),
            depth,
            pid: 100,
            app_pid: Some(100),
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[test]
    fn propagates_app_pid_across_frameless_ancestors_for_out_of_process_webview() {
        let mut dump = Dump::new(DumpKind::Initial, "AXPTreeDumpTypeInitialDump".into());
        let app_key = ObjKey {
            pid: 500,
            object_id: 1,
        };
        let frameless_container = ObjKey {
            pid: 500,
            object_id: 2,
        };
        let webview_button = ObjKey {
            pid: 999, // Out-of-process WKWebView WebContent PID
            object_id: 3,
        };

        fn ka_obj_key(k: ObjKey) -> KaValue {
            let mut fields = BTreeMap::new();
            fields.insert("pid".into(), KaValue::Int(k.pid));
            fields.insert("objectID".into(), KaValue::UInt(k.object_id));
            KaValue::Object(crate::ax_archive::KaObject {
                class_name: "AXPTranslationObject".into(),
                fields,
            })
        }

        fn ka_rect(s: &str) -> KaValue {
            let mut fields = BTreeMap::new();
            fields.insert("NS.rectval".into(), KaValue::String(s.into()));
            KaValue::Object(crate::ax_archive::KaObject {
                class_name: "NSValue".into(),
                fields,
            })
        }

        dump.applications.push(app_key);
        {
            let app = dump.touch(app_key);
            app.is_application = true;
            app.attrs
                .insert(ATTR_LABEL, KaValue::String("Hometax".into()));
            app.attrs
                .insert(ATTR_FRAME, ka_rect("{{0, 0}, {393, 852}}"));
            app.attrs.insert(
                ATTR_VISIBLE_CHILDREN,
                KaValue::Array(vec![ka_obj_key(frameless_container)]),
            );
        }
        {
            // Frameless container belonging to app pid 500 (omitted from screen when include_offscreen=false)
            let cont = dump.touch(frameless_container);
            cont.attrs.insert(
                ATTR_VISIBLE_CHILDREN,
                KaValue::Array(vec![ka_obj_key(webview_button)]),
            );
        }
        {
            let btn = dump.touch(webview_button);
            btn.attrs
                .insert(ATTR_LABEL, KaValue::String("Login".into()));
            btn.attrs
                .insert(ATTR_FRAME, ka_rect("{{20, 100}, {120, 44}}"));
            btn.attrs.insert(ATTR_TRAITS, KaValue::UInt(BUTTON_TRAIT));
            btn.attrs.insert(ATTR_IS_ELEMENT, KaValue::Bool(true));
        }

        let screen = build_screen(&dump, false, true);
        let login = screen
            .elements
            .iter()
            .find(|e| e.label.as_deref() == Some("Login"))
            .expect("WKWebView button must be present");
        assert_eq!(login.pid, 999);
        assert_eq!(login.app_pid, Some(500));
        assert_eq!(login.owner_pid(), 500);
        assert_eq!(login.is_accessibility_element(), Some(true));
        assert_eq!(
            dump.elements
                .get(&webview_button)
                .unwrap()
                .is_accessibility_element(),
            Some(true)
        );
    }

    #[test]
    fn element_at_ignores_zero_size_frames() {
        let mut zero_el = mk_el("zero", "other", Some("Ghost"), None, None, 1, 100.0);
        zero_el.frame = Some(AxRect {
            x: 50.0,
            y: 120.0,
            w: 0.0,
            h: 0.0,
        });
        let real_el = mk_el("btn", "button", Some("Submit"), None, None, 1, 100.0);
        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![zero_el, real_el],
            element_count: 2,
        };
        let hit = screen
            .element_at(50.0, 120.0)
            .expect("should hit real button, not 0x0 ghost");
        assert_eq!(hit.id, "btn");
    }

    #[test]
    fn row_anchor_survives_scroll_and_disambiguates_identical_row_controls() {
        let before_scroll = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![
                mk_el("row-a", "other", None, None, Some("list"), 1, 100.0),
                mk_el(
                    "lbl-a",
                    "text",
                    Some("Wi-Fi"),
                    None,
                    Some("row-a"),
                    2,
                    100.0,
                ),
                mk_el(
                    "sw-a",
                    "switch",
                    Some("Toggle"),
                    None,
                    Some("row-a"),
                    2,
                    100.0,
                ),
                mk_el("row-b", "other", None, None, Some("list"), 1, 160.0),
                mk_el(
                    "lbl-b",
                    "text",
                    Some("Bluetooth"),
                    None,
                    Some("row-b"),
                    2,
                    160.0,
                ),
                mk_el(
                    "sw-b",
                    "switch",
                    Some("Toggle"),
                    None,
                    Some("row-b"),
                    2,
                    160.0,
                ),
            ],
            element_count: 6,
        };

        let bt_switch = before_scroll.by_id("sw-b").unwrap();
        let anchor = RowAnchorRef::from_element(&before_scroll, bt_switch);

        // After scroll: completely new element IDs, shifted y coordinates, extra rows prepended.
        let after_scroll = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![
                mk_el("new-row-0", "other", None, None, Some("new-list"), 1, 40.0),
                mk_el(
                    "new-lbl-0",
                    "text",
                    Some("Airplane Mode"),
                    None,
                    Some("new-row-0"),
                    2,
                    40.0,
                ),
                mk_el(
                    "new-sw-0",
                    "switch",
                    Some("Toggle"),
                    None,
                    Some("new-row-0"),
                    2,
                    40.0,
                ),
                mk_el("new-row-1", "other", None, None, Some("new-list"), 1, 100.0),
                mk_el(
                    "new-lbl-1",
                    "text",
                    Some("Wi-Fi"),
                    None,
                    Some("new-row-1"),
                    2,
                    100.0,
                ),
                mk_el(
                    "new-sw-1",
                    "switch",
                    Some("Toggle"),
                    None,
                    Some("new-row-1"),
                    2,
                    100.0,
                ),
                mk_el("new-row-2", "other", None, None, Some("new-list"), 1, 160.0),
                mk_el(
                    "new-lbl-2",
                    "text",
                    Some("Bluetooth"),
                    None,
                    Some("new-row-2"),
                    2,
                    160.0,
                ),
                mk_el(
                    "new-sw-2",
                    "switch",
                    Some("Toggle"),
                    None,
                    Some("new-row-2"),
                    2,
                    160.0,
                ),
            ],
            element_count: 9,
        };

        let resolved =
            resolve_row_anchor(&after_scroll, &anchor).expect("should resolve Bluetooth toggle");
        assert_eq!(resolved.id, "new-sw-2");
    }

    #[test]
    fn landscape_ipad_ax_preserves_right_third_and_rotates_portrait_frames() {
        use crate::ax_archive::KaObject;

        let obj_key_ka = |key: ObjKey| -> KaValue {
            let mut fields = BTreeMap::new();
            fields.insert("pid".to_string(), KaValue::Int(key.pid));
            fields.insert("objectID".to_string(), KaValue::UInt(key.object_id));
            KaValue::Object(KaObject {
                class_name: "AXPTranslationObject".to_string(),
                fields,
            })
        };
        let rect_ka = |rect: AxRect| -> KaValue {
            let mut fields = BTreeMap::new();
            fields.insert(
                "NS.rectval".to_string(),
                KaValue::String(format!(
                    "{{{{{}, {}}}, {{{}, {}}}}}",
                    rect.x, rect.y, rect.w, rect.h
                )),
            );
            KaValue::Object(KaObject {
                class_name: "NSValue".to_string(),
                fields,
            })
        };
        let mk_raw = |is_app: bool,
                      label: Option<&str>,
                      rect: AxRect,
                      children: Vec<ObjKey>|
         -> RawElement {
            let mut attrs = BTreeMap::new();
            if let Some(l) = label {
                attrs.insert(ATTR_LABEL, KaValue::String(l.into()));
            }
            attrs.insert(ATTR_FRAME, rect_ka(rect));
            if !children.is_empty() {
                attrs.insert(
                    ATTR_CHILDREN,
                    KaValue::Array(children.into_iter().map(obj_key_ka).collect()),
                );
            }
            RawElement {
                is_application: is_app,
                attrs,
                singles: BTreeMap::new(),
            }
        };

        let app_key = ObjKey {
            pid: 200,
            object_id: 1,
        };
        let chatgpt_key = ObjKey {
            pid: 200,
            object_id: 2,
        };
        let notes_key = ObjKey {
            pid: 200,
            object_id: 3,
        };
        let dock_key = ObjKey {
            pid: 200,
            object_id: 4,
        };
        let mut elements = BTreeMap::new();
        elements.insert(
            app_key,
            mk_raw(
                true,
                None,
                AxRect {
                    x: 0.0,
                    y: 0.0,
                    w: 1180.0,
                    h: 820.0,
                },
                vec![chatgpt_key, notes_key, dock_key],
            ),
        );
        // Hardware-portrait frames captured live from iPad Air 4 (landscape_left, 2360x1640 @2x):
        elements.insert(
            chatgpt_key,
            mk_raw(
                false,
                Some("ChatGPT"),
                AxRect {
                    x: 650.5,
                    y: 308.0,
                    w: 95.5,
                    h: 72.0,
                },
                vec![],
            ),
        );
        // Right-third icon (`y=964 > 820`) previously clipped as off-screen!
        elements.insert(
            notes_key,
            mk_raw(
                false,
                Some("메모"),
                AxRect {
                    x: 650.5,
                    y: 964.0,
                    w: 95.5,
                    h: 72.0,
                },
                vec![],
            ),
        );
        elements.insert(
            dock_key,
            mk_raw(
                false,
                Some("메시지"),
                AxRect {
                    x: 27.0,
                    y: 30.5,
                    w: 67.0,
                    h: 67.0,
                },
                vec![],
            ),
        );

        let dump = Dump {
            kind: DumpKind::Initial,
            dump_type: "AXPTreeDumpTypeInitialDump".to_string(),
            elements,
            applications: vec![app_key],
            order: vec![app_key, chatgpt_key, notes_key, dock_key],
        };
        let mut screen = build_screen(&dump, false, false);
        assert_eq!(screen.width, 1180.0);
        assert_eq!(screen.height, 820.0);
        assert!(
            screen
                .elements
                .iter()
                .any(|e| e.label.as_deref() == Some("메모") && e.on_screen),
            "right-third portrait child (y=964 > 820) must not be clipped on landscape iPad"
        );

        assert!(screen.normalize_orientation_frames("landscape_left"));
        let chatgpt = screen
            .elements
            .iter()
            .find(|e| e.label.as_deref() == Some("ChatGPT"))
            .unwrap()
            .frame
            .unwrap();
        // Exact match to live iPad Air 4 @2x: center (344*2=688, 121.75*2=243.5)
        assert!((chatgpt.x - 308.0).abs() < 0.01);
        assert!((chatgpt.y - 74.0).abs() < 0.01);
        assert!((chatgpt.w - 72.0).abs() < 0.01);
        assert!((chatgpt.h - 95.5).abs() < 0.01);

        let notes = screen
            .elements
            .iter()
            .find(|e| e.label.as_deref() == Some("메모"))
            .unwrap()
            .frame
            .unwrap();
        // Exact match to live iPad Air 4 @2x: center (1000*2=2000, 121.75*2=243.5)
        assert!((notes.x - 964.0).abs() < 0.01);
        assert!((notes.y - 74.0).abs() < 0.01);

        // Calling a second time must be a strict no-op (children are now in landscape space).
        assert!(!screen.normalize_orientation_frames("landscape_left"));

        // Verify landscape_right rotation too.
        let mut screen_right = build_screen(&dump, false, false);
        assert!(screen_right.normalize_orientation_frames("landscape_right"));
        let dock_r = screen_right
            .elements
            .iter()
            .find(|e| e.label.as_deref() == Some("메시지"))
            .unwrap()
            .frame
            .unwrap();
        assert!((dock_r.x - (1180.0 - (30.5 + 67.0))).abs() < 0.01);
        assert!((dock_r.y - 27.0).abs() < 0.01);
    }

    #[test]
    fn sparse_centered_landscape_lockscreen_ax_rotates_to_pixel_exact_landscape() {
        // Exact live iPad Air 4 (1180x820 @2x, landscape_left) Lock Screen AX frames where
        // every centered element happens to stay below `y + h <= 820`.
        let mut screen = AxScreen {
            width: 1180.0,
            height: 820.0,
            apps: vec![AxAppInfo {
                name: None,
                pid: 300,
                bundle_id: None,
            }],
            elements: vec![
                AxElement {
                    id: "app".into(),
                    role: "application".into(),
                    label: None,
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 0.0,
                        y: 0.0,
                        w: 1180.0,
                        h: 820.0,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 0,
                    pid: 300,
                    app_pid: Some(300),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "date".into(),
                    role: "text".into(),
                    label: Some("12월 21일 (월)".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 724.0,
                        y: 404.0,
                        w: 36.0,
                        h: 372.0,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("app".into()),
                    depth: 1,
                    pid: 300,
                    app_pid: Some(300),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "clock".into(),
                    role: "text".into(),
                    label: Some("오전 5:11".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 596.5,
                        y: 437.0,
                        w: 149.5,
                        h: 303.5,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("app".into()),
                    depth: 1,
                    pid: 300,
                    app_pid: Some(300),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "notif".into(),
                    role: "button".into(),
                    label: Some("THREADS, 2분 전, 새로운 좋아요 1개".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 66.0,
                        y: 377.5,
                        w: 115.0,
                        h: 425.0,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("app".into()),
                    depth: 1,
                    pid: 300,
                    app_pid: Some(300),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "lock".into(),
                    role: "text".into(),
                    label: Some("잠김".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 773.5,
                        y: 582.6,
                        w: 21.5,
                        h: 14.7,
                    }),
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: Some("app".into()),
                    depth: 1,
                    pid: 300,
                    app_pid: Some(300),
                    on_screen: true,
                    raw: None,
                    key: None,
                },
            ],
            element_count: 5,
        };

        assert!(screen.normalize_orientation_frames("landscape_left"));
        let date = screen.by_id("date").unwrap().frame.unwrap();
        // Matches Vision ground truth (1179, 157) at @2x -> (590, 78) in points!
        assert!((date.x - 404.0).abs() < 0.01);
        assert!((date.y - 60.0).abs() < 0.01);
        assert!((date.w - 372.0).abs() < 0.01);
        assert!((date.h - 36.0).abs() < 0.01);

        let notif = screen.by_id("notif").unwrap().frame.unwrap();
        assert!((notif.x - 377.5).abs() < 0.01);
        assert!((notif.y - 639.0).abs() < 0.01);
        assert!((notif.w - 425.0).abs() < 0.01);
        assert!((notif.h - 115.0).abs() < 0.01);

        // Must be strictly idempotent on a second call.
        assert!(!screen.normalize_orientation_frames("landscape_left"));
    }

    #[test]
    fn ax_element_compact_serde_omits_defaults_and_round_trips() {
        let default_el = AxElement {
            id: "a1".into(),
            role: "button".into(),
            label: None,
            value: None,
            identifier: None,
            hint: None,
            frame: None,
            traits: vec![],
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 42,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        };
        let v = serde_json::to_value(&default_el).unwrap();
        let obj = v.as_object().unwrap();
        for omitted in [
            "label",
            "value",
            "identifier",
            "hint",
            "frame",
            "traits",
            "enabled",
            "selected",
            "focused",
            "parent",
            "app_pid",
            "on_screen",
            "raw",
        ] {
            assert!(
                !obj.contains_key(omitted),
                "default AxElement should omit {omitted}, got {v}"
            );
        }
        let round_trip: AxElement = serde_json::from_value(v).unwrap();
        assert_eq!(round_trip, default_el);

        let disabled_el = AxElement {
            enabled: false,
            selected: true,
            focused: true,
            on_screen: false,
            label: Some("Submit".into()),
            traits: vec!["button".into()],
            ..default_el
        };
        let v2 = serde_json::to_value(&disabled_el).unwrap();
        assert_eq!(v2["enabled"], false);
        assert_eq!(v2["selected"], true);
        assert_eq!(v2["focused"], true);
        assert_eq!(v2["on_screen"], false);
        assert_eq!(v2["label"], "Submit");
        let rt2: AxElement = serde_json::from_value(v2).unwrap();
        assert_eq!(rt2, disabled_el);
    }
}
