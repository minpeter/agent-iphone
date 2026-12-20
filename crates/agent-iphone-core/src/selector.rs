// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HyunSeob (adapted from HyunSeob/iphone-cli; remains under the MIT License)

//! Platform-neutral accessibility selector parser & element matcher.
//!
//! 1:1 Rust port of `src/agent_iphone/selector.py` (`HyunSeob/iphone-cli`, MIT).
//! Supports both text syntax (`label="Wi-Fi" role=button`, `label~="Sett"`,
//! `label/^\d+$/`, `within="role=cell" index=0`, `enabled=true`) and JSON object
//! syntax (`{label, label_contains, label_regex, value, role, id, hint, enabled,
//! focused, selected, within, index}`).

use std::collections::{HashMap, HashSet};

use agent_iphone_protocol::ax_tree::{AxElement, AxRect, AxScreen};
use regex::Regex;
use serde_json::{Map, Value};
use unicode_normalization::UnicodeNormalization;

use crate::error::{CoreError, CoreResult};

/// Maximum allowed nesting depth for recursive relational selectors (`within`, `below`, etc.).
pub const MAX_SELECTOR_DEPTH: usize = 16;

const ACTIONABLE_ROLES_NORMALIZED: &[&str] = &[
    "button",
    "switch",
    "link",
    "tab",
    "textfield",
    "searchfield",
];

fn normalize_role(role: &str) -> String {
    role.trim()
        .chars()
        .filter(|c| *c != '_')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Normalize a Unicode string to NFC and trim surrounding whitespace.
///
/// Ensures Korean Hangul NFD (macOS/iOS decomposed Jamo) and NFC (composed syllables)
/// compare identically across AX trees, OCR output, and user selectors.
pub fn normalize_nfc(s: &str) -> String {
    s.nfc().collect::<String>().trim().to_string()
}

fn nfc_trim(s: &str) -> String {
    normalize_nfc(s)
}

/// How one text attribute is matched: exact, case-insensitive substring, or regex.
#[derive(Debug, Clone)]
pub enum TextMatch {
    Exact(String),
    Contains(String),
    Regex { source: String, regex: Regex },
}

impl TextMatch {
    pub fn exact(text: &str) -> Self {
        Self::Exact(nfc_trim(text))
    }

    pub fn contains(text: &str) -> Self {
        Self::Contains(nfc_trim(text))
    }

    pub fn regex(source: &str) -> CoreResult<Self> {
        let regex = Regex::new(source).map_err(|e| {
            CoreError::coded("INVALID_ARGUMENT", format!("bad regex /{source}/: {e}"))
        })?;
        Ok(Self::Regex {
            source: source.to_string(),
            regex,
        })
    }

    pub fn is_exact(&self) -> bool {
        matches!(self, Self::Exact(_))
    }

    pub fn exact_text(&self) -> Option<&str> {
        match self {
            Self::Exact(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn matches(&self, value: Option<&str>, first_segment_counts: bool) -> bool {
        let Some(raw) = value else {
            return false;
        };
        let norm = nfc_trim(raw);
        match self {
            Self::Exact(target) => {
                if norm == *target {
                    return true;
                }
                if first_segment_counts {
                    if let Some((head, _)) = norm.split_once(", ") {
                        return head == target;
                    }
                }
                false
            }
            Self::Contains(needle) => norm.to_lowercase().contains(&needle.to_lowercase()),
            Self::Regex { regex, .. } => regex.is_match(&norm),
        }
    }

    pub fn describe(&self, key: &str) -> String {
        match self {
            Self::Exact(s) => format!("{key}=\"{s}\""),
            Self::Contains(s) => format!("{key}~=\"{s}\""),
            Self::Regex { source, .. } => format!("{key}/{source}/"),
        }
    }
}

/// Parsed accessibility selector.
#[derive(Debug, Clone, Default)]
pub struct Selector {
    pub label: Option<TextMatch>,
    pub value: Option<TextMatch>,
    pub role: Option<String>,
    pub id: Option<TextMatch>,
    pub within: Option<Box<Selector>>,
    pub below: Option<Box<Selector>>,
    pub above: Option<Box<Selector>>,
    pub left_of: Option<Box<Selector>>,
    pub right_of: Option<Box<Selector>>,
    pub index: Option<usize>,
    pub hint: Option<TextMatch>,
    pub enabled: Option<bool>,
    pub focused: Option<bool>,
    pub selected: Option<bool>,
}

impl Selector {
    pub fn is_empty(&self) -> bool {
        self.label.is_none()
            && self.value.is_none()
            && self.role.is_none()
            && self.id.is_none()
            && self.within.is_none()
            && self.below.is_none()
            && self.above.is_none()
            && self.left_of.is_none()
            && self.right_of.is_none()
            && self.index.is_none()
            && self.hint.is_none()
            && self.enabled.is_none()
            && self.focused.is_none()
            && self.selected.is_none()
    }

    pub fn needs_identifier(&self) -> bool {
        self.id.is_some()
            || self.within.as_ref().is_some_and(|w| w.needs_identifier())
            || self.below.as_ref().is_some_and(|w| w.needs_identifier())
            || self.above.as_ref().is_some_and(|w| w.needs_identifier())
            || self.left_of.as_ref().is_some_and(|w| w.needs_identifier())
            || self.right_of.as_ref().is_some_and(|w| w.needs_identifier())
    }

    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(m) = &self.label {
            parts.push(m.describe("label"));
        }
        if let Some(m) = &self.value {
            parts.push(m.describe("value"));
        }
        if let Some(r) = &self.role {
            parts.push(format!("role={r}"));
        }
        if let Some(m) = &self.id {
            parts.push(m.describe("id"));
        }
        if let Some(m) = &self.hint {
            parts.push(m.describe("hint"));
        }
        if let Some(b) = self.enabled {
            parts.push(format!("enabled={b}"));
        }
        if let Some(b) = self.focused {
            parts.push(format!("focused={b}"));
        }
        if let Some(b) = self.selected {
            parts.push(format!("selected={b}"));
        }
        if let Some(w) = &self.within {
            let inner = w.describe().replace('"', "\\\"");
            parts.push(format!("within=\"{inner}\""));
        }
        if let Some(w) = &self.below {
            let inner = w.describe().replace('"', "\\\"");
            parts.push(format!("below=\"{inner}\""));
        }
        if let Some(w) = &self.above {
            let inner = w.describe().replace('"', "\\\"");
            parts.push(format!("above=\"{inner}\""));
        }
        if let Some(w) = &self.left_of {
            let inner = w.describe().replace('"', "\\\"");
            parts.push(format!("leftOf=\"{inner}\""));
        }
        if let Some(w) = &self.right_of {
            let inner = w.describe().replace('"', "\\\"");
            parts.push(format!("rightOf=\"{inner}\""));
        }
        if let Some(i) = self.index {
            parts.push(format!("index={i}"));
        }
        parts.join(" ")
    }

    pub fn matches_own(&self, el: &AxElement) -> bool {
        let el_role_norm = normalize_role(&el.role);
        if el_role_norm == "application"
            && self.role.as_deref().map(normalize_role).as_deref() != Some("application")
        {
            return false;
        }
        if let Some(m) = &self.label {
            if !m.matches(el.label.as_deref(), true) {
                return false;
            }
        }
        if let Some(m) = &self.value {
            if !m.matches(el.value.as_deref(), false) {
                return false;
            }
        }
        if let Some(r) = &self.role {
            if el_role_norm != normalize_role(r) {
                return false;
            }
        }
        if let Some(m) = &self.id {
            let by_handle = m.exact_text().is_some_and(|t| el.id == t);
            if !by_handle && !m.matches(el.identifier.as_deref(), false) {
                return false;
            }
        }
        if let Some(m) = &self.hint {
            if !m.matches(el.hint.as_deref(), false) {
                return false;
            }
        }
        if let Some(expected) = self.enabled {
            if el.enabled != expected {
                return false;
            }
        }
        if let Some(expected) = self.focused {
            if el.focused != expected {
                return false;
            }
        }
        if let Some(expected) = self.selected {
            if el.selected != expected {
                return false;
            }
        }
        true
    }

    pub fn find<'a>(&self, elements: &'a [AxElement]) -> Vec<&'a AxElement> {
        let by_id: HashMap<&str, &AxElement> =
            elements.iter().map(|e| (e.id.as_str(), e)).collect();
        let containers = self.within.as_ref().map(|w| w.find(elements));
        let below_anchors = self.below.as_ref().map(|w| w.find(elements));
        let above_anchors = self.above.as_ref().map(|w| w.find(elements));
        let left_anchors = self.left_of.as_ref().map(|w| w.find(elements));
        let right_anchors = self.right_of.as_ref().map(|w| w.find(elements));

        let mut out: Vec<&AxElement> = elements
            .iter()
            .filter(|el| {
                self.matches_own(el)
                    && containers
                        .as_ref()
                        .is_none_or(|cs| cs.iter().any(|c| is_inside(el, c, &by_id)))
                    && below_anchors
                        .as_ref()
                        .is_none_or(|as_| as_.iter().any(|a| is_below(el, a)))
                    && above_anchors
                        .as_ref()
                        .is_none_or(|as_| as_.iter().any(|a| is_above(el, a)))
                    && left_anchors
                        .as_ref()
                        .is_none_or(|as_| as_.iter().any(|a| is_left_of(el, a)))
                    && right_anchors
                        .as_ref()
                        .is_none_or(|as_| as_.iter().any(|a| is_right_of(el, a)))
            })
            .collect();
        if let Some(idx) = self.index {
            out = out.into_iter().nth(idx).into_iter().collect();
        }
        out
    }

    pub fn find_in_screen<'a>(&self, screen: &'a AxScreen) -> Vec<&'a AxElement> {
        self.find(&screen.elements)
    }
}

fn is_inside(el: &AxElement, container: &AxElement, by_id: &HashMap<&str, &AxElement>) -> bool {
    if el.id == container.id {
        return false;
    }
    let mut parent = el.parent.as_deref();
    let mut visited: HashSet<&str> = HashSet::new();
    while let Some(pid) = parent {
        if pid == container.id {
            return true;
        }
        if !visited.insert(pid) {
            break;
        }
        parent = by_id.get(pid).and_then(|p| p.parent.as_deref());
    }
    let (Some(a), Some(b)) = (el.frame, container.frame) else {
        return false;
    };
    a.x >= b.x - 0.5
        && a.y >= b.y - 0.5
        && a.x + a.w <= b.x + b.w + 0.5
        && a.y + a.h <= b.y + b.h + 0.5
}

fn is_below(el: &AxElement, anchor: &AxElement) -> bool {
    if el.id == anchor.id {
        return false;
    }
    let (Some(a), Some(b)) = (el.frame, anchor.frame) else {
        return false;
    };
    let (_, ay) = a.center();
    let (_, by) = b.center();
    ay > by && a.y + 1.0 >= b.y + b.h * 0.5
}

fn is_above(el: &AxElement, anchor: &AxElement) -> bool {
    if el.id == anchor.id {
        return false;
    }
    let (Some(a), Some(b)) = (el.frame, anchor.frame) else {
        return false;
    };
    let (_, ay) = a.center();
    let (_, by) = b.center();
    ay < by && a.y + a.h <= b.y + b.h * 0.5 + 1.0
}

fn is_left_of(el: &AxElement, anchor: &AxElement) -> bool {
    if el.id == anchor.id {
        return false;
    }
    let (Some(a), Some(b)) = (el.frame, anchor.frame) else {
        return false;
    };
    let (ax, _) = a.center();
    let (bx, _) = b.center();
    ax < bx && a.x + a.w <= b.x + b.w * 0.5 + 1.0
}

fn is_right_of(el: &AxElement, anchor: &AxElement) -> bool {
    if el.id == anchor.id {
        return false;
    }
    let (Some(a), Some(b)) = (el.frame, anchor.frame) else {
        return false;
    };
    let (ax, _) = a.center();
    let (bx, _) = b.center();
    ax > bx && a.x + 1.0 >= b.x + b.w * 0.5
}

const VALID_KEYS: &[&str] = &[
    "label", "value", "role", "id", "hint", "within", "below", "above", "leftOf", "left_of",
    "rightOf", "right_of", "index", "enabled", "focused", "selected",
];

fn tokenize_terms(source: &str) -> Option<Vec<(String, char, String)>> {
    let chars: Vec<char> = source.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut out = Vec::new();
    while i < n {
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && (chars[i].is_ascii_alphabetic() || chars[i] == '_') {
            i += 1;
        }
        let key: String = chars[start..i].iter().collect();
        if !VALID_KEYS.contains(&key.as_str()) || i >= n {
            return None;
        }
        let op = if chars[i] == '=' {
            i += 1;
            '='
        } else if chars[i] == '~' && i + 1 < n && chars[i + 1] == '=' {
            i += 2;
            '~'
        } else if chars[i] == '/' {
            '/'
        } else {
            return None;
        };

        let mut val = String::new();
        if op == '/' {
            i += 1;
            let mut closed = false;
            while i < n {
                if chars[i] == '\\' && i + 1 < n && chars[i + 1] == '/' {
                    val.push('/');
                    i += 2;
                    continue;
                }
                if chars[i] == '/' {
                    closed = true;
                    i += 1;
                    break;
                }
                val.push(chars[i]);
                i += 1;
            }
            if !closed {
                return None;
            }
        } else if i < n && (chars[i] == '"' || chars[i] == '\'') {
            let quote = chars[i];
            i += 1;
            let mut closed = false;
            while i < n {
                if chars[i] == '\\' && i + 1 < n {
                    val.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    closed = true;
                    i += 1;
                    break;
                }
                val.push(chars[i]);
                i += 1;
            }
            if !closed {
                return None;
            }
        } else {
            while i < n && !chars[i].is_whitespace() {
                val.push(chars[i]);
                i += 1;
            }
        }
        out.push((key, op, val));
    }
    if out.is_empty() { None } else { Some(out) }
}

fn text_match_from_op(op: char, val: &str) -> CoreResult<TextMatch> {
    match op {
        '=' => Ok(TextMatch::exact(val)),
        '~' => Ok(TextMatch::contains(val)),
        '/' => TextMatch::regex(val),
        _ => Err(CoreError::coded(
            "INVALID_ARGUMENT",
            "invalid text operator",
        )),
    }
}

fn parse_bool_text(key: &str, raw: &str) -> CoreResult<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(CoreError::coded(
            "INVALID_ARGUMENT",
            format!("{key} must be true or false"),
        )),
    }
}

/// Parse a CLI/text selector string (falls back to exact label if not structured syntax).
pub fn parse_selector(source: &str) -> CoreResult<Selector> {
    parse_selector_depth(source, 0)
}

fn parse_selector_depth(source: &str, depth: usize) -> CoreResult<Selector> {
    if depth > MAX_SELECTOR_DEPTH {
        return Err(CoreError::coded(
            "INVALID_ARGUMENT",
            format!("selector nesting exceeds maximum depth ({MAX_SELECTOR_DEPTH})"),
        ));
    }
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded("INVALID_ARGUMENT", "empty selector"));
    }
    let Some(terms) = tokenize_terms(trimmed) else {
        return Ok(Selector {
            label: Some(TextMatch::exact(trimmed)),
            ..Default::default()
        });
    };
    let mut sel = Selector::default();
    for (key, op, val) in terms {
        match (key.as_str(), op) {
            ("label", _) => sel.label = Some(text_match_from_op(op, &val)?),
            ("value", _) => sel.value = Some(text_match_from_op(op, &val)?),
            ("id", _) => sel.id = Some(text_match_from_op(op, &val)?),
            ("hint", _) => sel.hint = Some(text_match_from_op(op, &val)?),
            ("role", '=') => sel.role = Some(val.to_ascii_lowercase()),
            ("enabled", '=') => sel.enabled = Some(parse_bool_text("enabled", &val)?),
            ("focused", '=') => sel.focused = Some(parse_bool_text("focused", &val)?),
            ("selected", '=') => sel.selected = Some(parse_bool_text("selected", &val)?),
            ("within", '=') => sel.within = Some(Box::new(parse_selector_depth(&val, depth + 1)?)),
            ("below", '=') => sel.below = Some(Box::new(parse_selector_depth(&val, depth + 1)?)),
            ("above", '=') => sel.above = Some(Box::new(parse_selector_depth(&val, depth + 1)?)),
            ("leftOf" | "left_of", '=') => {
                sel.left_of = Some(Box::new(parse_selector_depth(&val, depth + 1)?))
            }
            ("rightOf" | "right_of", '=') => {
                sel.right_of = Some(Box::new(parse_selector_depth(&val, depth + 1)?))
            }
            ("index", '=') => {
                let idx: usize = val
                    .trim()
                    .parse()
                    .map_err(|_| CoreError::coded("INVALID_ARGUMENT", "index must be a number"))?;
                sel.index = Some(idx);
            }
            _ => {
                return Err(CoreError::coded(
                    "INVALID_ARGUMENT",
                    format!("`{key}` does not support operator `{op}`"),
                ));
            }
        }
    }
    Ok(sel)
}

/// Parse either a JSON string or a JSON selector object (`{label, role, label_contains, ...}`).
pub fn parse_selector_value(value: &Value) -> CoreResult<Selector> {
    parse_selector_value_depth(value, 0)
}

fn parse_selector_value_depth(value: &Value, depth: usize) -> CoreResult<Selector> {
    if depth > MAX_SELECTOR_DEPTH {
        return Err(CoreError::coded(
            "INVALID_ARGUMENT",
            format!("selector nesting exceeds maximum depth ({MAX_SELECTOR_DEPTH})"),
        ));
    }
    match value {
        Value::String(s) => parse_selector_depth(s, depth),
        Value::Object(map) => parse_selector_object_depth(map, depth),
        _ => Err(CoreError::coded(
            "INVALID_ARGUMENT",
            "a selector must be a string or an object",
        )),
    }
}

fn field_str(key: &str, v: &Value) -> CoreResult<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Number(n) => Ok(n.to_string()),
        _ => Err(CoreError::coded(
            "INVALID_ARGUMENT",
            format!("selector field `{key}` must be text"),
        )),
    }
}

fn parse_selector_object_depth(map: &Map<String, Value>, depth: usize) -> CoreResult<Selector> {
    if depth > MAX_SELECTOR_DEPTH {
        return Err(CoreError::coded(
            "INVALID_ARGUMENT",
            format!("selector nesting exceeds maximum depth ({MAX_SELECTOR_DEPTH})"),
        ));
    }
    let mut sel = Selector::default();
    for (k, v) in map {
        if v.is_null() {
            continue;
        }
        match k.as_str() {
            "label" => sel.label = Some(TextMatch::exact(&field_str(k, v)?)),
            "label_contains" => sel.label = Some(TextMatch::contains(&field_str(k, v)?)),
            "label_regex" => sel.label = Some(TextMatch::regex(&field_str(k, v)?)?),
            "value" => sel.value = Some(TextMatch::exact(&field_str(k, v)?)),
            "value_contains" => sel.value = Some(TextMatch::contains(&field_str(k, v)?)),
            "value_regex" => sel.value = Some(TextMatch::regex(&field_str(k, v)?)?),
            "role" => sel.role = Some(field_str(k, v)?.trim().to_ascii_lowercase()),
            "id" | "identifier" => sel.id = Some(TextMatch::exact(&field_str(k, v)?)),
            "id_contains" => sel.id = Some(TextMatch::contains(&field_str(k, v)?)),
            "id_regex" => sel.id = Some(TextMatch::regex(&field_str(k, v)?)?),
            "hint" => sel.hint = Some(TextMatch::exact(&field_str(k, v)?)),
            "hint_contains" => sel.hint = Some(TextMatch::contains(&field_str(k, v)?)),
            "hint_regex" => sel.hint = Some(TextMatch::regex(&field_str(k, v)?)?),
            "enabled" => {
                sel.enabled = Some(v.as_bool().ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_ARGUMENT",
                        "selector field `enabled` must be a boolean",
                    )
                })?)
            }
            "focused" => {
                sel.focused = Some(v.as_bool().ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_ARGUMENT",
                        "selector field `focused` must be a boolean",
                    )
                })?)
            }
            "selected" => {
                sel.selected = Some(v.as_bool().ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_ARGUMENT",
                        "selector field `selected` must be a boolean",
                    )
                })?)
            }
            "within" => sel.within = Some(Box::new(parse_selector_value_depth(v, depth + 1)?)),
            "below" => sel.below = Some(Box::new(parse_selector_value_depth(v, depth + 1)?)),
            "above" => sel.above = Some(Box::new(parse_selector_value_depth(v, depth + 1)?)),
            "leftOf" | "left_of" => {
                sel.left_of = Some(Box::new(parse_selector_value_depth(v, depth + 1)?))
            }
            "rightOf" | "right_of" => {
                sel.right_of = Some(Box::new(parse_selector_value_depth(v, depth + 1)?))
            }
            "index" => {
                let idx = v
                    .as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
                    .ok_or_else(|| {
                        CoreError::coded("INVALID_ARGUMENT", "index must be a number")
                    })?;
                sel.index = Some(idx as usize);
            }
            other => {
                return Err(CoreError::coded(
                    "INVALID_ARGUMENT",
                    format!("unknown selector field `{other}`"),
                ));
            }
        }
    }
    if sel.is_empty() {
        return Err(CoreError::coded("INVALID_ARGUMENT", "empty selector"));
    }
    Ok(sel)
}

fn role_rank(role: &str) -> u8 {
    let norm = normalize_role(role);
    if ACTIONABLE_ROLES_NORMALIZED.contains(&norm.as_str()) {
        0
    } else {
        1
    }
}

/// Collapse duplicate tap targets (same label, nested or identical frames), preferring actionable roles.
pub fn dedupe_targets<'a>(matches: &[&'a AxElement]) -> Vec<&'a AxElement> {
    let mut out: Vec<&'a AxElement> = Vec::new();
    for &m in matches {
        let Some(b) = m.frame else {
            out.push(m);
            continue;
        };
        let mut replaced_or_merged = false;
        for kept in &mut out {
            let Some(a) = kept.frame else { continue };
            let kept_label = kept.label.as_deref().map(normalize_nfc);
            let m_label = m.label.as_deref().map(normalize_nfc);
            if kept_label != m_label {
                continue;
            }
            if frames_collapse(a, b) {
                if role_rank(&m.role) < role_rank(&kept.role) {
                    *kept = m;
                }
                replaced_or_merged = true;
                break;
            }
        }
        if !replaced_or_merged {
            out.push(m);
        }
    }
    out
}

fn frames_collapse(a: AxRect, b: AxRect) -> bool {
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    let same_point = (ax - bx).abs() <= 2.0 && (ay - by).abs() <= 2.0;
    let nested = a.area() > 0.0
        && b.area() > 0.0
        && a.intersection(&b).is_some_and(|inter| {
            (inter.area() - a.area()).abs() < 1.0 || (inter.area() - b.area()).abs() < 1.0
        });
    same_point || nested
}

/// Resolve a selector to exactly ONE element or return `NOT_FOUND` / `AMBIGUOUS_SELECTOR`.
pub fn resolve_one<'a>(
    selector: &Selector,
    screen: &'a AxScreen,
    dedupe: bool,
) -> CoreResult<&'a AxElement> {
    let found = selector.find_in_screen(screen);
    let matches = if dedupe {
        dedupe_targets(&found)
    } else {
        found
    };
    if matches.len() == 1 {
        return Ok(matches[0]);
    }
    let desc = selector.describe();
    if matches.is_empty() {
        return Err(CoreError::with_details(
            "NOT_FOUND",
            format!("no element matches {desc}"),
            Some("Check the labels on screen with a fresh read. If it is off screen, scroll until it shows.".to_string()),
            serde_json::json!({
                "selector": desc,
                "screen_summary": screen.summary(15),
            }),
        ));
    }
    let candidates: Vec<Value> = matches
        .iter()
        .take(10)
        .map(|el| {
            serde_json::json!({
                "id": el.id,
                "role": el.role,
                "label": el.label,
                "value": el.value,
                "identifier": el.identifier,
                "frame": el.frame,
                "enabled": el.enabled,
            })
        })
        .collect();
    Err(CoreError::with_details(
        "AMBIGUOUS_SELECTOR",
        format!("{} elements match {desc}", matches.len()),
        Some(
            "Narrow it to one with role=, hint=, enabled=, focused=, selected=, within= or index=."
                .to_string(),
        ),
        serde_json::json!({
            "selector": desc,
            "candidates": candidates,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_iphone_protocol::ax_tree::{build_screen, parse_dump};
    use std::path::PathBuf;

    fn load_calculator_screen() -> AxScreen {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tests/fixtures/iphone_cli");
        let mut init =
            parse_dump(&std::fs::read(dir.join("calculator-initial.bin")).unwrap()).unwrap();
        let add =
            parse_dump(&std::fs::read(dir.join("calculator-additional.bin")).unwrap()).unwrap();
        init.absorb(&add);
        build_screen(&init, false, false)
    }

    #[test]
    fn parses_text_and_object_selectors_with_parity() {
        let s1 = parse_selector(r#"label~="Wi" role=button enabled=true index=0"#).unwrap();
        assert_eq!(s1.role.as_deref(), Some("button"));
        assert_eq!(s1.enabled, Some(true));
        assert_eq!(s1.index, Some(0));

        let s2 = parse_selector_value(&serde_json::json!({
            "label_regex": "^[0-9]+$",
            "role": "key",
            "focused": false,
        }))
        .unwrap();
        assert_eq!(s2.role.as_deref(), Some("key"));
        assert_eq!(s2.focused, Some(false));

        let plain = parse_selector("General").unwrap();
        assert_eq!(plain.label.unwrap().exact_text(), Some("General"));
    }

    #[test]
    fn resolves_real_calculator_fixture_elements() {
        let screen = load_calculator_screen();
        let digits = parse_selector("label/^[0-9]$/")
            .unwrap()
            .find_in_screen(&screen);
        assert!(
            digits.len() >= 10,
            "expected 0..9 digit keys in calculator fixture, got {}",
            digits.len()
        );

        let seven = resolve_one(&parse_selector("7").unwrap(), &screen, true).unwrap();
        assert_eq!(seven.label.as_deref(), Some("7"));
        assert!(seven.frame.is_some());

        let missing = resolve_one(
            &parse_selector("DefinitelyNotPresent").unwrap(),
            &screen,
            true,
        );
        assert_eq!(missing.unwrap_err().code(), "NOT_FOUND");
    }

    #[test]
    fn spatial_predicates_and_korean_nfc_nfd_normalization() {
        use unicode_normalization::UnicodeNormalization;

        let make_el = |id: &str, label: &str, x: f64, y: f64| AxElement {
            id: id.into(),
            role: "button".into(),
            label: Some(label.into()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x,
                y,
                w: 80.0,
                h: 40.0,
            }),
            traits: Vec::new(),
            enabled: true,
            focused: false,
            selected: false,
            parent: None,
            depth: 1,
            pid: 1,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        };

        // macOS/iOS sometimes emits NFD Hangul Jamo ("설\u{110c}\u{1165}\u{11bc}")
        let nfd_korean: String = "설정".nfd().collect();
        assert_ne!(nfd_korean, "설정");

        let elements = vec![
            make_el("e1", &nfd_korean, 100.0, 100.0),
            make_el("e2", "아래 버튼", 100.0, 200.0),
            make_el("e3", "위 버튼", 100.0, 20.0),
            make_el("e4", "왼쪽 버튼", 10.0, 100.0),
            make_el("e5", "오른쪽 버튼", 220.0, 100.0),
        ];

        // NFC query matches NFD element label
        let found_nfc = parse_selector("설정").unwrap().find(&elements);
        assert_eq!(found_nfc.len(), 1);
        assert_eq!(found_nfc[0].id, "e1");

        // Spatial predicates (text & JSON syntax)
        let below = parse_selector(r#"role=button below="설정""#)
            .unwrap()
            .find(&elements);
        assert_eq!(below.len(), 1);
        assert_eq!(below[0].id, "e2");

        let above = parse_selector(r#"role=button above="설정""#)
            .unwrap()
            .find(&elements);
        assert_eq!(above.len(), 1);
        assert_eq!(above[0].id, "e3");

        let left = parse_selector(r#"role=button leftOf="설정""#)
            .unwrap()
            .find(&elements);
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].id, "e4");

        let right = parse_selector_value(&serde_json::json!({
            "role": "button",
            "rightOf": "설정",
        }))
        .unwrap()
        .find(&elements);
        assert_eq!(right.len(), 1);
        assert_eq!(right[0].id, "e5");
    }

    #[test]
    fn normalizes_camel_and_snake_roles_enforces_depth_limit_and_avoids_zero_area_collapse() {
        let make_role_el = |id: &str, role: &str, label: &str, frame: AxRect| AxElement {
            id: id.into(),
            role: role.into(),
            label: Some(label.into()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(frame),
            traits: Vec::new(),
            enabled: true,
            focused: false,
            selected: false,
            parent: None,
            depth: 1,
            pid: 1,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        };

        // 1. Role matching normalizes camelCase, snake_case, and lowercase
        let tf = make_role_el(
            "tf1",
            "textField",
            "Email",
            AxRect {
                x: 20.0,
                y: 100.0,
                w: 200.0,
                h: 40.0,
            },
        );
        let sf = make_role_el(
            "sf1",
            "searchField",
            "Search",
            AxRect {
                x: 20.0,
                y: 40.0,
                w: 200.0,
                h: 36.0,
            },
        );
        let els = vec![tf.clone(), sf.clone()];
        assert_eq!(
            parse_selector("role=textField").unwrap().find(&els).len(),
            1
        );
        assert_eq!(
            parse_selector("role=text_field").unwrap().find(&els).len(),
            1
        );
        assert_eq!(
            parse_selector("role=textfield").unwrap().find(&els).len(),
            1
        );
        assert_eq!(
            parse_selector("role=search_field")
                .unwrap()
                .find(&els)
                .len(),
            1
        );
        assert_eq!(
            parse_selector("role=searchField").unwrap().find(&els).len(),
            1
        );
        assert_eq!(role_rank("textField"), 0);
        assert_eq!(role_rank("searchField"), 0);

        // 2. 32-level nested `within` selector returns INVALID_ARGUMENT (both object and string)
        let mut nested_val = serde_json::json!({ "label": "leaf" });
        for _ in 0..32 {
            nested_val = serde_json::json!({ "within": nested_val });
        }
        let err = parse_selector_value(&nested_val).unwrap_err();
        assert_eq!(err.code(), "INVALID_ARGUMENT");

        let mut nested_str = "label=leaf".to_string();
        for _ in 0..18 {
            let escaped = nested_str.replace('\\', "\\\\").replace('"', "\\\"");
            nested_str = format!("within=\"{escaped}\"");
        }
        let err_str = parse_selector(&nested_str).unwrap_err();
        assert_eq!(err_str.code(), "INVALID_ARGUMENT");

        // 3. Zero-area frame does NOT falsely collapse with a distant 100x40 frame of the same label
        let zero = make_role_el(
            "z1",
            "staticText",
            "Submit",
            AxRect {
                x: 10.0,
                y: 10.0,
                w: 0.0,
                h: 0.0,
            },
        );
        let real = make_role_el(
            "r1",
            "button",
            "Submit",
            AxRect {
                x: 200.0,
                y: 400.0,
                w: 100.0,
                h: 40.0,
            },
        );
        let deduped = dedupe_targets(&[&zero, &real]);
        assert_eq!(
            deduped.len(),
            2,
            "0x0 frame must not collapse with distant 100x40 frame"
        );
    }
}
