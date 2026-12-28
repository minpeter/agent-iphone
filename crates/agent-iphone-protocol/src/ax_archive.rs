// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HyunSeob (adapted from HyunSeob/iphone-cli; remains under the MIT License)

//! Minimal, DoS-hardened `NSKeyedArchiver` reader for `remoteAXService`.
//!
//! 1:1 Rust port of `src/agent_iphone/ax_archive.py` / `HyunSeob/iphone-cli` `archive.rs` (MIT).
//! Protects against hostile or cyclic archives via `active_index` cycle-cutting,
//! `MAX_DEPTH` recursion capping, and `DEFAULT_BUDGET` container expansion budget.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as JsonValue};

use crate::error::{ProtocolError, ProtocolResult};

pub const DEFAULT_BUDGET: usize = 400_000;
pub const DEFAULT_MAX_DECODED_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_DEPTH: usize = 100;

/// Per-value base byte accounting overhead for decoded `KaValue` nodes.
const VALUE_OVERHEAD_BYTES: usize = 32;
/// Per-element container overhead for arrays.
const ARRAY_ENTRY_OVERHEAD_BYTES: usize = 16;
/// Per-entry container overhead for dictionaries and archived objects.
const DICT_ENTRY_OVERHEAD_BYTES: usize = 32;

/// Resource limits applied when decoding an `NSKeyedArchiver` binary plist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeLimits {
    pub max_nodes: usize,
    pub max_bytes: usize,
    pub max_depth: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_nodes: DEFAULT_BUDGET,
            max_bytes: DEFAULT_MAX_DECODED_BYTES,
            max_depth: MAX_DEPTH,
        }
    }
}

/// Telemetry describing resource consumption and any truncation encountered
/// while decoding an `NSKeyedArchiver` binary plist.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TruncationReport {
    pub max_depth_hits: usize,
    pub cycle_hits: usize,
    pub node_budget_hit: bool,
    pub byte_budget_hit: bool,
    pub decoded_nodes: usize,
    pub decoded_bytes: usize,
}

impl TruncationReport {
    /// Returns `true` if any depth cut, cycle cut, or budget exhaustion occurred.
    pub fn is_truncated(&self) -> bool {
        self.max_depth_hits > 0
            || self.cycle_hits > 0
            || self.node_budget_hit
            || self.byte_budget_hit
    }
}

/// A decoded value from an `NSKeyedArchiver` binary plist.
#[derive(Debug, Clone, PartialEq)]
pub enum KaValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Data(Vec<u8>),
    Array(Vec<KaValue>),
    Dict(Vec<(KaKey, KaValue)>),
    Object(KaObject),
}

/// Key inside an archived `NSDictionary`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KaKey {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    String(String),
    Data(Vec<u8>),
    Other(String),
}

impl KaKey {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::UInt(n) => i64::try_from(*n).ok(),
            Self::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    pub fn to_json_key(&self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Int(n) => n.to_string(),
            Self::UInt(n) => n.to_string(),
            Self::String(s) => s.clone(),
            Self::Data(b) => format!("{{\"$data\":{}}}", b.len()),
            Self::Other(s) => s.clone(),
        }
    }
}

/// An archived instance of an Objective-C class that does not map to a primitive.
#[derive(Debug, Clone, PartialEq)]
pub struct KaObject {
    pub class_name: String,
    pub fields: BTreeMap<String, KaValue>,
}

impl KaObject {
    pub fn get(&self, name: &str) -> Option<&KaValue> {
        self.fields.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.fields.contains_key(name)
    }
}

/// True when `data` begins with the `bplist00` magic header.
pub fn looks_like_archive(data: &[u8]) -> bool {
    data.len() >= 8 && &data[..8] == b"bplist00"
}

/// Decode an `NSKeyedArchiver` binary plist with the default expansion and byte budgets.
pub fn decode(data: &[u8]) -> ProtocolResult<KaValue> {
    decode_with_limits(data, DecodeLimits::default()).map(|(v, _)| v)
}

/// Decode an `NSKeyedArchiver` binary plist and return both the decoded value and a
/// [`TruncationReport`] detailing depth cuts, cycle cuts, and cumulative node/byte usage.
pub fn decode_with_report(data: &[u8]) -> ProtocolResult<(KaValue, TruncationReport)> {
    decode_with_limits(data, DecodeLimits::default())
}

/// Alias for [`decode_with_report`] matching the `NSKeyedArchiver` naming convention.
pub fn decode_keyed_archive_with_report(
    data: &[u8],
) -> ProtocolResult<(KaValue, TruncationReport)> {
    decode_with_report(data)
}

/// Decode with an explicit container expansion budget, returning `(value, expansions_used)`.
pub fn decode_with_budget(data: &[u8], budget: usize) -> ProtocolResult<(KaValue, usize)> {
    let limits = DecodeLimits {
        max_nodes: budget,
        ..DecodeLimits::default()
    };
    decode_with_limits(data, limits).map(|(v, report)| (v, report.decoded_nodes))
}

/// Decode an `NSKeyedArchiver` binary plist with explicit [`DecodeLimits`],
/// returning `(value, TruncationReport)`.
pub fn decode_with_limits(
    data: &[u8],
    limits: DecodeLimits,
) -> ProtocolResult<(KaValue, TruncationReport)> {
    let top: plist::Value =
        plist::from_bytes(data).map_err(|e| ProtocolError::AxParse(format!("not a plist: {e}")))?;
    let dict = top
        .as_dictionary()
        .ok_or_else(|| ProtocolError::AxParse("archive is not a dictionary".to_string()))?;
    let objects = dict
        .get("$objects")
        .and_then(plist::Value::as_array)
        .ok_or_else(|| ProtocolError::AxParse("archive has no $objects".to_string()))?;
    let roots = dict
        .get("$top")
        .and_then(plist::Value::as_dictionary)
        .ok_or_else(|| ProtocolError::AxParse("archive has no $top root".to_string()))?;
    let root = roots
        .get("root")
        .or_else(|| roots.values().next())
        .ok_or_else(|| ProtocolError::AxParse("archive has no $top root".to_string()))?;

    let mut resolver = Resolver {
        objects,
        max_nodes: limits.max_nodes,
        left: limits.max_nodes,
        max_bytes: limits.max_bytes,
        max_depth: limits.max_depth,
        depth: 0,
        max_subtree_depth: 0,
        active: vec![false; objects.len()],
        memo: vec![None; objects.len()],
        saw_cycle: false,
        report: TruncationReport::default(),
    };
    let value = resolver.value(root)?;
    resolver.report.decoded_nodes = resolver.max_nodes.saturating_sub(resolver.left);
    Ok((value, resolver.report))
}

#[derive(Clone)]
struct MemoEntry {
    value: KaValue,
    node_cost: usize,
    byte_cost: usize,
    subtree_depth: usize,
}

struct Resolver<'a> {
    objects: &'a [plist::Value],
    max_nodes: usize,
    left: usize,
    max_bytes: usize,
    max_depth: usize,
    depth: usize,
    max_subtree_depth: usize,
    active: Vec<bool>,
    /// Memoized `(decoded_value, node_cost, byte_cost, subtree_depth)` for acyclic UID targets.
    memo: Vec<Option<MemoEntry>>,
    /// Set to `true` whenever a cycle or depth cut occurs inside the current expansion
    /// so cycle-truncated subtrees are never cached for other traversal paths.
    saw_cycle: bool,
    report: TruncationReport,
}

const ARRAY_CLASSES: &[&str] = &[
    "NSArray",
    "NSMutableArray",
    "NSSet",
    "NSMutableSet",
    "NSOrderedSet",
    "NSMutableOrderedSet",
];

impl<'a> Resolver<'a> {
    fn spend(&mut self) -> ProtocolResult<()> {
        if self.left == 0 {
            self.report.node_budget_hit = true;
            return Err(ProtocolError::AxParse(
                "archive unfolds into too many objects".to_string(),
            ));
        }
        self.left -= 1;
        Ok(())
    }

    fn spend_bytes(&mut self, bytes: usize) -> ProtocolResult<()> {
        let next = self.report.decoded_bytes.saturating_add(bytes);
        if next > self.max_bytes {
            self.report.byte_budget_hit = true;
            return Err(ProtocolError::AxParse(format!(
                "archive decoded byte budget exceeded ({next} > {} bytes)",
                self.max_bytes
            )));
        }
        self.report.decoded_bytes = next;
        Ok(())
    }

    fn value(&mut self, v: &plist::Value) -> ProtocolResult<KaValue> {
        if self.depth > self.max_subtree_depth {
            self.max_subtree_depth = self.depth;
        }
        match v {
            plist::Value::Uid(uid) => self.object(uid.get() as usize),
            plist::Value::Boolean(b) => {
                self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
                Ok(KaValue::Bool(*b))
            }
            plist::Value::Integer(i) => {
                self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
                if let Some(s) = i.as_signed() {
                    Ok(KaValue::Int(s))
                } else if let Some(u) = i.as_unsigned() {
                    Ok(KaValue::UInt(u))
                } else {
                    Ok(KaValue::Null)
                }
            }
            plist::Value::Real(f) => {
                self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
                Ok(KaValue::Float(*f))
            }
            plist::Value::String(s) => {
                self.spend_bytes(s.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
                Ok(KaValue::String(s.clone()))
            }
            plist::Value::Data(b) => {
                self.spend_bytes(b.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
                Ok(KaValue::Data(b.clone()))
            }
            plist::Value::Date(d) => {
                let s = d.to_xml_format();
                self.spend_bytes(s.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
                Ok(KaValue::String(s))
            }
            plist::Value::Array(arr) => {
                if self.depth >= self.max_depth {
                    self.saw_cycle = true;
                    self.report.max_depth_hits = self.report.max_depth_hits.saturating_add(1);
                    return Ok(KaValue::Null);
                }
                self.spend()?;
                self.spend_bytes(
                    arr.len()
                        .saturating_mul(ARRAY_ENTRY_OVERHEAD_BYTES)
                        .saturating_add(VALUE_OVERHEAD_BYTES),
                )?;
                self.depth += 1;
                if self.depth > self.max_subtree_depth {
                    self.max_subtree_depth = self.depth;
                }
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(self.value(item)?);
                }
                self.depth -= 1;
                Ok(KaValue::Array(out))
            }
            plist::Value::Dictionary(dict) => {
                if self.depth >= self.max_depth {
                    self.saw_cycle = true;
                    self.report.max_depth_hits = self.report.max_depth_hits.saturating_add(1);
                    return Ok(KaValue::Null);
                }
                self.spend()?;
                self.spend_bytes(
                    dict.len()
                        .saturating_mul(DICT_ENTRY_OVERHEAD_BYTES)
                        .saturating_add(VALUE_OVERHEAD_BYTES),
                )?;
                self.depth += 1;
                if self.depth > self.max_subtree_depth {
                    self.max_subtree_depth = self.depth;
                }
                let mut out = Vec::with_capacity(dict.len());
                for (k, item) in dict {
                    self.spend_bytes(k.len())?;
                    out.push((KaKey::String(k.clone()), self.value(item)?));
                }
                self.depth -= 1;
                Ok(KaValue::Dict(out))
            }
            _ => {
                self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
                Ok(KaValue::Null)
            }
        }
    }

    fn object(&mut self, index: usize) -> ProtocolResult<KaValue> {
        if index == 0 {
            self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
            return Ok(KaValue::Null);
        }
        let Some(obj) = self.objects.get(index) else {
            return Err(ProtocolError::AxParse(format!(
                "archive points at missing object {index}"
            )));
        };
        if !matches!(obj, plist::Value::Array(_) | plist::Value::Dictionary(_)) {
            return self.value(obj);
        }
        if self.active[index] {
            self.saw_cycle = true;
            self.report.cycle_hits = self.report.cycle_hits.saturating_add(1);
            return Ok(KaValue::Null);
        }
        if self.depth >= self.max_depth {
            self.saw_cycle = true;
            self.report.max_depth_hits = self.report.max_depth_hits.saturating_add(1);
            return Ok(KaValue::Null);
        }
        if let Some(entry) = &self.memo[index] {
            if self.depth.saturating_add(entry.subtree_depth) <= self.max_depth {
                let node_cost = entry.node_cost;
                let byte_cost = entry.byte_cost;
                let subtree_depth = entry.subtree_depth;
                if self.left < node_cost {
                    self.report.node_budget_hit = true;
                    return Err(ProtocolError::AxParse(
                        "archive unfolds into too many objects".to_string(),
                    ));
                }
                self.spend_bytes(byte_cost)?;
                self.left -= node_cost;
                let reached = self.depth.saturating_add(subtree_depth);
                if reached > self.max_subtree_depth {
                    self.max_subtree_depth = reached;
                }
                return Ok(self.memo[index]
                    .as_ref()
                    .expect("memo entry verified above")
                    .value
                    .clone());
            }
        }

        let left_before = self.left;
        let bytes_before = self.report.decoded_bytes;
        let depth_before = self.depth;
        let prev_max_depth = self.max_subtree_depth;
        self.max_subtree_depth = self.depth;
        let prev_saw_cycle = self.saw_cycle;
        self.saw_cycle = false;
        self.active[index] = true;
        let result = if let Some(entry) = obj.as_dictionary() {
            if entry.contains_key("$class") {
                self.spend()?;
                self.depth += 1;
                if self.depth > self.max_subtree_depth {
                    self.max_subtree_depth = self.depth;
                }
                let r = self.instance(entry);
                self.depth -= 1;
                r
            } else {
                self.value(obj)
            }
        } else {
            self.value(obj)
        };
        self.active[index] = false;
        let subtree_had_cycle = self.saw_cycle;
        let reached_depth = self.max_subtree_depth;
        self.max_subtree_depth = prev_max_depth.max(reached_depth);
        self.saw_cycle = prev_saw_cycle || subtree_had_cycle;

        if let Ok(ref val) = result {
            if !subtree_had_cycle {
                let node_cost = left_before.saturating_sub(self.left).max(1);
                let byte_cost = self
                    .report
                    .decoded_bytes
                    .saturating_sub(bytes_before)
                    .max(VALUE_OVERHEAD_BYTES);
                // Avoid holding an extra memo clone for very large single payloads;
                // a subsequent reference will still re-decode and enforce the byte cap.
                if byte_cost <= self.max_bytes / 2 {
                    self.memo[index] = Some(MemoEntry {
                        value: val.clone(),
                        node_cost,
                        byte_cost,
                        subtree_depth: reached_depth.saturating_sub(depth_before),
                    });
                }
            }
        }
        result
    }

    fn class_name(&self, entry: &plist::Dictionary) -> &'a str {
        if let Some(plist::Value::Uid(uid)) = entry.get("$class") {
            if let Some(cls) = self
                .objects
                .get(uid.get() as usize)
                .and_then(plist::Value::as_dictionary)
            {
                if let Some(name) = cls.get("$classname").and_then(plist::Value::as_string) {
                    return name;
                }
            }
        }
        ""
    }

    fn items(&mut self, entry: &plist::Dictionary, key: &str) -> ProtocolResult<Vec<KaValue>> {
        let Some(raw) = entry.get(key).and_then(plist::Value::as_array) else {
            return Ok(Vec::new());
        };
        self.spend_bytes(
            raw.len()
                .saturating_mul(ARRAY_ENTRY_OVERHEAD_BYTES)
                .saturating_add(VALUE_OVERHEAD_BYTES),
        )?;
        let mut out = Vec::with_capacity(raw.len());
        for item in raw {
            out.push(self.value(item)?);
        }
        Ok(out)
    }

    fn instance(&mut self, entry: &plist::Dictionary) -> ProtocolResult<KaValue> {
        let cls = self.class_name(entry);
        if ARRAY_CLASSES.contains(&cls) {
            return Ok(KaValue::Array(self.items(entry, "NS.objects")?));
        }
        if cls == "NSDictionary" || cls == "NSMutableDictionary" {
            let keys = self.items(entry, "NS.keys")?;
            let values = self.items(entry, "NS.objects")?;
            let count = keys.len().min(values.len());
            self.spend_bytes(count.saturating_mul(DICT_ENTRY_OVERHEAD_BYTES))?;
            let mut out = Vec::with_capacity(count);
            for (k, v) in keys.into_iter().zip(values) {
                out.push((to_ka_key(&k), v));
            }
            return Ok(KaValue::Dict(out));
        }
        if cls == "NSString" || cls == "NSMutableString" {
            if let Some(s) = entry.get("NS.string").and_then(plist::Value::as_string) {
                self.spend_bytes(s.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
                return Ok(KaValue::String(s.to_string()));
            }
            if let Some(raw) = entry.get("NS.bytes").and_then(plist::Value::as_data) {
                self.spend_bytes(raw.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
                return Ok(KaValue::String(String::from_utf8_lossy(raw).into_owned()));
            }
            self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
            return Ok(KaValue::String(String::new()));
        }
        if cls == "NSData" || cls == "NSMutableData" {
            let raw_slice = entry
                .get("NS.data")
                .and_then(plist::Value::as_data)
                .unwrap_or(&[]);
            self.spend_bytes(raw_slice.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
            return Ok(KaValue::Data(raw_slice.to_vec()));
        }
        if cls == "NSNull" {
            self.spend_bytes(VALUE_OVERHEAD_BYTES)?;
            return Ok(KaValue::Null);
        }
        if cls == "NSNumber" {
            for key in ["NS.number", "NS.intval", "NS.dblval", "NS.boolval"] {
                if let Some(v) = entry.get(key) {
                    if matches!(
                        v,
                        plist::Value::Boolean(_) | plist::Value::Integer(_) | plist::Value::Real(_)
                    ) {
                        return self.value(v);
                    }
                }
            }
        }
        self.spend_bytes(cls.len().saturating_add(VALUE_OVERHEAD_BYTES))?;
        let mut fields = BTreeMap::new();
        for (k, item) in entry {
            if k == "$class" {
                continue;
            }
            self.spend_bytes(k.len().saturating_add(DICT_ENTRY_OVERHEAD_BYTES))?;
            fields.insert(k.clone(), self.value(item)?);
        }
        if cls.contains("AttributedString") {
            if let Some(KaValue::String(s)) = fields.get("NSString") {
                return Ok(KaValue::String(s.clone()));
            }
        }
        Ok(KaValue::Object(KaObject {
            class_name: cls.to_string(),
            fields,
        }))
    }
}

fn to_ka_key(value: &KaValue) -> KaKey {
    match value {
        KaValue::Null => KaKey::Null,
        KaValue::Bool(b) => KaKey::Bool(*b),
        KaValue::Int(n) => KaKey::Int(*n),
        KaValue::UInt(n) => KaKey::UInt(*n),
        KaValue::String(s) => KaKey::String(s.clone()),
        KaValue::Data(b) => KaKey::Data(b.clone()),
        other => KaKey::Other(to_json(other).to_string()),
    }
}

impl KaValue {
    /// Get field of an archived object or string-keyed dictionary.
    pub fn get(&self, name: &str) -> Option<&KaValue> {
        match self {
            KaValue::Object(obj) => obj.fields.get(name),
            KaValue::Dict(entries) => entries
                .iter()
                .rev()
                .find(|(k, _)| k.as_str() == Some(name))
                .map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            KaValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            KaValue::Bool(b) => Some(i64::from(*b)),
            KaValue::Int(n) => Some(*n),
            KaValue::UInt(n) => i64::try_from(*n).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            KaValue::Bool(b) => Some(u64::from(*b)),
            KaValue::Int(n) => Some(*n as u64),
            KaValue::UInt(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            KaValue::Bool(b) => Some(*b),
            KaValue::Int(n) => Some(*n != 0),
            KaValue::UInt(n) => Some(*n != 0),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            KaValue::Int(n) => Some(*n as f64),
            KaValue::UInt(n) => Some(*n as f64),
            KaValue::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[KaValue]> {
        match self {
            KaValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_data(&self) -> Option<&[u8]> {
        match self {
            KaValue::Data(d) => Some(d.as_slice()),
            _ => None,
        }
    }

    pub fn plain_text(&self) -> Option<&str> {
        match self {
            KaValue::String(s) => Some(s.as_str()),
            KaValue::Object(obj) if obj.class_name.contains("AttributedString") => {
                obj.fields.get("NSString").and_then(KaValue::plain_text)
            }
            _ => None,
        }
    }
}

/// Convert a decoded `KaValue` to debug JSON (matches `Ka::to_json` / `to_jsonable`).
pub fn to_json(value: &KaValue) -> JsonValue {
    match value {
        KaValue::Null => JsonValue::Null,
        KaValue::Bool(b) => JsonValue::Bool(*b),
        KaValue::Int(n) => JsonValue::Number((*n).into()),
        KaValue::UInt(n) => JsonValue::Number((*n).into()),
        KaValue::Float(f) => {
            if f.is_finite() {
                serde_json::Number::from_f64(*f)
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null)
            } else {
                JsonValue::Null
            }
        }
        KaValue::String(s) => JsonValue::String(s.clone()),
        KaValue::Data(b) => serde_json::json!({ "$data": b.len() }),
        KaValue::Array(arr) => JsonValue::Array(arr.iter().map(to_json).collect()),
        KaValue::Dict(entries) => {
            let mut map = Map::new();
            for (k, v) in entries {
                map.insert(k.to_json_key(), to_json(v));
            }
            JsonValue::Object(map)
        }
        KaValue::Object(obj) => {
            let mut map = Map::new();
            map.insert(
                "$class".to_string(),
                JsonValue::String(obj.class_name.clone()),
            );
            for (k, v) in &obj.fields {
                map.insert(k.clone(), to_json(v));
            }
            JsonValue::Object(map)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_archive_bytes(objects: Vec<plist::Value>) -> Vec<u8> {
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
        plist::to_writer_binary(&mut buf, &plist::Value::Dictionary(archive)).unwrap();
        buf
    }

    #[test]
    fn cuts_cycles_and_memoizes_shared_acyclic_uids_with_budget_guard() {
        // 1. Cycle cutting: root array (UID 1) references itself.
        let cyclic_bytes = make_archive_bytes(vec![
            plist::Value::String("$null".into()),
            plist::Value::Array(vec![
                plist::Value::String("ok".into()),
                plist::Value::Uid(plist::Uid::new(1)),
            ]),
        ]);
        let decoded = decode(&cyclic_bytes).unwrap();
        assert_eq!(
            decoded,
            KaValue::Array(vec![KaValue::String("ok".into()), KaValue::Null])
        );

        // 2. Shared acyclic UID memoization preserves exact values AND enforces budget on DAG bombs.
        let mut cls = plist::Dictionary::new();
        cls.insert("$classname".into(), plist::Value::String("NSArray".into()));
        let mut shared_arr = plist::Dictionary::new();
        shared_arr.insert("$class".into(), plist::Value::Uid(plist::Uid::new(3)));
        shared_arr.insert(
            "NS.objects".into(),
            plist::Value::Array(vec![plist::Value::String("shared".into())]),
        );
        let shared_bytes = make_archive_bytes(vec![
            plist::Value::String("$null".into()),
            plist::Value::Array(vec![
                plist::Value::Uid(plist::Uid::new(2)),
                plist::Value::Uid(plist::Uid::new(2)),
                plist::Value::Uid(plist::Uid::new(2)),
            ]),
            plist::Value::Dictionary(shared_arr),
            plist::Value::Dictionary(cls),
        ]);
        let (val, used) = decode_with_budget(&shared_bytes, 10).unwrap();
        assert_eq!(used, 4); // 1 root + 3 shared array expansions
        assert_eq!(
            val,
            KaValue::Array(vec![
                KaValue::Array(vec![KaValue::String("shared".into())]),
                KaValue::Array(vec![KaValue::String("shared".into())]),
                KaValue::Array(vec![KaValue::String("shared".into())]),
            ])
        );
        // Tight budget rejects DAG amplification even with UID memoization enabled.
        assert!(decode_with_budget(&shared_bytes, 3).is_err());
    }

    #[test]
    fn dag_fanout_large_nsdata_is_rejected_by_byte_budget() {
        let mut cls = plist::Dictionary::new();
        cls.insert("$classname".into(), plist::Value::String("NSData".into()));
        let mut big_data = plist::Dictionary::new();
        big_data.insert("$class".into(), plist::Value::Uid(plist::Uid::new(3)));
        // 1 MiB blob referenced 24 times -> 24 MiB materialized > 16 MiB default cap.
        big_data.insert(
            "NS.data".into(),
            plist::Value::Data(vec![0x5Au8; 1024 * 1024]),
        );

        let refs = vec![plist::Value::Uid(plist::Uid::new(2)); 24];
        let bytes = make_archive_bytes(vec![
            plist::Value::String("$null".into()),
            plist::Value::Array(refs),
            plist::Value::Dictionary(big_data),
            plist::Value::Dictionary(cls),
        ]);

        let err = decode_with_report(&bytes).unwrap_err();
        assert!(
            err.to_string().contains("byte budget"),
            "expected byte budget rejection, got: {err}"
        );
    }

    #[test]
    fn deep_nested_archive_reports_max_depth_truncation_without_stack_overflow() {
        // Build a 150-level chain of arrays via UID references:
        // objects[0] = "$null", objects[1] -> [Uid(2)], ..., objects[150] -> ["leaf"].
        let depth = 150usize;
        let mut objects = Vec::with_capacity(depth + 1);
        objects.push(plist::Value::String("$null".into()));
        for i in 1..depth {
            objects.push(plist::Value::Array(vec![plist::Value::Uid(
                plist::Uid::new((i + 1) as u64),
            )]));
        }
        objects.push(plist::Value::Array(vec![plist::Value::String(
            "leaf".into(),
        )]));
        let bytes = make_archive_bytes(objects);

        let (_val, report) = decode_keyed_archive_with_report(&bytes).unwrap();
        assert!(
            report.max_depth_hits > 0,
            "expected max_depth_hits > 0, got: {report:?}"
        );
        assert!(report.is_truncated());
        assert_eq!(report.cycle_hits, 0);
        assert!(!report.node_budget_hit);
        assert!(!report.byte_budget_hit);
    }

    #[test]
    fn normal_archive_reports_untruncated_with_accurate_metrics() {
        let bytes = make_archive_bytes(vec![
            plist::Value::String("$null".into()),
            plist::Value::Array(vec![
                plist::Value::String("hello".into()),
                plist::Value::Integer(42.into()),
                plist::Value::Data(vec![1, 2, 3, 4]),
            ]),
        ]);
        let (val, report) = decode_with_report(&bytes).unwrap();
        assert_eq!(
            val,
            KaValue::Array(vec![
                KaValue::String("hello".into()),
                KaValue::Int(42),
                KaValue::Data(vec![1, 2, 3, 4]),
            ])
        );
        assert!(!report.is_truncated());
        assert_eq!(report.max_depth_hits, 0);
        assert_eq!(report.cycle_hits, 0);
        assert_eq!(report.decoded_nodes, 1);
        assert!(report.decoded_bytes > 0);
    }
}
