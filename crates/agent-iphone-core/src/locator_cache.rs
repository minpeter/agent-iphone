//! Multi-signal [`SemanticLocatorCache`] with `.cache.yaml` / JSON persistence,
//! structural screen-fingerprint matching, 3-tier local self-healing, and compact
//! [`StepDivergence`] diagnostics for surgical single-step LLM fallback.
//!
//! # Cacheability Hygiene (Midscene / Stagehand Rules)
//! - Never cache `assert*`, `observe`, `read`, `find`, `ax`, `wait*`, `query`, `fill_secret`,
//!   or `unlock` steps, nor any element on a `FLAG_SECURE` / secret surface.
//! - On an unhealable mid-flow divergence, invalidate stale cache entries for the diverged
//!   `(app_id, screen_fingerprint)` rather than poisoning the cache with partial fallback state.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use agent_iphone_vision::{Bounds, UiElement};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;
use crate::selector::normalize_nfc;

/// Schema version for persisted `.cache.yaml` / `.json` locator caches.
pub const LOCATOR_CACHE_SCHEMA_VERSION: u32 = 1;

/// Minimum fuzzy text similarity (`0.0..=1.0`) for Tier 2 semantic/anchor healing.
pub const DEFAULT_SEMANTIC_HEAL_THRESHOLD: f64 = 0.72;

/// Minimum normalized bounding-box IoU for Tier 3 geometry fallback healing.
pub const DEFAULT_GEOMETRY_IOU_THRESHOLD: f64 = 0.35;

/// Maximum normalized Euclidean center distance for Tier 3 geometry fallback healing.
pub const DEFAULT_GEOMETRY_CENTER_DIST_MAX: f64 = 0.12;

/// Non-cacheable query, assertion, and credential action verbs.
const NON_CACHEABLE_ACTIONS: &[&str] = &[
    "assert",
    "assertvisible",
    "assert_visible",
    "assertnotvisible",
    "assert_not_visible",
    "observe",
    "read",
    "find",
    "ax",
    "wait",
    "waitforanimationtoend",
    "wait_for_animation_to_end",
    "wait_auth",
    "wait_ready",
    "query",
    "boolean",
    "fill_secret",
    "fillsecret",
    "unlock",
];

/// Returns `true` if `action` is safe and deterministic to store in [`SemanticLocatorCache`].
///
/// Strictly refuses assertions, read-only queries, `FLAG_SECURE` screens, and credential steps.
pub fn is_cacheable_action(action: &str, flag_secure: bool, is_secret: bool) -> bool {
    if flag_secure || is_secret {
        return false;
    }
    let norm = action.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return false;
    }
    !NON_CACHEABLE_ACTIONS.contains(&norm.as_str())
}

/// Cache lookup outcome reported per executed step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheStatus {
    Hit,
    Healed,
    Miss,
}

impl CacheStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Healed => "healed",
            Self::Miss => "miss",
        }
    }
}

/// Resolution tier used by 3-tier local self-healing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealTier {
    Exact,
    SemanticAnchor,
    GeometryFallback,
    Unresolved,
}

impl HealTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::SemanticAnchor => "semantic_anchor",
            Self::GeometryFallback => "geometry_fallback",
            Self::Unresolved => "unresolved",
        }
    }
}

/// Resolution phase at which a flow step diverged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DivergencePhase {
    Before,
    Action,
    After,
}

/// Resolution-independent normalized bounding box (`0.0..=1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedBbox {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedBbox {
    pub fn from_bounds(bounds: Bounds, screen_w: u32, screen_h: u32) -> Option<Self> {
        if screen_w == 0 || screen_h == 0 || bounds.width <= 0 || bounds.height <= 0 {
            return None;
        }
        let sw = f64::from(screen_w);
        let sh = f64::from(screen_h);
        Some(Self {
            x: (f64::from(bounds.x) / sw).clamp(0.0, 1.0),
            y: (f64::from(bounds.y) / sh).clamp(0.0, 1.0),
            width: (f64::from(bounds.width) / sw).clamp(0.0, 1.0),
            height: (f64::from(bounds.height) / sh).clamp(0.0, 1.0),
        })
    }

    pub fn center(&self) -> (f64, f64) {
        (
            (self.x + self.width * 0.5).clamp(0.0, 1.0),
            (self.y + self.height * 0.5).clamp(0.0, 1.0),
        )
    }

    pub fn iou(&self, other: &Self) -> f64 {
        let ax2 = self.x + self.width;
        let ay2 = self.y + self.height;
        let bx2 = other.x + other.width;
        let by2 = other.y + other.height;
        let ix1 = self.x.max(other.x);
        let iy1 = self.y.max(other.y);
        let ix2 = ax2.min(bx2);
        let iy2 = ay2.min(by2);
        let iw = (ix2 - ix1).max(0.0);
        let ih = (iy2 - iy1).max(0.0);
        let inter = iw * ih;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = (self.width * self.height) + (other.width * other.height) - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }

    pub fn center_distance(&self, other: &Self) -> f64 {
        let (ax, ay) = self.center();
        let (bx, by) = other.center();
        ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
    }
}

/// Multi-signal locator bundle combining AX identity, semantic text, row anchor,
/// normalized geometry, and structural screen fingerprint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LocatorBundle {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_anchor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized_bbox: Option<NormalizedBbox>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_fingerprint: Option<String>,
}

impl LocatorBundle {
    /// Build a [`LocatorBundle`] from a resolved [`UiElement`] and its surrounding screen elements.
    pub fn from_ui_element(
        el: &UiElement,
        all_elements: &[UiElement],
        screen_w: u32,
        screen_h: u32,
        screen_fingerprint: Option<String>,
    ) -> Self {
        let normalized_bbox = NormalizedBbox::from_bounds(el.bounds, screen_w, screen_h);
        let row_anchor = find_row_anchor(el, all_elements, screen_h);
        let label = el.label.trim();
        Self {
            ax_id: el
                .identifier
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string),
            role: (!el.role.trim().is_empty()).then(|| normalize_role(&el.role)),
            label: (!label.is_empty()).then(|| normalize_nfc(label)),
            row_anchor,
            normalized_bbox,
            screen_fingerprint,
        }
    }
}

/// Cache lookup key scoped by `(app_id, screen_fingerprint, intent)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LocatorCacheKey {
    pub app_id: String,
    pub screen_fingerprint: String,
    pub intent: String,
}

impl LocatorCacheKey {
    pub fn new(
        app_id: impl Into<String>,
        screen_fingerprint: impl Into<String>,
        intent: impl Into<String>,
    ) -> Self {
        Self {
            app_id: app_id.into().trim().to_ascii_lowercase(),
            screen_fingerprint: screen_fingerprint.into().trim().to_string(),
            intent: normalize_nfc(&intent.into()).to_ascii_lowercase(),
        }
    }

    pub fn canonical_string(&self) -> String {
        format!(
            "{}::{}::{}",
            self.app_id, self.screen_fingerprint, self.intent
        )
    }
}

/// Persisted entry inside [`SemanticLocatorCache`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocatorCacheEntry {
    pub key: String,
    pub app_id: String,
    pub screen_fingerprint: String,
    pub intent: String,
    pub locator: LocatorBundle,
    #[serde(default)]
    pub hits: u64,
    #[serde(default)]
    pub heals: u64,
    #[serde(default)]
    pub misses: u64,
    #[serde(default = "default_version_one")]
    pub version: u32,
    #[serde(default)]
    pub updated_at_ms: u64,
}

const fn default_version_one() -> u32 {
    1
}

/// Aggregate cache hit/heal/miss telemetry counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheTelemetry {
    pub hits: u64,
    pub healed: u64,
    pub misses: u64,
    pub invalidations: u64,
    pub writebacks: u64,
}

impl CacheTelemetry {
    pub fn total_lookups(&self) -> u64 {
        self.hits + self.healed + self.misses
    }

    pub fn hit_or_heal_rate(&self) -> f64 {
        let total = self.total_lookups();
        if total == 0 {
            return 0.0;
        }
        (self.hits + self.healed) as f64 / total as f64
    }
}

/// Ranked candidate element surfaced inside [`StepDivergence`] for surgical LLM healing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealCandidate {
    pub ref_id: String,
    pub role: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    pub score: f64,
    pub reason: String,
    pub bounds: Bounds,
}

/// Compact diagnostic returned when 3-tier local self-healing cannot resolve a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepDivergence {
    pub step_index: usize,
    pub step_name: String,
    pub phase: DivergencePhase,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint_similarity: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_candidates: Vec<HealCandidate>,
    pub remaining_steps: usize,
    pub handoff_hint: String,
}

/// Outcome of running 3-tier local self-healing for one flow step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealResolution {
    pub cache_status: CacheStatus,
    pub tier: HealTier,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_element: Option<UiElement>,
    pub confidence: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_bundle: Option<LocatorBundle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence: Option<StepDivergence>,
}

/// Multi-signal semantic locator cache persisted as `.cache.yaml` or `.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticLocatorCache {
    pub schema_version: u32,
    #[serde(default)]
    pub telemetry: CacheTelemetry,
    #[serde(default)]
    pub entries: BTreeMap<String, LocatorCacheEntry>,
}

impl Default for SemanticLocatorCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SemanticLocatorCache {
    pub fn new() -> Self {
        Self {
            schema_version: LOCATOR_CACHE_SCHEMA_VERSION,
            telemetry: CacheTelemetry::default(),
            entries: BTreeMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert or update a cache entry (refuses non-cacheable actions or secret surfaces).
    pub fn upsert(
        &mut self,
        key: LocatorCacheKey,
        locator: LocatorBundle,
        action: &str,
        flag_secure: bool,
        is_secret: bool,
    ) -> bool {
        if !is_cacheable_action(action, flag_secure, is_secret) {
            return false;
        }
        let canonical = key.canonical_string();
        let now = now_epoch_ms();
        match self.entries.get_mut(&canonical) {
            Some(existing) => {
                existing.locator = locator;
                existing.version = existing.version.saturating_add(1);
                existing.updated_at_ms = now;
            }
            None => {
                self.entries.insert(
                    canonical.clone(),
                    LocatorCacheEntry {
                        key: canonical,
                        app_id: key.app_id,
                        screen_fingerprint: key.screen_fingerprint,
                        intent: key.intent,
                        locator,
                        hits: 0,
                        heals: 0,
                        misses: 0,
                        version: 1,
                        updated_at_ms: now,
                    },
                );
            }
        }
        true
    }

    /// Lookup an exact `(app_id, screen_fingerprint, intent)` entry, falling back to an
    /// intent match within the same `app_id` when the screen fingerprint drifted slightly.
    pub fn lookup(&self, key: &LocatorCacheKey) -> Option<&LocatorCacheEntry> {
        let canonical = key.canonical_string();
        if let Some(exact) = self.entries.get(&canonical) {
            return Some(exact);
        }
        // Fallback: same app_id + same intent (most recently updated with highest hits)
        self.entries
            .values()
            .filter(|e| e.app_id == key.app_id && e.intent == key.intent)
            .max_by_key(|e| (e.hits + e.heals, e.updated_at_ms))
    }

    /// Record a direct cache hit.
    pub fn record_hit(&mut self, canonical_key: &str) {
        self.telemetry.hits = self.telemetry.hits.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(canonical_key) {
            entry.hits = entry.hits.saturating_add(1);
            entry.updated_at_ms = now_epoch_ms();
        }
    }

    /// Record a cache miss.
    pub fn record_miss(&mut self, canonical_key: Option<&str>) {
        self.telemetry.misses = self.telemetry.misses.saturating_add(1);
        if let Some(k) = canonical_key
            && let Some(entry) = self.entries.get_mut(k)
        {
            entry.misses = entry.misses.saturating_add(1);
            entry.updated_at_ms = now_epoch_ms();
        }
    }

    /// Write back a locally healed locator bundle and bump its immutable entry version.
    pub fn record_heal_writeback(
        &mut self,
        key: LocatorCacheKey,
        updated: LocatorBundle,
    ) -> LocatorCacheEntry {
        let canonical = key.canonical_string();
        let now = now_epoch_ms();
        self.telemetry.healed = self.telemetry.healed.saturating_add(1);
        self.telemetry.writebacks = self.telemetry.writebacks.saturating_add(1);
        let entry = self
            .entries
            .entry(canonical.clone())
            .or_insert_with(|| LocatorCacheEntry {
                key: canonical,
                app_id: key.app_id,
                screen_fingerprint: key.screen_fingerprint,
                intent: key.intent,
                locator: updated.clone(),
                hits: 0,
                heals: 0,
                misses: 0,
                version: 0,
                updated_at_ms: now,
            });
        entry.locator = updated;
        entry.heals = entry.heals.saturating_add(1);
        entry.version = entry.version.saturating_add(1);
        entry.updated_at_ms = now;
        entry.clone()
    }

    /// Invalidate all entries associated with `(app_id, screen_fingerprint)` on unhealable
    /// mid-flow divergence so stale partial state never poisons future runs.
    pub fn invalidate_for_screen(&mut self, app_id: &str, screen_fingerprint: &str) -> usize {
        let app_norm = app_id.trim().to_ascii_lowercase();
        let fp_norm = screen_fingerprint.trim();
        let before = self.entries.len();
        self.entries
            .retain(|_, e| !(e.app_id == app_norm && e.screen_fingerprint == fp_norm));
        let removed = before.saturating_sub(self.entries.len());
        if removed > 0 {
            self.telemetry.invalidations =
                self.telemetry.invalidations.saturating_add(removed as u64);
        }
        removed
    }

    /// Execute 3-tier local self-healing against live [`UiElement`]s:
    /// 1. **Tier 1 (`Exact`)**: exact `ax_id` or exact `role + label` match -> `CacheStatus::Hit`.
    /// 2. **Tier 2 (`SemanticAnchor`)**: fuzzy `role + label` (`>= 0.72`) boosted by `row_anchor` -> `CacheStatus::Healed`.
    /// 3. **Tier 3 (`GeometryFallback`)**: normalized bbox IoU (`>= 0.35`) or center proximity (`<= 0.12`) -> `CacheStatus::Healed`.
    /// 4. **Unresolved**: returns compact [`StepDivergence`] with top-5 ranked candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_and_heal(
        &mut self,
        key: &LocatorCacheKey,
        fallback_bundle: &LocatorBundle,
        elements: &[UiElement],
        screen_w: u32,
        screen_h: u32,
        step_index: usize,
        step_name: &str,
        remaining_steps: usize,
    ) -> HealResolution {
        let observed_fp = compute_structural_fingerprint(Some(&key.app_id), elements);
        let cached = self.lookup(key).cloned();
        let (active_bundle, from_cache) = match cached {
            Some(ref entry) => (entry.locator.clone(), true),
            None => (fallback_bundle.clone(), false),
        };

        let expected_fp = active_bundle.screen_fingerprint.clone();

        // Tier 1: Exact ax_id or exact role + label match.
        if let Some(el) = match_tier1_exact(&active_bundle, elements) {
            let updated =
                LocatorBundle::from_ui_element(el, elements, screen_w, screen_h, Some(observed_fp));
            if from_cache {
                if let Some(ref entry) = cached {
                    self.record_hit(&entry.key);
                }
                return HealResolution {
                    cache_status: CacheStatus::Hit,
                    tier: HealTier::Exact,
                    matched_element: Some(el.clone()),
                    confidence: 1.0,
                    updated_bundle: Some(updated),
                    divergence: None,
                };
            }
            self.record_miss(None);
            return HealResolution {
                cache_status: CacheStatus::Miss,
                tier: HealTier::Exact,
                matched_element: Some(el.clone()),
                confidence: 1.0,
                updated_bundle: Some(updated),
                divergence: None,
            };
        }

        // Tier 2: Semantic / row-anchor fuzzy match.
        if let Some((el, score)) = match_tier2_semantic(&active_bundle, elements, screen_h) {
            let updated = LocatorBundle::from_ui_element(
                el,
                elements,
                screen_w,
                screen_h,
                Some(observed_fp.clone()),
            );
            let write_key = LocatorCacheKey::new(&key.app_id, &observed_fp, &key.intent);
            self.record_heal_writeback(write_key, updated.clone());
            return HealResolution {
                cache_status: CacheStatus::Healed,
                tier: HealTier::SemanticAnchor,
                matched_element: Some(el.clone()),
                confidence: score,
                updated_bundle: Some(updated),
                divergence: None,
            };
        }

        // Tier 3: Geometry fallback (normalized bbox IoU or center proximity).
        if let Some((el, score)) =
            match_tier3_geometry(&active_bundle, elements, screen_w, screen_h)
        {
            let updated = LocatorBundle::from_ui_element(
                el,
                elements,
                screen_w,
                screen_h,
                Some(observed_fp.clone()),
            );
            let write_key = LocatorCacheKey::new(&key.app_id, &observed_fp, &key.intent);
            self.record_heal_writeback(write_key, updated.clone());
            return HealResolution {
                cache_status: CacheStatus::Healed,
                tier: HealTier::GeometryFallback,
                matched_element: Some(el.clone()),
                confidence: score,
                updated_bundle: Some(updated),
                divergence: None,
            };
        }

        // Unresolved: record miss, invalidate stale entry for expected fingerprint, emit StepDivergence.
        self.record_miss(cached.as_ref().map(|e| e.key.as_str()));
        if let Some(ref exp_fp) = expected_fp {
            self.invalidate_for_screen(&key.app_id, exp_fp);
        }

        let top_candidates = rank_candidates(&active_bundle, elements, screen_w, screen_h, 5);
        let fp_sim = expected_fp
            .as_deref()
            .map(|exp| if exp == observed_fp { 1.0 } else { 0.0 });
        let target_desc = active_bundle
            .label
            .as_deref()
            .or(active_bundle.ax_id.as_deref())
            .unwrap_or(&key.intent);
        let handoff_hint = format!(
            "Step {step_index} ({step_name}) could not locate {target_desc:?} after 3-tier local heal; inspect top {} candidate(s) and resume at step {}.",
            top_candidates.len(),
            step_index + 1
        );

        HealResolution {
            cache_status: CacheStatus::Miss,
            tier: HealTier::Unresolved,
            matched_element: None,
            confidence: 0.0,
            updated_bundle: None,
            divergence: Some(StepDivergence {
                step_index,
                step_name: step_name.to_string(),
                phase: DivergencePhase::Action,
                reason: format!(
                    "Locator {target_desc:?} did not match exact, semantic/anchor, or geometry tiers."
                ),
                expected_fingerprint: expected_fp,
                observed_fingerprint: Some(observed_fp),
                fingerprint_similarity: fp_sim,
                top_candidates,
                remaining_steps,
                handoff_hint,
            }),
        }
    }

    /// Serialize this cache to deterministic pure-Rust `.cache.yaml` format (zero YAML crate deps).
    pub fn to_yaml(&self) -> String {
        let mut out = String::new();
        out.push_str("# agent-iphone SemanticLocatorCache (.cache.yaml)\n");
        out.push_str(&format!("schema_version: {}\n", self.schema_version));
        out.push_str("telemetry:\n");
        out.push_str(&format!("  hits: {}\n", self.telemetry.hits));
        out.push_str(&format!("  healed: {}\n", self.telemetry.healed));
        out.push_str(&format!("  misses: {}\n", self.telemetry.misses));
        out.push_str(&format!(
            "  invalidations: {}\n",
            self.telemetry.invalidations
        ));
        out.push_str(&format!("  writebacks: {}\n", self.telemetry.writebacks));
        out.push_str("entries:\n");
        for entry in self.entries.values() {
            out.push_str(&format!("  - key: {}\n", yaml_quote(&entry.key)));
            out.push_str(&format!("    app_id: {}\n", yaml_quote(&entry.app_id)));
            out.push_str(&format!(
                "    screen_fingerprint: {}\n",
                yaml_quote(&entry.screen_fingerprint)
            ));
            out.push_str(&format!("    intent: {}\n", yaml_quote(&entry.intent)));
            out.push_str(&format!("    hits: {}\n", entry.hits));
            out.push_str(&format!("    heals: {}\n", entry.heals));
            out.push_str(&format!("    misses: {}\n", entry.misses));
            out.push_str(&format!("    version: {}\n", entry.version));
            out.push_str(&format!("    updated_at_ms: {}\n", entry.updated_at_ms));
            out.push_str("    locator:\n");
            if let Some(ref v) = entry.locator.ax_id {
                out.push_str(&format!("      ax_id: {}\n", yaml_quote(v)));
            }
            if let Some(ref v) = entry.locator.role {
                out.push_str(&format!("      role: {}\n", yaml_quote(v)));
            }
            if let Some(ref v) = entry.locator.label {
                out.push_str(&format!("      label: {}\n", yaml_quote(v)));
            }
            if let Some(ref v) = entry.locator.row_anchor {
                out.push_str(&format!("      row_anchor: {}\n", yaml_quote(v)));
            }
            if let Some(ref v) = entry.locator.screen_fingerprint {
                out.push_str(&format!("      screen_fingerprint: {}\n", yaml_quote(v)));
            }
            if let Some(b) = entry.locator.normalized_bbox {
                out.push_str(&format!(
                    "      normalized_bbox: [{:.6}, {:.6}, {:.6}, {:.6}]\n",
                    b.x, b.y, b.width, b.height
                ));
            }
        }
        out
    }

    /// Parse either JSON or our pure-Rust `.cache.yaml` representation.
    pub fn parse(raw: &str) -> CoreResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::new());
        }
        if trimmed.starts_with('{') {
            return serde_json::from_str(trimmed).map_err(|e| {
                CoreError::coded("CACHE_PARSE_ERROR", format!("Invalid JSON cache: {e}"))
            });
        }
        parse_cache_yaml(trimmed)
    }

    /// Persist cache atomically (`0600` on Unix, refusing symlinks). Writes `.json` when path
    /// ends with `.json`, otherwise writes `.cache.yaml`.
    pub fn save_to_path(&self, path: &Path) -> CoreResult<()> {
        let bytes = if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            serde_json::to_vec_pretty(self)?
        } else {
            self.to_yaml().into_bytes()
        };
        write_private_atomic_0600(path, &bytes)
    }

    /// Load a cache file from disk (returns an empty cache if file does not exist).
    pub fn load_from_path(path: &Path) -> CoreResult<Self> {
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(CoreError::coded(
                        "UNSAFE_PATH",
                        format!(
                            "Refusing symlink or non-file cache path: {}",
                            path.display()
                        ),
                    ));
                }
                let raw = fs::read_to_string(path)?;
                Self::parse(&raw)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e.into()),
        }
    }
}

/// Compute a deterministic structural screen fingerprint (16-char lowercase hex prefix of SHA-256)
/// over `(bundle_id, sorted interactive/labeled element skeleton)`.
pub fn compute_structural_fingerprint(bundle_id: Option<&str>, elements: &[UiElement]) -> String {
    let mut anchors = extract_screen_anchors(elements);
    anchors.sort();
    anchors.dedup();

    let mut hasher = Sha256::new();
    if let Some(bid) = bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
        hasher.update(bid.to_ascii_lowercase().as_bytes());
    }
    hasher.update(b"\n");
    for a in anchors.iter().take(48) {
        hasher.update(a.as_bytes());
        hasher.update(b"\n");
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Extract normalized anchor strings (`role:id|label`) for fingerprint similarity comparison.
pub fn extract_screen_anchors(elements: &[UiElement]) -> Vec<String> {
    let mut anchors = Vec::new();
    for el in elements {
        let role = normalize_role(&el.role);
        if role == "application" || role == "statusbar" {
            continue;
        }
        let id_or_label = el
            .identifier
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(normalize_nfc)
            .or_else(|| {
                let l = normalize_nfc(&el.label);
                (!l.is_empty()).then_some(l)
            });
        if let Some(tok) = id_or_label {
            // Skip volatile clock strings like "9:41" or "12:30 PM"
            if is_volatile_clock_token(&tok) {
                continue;
            }
            anchors.push(format!("{role}:{}", tok.to_ascii_lowercase()));
        }
    }
    anchors
}

/// Compute Jaccard similarity (`0.0..=1.0`) between two anchor sets.
pub fn fingerprint_similarity(expected_anchors: &[String], observed_anchors: &[String]) -> f64 {
    if expected_anchors.is_empty() && observed_anchors.is_empty() {
        return 1.0;
    }
    let a: BTreeSet<&str> = expected_anchors.iter().map(String::as_str).collect();
    let b: BTreeSet<&str> = observed_anchors.iter().map(String::as_str).collect();
    let inter = a.intersection(&b).count() as f64;
    let union = a.union(&b).count() as f64;
    if union == 0.0 { 1.0 } else { inter / union }
}

/// Unicode NFC-normalized, case-insensitive fuzzy text similarity in `[0.0, 1.0]`.
///
/// Combines exact equality, normalized Levenshtein edit similarity, and character bigram
/// Dice similarity so minor copy drifts, punctuation edits, and CJK/Latin typos match cleanly.
pub fn fuzzy_text_similarity(a: &str, b: &str) -> f64 {
    let na = normalize_nfc(a).to_lowercase();
    let nb = normalize_nfc(b).to_lowercase();
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    if na == nb {
        return 1.0;
    }
    let ac: Vec<char> = na.chars().collect();
    let bc: Vec<char> = nb.chars().collect();
    let max_len = ac.len().max(bc.len()) as f64;
    let dist = levenshtein_chars(&ac, &bc) as f64;
    let lev_sim = (1.0 - dist / max_len).clamp(0.0, 1.0);

    let bigram_sim = char_bigram_dice(&ac, &bc);

    // Substring containment boost when one label is a clean refinement of the other
    let contains_boost = if (na.contains(&nb) || nb.contains(&na)) && ac.len().min(bc.len()) >= 3 {
        let ratio = ac.len().min(bc.len()) as f64 / max_len;
        (0.65 + 0.30 * ratio).min(0.95)
    } else {
        0.0
    };

    lev_sim.max(bigram_sim).max(contains_boost)
}

fn levenshtein_chars(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn char_bigram_dice(a: &[char], b: &[char]) -> f64 {
    if a.len() < 2 || b.len() < 2 {
        return 0.0;
    }
    let mut counts_a: BTreeMap<(char, char), usize> = BTreeMap::new();
    for w in a.windows(2) {
        *counts_a.entry((w[0], w[1])).or_insert(0) += 1;
    }
    let mut overlap = 0usize;
    for w in b.windows(2) {
        if let Some(c) = counts_a.get_mut(&(w[0], w[1]))
            && *c > 0
        {
            *c -= 1;
            overlap += 1;
        }
    }
    (2.0 * overlap as f64) / ((a.len() - 1) + (b.len() - 1)) as f64
}

fn normalize_role(role: &str) -> String {
    role.trim()
        .chars()
        .filter(|c| *c != '_' && *c != '-' && !c.is_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_volatile_clock_token(tok: &str) -> bool {
    let t = tok.trim();
    if t.len() > 8 {
        return false;
    }
    if let Some((hh, mm_rest)) = t.split_once(':') {
        let mm = mm_rest
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(|c: char| !c.is_ascii_digit());
        return (1..=2).contains(&hh.len())
            && hh.chars().all(|c| c.is_ascii_digit())
            && mm.len() == 2
            && mm.chars().all(|c| c.is_ascii_digit());
    }
    false
}

fn find_row_anchor(target: &UiElement, all: &[UiElement], screen_h: u32) -> Option<String> {
    let band_px = ((screen_h as f64) * 0.05).clamp(16.0, 64.0) as i32;
    let ty = target.center.y;
    let mut best: Option<(i32, String)> = None;
    for cand in all {
        if cand.ref_id == target.ref_id {
            continue;
        }
        let label = normalize_nfc(&cand.label);
        if label.is_empty() || label.eq_ignore_ascii_case(target.label.trim()) {
            continue;
        }
        let dy = (cand.center.y - ty).abs();
        if dy <= band_px {
            let dx = (cand.center.x - target.center.x).abs();
            let dist = dy * 2 + dx;
            if best.as_ref().is_none_or(|(d, _)| dist < *d) {
                best = Some((dist, label));
            }
        }
    }
    best.map(|(_, l)| l)
}

fn match_tier1_exact<'a>(
    bundle: &LocatorBundle,
    elements: &'a [UiElement],
) -> Option<&'a UiElement> {
    if let Some(ref ax_id) = bundle.ax_id {
        let want_id = normalize_nfc(ax_id);
        if let Some(found) = elements.iter().find(|el| {
            el.identifier
                .as_deref()
                .is_some_and(|id| normalize_nfc(id) == want_id)
        }) {
            return Some(found);
        }
    }
    if let Some(ref want_label) = bundle.label {
        let want_norm = normalize_nfc(want_label).to_lowercase();
        let want_role = bundle.role.as_deref().map(normalize_role);
        if let Some(found) = elements.iter().find(|el| {
            let lbl_match = normalize_nfc(&el.label).to_lowercase() == want_norm;
            let role_match = want_role
                .as_deref()
                .is_none_or(|r| normalize_role(&el.role) == r);
            lbl_match && role_match
        }) {
            return Some(found);
        }
    }
    None
}

fn match_tier2_semantic<'a>(
    bundle: &LocatorBundle,
    elements: &'a [UiElement],
    screen_h: u32,
) -> Option<(&'a UiElement, f64)> {
    let want_label = bundle.label.as_deref().or(bundle.ax_id.as_deref())?;
    let want_role = bundle.role.as_deref().map(normalize_role);
    let mut best: Option<(&UiElement, f64)> = None;

    for el in elements {
        let label_sim = fuzzy_text_similarity(want_label, &el.label);
        let id_sim = el
            .identifier
            .as_deref()
            .map(|id| fuzzy_text_similarity(want_label, id))
            .unwrap_or(0.0);
        let text_sim = label_sim.max(id_sim);
        if text_sim < 0.55 {
            continue;
        }
        let mut score = text_sim;
        if let Some(ref wr) = want_role {
            if normalize_role(&el.role) == *wr {
                score = (score + 0.08).min(0.99);
            } else {
                score -= 0.06;
            }
        }
        if let Some(ref anchor) = bundle.row_anchor
            && let Some(live_anchor) = find_row_anchor(el, elements, screen_h)
            && fuzzy_text_similarity(anchor, &live_anchor) >= 0.75
        {
            score = (score + 0.15).min(0.99);
        }
        if score >= DEFAULT_SEMANTIC_HEAL_THRESHOLD && best.is_none_or(|(_, s)| score > s) {
            best = Some((el, score));
        }
    }
    best
}

fn match_tier3_geometry<'a>(
    bundle: &LocatorBundle,
    elements: &'a [UiElement],
    screen_w: u32,
    screen_h: u32,
) -> Option<(&'a UiElement, f64)> {
    let target_box = bundle.normalized_bbox?;
    let want_role = bundle.role.as_deref().map(normalize_role);
    let mut best: Option<(&UiElement, f64)> = None;

    for el in elements {
        let Some(cand_box) = NormalizedBbox::from_bounds(el.bounds, screen_w, screen_h) else {
            continue;
        };
        if let Some(ref wr) = want_role
            && !wr.is_empty()
            && normalize_role(&el.role) != *wr
        {
            continue;
        }
        let iou = target_box.iou(&cand_box);
        let dist = target_box.center_distance(&cand_box);
        let score = if iou >= DEFAULT_GEOMETRY_IOU_THRESHOLD {
            (0.60 + 0.35 * iou).min(0.95)
        } else if dist <= DEFAULT_GEOMETRY_CENTER_DIST_MAX {
            (0.65 * (1.0 - dist / DEFAULT_GEOMETRY_CENTER_DIST_MAX)).max(0.50)
        } else {
            continue;
        };
        if best.is_none_or(|(_, s)| score > s) {
            best = Some((el, score));
        }
    }
    best
}

fn rank_candidates(
    bundle: &LocatorBundle,
    elements: &[UiElement],
    screen_w: u32,
    screen_h: u32,
    limit: usize,
) -> Vec<HealCandidate> {
    let mut scored: Vec<HealCandidate> = elements
        .iter()
        .map(|el| {
            let text_score = bundle
                .label
                .as_deref()
                .map(|l| fuzzy_text_similarity(l, &el.label))
                .unwrap_or(0.0);
            let geom_score = bundle
                .normalized_bbox
                .and_then(|tb| {
                    NormalizedBbox::from_bounds(el.bounds, screen_w, screen_h).map(|cb| {
                        tb.iou(&cb)
                            .max((1.0 - tb.center_distance(&cb)).max(0.0) * 0.5)
                    })
                })
                .unwrap_or(0.0);
            let role_bonus = bundle
                .role
                .as_deref()
                .filter(|r| normalize_role(r) == normalize_role(&el.role))
                .map(|_| 0.1)
                .unwrap_or(0.0);
            let total = (text_score * 0.65 + geom_score * 0.35 + role_bonus).clamp(0.0, 1.0);
            let reason = if text_score >= geom_score {
                format!("text_sim={text_score:.2}")
            } else {
                format!("geom_sim={geom_score:.2}")
            };
            HealCandidate {
                ref_id: el.ref_id.clone(),
                role: el.role.clone(),
                label: el.label.clone(),
                identifier: el.identifier.clone(),
                score: (total * 1000.0).round() / 1000.0,
                reason,
                bounds: el.bounds,
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.ref_id.cmp(&b.ref_id))
    });
    scored.truncate(limit);
    scored
}

fn yaml_quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{}\"", s.replace('"', "\\\"")))
}

fn yaml_unquote(s: &str) -> String {
    let t = s.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        serde_json::from_str::<String>(t).unwrap_or_else(|_| t[1..t.len() - 1].to_string())
    } else if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        t[1..t.len() - 1].replace("''", "'")
    } else {
        t.to_string()
    }
}

fn parse_cache_yaml(raw: &str) -> CoreResult<SemanticLocatorCache> {
    let mut cache = SemanticLocatorCache::new();
    let mut section = "";
    let mut current: Option<LocatorCacheEntry> = None;
    let mut in_locator = false;

    let flush_current = |cur: &mut Option<LocatorCacheEntry>, cache: &mut SemanticLocatorCache| {
        if let Some(entry) = cur.take()
            && !entry.key.is_empty()
        {
            cache.entries.insert(entry.key.clone(), entry);
        }
    };

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.bytes().take_while(|&b| b == b' ').count();
        if indent == 0 {
            flush_current(&mut current, &mut cache);
            in_locator = false;
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                match key {
                    "schema_version" => {
                        if let Ok(n) = val.parse::<u32>() {
                            cache.schema_version = n;
                        }
                        section = "";
                    }
                    "telemetry" => section = "telemetry",
                    "entries" => section = "entries",
                    _ => section = "",
                }
            }
            continue;
        }

        match section {
            "telemetry" => {
                if let Some((k, v)) = trimmed.split_once(':') {
                    let n = v.trim().parse::<u64>().unwrap_or(0);
                    match k.trim() {
                        "hits" => cache.telemetry.hits = n,
                        "healed" => cache.telemetry.healed = n,
                        "misses" => cache.telemetry.misses = n,
                        "invalidations" => cache.telemetry.invalidations = n,
                        "writebacks" => cache.telemetry.writebacks = n,
                        _ => {}
                    }
                }
            }
            "entries" => {
                if let Some(rest) = trimmed.strip_prefix("- ") {
                    flush_current(&mut current, &mut cache);
                    in_locator = false;
                    let mut entry = LocatorCacheEntry {
                        key: String::new(),
                        app_id: String::new(),
                        screen_fingerprint: String::new(),
                        intent: String::new(),
                        locator: LocatorBundle::default(),
                        hits: 0,
                        heals: 0,
                        misses: 0,
                        version: 1,
                        updated_at_ms: 0,
                    };
                    if let Some((k, v)) = rest.split_once(':')
                        && k.trim() == "key"
                    {
                        entry.key = yaml_unquote(v);
                    }
                    current = Some(entry);
                } else if let Some(ref mut entry) = current {
                    if indent >= 6 && in_locator {
                        if let Some((k, v)) = trimmed.split_once(':') {
                            let val = v.trim();
                            match k.trim() {
                                "ax_id" => entry.locator.ax_id = Some(yaml_unquote(val)),
                                "role" => entry.locator.role = Some(yaml_unquote(val)),
                                "label" => entry.locator.label = Some(yaml_unquote(val)),
                                "row_anchor" => entry.locator.row_anchor = Some(yaml_unquote(val)),
                                "screen_fingerprint" => {
                                    entry.locator.screen_fingerprint = Some(yaml_unquote(val))
                                }
                                "normalized_bbox" => {
                                    if let Ok(arr) = serde_json::from_str::<[f64; 4]>(val) {
                                        entry.locator.normalized_bbox = Some(NormalizedBbox {
                                            x: arr[0],
                                            y: arr[1],
                                            width: arr[2],
                                            height: arr[3],
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else if let Some((k, v)) = trimmed.split_once(':') {
                        in_locator = false;
                        let val = v.trim();
                        match k.trim() {
                            "key" => entry.key = yaml_unquote(val),
                            "app_id" => entry.app_id = yaml_unquote(val),
                            "screen_fingerprint" => entry.screen_fingerprint = yaml_unquote(val),
                            "intent" => entry.intent = yaml_unquote(val),
                            "hits" => entry.hits = val.parse().unwrap_or(0),
                            "heals" => entry.heals = val.parse().unwrap_or(0),
                            "misses" => entry.misses = val.parse().unwrap_or(0),
                            "version" => entry.version = val.parse().unwrap_or(1),
                            "updated_at_ms" => entry.updated_at_ms = val.parse().unwrap_or(0),
                            "locator" => in_locator = true,
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    flush_current(&mut current, &mut cache);
    Ok(cache)
}

fn write_private_atomic_0600(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!("Refusing to write cache through symlink {}", path.display()),
        ));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("cache");
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_iphone_vision::Point2i;

    #[allow(clippy::too_many_arguments)]
    fn make_el(
        ref_id: &str,
        role: &str,
        label: &str,
        id: Option<&str>,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> UiElement {
        UiElement {
            ref_id: ref_id.to_string(),
            role: role.to_string(),
            identifier: id.map(ToString::to_string),
            label: label.to_string(),
            value: None,
            bounds: Bounds {
                x,
                y,
                width: w,
                height: h,
            },
            center: Point2i {
                x: x + w / 2,
                y: y + h / 2,
            },
            confidence: Some(1.0),
            source: "ax".to_string(),
            coord_source: Some("tree".to_string()),
            enabled: true,
            clickable: true,
            selected: false,
            checked: false,
            expanded: false,
            focused: false,
            hint: None,
            depth: None,
        }
    }

    #[test]
    fn enforces_cacheability_hygiene_rules() {
        assert!(is_cacheable_action("tap", false, false));
        assert!(is_cacheable_action("tapOn", false, false));
        assert!(!is_cacheable_action("assertVisible", false, false));
        assert!(!is_cacheable_action("observe", false, false));
        assert!(!is_cacheable_action("fill_secret", false, false));
        assert!(!is_cacheable_action("tap", true, false));
        assert!(!is_cacheable_action("tap", false, true));
    }

    #[test]
    fn resolves_all_three_heal_tiers_and_emits_divergence_when_unhealable() {
        let mut cache = SemanticLocatorCache::new();
        let elements_v1 = vec![
            make_el("e1", "cell", "Wi-Fi", Some("WIFI_ROW"), 20, 160, 350, 48),
            make_el(
                "e2",
                "button",
                "General Settings",
                Some("GEN_BTN"),
                20,
                240,
                350,
                48,
            ),
        ];
        let fp1 = compute_structural_fingerprint(Some("com.apple.Preferences"), &elements_v1);
        let key = LocatorCacheKey::new("com.apple.Preferences", &fp1, "tap:general settings");
        let bundle = LocatorBundle::from_ui_element(
            &elements_v1[1],
            &elements_v1,
            390,
            844,
            Some(fp1.clone()),
        );
        assert!(cache.upsert(key.clone(), bundle.clone(), "tap", false, false));

        // Tier 1: Exact match -> CacheStatus::Hit
        let r1 = cache.resolve_and_heal(&key, &bundle, &elements_v1, 390, 844, 0, "tapOn", 2);
        assert_eq!(r1.cache_status, CacheStatus::Hit);
        assert_eq!(r1.tier, HealTier::Exact);
        assert_eq!(r1.matched_element.as_ref().unwrap().ref_id, "e2");

        // Tier 2: ID removed and copy slightly changed ("General Settings" -> "General Setting")
        let elements_v2 = vec![
            make_el("e1", "cell", "Wi-Fi", Some("WIFI_ROW"), 20, 160, 350, 48),
            make_el("e2", "button", "General Setting", None, 20, 240, 350, 48),
        ];
        let r2 = cache.resolve_and_heal(&key, &bundle, &elements_v2, 390, 844, 1, "tapOn", 1);
        assert_eq!(r2.cache_status, CacheStatus::Healed);
        assert_eq!(r2.tier, HealTier::SemanticAnchor);
        assert_eq!(r2.matched_element.as_ref().unwrap().ref_id, "e2");

        // Tier 3: Label completely renamed ("Device Info"), same role + normalized bbox
        let elements_v3 = vec![make_el(
            "e9",
            "button",
            "Device Info",
            None,
            22,
            242,
            346,
            46,
        )];
        let r3 = cache.resolve_and_heal(&key, &bundle, &elements_v3, 390, 844, 2, "tapOn", 0);
        assert_eq!(r3.cache_status, CacheStatus::Healed);
        assert_eq!(r3.tier, HealTier::GeometryFallback);
        assert_eq!(r3.matched_element.as_ref().unwrap().ref_id, "e9");

        // Unresolved: completely unrelated screen -> emits compact StepDivergence & invalidates
        let elements_v4 = vec![make_el(
            "e10",
            "switch",
            "Airplane Mode",
            Some("AIRPLANE"),
            300,
            700,
            60,
            32,
        )];
        let r4 = cache.resolve_and_heal(&key, &bundle, &elements_v4, 390, 844, 3, "tapOn", 2);
        assert_eq!(r4.cache_status, CacheStatus::Miss);
        assert_eq!(r4.tier, HealTier::Unresolved);
        let div = r4.divergence.expect("expected StepDivergence");
        assert_eq!(div.step_index, 3);
        assert_eq!(div.remaining_steps, 2);
        assert!(!div.top_candidates.is_empty());
        assert!(cache.telemetry.invalidations >= 1);
    }

    #[test]
    fn roundtrips_yaml_and_json_persistence_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let yaml_path = dir.path().join("login.cache.yaml");
        let json_path = dir.path().join("login.cache.json");

        let mut cache = SemanticLocatorCache::new();
        let key = LocatorCacheKey::new("com.apple.Preferences", "abcd1234ef567890", "tap:general");
        let bundle = LocatorBundle {
            ax_id: Some("GEN_ROW".into()),
            role: Some("cell".into()),
            label: Some("General".into()),
            row_anchor: Some("Display".into()),
            normalized_bbox: Some(NormalizedBbox {
                x: 0.05,
                y: 0.25,
                width: 0.90,
                height: 0.06,
            }),
            screen_fingerprint: Some("abcd1234ef567890".into()),
        };
        assert!(cache.upsert(key.clone(), bundle, "tap", false, false));
        cache.record_hit(&key.canonical_string());

        cache.save_to_path(&yaml_path).unwrap();
        cache.save_to_path(&json_path).unwrap();

        let from_yaml = SemanticLocatorCache::load_from_path(&yaml_path).unwrap();
        let from_json = SemanticLocatorCache::load_from_path(&json_path).unwrap();
        assert_eq!(from_yaml.len(), 1);
        assert_eq!(from_json.len(), 1);
        assert_eq!(from_yaml.telemetry.hits, 1);
        let entry = from_yaml.lookup(&key).unwrap();
        assert_eq!(entry.locator.ax_id.as_deref(), Some("GEN_ROW"));
        assert_eq!(entry.locator.row_anchor.as_deref(), Some("Display"));
        assert!(entry.locator.normalized_bbox.is_some());
    }
}
