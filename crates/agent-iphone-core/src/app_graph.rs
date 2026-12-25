//! Pure-Rust flat-JSONL [`AppGraph`] (screen transition graph with BFS shortest-path
//! navigation) and dual-tier procedural [`MemoryStore`] (per-app failure tips &
//! verified parameterized shortcuts).
//!
//! Zero SQLite or C-FFI dependencies; persists atomically with `0600` permissions
//! and rejects symlinks.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;
use crate::security_binding::dhash_hamming_distance;
use crate::trajectory::TrajectoryStep;

/// Default maximum 64-bit dHash Hamming distance for clustering visually identical screens.
pub const DEFAULT_GRAPH_DHASH_CLUSTER_BITS: u32 = 6;

/// A screen state node inside [`AppGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphScreenNode {
    pub bundle_id: String,
    pub screen_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dhash_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<String>,
    #[serde(default = "default_one_u64")]
    pub visit_count: u64,
    #[serde(default)]
    pub last_seen_ms: u64,
}

const fn default_one_u64() -> u64 {
    1
}

/// Directed transition edge `(bundle_id, from_screen) --[action_sig]--> to_screen`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEdge {
    pub bundle_id: String,
    pub from_screen: String,
    pub action_sig: String,
    pub to_screen: String,
    #[serde(default)]
    pub success_count: u64,
    #[serde(default)]
    pub fail_count: u64,
    #[serde(default)]
    pub median_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub durations_sample: Vec<u64>,
    #[serde(default)]
    pub last_seen_ms: u64,
}

impl GraphEdge {
    pub fn success_rate(&self) -> f64 {
        let total = self.success_count + self.fail_count;
        if total == 0 {
            return 0.0;
        }
        self.success_count as f64 / total as f64
    }
}

/// Tagged record stored line-by-line in flat JSONL `app_graph.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AppGraphRecord {
    Node(GraphScreenNode),
    Edge(GraphEdge),
}

/// Frequent multi-step path mined from [`AppGraph`] as a shortcut candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinedShortcutCandidate {
    pub bundle_id: String,
    pub start_screen: String,
    pub end_screen: String,
    pub actions: Vec<String>,
    pub min_support: u64,
    pub avg_success_rate: f64,
}

/// Pure-Rust flat-JSONL screen transition graph.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AppGraph {
    pub nodes: BTreeMap<(String, String), GraphScreenNode>,
    pub edges: BTreeMap<(String, String, String, String), GraphEdge>,
}

impl AppGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Record or merge a screen node.
    pub fn record_node(&mut self, mut node: GraphScreenNode) {
        let bid = node.bundle_id.trim().to_ascii_lowercase();
        let hash = node.screen_hash.trim().to_string();
        if bid.is_empty() || hash.is_empty() {
            return;
        }
        node.bundle_id = bid.clone();
        node.screen_hash = hash.clone();
        if node.last_seen_ms == 0 {
            node.last_seen_ms = now_epoch_ms();
        }
        match self.nodes.get_mut(&(bid.clone(), hash.clone())) {
            Some(existing) => {
                existing.visit_count = existing.visit_count.saturating_add(node.visit_count.max(1));
                existing.last_seen_ms = existing.last_seen_ms.max(node.last_seen_ms);
                if existing.title_hint.is_none() {
                    existing.title_hint = node.title_hint;
                }
                if existing.dhash_hex.is_none() {
                    existing.dhash_hex = node.dhash_hex;
                }
                if existing.anchors.is_empty() {
                    existing.anchors = node.anchors;
                }
            }
            None => {
                self.nodes.insert((bid, hash), node);
            }
        }
    }

    /// Cluster a candidate screen against existing nodes in the same bundle using exact
    /// `screen_hash` or perceptual `dhash_hex` Hamming distance (`<= max_hamming`).
    pub fn find_similar_screen(
        &self,
        bundle_id: &str,
        screen_hash: &str,
        dhash_hex: Option<&str>,
        max_hamming: u32,
    ) -> Option<String> {
        let bid = bundle_id.trim().to_ascii_lowercase();
        if self
            .nodes
            .contains_key(&(bid.clone(), screen_hash.to_string()))
        {
            return Some(screen_hash.to_string());
        }
        let want_dhash = dhash_hex?;
        let mut best: Option<(u32, String)> = None;
        for ((node_bid, node_hash), node) in &self.nodes {
            if node_bid != &bid {
                continue;
            }
            if let Some(ref existing_dhash) = node.dhash_hex
                && let Some(dist) = dhash_hamming_distance(want_dhash, existing_dhash)
                && dist <= max_hamming
                && best.as_ref().is_none_or(|(d, _)| dist < *d)
            {
                best = Some((dist, node_hash.clone()));
            }
        }
        best.map(|(_, h)| h)
    }

    /// Record a directed transition `(bundle_id, from_screen) --[action_sig]--> to_screen`.
    pub fn record_transition(
        &mut self,
        bundle_id: &str,
        from_screen: &str,
        action_sig: &str,
        to_screen: &str,
        ok: bool,
        duration_ms: u64,
    ) {
        let bid = bundle_id.trim().to_ascii_lowercase();
        let from = from_screen.trim().to_string();
        let to = to_screen.trim().to_string();
        let sig = action_sig.trim().to_string();
        if bid.is_empty() || from.is_empty() || to.is_empty() || sig.is_empty() {
            return;
        }
        let now = now_epoch_ms();
        self.record_node(GraphScreenNode {
            bundle_id: bid.clone(),
            screen_hash: from.clone(),
            title_hint: None,
            dhash_hex: None,
            anchors: Vec::new(),
            visit_count: 1,
            last_seen_ms: now,
        });
        self.record_node(GraphScreenNode {
            bundle_id: bid.clone(),
            screen_hash: to.clone(),
            title_hint: None,
            dhash_hex: None,
            anchors: Vec::new(),
            visit_count: 1,
            last_seen_ms: now,
        });

        let key = (bid.clone(), from.clone(), sig.clone(), to.clone());
        let edge = self.edges.entry(key).or_insert_with(|| GraphEdge {
            bundle_id: bid,
            from_screen: from,
            action_sig: sig,
            to_screen: to,
            success_count: 0,
            fail_count: 0,
            median_ms: duration_ms,
            durations_sample: Vec::new(),
            last_seen_ms: now,
        });
        if ok {
            edge.success_count = edge.success_count.saturating_add(1);
        } else {
            edge.fail_count = edge.fail_count.saturating_add(1);
        }
        if edge.durations_sample.len() >= 32 {
            edge.durations_sample.remove(0);
        }
        edge.durations_sample.push(duration_ms);
        edge.median_ms = compute_median_u64(&edge.durations_sample);
        edge.last_seen_ms = now;
    }

    /// Find the shortest verified path (BFS over edges with `success_count > 0`) from
    /// `from_screen` to `to_screen` within `bundle_id`.
    pub fn shortest_path(
        &self,
        bundle_id: &str,
        from_screen: &str,
        to_screen: &str,
    ) -> Option<Vec<GraphEdge>> {
        let bid = bundle_id.trim().to_ascii_lowercase();
        let start = from_screen.trim();
        let goal = to_screen.trim();
        if start.is_empty() || goal.is_empty() {
            return None;
        }
        if start == goal {
            return Some(Vec::new());
        }

        let mut adj: HashMap<&str, Vec<&GraphEdge>> = HashMap::new();
        for edge in self.edges.values() {
            if edge.bundle_id == bid && edge.success_count > 0 {
                adj.entry(edge.from_screen.as_str()).or_default().push(edge);
            }
        }
        // Prefer more reliable / faster edges when breaking BFS ties.
        for list in adj.values_mut() {
            list.sort_by(|a, b| {
                b.success_count
                    .cmp(&a.success_count)
                    .then_with(|| a.median_ms.cmp(&b.median_ms))
                    .then_with(|| a.action_sig.cmp(&b.action_sig))
            });
        }

        let mut visited: HashSet<&str> = HashSet::new();
        let mut parent: HashMap<&str, (&str, &GraphEdge)> = HashMap::new();
        let mut queue: VecDeque<&str> = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);

        while let Some(curr) = queue.pop_front() {
            if let Some(outgoing) = adj.get(curr) {
                for &edge in outgoing {
                    let next = edge.to_screen.as_str();
                    if visited.insert(next) {
                        parent.insert(next, (curr, edge));
                        if next == goal {
                            let mut path = Vec::new();
                            let mut cursor = goal;
                            while let Some(&(prev, via)) = parent.get(cursor) {
                                path.push(via.clone());
                                cursor = prev;
                            }
                            path.reverse();
                            return Some(path);
                        }
                        queue.push_back(next);
                    }
                }
            }
        }

        None
    }

    /// Mine frequent multi-step paths (`min_len..=max_len`) with at least `min_support`
    /// successful traversals per edge.
    pub fn mine_frequent_paths(
        &self,
        bundle_id: &str,
        min_len: usize,
        max_len: usize,
        min_support: u64,
    ) -> Vec<MinedShortcutCandidate> {
        let bid = bundle_id.trim().to_ascii_lowercase();
        let min_l = min_len.max(2);
        let max_l = max_len.max(min_l).min(6);
        let mut adj: HashMap<&str, Vec<&GraphEdge>> = HashMap::new();
        for edge in self.edges.values() {
            if edge.bundle_id == bid
                && edge.success_count >= min_support
                && edge.from_screen != edge.to_screen
            {
                adj.entry(edge.from_screen.as_str()).or_default().push(edge);
            }
        }

        let mut out = Vec::new();
        let mut starts: Vec<&str> = adj.keys().copied().collect();
        starts.sort_unstable();
        for start in starts {
            let mut stack: Vec<(&str, Vec<&GraphEdge>, HashSet<&str>)> = Vec::new();
            let mut init_seen = HashSet::new();
            init_seen.insert(start);
            stack.push((start, Vec::new(), init_seen));

            while let Some((curr, path, seen)) = stack.pop() {
                if path.len() >= min_l {
                    let support = path.iter().map(|e| e.success_count).min().unwrap_or(0);
                    let avg_sr =
                        path.iter().map(|e| e.success_rate()).sum::<f64>() / path.len() as f64;
                    out.push(MinedShortcutCandidate {
                        bundle_id: bid.clone(),
                        start_screen: start.to_string(),
                        end_screen: curr.to_string(),
                        actions: path.iter().map(|e| e.action_sig.clone()).collect(),
                        min_support: support,
                        avg_success_rate: (avg_sr * 1000.0).round() / 1000.0,
                    });
                }
                if path.len() >= max_l {
                    continue;
                }
                if let Some(edges) = adj.get(curr) {
                    for &edge in edges {
                        if !seen.contains(edge.to_screen.as_str()) {
                            let mut next_path = path.clone();
                            next_path.push(edge);
                            let mut next_seen = seen.clone();
                            next_seen.insert(edge.to_screen.as_str());
                            stack.push((edge.to_screen.as_str(), next_path, next_seen));
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| {
            b.min_support
                .cmp(&a.min_support)
                .then_with(|| b.actions.len().cmp(&a.actions.len()))
        });
        out.truncate(20);
        out
    }

    /// Index a sequence of recorded [`TrajectoryStep`]s into this [`AppGraph`].
    pub fn index_trajectory_steps(&mut self, steps: &[TrajectoryStep]) -> usize {
        let mut added = 0usize;
        let mut last_screen: Option<String> = None;
        for step in steps {
            if step.flag_secure == Some(true) || step.method.contains("fill_secret") {
                continue;
            }
            let Some(bundle) = step
                .foreground_app
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let from_screen = step
                .pre_observation_id
                .clone()
                .or_else(|| last_screen.clone())
                .unwrap_or_else(|| format!("{bundle}:root"));
            let to_screen = step
                .observation_id
                .clone()
                .unwrap_or_else(|| from_screen.clone());

            let action_sig = summarize_step_action_sig(step);
            if !action_sig.is_empty() {
                self.record_transition(
                    bundle,
                    &from_screen,
                    &action_sig,
                    &to_screen,
                    step.ok,
                    step.duration_ms,
                );
                added += 1;
            }
            last_screen = Some(to_screen);
        }
        added
    }

    /// Append all in-memory records to a flat JSONL file (`0600`, refusing symlinks).
    pub fn append_records_to_jsonl(path: &Path, records: &[AppGraphRecord]) -> CoreResult<()> {
        reject_symlink(path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(path)?;
        for rec in records {
            let line = serde_json::to_string(rec)?;
            writeln!(file, "{line}")?;
        }
        file.sync_all()?;
        Ok(())
    }

    /// Load and merge all records from a flat JSONL graph file (returns empty graph if missing).
    pub fn load_from_jsonl(path: &Path) -> CoreResult<Self> {
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(CoreError::coded(
                        "UNSAFE_PATH",
                        format!(
                            "Refusing symlink or non-file graph path: {}",
                            path.display()
                        ),
                    ));
                }
                let reader = BufReader::new(File::open(path)?);
                let mut graph = Self::new();
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(rec) = serde_json::from_str::<AppGraphRecord>(trimmed) {
                        match rec {
                            AppGraphRecord::Node(node) => graph.record_node(node),
                            AppGraphRecord::Edge(edge) => {
                                let key = (
                                    edge.bundle_id.trim().to_ascii_lowercase(),
                                    edge.from_screen.trim().to_string(),
                                    edge.action_sig.trim().to_string(),
                                    edge.to_screen.trim().to_string(),
                                );
                                match graph.edges.get_mut(&key) {
                                    Some(existing) => {
                                        existing.success_count = existing
                                            .success_count
                                            .saturating_add(edge.success_count);
                                        existing.fail_count =
                                            existing.fail_count.saturating_add(edge.fail_count);
                                        existing.last_seen_ms =
                                            existing.last_seen_ms.max(edge.last_seen_ms);
                                        for d in edge.durations_sample {
                                            if existing.durations_sample.len() >= 32 {
                                                existing.durations_sample.remove(0);
                                            }
                                            existing.durations_sample.push(d);
                                        }
                                        if !existing.durations_sample.is_empty() {
                                            existing.median_ms =
                                                compute_median_u64(&existing.durations_sample);
                                        }
                                    }
                                    None => {
                                        graph.edges.insert(key, edge);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(graph)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e.into()),
        }
    }

    /// Atomically compact this graph to flat JSONL (`0600`, refusing symlinks), eliminating
    /// duplicate log lines from prior appends.
    pub fn compact_jsonl(&self, path: &Path) -> CoreResult<()> {
        let mut buf = Vec::new();
        for node in self.nodes.values() {
            let line = serde_json::to_string(&AppGraphRecord::Node(node.clone()))?;
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
        }
        for edge in self.edges.values() {
            let line = serde_json::to_string(&AppGraphRecord::Edge(edge.clone()))?;
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
        }
        write_private_atomic_0600(path, &buf)
    }

    /// Filter nodes and edges for a single `bundle_id` (or all if `None`).
    pub fn summary_for_bundle(&self, bundle_id: Option<&str>) -> Value {
        let filter = bundle_id.map(|b| b.trim().to_ascii_lowercase());
        let nodes: Vec<&GraphScreenNode> = self
            .nodes
            .values()
            .filter(|n| filter.as_deref().is_none_or(|f| n.bundle_id == f))
            .collect();
        let edges: Vec<&GraphEdge> = self
            .edges
            .values()
            .filter(|e| filter.as_deref().is_none_or(|f| e.bundle_id == f))
            .collect();
        serde_json::json!({
            "bundle_id": filter,
            "node_count": nodes.len(),
            "edge_count": edges.len(),
            "nodes": nodes,
            "edges": edges,
        })
    }
}

/// Tier 1 procedural memory: per-app operational lesson or quirk mined from runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppTip {
    pub id: String,
    pub bundle_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_fingerprint: Option<String>,
    pub category: String,
    pub lesson: String,
    pub confidence: f64,
    #[serde(default)]
    pub hit_count: u64,
    #[serde(default)]
    pub updated_at_ms: u64,
}

/// Atomic step description inside a reusable [`AppShortcut`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutStep {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub args: BTreeMap<String, String>,
}

/// Tier 2 procedural memory: verified parameterized multi-step shortcut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppShortcut {
    pub name: String,
    pub bundle_id: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precondition_fingerprint: Option<String>,
    pub format: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<ShortcutStep>,
    #[serde(default)]
    pub success_count: u64,
    #[serde(default)]
    pub fail_count: u64,
    #[serde(default)]
    pub demoted: bool,
    #[serde(default)]
    pub updated_at_ms: u64,
}

impl AppShortcut {
    pub fn success_rate(&self) -> f64 {
        let total = self.success_count + self.fail_count;
        if total == 0 {
            return 1.0;
        }
        self.success_count as f64 / total as f64
    }
}

/// Compact read-only hints surfaced to an agent for the active `(bundle_id, screen_fingerprint)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryHints {
    pub bundle_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_fingerprint: Option<String>,
    pub tips: Vec<AppTip>,
    pub shortcuts: Vec<AppShortcut>,
}

/// Dual-tier procedural memory store holding per-app tips and reusable shortcuts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStore {
    pub schema_version: u32,
    #[serde(default)]
    pub tips: Vec<AppTip>,
    #[serde(default)]
    pub shortcuts: Vec<AppShortcut>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self {
            schema_version: 1,
            tips: Vec::new(),
            shortcuts: Vec::new(),
        }
    }

    /// Add or deduplicate a tip for `(bundle_id, lesson)`.
    pub fn add_tip(&mut self, mut tip: AppTip) {
        tip.bundle_id = tip.bundle_id.trim().to_ascii_lowercase();
        if tip.updated_at_ms == 0 {
            tip.updated_at_ms = now_epoch_ms();
        }
        if tip.id.trim().is_empty() {
            tip.id = format!("tip-{}", self.tips.len() + 1);
        }
        if let Some(existing) = self.tips.iter_mut().find(|t| {
            t.bundle_id == tip.bundle_id && t.lesson.trim().eq_ignore_ascii_case(tip.lesson.trim())
        }) {
            existing.hit_count = existing.hit_count.saturating_add(1);
            existing.confidence = existing.confidence.max(tip.confidence);
            existing.updated_at_ms = tip.updated_at_ms;
            return;
        }
        self.tips.push(tip);
    }

    /// Add or replace a named shortcut.
    pub fn add_shortcut(&mut self, mut shortcut: AppShortcut) {
        shortcut.bundle_id = shortcut.bundle_id.trim().to_ascii_lowercase();
        if shortcut.updated_at_ms == 0 {
            shortcut.updated_at_ms = now_epoch_ms();
        }
        if let Some(existing) = self
            .shortcuts
            .iter_mut()
            .find(|s| s.name == shortcut.name && s.bundle_id == shortcut.bundle_id)
        {
            *existing = shortcut;
        } else {
            self.shortcuts.push(shortcut);
        }
    }

    /// Record replay success/failure for a shortcut and demote stale shortcuts whose
    /// success rate decays below 50% after at least 3 runs.
    pub fn record_shortcut_outcome(&mut self, name: &str, ok: bool) -> bool {
        let Some(sc) = self.shortcuts.iter_mut().find(|s| s.name == name) else {
            return false;
        };
        if ok {
            sc.success_count = sc.success_count.saturating_add(1);
        } else {
            sc.fail_count = sc.fail_count.saturating_add(1);
        }
        sc.updated_at_ms = now_epoch_ms();
        let total = sc.success_count + sc.fail_count;
        sc.demoted = total >= 3 && sc.success_rate() < 0.5;
        true
    }

    /// Query top tips and non-demoted shortcuts matching `bundle_id` and optional `screen_fingerprint`.
    pub fn query_for_screen(
        &self,
        bundle_id: &str,
        screen_fingerprint: Option<&str>,
        max_tips: usize,
        max_shortcuts: usize,
    ) -> MemoryHints {
        let bid = bundle_id.trim().to_ascii_lowercase();
        let mut tips: Vec<AppTip> = self
            .tips
            .iter()
            .filter(|t| t.bundle_id == bid)
            .cloned()
            .collect();
        tips.sort_by(|a, b| {
            let a_fp =
                screen_fingerprint.is_some_and(|fp| a.screen_fingerprint.as_deref() == Some(fp));
            let b_fp =
                screen_fingerprint.is_some_and(|fp| b.screen_fingerprint.as_deref() == Some(fp));
            b_fp.cmp(&a_fp)
                .then_with(|| {
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.hit_count.cmp(&a.hit_count))
        });
        tips.truncate(max_tips);

        let mut shortcuts: Vec<AppShortcut> = self
            .shortcuts
            .iter()
            .filter(|s| s.bundle_id == bid && !s.demoted)
            .cloned()
            .collect();
        shortcuts.sort_by(|a, b| {
            let a_fp = screen_fingerprint
                .is_some_and(|fp| a.precondition_fingerprint.as_deref() == Some(fp));
            let b_fp = screen_fingerprint
                .is_some_and(|fp| b.precondition_fingerprint.as_deref() == Some(fp));
            b_fp.cmp(&a_fp)
                .then_with(|| {
                    b.success_rate()
                        .partial_cmp(&a.success_rate())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.success_count.cmp(&a.success_count))
        });
        shortcuts.truncate(max_shortcuts);

        MemoryHints {
            bundle_id: bid,
            screen_fingerprint: screen_fingerprint.map(ToString::to_string),
            tips,
            shortcuts,
        }
    }

    /// Deterministically mine operational tips from a trajectory (no-ops, retries, error recoveries).
    pub fn mine_tips_from_trajectory(&mut self, steps: &[TrajectoryStep]) -> Vec<AppTip> {
        let mut mined = Vec::new();
        for pair in steps.windows(2) {
            let prev = &pair[0];
            let next = &pair[1];
            if prev.flag_secure == Some(true) || next.flag_secure == Some(true) {
                continue;
            }
            let Some(bundle) = prev
                .foreground_app
                .as_deref()
                .or(next.foreground_app.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };

            if !prev.ok && next.ok {
                let err_code = prev.error_code.as_deref().unwrap_or("UNKNOWN_ERROR");
                let tip = AppTip {
                    id: format!("mined-recovery-{}", prev.seq),
                    bundle_id: bundle.to_ascii_lowercase(),
                    app_version: None,
                    screen_fingerprint: prev.pre_observation_id.clone(),
                    category: "retry".to_string(),
                    lesson: format!(
                        "After `{}` failed with `{err_code}`, `{}` recovered cleanly.",
                        prev.method, next.method
                    ),
                    confidence: 0.78,
                    hit_count: 1,
                    updated_at_ms: now_epoch_ms(),
                };
                self.add_tip(tip.clone());
                mined.push(tip);
            } else if prev.ok && prev.screen_changed == Some(false) && prev.method.contains("tap") {
                let tip = AppTip {
                    id: format!("mined-noop-{}", prev.seq),
                    bundle_id: bundle.to_ascii_lowercase(),
                    app_version: None,
                    screen_fingerprint: prev.pre_observation_id.clone(),
                    category: "quirk".to_string(),
                    lesson: format!(
                        "Step {} (`{}`) produced no screen change; verify element focus or scroll before tapping.",
                        prev.seq, prev.method
                    ),
                    confidence: 0.70,
                    hit_count: 1,
                    updated_at_ms: now_epoch_ms(),
                };
                self.add_tip(tip.clone());
                mined.push(tip);
            }
        }
        mined
    }

    pub fn save_json(&self, path: &Path) -> CoreResult<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        write_private_atomic_0600(path, &bytes)
    }

    pub fn load_json(path: &Path) -> CoreResult<Self> {
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(CoreError::coded(
                        "UNSAFE_PATH",
                        format!(
                            "Refusing symlink or non-file memory store path: {}",
                            path.display()
                        ),
                    ));
                }
                let raw = fs::read_to_string(path)?;
                let store: Self = serde_json::from_str(&raw)?;
                Ok(store)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e.into()),
        }
    }
}

/// Default local directory for procedural memory (`memory.json`) and transition graph (`app_graph.jsonl`).
pub fn default_memory_dir() -> PathBuf {
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-iphone")
        .join("memory")
}

fn summarize_step_action_sig(step: &TrajectoryStep) -> String {
    let method = step.method.trim();
    if method.is_empty()
        || matches!(
            method,
            "observe" | "read" | "status" | "capabilities" | "control_lock"
        )
    {
        return String::new();
    }
    let target = step
        .resolved_target
        .as_ref()
        .and_then(|v| {
            v.get("label")
                .or_else(|| v.get("identifier"))
                .or_else(|| v.get("ref"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            step.request
                .get("label")
                .or_else(|| step.request.get("identifier"))
                .or_else(|| step.request.get("bundle_id"))
                .or_else(|| step.request.get("direction"))
                .or_else(|| step.request.get("key"))
                .and_then(Value::as_str)
        });
    match target.map(str::trim).filter(|s| !s.is_empty()) {
        Some(t) => format!("{method}:{t}"),
        None => method.to_string(),
    }
}

fn compute_median_u64(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2
    }
}

fn reject_symlink(path: &Path) -> CoreResult<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!("Refusing symlink path {}", path.display()),
        ));
    }
    Ok(())
}

fn write_private_atomic_0600(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    reject_symlink(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("memory");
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
    let write_res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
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

    #[test]
    fn app_graph_bfs_shortest_path_and_jsonl_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let jsonl = dir.path().join("app_graph.jsonl");

        let mut g = AppGraph::new();
        g.record_transition(
            "com.apple.Preferences",
            "home",
            "tap:General",
            "general",
            true,
            120,
        );
        g.record_transition(
            "com.apple.Preferences",
            "general",
            "tap:About",
            "about",
            true,
            90,
        );
        g.record_transition(
            "com.apple.Preferences",
            "home",
            "tap:Wi-Fi",
            "wifi",
            true,
            110,
        );
        g.record_transition(
            "com.apple.Preferences",
            "wifi",
            "tap:General",
            "general",
            true,
            140,
        );
        // Failed direct edge should be ignored by shortest_path
        g.record_transition(
            "com.apple.Preferences",
            "home",
            "tap:BrokenAbout",
            "about",
            false,
            50,
        );

        let path = g
            .shortest_path("com.apple.Preferences", "home", "about")
            .expect("expected shortest path");
        assert_eq!(path.len(), 2);
        assert_eq!(path[0].action_sig, "tap:General");
        assert_eq!(path[1].action_sig, "tap:About");

        // Append twice, then load and compact
        let recs: Vec<AppGraphRecord> = g
            .edges
            .values()
            .cloned()
            .map(AppGraphRecord::Edge)
            .collect();
        AppGraph::append_records_to_jsonl(&jsonl, &recs).unwrap();
        AppGraph::append_records_to_jsonl(&jsonl, &recs).unwrap();

        let reloaded = AppGraph::load_from_jsonl(&jsonl).unwrap();
        assert_eq!(reloaded.edge_count(), 5);
        reloaded.compact_jsonl(&jsonl).unwrap();
        let compacted = AppGraph::load_from_jsonl(&jsonl).unwrap();
        assert_eq!(compacted.edge_count(), 5);
    }

    #[test]
    fn memory_store_tracks_tips_shortcuts_and_demotes_stale_shortcuts() {
        let dir = tempfile::tempdir().unwrap();
        let mem_path = dir.path().join("memory.json");

        let mut store = MemoryStore::new();
        store.add_tip(AppTip {
            id: "t1".into(),
            bundle_id: "com.apple.Preferences".into(),
            app_version: None,
            screen_fingerprint: Some("fp_root".into()),
            category: "navigation".into(),
            lesson: "Scroll slightly down to reveal Developer menu.".into(),
            confidence: 0.9,
            hit_count: 2,
            updated_at_ms: 100,
        });
        store.add_shortcut(AppShortcut {
            name: "open_about".into(),
            bundle_id: "com.apple.Preferences".into(),
            description: "Open General -> About".into(),
            params: vec![],
            precondition_fingerprint: Some("fp_root".into()),
            format: "yaml".into(),
            body: "- tapOn: \"General\"\n- tapOn: \"About\"\n".into(),
            steps: vec![
                ShortcutStep {
                    action: "tapOn".into(),
                    target: Some("General".into()),
                    args: BTreeMap::new(),
                },
                ShortcutStep {
                    action: "tapOn".into(),
                    target: Some("About".into()),
                    args: BTreeMap::new(),
                },
            ],
            success_count: 2,
            fail_count: 0,
            demoted: false,
            updated_at_ms: 100,
        });

        let hints = store.query_for_screen("com.apple.Preferences", Some("fp_root"), 3, 3);
        assert_eq!(hints.tips.len(), 1);
        assert_eq!(hints.shortcuts.len(), 1);

        // 3 consecutive failures drop success_rate to 2/5 = 0.4 < 0.5 -> demoted!
        store.record_shortcut_outcome("open_about", false);
        store.record_shortcut_outcome("open_about", false);
        store.record_shortcut_outcome("open_about", false);
        let hints_after = store.query_for_screen("com.apple.Preferences", Some("fp_root"), 3, 3);
        assert!(hints_after.shortcuts.is_empty());

        store.save_json(&mem_path).unwrap();
        let loaded = MemoryStore::load_json(&mem_path).unwrap();
        assert_eq!(loaded.tips.len(), 1);
        assert_eq!(loaded.shortcuts.len(), 1);
        assert!(loaded.shortcuts[0].demoted);
    }

    #[test]
    fn mines_frequent_paths_and_dhash_clusters() {
        let mut g = AppGraph::new();
        g.record_node(GraphScreenNode {
            bundle_id: "com.example.app".into(),
            screen_hash: "s1".into(),
            title_hint: Some("Home".into()),
            dhash_hex: Some("0000000000000000".into()),
            anchors: vec![],
            visit_count: 1,
            last_seen_ms: 10,
        });
        assert_eq!(
            g.find_similar_screen(
                "com.example.app",
                "s1_variant",
                Some("0000000000000003"),
                DEFAULT_GRAPH_DHASH_CLUSTER_BITS
            )
            .as_deref(),
            Some("s1")
        );

        for _ in 0..3 {
            g.record_transition("com.example.app", "s1", "tap:Search", "s2", true, 50);
            g.record_transition("com.example.app", "s2", "tap:Filter", "s3", true, 60);
        }
        let mined = g.mine_frequent_paths("com.example.app", 2, 4, 2);
        assert!(!mined.is_empty());
        assert_eq!(mined[0].actions, vec!["tap:Search", "tap:Filter"]);
    }
}
