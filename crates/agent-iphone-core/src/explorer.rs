//! Autonomous bounded BFS UI Explorer and semantic [`ScreenHistory`] with
//! deterministic screen fingerprinting, loop/oscillation detection, bundle
//! confinement, and strict risky-element filtering.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

use agent_iphone_protocol::AxScreen;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::CoreResult;
use crate::lifecycle::now_epoch_ms;
use crate::policy::ControlPolicy;
use crate::service::{ObserveOptions, PhoneAction, PhoneClient, PhoneObservation};

/// Default ring-buffer capacity for [`ScreenHistory`].
pub const DEFAULT_SCREEN_HISTORY_CAPACITY: usize = 64;

/// Built-in risky keyword denylist filtered out during autonomous UI exploration.
pub const EXPLORER_RISKY_KEYWORDS: &[&str] = &[
    "delete",
    "remove",
    "logout",
    "log out",
    "sign out",
    "signout",
    "pay",
    "buy",
    "purchase",
    "send",
    "transfer",
    "reset",
    "erase",
    "삭제",
    "결제",
    "송금",
    "탈퇴",
    "로그아웃",
    "초기화",
];

const INTERACTIVE_ROLES: &[&str] = &[
    "button",
    "cell",
    "link",
    "tab",
    "tab_bar",
    "menu_item",
    "switch",
    "checkbox",
];

/// Deterministic semantic fingerprint of a mobile UI screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenFingerprint {
    pub signature_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title_hint: Option<String>,
    pub element_count: usize,
    pub interactive_count: usize,
    pub top_anchors: Vec<String>,
}

impl ScreenFingerprint {
    /// Compute a deterministic fingerprint from a normalized [`AxScreen`].
    pub fn from_ax_screen(screen: &AxScreen) -> Self {
        let bundle_id = screen
            .apps
            .first()
            .and_then(|a| a.bundle_id.clone())
            .or_else(|| {
                screen
                    .elements
                    .iter()
                    .find(|e| e.role == "application")
                    .and_then(|e| e.identifier.clone())
            });

        let mut anchors: Vec<String> = Vec::new();
        let mut interactive_count = 0usize;
        let mut title_hint: Option<String> = None;

        for el in &screen.elements {
            if el.role == "application" {
                continue;
            }
            let is_interactive = is_interactive_role_or_traits(&el.role, &el.traits);
            if is_interactive {
                interactive_count += 1;
            }
            let label = el
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    el.identifier
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                });
            if let Some(text) = label {
                if title_hint.is_none()
                    && matches!(
                        el.role.as_str(),
                        "heading" | "navigation_bar" | "static_text"
                    )
                {
                    title_hint = Some(text.to_string());
                }
                anchors.push(format!("{}:{}", el.role, text));
            }
        }

        if title_hint.is_none() {
            title_hint = screen
                .apps
                .first()
                .and_then(|a| a.name.clone())
                .or_else(|| {
                    screen
                        .elements
                        .iter()
                        .find(|e| e.role != "application")
                        .and_then(|e| e.label.clone())
                });
        }

        Self::finalize(
            bundle_id,
            title_hint,
            screen.elements.len(),
            interactive_count,
            anchors,
        )
    }

    /// Compute a deterministic fingerprint from `PhoneClient::read` JSON output.
    pub fn from_read_json(read_val: &Value) -> Self {
        let bundle_id = read_val
            .get("apps")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().find_map(|a| {
                    a.get("bundle_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                })
            })
            .or_else(|| {
                read_val
                    .get("elements")
                    .and_then(Value::as_array)
                    .and_then(|arr| {
                        arr.iter().find_map(|el| {
                            if el.get("role").and_then(Value::as_str) == Some("application") {
                                el.get("identifier")
                                    .and_then(Value::as_str)
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .map(String::from)
                            } else {
                                None
                            }
                        })
                    })
            });

        let elements = read_val
            .get("elements")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let mut anchors = Vec::new();
        let mut interactive_count = 0usize;
        let mut title_hint: Option<String> = None;

        for el in &elements {
            let role = el.get("role").and_then(Value::as_str).unwrap_or("other");
            if role == "application" {
                continue;
            }
            let traits: Vec<String> = el
                .get("traits")
                .and_then(Value::as_array)
                .map(|t| {
                    t.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            if is_interactive_role_or_traits(role, &traits) {
                interactive_count += 1;
            }
            let label = el
                .get("label")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    el.get("identifier")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                });
            if let Some(text) = label {
                if title_hint.is_none()
                    && matches!(role, "heading" | "navigation_bar" | "static_text")
                {
                    title_hint = Some(text.to_string());
                }
                anchors.push(format!("{role}:{text}"));
            }
        }

        if title_hint.is_none() {
            title_hint = read_val
                .get("apps")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|a| a.get("name"))
                .and_then(Value::as_str)
                .map(String::from)
                .or_else(|| {
                    elements.iter().find_map(|el| {
                        if el.get("role").and_then(Value::as_str) == Some("application") {
                            return None;
                        }
                        el.get("label")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(String::from)
                    })
                });
        }

        Self::finalize(
            bundle_id,
            title_hint,
            elements.len(),
            interactive_count,
            anchors,
        )
    }

    /// Compute a deterministic fingerprint from a [`PhoneObservation`].
    pub fn from_observation(obs: &PhoneObservation, bundle_id: Option<String>) -> Self {
        let mut anchors = Vec::new();
        let mut interactive_count = 0usize;
        let mut title_hint = None;
        for el in &obs.elements {
            let role = el.role.as_str();
            if is_interactive_role_or_traits(role, &[]) {
                interactive_count += 1;
            }
            let trimmed = el.label.trim();
            if !trimmed.is_empty() {
                if title_hint.is_none() {
                    title_hint = Some(trimmed.to_string());
                }
                anchors.push(format!("{role}:{trimmed}"));
            }
        }
        Self::finalize(
            bundle_id,
            title_hint,
            obs.element_count,
            interactive_count,
            anchors,
        )
    }

    fn finalize(
        bundle_id: Option<String>,
        title_hint: Option<String>,
        element_count: usize,
        interactive_count: usize,
        mut anchors: Vec<String>,
    ) -> Self {
        anchors.sort();
        anchors.dedup();

        let mut hasher = Sha256::new();
        hasher.update(bundle_id.as_deref().unwrap_or("").as_bytes());
        hasher.update(b"\n");
        for a in &anchors {
            hasher.update(a.as_bytes());
            hasher.update(b"\n");
        }
        let digest = hasher.finalize();
        let signature_hex: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
        let top_anchors = anchors.into_iter().take(8).collect();

        Self {
            signature_hex,
            bundle_id,
            title_hint,
            element_count,
            interactive_count,
            top_anchors,
        }
    }
}

/// Directed navigation transition edge between two observed screen signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenTransition {
    pub from_sig: String,
    pub to_sig: String,
    pub action_summary: String,
    pub timestamp_ms: u64,
}

/// Classification of a detected navigation loop or stuck UI state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopKind {
    StuckSameScreen,
    OscillatingPair,
}

/// Diagnostic payload emitted when [`ScreenHistory::detect_stuck_or_loop`] triggers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopDiagnosis {
    pub kind: LoopKind,
    pub repeated_signatures: Vec<String>,
    pub repetitions: usize,
    pub summary: String,
}

#[derive(Default)]
struct ScreenHistoryInner {
    screens: VecDeque<ScreenFingerprint>,
    transitions: VecDeque<ScreenTransition>,
}

/// Thread-safe bounded ring buffer tracking visited screens and transitions.
pub struct ScreenHistory {
    capacity: usize,
    inner: Mutex<ScreenHistoryInner>,
}

impl Default for ScreenHistory {
    fn default() -> Self {
        Self::new(DEFAULT_SCREEN_HISTORY_CAPACITY)
    }
}

impl ScreenHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(4),
            inner: Mutex::new(ScreenHistoryInner::default()),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Record a visited [`ScreenFingerprint`] into the ring buffer.
    pub fn record_screen(&self, fp: ScreenFingerprint) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.screens.len() >= self.capacity {
            g.screens.pop_front();
        }
        g.screens.push_back(fp);
    }

    /// Record a directed transition edge between two screen signatures.
    pub fn record_transition(
        &self,
        from_sig: impl Into<String>,
        to_sig: impl Into<String>,
        action_summary: impl Into<String>,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.transitions.len() >= self.capacity * 2 {
            g.transitions.pop_front();
        }
        g.transitions.push_back(ScreenTransition {
            from_sig: from_sig.into(),
            to_sig: to_sig.into(),
            action_summary: action_summary.into(),
            timestamp_ms: now_epoch_ms(),
        });
    }

    pub fn screens(&self) -> Vec<ScreenFingerprint> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.screens.iter().cloned().collect()
    }

    pub fn transitions(&self) -> Vec<ScreenTransition> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.transitions.iter().cloned().collect()
    }

    pub fn len(&self) -> usize {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.screens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Detect stuck state (same screen repeated >= 3 consecutive times) or
    /// ping-pong oscillation (`A -> B -> A -> B`).
    pub fn detect_stuck_or_loop(&self) -> Option<LoopDiagnosis> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let len = g.screens.len();
        if len < 3 {
            return None;
        }

        // 1. Check >= 3 consecutive identical screen signatures.
        let last_sig = &g.screens[len - 1].signature_hex;
        let mut consecutive = 0usize;
        for fp in g.screens.iter().rev() {
            if &fp.signature_hex == last_sig {
                consecutive += 1;
            } else {
                break;
            }
        }
        if consecutive >= 3 {
            return Some(LoopDiagnosis {
                kind: LoopKind::StuckSameScreen,
                repeated_signatures: vec![last_sig.clone()],
                repetitions: consecutive,
                summary: format!(
                    "Screen {last_sig} repeated {consecutive} consecutive times without state change."
                ),
            });
        }

        // 2. Check A -> B -> A -> B oscillation in the latest 4 entries.
        if len >= 4 {
            let s0 = &g.screens[len - 4].signature_hex;
            let s1 = &g.screens[len - 3].signature_hex;
            let s2 = &g.screens[len - 2].signature_hex;
            let s3 = &g.screens[len - 1].signature_hex;
            if s0 == s2 && s1 == s3 && s0 != s1 {
                return Some(LoopDiagnosis {
                    kind: LoopKind::OscillatingPair,
                    repeated_signatures: vec![s0.clone(), s1.clone()],
                    repetitions: 2,
                    summary: format!(
                        "Detected A->B->A->B navigation oscillation between {s0} and {s1}."
                    ),
                });
            }
        }

        None
    }
}

/// Configuration options for [`UiExplorer::explore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExploreOptions {
    pub max_steps: usize,
    pub max_depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confinement_bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    #[serde(default)]
    pub step_delay_ms: u64,
}

impl Default for ExploreOptions {
    fn default() -> Self {
        Self {
            max_steps: 20,
            max_depth: 4,
            confinement_bundle_id: None,
            session_key: None,
            step_delay_ms: 0,
        }
    }
}

/// A unique screen discovered during exploration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenNode {
    pub fingerprint: ScreenFingerprint,
    pub depth: usize,
    pub visit_count: usize,
    pub discovered_interactive_labels: Vec<String>,
}

/// An interactive element intentionally skipped because it matched safety / risky-action rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedRiskyElement {
    pub screen_sig: String,
    pub label: String,
    pub role: String,
    pub reason: String,
}

/// Aggregate exploration coverage statistics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageSummary {
    pub steps_executed: usize,
    pub unique_screens: usize,
    pub total_transitions: usize,
    pub actions_attempted: usize,
    pub risky_elements_skipped: usize,
    pub max_depth_reached: usize,
    pub boundary_escapes: usize,
}

/// Complete report returned by [`UiExplorer::explore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplorationReport {
    pub visited_screens: Vec<ScreenNode>,
    pub transitions: Vec<ScreenTransition>,
    pub skipped_risky_elements: Vec<SkippedRiskyElement>,
    pub coverage_summary: CoverageSummary,
    pub loop_warnings: Vec<LoopDiagnosis>,
}

#[derive(Debug, Clone)]
struct CandidateElement {
    key: String,
    label: String,
    identifier: Option<String>,
    role: String,
}

/// Autonomous bounded BFS / frontier UI explorer with strict safety filtering.
#[derive(Debug, Default)]
pub struct UiExplorer {
    extra_risky_keywords: Vec<String>,
}

impl UiExplorer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_extra_risky_keywords(mut self, keywords: Vec<String>) -> Self {
        self.extra_risky_keywords = keywords;
        self
    }

    /// Check whether an element label or identifier is risky and must be skipped during
    /// autonomous exploration.
    pub fn classify_risky_element(
        &self,
        policy: &ControlPolicy,
        label: &str,
        identifier: Option<&str>,
    ) -> Option<String> {
        let lower_label = label.to_lowercase();
        let lower_id = identifier.unwrap_or("").to_lowercase();

        // 1. Check ControlPolicy risky label rules.
        if policy.check_target_label_risk(Some(label), false).is_err() {
            return Some("policy_risky_label".to_string());
        }

        // 2. Check autonomous explorer destructive / auth denylist.
        for kw in EXPLORER_RISKY_KEYWORDS {
            let k = kw.to_lowercase();
            if lower_label.contains(&k) || lower_id.contains(&k) {
                return Some(format!("risky_keyword:{kw}"));
            }
        }
        for kw in &self.extra_risky_keywords {
            let k = kw.trim().to_lowercase();
            if !k.is_empty() && (lower_label.contains(&k) || lower_id.contains(&k)) {
                return Some(format!("custom_risky_keyword:{kw}"));
            }
        }

        None
    }

    /// Explore the foreground UI via bounded BFS / frontier traversal.
    pub async fn explore(
        &self,
        client: &PhoneClient,
        opts: ExploreOptions,
    ) -> CoreResult<ExplorationReport> {
        let history = ScreenHistory::new(
            opts.max_steps
                .saturating_mul(2)
                .max(DEFAULT_SCREEN_HISTORY_CAPACITY),
        );
        let mut nodes: HashMap<String, ScreenNode> = HashMap::new();
        let mut node_order: Vec<String> = Vec::new();
        let mut tried_by_screen: HashMap<String, HashSet<String>> = HashMap::new();
        let mut skipped_seen: HashSet<(String, String)> = HashSet::new();
        let mut skipped_risky: Vec<SkippedRiskyElement> = Vec::new();
        let mut loop_warnings: Vec<LoopDiagnosis> = Vec::new();
        let mut nav_stack: Vec<String> = Vec::new();
        let mut depth_by_sig: HashMap<String, usize> = HashMap::new();

        let mut steps_executed = 0usize;
        let mut actions_attempted = 0usize;
        let mut max_depth_reached = 0usize;
        let mut boundary_escapes = 0usize;

        let max_steps = opts.max_steps.max(1);

        // Initial snapshot.
        let (mut current_fp, mut current_candidates) = self.snapshot_screen(client, &opts).await?;
        history.record_screen(current_fp.clone());
        depth_by_sig.insert(current_fp.signature_hex.clone(), 0);
        self.upsert_node(
            &mut nodes,
            &mut node_order,
            &current_fp,
            0,
            &current_candidates,
        );

        for _ in 0..max_steps {
            let cur_sig = current_fp.signature_hex.clone();
            let cur_depth = *depth_by_sig.get(&cur_sig).unwrap_or(&0);
            max_depth_reached = max_depth_reached.max(cur_depth);

            // Safety: Bundle confinement check.
            if let Some(ref allowed_bundle) = opts.confinement_bundle_id
                && let Some(ref actual_bundle) = current_fp.bundle_id
                && !actual_bundle.eq_ignore_ascii_case(allowed_bundle)
            {
                boundary_escapes += 1;
                let _ = self.escape_to_confinement(client, &opts).await;
                let (next_fp, next_cands) = self.snapshot_screen(client, &opts).await?;
                history.record_transition(
                    &cur_sig,
                    &next_fp.signature_hex,
                    format!("boundary:relaunch:{allowed_bundle}"),
                );
                history.record_screen(next_fp.clone());
                let next_depth = *depth_by_sig
                    .entry(next_fp.signature_hex.clone())
                    .or_insert(0);
                self.upsert_node(
                    &mut nodes,
                    &mut node_order,
                    &next_fp,
                    next_depth,
                    &next_cands,
                );
                current_fp = next_fp;
                current_candidates = next_cands;
                steps_executed += 1;
                continue;
            }

            // Filter risky candidates on this screen and record skipped ones once per screen.
            let mut safe_candidates = Vec::new();
            for cand in &current_candidates {
                if let Some(reason) = self.classify_risky_element(
                    client.policy(),
                    &cand.label,
                    cand.identifier.as_deref(),
                ) {
                    if skipped_seen.insert((cur_sig.clone(), cand.key.clone())) {
                        skipped_risky.push(SkippedRiskyElement {
                            screen_sig: cur_sig.clone(),
                            label: cand.label.clone(),
                            role: cand.role.clone(),
                            reason,
                        });
                    }
                } else {
                    safe_candidates.push(cand.clone());
                }
            }

            // Check loop/stuck detection.
            if let Some(diag) = history.detect_stuck_or_loop() {
                if loop_warnings.last() != Some(&diag) {
                    loop_warnings.push(diag);
                }
                // Try backing out if we have history on the nav stack, else stop exploring stuck loop.
                if let Some(_prev_sig) = nav_stack.pop() {
                    let _ = self.navigate_back(client, &opts).await;
                    let (next_fp, next_cands) = self.snapshot_screen(client, &opts).await?;
                    history.record_transition(&cur_sig, &next_fp.signature_hex, "loop_escape:back");
                    history.record_screen(next_fp.clone());
                    current_fp = next_fp;
                    current_candidates = next_cands;
                    steps_executed += 1;
                    continue;
                } else {
                    break;
                }
            }

            // Pick next unexplored safe candidate if within max_depth.
            let tried = tried_by_screen.entry(cur_sig.clone()).or_default();
            let next_candidate = if cur_depth < opts.max_depth {
                safe_candidates
                    .iter()
                    .find(|c| !tried.contains(&c.key))
                    .cloned()
            } else {
                None
            };

            if let Some(cand) = next_candidate {
                tried.insert(cand.key.clone());
                actions_attempted += 1;
                let tap_action = PhoneAction {
                    action: Some("tap".into()),
                    label: Some(cand.label.clone()),
                    session_key: opts.session_key.clone(),
                    ..Default::default()
                };
                let act_res = client.act(&tap_action).await;
                if opts.step_delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(opts.step_delay_ms)).await;
                }
                let (next_fp, next_cands) = self.snapshot_screen(client, &opts).await?;
                let action_summary = match act_res {
                    Ok(_) => format!("tap:{}", cand.label),
                    Err(e) => format!("tap_failed:{}:{}", cand.label, e.code()),
                };
                history.record_transition(&cur_sig, &next_fp.signature_hex, action_summary);
                history.record_screen(next_fp.clone());

                let next_sig = next_fp.signature_hex.clone();
                if next_sig != cur_sig {
                    nav_stack.push(cur_sig.clone());
                }
                let next_depth = *depth_by_sig
                    .entry(next_sig)
                    .or_insert_with(|| cur_depth.saturating_add(1));
                max_depth_reached = max_depth_reached.max(next_depth);
                self.upsert_node(
                    &mut nodes,
                    &mut node_order,
                    &next_fp,
                    next_depth,
                    &next_cands,
                );

                current_fp = next_fp;
                current_candidates = next_cands;
                steps_executed += 1;
            } else if let Some(_parent_sig) = nav_stack.pop() {
                // Current screen exhausted or at max_depth: backtrack to explore parent frontier.
                actions_attempted += 1;
                let _ = self.navigate_back(client, &opts).await;
                if opts.step_delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(opts.step_delay_ms)).await;
                }
                let (next_fp, next_cands) = self.snapshot_screen(client, &opts).await?;
                history.record_transition(&cur_sig, &next_fp.signature_hex, "back");
                history.record_screen(next_fp.clone());
                let next_depth = *depth_by_sig
                    .entry(next_fp.signature_hex.clone())
                    .or_insert(0);
                self.upsert_node(
                    &mut nodes,
                    &mut node_order,
                    &next_fp,
                    next_depth,
                    &next_cands,
                );
                current_fp = next_fp;
                current_candidates = next_cands;
                steps_executed += 1;
            } else {
                // Frontier completely exhausted.
                break;
            }
        }

        let visited_screens: Vec<ScreenNode> = node_order
            .into_iter()
            .filter_map(|sig| nodes.remove(&sig))
            .collect();
        let transitions = history.transitions();
        let coverage_summary = CoverageSummary {
            steps_executed,
            unique_screens: visited_screens.len(),
            total_transitions: transitions.len(),
            actions_attempted,
            risky_elements_skipped: skipped_risky.len(),
            max_depth_reached,
            boundary_escapes,
        };

        Ok(ExplorationReport {
            visited_screens,
            transitions,
            skipped_risky_elements: skipped_risky,
            coverage_summary,
            loop_warnings,
        })
    }

    fn upsert_node(
        &self,
        nodes: &mut HashMap<String, ScreenNode>,
        order: &mut Vec<String>,
        fp: &ScreenFingerprint,
        depth: usize,
        candidates: &[CandidateElement],
    ) {
        let sig = fp.signature_hex.clone();
        let labels: Vec<String> = candidates.iter().map(|c| c.label.clone()).collect();
        if let Some(existing) = nodes.get_mut(&sig) {
            existing.visit_count += 1;
            existing.depth = existing.depth.min(depth);
            for lbl in labels {
                if !existing.discovered_interactive_labels.contains(&lbl) {
                    existing.discovered_interactive_labels.push(lbl);
                }
            }
        } else {
            order.push(sig.clone());
            nodes.insert(
                sig,
                ScreenNode {
                    fingerprint: fp.clone(),
                    depth,
                    visit_count: 1,
                    discovered_interactive_labels: labels,
                },
            );
        }
    }

    async fn snapshot_screen(
        &self,
        client: &PhoneClient,
        opts: &ExploreOptions,
    ) -> CoreResult<(ScreenFingerprint, Vec<CandidateElement>)> {
        if let Ok(read_val) = client.read(false, false, false, false, Some(1500)).await {
            let fp = ScreenFingerprint::from_read_json(&read_val);
            let candidates = extract_candidates_from_read(&read_val);
            return Ok((fp, candidates));
        }

        let obs = client
            .observe(&ObserveOptions {
                include_image: false,
                session_key: opts.session_key.clone(),
                ..Default::default()
            })
            .await?;
        let fp = ScreenFingerprint::from_observation(&obs, None);
        let candidates = obs
            .elements
            .iter()
            .filter(|e| !e.label.trim().is_empty())
            .map(|e| CandidateElement {
                key: format!("{}:{}", e.role, e.label.trim()),
                label: e.label.trim().to_string(),
                identifier: e.identifier.clone(),
                role: e.role.clone(),
            })
            .collect();
        Ok((fp, candidates))
    }

    async fn navigate_back(
        &self,
        client: &PhoneClient,
        opts: &ExploreOptions,
    ) -> CoreResult<Value> {
        client
            .act(&PhoneAction {
                action: Some("swipe".into()),
                direction: Some("back".into()),
                session_key: opts.session_key.clone(),
                ..Default::default()
            })
            .await
    }

    async fn escape_to_confinement(
        &self,
        client: &PhoneClient,
        opts: &ExploreOptions,
    ) -> CoreResult<()> {
        let _ = client
            .act(&PhoneAction {
                action: Some("home".into()),
                session_key: opts.session_key.clone(),
                ..Default::default()
            })
            .await;
        if let Some(ref bid) = opts.confinement_bundle_id {
            let _ = client
                .act(&PhoneAction {
                    action: Some("launch_app".into()),
                    bundle_id: Some(bid.clone()),
                    session_key: opts.session_key.clone(),
                    ..Default::default()
                })
                .await;
        }
        Ok(())
    }
}

fn is_interactive_role_or_traits(role: &str, traits: &[String]) -> bool {
    let low = role.to_ascii_lowercase();
    if INTERACTIVE_ROLES.iter().any(|&r| r == low) {
        return true;
    }
    traits.iter().any(|t| {
        let tl = t.to_ascii_lowercase();
        tl == "button" || tl == "clickable" || tl == "link"
    })
}

fn extract_candidates_from_read(read_val: &Value) -> Vec<CandidateElement> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let Some(elements) = read_val.get("elements").and_then(Value::as_array) else {
        return out;
    };
    for el in elements {
        let role = el.get("role").and_then(Value::as_str).unwrap_or("other");
        if role == "application" {
            continue;
        }
        let enabled = el.get("enabled").and_then(Value::as_bool).unwrap_or(true);
        let on_screen = el.get("on_screen").and_then(Value::as_bool).unwrap_or(true);
        if !enabled || !on_screen {
            continue;
        }
        let traits: Vec<String> = el
            .get("traits")
            .and_then(Value::as_array)
            .map(|t| {
                t.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        if !is_interactive_role_or_traits(role, &traits) {
            continue;
        }
        let label = el
            .get("label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let identifier = el
            .get("identifier")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let Some(lbl) = label else {
            continue;
        };
        let key = format!("{role}:{lbl}");
        if seen.insert(key.clone()) {
            out.push(CandidateElement {
                key,
                label: lbl.to_string(),
                identifier,
                role: role.to_string(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{MockPhoneBackend, PhoneBackend};
    use agent_iphone_protocol::{
        AppInfoEntry, AxAppInfo, AxElement, AxRect, DiscoveredDevice, FileDomain, FileTransport,
        HardwareButton, IconEntry, PhysicalDeviceInfo, RecordingStatus, SyslogEntry, SyslogFilter,
        SyslogStatus,
    };
    use async_trait::async_trait;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use tokio::sync::Mutex as AsyncMutex;

    fn make_screen(bundle: &str, title: &str, buttons: &[(&str, f64)]) -> AxScreen {
        let mut elements = vec![
            AxElement {
                id: "app".into(),
                role: "application".into(),
                label: Some(title.into()),
                value: None,
                identifier: Some(bundle.into()),
                hint: None,
                frame: Some(AxRect {
                    x: 0.0,
                    y: 0.0,
                    w: 393.0,
                    h: 852.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 0,
                pid: 1,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            },
            AxElement {
                id: "hdr".into(),
                role: "heading".into(),
                label: Some(title.into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 16.0,
                    y: 44.0,
                    w: 360.0,
                    h: 32.0,
                }),
                traits: vec![],
                enabled: true,
                selected: false,
                focused: false,
                parent: Some("app".into()),
                depth: 1,
                pid: 1,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            },
        ];
        for (i, (lbl, y)) in buttons.iter().enumerate() {
            elements.push(AxElement {
                id: format!("btn_{i}"),
                role: "button".into(),
                label: Some((*lbl).to_string()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 20.0,
                    y: *y,
                    w: 350.0,
                    h: 44.0,
                }),
                traits: vec!["button".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: Some("app".into()),
                depth: 1,
                pid: 1,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
        }
        let count = elements.len();
        AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some(title.into()),
                pid: 1,
                bundle_id: Some(bundle.into()),
            }],
            elements,
            element_count: count,
        }
    }

    /// Stateful multi-screen mock backend simulating Settings -> General / Display,
    /// with a dangerous "Delete Account" button that must NEVER be tapped!
    struct StatefulSettingsMock {
        inner: MockPhoneBackend,
        current_screen: AsyncMutex<&'static str>,
        tapped_delete: Arc<std::sync::atomic::AtomicBool>,
    }

    impl StatefulSettingsMock {
        fn new() -> Self {
            Self {
                inner: MockPhoneBackend::default(),
                current_screen: AsyncMutex::new("home"),
                tapped_delete: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            }
        }

        async fn current_ax(&self) -> AxScreen {
            match *self.current_screen.lock().await {
                "general" => make_screen(
                    "com.apple.Preferences",
                    "General",
                    &[("About", 150.0), ("Erase All Content", 250.0)],
                ),
                "about" => make_screen("com.apple.Preferences", "About", &[]),
                "display" => make_screen("com.apple.Preferences", "Display", &[]),
                _ => make_screen(
                    "com.apple.Preferences",
                    "Settings",
                    &[
                        ("General", 150.0),
                        ("Display", 250.0),
                        ("Delete Account", 350.0),
                        ("Sign Out", 450.0),
                    ],
                ),
            }
        }
    }

    #[async_trait]
    impl PhoneBackend for StatefulSettingsMock {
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
            self.inner.status().await
        }
        async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
            self.inner.screenshot(jpeg).await
        }
        async fn list_apps(
            &self,
            h: bool,
            i: bool,
            q: Option<&str>,
        ) -> CoreResult<Vec<AppInfoEntry>> {
            self.inner.list_apps(h, i, q).await
        }
        async fn launch_app(
            &self,
            bid: &str,
            args: &[String],
            k: bool,
            env: Option<&HashMap<String, String>>,
        ) -> CoreResult<u32> {
            *self.current_screen.lock().await = "home";
            self.inner.launch_app(bid, args, k, env).await
        }
        async fn terminate_app(&self, bid: &str) -> CoreResult<Vec<u32>> {
            self.inner.terminate_app(bid).await
        }
        async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
            self.inner.icons().await
        }
        async fn rotate(&self, dir: &str) -> CoreResult<String> {
            self.inner.rotate(dir).await
        }
        async fn tap(&self, _hx: u16, hy: u16) -> CoreResult<()> {
            let py = (f64::from(hy) / 65535.0) * 852.0;
            let mut cur = self.current_screen.lock().await;
            match *cur {
                "home" => {
                    if (140.0..200.0).contains(&py) {
                        *cur = "general";
                    } else if (240.0..300.0).contains(&py) {
                        *cur = "display";
                    } else if py >= 340.0 {
                        self.tapped_delete
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                "general" => {
                    if (140.0..200.0).contains(&py) {
                        *cur = "about";
                    } else if py >= 240.0 {
                        self.tapped_delete
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                _ => {}
            }
            Ok(())
        }
        async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
            self.tap(hx, hy).await
        }
        async fn long_press(&self, hx: u16, hy: u16, _hold: f64) -> CoreResult<()> {
            self.tap(hx, hy).await
        }
        async fn drag(
            &self,
            x1: u16,
            _y1: u16,
            x2: u16,
            _y2: u16,
            _d: f64,
            _s: usize,
        ) -> CoreResult<()> {
            // Left-edge swipe back pops one level.
            if x1 < 5000 && x2 > 30000 {
                let mut cur = self.current_screen.lock().await;
                *cur = match *cur {
                    "about" => "general",
                    "general" | "display" => "home",
                    _ => "home",
                };
            }
            Ok(())
        }
        async fn pinch(
            &self,
            cx: u16,
            cy: u16,
            s: f64,
            r: f64,
            d: f64,
            st: usize,
        ) -> CoreResult<()> {
            self.inner.pinch(cx, cy, s, r, d, st).await
        }
        async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
            self.inner.type_text(t, m, c, s).await
        }
        async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
            self.inner.press_key(k, c).await
        }
        async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
            self.inner.press_button(b, h).await
        }
        async fn keep_awake_pulse(&self) -> CoreResult<()> {
            Ok(())
        }
        async fn sleep_hid_and_display(&self) -> CoreResult<()> {
            Ok(())
        }
        async fn display_status(&self) -> CoreResult<Value> {
            self.inner.display_status().await
        }
        async fn read_ax(
            &self,
            _m: Option<Duration>,
            _f: bool,
            _o: bool,
            _r: bool,
        ) -> CoreResult<(u64, AxScreen)> {
            Ok((1, self.current_ax().await))
        }
        async fn push_file(
            &self,
            l: &Path,
            r: &str,
            d: FileDomain,
            i: Option<&str>,
            t: FileTransport,
        ) -> CoreResult<u64> {
            self.inner.push_file(l, r, d, i, t).await
        }
        async fn pull_file(
            &self,
            r: &str,
            l: &Path,
            o: bool,
            d: FileDomain,
            i: Option<&str>,
            t: FileTransport,
        ) -> CoreResult<u64> {
            self.inner.pull_file(r, l, o, d, i, t).await
        }
        async fn syslog_start(&self, p: Option<u32>) -> CoreResult<SyslogStatus> {
            self.inner.syslog_start(p).await
        }
        async fn syslog_read(&self, f: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
            self.inner.syslog_read(f).await
        }
        async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
            self.inner.syslog_stop().await
        }
        async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
            self.inner.syslog_status().await
        }
        async fn record_start(
            &self,
            p: PathBuf,
            d: i64,
            r: u16,
            m: Option<f64>,
        ) -> CoreResult<RecordingStatus> {
            self.inner.record_start(p, d, r, m).await
        }
        async fn record_stop(&self) -> CoreResult<RecordingStatus> {
            self.inner.record_stop().await
        }
        async fn record_status(&self) -> CoreResult<RecordingStatus> {
            self.inner.record_status().await
        }
    }

    #[test]
    fn screen_history_detects_stuck_and_oscillating_loops() {
        let hist = ScreenHistory::new(16);
        let fp_a = ScreenFingerprint::from_ax_screen(&make_screen(
            "com.example.app",
            "Screen A",
            &[("Next", 100.0)],
        ));
        let fp_b = ScreenFingerprint::from_ax_screen(&make_screen(
            "com.example.app",
            "Screen B",
            &[("Back", 100.0)],
        ));

        // 3 consecutive A -> StuckSameScreen
        hist.record_screen(fp_a.clone());
        hist.record_screen(fp_a.clone());
        assert!(hist.detect_stuck_or_loop().is_none());
        hist.record_screen(fp_a.clone());
        let stuck = hist.detect_stuck_or_loop().expect("should detect stuck");
        assert_eq!(stuck.kind, LoopKind::StuckSameScreen);
        assert_eq!(stuck.repetitions, 3);

        // A -> B -> A -> B -> OscillatingPair
        let osc = ScreenHistory::new(16);
        osc.record_screen(fp_a.clone());
        osc.record_screen(fp_b.clone());
        osc.record_screen(fp_a.clone());
        osc.record_screen(fp_b.clone());
        let diag = osc
            .detect_stuck_or_loop()
            .expect("should detect A->B->A->B oscillation");
        assert_eq!(diag.kind, LoopKind::OscillatingPair);
    }

    #[tokio::test]
    async fn explorer_traverses_multiple_screens_and_skips_risky_buttons() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(StatefulSettingsMock::new());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(backend.clone(), policy).with_runtime_dir(dir.path().to_path_buf());

        let report = UiExplorer::new()
            .explore(
                &client,
                ExploreOptions {
                    max_steps: 15,
                    max_depth: 3,
                    confinement_bundle_id: Some("com.apple.Preferences".into()),
                    session_key: None,
                    step_delay_ms: 0,
                },
            )
            .await
            .unwrap();

        // Must have visited Settings, General, About, and Display (4 unique screens)!
        assert_eq!(report.coverage_summary.unique_screens, 4);
        assert!(
            !backend
                .tapped_delete
                .load(std::sync::atomic::Ordering::SeqCst),
            "Explorer must NEVER tap Delete Account / Sign Out / Erase buttons"
        );
        // Verify risky buttons were recorded as skipped.
        assert!(
            report
                .skipped_risky_elements
                .iter()
                .any(|s| s.label == "Delete Account")
        );
        assert!(
            report
                .skipped_risky_elements
                .iter()
                .any(|s| s.label == "Sign Out")
        );
        assert!(
            report
                .skipped_risky_elements
                .iter()
                .any(|s| s.label == "Erase All Content")
        );
        assert!(!report.transitions.is_empty());
    }

    #[tokio::test]
    async fn explorer_detects_loop_on_static_screen() {
        let dir = tempfile::tempdir().unwrap();
        // Default MockPhoneBackend never changes screens on tap, so tapping buttons
        // repeatedly produces >= 3 consecutive identical fingerprints -> loop warning!
        let backend = Arc::new(MockPhoneBackend::default());
        {
            let mut scr = backend.ax_screen.lock().await;
            scr.elements.push(AxElement {
                id: "btn_extra".into(),
                role: "button".into(),
                label: Some("Bluetooth".into()),
                value: None,
                identifier: None,
                hint: None,
                frame: Some(AxRect {
                    x: 16.0,
                    y: 260.0,
                    w: 361.0,
                    h: 44.0,
                }),
                traits: vec!["button".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: Some("app00001".into()),
                depth: 1,
                pid: 1001,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            });
            scr.element_count = scr.elements.len();
        }
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(backend, policy).with_runtime_dir(dir.path().to_path_buf());

        let report = UiExplorer::new()
            .explore(
                &client,
                ExploreOptions {
                    max_steps: 10,
                    max_depth: 2,
                    confinement_bundle_id: None,
                    session_key: None,
                    step_delay_ms: 0,
                },
            )
            .await
            .unwrap();

        assert_eq!(report.coverage_summary.unique_screens, 1);
        assert!(
            report
                .loop_warnings
                .iter()
                .any(|w| w.kind == LoopKind::StuckSameScreen),
            "expected StuckSameScreen loop warning on non-responsive screen"
        );
    }
}
