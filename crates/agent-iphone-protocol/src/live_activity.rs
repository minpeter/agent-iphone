//! Structured iOS Live Activity & Dynamic Island (System Aperture) reader (`C3.6`).
//!
//! Extracts active Dynamic Island pills (compact, minimal, expanded) and Lock Screen /
//! Notification Center Live Activity platters from [`AxScreen`], excludes static status-bar
//! indicators (clock, Wi-Fi, cellular, battery), collects interactive action buttons, and
//! correlates owning bundle IDs from recent `chronod` / `SpringBoard` [`SyslogEntry`] logs.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::ax_tree::{AxElement, AxRect, AxScreen};
use crate::syslog::SyslogEntry;

/// Visual presentation style of an active iOS Live Activity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveActivityPresentation {
    /// Dynamic Island compact leading+trailing pill (`height <= 46pt`).
    DynamicIslandCompact,
    /// Dynamic Island detached minimal circular indicator (`height <= 46pt`, narrow width).
    DynamicIslandMinimal,
    /// Dynamic Island expanded interactive card (`height > 46pt`).
    DynamicIslandExpanded,
    /// Lock Screen or Notification Center Live Activity banner platter.
    LockScreenBanner,
}

/// Interactive control button exposed inside an expanded Dynamic Island card or Live Activity banner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveActivityAction {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    pub role: String,
    pub center_x: f64,
    pub center_y: f64,
}

/// Structured representation of one active Live Activity or Dynamic Island presentation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveActivityInfo {
    pub activity_id: String,
    pub presentation: LiveActivityPresentation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_bundle_id: Option<String>,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trailing_or_timer: Option<String>,
    pub frame: AxRect,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<LiveActivityAction>,
}

const APERTURE_IDENTIFIERS: &[&str] = &[
    "sbsystemaperture",
    "systemaperture",
    "jindo",
    "dynamicisland",
    "dynamic_island",
];

const PLATTER_IDENTIFIERS: &[&str] = &[
    "activityscene",
    "chrono",
    "activitykit",
    "liveactivity",
    "live_activity",
    "com.apple.chrono",
];

const STATUS_BAR_IDENTIFIER_MARKERS: &[&str] = &[
    "statusbar",
    "status_bar",
    "uistatusbar",
    "cellular",
    "wifi",
    "wi-fi",
    "battery",
    "timeitem",
    "breadcrumb",
    "signalstrength",
    "airplane",
    "locationarrow",
    "bluetooth",
];

const STATUS_BAR_LABEL_EXACT_OR_PREFIX: &[&str] = &[
    "wi-fi",
    "wifi",
    "cellular",
    "battery",
    "5g",
    "4g",
    "lte",
    "3g",
    "sos",
    "no service",
    "airplane mode",
    "do not disturb",
    "bluetooth",
    "vpn",
    "location",
    "charging",
    "signal",
];

/// Extract all active Dynamic Island and Lock Screen Live Activities from an [`AxScreen`]
/// snapshot, optionally correlating owning bundle IDs from recent `chronod` / `SpringBoard`
/// [`SyslogEntry`] records.
pub fn extract_live_activities(
    screen: &AxScreen,
    syslog_entries: &[SyslogEntry],
) -> Vec<LiveActivityInfo> {
    let pid_bundle_map: HashMap<i64, String> = screen
        .apps
        .iter()
        .filter_map(|app| {
            let bundle = app.bundle_id.clone().or_else(|| {
                app.name
                    .as_deref()
                    .filter(|n| n.eq_ignore_ascii_case("springboard"))
                    .map(|_| "com.apple.springboard".to_owned())
            })?;
            Some((app.pid, bundle))
        })
        .collect();

    let by_id: HashMap<&str, &AxElement> = screen
        .elements
        .iter()
        .map(|el| (el.id.as_str(), el))
        .collect();

    // Build parent -> children adjacency list for fast descendant traversal.
    let mut children_map: HashMap<&str, Vec<&AxElement>> = HashMap::new();
    for el in &screen.elements {
        if let Some(ref parent_id) = el.parent {
            children_map.entry(parent_id.as_str()).or_default().push(el);
        }
    }

    // Identify candidate root elements for Dynamic Island and Lock Screen Live Activities.
    let mut candidate_roots: Vec<(&AxElement, LiveActivityPresentation)> = Vec::new();
    for el in &screen.elements {
        if el.role == "application" {
            continue;
        }
        let Some(frame) = el.frame else {
            continue;
        };
        if frame.w <= 1.0 || frame.h <= 1.0 {
            continue;
        }
        if is_static_status_bar_element(el, &by_id, screen.width) {
            continue;
        }

        if let Some(pres) = classify_element_root(el, frame, screen, &children_map, &pid_bundle_map)
        {
            candidate_roots.push((el, pres));
        }
    }

    // Prune candidates whose ancestor is already a selected candidate root so nested aperture
    // views collapse cleanly into one LiveActivityInfo.
    let candidate_ids: HashSet<&str> = candidate_roots.iter().map(|(e, _)| e.id.as_str()).collect();
    candidate_roots.retain(|(el, _)| !has_ancestor_in_set(el, &by_id, &candidate_ids));

    // Also prune candidates geometrically contained inside a larger candidate root of the same
    // region (e.g. flat AX dumps without `parent` pointers).
    let mut selected_roots: Vec<(&AxElement, LiveActivityPresentation)> = Vec::new();
    // Sort larger frames first so containers win over inner subviews.
    candidate_roots.sort_by(|(a, _), (b, _)| {
        let aa = a.frame.map_or(0.0, |f| f.area());
        let ba = b.frame.map_or(0.0, |f| f.area());
        ba.total_cmp(&aa)
    });
    for (el, pres) in candidate_roots {
        let Some(f) = el.frame else { continue };
        let dominated = selected_roots.iter().any(|(other, _)| {
            let Some(of) = other.frame else { return false };
            rect_contains_rect(of, f) && of.area() > f.area() * 1.05
        });
        if !dominated {
            selected_roots.push((el, pres));
        }
    }

    let syslog_bundle_hint = correlate_bundle_id_from_syslog(syslog_entries);
    let mut results = Vec::new();

    for (root, presentation) in selected_roots {
        let Some(frame) = root.frame else { continue };
        let members = collect_activity_members(root, frame, screen, &children_map, &by_id);

        // Extract actions and text fields.
        let mut actions = Vec::new();
        let mut seen_action_keys: HashSet<String> = HashSet::new();
        let mut texts: Vec<(String, bool)> = Vec::new(); // (text, looks_like_timer_or_trailing)
        let mut seen_texts: HashSet<String> = HashSet::new();

        for el in &members {
            if is_static_status_bar_element(el, &by_id, screen.width) {
                continue;
            }
            if is_interactive_action(el) && el.id != root.id {
                if let Some(af) = el.frame {
                    let action_label = el
                        .label
                        .clone()
                        .or_else(|| el.value.clone())
                        .or_else(|| el.identifier.clone())
                        .unwrap_or_else(|| el.role.clone());
                    let key = format!("{}:{:.0}:{:.0}", action_label, af.center().0, af.center().1);
                    if seen_action_keys.insert(key) {
                        let (cx, cy) = af.center();
                        actions.push(LiveActivityAction {
                            label: action_label,
                            identifier: el.identifier.clone(),
                            role: el.role.clone(),
                            center_x: cx,
                            center_y: cy,
                        });
                    }
                }
                continue;
            }

            let is_trailing_id = el.identifier.as_deref().is_some_and(|id| {
                let l = id.to_ascii_lowercase();
                l.contains("trailing")
                    || l.contains("timer")
                    || l.contains("countdown")
                    || l.contains("eta")
            });

            for candidate in [el.label.as_deref(), el.value.as_deref()]
                .into_iter()
                .flatten()
            {
                let trimmed = candidate.trim();
                if trimmed.is_empty() || is_generic_container_label(trimmed) {
                    continue;
                }
                if seen_texts.insert(trimmed.to_owned()) {
                    let timerish = is_trailing_id || looks_like_timer_or_eta(trimmed);
                    texts.push((trimmed.to_owned(), timerish));
                }
            }
        }

        // Partition texts into title, subtitle, and trailing_or_timer.
        let mut trailing_or_timer: Option<String> = None;
        let mut descriptive: Vec<String> = Vec::new();
        for (txt, is_timer) in texts {
            if is_timer && trailing_or_timer.is_none() {
                trailing_or_timer = Some(txt);
            } else {
                descriptive.push(txt);
            }
        }

        let title = if let Some(first) = descriptive.first() {
            first.clone()
        } else if let Some(ref t) = trailing_or_timer {
            t.clone()
        } else if let Some(ref id) = root.identifier {
            id.clone()
        } else {
            continue;
        };
        let subtitle_lines: Vec<String> = descriptive
            .into_iter()
            .skip(1)
            .filter(|line| !title.contains(line.as_str()))
            .collect();
        let subtitle = if subtitle_lines.is_empty() {
            None
        } else {
            Some(subtitle_lines.join("\n"))
        };

        // Resolve owning bundle ID, correlating syslog when AX reports SpringBoard / Chrono.
        let ax_bundle = pid_bundle_map.get(&root.pid).cloned();
        let owner_bundle_id = resolve_owner_bundle(
            ax_bundle.as_deref(),
            root.identifier.as_deref(),
            syslog_bundle_hint.as_deref(),
        );

        let activity_id = root
            .identifier
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("live-activity-{}", root.id));

        results.push(LiveActivityInfo {
            activity_id,
            presentation,
            owner_bundle_id,
            title,
            subtitle,
            trailing_or_timer,
            frame,
            actions,
        });
    }

    // Deterministic visual order: top-to-bottom, left-to-right.
    results.sort_by(|a, b| {
        a.frame
            .y
            .total_cmp(&b.frame.y)
            .then_with(|| a.frame.x.total_cmp(&b.frame.x))
    });
    results
}

fn classify_element_root(
    el: &AxElement,
    frame: AxRect,
    screen: &AxScreen,
    children_map: &HashMap<&str, Vec<&AxElement>>,
    pid_bundle_map: &HashMap<i64, String>,
) -> Option<LiveActivityPresentation> {
    let id_lower = el.identifier.as_deref().unwrap_or("").to_ascii_lowercase();
    let role_lower = el.role.to_ascii_lowercase();

    // 1. Explicit Dynamic Island / System Aperture identifier or role.
    if APERTURE_IDENTIFIERS
        .iter()
        .any(|m| id_lower.contains(m) || role_lower.contains(m))
    {
        return Some(classify_island_geometry(&id_lower, frame));
    }

    // 2. Explicit Lock Screen / Chrono / ActivityKit Live Activity platter.
    if PLATTER_IDENTIFIERS
        .iter()
        .any(|m| id_lower.contains(m) || role_lower.contains(m))
    {
        return Some(LiveActivityPresentation::LockScreenBanner);
    }

    // 3. `PLPlatterView` with live timer/progress or `updates_frequently` trait in descendants.
    if id_lower.contains("plplatterview") || role_lower.contains("plplatterview") {
        if has_live_activity_signal(el, frame, screen, children_map) {
            return Some(LiveActivityPresentation::LockScreenBanner);
        }
        return None;
    }

    // 4. Geometry-based SpringBoard top Dynamic Island pill fallback:
    //    y in [0, 68], horizontally centered inside middle 75% of screen width.
    let is_springboard = pid_bundle_map
        .get(&el.pid)
        .is_some_and(|b| b.eq_ignore_ascii_case("com.apple.springboard"))
        || screen.apps.iter().any(|a| {
            a.pid == el.pid
                && a.name
                    .as_deref()
                    .is_some_and(|n| n.eq_ignore_ascii_case("springboard"))
        });

    if is_springboard && screen.width > 0.0 && frame.y >= 0.0 && frame.y <= 68.0 {
        let (cx, _) = frame.center();
        let left_bound = screen.width * 0.125;
        let right_bound = screen.width * 0.875;
        let centered_in_middle_75 = cx >= left_bound
            && cx <= right_bound
            && frame.x >= screen.width * 0.05
            && (frame.x + frame.w) <= screen.width * 0.95;

        let has_content = el.label.as_deref().is_some_and(|s| !s.trim().is_empty())
            || el.value.as_deref().is_some_and(|s| !s.trim().is_empty())
            || children_map
                .get(el.id.as_str())
                .is_some_and(|c| !c.is_empty());

        if centered_in_middle_75 && has_content && frame.w >= 24.0 && frame.h >= 20.0 {
            return Some(classify_island_geometry(&id_lower, frame));
        }
    }

    None
}

fn classify_island_geometry(id_lower: &str, frame: AxRect) -> LiveActivityPresentation {
    if frame.h > 46.0 || id_lower.contains("expanded") {
        LiveActivityPresentation::DynamicIslandExpanded
    } else if id_lower.contains("minimal") || frame.w <= 52.0 {
        LiveActivityPresentation::DynamicIslandMinimal
    } else {
        LiveActivityPresentation::DynamicIslandCompact
    }
}

fn has_live_activity_signal(
    root: &AxElement,
    frame: AxRect,
    screen: &AxScreen,
    children_map: &HashMap<&str, Vec<&AxElement>>,
) -> bool {
    let mut stack = vec![root];
    let mut visited = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.id.as_str()) {
            continue;
        }
        if cur.traits.iter().any(|t| t == "updates_frequently") {
            return true;
        }
        for txt in [cur.label.as_deref(), cur.value.as_deref()]
            .into_iter()
            .flatten()
        {
            if looks_like_timer_or_eta(txt) {
                return true;
            }
        }
        if let Some(id) = cur.identifier.as_deref() {
            let l = id.to_ascii_lowercase();
            if l.contains("timer")
                || l.contains("progress")
                || l.contains("activity")
                || l.contains("chrono")
            {
                return true;
            }
        }
        if let Some(kids) = children_map.get(cur.id.as_str()) {
            stack.extend(kids.iter().copied());
        }
    }
    // Also check flat geometrically enclosed elements if parent pointers were absent.
    for el in &screen.elements {
        if visited.contains(el.id.as_str()) || el.role == "application" {
            continue;
        }
        if let Some(ef) = el.frame {
            if rect_contains_rect(frame, ef) {
                if el.traits.iter().any(|t| t == "updates_frequently") {
                    return true;
                }
                for txt in [el.label.as_deref(), el.value.as_deref()]
                    .into_iter()
                    .flatten()
                {
                    if looks_like_timer_or_eta(txt) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_static_status_bar_element(
    el: &AxElement,
    by_id: &HashMap<&str, &AxElement>,
    screen_width: f64,
) -> bool {
    // Check element & ancestors for explicit StatusBar identifiers.
    let mut cur = Some(el);
    let mut guard = 0usize;
    while let Some(node) = cur {
        guard += 1;
        if guard > 32 {
            break;
        }
        if let Some(id) = node.identifier.as_deref() {
            let l = id.to_ascii_lowercase();
            if APERTURE_IDENTIFIERS.iter().any(|a| l.contains(a)) {
                return false;
            }
            if STATUS_BAR_IDENTIFIER_MARKERS.iter().any(|m| l.contains(m)) {
                return true;
            }
        }
        cur = node
            .parent
            .as_deref()
            .and_then(|pid| by_id.get(pid).copied());
    }

    // Check top-bar static status labels (clock, battery %, Wi-Fi, 5G, LTE, cellular bars).
    if let Some(f) = el.frame {
        if f.y <= 54.0 && f.h <= 36.0 {
            for txt in [el.label.as_deref(), el.value.as_deref()]
                .into_iter()
                .flatten()
            {
                let t = txt.trim().to_ascii_lowercase();
                if STATUS_BAR_LABEL_EXACT_OR_PREFIX
                    .iter()
                    .any(|kw| t == *kw || t.contains(kw))
                {
                    return true;
                }
                // Status-bar clock on the far left (e.g. "9:41", "11:25 AM") or battery on far right (e.g. "84%")
                let (cx, _) = f.center();
                if screen_width > 0.0 {
                    let far_left = cx < screen_width * 0.24;
                    let far_right = cx > screen_width * 0.76;
                    if far_left && looks_like_wall_clock(&t) {
                        return true;
                    }
                    if far_right && (t.ends_with('%') || t.contains("bars") || t.contains("signal"))
                    {
                        return true;
                    }
                }
            }
        }
    }

    false
}

fn looks_like_wall_clock(s: &str) -> bool {
    let trimmed = s
        .trim()
        .trim_end_matches(" am")
        .trim_end_matches(" pm")
        .trim();
    let Some((h_str, m_str)) = trimmed.split_once(':') else {
        return false;
    };
    if !(1..=2).contains(&h_str.len()) || m_str.len() != 2 {
        return false;
    }
    matches!(
        (h_str.parse::<u8>(), m_str.parse::<u8>()),
        (Ok(h), Ok(m)) if h <= 23 && m <= 59
    )
}

fn looks_like_timer_or_eta(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() || t.len() > 36 {
        return false;
    }
    let has_digit = t.chars().any(|c| c.is_ascii_digit());
    if !has_digit {
        return false;
    }
    let lower = t.to_ascii_lowercase();
    // mm:ss or hh:mm:ss countdown/elapsed timer
    let colon_parts: Vec<&str> = t.split(':').collect();
    if (colon_parts.len() == 2 || colon_parts.len() == 3)
        && colon_parts
            .iter()
            .all(|p| !p.is_empty() && p.len() <= 2 && p.chars().all(|c| c.is_ascii_digit()))
    {
        return true;
    }
    // Numeric ETA / duration / percentage indicators
    lower.contains(" min")
        || lower.ends_with("min")
        || lower.contains(" sec")
        || lower.contains(" left")
        || lower.contains(" away")
        || lower.contains("eta")
        || lower.ends_with('%')
        || lower.contains("분")
        || lower.contains("초")
}

fn is_interactive_action(el: &AxElement) -> bool {
    matches!(el.role.as_str(), "button" | "switch" | "link")
        || el.traits.iter().any(|t| t == "button")
}

fn is_generic_container_label(label: &str) -> bool {
    let l = label.trim().to_ascii_lowercase();
    matches!(
        l.as_str(),
        "dynamic island" | "system aperture" | "live activity" | "platter"
    )
}

fn has_ancestor_in_set(
    el: &AxElement,
    by_id: &HashMap<&str, &AxElement>,
    set: &HashSet<&str>,
) -> bool {
    let mut cur = el.parent.as_deref();
    let mut guard = 0usize;
    while let Some(pid) = cur {
        guard += 1;
        if guard > 64 {
            break;
        }
        if set.contains(pid) {
            return true;
        }
        cur = by_id.get(pid).and_then(|n| n.parent.as_deref());
    }
    false
}

fn rect_contains_rect(outer: AxRect, inner: AxRect) -> bool {
    const EPS: f64 = 2.0;
    inner.x >= outer.x - EPS
        && inner.y >= outer.y - EPS
        && (inner.x + inner.w) <= (outer.x + outer.w) + EPS
        && (inner.y + inner.h) <= (outer.y + outer.h) + EPS
}

fn collect_activity_members<'a>(
    root: &'a AxElement,
    frame: AxRect,
    screen: &'a AxScreen,
    children_map: &HashMap<&str, Vec<&'a AxElement>>,
    by_id: &HashMap<&str, &'a AxElement>,
) -> Vec<&'a AxElement> {
    let mut members = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut stack = vec![root];

    while let Some(cur) = stack.pop() {
        if !seen.insert(cur.id.as_str()) {
            continue;
        }
        members.push(cur);
        if let Some(kids) = children_map.get(cur.id.as_str()) {
            for &k in kids.iter().rev() {
                stack.push(k);
            }
        }
    }

    // Also include geometrically contained elements (for flat AX trees without `parent` links).
    for el in &screen.elements {
        if seen.contains(el.id.as_str()) || el.role == "application" {
            continue;
        }
        if is_static_status_bar_element(el, by_id, screen.width) {
            continue;
        }
        if let Some(ef) = el.frame {
            if rect_contains_rect(frame, ef) && seen.insert(el.id.as_str()) {
                members.push(el);
            }
        }
    }
    members
}

fn resolve_owner_bundle(
    ax_bundle: Option<&str>,
    element_id: Option<&str>,
    syslog_hint: Option<&str>,
) -> Option<String> {
    // 1. If AX already resolved a concrete non-SpringBoard/non-Chrono app bundle ID, keep it.
    if let Some(b) = ax_bundle {
        if !is_host_shell_bundle(b) {
            return Some(b.to_owned());
        }
    }
    // 2. Check if the element identifier itself embeds a third-party bundle ID.
    if let Some(id) = element_id {
        if let Some(found) = extract_bundle_id_from_text(id) {
            if !is_host_shell_bundle(&found) {
                return Some(found);
            }
        }
    }
    // 3. Fall back to recent `chronod` / `SpringBoard` syslog correlation.
    if let Some(hint) = syslog_hint {
        return Some(hint.to_owned());
    }
    ax_bundle.map(str::to_owned)
}

fn is_host_shell_bundle(bundle: &str) -> bool {
    let lower = bundle.to_ascii_lowercase();
    lower == "com.apple.springboard"
        || lower == "com.apple.chrono"
        || lower == "com.apple.chronod"
        || lower == "com.apple.systemaperture"
        || lower.starts_with("com.apple.activitykit")
}

/// Extract the most recent Live Activity owning bundle ID from `chronod` or `SpringBoard`
/// (`SBSystemAperture` / `ActivityKit`) syslog entries.
pub fn correlate_bundle_id_from_syslog(entries: &[SyslogEntry]) -> Option<String> {
    for entry in entries.iter().rev() {
        let proc_lower = entry.process.to_ascii_lowercase();
        let sub_lower = entry
            .subsystem
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        let msg_lower = entry.message.to_ascii_lowercase();

        let relevant = proc_lower.contains("chronod")
            || proc_lower.contains("springboard")
            || proc_lower.contains("liveactivitiesd")
            || sub_lower.contains("chrono")
            || sub_lower.contains("activitykit")
            || msg_lower.contains("sbsystemaperture")
            || msg_lower.contains("activitykit")
            || msg_lower.contains("liveactivity");
        if !relevant {
            continue;
        }
        if let Some(bundle) = extract_bundle_id_from_text(&entry.message) {
            if !is_host_shell_bundle(&bundle) {
                return Some(bundle);
            }
        }
    }
    None
}

fn extract_bundle_id_from_text(text: &str) -> Option<String> {
    // First look for explicit key patterns like `bundleID=com.foo.bar` / `bundleIdentifier: "com.foo.bar"`.
    for marker in [
        "bundleIdentifier",
        "bundle_id",
        "bundleID",
        "bundleId",
        "clientBundleIdentifier",
        "ownerBundleIdentifier",
        "containerBundleIdentifier",
    ] {
        if let Some(idx) = text.find(marker) {
            let rest = &text[idx + marker.len()..];
            let trimmed = rest.trim_start_matches(|c: char| {
                c.is_whitespace() || matches!(c, '=' | ':' | '"' | '\'' | '(' | '[')
            });
            let token: String = trimmed
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
                .collect();
            if is_plausible_bundle_id(&token) && !is_host_shell_bundle(&token) {
                return Some(token);
            }
        }
    }

    // Fallback scan for reverse-DNS tokens (at least 3 dot-separated segments, starting with known TLD).
    for raw_tok in
        text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')))
    {
        let tok = raw_tok.trim_matches('.');
        if is_plausible_bundle_id(tok) && !is_host_shell_bundle(tok) {
            return Some(tok.to_owned());
        }
    }
    None
}

fn is_plausible_bundle_id(token: &str) -> bool {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() < 3 || token.len() > 128 {
        return false;
    }
    let first = parts[0].to_ascii_lowercase();
    let valid_tld = matches!(
        first.as_str(),
        "com"
            | "org"
            | "net"
            | "io"
            | "app"
            | "co"
            | "kr"
            | "jp"
            | "de"
            | "uk"
            | "me"
            | "ai"
            | "dev"
            | "im"
    );
    valid_tld
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax_tree::AxAppInfo;

    #[allow(clippy::too_many_arguments)]
    fn make_el(
        id: &str,
        role: &str,
        label: Option<&str>,
        value: Option<&str>,
        identifier: Option<&str>,
        frame: AxRect,
        parent: Option<&str>,
        pid: i64,
    ) -> AxElement {
        AxElement {
            id: id.to_owned(),
            role: role.to_owned(),
            label: label.map(str::to_owned),
            value: value.map(str::to_owned),
            identifier: identifier.map(str::to_owned),
            hint: None,
            frame: Some(frame),
            traits: if role == "button" {
                vec!["button".to_owned()]
            } else {
                Vec::new()
            },
            enabled: true,
            selected: false,
            focused: false,
            parent: parent.map(str::to_owned),
            depth: if parent.is_some() { 2 } else { 1 },
            pid,
            app_pid: Some(pid),
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    fn springboard_screen(elements: Vec<AxElement>) -> AxScreen {
        AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("SpringBoard".into()),
                pid: 55,
                bundle_id: Some("com.apple.springboard".into()),
            }],
            element_count: elements.len(),
            elements,
        }
    }

    #[test]
    fn extracts_compact_dynamic_island_and_excludes_status_bar() {
        let elements = vec![
            // Status bar items that MUST be ignored
            make_el(
                "sb_clock",
                "text",
                Some("9:41"),
                None,
                Some("UIStatusBarTimeItemView"),
                AxRect {
                    x: 24.0,
                    y: 14.0,
                    w: 48.0,
                    h: 20.0,
                },
                None,
                55,
            ),
            make_el(
                "sb_wifi",
                "text",
                Some("Wi-Fi"),
                Some("3 of 3 bars"),
                None,
                AxRect {
                    x: 310.0,
                    y: 14.0,
                    w: 20.0,
                    h: 20.0,
                },
                None,
                55,
            ),
            make_el(
                "sb_battery",
                "text",
                Some("84%"),
                None,
                Some("UIStatusBarBatteryItemView"),
                AxRect {
                    x: 340.0,
                    y: 14.0,
                    w: 30.0,
                    h: 20.0,
                },
                None,
                55,
            ),
            // Compact Dynamic Island pill
            make_el(
                "island_root",
                "other",
                Some("Dynamic Island"),
                None,
                Some("SBSystemApertureContainerView"),
                AxRect {
                    x: 106.0,
                    y: 11.0,
                    w: 181.0,
                    h: 37.0,
                },
                None,
                55,
            ),
            make_el(
                "island_title",
                "text",
                Some("Timer"),
                None,
                Some("leadingLabel"),
                AxRect {
                    x: 116.0,
                    y: 16.0,
                    w: 60.0,
                    h: 24.0,
                },
                Some("island_root"),
                55,
            ),
            make_el(
                "island_timer",
                "text",
                Some("04:32"),
                None,
                Some("trailingTimer"),
                AxRect {
                    x: 220.0,
                    y: 16.0,
                    w: 55.0,
                    h: 24.0,
                },
                Some("island_root"),
                55,
            ),
        ];

        let screen = springboard_screen(elements);
        let activities = extract_live_activities(&screen, &[]);
        assert_eq!(activities.len(), 1);
        let act = &activities[0];
        assert_eq!(
            act.presentation,
            LiveActivityPresentation::DynamicIslandCompact
        );
        assert_eq!(act.title, "Timer");
        assert_eq!(act.trailing_or_timer.as_deref(), Some("04:32"));
        assert_eq!(
            act.owner_bundle_id.as_deref(),
            Some("com.apple.springboard")
        );
    }

    #[test]
    fn extracts_expanded_dynamic_island_with_actions_and_chronod_syslog_bundle() {
        let elements = vec![
            make_el(
                "expanded_card",
                "other",
                None,
                None,
                Some("JindoExpandedContainer"),
                AxRect {
                    x: 16.0,
                    y: 12.0,
                    w: 361.0,
                    h: 168.0,
                },
                None,
                55,
            ),
            make_el(
                "track_title",
                "text",
                Some("Midnight City"),
                None,
                None,
                AxRect {
                    x: 84.0,
                    y: 32.0,
                    w: 200.0,
                    h: 24.0,
                },
                Some("expanded_card"),
                55,
            ),
            make_el(
                "track_artist",
                "text",
                Some("M83"),
                None,
                None,
                AxRect {
                    x: 84.0,
                    y: 58.0,
                    w: 120.0,
                    h: 20.0,
                },
                Some("expanded_card"),
                55,
            ),
            make_el(
                "track_rem",
                "text",
                Some("02:14"),
                None,
                None,
                AxRect {
                    x: 310.0,
                    y: 58.0,
                    w: 50.0,
                    h: 20.0,
                },
                Some("expanded_card"),
                55,
            ),
            make_el(
                "btn_pause",
                "button",
                Some("Pause"),
                None,
                Some("pauseButton"),
                AxRect {
                    x: 170.0,
                    y: 120.0,
                    w: 44.0,
                    h: 44.0,
                },
                Some("expanded_card"),
                55,
            ),
            make_el(
                "btn_next",
                "button",
                Some("Next Track"),
                None,
                Some("nextButton"),
                AxRect {
                    x: 240.0,
                    y: 120.0,
                    w: 44.0,
                    h: 44.0,
                },
                Some("expanded_card"),
                55,
            ),
        ];

        let syslog = vec![SyslogEntry {
            seq: 101,
            timestamp: "2026-12-09T11:00:00Z".into(),
            pid: 99,
            process: "chronod".into(),
            level: "Default".into(),
            subsystem: Some("com.apple.chrono".into()),
            category: Some("ActivityKit".into()),
            message: "SBSystemAperture presented activity for bundleIdentifier=com.spotify.client"
                .into(),
        }];

        let screen = springboard_screen(elements);
        let activities = extract_live_activities(&screen, &syslog);
        assert_eq!(activities.len(), 1);
        let act = &activities[0];
        assert_eq!(
            act.presentation,
            LiveActivityPresentation::DynamicIslandExpanded
        );
        assert_eq!(act.owner_bundle_id.as_deref(), Some("com.spotify.client"));
        assert_eq!(act.title, "Midnight City");
        assert_eq!(act.subtitle.as_deref(), Some("M83"));
        assert_eq!(act.trailing_or_timer.as_deref(), Some("02:14"));
        assert_eq!(act.actions.len(), 2);
        assert_eq!(act.actions[0].label, "Pause");
        assert_eq!(act.actions[0].center_x, 192.0);
        assert_eq!(act.actions[0].center_y, 142.0);
        assert_eq!(act.actions[1].label, "Next Track");
    }

    #[test]
    fn extracts_lock_screen_live_activity_platter() {
        let elements = vec![
            make_el(
                "ls_platter",
                "other",
                None,
                None,
                Some("PLPlatterView"),
                AxRect {
                    x: 16.0,
                    y: 520.0,
                    w: 361.0,
                    h: 112.0,
                },
                None,
                55,
            ),
            make_el(
                "ls_title",
                "text",
                Some("Driver arriving"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 536.0,
                    w: 210.0,
                    h: 24.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_eta",
                "text",
                Some("3 min away"),
                None,
                None,
                AxRect {
                    x: 260.0,
                    y: 536.0,
                    w: 96.0,
                    h: 24.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_sub",
                "text",
                Some("White Hyundai Ioniq 5"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 568.0,
                    w: 260.0,
                    h: 20.0,
                },
                Some("ls_platter"),
                55,
            ),
        ];

        let syslog = vec![SyslogEntry {
            seq: 202,
            timestamp: "2026-12-09T11:01:00Z".into(),
            pid: 55,
            process: "SpringBoard".into(),
            level: "Default".into(),
            subsystem: Some("com.apple.ActivityKit".into()),
            category: None,
            message: "Updated LiveActivity ownerBundleIdentifier: com.ubercab.UberClient".into(),
        }];

        let screen = springboard_screen(elements);
        let activities = extract_live_activities(&screen, &syslog);
        assert_eq!(activities.len(), 1);
        let act = &activities[0];
        assert_eq!(act.presentation, LiveActivityPresentation::LockScreenBanner);
        assert_eq!(
            act.owner_bundle_id.as_deref(),
            Some("com.ubercab.UberClient")
        );
        assert_eq!(act.title, "Driver arriving");
        assert_eq!(act.subtitle.as_deref(), Some("White Hyundai Ioniq 5"));
        assert_eq!(act.trailing_or_timer.as_deref(), Some("3 min away"));
    }

    #[test]
    fn preserves_multiline_subtitle_when_platter_has_three_or_more_descriptive_lines() {
        let elements = vec![
            make_el(
                "ls_platter",
                "other",
                None,
                None,
                Some("PLPlatterView"),
                AxRect {
                    x: 16.0,
                    y: 520.0,
                    w: 361.0,
                    h: 140.0,
                },
                None,
                55,
            ),
            make_el(
                "ls_title",
                "text",
                Some("Driver arriving"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 536.0,
                    w: 210.0,
                    h: 24.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_eta",
                "text",
                Some("3 min away"),
                None,
                None,
                AxRect {
                    x: 260.0,
                    y: 536.0,
                    w: 96.0,
                    h: 24.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_sub_1",
                "text",
                Some("White Hyundai Ioniq 5"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 568.0,
                    w: 260.0,
                    h: 20.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_sub_2",
                "text",
                Some("Plate 12가 3456"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 592.0,
                    w: 260.0,
                    h: 20.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_sub_3",
                "text",
                Some("Pickup at Gate 3"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 616.0,
                    w: 260.0,
                    h: 20.0,
                },
                Some("ls_platter"),
                55,
            ),
        ];

        let screen = springboard_screen(elements);
        let activities = extract_live_activities(&screen, &[]);
        assert_eq!(activities.len(), 1);
        let act = &activities[0];
        assert_eq!(act.title, "Driver arriving");
        assert_eq!(
            act.subtitle.as_deref(),
            Some("White Hyundai Ioniq 5\nPlate 12가 3456\nPickup at Gate 3")
        );
        assert_eq!(act.trailing_or_timer.as_deref(), Some("3 min away"));
    }

    #[test]
    fn skips_subtitle_lines_already_contained_in_container_title() {
        let elements = vec![
            make_el(
                "ls_platter",
                "other",
                Some("Driver arriving, White Hyundai Ioniq 5"),
                None,
                Some("PLPlatterView"),
                AxRect {
                    x: 16.0,
                    y: 520.0,
                    w: 361.0,
                    h: 120.0,
                },
                None,
                55,
            ),
            make_el(
                "ls_child_dup",
                "text",
                Some("White Hyundai Ioniq 5"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 560.0,
                    w: 240.0,
                    h: 20.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_child_unique",
                "text",
                Some("Plate 12가 3456"),
                None,
                None,
                AxRect {
                    x: 32.0,
                    y: 586.0,
                    w: 240.0,
                    h: 20.0,
                },
                Some("ls_platter"),
                55,
            ),
            make_el(
                "ls_eta",
                "text",
                Some("3 min away"),
                None,
                None,
                AxRect {
                    x: 260.0,
                    y: 536.0,
                    w: 96.0,
                    h: 24.0,
                },
                Some("ls_platter"),
                55,
            ),
        ];

        let screen = springboard_screen(elements);
        let activities = extract_live_activities(&screen, &[]);
        assert_eq!(activities.len(), 1);
        let act = &activities[0];
        assert_eq!(act.title, "Driver arriving, White Hyundai Ioniq 5");
        assert_eq!(act.subtitle.as_deref(), Some("Plate 12가 3456"));
        assert_eq!(act.trailing_or_timer.as_deref(), Some("3 min away"));
    }
}
