//! Tree-aware incremental structural AX diffing (`+`/`-`/`~`) with stable `@eN` ref
//! retention and automatic full-tree fallback on foreground app or wholesale screen change.

use std::collections::{HashMap, HashSet};

use agent_iphone_protocol::{AxRect, AxScreen};
use agent_iphone_vision::UiElement;
use serde::{Deserialize, Serialize};

use crate::ax_dsl::{
    AxDslNode, AxDslOptions, build_distilled_dsl_tree, build_dsl_tree_from_ui_elements,
    format_dsl_node_line, render_distilled_nodes, truncate_head_tail,
};

/// Minimum retained-node ratio required to emit an incremental diff instead of a full tree.
const MIN_SCREEN_OVERLAP_RATIO: f64 = 0.20;
/// Maximum changed-node ratio before automatically falling back to a full tree.
const MAX_DIFF_DELTA_RATIO: f64 = 0.60;

/// Compact summary of one node in an [`AxTreeSnapshot`] used for stable ref matching and diffing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxDiffNodeSummary {
    pub ref_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_id: Option<String>,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    pub enabled: bool,
    pub selected: bool,
    pub checked: bool,
    pub expanded: bool,
    pub focused: bool,
    pub depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_breadcrumb: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<AxRect>,
    pub rendered_line: String,
}

/// Stored generation snapshot for incremental AX diffing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxTreeSnapshot {
    pub generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_app: Option<String>,
    pub screen_width: u32,
    pub screen_height: u32,
    pub rendered_tree: String,
    pub nodes: Vec<AxDiffNodeSummary>,
}

/// Result of [`compute_ax_tree_diff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxTreeDiffResult {
    /// `"diff"`, `"unchanged"`, or `"full"` (automatic fallback).
    pub mode: String,
    pub generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_generation: Option<u64>,
    pub changed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
    pub text: String,
    pub added_count: usize,
    pub removed_count: usize,
    pub modified_count: usize,
    pub unchanged_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_app: Option<String>,
}

/// Returns `true` for volatile iOS status-bar chrome (clock `9:41`, battery `%`, cellular/Wi-Fi
/// signal) in the top status-bar / Dynamic Island band so routine clock ticks do not trigger
/// spurious AX diffs.
pub fn is_volatile_status_bar_node(
    label: Option<&str>,
    role: &str,
    frame: Option<AxRect>,
    screen_height: u32,
) -> bool {
    let Some(f) = frame else {
        return false;
    };
    let top_band = (f64::from(screen_height.max(1)) * 0.075).max(58.0);
    if f.y + f.h > top_band {
        return false;
    }
    let r = role.trim().to_ascii_lowercase();
    if r == "status_bar" || r == "statusbar" {
        return true;
    }
    let Some(lbl) = label.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let lower = lbl.to_ascii_lowercase();
    // Battery / signal / Wi-Fi / airplane status indicators
    if lower.contains("battery")
        || lower.contains("배터리")
        || lower.contains("wi-fi")
        || lower.contains("signal")
        || lower.contains("bars")
        || lower.contains("cellular")
        || lower.ends_with('%')
    {
        return true;
    }
    // Clock strings like "9:41", "15:30", "3:45 PM", "오후 3:45"
    lbl.split_whitespace().any(|tok| {
        let parts: Vec<&str> = tok.split(':').collect();
        parts.len() == 2
            && (1..=2).contains(&parts[0].len())
            && parts[1].len() == 2
            && parts[0].chars().all(|c| c.is_ascii_digit())
            && parts[1].chars().all(|c| c.is_ascii_digit())
    })
}

fn rect_iou(a: AxRect, b: AxRect) -> f64 {
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = (a.x + a.w).min(b.x + b.w);
    let iy2 = (a.y + a.h).min(b.y + b.h);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = (a.w.max(0.0) * a.h.max(0.0)) + (b.w.max(0.0) * b.h.max(0.0)) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn rect_center_dist(a: AxRect, b: AxRect) -> f64 {
    let dx = (a.x + a.w * 0.5) - (b.x + b.w * 0.5);
    let dy = (a.y + a.h * 0.5) - (b.y + b.h * 0.5);
    (dx * dx + dy * dy).sqrt()
}

fn flatten_dsl_for_diff(
    nodes: &[AxDslNode],
    depth: usize,
    parent_crumb: Option<&str>,
    include_bounds: bool,
    out: &mut Vec<AxDiffNodeSummary>,
) {
    for n in nodes {
        if let Some(ref ref_id) = n.ref_id {
            out.push(AxDiffNodeSummary {
                ref_id: ref_id.clone(),
                ax_id: n.ax_id.clone(),
                role: n.role.clone(),
                label: n.label.clone(),
                value: n.value.clone(),
                identifier: n.identifier.clone(),
                enabled: n.enabled,
                selected: n.selected,
                checked: n.checked,
                expanded: n.expanded,
                focused: n.focused,
                depth,
                parent_breadcrumb: parent_crumb.map(str::to_string),
                frame: n.frame,
                rendered_line: format_dsl_node_line(n, include_bounds),
            });
        }
        let next_crumb = n
            .label
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|l| format!("{} \"{}\"", n.role, l))
            .or_else(|| parent_crumb.map(str::to_string));
        flatten_dsl_for_diff(
            &n.children,
            depth + 1,
            next_crumb.as_deref(),
            include_bounds,
            out,
        );
    }
}

/// Carry forward stable `@eN` refs from `prev` onto `curr` nodes on the same foreground app.
///
/// Matches in 3 ordered passes:
/// 1. Same `(identifier, role)` + nearest centroid
/// 2. Same `(role, label, parent_breadcrumb)` (survives list scroll!)
/// 3. Same `role` + strong spatial overlap (`IoU >= 0.55`, survives in-place text/value edits)
///
/// Resets monotonic counter when `prev` is absent, foreground app changed, or overlap `< 20%`.
pub fn stabilize_dsl_tree_refs(
    prev: Option<&AxTreeSnapshot>,
    curr_nodes: &mut [AxDslNode],
    curr_foreground: Option<&str>,
    next_ref_seq: &mut u64,
) -> f64 {
    let Some(prev) = prev.filter(|p| !p.nodes.is_empty()) else {
        *next_ref_seq = 1;
        reassign_fresh_refs(curr_nodes, next_ref_seq);
        return 0.0;
    };

    if prev.foreground_app.as_deref() != curr_foreground {
        *next_ref_seq = 1;
        reassign_fresh_refs(curr_nodes, next_ref_seq);
        return 0.0;
    }

    // Collect metadata snapshots of current ref-bearing nodes in DFS pre-order.
    type RefNodeMeta = (
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<AxRect>,
    );
    let mut curr_meta: Vec<RefNodeMeta> = Vec::new();
    fn collect_meta(nodes: &[AxDslNode], parent_crumb: Option<&str>, out: &mut Vec<RefNodeMeta>) {
        for n in nodes {
            if n.ref_id.is_some() {
                out.push((
                    n.role.clone(),
                    n.identifier.clone(),
                    n.label.clone(),
                    parent_crumb.map(str::to_string),
                    n.frame,
                ));
            }
            let next_crumb = n
                .label
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|l| format!("{} \"{}\"", n.role, l))
                .or_else(|| parent_crumb.map(str::to_string));
            collect_meta(&n.children, next_crumb.as_deref(), out);
        }
    }
    collect_meta(curr_nodes, None, &mut curr_meta);

    if curr_meta.is_empty() {
        return 0.0;
    }

    let mut used_prev = vec![false; prev.nodes.len()];
    let mut matched_prev: Vec<Option<usize>> = vec![None; curr_meta.len()];

    // Pass 1: exact (identifier, role)
    for (ci, (crole, cid, _, _, cframe)) in curr_meta.iter().enumerate() {
        let Some(cid) = cid.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };
        let mut best: Option<(usize, f64)> = None;
        for (pi, p) in prev.nodes.iter().enumerate() {
            if used_prev[pi] || p.role != *crole || p.identifier.as_deref() != Some(cid) {
                continue;
            }
            let dist = match (*cframe, p.frame) {
                (Some(cf), Some(pf)) => rect_center_dist(cf, pf),
                _ => 0.0,
            };
            if best.is_none_or(|(_, d)| dist < d) {
                best = Some((pi, dist));
            }
        }
        if let Some((pi, _)) = best {
            used_prev[pi] = true;
            matched_prev[ci] = Some(pi);
        }
    }

    // Pass 2: exact (role, label) preferring matching parent_breadcrumb and nearest center
    for (ci, (crole, _, clbl, ccrumb, cframe)) in curr_meta.iter().enumerate() {
        if matched_prev[ci].is_some() {
            continue;
        }
        let Some(clbl) = clbl.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };
        let mut best: Option<(usize, f64)> = None;
        for (pi, p) in prev.nodes.iter().enumerate() {
            if used_prev[pi] || p.role != *crole || p.label.as_deref() != Some(clbl) {
                continue;
            }
            let crumb_penalty = if p.parent_breadcrumb == *ccrumb {
                0.0
            } else {
                25.0
            };
            let dist = match (*cframe, p.frame) {
                (Some(cf), Some(pf)) => rect_center_dist(cf, pf) + crumb_penalty,
                _ => crumb_penalty,
            };
            if best.is_none_or(|(_, d)| dist < d) {
                best = Some((pi, dist));
            }
        }
        if let Some((pi, _)) = best {
            used_prev[pi] = true;
            matched_prev[ci] = Some(pi);
        }
    }

    // Pass 3: same role + strong geometric overlap (IoU >= 0.55) for edited labels/values
    for (ci, (crole, _, _, _, cframe)) in curr_meta.iter().enumerate() {
        if matched_prev[ci].is_some() {
            continue;
        }
        let Some(cf) = *cframe else {
            continue;
        };
        let mut best: Option<(usize, f64)> = None;
        for (pi, p) in prev.nodes.iter().enumerate() {
            if used_prev[pi] || p.role != *crole {
                continue;
            }
            let Some(pf) = p.frame else {
                continue;
            };
            let iou = rect_iou(cf, pf);
            if iou >= 0.55 && best.is_none_or(|(_, b_iou)| iou > b_iou) {
                best = Some((pi, iou));
            }
        }
        if let Some((pi, _)) = best {
            used_prev[pi] = true;
            matched_prev[ci] = Some(pi);
        }
    }

    let matched_count = matched_prev.iter().filter(|m| m.is_some()).count();
    let denom = curr_meta.len().max(prev.nodes.len()).max(1);
    let overlap_ratio = matched_count as f64 / denom as f64;

    if overlap_ratio < MIN_SCREEN_OVERLAP_RATIO {
        *next_ref_seq = 1;
        reassign_fresh_refs(curr_nodes, next_ref_seq);
        return overlap_ratio;
    }

    // Ensure next_ref_seq stays strictly above every ref seen in `prev` so retired refs are never recycled.
    let mut max_prev_seq = *next_ref_seq;
    for p in &prev.nodes {
        if let Some(n) = p
            .ref_id
            .trim_start_matches('@')
            .strip_prefix('e')
            .and_then(|s| s.parse::<u64>().ok())
        {
            max_prev_seq = max_prev_seq.max(n + 1);
        }
    }
    *next_ref_seq = max_prev_seq;

    let mut assigned_refs: Vec<String> = Vec::with_capacity(curr_meta.len());
    for m in &matched_prev {
        if let Some(pi) = m {
            assigned_refs.push(prev.nodes[*pi].ref_id.clone());
        } else {
            assigned_refs.push(format!("@e{}", *next_ref_seq));
            *next_ref_seq += 1;
        }
    }

    let mut cursor = 0usize;
    fn write_refs(nodes: &mut [AxDslNode], refs: &[String], cursor: &mut usize) {
        for n in nodes.iter_mut() {
            if n.ref_id.is_some() && *cursor < refs.len() {
                n.ref_id = Some(refs[*cursor].clone());
                *cursor += 1;
            }
            write_refs(&mut n.children, refs, cursor);
        }
    }
    write_refs(curr_nodes, &assigned_refs, &mut cursor);
    overlap_ratio
}

fn reassign_fresh_refs(nodes: &mut [AxDslNode], next_ref_seq: &mut u64) {
    for n in nodes.iter_mut() {
        if n.ref_id.is_some() {
            n.ref_id = Some(format!("@e{}", *next_ref_seq));
            *next_ref_seq += 1;
        }
        reassign_fresh_refs(&mut n.children, next_ref_seq);
    }
}

/// Build a new [`AxTreeSnapshot`] and compute its incremental diff against `prev`, automatically
/// falling back to a full tree when `prev` is absent, foreground app changed, overlap `< 20%`,
/// or changed nodes exceed `60%` of the screen.
pub fn compute_ax_tree_diff(
    prev: Option<&AxTreeSnapshot>,
    screen: &AxScreen,
    active_ui_elements: Option<&[UiElement]>,
    opts: &AxDslOptions,
    next_generation: u64,
    next_ref_seq: &mut u64,
) -> (AxTreeSnapshot, AxTreeDiffResult) {
    let fg_app = screen.apps.first().and_then(|a| {
        a.bundle_id
            .as_deref()
            .or(a.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    });
    let mut distilled =
        build_distilled_dsl_tree(screen, active_ui_elements, opts.include_offscreen);
    let overlap = stabilize_dsl_tree_refs(prev, &mut distilled, fg_app.as_deref(), next_ref_seq);

    let width = screen.width.round() as u32;
    let height = screen.height.round() as u32;
    let rendered = render_distilled_nodes(&distilled, fg_app.clone(), width, height, opts);

    let mut curr_flat = Vec::new();
    flatten_dsl_for_diff(&distilled, 0, None, opts.include_bounds, &mut curr_flat);

    let snapshot = AxTreeSnapshot {
        generation: next_generation,
        foreground_app: fg_app.clone(),
        screen_width: width,
        screen_height: height,
        rendered_tree: rendered.text.clone(),
        nodes: curr_flat,
    };

    let diff = diff_snapshots(prev, &snapshot, overlap, opts.max_lines.unwrap_or(160));
    (snapshot, diff)
}

/// Compute a snapshot + incremental diff directly from flat `UiElement`s (for `observe`).
#[allow(clippy::too_many_arguments)]
pub fn compute_ui_elements_tree_diff(
    prev: Option<&AxTreeSnapshot>,
    elements: &[UiElement],
    foreground_app: Option<String>,
    width: u32,
    height: u32,
    opts: &AxDslOptions,
    next_generation: u64,
    next_ref_seq: &mut u64,
) -> (AxTreeSnapshot, AxTreeDiffResult) {
    let mut distilled = build_dsl_tree_from_ui_elements(elements);
    // Preserve incoming stabilized @eN refs from observe when foreground matches, else stabilize.
    let overlap = if prev.is_some_and(|p| p.foreground_app == foreground_app) {
        let prev_refs: HashSet<&str> = prev
            .map(|p| p.nodes.iter().map(|n| n.ref_id.as_str()).collect())
            .unwrap_or_default();
        let matched = distilled
            .iter()
            .filter(|n| n.ref_id.as_deref().is_some_and(|r| prev_refs.contains(r)))
            .count();
        let denom = distilled.len().max(prev_refs.len()).max(1);
        matched as f64 / denom as f64
    } else {
        stabilize_dsl_tree_refs(
            prev,
            &mut distilled,
            foreground_app.as_deref(),
            next_ref_seq,
        )
    };
    let rendered = render_distilled_nodes(&distilled, foreground_app.clone(), width, height, opts);
    let mut curr_flat = Vec::new();
    flatten_dsl_for_diff(&distilled, 0, None, opts.include_bounds, &mut curr_flat);

    let snapshot = AxTreeSnapshot {
        generation: next_generation,
        foreground_app,
        screen_width: width,
        screen_height: height,
        rendered_tree: rendered.text,
        nodes: curr_flat,
    };
    let diff = diff_snapshots(prev, &snapshot, overlap, opts.max_lines.unwrap_or(160));
    (snapshot, diff)
}

/// Compare two [`AxTreeSnapshot`]s into an [`AxTreeDiffResult`] with automatic full-tree fallback.
pub fn diff_snapshots(
    prev: Option<&AxTreeSnapshot>,
    curr: &AxTreeSnapshot,
    overlap_ratio: f64,
    max_lines: usize,
) -> AxTreeDiffResult {
    let Some(prev) = prev else {
        return AxTreeDiffResult {
            mode: "full".into(),
            generation: curr.generation,
            previous_generation: None,
            changed: true,
            fallback_reason: Some("no_previous_snapshot".into()),
            text: curr.rendered_tree.clone(),
            added_count: curr.nodes.len(),
            removed_count: 0,
            modified_count: 0,
            unchanged_count: 0,
            foreground_app: curr.foreground_app.clone(),
        };
    };

    if prev.foreground_app != curr.foreground_app {
        return AxTreeDiffResult {
            mode: "full".into(),
            generation: curr.generation,
            previous_generation: Some(prev.generation),
            changed: true,
            fallback_reason: Some("foreground_app_changed".into()),
            text: curr.rendered_tree.clone(),
            added_count: curr.nodes.len(),
            removed_count: prev.nodes.len(),
            modified_count: 0,
            unchanged_count: 0,
            foreground_app: curr.foreground_app.clone(),
        };
    }

    if overlap_ratio < MIN_SCREEN_OVERLAP_RATIO && !prev.nodes.is_empty() && !curr.nodes.is_empty()
    {
        return AxTreeDiffResult {
            mode: "full".into(),
            generation: curr.generation,
            previous_generation: Some(prev.generation),
            changed: true,
            fallback_reason: Some("screen_changed".into()),
            text: curr.rendered_tree.clone(),
            added_count: curr.nodes.len(),
            removed_count: prev.nodes.len(),
            modified_count: 0,
            unchanged_count: 0,
            foreground_app: curr.foreground_app.clone(),
        };
    }

    let prev_filtered: Vec<&AxDiffNodeSummary> = prev
        .nodes
        .iter()
        .filter(|n| {
            !is_volatile_status_bar_node(n.label.as_deref(), &n.role, n.frame, prev.screen_height)
        })
        .collect();
    let curr_filtered: Vec<&AxDiffNodeSummary> = curr
        .nodes
        .iter()
        .filter(|n| {
            !is_volatile_status_bar_node(n.label.as_deref(), &n.role, n.frame, curr.screen_height)
        })
        .collect();

    let prev_by_ref: HashMap<&str, &AxDiffNodeSummary> = prev_filtered
        .iter()
        .map(|&n| (n.ref_id.as_str(), n))
        .collect();
    let curr_by_ref: HashMap<&str, &AxDiffNodeSummary> = curr_filtered
        .iter()
        .map(|&n| (n.ref_id.as_str(), n))
        .collect();

    let mut diff_lines: Vec<String> = Vec::new();
    let mut added_count = 0usize;
    let mut removed_count = 0usize;
    let mut modified_count = 0usize;
    let mut unchanged_count = 0usize;

    for &node in &curr_filtered {
        match prev_by_ref.get(node.ref_id.as_str()) {
            None => {
                added_count += 1;
                let crumb = node
                    .parent_breadcrumb
                    .as_deref()
                    .map(|c| format!(" (in {c})"))
                    .unwrap_or_default();
                diff_lines.push(format!("+ {}{crumb}", node.rendered_line));
            }
            Some(&old) => {
                let mut changes = Vec::new();
                if old.label != node.label {
                    changes.push(format!(
                        "label: {:?} -> {:?}",
                        old.label.as_deref().unwrap_or(""),
                        node.label.as_deref().unwrap_or("")
                    ));
                }
                if old.value != node.value {
                    changes.push(format!(
                        "val: {:?} -> {:?}",
                        old.value.as_deref().unwrap_or(""),
                        node.value.as_deref().unwrap_or("")
                    ));
                }
                if old.enabled != node.enabled {
                    changes.push(format!("enabled: {} -> {}", old.enabled, node.enabled));
                }
                if old.checked != node.checked {
                    changes.push(format!("checked: {} -> {}", old.checked, node.checked));
                }
                if old.selected != node.selected {
                    changes.push(format!("selected: {} -> {}", old.selected, node.selected));
                }
                if old.expanded != node.expanded {
                    changes.push(format!("expanded: {} -> {}", old.expanded, node.expanded));
                }
                if old.focused != node.focused {
                    changes.push(format!("focused: {} -> {}", old.focused, node.focused));
                }
                if changes.is_empty() {
                    unchanged_count += 1;
                } else {
                    modified_count += 1;
                    diff_lines.push(format!("~ {} [{}]", node.rendered_line, changes.join(", ")));
                }
            }
        }
    }

    for &old in &prev_filtered {
        if !curr_by_ref.contains_key(old.ref_id.as_str()) {
            removed_count += 1;
            diff_lines.push(format!("- {}", old.rendered_line));
        }
    }

    let total_delta = added_count + removed_count + modified_count;
    if total_delta == 0 {
        return AxTreeDiffResult {
            mode: "unchanged".into(),
            generation: curr.generation,
            previous_generation: Some(prev.generation),
            changed: false,
            fallback_reason: None,
            text: format!(
                "# unchanged since gen={} ({unchanged_count} nodes, refs preserved)",
                prev.generation
            ),
            added_count: 0,
            removed_count: 0,
            modified_count: 0,
            unchanged_count,
            foreground_app: curr.foreground_app.clone(),
        };
    }

    let delta_ratio = total_delta as f64 / curr_filtered.len().max(1) as f64;
    if delta_ratio >= MAX_DIFF_DELTA_RATIO && curr_filtered.len() >= 4 {
        return AxTreeDiffResult {
            mode: "full".into(),
            generation: curr.generation,
            previous_generation: Some(prev.generation),
            changed: true,
            fallback_reason: Some("delta_too_large".into()),
            text: curr.rendered_tree.clone(),
            added_count,
            removed_count,
            modified_count,
            unchanged_count,
            foreground_app: curr.foreground_app.clone(),
        };
    }

    let (truncated_body, _) = truncate_head_tail(diff_lines, max_lines);
    let mut lines = Vec::with_capacity(truncated_body.len() + 1);
    lines.push(format!(
        "# diff gen={} vs gen={} (+{added_count} -{removed_count} ~{modified_count}, unchanged={unchanged_count}, refs preserved)",
        curr.generation, prev.generation
    ));
    lines.extend(truncated_body);

    AxTreeDiffResult {
        mode: "diff".into(),
        generation: curr.generation,
        previous_generation: Some(prev.generation),
        changed: true,
        fallback_reason: None,
        text: lines.join("\n"),
        added_count,
        removed_count,
        modified_count,
        unchanged_count,
        foreground_app: curr.foreground_app.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_iphone_protocol::{AxAppInfo, AxElement};

    fn make_screen(bundle: &str, elements: Vec<AxElement>) -> AxScreen {
        AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some(bundle.into()),
                pid: 100,
                bundle_id: Some(bundle.into()),
            }],
            element_count: elements.len(),
            elements,
        }
    }

    fn el(id: &str, role: &str, label: &str, val: Option<&str>, y: f64) -> AxElement {
        AxElement {
            id: id.into(),
            role: role.into(),
            label: Some(label.into()),
            value: val.map(str::to_string),
            identifier: Some(id.into()),
            hint: None,
            frame: Some(AxRect {
                x: 16.0,
                y,
                w: 361.0,
                h: 44.0,
            }),
            traits: vec![],
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 100,
            app_pid: Some(100),
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[test]
    fn incremental_diff_preserves_refs_and_ignores_status_bar_clock_ticks() {
        let mut next_ref = 1u64;
        let opts = AxDslOptions::default();

        let s1 = make_screen(
            "com.apple.Preferences",
            vec![
                el("clk", "static_text", "9:41", None, 4.0),
                el("wifi", "switch", "Wi-Fi", Some("0"), 120.0),
                el("bt", "button", "Bluetooth", Some("On"), 180.0),
                el("gen", "button", "General", None, 240.0),
                el("disp", "button", "Display", None, 300.0),
            ],
        );
        let (snap1, diff1) = compute_ax_tree_diff(None, &s1, None, &opts, 1, &mut next_ref);
        assert_eq!(diff1.mode, "full");
        assert_eq!(
            diff1.fallback_reason.as_deref(),
            Some("no_previous_snapshot")
        );

        // Clock ticks 9:41 -> 9:42 ONLY => unchanged!
        let s2 = make_screen(
            "com.apple.Preferences",
            vec![
                el("clk", "static_text", "9:42", None, 4.0),
                el("wifi", "switch", "Wi-Fi", Some("0"), 120.0),
                el("bt", "button", "Bluetooth", Some("On"), 180.0),
                el("gen", "button", "General", None, 240.0),
                el("disp", "button", "Display", None, 300.0),
            ],
        );
        let (snap2, diff2) = compute_ax_tree_diff(Some(&snap1), &s2, None, &opts, 2, &mut next_ref);
        assert_eq!(
            diff2.mode, "unchanged",
            "clock tick should be ignored:\n{}",
            diff2.text
        );
        assert!(!diff2.changed);

        // Toggle Wi-Fi switch on + add banner => incremental ~ and + preserving refs!
        let s3 = make_screen(
            "com.apple.Preferences",
            vec![
                el("clk", "static_text", "9:42", None, 4.0),
                el("wifi", "switch", "Wi-Fi", Some("1"), 120.0),
                el("bt", "button", "Bluetooth", Some("On"), 180.0),
                el("gen", "button", "General", None, 240.0),
                el("disp", "button", "Display", None, 300.0),
                el("banner", "static_text", "Connected to HomeNet", None, 360.0),
            ],
        );
        let (snap3, diff3) = compute_ax_tree_diff(Some(&snap2), &s3, None, &opts, 3, &mut next_ref);
        assert_eq!(
            diff3.mode, "diff",
            "expected incremental diff:\n{}",
            diff3.text
        );
        assert_eq!(diff3.modified_count, 1);
        assert_eq!(diff3.added_count, 1);
        assert!(diff3.text.contains("~ [e2] switch (checked) \"Wi-Fi\""));
        assert!(diff3.text.contains("+ [e6] text \"Connected to HomeNet\""));

        // Foreground app changes => automatic fallback to full tree + fresh ref counter!
        let s4 = make_screen(
            "com.apple.mobilesafari",
            vec![el("url", "search", "Address", None, 80.0)],
        );
        let (_snap4, diff4) =
            compute_ax_tree_diff(Some(&snap3), &s4, None, &opts, 4, &mut next_ref);
        assert_eq!(diff4.mode, "full");
        assert_eq!(
            diff4.fallback_reason.as_deref(),
            Some("foreground_app_changed")
        );
        assert!(diff4.text.contains("[e1] search (editable) \"Address\""));
    }
}
