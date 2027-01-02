//! Aside-style compact indented Accessibility Tree DSL renderer & distiller.
//!
//! Transforms verbose iOS `AxScreen` / `UiElement` hierarchies into compact indented text
//! (`[e12] button (disabled) "Submit"`) achieving 60–80% token reduction while preserving
//! structural hierarchy, disabled/selected/checked/expanded/focused states, semantic rows,
//! duplicate-control `in:<row>` disambiguation, active `@eN` ID stability under `query` /
//! `scope` / `interactive` / `max_depth` filters, and 80/20 head-tail budget truncation.

use std::collections::{HashMap, HashSet};

use agent_iphone_protocol::{AxElement, AxRect, AxScreen};
use agent_iphone_vision::{UiElement, is_interactive_ui_role};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

/// Default maximum line budget for compact tree output before 80/20 head-tail truncation.
pub const DEFAULT_AX_DSL_MAX_LINES: usize = 160;

/// Output representation format for `read` and `observe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AxOutputFormat {
    /// Legacy full JSON payload (default for existing callers).
    #[default]
    Json,
    /// Aside-style compact indented AX text DSL (`[e12] button (disabled) "Submit"`).
    Tree,
    /// Incremental structural tree diff (`+`/`-`/`~`) against previous generation,
    /// automatically falling back to full tree on app/screen change.
    Diff,
}

impl AxOutputFormat {
    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "json" => Ok(Self::Json),
            "tree" | "dsl" | "compact" => Ok(Self::Tree),
            "diff" | "auto_diff" | "delta" => Ok(Self::Diff),
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("unsupported format {other:?}; expected 'tree', 'diff', or 'json'"),
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Tree => "tree",
            Self::Diff => "diff",
        }
    }
}

/// Filtering and rendering options for [`render_ax_dsl`] / [`render_ui_elements_dsl`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AxDslOptions {
    /// Case-insensitive substring / `|`-alternation filter preserving active `@eN` IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// Subtree scope selector (`@eN`, `eN`, AX `id`, `identifier`, or label substring).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Emit only interactive controls plus minimal heading/row/dialog ancestor breadcrumbs.
    #[serde(default)]
    pub interactive: bool,
    /// Maximum rendered tree depth (`0` = top-level children only); deeper nodes collapse to `(+M children)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Line budget for 80/20 head-tail truncation (`None` = [`DEFAULT_AX_DSL_MAX_LINES`], `Some(0)` = unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_lines: Option<usize>,
    /// Append compact `@(cx,cy)` centers on each line.
    #[serde(default)]
    pub include_bounds: bool,
    /// Keep offscreen elements in the distilled tree.
    #[serde(default)]
    pub include_offscreen: bool,
}

/// Compact ref entry mapping an emitted `@eN` ref back to its AX metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxDslRefEntry {
    #[serde(rename = "ref")]
    pub ref_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_id: Option<String>,
    pub role: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<AxRect>,
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

/// Distilled semantic tree node used by both `ax_dsl` and `ax_diff`.
#[derive(Debug, Clone, PartialEq)]
pub struct AxDslNode {
    pub ref_id: Option<String>,
    pub ax_id: Option<String>,
    pub role: String,
    pub label: Option<String>,
    pub value: Option<String>,
    pub identifier: Option<String>,
    pub hint: Option<String>,
    pub disambiguator: Option<String>,
    pub enabled: bool,
    pub selected: bool,
    pub checked: bool,
    pub expanded: bool,
    pub focused: bool,
    pub interactive: bool,
    pub scrollable: bool,
    pub editable: bool,
    pub on_screen: bool,
    pub frame: Option<AxRect>,
    pub children: Vec<AxDslNode>,
}

/// Rendered Aside-style compact AX DSL output + ref metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxDslResult {
    pub text: String,
    pub total_nodes: usize,
    pub emitted_nodes: usize,
    pub truncated_lines: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_app: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ref_map: Vec<AxDslRefEntry>,
}

/// Normalize verbose iOS/XCUITest role names into compact canonical DSL roles.
pub fn normalize_dsl_role(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("xcuielementtype")
        .or_else(|| lower.strip_prefix("ax"))
        .unwrap_or(&lower);
    match stripped {
        "" | "unknown" | "element" | "any" => "other".into(),
        "statictext" | "static_text" | "label" => "text".into(),
        "textfield" | "text_field" | "edittext" | "edit_text" => "input".into(),
        "securetextfield" | "secure_text_field" => "secure_input".into(),
        "searchfield" | "search_field" => "search".into(),
        "textview" | "text_view" => "textarea".into(),
        "toggle" => "switch".into(),
        "checkbox" | "check_box" => "checkbox".into(),
        "radiobutton" | "radio_button" => "radio".into(),
        "scrollview" | "scroll_view" | "scrollarea" | "scroll_area" => "scroll".into(),
        "table" | "collectionview" | "collection_view" | "outline" => "list".into(),
        "cell" | "tablerow" | "table_row" => "row".into(),
        "navigationbar" | "navigation_bar" => "navbar".into(),
        "tabbar" | "tab_bar" => "tabbar".into(),
        "toolbar" => "toolbar".into(),
        "tabgroup" | "tab_group" => "tabs".into(),
        "webview" | "webarea" | "web_area" => "webview".into(),
        "activityindicator" | "activity_indicator" | "busyindicator" | "busy_indicator" => {
            "spinner".into()
        }
        "progressindicator" | "progress_indicator" => "progress".into(),
        "segmentedcontrol" | "segmented_control" => "segmented".into(),
        "pickerwheel" | "picker_wheel" => "picker".into(),
        "datepicker" | "date_picker" => "date_picker".into(),
        "keyboardkey" | "keyboard_key" => "key".into(),
        "menuitem" | "menu_item" => "menu_item".into(),
        "dialog" | "sheet" | "alert" => stripped.into(),
        other => other.into(),
    }
}

/// Derive `(checked, expanded, editable, scrollable, interactive)` flags from an `AxElement`.
pub fn derive_ax_state_flags(el: &AxElement) -> (bool, bool, bool, bool, bool) {
    let role = normalize_dsl_role(&el.role);
    let has_trait = |needle: &str| {
        el.traits
            .iter()
            .any(|t| t.trim().eq_ignore_ascii_case(needle))
    };

    let val_lower = el
        .value
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let is_toggle_role = matches!(role.as_str(), "switch" | "checkbox" | "radio");
    let checked = has_trait("checked")
        || (is_toggle_role
            && matches!(val_lower.as_str(), "1" | "on" | "true" | "checked" | "yes"))
        || (is_toggle_role && el.selected);

    let expanded = has_trait("expanded")
        || matches!(val_lower.as_str(), "expanded" | "open")
            && matches!(role.as_str(), "disclosure_triangle" | "button" | "row");

    let editable = matches!(
        role.as_str(),
        "input" | "secure_input" | "search" | "textarea"
    ) || has_trait("editable")
        || has_trait("text_entry");

    let scrollable = matches!(role.as_str(), "scroll" | "list" | "webview")
        || has_trait("scrollable")
        || has_trait("adjustable");

    let interactive = is_interactive_ui_role(&el.role)
        || is_interactive_ui_role(&role)
        || editable
        || is_toggle_role
        || has_trait("button")
        || has_trait("link")
        || has_trait("adjustable")
        || has_trait("clickable")
        || has_trait("plays_sound");

    (checked, expanded, editable, scrollable, interactive)
}

fn is_decorative_wrapper_role(role: &str) -> bool {
    matches!(
        role,
        "other" | "group" | "view" | "layout_area" | "layoutarea" | "split_group" | "window"
    )
}

fn is_semantic_container_role(role: &str) -> bool {
    matches!(
        role,
        "list"
            | "scroll"
            | "dialog"
            | "alert"
            | "sheet"
            | "tabbar"
            | "navbar"
            | "toolbar"
            | "webview"
            | "row"
            | "heading"
            | "segmented"
            | "tabs"
            | "keyboard"
    )
}

fn is_primary_row_control(role: &str) -> bool {
    matches!(role, "switch" | "checkbox" | "radio" | "slider" | "stepper")
}

fn clean_opt_str(s: Option<&str>) -> Option<String> {
    let trimmed = s?.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Normalize multi-line Flutter/SwiftUI concatenated labels cleanly
    if trimmed.contains('\n') {
        let joined: Vec<&str> = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if joined.is_empty() {
            None
        } else {
            Some(joined.join(" — "))
        }
    } else {
        Some(trimmed.to_string())
    }
}

fn format_ref_tag(ref_id: &str) -> String {
    let stripped = ref_id.strip_prefix('@').unwrap_or(ref_id);
    format!("[{stripped}]")
}

fn find_atomic_redaction_token_end(chars: &[char], cut: usize) -> Option<usize> {
    const MAX_MARKER_LEN: usize = 48;
    let search_start = cut.saturating_sub(MAX_MARKER_LEN);
    // Walk backward from `cut` to check whether `cut` falls strictly inside an atomic
    // `<redacted:...>` / `[REDACTED:...]` / `<TOKEN#xxxxx>` placeholder.
    for start in (search_start..cut).rev() {
        let open = chars[start];
        if open != '<' && open != '[' {
            continue;
        }
        let close = if open == '<' { '>' } else { ']' };
        // If a closing delimiter already appeared before `cut`, this token ended before `cut`.
        if chars[start + 1..cut].contains(&close) {
            break;
        }
        let max_end = (start + MAX_MARKER_LEN).min(chars.len());
        let Some(rel_end) = chars[cut..max_end].iter().position(|&c| c == close) else {
            continue;
        };
        let end = cut + rel_end + 1;
        let token: String = chars[start..end].iter().collect();
        let is_pseudonym = token.starts_with('<')
            && token.ends_with('>')
            && token
                .get(1..token.len().saturating_sub(1))
                .and_then(|inner| inner.split_once('#'))
                .is_some_and(|(prefix, suffix)| {
                    !prefix.is_empty()
                        && prefix.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
                        && suffix.len() == 5
                        && suffix
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                });
        let is_marker = (token.starts_with("<redacted:") && token.ends_with('>'))
            || (token.starts_with("[REDACTED:") && token.ends_with(']'))
            || is_pseudonym;
        if is_marker {
            return Some(end);
        }
    }
    None
}

fn escape_quoted(s: &str, max_chars: usize) -> String {
    // Only materialize at most `max_chars + 49` chars so oversized device-controlled AX strings
    // cannot trigger unbounded `Vec<char>` allocation while still supporting atomic marker lookahead.
    let chars: Vec<char> = s.chars().take(max_chars.saturating_add(49)).collect();
    let effective_limit = if chars.len() > max_chars {
        find_atomic_redaction_token_end(&chars, max_chars).unwrap_or(max_chars)
    } else {
        chars.len()
    };
    let mut out = String::with_capacity(s.len().min(effective_limit) + 2);
    for (count, &ch) in chars.iter().enumerate() {
        if count >= effective_limit {
            out.push('…');
            break;
        }
        match ch {
            '"' => out.push_str("\\\""),
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Build a distilled `Vec<AxDslNode>` from an `AxScreen` with optional existing `UiElement`s
/// so active `@eN` refs are preserved verbatim where possible.
pub fn build_distilled_dsl_tree(
    screen: &AxScreen,
    active_ui_elements: Option<&[UiElement]>,
    include_offscreen: bool,
) -> Vec<AxDslNode> {
    if screen.elements.is_empty() {
        return Vec::new();
    }

    // Build lookup from active UiElements to preserve their exact @eN ref IDs.
    let mut ui_by_id: HashMap<&str, &UiElement> = HashMap::new();
    let mut ui_by_role_label: HashMap<(String, String), Vec<&UiElement>> = HashMap::new();
    if let Some(els) = active_ui_elements {
        for el in els {
            if let Some(id) = el.identifier.as_deref().filter(|s| !s.is_empty()) {
                ui_by_id.entry(id).or_insert(el);
            }
            let key = (
                normalize_dsl_role(&el.role),
                el.label.trim().to_ascii_lowercase(),
            );
            ui_by_role_label.entry(key).or_default().push(el);
        }
    }

    // Track which active refs were claimed so we never duplicate a ref.
    let mut claimed_refs: HashSet<String> = HashSet::new();
    let mut max_active_num: u64 = 0;
    if let Some(els) = active_ui_elements {
        for el in els {
            if let Some(n) = el
                .ref_id
                .trim_start_matches('@')
                .strip_prefix('e')
                .and_then(|s| s.parse::<u64>().ok())
            {
                max_active_num = max_active_num.max(n);
            }
        }
    }

    let sx = if screen.width > 0.0 {
        active_ui_elements
            .map(|els| {
                els.iter()
                    .map(|e| (e.bounds.x + e.bounds.width).max(0) as f64)
                    .fold(0.0f64, f64::max)
                    .max(screen.width)
                    / screen.width
            })
            .unwrap_or(1.0)
            .clamp(1.0, 4.0)
    } else {
        1.0
    };

    let mut nodes: Vec<Option<AxDslNode>> = Vec::with_capacity(screen.elements.len());
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(screen.elements.len());
    for (idx, el) in screen.elements.iter().enumerate() {
        id_to_idx.insert(el.id.as_str(), idx);
    }

    for el in &screen.elements {
        let role = normalize_dsl_role(&el.role);
        let label = clean_opt_str(el.label.as_deref());
        let value = clean_opt_str(el.value.as_deref());
        let identifier = clean_opt_str(el.identifier.as_deref());
        let hint = clean_opt_str(el.hint.as_deref());
        let (checked, expanded, editable, scrollable, interactive) = derive_ax_state_flags(el);

        // Try matching an existing @eN ref from active_ui_elements
        let mut matched_ref: Option<String> = None;
        if let Some(ref ident) = identifier
            && let Some(ui) = ui_by_id.get(ident.as_str())
            && !claimed_refs.contains(&ui.ref_id)
        {
            matched_ref = Some(ui.ref_id.clone());
            claimed_refs.insert(ui.ref_id.clone());
        }
        if matched_ref.is_none()
            && let Some(ref lbl) = label
            && let Some(cands) = ui_by_role_label.get(&(role.clone(), lbl.to_ascii_lowercase()))
        {
            let mut best: Option<(&UiElement, f64)> = None;
            for cand in cands {
                if claimed_refs.contains(&cand.ref_id) {
                    continue;
                }
                let dist = match el.frame {
                    Some(f) => {
                        let cx = (f.x + f.w * 0.5) * sx;
                        let cy = (f.y + f.h * 0.5) * sx;
                        ((cx - f64::from(cand.center.x)).powi(2)
                            + (cy - f64::from(cand.center.y)).powi(2))
                        .sqrt()
                    }
                    None => 0.0,
                };
                if best.is_none_or(|(_, d)| dist < d) {
                    best = Some((cand, dist));
                }
            }
            if let Some((cand, _)) = best {
                matched_ref = Some(cand.ref_id.clone());
                claimed_refs.insert(cand.ref_id.clone());
            }
        }

        nodes.push(Some(AxDslNode {
            ref_id: matched_ref,
            ax_id: Some(el.id.clone()),
            role,
            label,
            value,
            identifier,
            hint,
            disambiguator: None,
            enabled: el.enabled,
            selected: el.selected,
            checked,
            expanded,
            focused: el.focused,
            interactive,
            scrollable,
            editable,
            on_screen: el.on_screen,
            frame: el.frame,
            children: Vec::new(),
        }));
    }

    // Reconstruct parent -> children hierarchy using explicit `parent` links, falling back
    // to depth-based nesting if `parent` is absent.
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); screen.elements.len()];
    let mut roots: Vec<usize> = Vec::new();
    let mut depth_stack: Vec<(usize, usize)> = Vec::new(); // (depth, idx)

    for (idx, el) in screen.elements.iter().enumerate() {
        let mut parent_idx = el
            .parent
            .as_deref()
            .and_then(|pid| id_to_idx.get(pid).copied())
            .filter(|&p| p != idx);

        if parent_idx.is_none() && el.depth > 0 {
            while let Some(&(d, _)) = depth_stack.last() {
                if d >= el.depth {
                    depth_stack.pop();
                } else {
                    break;
                }
            }
            if let Some(&(_, p)) = depth_stack.last() {
                parent_idx = Some(p);
            }
        }
        depth_stack.push((el.depth, idx));

        if let Some(p) = parent_idx {
            children_of[p].push(idx);
        } else {
            roots.push(idx);
        }
    }

    fn assemble(
        idx: usize,
        nodes: &mut [Option<AxDslNode>],
        children_of: &[Vec<usize>],
        visiting: &mut HashSet<usize>,
    ) -> Option<AxDslNode> {
        if !visiting.insert(idx) {
            return None;
        }
        let mut node = nodes[idx].take()?;
        for &c in &children_of[idx] {
            if let Some(child) = assemble(c, nodes, children_of, visiting) {
                node.children.push(child);
            }
        }
        visiting.remove(&idx);
        Some(node)
    }

    let mut visiting = HashSet::new();
    let mut forest: Vec<AxDslNode> = Vec::new();
    for r in roots {
        if let Some(root_node) = assemble(r, &mut nodes, &children_of, &mut visiting) {
            // Unwrap top-level `application` / `window` roots directly into their children
            if matches!(root_node.role.as_str(), "application" | "window") {
                forest.extend(root_node.children);
            } else {
                forest.push(root_node);
            }
        }
    }
    // Catch any disconnected nodes
    for idx in 0..nodes.len() {
        if nodes[idx].is_some()
            && let Some(n) = assemble(idx, &mut nodes, &children_of, &mut visiting)
        {
            forest.push(n);
        }
    }

    // Pass 1: Babel-style single-pass decorative wrapper collapsing
    let mut distilled = distill_nodes(forest, include_offscreen);

    // Pass 2: Semantic row grouping (label + value + switch/chevron)
    fold_semantic_rows(&mut distilled);

    // Pass 3: Assign monotonic `@eN` refs to any remaining ref-worthy nodes without colliding
    let mut next_seq = max_active_num + 1;
    assign_missing_refs(&mut distilled, &mut next_seq, &mut claimed_refs);

    // Pass 4: O(N) duplicate-control `in:<row>` disambiguation
    annotate_duplicate_disambiguators(&mut distilled);

    distilled
}

/// Build a distilled `Vec<AxDslNode>` directly from flat `UiElement`s (e.g. Vision/OCR/observe).
pub fn build_dsl_tree_from_ui_elements(elements: &[UiElement]) -> Vec<AxDslNode> {
    let mut out: Vec<AxDslNode> = elements
        .iter()
        .map(|el| {
            let role = normalize_dsl_role(&el.role);
            let interactive = el.is_interactive();
            let editable = matches!(
                role.as_str(),
                "input" | "secure_input" | "search" | "textarea"
            );
            let scrollable = matches!(role.as_str(), "scroll" | "list" | "webview");
            AxDslNode {
                ref_id: if el.ref_id.trim().is_empty() {
                    None
                } else {
                    Some(el.ref_id.clone())
                },
                ax_id: None,
                role,
                label: clean_opt_str(Some(el.label.as_str())),
                value: clean_opt_str(el.value.as_deref()),
                identifier: clean_opt_str(el.identifier.as_deref()),
                hint: clean_opt_str(el.hint.as_deref()),
                disambiguator: None,
                enabled: el.enabled,
                selected: el.selected,
                checked: el.checked,
                expanded: el.expanded,
                focused: el.focused,
                interactive,
                scrollable,
                editable,
                on_screen: true,
                frame: Some(AxRect {
                    x: f64::from(el.bounds.x),
                    y: f64::from(el.bounds.y),
                    w: f64::from(el.bounds.width),
                    h: f64::from(el.bounds.height),
                }),
                children: Vec::new(),
            }
        })
        .collect();
    annotate_duplicate_disambiguators(&mut out);
    out
}

/// Single-pass Babel-style post-order distiller:
/// - Drops offscreen/zero-area empty containers
/// - Drops nameless decorative images
/// - Unwraps single-child generic containers while hoisting `identifier`/`label`/`ref_id`
/// - Collapses name-repeating single static-text child into its parent control
/// - Merges adjacent inline static-text siblings on the same horizontal band
fn distill_nodes(nodes: Vec<AxDslNode>, include_offscreen: bool) -> Vec<AxDslNode> {
    let mut out = Vec::with_capacity(nodes.len());

    for mut node in nodes {
        node.children = distill_nodes(node.children, include_offscreen);

        // Drop offscreen leaf nodes unless explicitly requested or scrollable
        if !include_offscreen && !node.on_screen && node.children.is_empty() && !node.scrollable {
            continue;
        }

        // Drop zero-area non-scrollable leaf nodes that have no label/value
        if node.children.is_empty()
            && !node.scrollable
            && node.label.is_none()
            && node.value.is_none()
            && let Some(f) = node.frame
            && (f.w <= 0.0 || f.h <= 0.0)
        {
            continue;
        }

        // Drop nameless decorative images
        if node.role == "image"
            && !node.interactive
            && node.label.is_none()
            && node.value.is_none()
            && node.identifier.is_none()
            && node.children.is_empty()
        {
            continue;
        }

        // Drop empty non-interactive generic wrappers with no label/value/state
        let has_non_default_state =
            !node.enabled || node.selected || node.checked || node.expanded || node.focused;
        if is_decorative_wrapper_role(&node.role)
            && !node.interactive
            && !node.scrollable
            && !has_non_default_state
            && node.label.is_none()
            && node.value.is_none()
            && node.children.is_empty()
        {
            continue;
        }

        // Unwrap single-child generic decorative wrappers (hoisting identifier/label/ref_id)
        if is_decorative_wrapper_role(&node.role)
            && !node.interactive
            && !node.scrollable
            && !has_non_default_state
            && node.children.len() == 1
        {
            let mut child = node.children.remove(0);
            if child.identifier.is_none() && node.identifier.is_some() {
                child.identifier = node.identifier;
            }
            if child.label.is_none() && node.label.is_some() {
                child.label = node.label;
            }
            if child.ref_id.is_none() && node.ref_id.is_some() {
                child.ref_id = node.ref_id;
            }
            if child.hint.is_none() && node.hint.is_some() {
                child.hint = node.hint;
            }
            out.push(child);
            continue;
        }

        // Unwrap multi-child unlabeled decorative wrapper (flatten its children up)
        if is_decorative_wrapper_role(&node.role)
            && !node.interactive
            && !node.scrollable
            && !has_non_default_state
            && node.label.is_none()
            && node.value.is_none()
            && !node.children.is_empty()
        {
            out.extend(node.children);
            continue;
        }

        // Collapse single static-text child repeating parent's label (or filling parent's empty label)
        if node.children.len() == 1
            && node.children[0].role == "text"
            && node.children[0].children.is_empty()
            && !node.children[0].interactive
            && (node.interactive || node.role == "heading" || node.role == "row")
        {
            let child_lbl = node.children[0].label.as_deref();
            let same_label = match (node.label.as_deref(), child_lbl) {
                (Some(pl), Some(cl)) => pl.eq_ignore_ascii_case(cl),
                (None, Some(_)) => true,
                _ => false,
            };
            if same_label {
                let child = node.children.remove(0);
                if node.label.is_none() {
                    node.label = child.label;
                }
                if node.value.is_none() {
                    node.value = child.value;
                }
            }
        }

        out.push(node);
    }

    // Merge consecutive static-text siblings on the same horizontal line (within 8pt Y)
    let mut merged: Vec<AxDslNode> = Vec::with_capacity(out.len());
    for node in out {
        if node.role == "text"
            && !node.interactive
            && node.children.is_empty()
            && node.value.is_none()
            && !node.focused
            && let Some(prev) = merged.last_mut()
            && prev.role == "text"
            && !prev.interactive
            && prev.children.is_empty()
            && prev.value.is_none()
            && !prev.focused
            && let (Some(pf), Some(cf)) = (prev.frame, node.frame)
            && (pf.y - cf.y).abs() <= 8.0
            && (pf.h - cf.h).abs() <= 10.0
            && cf.x >= pf.x + pf.w - 4.0
            && cf.x - (pf.x + pf.w) <= 24.0
            && let (Some(pl), Some(cl)) = (prev.label.as_mut(), node.label.as_deref())
        {
            pl.push(' ');
            pl.push_str(cl);
            let new_right = (pf.x + pf.w).max(cf.x + cf.w);
            let new_bottom = (pf.y + pf.h).max(cf.y + cf.h);
            prev.frame = Some(AxRect {
                x: pf.x.min(cf.x),
                y: pf.y.min(cf.y),
                w: new_right - pf.x.min(cf.x),
                h: new_bottom - pf.y.min(cf.y),
            });
            continue;
        }
        merged.push(node);
    }
    merged
}

/// Fold semantic list/settings rows (`cell`/`row`/group containing 1–3 static text/value nodes
/// plus 0–1 primary interactive control like `switch`/`checkbox`/`slider`/disclosure chevron)
/// into a single concise row node carrying the control's state and action frame.
fn fold_semantic_rows(nodes: &mut [AxDslNode]) {
    for node in nodes.iter_mut() {
        fold_semantic_rows(&mut node.children);

        let is_row_candidate = node.role == "row"
            || (node.role == "group" && node.frame.is_some_and(|f| f.h > 0.0 && f.h <= 140.0));
        if !is_row_candidate || node.children.is_empty() || node.children.len() > 5 {
            continue;
        }

        // Require all children to be leaf nodes for clean single-row folding.
        if !node.children.iter().all(|c| c.children.is_empty()) {
            continue;
        }

        let mut text_parts: Vec<String> = Vec::new();
        let mut primary_controls: Vec<usize> = Vec::new();
        let mut other_interactive = 0usize;

        for (i, child) in node.children.iter().enumerate() {
            if is_primary_row_control(&child.role) {
                primary_controls.push(i);
            } else if child.role == "text" && !child.interactive {
                if let Some(ref l) = child.label {
                    text_parts.push(l.clone());
                } else if let Some(ref v) = child.value {
                    text_parts.push(v.clone());
                }
            } else if child.role == "button"
                && child.label.as_deref().is_none_or(|l| {
                    matches!(
                        l.trim().to_ascii_lowercase().as_str(),
                        "" | "chevron" | "disclosure" | "more info" | ">"
                    )
                })
            {
                // Trailing disclosure chevron — absorbed into the clickable row.
            } else if child.interactive {
                other_interactive += 1;
            }
        }

        if other_interactive > 0 || primary_controls.len() > 1 {
            continue;
        }

        if let Some(&ctrl_idx) = primary_controls.first() {
            let ctrl = node.children[ctrl_idx].clone();
            let mut label_parts: Vec<String> = Vec::new();
            if let Some(ref rl) = node.label
                && !text_parts.iter().any(|t| t.eq_ignore_ascii_case(rl))
            {
                label_parts.push(rl.clone());
            }
            for t in &text_parts {
                if !label_parts.iter().any(|p| p.eq_ignore_ascii_case(t)) {
                    label_parts.push(t.clone());
                }
            }
            if let Some(ref cl) = ctrl.label
                && !label_parts.iter().any(|p| p.eq_ignore_ascii_case(cl))
            {
                label_parts.push(cl.clone());
            }
            let combined_label = if label_parts.is_empty() {
                None
            } else {
                Some(label_parts.join(" — "))
            };
            node.role = ctrl.role;
            node.label = combined_label;
            node.value = ctrl.value.or_else(|| node.value.take());
            node.ref_id = ctrl.ref_id.or_else(|| node.ref_id.take());
            node.ax_id = ctrl.ax_id.or_else(|| node.ax_id.take());
            node.identifier = ctrl.identifier.or_else(|| node.identifier.take());
            node.enabled = node.enabled && ctrl.enabled;
            node.selected = ctrl.selected || node.selected;
            node.checked = ctrl.checked;
            node.expanded = ctrl.expanded;
            node.focused = ctrl.focused || node.focused;
            node.interactive = true;
            if ctrl.frame.is_some() {
                node.frame = ctrl.frame;
            }
            node.children.clear();
        } else if !text_parts.is_empty() && node.role == "row" {
            // Pure label + value (+ optional chevron) row
            let primary = text_parts[0].clone();
            let rest = &text_parts[1..];
            node.label = Some(primary);
            if node.value.is_none() && !rest.is_empty() {
                node.value = Some(rest.join(" · "));
            }
            node.interactive = true;
            node.children.clear();
        }
    }
}

fn assign_missing_refs(nodes: &mut [AxDslNode], next_seq: &mut u64, claimed: &mut HashSet<String>) {
    for node in nodes.iter_mut() {
        let wants_ref = node.interactive
            || node.focused
            || !node.enabled
            || node.label.is_some()
            || node.value.is_some();
        if node.ref_id.is_none() && wants_ref && !is_semantic_container_role(&node.role) {
            loop {
                let candidate = format!("@e{}", *next_seq);
                *next_seq += 1;
                if claimed.insert(candidate.clone()) {
                    node.ref_id = Some(candidate);
                    break;
                }
            }
        }
        assign_missing_refs(&mut node.children, next_seq, claimed);
    }
}

/// O(N) duplicate-control disambiguation pass: when >= 2 interactive nodes share the same
/// `(role, normalized_label)`, attach `in:"<nearest ancestor row/group/heading label>"` (or
/// fallback sibling text / `#index`) so duplicate controls like `"Delete"` or `"More"` are
/// unambiguously distinguishable.
fn annotate_duplicate_disambiguators(nodes: &mut [AxDslNode]) {
    fn count_keys(nodes: &[AxDslNode], counts: &mut HashMap<(String, String), usize>) {
        for n in nodes {
            if n.interactive
                && let Some(ref lbl) = n.label
            {
                let key = (n.role.clone(), lbl.trim().to_ascii_lowercase());
                *counts.entry(key).or_insert(0) += 1;
            }
            count_keys(&n.children, counts);
        }
    }

    let mut counts: HashMap<(String, String), usize> = HashMap::new();
    count_keys(nodes, &mut counts);
    if !counts.values().any(|&c| c >= 2) {
        return;
    }

    fn apply(
        nodes: &mut [AxDslNode],
        ancestor_ctx: Option<&str>,
        counts: &HashMap<(String, String), usize>,
        seen_idx: &mut HashMap<(String, String), usize>,
    ) {
        // Compute nearest sibling static-text context for flat lists without row wrappers.
        let sibling_text = nodes
            .iter()
            .find(|n| n.role == "text" && n.label.is_some())
            .and_then(|n| n.label.as_deref())
            .map(str::to_string);

        for n in nodes.iter_mut() {
            if n.interactive
                && let Some(ref lbl) = n.label
            {
                let key = (n.role.clone(), lbl.trim().to_ascii_lowercase());
                if counts.get(&key).copied().unwrap_or(0) >= 2 {
                    let occ = seen_idx.entry(key).or_insert(0);
                    *occ += 1;
                    let ctx = ancestor_ctx
                        .filter(|c| !c.eq_ignore_ascii_case(lbl))
                        .or_else(|| {
                            sibling_text
                                .as_deref()
                                .filter(|c| !c.eq_ignore_ascii_case(lbl))
                        });
                    n.disambiguator = Some(match ctx {
                        Some(c) => format!("in:\"{}\"", escape_quoted(c, 36)),
                        None => format!("#{occ}"),
                    });
                }
            }
            let child_ctx_owned = n
                .label
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let child_ctx = child_ctx_owned.as_deref().or(ancestor_ctx);
            apply(&mut n.children, child_ctx, counts, seen_idx);
        }
    }

    let mut seen_idx = HashMap::new();
    apply(nodes, None, &counts, &mut seen_idx);
}

fn node_matches_scope(node: &AxDslNode, scope: &str) -> bool {
    let want = scope.trim();
    if want.is_empty() {
        return false;
    }
    let want_bare = want.strip_prefix('@').unwrap_or(want);
    if let Some(ref r) = node.ref_id {
        let r_bare = r.strip_prefix('@').unwrap_or(r);
        if r.eq_ignore_ascii_case(want) || r_bare.eq_ignore_ascii_case(want_bare) {
            return true;
        }
    }
    if let Some(ref aid) = node.ax_id
        && aid.eq_ignore_ascii_case(want)
    {
        return true;
    }
    if let Some(ref ident) = node.identifier
        && ident.eq_ignore_ascii_case(want)
    {
        return true;
    }
    if let Some(ref lbl) = node.label
        && lbl
            .to_ascii_lowercase()
            .contains(&want.to_ascii_lowercase())
    {
        return true;
    }
    false
}

fn find_scope_subtree(nodes: &[AxDslNode], scope: &str) -> Option<AxDslNode> {
    for n in nodes {
        if node_matches_scope(n, scope) {
            return Some(n.clone());
        }
        if let Some(found) = find_scope_subtree(&n.children, scope) {
            return Some(found);
        }
    }
    None
}

fn node_matches_query(node: &AxDslNode, terms: &[String]) -> bool {
    if terms.is_empty() {
        return true;
    }
    let role_l = node.role.to_ascii_lowercase();
    let label_l = node.label.as_deref().unwrap_or("").to_ascii_lowercase();
    let val_l = node.value.as_deref().unwrap_or("").to_ascii_lowercase();
    let id_l = node
        .identifier
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let ref_l = node.ref_id.as_deref().unwrap_or("").to_ascii_lowercase();
    terms.iter().any(|t| {
        role_l.contains(t)
            || label_l.contains(t)
            || val_l.contains(t)
            || id_l.contains(t)
            || ref_l.contains(t)
    })
}

fn parse_query_terms(query: &str) -> Vec<String> {
    // Strip optional JS `/pattern/i` delimiters if passed
    let trimmed = query.trim();
    let unwrapped = trimmed
        .strip_prefix('/')
        .and_then(|rest| rest.rsplit_once('/').map(|(body, _flags)| body))
        .unwrap_or(trimmed);
    unwrapped
        .split('|')
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|p| !p.is_empty())
        .collect()
}

fn filter_nodes_preserving_refs(
    nodes: &[AxDslNode],
    terms: &[String],
    interactive_only: bool,
) -> Vec<AxDslNode> {
    let mut out = Vec::new();
    for n in nodes {
        let kept_children = filter_nodes_preserving_refs(&n.children, terms, interactive_only);
        let self_matches_query = node_matches_query(n, terms);
        let self_matches_interactive = !interactive_only || n.interactive || n.focused;
        if (self_matches_query && self_matches_interactive) || !kept_children.is_empty() {
            let mut copy = n.clone();
            copy.children = kept_children;
            out.push(copy);
        }
    }
    out
}

fn count_tree_nodes(nodes: &[AxDslNode]) -> usize {
    nodes
        .iter()
        .map(|n| 1 + count_tree_nodes(&n.children))
        .sum()
}

fn collect_ref_entries(nodes: &[AxDslNode], out: &mut Vec<AxDslRefEntry>) {
    for n in nodes {
        if let Some(ref r) = n.ref_id {
            out.push(AxDslRefEntry {
                ref_id: r.clone(),
                ax_id: n.ax_id.clone(),
                role: n.role.clone(),
                label: n.label.clone().unwrap_or_default(),
                value: n.value.clone(),
                identifier: n.identifier.clone(),
                enabled: n.enabled,
                frame: n.frame,
            });
        }
        collect_ref_entries(&n.children, out);
    }
}

/// Format a single `AxDslNode` line (without leading indentation).
pub fn format_dsl_node_line(node: &AxDslNode, include_bounds: bool) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(6);
    if let Some(ref r) = node.ref_id {
        parts.push(format_ref_tag(r));
    }
    parts.push(node.role.clone());

    let mut flags: Vec<&str> = Vec::new();
    if !node.enabled {
        flags.push("disabled");
    }
    if node.focused {
        flags.push("focused");
    }
    if node.checked {
        flags.push("checked");
    }
    if node.selected && !node.checked {
        flags.push("selected");
    }
    if node.expanded {
        flags.push("expanded");
    }
    if node.editable {
        flags.push("editable");
    }
    if node.scrollable {
        flags.push("scrollable");
    }
    if !flags.is_empty() {
        parts.push(format!("({})", flags.join(", ")));
    }

    if let Some(ref lbl) = node.label {
        parts.push(format!("\"{}\"", escape_quoted(lbl, 96)));
    }
    if let Some(ref val) = node.value
        && node
            .label
            .as_deref()
            .is_none_or(|l| !l.eq_ignore_ascii_case(val))
    {
        parts.push(format!("val=\"{}\"", escape_quoted(val, 64)));
    }
    if let Some(ref dis) = node.disambiguator {
        parts.push(dis.clone());
    }
    if include_bounds && let Some(f) = node.frame {
        let cx = (f.x + f.w * 0.5).round() as i64;
        let cy = (f.y + f.h * 0.5).round() as i64;
        parts.push(format!("@({cx},{cy})"));
    }
    parts.join(" ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LandmarkPriority {
    None = 0,
    /// Primary/sticky CTA buttons (bottom-band buttons or buttons inside tabbar/toolbar/alert/sheet).
    Cta = 1,
    /// Navigation/tab/toolbar chrome (`navbar`, `tabbar`, `toolbar`).
    Chrome = 2,
    /// Editable inputs (`input`, `secure_input`, `search`, `textarea`).
    EditableInput = 3,
    /// Active modal/alert/sheet containers.
    Modal = 4,
    /// Currently focused element.
    Focused = 5,
}

#[derive(Debug, Clone)]
struct TaggedLine {
    text: String,
    priority: LandmarkPriority,
    parent_line_idx: Option<usize>,
}

fn classify_landmark_priority(
    node: &AxDslNode,
    screen_height: f64,
    in_chrome_or_modal: bool,
) -> LandmarkPriority {
    if node.focused {
        return LandmarkPriority::Focused;
    }
    let role = node.role.as_str();
    if matches!(role, "alert" | "sheet" | "dialog") {
        return LandmarkPriority::Modal;
    }
    if node.editable
        || matches!(
            role,
            "input"
                | "secure_input"
                | "search"
                | "textarea"
                | "text_field"
                | "secure_text_field"
                | "search_field"
                | "text_view"
        )
    {
        return LandmarkPriority::EditableInput;
    }
    if matches!(
        role,
        "navbar" | "tabbar" | "toolbar" | "navigation_bar" | "tab_bar"
    ) {
        return LandmarkPriority::Chrome;
    }
    if matches!(role, "button" | "tab") {
        let is_bottom_band = screen_height > 0.0
            && node
                .frame
                .is_some_and(|f| f.h > 0.0 && (f.y + f.h) >= screen_height * 0.78);
        if in_chrome_or_modal || is_bottom_band {
            return LandmarkPriority::Cta;
        }
    }
    LandmarkPriority::None
}

#[allow(clippy::too_many_arguments)]
fn render_tagged_tree_lines(
    nodes: &[AxDslNode],
    depth: usize,
    max_depth: Option<usize>,
    include_bounds: bool,
    screen_height: f64,
    in_chrome_or_modal: bool,
    parent_line_idx: Option<usize>,
    lines: &mut Vec<TaggedLine>,
    focused_ref: &mut Option<String>,
) {
    let indent = "  ".repeat(depth);
    for node in nodes {
        if node.focused && focused_ref.is_none() {
            *focused_ref = node.ref_id.clone();
        }
        let priority = classify_landmark_priority(node, screen_height, in_chrome_or_modal);
        let child_in_chrome_or_modal = in_chrome_or_modal
            || matches!(
                node.role.as_str(),
                "tabbar" | "toolbar" | "alert" | "sheet" | "dialog" | "tab_bar"
            );
        let mut line = format!("{indent}{}", format_dsl_node_line(node, include_bounds));
        if let Some(md) = max_depth
            && depth >= md
            && !node.children.is_empty()
        {
            let hidden = count_tree_nodes(&node.children);
            line.push_str(&format!(" (+{hidden} children)"));
            lines.push(TaggedLine {
                text: line,
                priority,
                parent_line_idx,
            });
            continue;
        }
        let my_idx = lines.len();
        lines.push(TaggedLine {
            text: line,
            priority,
            parent_line_idx,
        });
        if !node.children.is_empty() {
            render_tagged_tree_lines(
                &node.children,
                depth + 1,
                max_depth,
                include_bounds,
                screen_height,
                child_in_chrome_or_modal,
                Some(my_idx),
                lines,
                focused_ref,
            );
        }
    }
}

/// Landmark-protected 80/20 head-tail truncation:
/// 1. Reserves budget for protected landmarks (`Focused > Modal > EditableInput > Chrome > Cta`)
///    and their minimal ancestor indentation headers.
/// 2. Fills remaining budget with an 80% head / 20% tail allocation over non-landmark lines.
/// 3. Emits selected lines in original document order with concise `... (N lines omitted) ...`
///    markers at each omitted contiguous gap, strictly honoring `out.len() <= max_lines`
///    (when `max_lines >= 3`) and returning the exact count of omitted original lines.
fn truncate_with_landmarks(lines: Vec<TaggedLine>, max_lines: usize) -> (Vec<String>, usize) {
    let n = lines.len();
    if max_lines == 0 || n <= max_lines {
        return (lines.into_iter().map(|l| l.text).collect(), 0);
    }
    if max_lines < 3 {
        let mut idxs: Vec<usize> = (0..n).collect();
        idxs.sort_by(|&a, &b| {
            lines[b]
                .priority
                .cmp(&lines[a].priority)
                .then_with(|| a.cmp(&b))
        });
        idxs.truncate(max_lines);
        idxs.sort_unstable();
        let omitted = n.saturating_sub(idxs.len());
        let out = idxs.into_iter().map(|i| lines[i].text.clone()).collect();
        return (out, omitted);
    }

    let mut selected = vec![false; n];
    let mut selected_count = 0usize;
    // Initially all `n` lines are unselected -> 1 contiguous omitted gap.
    let mut gap_count = 1usize;

    let try_select = |idx: usize,
                      selected: &mut [bool],
                      selected_count: &mut usize,
                      gap_count: &mut usize|
     -> bool {
        if selected[idx] {
            return true;
        }
        let left_false = idx > 0 && !selected[idx - 1];
        let right_false = idx + 1 < n && !selected[idx + 1];
        let delta_gaps: isize = match (left_false, right_false) {
            (true, true) => 1,
            (false, false) => -1,
            _ => 0,
        };
        let next_gaps = (*gap_count as isize + delta_gaps) as usize;
        let next_rendered = (*selected_count + 1) + next_gaps;
        if next_rendered <= max_lines {
            selected[idx] = true;
            *selected_count += 1;
            *gap_count = next_gaps;
            true
        } else {
            false
        }
    };

    // Phase 1: Reserve protected landmarks in strict priority order.
    let mut landmark_idxs: Vec<usize> = (0..n)
        .filter(|&i| lines[i].priority > LandmarkPriority::None)
        .collect();
    landmark_idxs.sort_by(|&a, &b| {
        lines[b]
            .priority
            .cmp(&lines[a].priority)
            .then_with(|| a.cmp(&b))
    });

    let mut chosen_landmarks: Vec<usize> = Vec::new();
    for idx in landmark_idxs {
        if try_select(idx, &mut selected, &mut selected_count, &mut gap_count) {
            chosen_landmarks.push(idx);
        }
    }

    // Also include minimal ancestor headers for selected landmarks while budget permits.
    for idx in chosen_landmarks {
        let mut chain = Vec::new();
        let mut cur = lines[idx].parent_line_idx;
        while let Some(p) = cur {
            chain.push(p);
            cur = lines[p].parent_line_idx;
        }
        for p in chain.into_iter().rev() {
            let _ = try_select(p, &mut selected, &mut selected_count, &mut gap_count);
        }
    }

    // Phase 2: Fill remaining budget using 80/20 head-tail allocation from non-landmark lines.
    let remaining = max_lines.saturating_sub(selected_count + gap_count);
    let head_budget = ((remaining as f64) * 0.80).floor() as usize;
    let tail_budget = remaining.saturating_sub(head_budget);

    let mut head_added = 0usize;
    for i in 0..n {
        if head_added >= head_budget || selected_count + gap_count >= max_lines {
            break;
        }
        if !selected[i] && try_select(i, &mut selected, &mut selected_count, &mut gap_count) {
            head_added += 1;
        }
    }

    let mut tail_added = 0usize;
    for i in (0..n).rev() {
        if tail_added >= tail_budget || selected_count + gap_count >= max_lines {
            break;
        }
        if !selected[i] && try_select(i, &mut selected, &mut selected_count, &mut gap_count) {
            tail_added += 1;
        }
    }

    // Use any leftover slots (e.g. reclaimed when bridging a 1-line gap) from head outward.
    if selected_count + gap_count < max_lines {
        for i in 0..n {
            if selected_count + gap_count >= max_lines {
                break;
            }
            if !selected[i] {
                let _ = try_select(i, &mut selected, &mut selected_count, &mut gap_count);
            }
        }
    }

    // Phase 3: Emit selected lines in original document order with omission markers per gap.
    let mut out = Vec::with_capacity(selected_count + gap_count);
    let mut omitted_total = 0usize;
    let mut i = 0usize;
    while i < n {
        if selected[i] {
            out.push(lines[i].text.clone());
            i += 1;
        } else {
            let start = i;
            while i < n && !selected[i] {
                i += 1;
            }
            let run_len = i - start;
            omitted_total += run_len;
            out.push(format!("... ({run_len} lines omitted) ..."));
        }
    }

    (out, omitted_total)
}

/// Apply 80% head / 20% tail truncation when `body_lines.len() > max_lines` so bottom CTAs,
/// confirmation buttons, and tab bars survive budget truncation.
pub fn truncate_head_tail(body_lines: Vec<String>, max_lines: usize) -> (Vec<String>, usize) {
    if max_lines == 0 || body_lines.len() <= max_lines {
        return (body_lines, 0);
    }
    if max_lines <= 3 {
        let omitted = body_lines.len().saturating_sub(max_lines);
        let mut out = body_lines.into_iter().take(max_lines).collect::<Vec<_>>();
        if omitted > 0 && !out.is_empty() {
            out.push(format!("... ({omitted} lines cut) ..."));
        }
        return (out, omitted);
    }
    let usable = max_lines - 1; // reserve 1 line for the ellipsis marker
    let head_count = ((usable as f64) * 0.80).floor() as usize;
    let head_count = head_count.max(1).min(usable.saturating_sub(1));
    let tail_count = usable - head_count;
    let total = body_lines.len();
    let omitted = total.saturating_sub(head_count + tail_count);

    let mut out = Vec::with_capacity(max_lines);
    out.extend(body_lines[..head_count].iter().cloned());
    out.push(format!(
        "... ({omitted} lines cut; pass query= or scope= to inspect) ..."
    ));
    out.extend(body_lines[total - tail_count..].iter().cloned());
    (out, omitted)
}

/// Render an `AxScreen` into the compact Aside-style AX DSL format.
pub fn render_ax_dsl(
    screen: &AxScreen,
    active_ui_elements: Option<&[UiElement]>,
    opts: &AxDslOptions,
) -> AxDslResult {
    let fg_app = screen.apps.first().and_then(|a| {
        a.bundle_id
            .as_deref()
            .or(a.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    });
    let full_tree = build_distilled_dsl_tree(screen, active_ui_elements, opts.include_offscreen);
    render_distilled_nodes(
        &full_tree,
        fg_app,
        screen.width.round() as u32,
        screen.height.round() as u32,
        opts,
    )
}

/// Render flat `UiElement`s into the compact Aside-style AX DSL format.
pub fn render_ui_elements_dsl(
    elements: &[UiElement],
    foreground_app: Option<String>,
    width: u32,
    height: u32,
    opts: &AxDslOptions,
) -> AxDslResult {
    let full_tree = build_dsl_tree_from_ui_elements(elements);
    render_distilled_nodes(&full_tree, foreground_app, width, height, opts)
}

/// Render an already-distilled `AxDslNode` forest with filtering, header/footer, and 80/20 truncation.
pub fn render_distilled_nodes(
    full_tree: &[AxDslNode],
    foreground_app: Option<String>,
    width: u32,
    height: u32,
    opts: &AxDslOptions,
) -> AxDslResult {
    let total_nodes = count_tree_nodes(full_tree);

    let scoped: Vec<AxDslNode> = if let Some(ref scope) = opts.scope
        && !scope.trim().is_empty()
    {
        match find_scope_subtree(full_tree, scope) {
            Some(node) => vec![node],
            None => Vec::new(),
        }
    } else {
        full_tree.to_vec()
    };

    let terms = opts
        .query
        .as_deref()
        .map(parse_query_terms)
        .unwrap_or_default();
    let filtered = if !terms.is_empty() || opts.interactive {
        filter_nodes_preserving_refs(&scoped, &terms, opts.interactive)
    } else {
        scoped
    };

    let emitted_nodes = count_tree_nodes(&filtered);
    let mut ref_map = Vec::new();
    collect_ref_entries(&filtered, &mut ref_map);

    let mut tagged_lines = Vec::new();
    let mut focused_ref = None;
    render_tagged_tree_lines(
        &filtered,
        0,
        opts.max_depth,
        opts.include_bounds,
        f64::from(height),
        false,
        None,
        &mut tagged_lines,
        &mut focused_ref,
    );

    let max_lines = opts.max_lines.unwrap_or(DEFAULT_AX_DSL_MAX_LINES);
    let overhead = 1 + usize::from(focused_ref.is_some());
    let body_budget = if max_lines == 0 {
        0
    } else if max_lines > overhead {
        max_lines - overhead
    } else {
        1
    };
    let (body_lines, truncated_lines) = truncate_with_landmarks(tagged_lines, body_budget);

    let mut all_lines = Vec::with_capacity(body_lines.len() + 2);
    let app_str = foreground_app.as_deref().unwrap_or("unknown");
    let mut header = format!("# app={app_str} ({width}x{height})");
    if !terms.is_empty() || opts.interactive || opts.scope.is_some() {
        header.push_str(&format!(
            " | filtered {emitted_nodes}/{total_nodes} nodes (refs preserved)"
        ));
    }
    all_lines.push(header);
    all_lines.extend(body_lines);
    if let Some(ref fref) = focused_ref {
        all_lines.push(format!("Focused: {}", format_ref_tag(fref)));
    }

    AxDslResult {
        text: all_lines.join("\n"),
        total_nodes,
        emitted_nodes,
        truncated_lines,
        focused_ref,
        foreground_app,
        ref_map,
    }
}

/// Detect active iOS AX loading / busy indicators for zero-overhead auto-settle (`<=4s`).
///
/// Returns an empty `Vec` on idle screens so `auto_settle` exits immediately with 0ms latency.
pub fn detect_loading_indicators(screen: &AxScreen) -> Vec<String> {
    let mut indicators = Vec::new();
    let mut webview_frames: Vec<(&str, AxRect)> = Vec::new();

    for el in &screen.elements {
        if !el.on_screen {
            continue;
        }
        let role = normalize_dsl_role(&el.role);
        let label = el.label.as_deref().unwrap_or("").trim();
        let value = el.value.as_deref().unwrap_or("").trim();
        let ident = el.identifier.as_deref().unwrap_or("").trim();

        if role == "spinner" {
            // Skip explicit stopped/inactive indicators (value "0")
            if value != "0" && !value.eq_ignore_ascii_case("stopped") {
                indicators.push(format!(
                    "spinner:{}",
                    if !label.is_empty() {
                        label
                    } else if !ident.is_empty() {
                        ident
                    } else {
                        el.id.as_str()
                    }
                ));
            }
            continue;
        }

        if role == "progress" {
            let done = value == "100%" || value == "1" || value == "1.0";
            if !done {
                indicators.push(format!(
                    "progress:{}",
                    if !label.is_empty() {
                        label
                    } else if !value.is_empty() {
                        value
                    } else {
                        el.id.as_str()
                    }
                ));
            }
            continue;
        }

        if role == "webview"
            && let Some(f) = el.frame
            && f.w >= 100.0
            && f.h >= 100.0
        {
            webview_frames.push((el.id.as_str(), f));
        }

        // Catch SwiftUI/custom busy labels on non-interactive status elements
        let is_non_button = !matches!(role.as_str(), "button" | "row" | "input" | "search");
        if is_non_button {
            let lbl_lower = label.to_ascii_lowercase();
            let id_lower = ident.to_ascii_lowercase();
            let looks_busy = matches!(
                lbl_lower.as_str(),
                "in progress" | "loading" | "loading..." | "loading…" | "로딩 중" | "불러오는 중"
            ) || id_lower.contains("activityindicator")
                || id_lower.contains("loading_spinner");
            if looks_busy {
                indicators.push(format!("busy:{label}"));
            }
        }
    }

    // Check for empty WKWebView shells (large on-screen webview with 0 visible descendants/overlaps)
    for (wv_id, wf) in webview_frames {
        let has_content = screen.elements.iter().any(|other| {
            if other.id == wv_id || !other.on_screen {
                return false;
            }
            let r = normalize_dsl_role(&other.role);
            if matches!(r.as_str(), "application" | "window" | "webview" | "scroll") {
                return false;
            }
            let has_text = other.label.as_deref().is_some_and(|s| !s.trim().is_empty())
                || other.value.as_deref().is_some_and(|s| !s.trim().is_empty());
            if !has_text {
                return false;
            }
            other.frame.is_some_and(|of| {
                let cx = of.x + of.w * 0.5;
                let cy = of.y + of.h * 0.5;
                cx >= wf.x && cx <= wf.x + wf.w && cy >= wf.y && cy <= wf.y + wf.h
            })
        });
        if !has_content {
            indicators.push(format!("empty_webview:{wv_id}"));
        }
    }

    indicators
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_iphone_protocol::AxAppInfo;

    fn ax(
        id: &str,
        role: &str,
        label: Option<&str>,
        parent: Option<&str>,
        depth: usize,
        frame: [f64; 4],
    ) -> AxElement {
        AxElement {
            id: id.into(),
            role: role.into(),
            label: label.map(str::to_string),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x: frame[0],
                y: frame[1],
                w: frame[2],
                h: frame[3],
            }),
            traits: vec![],
            enabled: true,
            selected: false,
            focused: false,
            parent: parent.map(str::to_string),
            depth,
            pid: 100,
            app_pid: Some(100),
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[test]
    fn collapses_decorative_wrappers_hoisting_ids_and_formats_disabled_button() {
        let mut wrapper = ax(
            "w1",
            "group",
            None,
            Some("app"),
            1,
            [0.0, 100.0, 393.0, 60.0],
        );
        wrapper.identifier = Some("submit_wrapper_id".into());
        let mut btn = ax(
            "b1",
            "button",
            Some("Submit"),
            Some("w1"),
            2,
            [16.0, 108.0, 361.0, 44.0],
        );
        btn.enabled = false;
        // Duplicate static text child repeating "Submit"
        let dup_txt = ax(
            "t1",
            "static_text",
            Some("Submit"),
            Some("b1"),
            3,
            [150.0, 120.0, 80.0, 20.0],
        );
        // Nameless decorative image should be dropped
        let deco_img = ax(
            "img1",
            "image",
            None,
            Some("app"),
            1,
            [0.0, 0.0, 20.0, 20.0],
        );

        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Demo".into()),
                pid: 100,
                bundle_id: Some("com.example.demo".into()),
            }],
            elements: vec![
                ax(
                    "app",
                    "application",
                    Some("Demo"),
                    None,
                    0,
                    [0.0, 0.0, 393.0, 852.0],
                ),
                wrapper,
                btn,
                dup_txt,
                deco_img,
            ],
            element_count: 5,
        };

        let res = render_ax_dsl(&screen, None, &AxDslOptions::default());
        assert_eq!(
            res.emitted_nodes, 1,
            "expected 1 distilled node: {}",
            res.text
        );
        assert!(
            res.text.contains("[e1] button (disabled) \"Submit\""),
            "unexpected DSL output:\n{}",
            res.text
        );
        assert_eq!(
            res.ref_map[0].identifier.as_deref(),
            Some("submit_wrapper_id"),
            "identifier must be hoisted from collapsed wrapper"
        );
    }

    #[test]
    fn folds_semantic_settings_row_and_disambiguates_duplicate_controls() {
        let mut sw = ax(
            "sw1",
            "switch",
            None,
            Some("row1"),
            2,
            [320.0, 110.0, 51.0, 31.0],
        );
        sw.value = Some("1".into());
        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Settings".into()),
                pid: 100,
                bundle_id: Some("com.apple.Preferences".into()),
            }],
            elements: vec![
                ax(
                    "app",
                    "application",
                    Some("Settings"),
                    None,
                    0,
                    [0.0, 0.0, 393.0, 852.0],
                ),
                // Row 1: label + subtitle + switch -> folds into single switch
                ax(
                    "row1",
                    "cell",
                    None,
                    Some("app"),
                    1,
                    [0.0, 100.0, 393.0, 56.0],
                ),
                ax(
                    "r1_t1",
                    "static_text",
                    Some("Wi-Fi"),
                    Some("row1"),
                    2,
                    [16.0, 108.0, 80.0, 20.0],
                ),
                ax(
                    "r1_t2",
                    "static_text",
                    Some("Office-5G"),
                    Some("row1"),
                    2,
                    [16.0, 130.0, 100.0, 18.0],
                ),
                sw,
                // Row 2 & Row 3: two rows each with a "Delete" button -> disambiguated via in:"..."
                ax(
                    "row2",
                    "row",
                    Some("Draft A"),
                    Some("app"),
                    1,
                    [0.0, 200.0, 393.0, 56.0],
                ),
                ax(
                    "d1",
                    "button",
                    Some("Delete"),
                    Some("row2"),
                    2,
                    [300.0, 210.0, 70.0, 36.0],
                ),
                ax(
                    "d1b",
                    "button",
                    Some("Edit"),
                    Some("row2"),
                    2,
                    [220.0, 210.0, 70.0, 36.0],
                ),
                ax(
                    "row3",
                    "row",
                    Some("Draft B"),
                    Some("app"),
                    1,
                    [0.0, 260.0, 393.0, 56.0],
                ),
                ax(
                    "d2",
                    "button",
                    Some("Delete"),
                    Some("row3"),
                    2,
                    [300.0, 270.0, 70.0, 36.0],
                ),
                ax(
                    "d2b",
                    "button",
                    Some("Edit"),
                    Some("row3"),
                    2,
                    [220.0, 270.0, 70.0, 36.0],
                ),
            ],
            element_count: 11,
        };

        let res = render_ax_dsl(&screen, None, &AxDslOptions::default());
        assert!(
            res.text.contains("switch (checked) \"Wi-Fi — Office-5G\""),
            "expected folded settings row:\n{}",
            res.text
        );
        assert!(
            res.text.contains("in:\"Draft A\"") && res.text.contains("in:\"Draft B\""),
            "expected duplicate Delete/Edit disambiguation:\n{}",
            res.text
        );
    }

    #[test]
    fn query_and_interactive_preserve_active_ref_ids_without_renumbering() {
        use agent_iphone_vision::Bounds;

        let active_ui = vec![
            UiElement::new(
                "@e10",
                "Header",
                Bounds {
                    x: 0,
                    y: 0,
                    width: 393,
                    height: 44,
                },
                "static_text",
                Some(1.0),
                "ax",
            ),
            UiElement::new(
                "@e42",
                "Pay Now",
                Bounds {
                    x: 16,
                    y: 760,
                    width: 361,
                    height: 50,
                },
                "button",
                Some(1.0),
                "ax",
            ),
        ];
        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![
                ax(
                    "app",
                    "application",
                    Some("Shop"),
                    None,
                    0,
                    [0.0, 0.0, 393.0, 852.0],
                ),
                ax(
                    "h1",
                    "static_text",
                    Some("Header"),
                    Some("app"),
                    1,
                    [0.0, 0.0, 393.0, 44.0],
                ),
                ax(
                    "b1",
                    "button",
                    Some("Pay Now"),
                    Some("app"),
                    1,
                    [16.0, 760.0, 361.0, 50.0],
                ),
            ],
            element_count: 3,
        };

        let filtered = render_ax_dsl(
            &screen,
            Some(&active_ui),
            &AxDslOptions {
                query: Some("Pay".into()),
                interactive: true,
                ..Default::default()
            },
        );
        assert!(
            filtered.text.contains("[e42] button \"Pay Now\""),
            "query must preserve active @e42 ref without renumbering:\n{}",
            filtered.text
        );
        assert!(!filtered.text.contains("Header"));
    }

    #[test]
    fn truncates_80_20_head_tail_preserving_bottom_cta() {
        let lines: Vec<String> = (1..=100)
            .map(|i| format!("[e{i}] button \"Item {i}\""))
            .collect();
        let (truncated, omitted) = truncate_head_tail(lines, 20);
        assert_eq!(truncated.len(), 20);
        assert!(omitted > 70);
        assert_eq!(truncated[0], "[e1] button \"Item 1\"");
        assert_eq!(truncated[19], "[e100] button \"Item 100\"");
        assert!(truncated.iter().any(|l| l.contains("lines cut")));
    }

    #[test]
    fn detects_ios_loading_indicators_and_empty_when_idle() {
        let idle = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![ax(
                "b1",
                "button",
                Some("Continue"),
                None,
                1,
                [16.0, 400.0, 361.0, 44.0],
            )],
            element_count: 1,
        };
        assert!(detect_loading_indicators(&idle).is_empty());

        let mut spinner = ax(
            "sp1",
            "XCUIElementTypeActivityIndicator",
            Some("In progress"),
            None,
            1,
            [180.0, 400.0, 32.0, 32.0],
        );
        spinner.value = Some("1".into());
        let busy = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![spinner],
            element_count: 1,
        };
        assert_eq!(detect_loading_indicators(&busy).len(), 1);
    }

    #[test]
    fn landmark_protected_truncation_preserves_mid_list_focused_input_cta_and_tabbar() {
        // 2,000-node UICollectionView with a focused text_field at index 950,
        // a sticky bottom CTA button, and a bottom tab_bar.
        let mut elements = Vec::with_capacity(2008);
        elements.push(ax(
            "app",
            "application",
            Some("Catalog"),
            None,
            0,
            [0.0, 0.0, 393.0, 852.0],
        ));
        elements.push(ax(
            "cv",
            "XCUIElementTypeCollectionView",
            None,
            Some("app"),
            1,
            [0.0, 60.0, 393.0, 660.0],
        ));
        for i in 0..2000usize {
            let y = 64.0 + (i as f64) * 40.0;
            if i == 950 {
                let mut field = ax(
                    "focused_input",
                    "XCUIElementTypeTextField",
                    Some("Promo Code"),
                    Some("cv"),
                    2,
                    [16.0, 360.0, 361.0, 44.0],
                );
                field.focused = true;
                elements.push(field);
            } else {
                elements.push(ax(
                    &format!("item_{i}"),
                    "static_text",
                    Some(&format!("Catalog Entry {i}")),
                    Some("cv"),
                    2,
                    [16.0, y, 361.0, 36.0],
                ));
            }
        }
        // Sticky bottom CTA button (bottom band >= 78% of 852pt)
        elements.push(ax(
            "sticky_cta",
            "button",
            Some("Checkout Now"),
            Some("app"),
            1,
            [16.0, 710.0, 361.0, 52.0],
        ));
        // Bottom tab bar
        elements.push(ax(
            "tabs",
            "XCUIElementTypeTabBar",
            None,
            Some("app"),
            1,
            [0.0, 770.0, 393.0, 82.0],
        ));
        elements.push(ax(
            "tab_home",
            "tab",
            Some("Home"),
            Some("tabs"),
            2,
            [16.0, 776.0, 80.0, 48.0],
        ));
        elements.push(ax(
            "tab_cart",
            "tab",
            Some("Cart"),
            Some("tabs"),
            2,
            [296.0, 776.0, 80.0, 48.0],
        ));

        let screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Catalog".into()),
                pid: 100,
                bundle_id: Some("com.example.catalog".into()),
            }],
            element_count: elements.len(),
            elements,
        };

        let max_lines = 80usize;
        let res = render_ax_dsl(
            &screen,
            None,
            &AxDslOptions {
                max_lines: Some(max_lines),
                ..Default::default()
            },
        );
        let rendered_lines = res.text.lines().count();
        assert!(
            rendered_lines <= max_lines,
            "expected rendered lines <= {max_lines}, got {rendered_lines}:\n{}",
            res.text
        );
        assert!(
            res.truncated_lines > 1900,
            "expected >1900 omitted lines, got {}",
            res.truncated_lines
        );
        assert!(
            res.text
                .contains("input (focused, editable) \"Promo Code\""),
            "focused text_field at index 950 must survive truncation:\n{}",
            res.text
        );
        assert!(
            res.text.contains("button \"Checkout Now\""),
            "sticky bottom CTA button must survive truncation:\n{}",
            res.text
        );
        assert!(
            res.text.contains("tabbar"),
            "bottom tab_bar must survive truncation:\n{}",
            res.text
        );
        assert!(
            res.text.contains("lines omitted"),
            "expected concise omission markers in truncated output:\n{}",
            res.text
        );
    }

    #[test]
    fn escape_quoted_never_slices_redaction_markers_in_half() {
        // #048: Truncation right across `<redacted:...>` or `[REDACTED:...]` must stop cleanly
        // before the marker rather than emitting a half-chopped `<redacted:em…` fragment.
        let prefix = "a".repeat(88);
        let with_angle = format!("{prefix} <redacted:email> trailing text");
        let out_angle = escape_quoted(&with_angle, 96);
        assert!(
            !out_angle.contains("<redacted:") || out_angle.contains("<redacted:email>"),
            "must not slice angle redaction token: {out_angle}"
        );
        assert!(out_angle.ends_with('…'), "expected ellipsis: {out_angle}");

        let with_bracket = format!("{prefix} [REDACTED:EMAIL] trailing text");
        let out_bracket = escape_quoted(&with_bracket, 96);
        assert!(
            !out_bracket.contains("[REDACTED:") || out_bracket.contains("[REDACTED:EMAIL]"),
            "must not slice bracket redaction token: {out_bracket}"
        );
        assert!(
            out_bracket.ends_with('…'),
            "expected ellipsis: {out_bracket}"
        );

        // When the entire token fits within max_chars, keep it intact.
        let fits = "user <redacted:email> ok";
        assert_eq!(escape_quoted(fits, 96), fits);
    }
}
