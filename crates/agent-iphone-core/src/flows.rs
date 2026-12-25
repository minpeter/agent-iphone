//! Zero-dependency declarative Maestro-style YAML & JSON Flow Parser and Runner.
//!
//! Supports both JSON flow specifications and Maestro-style YAML flows
//! (`appId: ...` header + `---` separator + step list) with `{{VAR}}` template
//! interpolation, optional steps, timeout-bounded assertions, and structured
//! [`FlowRunReport`] output.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::app_graph::AppGraph;
use crate::error::{CoreError, CoreResult};
use crate::locator_cache::{
    CacheStatus, HealTier, LocatorBundle, LocatorCacheKey, SemanticLocatorCache, StepDivergence,
    compute_structural_fingerprint, is_cacheable_action,
};
use crate::service::{ObserveOptions, PhoneAction, PhoneClient, WaitOptions};

/// Target specification for tap / double-tap / long-press / assert steps.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FlowTarget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_ms: Option<u64>,
}

/// A single parsed declarative flow step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FlowStep {
    LaunchApp {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_id: Option<String>,
        #[serde(default)]
        clear_state: bool,
        #[serde(default)]
        optional: bool,
    },
    TerminateApp {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_id: Option<String>,
        #[serde(default)]
        optional: bool,
    },
    OpenLink {
        url: String,
        #[serde(default)]
        optional: bool,
    },
    TapOn(FlowTarget),
    DoubleTapOn(FlowTarget),
    LongPressOn(FlowTarget),
    InputText {
        text: String,
        #[serde(default)]
        clear: bool,
        #[serde(default)]
        submit: bool,
        #[serde(default)]
        optional: bool,
    },
    EraseText {
        count: usize,
        #[serde(default)]
        optional: bool,
    },
    PressKey {
        key: String,
        #[serde(default = "default_one")]
        count: usize,
        #[serde(default)]
        optional: bool,
    },
    Scroll {
        direction: String,
        #[serde(default)]
        optional: bool,
    },
    Swipe {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
        #[serde(default)]
        optional: bool,
    },
    Back {
        #[serde(default)]
        optional: bool,
    },
    Home {
        #[serde(default)]
        optional: bool,
    },
    AssertVisible(FlowTarget),
    AssertNotVisible(FlowTarget),
    WaitForAnimationToEnd {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
        #[serde(default)]
        optional: bool,
    },
}

fn default_one() -> usize {
    1
}

impl FlowStep {
    pub fn name(&self) -> &'static str {
        match self {
            Self::LaunchApp { .. } => "launchApp",
            Self::TerminateApp { .. } => "terminateApp",
            Self::OpenLink { .. } => "openLink",
            Self::TapOn(_) => "tapOn",
            Self::DoubleTapOn(_) => "doubleTapOn",
            Self::LongPressOn(_) => "longPressOn",
            Self::InputText { .. } => "inputText",
            Self::EraseText { .. } => "eraseText",
            Self::PressKey { .. } => "pressKey",
            Self::Scroll { .. } => "scroll",
            Self::Swipe { .. } => "swipe",
            Self::Back { .. } => "back",
            Self::Home { .. } => "home",
            Self::AssertVisible(_) => "assertVisible",
            Self::AssertNotVisible(_) => "assertNotVisible",
            Self::WaitForAnimationToEnd { .. } => "waitForAnimationToEnd",
        }
    }

    pub fn is_optional(&self) -> bool {
        match self {
            Self::LaunchApp { optional, .. }
            | Self::TerminateApp { optional, .. }
            | Self::OpenLink { optional, .. }
            | Self::InputText { optional, .. }
            | Self::EraseText { optional, .. }
            | Self::PressKey { optional, .. }
            | Self::Scroll { optional, .. }
            | Self::Swipe { optional, .. }
            | Self::Back { optional }
            | Self::Home { optional }
            | Self::WaitForAnimationToEnd { optional, .. } => *optional,
            Self::TapOn(t)
            | Self::DoubleTapOn(t)
            | Self::LongPressOn(t)
            | Self::AssertVisible(t)
            | Self::AssertNotVisible(t) => t.optional,
        }
    }
}

/// Parsed declarative UI automation flow.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FlowDefinition {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    pub steps: Vec<FlowStep>,
}

/// Execution options for [`FlowRunner`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowRunOptions {
    #[serde(default)]
    pub args: HashMap<String, String>,
    #[serde(default = "default_true")]
    pub stop_on_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_key: Option<String>,
    #[serde(default)]
    pub confirm_risky: bool,
}

fn default_true() -> bool {
    true
}

impl Default for FlowRunOptions {
    fn default() -> Self {
        Self {
            args: HashMap::new(),
            stop_on_error: true,
            session_key: None,
            confirm_risky: false,
        }
    }
}

/// Optional self-healing and transition-graph recording configuration for [`FlowRunner`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlowHealOptions {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_path: Option<PathBuf>,
}

/// Summary telemetry emitted when `flow run --heal` is active.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HealReport {
    pub enabled: bool,
    pub cache_hits: u64,
    pub healed_steps: u64,
    pub cache_misses: u64,
    pub cache_writebacks: u64,
    pub graph_transitions_recorded: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub divergences: Vec<StepDivergence>,
}

/// Result of one executed step inside [`FlowRunReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowStepResult {
    pub index: usize,
    pub step: String,
    pub ok: bool,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub skipped: bool,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_status: Option<CacheStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heal_tier: Option<HealTier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence: Option<StepDivergence>,
}

/// Structured report returned by [`FlowRunner::run`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowRunReport {
    pub flow_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    pub ok: bool,
    pub total_steps: usize,
    pub completed_steps: usize,
    pub elapsed_ms: u64,
    pub step_results: Vec<FlowStepResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_step: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heal_report: Option<HealReport>,
}

/// Parse either a JSON or Maestro-style YAML flow document into a [`FlowDefinition`].
pub fn parse_flow(raw: &str) -> CoreResult<FlowDefinition> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded("FLOW_PARSE_ERROR", "Flow input is empty."));
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        parse_flow_json(trimmed)
    } else {
        parse_flow_yaml(trimmed)
    }
}

/// Parse a JSON flow specification.
pub fn parse_flow_json(raw: &str) -> CoreResult<FlowDefinition> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| CoreError::coded("FLOW_PARSE_ERROR", format!("Invalid flow JSON: {e}")))?;
    parse_flow_value(&val)
}

fn parse_flow_value(val: &Value) -> CoreResult<FlowDefinition> {
    if let Some(arr) = val.as_array() {
        let mut steps = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            steps.push(parse_step_value(item, idx)?);
        }
        return Ok(FlowDefinition {
            name: None,
            app_id: None,
            env: HashMap::new(),
            steps,
        });
    }

    let obj = val.as_object().ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            "Flow JSON must be an object or array of steps.",
        )
    })?;

    let name = obj
        .get("name")
        .or_else(|| obj.get("flow_name"))
        .and_then(Value::as_str)
        .map(String::from);
    let app_id = obj
        .get("appId")
        .or_else(|| obj.get("app_id"))
        .and_then(Value::as_str)
        .map(String::from);
    let mut env = HashMap::new();
    if let Some(env_obj) = obj.get("env").and_then(Value::as_object) {
        for (k, v) in env_obj {
            if let Some(s) = value_to_scalar_string(v) {
                env.insert(k.clone(), s);
            }
        }
    }

    let steps_arr = obj
        .get("steps")
        .or_else(|| obj.get("commands"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CoreError::coded(
                "FLOW_PARSE_ERROR",
                "Flow JSON object must contain a \"steps\" array.",
            )
        })?;

    let mut steps = Vec::with_capacity(steps_arr.len());
    for (idx, item) in steps_arr.iter().enumerate() {
        steps.push(parse_step_value(item, idx)?);
    }

    Ok(FlowDefinition {
        name,
        app_id,
        env,
        steps,
    })
}

/// Parse a Maestro-style YAML flow without external YAML crate dependencies.
pub fn parse_flow_yaml(raw: &str) -> CoreResult<FlowDefinition> {
    let lines: Vec<&str> = raw.lines().collect();

    // Check if there is a `---` document separator dividing header and steps.
    let sep_idx = lines.iter().position(|l| l.trim() == "---");
    let (header_lines, step_lines) = match sep_idx {
        Some(idx) => (&lines[..idx], &lines[idx + 1..]),
        None => (&[][..], &lines[..]),
    };

    let mut name: Option<String> = None;
    let mut app_id: Option<String> = None;
    let mut env: HashMap<String, String> = HashMap::new();

    // Parse header lines (`appId:`, `name:`, `env:`)
    let mut in_env = false;
    let mut env_indent: Option<usize> = None;
    for line in header_lines {
        let cleaned = strip_yaml_comment(line);
        if cleaned.trim().is_empty() {
            continue;
        }
        let indent = leading_spaces(cleaned);
        let trimmed = cleaned.trim();

        if in_env {
            let base = env_indent.unwrap_or(indent);
            if indent > 0 && indent >= base {
                env_indent = Some(base);
                if let Some((k, v)) = trimmed.split_once(':') {
                    env.insert(k.trim().to_string(), unquote_yaml_scalar(v.trim()));
                }
                continue;
            } else {
                in_env = false;
                env_indent = None;
            }
        }

        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "appId" | "app_id" => {
                    if !val.is_empty() {
                        app_id = Some(unquote_yaml_scalar(val));
                    }
                }
                "name" | "flow_name" => {
                    if !val.is_empty() {
                        name = Some(unquote_yaml_scalar(val));
                    }
                }
                "env" => {
                    if val.starts_with('{') {
                        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(val) {
                            for (ek, ev) in map {
                                if let Some(s) = value_to_scalar_string(&ev) {
                                    env.insert(ek, s);
                                }
                            }
                        }
                    } else {
                        in_env = true;
                        env_indent = None;
                    }
                }
                _ => {}
            }
        }
    }

    // Parse step lines (also allow top-level `appId:`/`name:` if there was no `---` separator).
    let mut steps: Vec<FlowStep> = Vec::new();
    let mut i = 0usize;
    while i < step_lines.len() {
        let cleaned = strip_yaml_comment(step_lines[i]);
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        let indent = leading_spaces(cleaned);

        // Allow header keys before the first `- ` item when `---` was omitted.
        if indent == 0 && !trimmed.starts_with('-') {
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                match key {
                    "appId" | "app_id" if !val.is_empty() => {
                        app_id = Some(unquote_yaml_scalar(val));
                        i += 1;
                        continue;
                    }
                    "name" | "flow_name" if !val.is_empty() => {
                        name = Some(unquote_yaml_scalar(val));
                        i += 1;
                        continue;
                    }
                    "env" => {
                        i += 1;
                        while i < step_lines.len() {
                            let sub = strip_yaml_comment(step_lines[i]);
                            if sub.trim().is_empty() {
                                i += 1;
                                continue;
                            }
                            if leading_spaces(sub) == 0 {
                                break;
                            }
                            if let Some((ek, ev)) = sub.trim().split_once(':') {
                                env.insert(ek.trim().to_string(), unquote_yaml_scalar(ev.trim()));
                            }
                            i += 1;
                        }
                        continue;
                    }
                    _ => {}
                }
            }
        }

        let Some(after_dash) = trimmed
            .strip_prefix("- ")
            .or_else(|| if trimmed == "-" { Some("") } else { None })
        else {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Expected YAML list item '- ...' near: {trimmed:?}"),
            ));
        };

        let item_indent = indent;
        let rest = after_dash.trim();
        i += 1;

        // Collect all subsequent lines indented deeper than the `- ` marker.
        let mut child_lines: Vec<&str> = Vec::new();
        while i < step_lines.len() {
            let next_clean = strip_yaml_comment(step_lines[i]);
            if next_clean.trim().is_empty() {
                i += 1;
                continue;
            }
            let next_indent = leading_spaces(next_clean);
            if next_indent > item_indent {
                child_lines.push(next_clean);
                i += 1;
            } else {
                break;
            }
        }

        let step_val = parse_yaml_step_item(rest, &child_lines)?;
        steps.push(parse_step_value(&step_val, steps.len())?);
    }

    if steps.is_empty() {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "Flow contains no executable steps.",
        ));
    }

    Ok(FlowDefinition {
        name,
        app_id,
        env,
        steps,
    })
}

fn parse_yaml_step_item(first_line: &str, child_lines: &[&str]) -> CoreResult<Value> {
    if first_line.is_empty() && child_lines.is_empty() {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "Empty YAML step item.",
        ));
    }

    // Inline JSON object as step value, e.g. `- { tapOn: "General" }`
    if first_line.starts_with('{') && child_lines.is_empty() {
        return parse_inline_yaml_map(first_line);
    }

    // Bare scalar step, e.g. `- back`, `- home`, `- launchApp`
    if !first_line.contains(':') && child_lines.is_empty() {
        return Ok(Value::String(unquote_yaml_scalar(first_line)));
    }

    let Some((raw_key, raw_val)) = first_line.split_once(':') else {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Invalid YAML step syntax: {first_line:?}"),
        ));
    };

    let key = unquote_yaml_scalar(raw_key.trim());
    let val_str = raw_val.trim();

    let value = if val_str.is_empty() {
        if child_lines.is_empty() {
            Value::Null
        } else {
            let mut map = Map::new();
            for line in child_lines {
                let t = line.trim();
                if let Some((ck, cv)) = t.split_once(':') {
                    let ck = unquote_yaml_scalar(ck.trim());
                    let cv = parse_yaml_scalar_value(cv.trim());
                    map.insert(ck, cv);
                }
            }
            Value::Object(map)
        }
    } else if val_str.starts_with('{') {
        parse_inline_yaml_map(val_str)?
    } else {
        parse_yaml_scalar_value(val_str)
    };

    let mut outer = Map::new();
    outer.insert(key, value);
    Ok(Value::Object(outer))
}

fn parse_inline_yaml_map(raw: &str) -> CoreResult<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return Ok(v);
    }
    // Lightweight flow-mapping parser for `{ text: "General", optional: true }`.
    let inner = raw
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Invalid inline YAML mapping: {raw:?}"),
            )
        })?;
    let mut map = Map::new();
    for pair in split_top_level_commas(inner) {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        let Some((k, v)) = pair.split_once(':') else {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Invalid key:value pair in inline mapping: {pair:?}"),
            ));
        };
        map.insert(
            unquote_yaml_scalar(k.trim()),
            parse_yaml_scalar_value(v.trim()),
        );
    }
    Ok(Value::Object(map))
}

fn split_top_level_commas(input: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in input.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && quote.is_some() {
            escaped = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == ',' {
            parts.push(&input[start..idx]);
            start = idx + 1;
        }
    }
    parts.push(&input[start..]);
    parts
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut prev_space = true;
    for (idx, ch) in line.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == '#' && prev_space {
            return &line[..idx];
        }
        prev_space = ch.is_whitespace();
    }
    line
}

fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn unquote_yaml_scalar(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        let inner = &trimmed[1..trimmed.len() - 1];
        if trimmed.starts_with('"') {
            inner
                .replace("\\\"", "\"")
                .replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace("\\\\", "\\")
        } else {
            inner.replace("''", "'")
        }
    } else {
        trimmed.to_string()
    }
}

fn parse_yaml_scalar_value(raw: &str) -> Value {
    let t = raw.trim();
    if t.is_empty() || t == "null" || t == "~" {
        return Value::Null;
    }
    if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
        return Value::String(unquote_yaml_scalar(t));
    }
    if t == "true" {
        return Value::Bool(true);
    }
    if t == "false" {
        return Value::Bool(false);
    }
    if let Ok(n) = t.parse::<i64>() {
        return Value::Number(n.into());
    }
    if let Ok(f) = t.parse::<f64>() {
        if let Some(num) = serde_json::Number::from_f64(f) {
            return Value::Number(num);
        }
    }
    Value::String(t.to_string())
}

fn value_to_scalar_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn parse_target_value(v: &Value, step_name: &str, idx: usize) -> CoreResult<FlowTarget> {
    match v {
        Value::String(s) => Ok(FlowTarget {
            text: Some(s.clone()),
            ..Default::default()
        }),
        Value::Object(obj) => {
            let text = obj
                .get("text")
                .or_else(|| obj.get("label"))
                .and_then(value_to_scalar_string);
            let id = obj
                .get("id")
                .or_else(|| obj.get("identifier"))
                .and_then(value_to_scalar_string);
            let point = obj.get("point").and_then(value_to_scalar_string);
            let index = obj.get("index").and_then(Value::as_u64).map(|n| n as usize);
            let optional = obj
                .get("optional")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let timeout_ms = obj
                .get("timeout")
                .or_else(|| obj.get("timeout_ms"))
                .and_then(Value::as_u64);
            let hold_ms = obj
                .get("hold")
                .or_else(|| obj.get("hold_ms"))
                .or_else(|| obj.get("duration"))
                .and_then(Value::as_u64);
            if text.is_none() && id.is_none() && point.is_none() {
                return Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    format!(
                        "Step {idx} ({step_name}) requires at least one of `text`, `id`, or `point`."
                    ),
                ));
            }
            Ok(FlowTarget {
                text,
                id,
                point,
                index,
                optional,
                timeout_ms,
                hold_ms,
            })
        }
        other => Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Step {idx} ({step_name}) expected string or object, got {other}"),
        )),
    }
}

fn parse_step_value(val: &Value, idx: usize) -> CoreResult<FlowStep> {
    if let Some(s) = val.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "launchapp" | "launch_app" => Ok(FlowStep::LaunchApp {
                app_id: None,
                clear_state: false,
                optional: false,
            }),
            "terminateapp" | "terminate_app" | "stopapp" | "stop_app" => {
                Ok(FlowStep::TerminateApp {
                    app_id: None,
                    optional: false,
                })
            }
            "back" => Ok(FlowStep::Back { optional: false }),
            "home" => Ok(FlowStep::Home { optional: false }),
            "scroll" => Ok(FlowStep::Scroll {
                direction: "down".to_string(),
                optional: false,
            }),
            "waitforanimationtoend" | "wait_for_animation_to_end" => {
                Ok(FlowStep::WaitForAnimationToEnd {
                    timeout_ms: None,
                    optional: false,
                })
            }
            "erasetext" | "erase_text" => Ok(FlowStep::EraseText {
                count: 1,
                optional: false,
            }),
            other => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Unknown bare flow step at index {idx}: {other:?}"),
            )),
        };
    }

    let obj = val.as_object().ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Flow step at index {idx} must be a string or object."),
        )
    })?;

    if obj.len() != 1 {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!(
                "Flow step object at index {idx} must have exactly one command key, got {}",
                obj.len()
            ),
        ));
    }

    let (raw_cmd, arg) = obj.iter().next().unwrap();
    let cmd = raw_cmd.trim().to_ascii_lowercase();

    match cmd.as_str() {
        "launchapp" | "launch_app" => match arg {
            Value::Null => Ok(FlowStep::LaunchApp {
                app_id: None,
                clear_state: false,
                optional: false,
            }),
            Value::String(s) => Ok(FlowStep::LaunchApp {
                app_id: Some(s.clone()),
                clear_state: false,
                optional: false,
            }),
            Value::Object(m) => Ok(FlowStep::LaunchApp {
                app_id: m
                    .get("appId")
                    .or_else(|| m.get("app_id"))
                    .or_else(|| m.get("bundle_id"))
                    .and_then(Value::as_str)
                    .map(String::from),
                clear_state: m
                    .get("clearState")
                    .or_else(|| m.get("killExisting"))
                    .or_else(|| m.get("kill_existing"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (launchApp): invalid argument"),
            )),
        },
        "terminateapp" | "terminate_app" | "stopapp" | "stop_app" => match arg {
            Value::Null => Ok(FlowStep::TerminateApp {
                app_id: None,
                optional: false,
            }),
            Value::String(s) => Ok(FlowStep::TerminateApp {
                app_id: Some(s.clone()),
                optional: false,
            }),
            Value::Object(m) => Ok(FlowStep::TerminateApp {
                app_id: m
                    .get("appId")
                    .or_else(|| m.get("app_id"))
                    .or_else(|| m.get("bundle_id"))
                    .and_then(Value::as_str)
                    .map(String::from),
                optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (terminateApp): invalid argument"),
            )),
        },
        "openlink" | "open_link" | "openurl" | "open_url" => match arg {
            Value::String(u) => Ok(FlowStep::OpenLink {
                url: u.clone(),
                optional: false,
            }),
            Value::Object(m) => {
                let url = m
                    .get("link")
                    .or_else(|| m.get("url"))
                    .or_else(|| m.get("uri"))
                    .and_then(Value::as_str)
                    .map(String::from)
                    .ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_PARSE_ERROR",
                            format!("Step {idx} (openLink) missing url/link field"),
                        )
                    })?;
                Ok(FlowStep::OpenLink {
                    url,
                    optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
                })
            }
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (openLink): expected URL string or object"),
            )),
        },
        "tapon" | "tap_on" | "tap" => Ok(FlowStep::TapOn(parse_target_value(arg, "tapOn", idx)?)),
        "doubletapon" | "double_tap_on" | "double_tap" => Ok(FlowStep::DoubleTapOn(
            parse_target_value(arg, "doubleTapOn", idx)?,
        )),
        "longpresson" | "long_press_on" | "long_press" => Ok(FlowStep::LongPressOn(
            parse_target_value(arg, "longPressOn", idx)?,
        )),
        "inputtext" | "input_text" | "type_text" => match arg {
            Value::String(s) => Ok(FlowStep::InputText {
                text: s.clone(),
                clear: false,
                submit: false,
                optional: false,
            }),
            Value::Object(m) => {
                let text = m
                    .get("text")
                    .and_then(value_to_scalar_string)
                    .ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_PARSE_ERROR",
                            format!("Step {idx} (inputText) missing text"),
                        )
                    })?;
                Ok(FlowStep::InputText {
                    text,
                    clear: m.get("clear").and_then(Value::as_bool).unwrap_or(false),
                    submit: m.get("submit").and_then(Value::as_bool).unwrap_or(false),
                    optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
                })
            }
            other => {
                if let Some(s) = value_to_scalar_string(other) {
                    Ok(FlowStep::InputText {
                        text: s,
                        clear: false,
                        submit: false,
                        optional: false,
                    })
                } else {
                    Err(CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        format!("Step {idx} (inputText): invalid argument"),
                    ))
                }
            }
        },
        "erasetext" | "erase_text" => match arg {
            Value::Null => Ok(FlowStep::EraseText {
                count: 1,
                optional: false,
            }),
            Value::Number(n) => Ok(FlowStep::EraseText {
                count: n.as_u64().unwrap_or(1).max(1) as usize,
                optional: false,
            }),
            Value::Object(m) => Ok(FlowStep::EraseText {
                count: m
                    .get("charactersToErase")
                    .or_else(|| m.get("count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .max(1) as usize,
                optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (eraseText): invalid count"),
            )),
        },
        "presskey" | "press_key" => match arg {
            Value::String(k) => Ok(FlowStep::PressKey {
                key: k.clone(),
                count: 1,
                optional: false,
            }),
            Value::Object(m) => {
                let key = m
                    .get("key")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_PARSE_ERROR",
                            format!("Step {idx} (pressKey) missing key"),
                        )
                    })?;
                Ok(FlowStep::PressKey {
                    key,
                    count: m.get("count").and_then(Value::as_u64).unwrap_or(1).max(1) as usize,
                    optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
                })
            }
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (pressKey): invalid argument"),
            )),
        },
        "scroll" => match arg {
            Value::Null => Ok(FlowStep::Scroll {
                direction: "down".to_string(),
                optional: false,
            }),
            Value::String(d) => Ok(FlowStep::Scroll {
                direction: d.clone(),
                optional: false,
            }),
            Value::Object(m) => Ok(FlowStep::Scroll {
                direction: m
                    .get("direction")
                    .and_then(Value::as_str)
                    .unwrap_or("down")
                    .to_string(),
                optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (scroll): invalid argument"),
            )),
        },
        "swipe" => match arg {
            Value::String(d) => Ok(FlowStep::Swipe {
                start: None,
                end: None,
                direction: Some(d.clone()),
                duration_ms: None,
                optional: false,
            }),
            Value::Object(m) => Ok(FlowStep::Swipe {
                start: m.get("start").and_then(value_to_scalar_string),
                end: m.get("end").and_then(value_to_scalar_string),
                direction: m.get("direction").and_then(value_to_scalar_string),
                duration_ms: m
                    .get("duration")
                    .or_else(|| m.get("duration_ms"))
                    .and_then(Value::as_u64),
                optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (swipe): invalid argument"),
            )),
        },
        "back" => Ok(FlowStep::Back {
            optional: arg
                .as_object()
                .and_then(|m| m.get("optional"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "home" => Ok(FlowStep::Home {
            optional: arg
                .as_object()
                .and_then(|m| m.get("optional"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "assertvisible" | "assert_visible" => Ok(FlowStep::AssertVisible(parse_target_value(
            arg,
            "assertVisible",
            idx,
        )?)),
        "assertnotvisible" | "assert_not_visible" => Ok(FlowStep::AssertNotVisible(
            parse_target_value(arg, "assertNotVisible", idx)?,
        )),
        "waitforanimationtoend" | "wait_for_animation_to_end" => match arg {
            Value::Null => Ok(FlowStep::WaitForAnimationToEnd {
                timeout_ms: None,
                optional: false,
            }),
            Value::Object(m) => Ok(FlowStep::WaitForAnimationToEnd {
                timeout_ms: m
                    .get("timeout")
                    .or_else(|| m.get("timeout_ms"))
                    .and_then(Value::as_u64),
                optional: m.get("optional").and_then(Value::as_bool).unwrap_or(false),
            }),
            Value::Number(n) => Ok(FlowStep::WaitForAnimationToEnd {
                timeout_ms: n.as_u64(),
                optional: false,
            }),
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Step {idx} (waitForAnimationToEnd): invalid argument"),
            )),
        },
        other => Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Unsupported flow command at step {idx}: {other:?}"),
        )),
    }
}

/// Maximum total backspaces permitted in a single `eraseText` flow step.
const MAX_ERASE_TEXT_COUNT: usize = 500;
/// Maximum backspaces sent per `press_key` chunk (matching `policy.rs` `1..=50` cap).
const ERASE_TEXT_CHUNK_SIZE: usize = 50;

/// Hard safety/policy/control halt codes that `optional: true` MUST NEVER swallow.
const HARD_SAFETY_HALT_CODES: &[&str] = &[
    "PAUSED_BY_HUMAN",
    "TAKEOVER_ACTIVE",
    "OBSERVATION_INVALIDATED",
    "CONTROL_DISABLED",
    "DEVICE_ESTOPPED",
    "HARDWARE_KILL_SWITCH_TRIPPED",
    "HID_INPUT_QUARANTINED",
    "SESSION_TAINTED",
    "APPROVAL_REQUIRED",
    "DEVICE_LOCKED",
    "CONTROL_LOCKED",
    "HIDDEN_SECURE_KEYPAD",
    "BLOCKED_SENSITIVE_APP",
    "BLOCKED_SYSTEM_APP",
    "OUT_OF_SCOPE_APP",
];

fn is_hard_safety_halt(code: &str) -> bool {
    HARD_SAFETY_HALT_CODES.contains(&code)
}

/// Interpolate `{{VAR}}` placeholders using explicit `args`, then `flow_env`.
///
/// Host process environment variables are intentionally NOT read here so untrusted
/// flow files cannot exfiltrate host secrets (e.g. `{{OPENAI_API_KEY}}`).
pub fn interpolate_template(
    input: &str,
    args: &HashMap<String, String>,
    flow_env: &HashMap<String, String>,
) -> String {
    if !input.contains("{{") {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("}}") {
            let key = after_open[..close].trim();
            if let Some(val) = args.get(key).or_else(|| flow_env.get(key)) {
                out.push_str(val);
            } else {
                out.push_str("{{");
                out.push_str(&after_open[..close]);
                out.push_str("}}");
            }
            rest = &after_open[close + 2..];
        } else {
            out.push_str("{{");
            rest = after_open;
        }
    }
    out.push_str(rest);
    out
}

fn parse_point_spec(raw: &str) -> CoreResult<(f64, f64, &'static str)> {
    let (xs, ys) = raw.split_once(',').ok_or_else(|| {
        CoreError::coded(
            "FLOW_INVALID_POINT",
            format!("Invalid point {raw:?}; expected \"x,y\" or \"50%,30%\""),
        )
    })?;
    let xs = xs.trim();
    let ys = ys.trim();
    if let (Some(xp), Some(yp)) = (xs.strip_suffix('%'), ys.strip_suffix('%')) {
        let x: f64 = xp.trim().parse().map_err(|_| {
            CoreError::coded(
                "FLOW_INVALID_POINT",
                format!("Invalid X percentage in {raw:?}"),
            )
        })?;
        let y: f64 = yp.trim().parse().map_err(|_| {
            CoreError::coded(
                "FLOW_INVALID_POINT",
                format!("Invalid Y percentage in {raw:?}"),
            )
        })?;
        return Ok((
            (x / 100.0).clamp(0.0, 1.0),
            (y / 100.0).clamp(0.0, 1.0),
            "normalized",
        ));
    }
    let x: f64 = xs.parse().map_err(|_| {
        CoreError::coded(
            "FLOW_INVALID_POINT",
            format!("Invalid X coordinate in {raw:?}"),
        )
    })?;
    let y: f64 = ys.parse().map_err(|_| {
        CoreError::coded(
            "FLOW_INVALID_POINT",
            format!("Invalid Y coordinate in {raw:?}"),
        )
    })?;
    Ok((x, y, "point"))
}

/// Sequential declarative flow runner operating against [`PhoneClient`].
pub struct FlowRunner<'a> {
    client: &'a PhoneClient,
    heal_opts: FlowHealOptions,
}

impl<'a> FlowRunner<'a> {
    pub fn new(client: &'a PhoneClient) -> Self {
        Self {
            client,
            heal_opts: FlowHealOptions::default(),
        }
    }

    /// Enable 3-tier local self-healing (`SemanticLocatorCache`) and `AppGraph` transition recording.
    pub fn with_heal(mut self, heal_opts: FlowHealOptions) -> Self {
        self.heal_opts = heal_opts;
        self
    }

    /// Parse and execute a raw YAML or JSON flow string.
    pub async fn run_str(&self, raw: &str, opts: &FlowRunOptions) -> CoreResult<FlowRunReport> {
        let flow = parse_flow(raw)?;
        self.run(&flow, opts).await
    }

    /// Parse and execute a raw flow string with explicit [`FlowHealOptions`].
    pub async fn run_str_with_heal(
        &self,
        raw: &str,
        opts: &FlowRunOptions,
        heal_opts: FlowHealOptions,
    ) -> CoreResult<FlowRunReport> {
        let flow = parse_flow(raw)?;
        self.run_with_heal(&flow, opts, heal_opts).await
    }

    /// Execute a parsed [`FlowDefinition`] sequentially against [`PhoneClient`].
    pub async fn run(
        &self,
        flow: &FlowDefinition,
        opts: &FlowRunOptions,
    ) -> CoreResult<FlowRunReport> {
        self.run_with_heal(flow, opts, self.heal_opts.clone()).await
    }

    /// Execute a parsed [`FlowDefinition`] with optional 3-tier local self-healing and
    /// `AppGraph` recording.
    pub async fn run_with_heal(
        &self,
        flow: &FlowDefinition,
        opts: &FlowRunOptions,
        heal_opts: FlowHealOptions,
    ) -> CoreResult<FlowRunReport> {
        let started = Instant::now();
        let total_steps = flow.steps.len();
        let mut step_results = Vec::with_capacity(total_steps);
        let mut completed_steps = 0usize;
        let mut failed_step: Option<usize> = None;

        let mut cache = if heal_opts.enabled {
            match heal_opts.cache_path.as_deref() {
                Some(p) => SemanticLocatorCache::load_from_path(p)?,
                None => SemanticLocatorCache::new(),
            }
        } else {
            SemanticLocatorCache::new()
        };
        let mut graph = if heal_opts.enabled {
            match heal_opts.graph_path.as_deref() {
                Some(p) => AppGraph::load_from_jsonl(p)?,
                None => AppGraph::new(),
            }
        } else {
            AppGraph::new()
        };
        let mut heal_report = if heal_opts.enabled {
            Some(HealReport {
                enabled: true,
                ..Default::default()
            })
        } else {
            None
        };

        let active_app_id = flow
            .app_id
            .clone()
            .unwrap_or_else(|| "unknown.app".to_string());

        for (idx, step) in flow.steps.iter().enumerate() {
            let step_start = Instant::now();
            let optional = step.is_optional();

            // Pre-step structural observation when healing is enabled on cacheable steps.
            let pre_obs = if heal_opts.enabled {
                self.client
                    .observe(&ObserveOptions {
                        include_image: false,
                        session_key: opts.session_key.clone(),
                        ..Default::default()
                    })
                    .await
                    .ok()
            } else {
                None
            };
            let pre_fp = pre_obs
                .as_ref()
                .map(|o| compute_structural_fingerprint(Some(&active_app_id), &o.elements));

            let mut step_cache_status: Option<CacheStatus> = None;
            let mut step_heal_tier: Option<HealTier> = None;
            let mut step_divergence: Option<StepDivergence> = None;

            let exec_res = match self.execute_step(flow, step, opts).await {
                Ok(output) => {
                    if heal_opts.enabled
                        && let Some((target, action_verb)) = step_target_and_verb(step)
                        && is_cacheable_action(action_verb, false, false)
                        && let Some(ref obs) = pre_obs
                    {
                        let fp = pre_fp.clone().unwrap_or_default();
                        let intent = build_target_intent(action_verb, target, flow, opts);
                        let key = LocatorCacheKey::new(&active_app_id, &fp, &intent);
                        let existed = cache.lookup(&key).is_some();
                        if let Some(matched_el) =
                            find_matching_element_for_target(target, flow, opts, &obs.elements)
                        {
                            let bundle = LocatorBundle::from_ui_element(
                                matched_el,
                                &obs.elements,
                                obs.geometry.width,
                                obs.geometry.height,
                                Some(fp),
                            );
                            if existed {
                                if let Some(entry_key) = cache.lookup(&key).map(|e| e.key.clone()) {
                                    cache.record_hit(&entry_key);
                                }
                                step_cache_status = Some(CacheStatus::Hit);
                                step_heal_tier = Some(HealTier::Exact);
                                if let Some(ref mut hr) = heal_report {
                                    hr.cache_hits += 1;
                                }
                            } else {
                                cache.upsert(key, bundle, action_verb, false, false);
                                cache.record_miss(None);
                                step_cache_status = Some(CacheStatus::Miss);
                                step_heal_tier = Some(HealTier::Exact);
                                if let Some(ref mut hr) = heal_report {
                                    hr.cache_misses += 1;
                                    hr.cache_writebacks += 1;
                                }
                            }
                        }
                    }
                    Ok(output)
                }
                Err(err) => {
                    let hard_halt = is_hard_safety_halt(err.code());
                    if heal_opts.enabled
                        && !hard_halt
                        && let Some((target, action_verb)) = step_target_and_verb(step)
                        && is_cacheable_action(action_verb, false, false)
                        && let Some(ref obs) = pre_obs
                    {
                        let fp = pre_fp.clone().unwrap_or_default();
                        let intent = build_target_intent(action_verb, target, flow, opts);
                        let key = LocatorCacheKey::new(&active_app_id, &fp, &intent);
                        let fallback_bundle = build_fallback_bundle(target, flow, opts, Some(fp));
                        let remaining = total_steps.saturating_sub(idx + 1);
                        let resolution = cache.resolve_and_heal(
                            &key,
                            &fallback_bundle,
                            &obs.elements,
                            obs.geometry.width,
                            obs.geometry.height,
                            idx,
                            step.name(),
                            remaining,
                        );
                        step_cache_status = Some(resolution.cache_status);
                        step_heal_tier = Some(resolution.tier);
                        if let Some(ref matched) = resolution.matched_element {
                            let mut healed_act = PhoneAction {
                                action: Some(action_verb.to_string()),
                                session_key: opts.session_key.clone(),
                                confirm_risky: opts.confirm_risky,
                                ..Default::default()
                            };
                            if !matched.label.trim().is_empty() {
                                healed_act.label = Some(matched.label.clone());
                            } else if let Some(ref id) = matched.identifier {
                                healed_act.identifier = Some(id.clone());
                            } else {
                                healed_act.x = Some(f64::from(matched.center.x));
                                healed_act.y = Some(f64::from(matched.center.y));
                                healed_act.coord_space = Some("pixel".to_string());
                            }
                            if let FlowStep::LongPressOn(t) = step
                                && let Some(ms) = t.hold_ms
                            {
                                healed_act.hold = Some((ms as f64 / 1000.0).clamp(0.1, 10.0));
                            }
                            match self.client.act(&healed_act).await {
                                Ok(healed_out) => {
                                    if let Some(ref mut hr) = heal_report {
                                        hr.healed_steps += 1;
                                        hr.cache_writebacks += 1;
                                    }
                                    Ok(healed_out)
                                }
                                Err(heal_err) => Err(heal_err),
                            }
                        } else {
                            step_divergence = resolution.divergence.clone();
                            if let Some(ref mut hr) = heal_report {
                                hr.cache_misses += 1;
                                if let Some(div) = resolution.divergence {
                                    hr.divergences.push(div);
                                }
                            }
                            Err(err)
                        }
                    } else {
                        Err(err)
                    }
                }
            };

            let step_elapsed = step_start.elapsed().as_millis() as u64;
            match exec_res {
                Ok(output) => {
                    completed_steps += 1;
                    if heal_opts.enabled
                        && let Some(ref from_fp) = pre_fp
                    {
                        let post_fp = self
                            .client
                            .observe(&ObserveOptions {
                                include_image: false,
                                session_key: opts.session_key.clone(),
                                ..Default::default()
                            })
                            .await
                            .ok()
                            .map(|o| {
                                compute_structural_fingerprint(Some(&active_app_id), &o.elements)
                            })
                            .unwrap_or_else(|| from_fp.clone());
                        let sig = step_action_signature(step, flow, opts);
                        graph.record_transition(
                            &active_app_id,
                            from_fp,
                            &sig,
                            &post_fp,
                            true,
                            step_elapsed,
                        );
                        if let Some(ref mut hr) = heal_report {
                            hr.graph_transitions_recorded += 1;
                        }
                    }
                    step_results.push(FlowStepResult {
                        index: idx,
                        step: step.name().to_string(),
                        ok: true,
                        optional,
                        skipped: false,
                        elapsed_ms: step_elapsed,
                        error: None,
                        error_code: None,
                        output: Some(output),
                        cache_status: step_cache_status,
                        heal_tier: step_heal_tier,
                        divergence: None,
                    });
                }
                Err(err) => {
                    let hard_halt = is_hard_safety_halt(err.code());
                    if optional && !hard_halt {
                        completed_steps += 1;
                        step_results.push(FlowStepResult {
                            index: idx,
                            step: step.name().to_string(),
                            ok: true,
                            optional: true,
                            skipped: true,
                            elapsed_ms: step_elapsed,
                            error: Some(err.to_string()),
                            error_code: Some(err.code().to_string()),
                            output: None,
                            cache_status: step_cache_status,
                            heal_tier: step_heal_tier,
                            divergence: step_divergence,
                        });
                    } else {
                        failed_step.get_or_insert(idx);
                        step_results.push(FlowStepResult {
                            index: idx,
                            step: step.name().to_string(),
                            ok: false,
                            optional,
                            skipped: false,
                            elapsed_ms: step_elapsed,
                            error: Some(err.to_string()),
                            error_code: Some(err.code().to_string()),
                            output: None,
                            cache_status: step_cache_status,
                            heal_tier: step_heal_tier,
                            divergence: step_divergence,
                        });
                        if opts.stop_on_error || hard_halt {
                            break;
                        }
                    }
                }
            }
        }

        if heal_opts.enabled {
            if let Some(ref cp) = heal_opts.cache_path {
                cache.save_to_path(cp)?;
            }
            if let Some(ref gp) = heal_opts.graph_path {
                graph.compact_jsonl(gp)?;
            }
        }

        let ok = failed_step.is_none();
        let flow_name = flow
            .name
            .clone()
            .or_else(|| flow.app_id.clone())
            .unwrap_or_else(|| "unnamed_flow".to_string());

        Ok(FlowRunReport {
            flow_name,
            app_id: flow.app_id.clone(),
            ok,
            total_steps,
            completed_steps,
            elapsed_ms: started.elapsed().as_millis() as u64,
            step_results,
            failed_step,
            heal_report,
        })
    }

    async fn execute_step(
        &self,
        flow: &FlowDefinition,
        step: &FlowStep,
        opts: &FlowRunOptions,
    ) -> CoreResult<Value> {
        let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);

        let base_action = |name: &str| PhoneAction {
            action: Some(name.to_string()),
            session_key: opts.session_key.clone(),
            confirm_risky: opts.confirm_risky,
            ..Default::default()
        };

        match step {
            FlowStep::LaunchApp {
                app_id,
                clear_state,
                ..
            } => {
                let target_app = app_id
                    .as_deref()
                    .or(flow.app_id.as_deref())
                    .map(interp)
                    .ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_MISSING_APP_ID",
                            "launchApp requires an appId on the step or flow header.",
                        )
                    })?;
                let mut act = base_action("launch_app");
                act.bundle_id = Some(target_app);
                act.kill_existing = *clear_state;
                self.client.act(&act).await
            }
            FlowStep::TerminateApp { app_id, .. } => {
                let target_app = app_id
                    .as_deref()
                    .or(flow.app_id.as_deref())
                    .map(interp)
                    .ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_MISSING_APP_ID",
                            "terminateApp requires an appId on the step or flow header.",
                        )
                    })?;
                let mut act = base_action("terminate_app");
                act.bundle_id = Some(target_app);
                self.client.act(&act).await
            }
            FlowStep::OpenLink { url, .. } => {
                let resolved_url = interp(url);
                let mut act = base_action("open_url");
                act.uri = Some(resolved_url);
                self.client.act(&act).await
            }
            FlowStep::TapOn(target) => {
                let act = self.build_target_action("tap", target, flow, opts)?;
                self.client.act(&act).await
            }
            FlowStep::DoubleTapOn(target) => {
                let act = self.build_target_action("double_tap", target, flow, opts)?;
                self.client.act(&act).await
            }
            FlowStep::LongPressOn(target) => {
                let mut act = self.build_target_action("long_press", target, flow, opts)?;
                if let Some(ms) = target.hold_ms {
                    act.hold = Some((ms as f64 / 1000.0).clamp(0.1, 10.0));
                }
                self.client.act(&act).await
            }
            FlowStep::InputText {
                text,
                clear,
                submit,
                ..
            } => {
                let mut act = base_action("type_text");
                act.text = Some(interp(text));
                act.clear = *clear;
                act.submit = *submit;
                self.client.act(&act).await
            }
            FlowStep::EraseText { count, .. } => {
                let total = (*count).clamp(1, MAX_ERASE_TEXT_COUNT);
                let mut remaining = total;
                let mut last_res = serde_json::json!({ "ok": true, "erased": 0 });
                while remaining > 0 {
                    let chunk = remaining.min(ERASE_TEXT_CHUNK_SIZE);
                    let mut act = base_action("press_key");
                    act.key = Some("backspace".to_string());
                    act.count = Some(chunk);
                    last_res = self.client.act(&act).await?;
                    remaining -= chunk;
                }
                Ok(last_res)
            }
            FlowStep::PressKey { key, count, .. } => {
                let resolved = interp(key);
                let low = resolved.trim().to_ascii_lowercase();
                if low == "home" {
                    self.client.act(&base_action("home")).await
                } else if matches!(low.as_str(), "lock" | "power" | "volume_up" | "volume_down") {
                    let mut act = base_action("press_button");
                    act.button = Some(low);
                    self.client.act(&act).await
                } else {
                    let mut act = base_action("press_key");
                    act.key = Some(low);
                    act.count = Some((*count).max(1));
                    self.client.act(&act).await
                }
            }
            FlowStep::Scroll { direction, .. } => {
                let mut act = base_action("scroll");
                act.direction = Some(interp(direction));
                self.client.act(&act).await
            }
            FlowStep::Swipe {
                start,
                end,
                direction,
                duration_ms,
                ..
            } => {
                let mut act = base_action("swipe");
                if let (Some(s), Some(e)) = (start.as_deref(), end.as_deref()) {
                    let (x1, y1, space1) = parse_point_spec(&interp(s))?;
                    let (x2, y2, space2) = parse_point_spec(&interp(e))?;
                    if space1 != space2 {
                        return Err(CoreError::coded(
                            "FLOW_INVALID_POINT",
                            "swipe start and end must use the same coordinate space (both points or both percentages).",
                        ));
                    }
                    act.x = Some(x1);
                    act.y = Some(y1);
                    act.x2 = Some(x2);
                    act.y2 = Some(y2);
                    act.coord_space = Some(space1.to_string());
                } else {
                    act.direction = Some(
                        direction
                            .as_deref()
                            .map(interp)
                            .unwrap_or_else(|| "up".to_string()),
                    );
                }
                if let Some(ms) = duration_ms {
                    act.duration = Some((*ms as f64 / 1000.0).clamp(0.05, 10.0));
                }
                self.client.act(&act).await
            }
            FlowStep::Back { .. } => {
                let mut act = base_action("swipe");
                act.direction = Some("back".to_string());
                self.client.act(&act).await
            }
            FlowStep::Home { .. } => self.client.act(&base_action("home")).await,
            FlowStep::AssertVisible(target) => {
                let text = target.text.as_deref().map(interp);
                let id = target.id.as_deref().map(interp);
                let timeout_s = target
                    .timeout_ms
                    .map(|ms| (ms as f64 / 1000.0).clamp(0.1, 120.0))
                    .unwrap_or(5.0);
                let res = self
                    .client
                    .wait(&WaitOptions {
                        text: text.clone(),
                        identifier: id.clone(),
                        timeout: Some(timeout_s),
                        interval: Some(0.1),
                        include_image: false,
                        session_key: opts.session_key.clone(),
                        ..Default::default()
                    })
                    .await?;
                if res.get("matched").and_then(Value::as_bool) != Some(true) {
                    return Err(CoreError::with_details(
                        "FLOW_ASSERTION_FAILED",
                        format!(
                            "assertVisible failed: target {text:?} / {id:?} not visible within {timeout_s:.2}s"
                        ),
                        None,
                        res,
                    ));
                }
                Ok(res)
            }
            FlowStep::AssertNotVisible(target) => {
                let wait_opts = Self::build_assert_not_visible_wait_options(target, flow, opts)?;
                let timeout_s = wait_opts.timeout.unwrap_or(5.0);
                let res = self.client.wait(&wait_opts).await?;
                if res.get("matched").and_then(Value::as_bool) != Some(true) {
                    return Err(CoreError::with_details(
                        "FLOW_ASSERTION_FAILED",
                        format!(
                            "assertNotVisible failed: {:?} / {:?} remained visible for {timeout_s:.2}s",
                            wait_opts.gone_text, wait_opts.gone_identifier
                        ),
                        None,
                        res,
                    ));
                }
                Ok(res)
            }
            FlowStep::WaitForAnimationToEnd { timeout_ms, .. } => {
                let stable_timeout = timeout_ms
                    .map(|ms| (ms as f64 / 1000.0).clamp(0.2, 60.0))
                    .unwrap_or(3.0);
                let obs = self
                    .client
                    .observe(&ObserveOptions {
                        include_image: false,
                        wait_stable: true,
                        stable_timeout: Some(stable_timeout),
                        stable_settle: Some(0.15),
                        stable_poll_interval: Some(0.1),
                        session_key: opts.session_key.clone(),
                        ..Default::default()
                    })
                    .await?;
                Ok(serde_json::json!({
                    "ok": obs.ok,
                    "observation_id": obs.observation_id,
                    "element_count": obs.element_count,
                }))
            }
        }
    }

    fn build_assert_not_visible_wait_options(
        target: &FlowTarget,
        flow: &FlowDefinition,
        opts: &FlowRunOptions,
    ) -> CoreResult<WaitOptions> {
        let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);
        let gone_text = target.text.as_deref().map(interp);
        let gone_identifier = target.id.as_deref().map(interp);
        if gone_text.is_none() && gone_identifier.is_none() {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                "assertNotVisible requires `text` or `id`.",
            ));
        }
        let timeout_s = target
            .timeout_ms
            .map(|ms| (ms as f64 / 1000.0).clamp(0.1, 120.0))
            .unwrap_or(5.0);
        Ok(WaitOptions {
            gone_text,
            gone_identifier,
            timeout: Some(timeout_s),
            interval: Some(0.1),
            include_image: false,
            session_key: opts.session_key.clone(),
            ..Default::default()
        })
    }

    fn build_target_action(
        &self,
        action_name: &str,
        target: &FlowTarget,
        flow: &FlowDefinition,
        opts: &FlowRunOptions,
    ) -> CoreResult<PhoneAction> {
        let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);
        let mut act = PhoneAction {
            action: Some(action_name.to_string()),
            session_key: opts.session_key.clone(),
            confirm_risky: opts.confirm_risky,
            ..Default::default()
        };

        if let Some(ref pt) = target.point {
            let (x, y, space) = parse_point_spec(&interp(pt))?;
            act.x = Some(x);
            act.y = Some(y);
            act.coord_space = Some(space.to_string());
            return Ok(act);
        }

        let text = target.text.as_deref().map(interp);
        let id = target.id.as_deref().map(interp);

        if target.index.is_some() || (text.is_some() && id.is_some()) {
            let mut sel_map = Map::new();
            if let Some(t) = text {
                sel_map.insert("label".into(), Value::String(t));
            }
            if let Some(i) = id {
                sel_map.insert("id".into(), Value::String(i));
            }
            if let Some(idx) = target.index {
                sel_map.insert("index".into(), Value::from(idx));
            }
            act.selector = Some(Value::Object(sel_map));
        } else if let Some(t) = text {
            if t.starts_with("@e") {
                act.element_ref = Some(t);
            } else {
                act.label = Some(t);
            }
        } else if let Some(i) = id {
            act.identifier = Some(i);
        }

        Ok(act)
    }
}

fn step_target_and_verb(step: &FlowStep) -> Option<(&FlowTarget, &'static str)> {
    match step {
        FlowStep::TapOn(t) => Some((t, "tap")),
        FlowStep::DoubleTapOn(t) => Some((t, "double_tap")),
        FlowStep::LongPressOn(t) => Some((t, "long_press")),
        _ => None,
    }
}

fn build_target_intent(
    verb: &str,
    target: &FlowTarget,
    flow: &FlowDefinition,
    opts: &FlowRunOptions,
) -> String {
    let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);
    let tok = target
        .text
        .as_deref()
        .map(interp)
        .or_else(|| target.id.as_deref().map(interp))
        .or_else(|| target.point.as_deref().map(interp))
        .unwrap_or_else(|| "target".to_string());
    format!("{verb}:{tok}")
}

fn build_fallback_bundle(
    target: &FlowTarget,
    flow: &FlowDefinition,
    opts: &FlowRunOptions,
    screen_fingerprint: Option<String>,
) -> LocatorBundle {
    let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);
    LocatorBundle {
        ax_id: target.id.as_deref().map(interp),
        role: None,
        label: target.text.as_deref().map(interp),
        row_anchor: None,
        normalized_bbox: None,
        screen_fingerprint,
    }
}

fn find_matching_element_for_target<'a>(
    target: &FlowTarget,
    flow: &FlowDefinition,
    opts: &FlowRunOptions,
    elements: &'a [agent_iphone_vision::UiElement],
) -> Option<&'a agent_iphone_vision::UiElement> {
    let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);
    if let Some(id) = target.id.as_deref().map(interp)
        && let Some(el) = elements
            .iter()
            .find(|e| e.identifier.as_deref().is_some_and(|ei| ei == id))
    {
        return Some(el);
    }
    if let Some(txt) = target.text.as_deref().map(interp) {
        let low = txt.trim().to_ascii_lowercase();
        if let Some(el) = elements
            .iter()
            .find(|e| e.label.trim().to_ascii_lowercase() == low)
        {
            return Some(el);
        }
    }
    None
}

fn step_action_signature(step: &FlowStep, flow: &FlowDefinition, opts: &FlowRunOptions) -> String {
    let interp = |s: &str| interpolate_template(s, &opts.args, &flow.env);
    match step {
        FlowStep::TapOn(t) | FlowStep::DoubleTapOn(t) | FlowStep::LongPressOn(t) => {
            build_target_intent(step.name(), t, flow, opts)
        }
        FlowStep::LaunchApp { app_id, .. } => format!(
            "launchApp:{}",
            app_id
                .as_deref()
                .or(flow.app_id.as_deref())
                .map(interp)
                .unwrap_or_default()
        ),
        FlowStep::Scroll { direction, .. } => format!("scroll:{}", interp(direction)),
        FlowStep::PressKey { key, .. } => format!("pressKey:{}", interp(key)),
        _ => step.name().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockPhoneBackend;
    use crate::policy::ControlPolicy;
    use std::sync::Arc;

    #[test]
    fn parses_maestro_yaml_flow_with_header_and_multiline_steps() {
        let yaml = r#"
appId: com.apple.Preferences
name: settings-smoke
env:
  DEFAULT_TAB: General
---
- launchApp:
    clearState: true
- assertVisible: "{{DEFAULT_TAB}}"
- tapOn:
    text: "General"
    id: "GENERAL_ROW"
- inputText: "{{QUERY}}"
- eraseText: 3
- pressKey: Enter
- swipe:
    start: "50%,80%"
    end: "50%,20%"
    duration: 300
- scroll: down
- back
- home
- openLink: "https://example.com/{{QUERY}}"
- assertNotVisible:
    text: "NonExistentBanner"
    timeout: 500
- waitForAnimationToEnd
- terminateApp
"#;

        let flow = parse_flow(yaml).unwrap();
        assert_eq!(flow.name.as_deref(), Some("settings-smoke"));
        assert_eq!(flow.app_id.as_deref(), Some("com.apple.Preferences"));
        assert_eq!(
            flow.env.get("DEFAULT_TAB").map(String::as_str),
            Some("General")
        );
        assert_eq!(flow.steps.len(), 14);
        assert!(matches!(
            flow.steps[0],
            FlowStep::LaunchApp {
                clear_state: true,
                ..
            }
        ));
        assert!(matches!(
            flow.steps[4],
            FlowStep::EraseText { count: 3, .. }
        ));
    }

    #[tokio::test]
    async fn executes_maestro_yaml_flow_with_interpolation_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(backend.clone(), policy).with_runtime_dir(dir.path().to_path_buf());

        let yaml = r#"
appId: com.apple.Preferences
name: search-wifi
---
- launchApp
- assertVisible: "General"
- tapOn: "General"
- doubleTapOn:
    point: "50%,30%"
- longPressOn:
    text: "Wi-Fi"
    hold: 600
- inputText: "{{QUERY}}"
- eraseText: 2
- pressKey: Enter
- scroll: down
- swipe:
    start: "50%,75%"
    end: "50%,25%"
    duration: 250
- openLink: "https://example.com/search?q={{QUERY}}"
- back
- home
- assertNotVisible:
    text: "MissingLabelXYZ"
    timeout: 400
- tapOn:
    text: "DefinitelyNotPresent"
    optional: true
- waitForAnimationToEnd:
    timeout: 1000
- terminateApp
"#;

        let mut opts = FlowRunOptions::default();
        opts.args.insert("QUERY".into(), "Bluetooth".into());

        let report = FlowRunner::new(&client).run_str(yaml, &opts).await.unwrap();
        assert!(report.ok, "flow failed: {:?}", report.step_results);
        assert_eq!(report.flow_name, "search-wifi");
        assert_eq!(report.total_steps, 17);
        assert_eq!(report.completed_steps, 17);
        assert!(report.failed_step.is_none());
        // Optional missing step should be recorded as skipped + ok.
        assert!(report.step_results[14].skipped);
        assert!(report.step_results[14].ok);

        let recorded = backend.actions.lock().await.clone();
        assert!(recorded.iter().any(|a| {
            a.kind == "type_text"
                && a.detail.get("text").and_then(Value::as_str) == Some("Bluetooth")
        }));
        assert!(recorded.iter().any(|a| {
            a.kind == "open_url"
                && a.detail.get("url").and_then(Value::as_str)
                    == Some("https://example.com/search?q=Bluetooth")
        }));
    }

    #[tokio::test]
    async fn parses_and_runs_json_flow_and_reports_assertion_failure() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(backend, policy).with_runtime_dir(dir.path().to_path_buf());

        let json_flow = r#"{
            "name": "json-fail-check",
            "appId": "com.apple.Preferences",
            "steps": [
                { "launchApp": "com.apple.Preferences" },
                { "assertVisible": { "text": "DoesNotExistAnywhere", "timeout": 150 } },
                { "home": null }
            ]
        }"#;

        let report = FlowRunner::new(&client)
            .run_str(json_flow, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(!report.ok);
        assert_eq!(report.failed_step, Some(1));
        assert_eq!(report.completed_steps, 1);
        assert_eq!(
            report.step_results[1].error_code.as_deref(),
            Some("FLOW_ASSERTION_FAILED")
        );
    }

    #[tokio::test]
    async fn open_link_dispatches_open_url_and_enforces_call_scheme_guard() {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(backend.clone(), policy).with_runtime_dir(dir.path().to_path_buf());

        // 1. tel: scheme must be gated by call-scheme guard (APPROVAL_REQUIRED)
        let tel_yaml = r#"
- openLink: "tel:+15551234567"
"#;
        let report = FlowRunner::new(&client)
            .run_str(tel_yaml, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(!report.ok);
        assert_eq!(
            report.step_results[0].error_code.as_deref(),
            Some("APPROVAL_REQUIRED")
        );

        // 2. https: scheme succeeds via open_url
        let https_yaml = r#"
- openLink: "https://example.com"
"#;
        let report_ok = FlowRunner::new(&client)
            .run_str(https_yaml, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(
            report_ok.ok,
            "https openLink failed: {:?}",
            report_ok.step_results
        );
        let recorded = backend.actions.lock().await.clone();
        assert!(recorded.iter().any(|a| {
            a.kind == "open_url"
                && a.detail.get("url").and_then(Value::as_str) == Some("https://example.com")
        }));
    }

    #[tokio::test]
    async fn flow_blocks_process_env_exfil_optional_safety_swallow_id_not_visible_and_chunks_erase()
    {
        // 1. interpolate_template MUST NOT read arbitrary process env vars (e.g. PATH/HOME).
        let args = HashMap::new();
        let flow_env = HashMap::from([("ALLOWED".to_string(), "ok-val".to_string())]);
        assert_eq!(
            interpolate_template("{{PATH}}-{{ALLOWED}}", &args, &flow_env),
            "{{PATH}}-ok-val"
        );

        // 2. optional: true MUST NOT swallow PAUSED_BY_HUMAN or CONTROL_DISABLED.
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(backend.clone(), policy).with_runtime_dir(dir.path().to_path_buf());
        client
            .pause(Some("operator test pause".into()))
            .await
            .unwrap();

        let opt_yaml = r#"
- tapOn:
    text: "General"
    optional: true
- home
"#;
        let paused_report = FlowRunner::new(&client)
            .run_str(opt_yaml, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(!paused_report.ok);
        assert_eq!(paused_report.failed_step, Some(0));
        assert!(
            matches!(
                paused_report.step_results[0].error_code.as_deref(),
                Some("PAUSED_BY_HUMAN" | "TAKEOVER_ACTIVE")
            ),
            "expected pause/takeover halt, got {:?}",
            paused_report.step_results[0].error_code
        );
        assert!(
            !paused_report.step_results[0].skipped,
            "PAUSED_BY_HUMAN / TAKEOVER_ACTIVE must not be marked skipped"
        );
        assert_eq!(paused_report.step_results.len(), 1);

        // 3. AssertNotVisible with `id` populates `gone_identifier` (NOT `gone_text`).
        let target = FlowTarget {
            id: Some("spinner_id".into()),
            timeout_ms: Some(300),
            ..Default::default()
        };
        let empty_flow = FlowDefinition {
            app_id: None,
            name: None,
            env: HashMap::new(),
            steps: Vec::new(),
        };
        let wait_opts = FlowRunner::build_assert_not_visible_wait_options(
            &target,
            &empty_flow,
            &FlowRunOptions::default(),
        )
        .unwrap();
        assert!(wait_opts.gone_text.is_none());
        assert_eq!(wait_opts.gone_identifier.as_deref(), Some("spinner_id"));

        // 4. EraseText > 50 chunks into batches of <= 50 (e.g. 75 -> 50 + 25).
        let backend2 = Arc::new(MockPhoneBackend::default());
        let mut policy2 = ControlPolicy::new(true, false);
        policy2.min_action_interval_ms = 0.0;
        let client2 = PhoneClient::new(backend2.clone(), policy2)
            .with_runtime_dir(dir.path().join("erase-rt"));
        let erase_yaml = r#"
- eraseText: 75
"#;
        let erase_report = FlowRunner::new(&client2)
            .run_str(erase_yaml, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(
            erase_report.ok,
            "eraseText: 75 failed: {:?}",
            erase_report.step_results
        );
        let counts: Vec<u64> = backend2
            .actions
            .lock()
            .await
            .iter()
            .filter(|a| a.kind == "press_key")
            .filter_map(|a| a.detail.get("count").and_then(Value::as_u64))
            .collect();
        assert_eq!(counts, vec![50, 25]);
    }

    #[tokio::test]
    async fn flow_run_with_heal_self_heals_drifted_label_writes_cache_and_records_graph() {
        let dir = tempfile::tempdir().unwrap();
        let cache_path = dir.path().join("settings.cache.yaml");
        let graph_path = dir.path().join("app_graph.jsonl");

        let backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(backend, policy).with_runtime_dir(dir.path().to_path_buf());

        // MockPhoneBackend exposes "General" — use a slightly drifted copy "Generals" to trigger Tier 2 semantic heal!
        let yaml = r#"
appId: com.apple.Preferences
name: heal-smoke
---
- tapOn: "Generals"
- home
"#;
        let report = FlowRunner::new(&client)
            .with_heal(FlowHealOptions {
                enabled: true,
                cache_path: Some(cache_path.clone()),
                graph_path: Some(graph_path.clone()),
            })
            .run_str(yaml, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(report.ok, "healed flow failed: {:?}", report.step_results);
        assert_eq!(
            report.step_results[0].cache_status,
            Some(CacheStatus::Healed)
        );
        assert_eq!(
            report.step_results[0].heal_tier,
            Some(HealTier::SemanticAnchor)
        );
        let hr = report.heal_report.expect("expected heal_report");
        assert_eq!(hr.healed_steps, 1);
        assert!(hr.cache_writebacks >= 1);
        assert!(hr.graph_transitions_recorded >= 1);
        assert!(cache_path.exists());
        assert!(graph_path.exists());

        let persisted_cache = SemanticLocatorCache::load_from_path(&cache_path).unwrap();
        assert!(!persisted_cache.is_empty());
        let persisted_graph = AppGraph::load_from_jsonl(&graph_path).unwrap();
        assert!(persisted_graph.edge_count() >= 1);

        // Now verify completely unhealable target emits StepDivergence
        let bad_yaml = r#"
appId: com.apple.Preferences
name: unhealable-smoke
---
- tapOn: "CompletelyUnrelatedQuantumButton9999"
"#;
        let bad_report = FlowRunner::new(&client)
            .with_heal(FlowHealOptions {
                enabled: true,
                cache_path: None,
                graph_path: None,
            })
            .run_str(bad_yaml, &FlowRunOptions::default())
            .await
            .unwrap();
        assert!(!bad_report.ok);
        assert!(bad_report.step_results[0].divergence.is_some());
        assert_eq!(bad_report.heal_report.unwrap().divergences.len(), 1);
    }
}
