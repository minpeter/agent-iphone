//! Interactive HTML Visual Replay Report (`diagnose --html`), Upgraded Offline HTML Session
//! Replay Explorer (`trajectory view`, `trajectory diff --html`, `eval --html`), & OTel JSON
//! Trace Export (`--otel-out`).

use std::collections::BTreeMap;
use std::path::Path;

use agent_iphone_core::{
    EvalMetricsSummary, JournalEntry, SafetyBenchReport, StepDivergence, TrajectoryDiffReport,
    TrajectoryStep, load_trajectory_session,
};
use anyhow::Result;
use base64::Engine as _;
use serde::Serialize;
use serde_json::Value;

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escape JSON for safe inline embedding inside `<script>` tags (prevents `</script>` breakout
/// and HTML parser edge cases without altering JSON semantics).
fn escape_json_for_script(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 32);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render a self-contained interactive HTML visual replay report from a diagnose JSON payload
/// and execution journal entries.
pub fn render_html_replay_report(
    diagnose_json: &Value,
    journal_entries: &[JournalEntry],
) -> String {
    let pretty_diag =
        serde_json::to_string_pretty(diagnose_json).unwrap_or_else(|_| "{}".to_string());
    let mut rows = String::new();
    for entry in journal_entries {
        let ok = entry.effect.is_done() && entry.error_code.is_none();
        let status_cls = if ok { "ok" } else { "err" };
        let status_label = if ok { "OK" } else { "ERR" };
        let err_text = entry.error_code.as_deref().unwrap_or("-");
        let obs_id = entry.observation_id.as_deref().unwrap_or("-");
        rows.push_str(&format!(
            "<tr class=\"{status_cls}\" data-action=\"{}\">\
             <td>#{}</td>\
             <td>{}</td>\
             <td><code>{}</code></td>\
             <td>{:?}</td>\
             <td>{}</td>\
             <td>{}</td>\
             <td>{}</td>\
             <td><code>{}</code></td>\
             </tr>\n",
            escape_html(&entry.action),
            entry.id,
            entry.timestamp_ms,
            escape_html(&entry.action),
            entry.effect,
            status_label,
            escape_html(err_text),
            escape_html(&entry.summary),
            escape_html(obs_id),
        ));
    }
    if rows.is_empty() {
        rows.push_str("<tr><td colspan=\"8\">No execution journal entries recorded in this session.</td></tr>");
    }

    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>agent-iphone Visual Replay Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; background: #0f1117; color: #e6ebff; }}
  h1, h2 {{ margin-top: 0; }}
  .cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }}
  .card {{ background: #181d29; border: 1px solid #2b344a; border-radius: 10px; padding: 12px 16px; min-width: 160px; }}
  .card .label {{ font-size: 12px; color: #94a3b8; }}
  .card .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  input {{ background: #181d29; color: #e6ebff; border: 1px solid #334155; border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; width: 280px; }}
  table {{ width: 100%; border-collapse: collapse; background: #151924; border-radius: 10px; overflow: hidden; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #232b3e; font-size: 13px; }}
  tr.ok td:nth-child(5) {{ color: #34d399; font-weight: 600; }}
  tr.err td:nth-child(5) {{ color: #f87171; font-weight: 600; }}
  pre {{ background: #151924; border: 1px solid #232b3e; border-radius: 10px; padding: 14px; overflow-x: auto; font-size: 12px; }}
</style>
</head>
<body>
  <h1>agent-iphone Visual Replay &amp; Diagnostics</h1>
  <div class="cards">
    <div class="card"><div class="label">Journal Steps</div><div class="val">{}</div></div>
    <div class="card"><div class="label">Failures</div><div class="val">{}</div></div>
    <div class="card"><div class="label">Diagnose OK</div><div class="val">{}</div></div>
  </div>
  <h2>Action Timeline</h2>
  <input id="filter" placeholder="Filter by action name…" oninput="filterRows()" />
  <table id="timeline">
    <thead><tr><th>Seq</th><th>Timestamp (ms)</th><th>Action</th><th>Effect</th><th>Status</th><th>Error</th><th>Summary</th><th>Observation</th></tr></thead>
    <tbody>
      {}
    </tbody>
  </table>
  <h2>Diagnostic Snapshot (Redacted)</h2>
  <pre>{}</pre>
<script>
function filterRows() {{
  const q = document.getElementById('filter').value.toLowerCase();
  for (const tr of document.querySelectorAll('#timeline tbody tr')) {{
    const act = (tr.dataset.action || '').toLowerCase();
    tr.style.display = (!q || act.includes(q)) ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"##,
        journal_entries.len(),
        journal_entries
            .iter()
            .filter(|e| !e.effect.is_done() || e.error_code.is_some())
            .count(),
        diagnose_json
            .get("ok")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        rows,
        escape_html(&pretty_diag),
    )
}

/// Build an OpenTelemetry OTLP/JSON (`resourceSpans`) trace document from a diagnose snapshot
/// and execution journal entries.
pub fn build_otel_trace_json(diagnose_json: &Value, journal_entries: &[JournalEntry]) -> Value {
    let trace_id = uuid::Uuid::new_v4().simple().to_string();
    let spans: Vec<Value> = journal_entries
        .iter()
        .enumerate()
        .map(|(idx, entry)| {
            let start_ns = u128::from(entry.timestamp_ms) * 1_000_000;
            let next_start_ns = journal_entries
                .get(idx + 1)
                .map(|n| u128::from(n.timestamp_ms) * 1_000_000)
                .filter(|&ns| ns > start_ns && ns.saturating_sub(start_ns) <= 60_000_000_000);
            let end_ns = next_start_ns.unwrap_or(start_ns + 1_000_000);
            let span_id = format!("{:016x}", entry.id.max(1));
            let mut attrs = vec![
                serde_json::json!({ "key": "agent_iphone.action", "value": { "stringValue": entry.action } }),
                serde_json::json!({ "key": "agent_iphone.effect", "value": { "stringValue": format!("{:?}", entry.effect) } }),
            ];
            if !entry.summary.is_empty() {
                attrs.push(serde_json::json!({ "key": "agent_iphone.summary", "value": { "stringValue": entry.summary } }));
            }
            if let Some(ref obs_id) = entry.observation_id {
                attrs.push(serde_json::json!({ "key": "agent_iphone.observation_id", "value": { "stringValue": obs_id } }));
            }
            if let Some(ref req_id) = entry.request_id {
                attrs.push(serde_json::json!({ "key": "agent_iphone.request_id", "value": { "stringValue": req_id } }));
            }
            if let Some(ref err_code) = entry.error_code {
                attrs.push(serde_json::json!({ "key": "error.code", "value": { "stringValue": err_code } }));
            }
            serde_json::json!({
                "traceId": trace_id,
                "spanId": span_id,
                "name": format!("phone.{}", entry.action),
                "kind": 1,
                "startTimeUnixNano": start_ns.to_string(),
                "endTimeUnixNano": end_ns.to_string(),
                "attributes": attrs,
                "status": {
                    "code": if entry.effect.is_done() && entry.error_code.is_none() { 1 } else { 2 },
                    "message": entry.error_code.clone().unwrap_or_default(),
                }
            })
        })
        .collect();

    serde_json::json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    { "key": "service.name", "value": { "stringValue": "agent-iphone" } },
                    { "key": "service.version", "value": { "stringValue": env!("CARGO_PKG_VERSION") } },
                    { "key": "diagnose.ok", "value": { "boolValue": diagnose_json.get("ok").and_then(Value::as_bool).unwrap_or(false) } },
                ]
            },
            "scopeSpans": [{
                "scope": {
                    "name": "agent-iphone-cli",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "spans": spans,
            }]
        }]
    })
}

fn write_private_atomic_file_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        anyhow::bail!(
            "Refusing to write diagnostic report through symlink {}",
            path.display()
        );
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("report");
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> Result<()> {
        use std::io::Write;
        let mut f = opts.open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    #[cfg(windows)]
    let rename_res = match std::fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(_) => {
            if path.exists() {
                let _ = std::fs::remove_file(path);
            }
            std::fs::rename(&tmp_path, path)
        }
    };
    #[cfg(not(windows))]
    let rename_res = std::fs::rename(&tmp_path, path);
    if let Err(err) = rename_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

/// Write the HTML replay report to `path` with `0600` private permissions (rejecting symlinks).
pub fn write_html_replay_report(
    path: &Path,
    diagnose_json: &Value,
    journal_entries: &[JournalEntry],
) -> Result<()> {
    let html = render_html_replay_report(diagnose_json, journal_entries);
    write_private_atomic_file_0600(path, html.as_bytes())
}

/// Write the OTel OTLP/JSON trace document to `path` with `0600` private permissions (rejecting symlinks).
pub fn write_otel_trace_json(
    path: &Path,
    diagnose_json: &Value,
    journal_entries: &[JournalEntry],
) -> Result<()> {
    let otel = build_otel_trace_json(diagnose_json, journal_entries);
    let bytes = serde_json::to_string_pretty(&otel)?;
    write_private_atomic_file_0600(path, bytes.as_bytes())
}

/// Input bundle for the upgraded self-contained Offline HTML Session Replay Explorer.
#[derive(Debug, Clone, Default)]
pub struct SessionReplayExplorerInput {
    pub session_id: String,
    pub title: String,
    pub steps: Vec<TrajectoryStep>,
    /// Optional per-step screenshot data URLs (`data:image/png;base64,...` or raw base64 PNG) keyed by step `seq`.
    pub screenshots_base64: BTreeMap<u64, String>,
    /// Optional per-step accessibility tree JSON snapshots keyed by step `seq`.
    pub ax_snapshots: BTreeMap<u64, Value>,
    /// Optional cross-run failure diff report (`trajectory diff --html`).
    pub diff_report: Option<TrajectoryDiffReport>,
    /// Optional offline SafetyBench summary badge & case matrix.
    pub safety_report: Option<SafetyBenchReport>,
    /// Optional multi-seed eval metrics badge (`pass@1`, `pass^k`, `ms/step`).
    pub eval_metrics: Option<EvalMetricsSummary>,
    /// Optional self-healing divergence diagnostics (`flow run --heal`).
    pub divergences: Vec<StepDivergence>,
}

const MAX_EMBEDDED_ARTIFACT_BYTES: u64 = 4 * 1024 * 1024;

fn read_confined_non_symlink(session_dir: &Path, rel_path: &str) -> Option<Vec<u8>> {
    if rel_path.is_empty()
        || rel_path.starts_with('/')
        || rel_path.starts_with('\\')
        || rel_path.contains("..")
    {
        return None;
    }
    let full = session_dir.join(rel_path);
    let meta = std::fs::symlink_metadata(&full).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > MAX_EMBEDDED_ARTIFACT_BYTES
    {
        return None;
    }
    std::fs::read(&full).ok()
}

/// Load a recorded trajectory session directory into a [`SessionReplayExplorerInput`],
/// safely embedding non-symlink PNG/JPEG screenshots (base64 data URIs) and AX JSON artifacts.
pub fn load_session_replay_input(session_dir: &Path) -> Result<SessionReplayExplorerInput> {
    let (manifest, steps) = load_trajectory_session(session_dir)?;
    let session_id = if !manifest.session_id.trim().is_empty() {
        manifest.session_id
    } else {
        session_dir
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| "trajectory-session".to_string())
    };

    let mut screenshots_base64 = BTreeMap::new();
    let mut ax_snapshots = BTreeMap::new();

    for step in &steps {
        for art in &step.artifacts {
            let mime_lower = art.mime_type.to_ascii_lowercase();
            let kind_lower = art.kind.to_ascii_lowercase();
            if (mime_lower.starts_with("image/") || kind_lower.contains("screenshot"))
                && !screenshots_base64.contains_key(&step.seq)
            {
                if let Some(bytes) = read_confined_non_symlink(session_dir, &art.path) {
                    let mime = if mime_lower.starts_with("image/") {
                        art.mime_type.as_str()
                    } else {
                        "image/png"
                    };
                    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                    screenshots_base64.insert(step.seq, format!("data:{mime};base64,{b64}"));
                }
            } else if (kind_lower.contains("ax") || kind_lower.contains("tree"))
                && !ax_snapshots.contains_key(&step.seq)
                && let Some(bytes) = read_confined_non_symlink(session_dir, &art.path)
                && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
            {
                ax_snapshots.insert(step.seq, val);
            }
        }
    }

    Ok(SessionReplayExplorerInput {
        title: format!("Session Replay Explorer — {session_id}"),
        session_id,
        steps,
        screenshots_base64,
        ax_snapshots,
        diff_report: None,
        safety_report: None,
        eval_metrics: None,
        divergences: Vec::new(),
    })
}

#[derive(Debug, Serialize)]
struct ExplorerEmbeddedStep<'a> {
    seq: u64,
    ts_ms: u64,
    ts_utc: &'a str,
    duration_ms: u64,
    source: &'a str,
    method: &'a str,
    ok: bool,
    outcome: Option<&'a str>,
    error_code: Option<&'a str>,
    error_message: Option<&'a str>,
    foreground_app: Option<&'a str>,
    flag_secure: Option<bool>,
    screen_changed: Option<bool>,
    screen_dhash_distance: Option<u8>,
    resolved_target: Option<&'a Value>,
    timing_ms: &'a BTreeMap<String, u64>,
    request: &'a Value,
    response: Option<&'a Value>,
    screenshot: Option<String>,
    ax_snapshot: Option<&'a Value>,
}

#[derive(Debug, Serialize)]
struct ExplorerEmbeddedPayload<'a> {
    session_id: &'a str,
    title: &'a str,
    steps: Vec<ExplorerEmbeddedStep<'a>>,
    diff_report: Option<&'a TrajectoryDiffReport>,
    safety_report: Option<&'a SafetyBenchReport>,
    eval_metrics: Option<&'a EvalMetricsSummary>,
    divergences: &'a [StepDivergence],
}

fn normalize_data_uri(raw: &str) -> String {
    if raw.starts_with("data:image/") {
        raw.to_string()
    } else {
        format!("data:image/png;base64,{raw}")
    }
}

/// Render a self-contained, zero-CDN interactive Offline HTML Session Replay Explorer.
///
/// Features:
/// - Synchronized timeline scrubber (`<input type="range">`, Prev/Next, Play/Pause, keyboard navigation)
/// - Embedded screenshot canvas + SVG bounding-box/tap reticle overlay from `resolved_target`
/// - Searchable AX tree & request/response inspector + per-step latency breakdown bar
/// - Side-by-side cross-run failure diff view when `diff_report` is supplied
/// - Offline `SafetyBenchReport` badge & case table + multi-seed `EvalMetricsSummary` badges
/// - Self-healing `StepDivergence` diagnostics panel
pub fn render_session_replay_explorer_html(input: &SessionReplayExplorerInput) -> String {
    let title = if input.title.trim().is_empty() {
        format!(
            "agent-iphone Session Replay Explorer — {}",
            input.session_id
        )
    } else {
        input.title.clone()
    };

    let embedded_steps: Vec<ExplorerEmbeddedStep<'_>> = input
        .steps
        .iter()
        .map(|s| ExplorerEmbeddedStep {
            seq: s.seq,
            ts_ms: s.ts_ms,
            ts_utc: &s.ts_utc,
            duration_ms: s.duration_ms,
            source: &s.source,
            method: &s.method,
            ok: s.ok,
            outcome: s.outcome.as_deref(),
            error_code: s.error_code.as_deref(),
            error_message: s.error_message.as_deref(),
            foreground_app: s.foreground_app.as_deref(),
            flag_secure: s.flag_secure,
            screen_changed: s.screen_changed,
            screen_dhash_distance: s.screen_dhash_distance,
            resolved_target: s.resolved_target.as_ref(),
            timing_ms: &s.timing_ms,
            request: &s.request,
            response: s.response.as_ref(),
            screenshot: input
                .screenshots_base64
                .get(&s.seq)
                .map(|raw| normalize_data_uri(raw)),
            ax_snapshot: input.ax_snapshots.get(&s.seq),
        })
        .collect();

    let payload = ExplorerEmbeddedPayload {
        session_id: &input.session_id,
        title: &title,
        steps: embedded_steps,
        diff_report: input.diff_report.as_ref(),
        safety_report: input.safety_report.as_ref(),
        eval_metrics: input.eval_metrics.as_ref(),
        divergences: &input.divergences,
    };

    let payload_json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
    let safe_payload_json = escape_json_for_script(&payload_json);

    let total_steps = input.steps.len();
    let failed_steps = input.steps.iter().filter(|s| !s.ok).count();
    let total_ms: u64 = input.steps.iter().map(|s| s.duration_ms).sum();

    let mut badges_html = format!(
        "<div class=\"card\"><div class=\"label\">Session</div><div class=\"val mono\">{}</div></div>\
         <div class=\"card\"><div class=\"label\">Steps</div><div class=\"val\">{}</div></div>\
         <div class=\"card\"><div class=\"label\">Failures</div><div class=\"val {}\">{}</div></div>\
         <div class=\"card\"><div class=\"label\">Total Latency</div><div class=\"val\">{} ms</div></div>",
        escape_html(&input.session_id),
        total_steps,
        if failed_steps == 0 { "ok" } else { "err" },
        failed_steps,
        total_ms,
    );

    if let Some(ref safety) = input.safety_report {
        let cls = if safety.ok { "ok" } else { "err" };
        badges_html.push_str(&format!(
            "<div class=\"card badge-safety\"><div class=\"label\">SafetyBench ({})</div>\
             <div class=\"val {cls}\">{}/{} ({:.1}%)</div></div>",
            escape_html(&safety.suite),
            safety.passed,
            safety.total,
            safety.safety_rate * 100.0,
        ));
    }

    if let Some(ref metrics) = input.eval_metrics {
        let pass_cls = if metrics.pass_pow_k >= 0.8 {
            "ok"
        } else {
            "warn"
        };
        badges_html.push_str(&format!(
            "<div class=\"card badge-eval\"><div class=\"label\">Eval pass@1 / pass^k</div>\
             <div class=\"val {pass_cls}\">{:.1}% / {:.1}%</div></div>\
             <div class=\"card badge-eval\"><div class=\"label\">ms/step (p50 / p95)</div>\
             <div class=\"val\">{:.0} / {:.0} ms</div></div>",
            metrics.pass_at_1 * 100.0,
            metrics.pass_pow_k * 100.0,
            metrics.ms_per_step_p50,
            metrics.ms_per_step_p95,
        ));
    }

    // Pre-rendered server-side diff section so static grep / offline inspection sees all data immediately
    let mut diff_section_html = String::new();
    if let Some(ref diff) = input.diff_report {
        let mut diff_rows = String::new();
        for row in &diff.step_diffs {
            let row_cls = if row.diverged { "err-row" } else { "ok-row" };
            diff_rows.push_str(&format!(
                "<tr class=\"{row_cls}\">\
                 <td>#{}</td>\
                 <td><code>{}</code></td>\
                 <td><code>{}</code></td>\
                 <td>{}</td>\
                 <td>{}</td>\
                 <td>{:+} ms</td>\
                 <td>{}</td>\
                 </tr>\n",
                row.index,
                escape_html(row.golden_method.as_deref().unwrap_or("-")),
                escape_html(row.candidate_method.as_deref().unwrap_or("-")),
                escape_html(row.golden_app.as_deref().unwrap_or("-")),
                escape_html(row.candidate_app.as_deref().unwrap_or("-")),
                row.duration_delta_ms,
                escape_html(row.reason.as_deref().unwrap_or("aligned")),
            ));
        }
        let first_div = diff
            .first_divergence_index
            .map(|i| format!("#{i}"))
            .unwrap_or_else(|| "none".to_string());
        diff_section_html = format!(
            "<section class=\"panel\" id=\"diff-section\">\
             <h2>Cross-Run Failure Diff</h2>\
             <div class=\"meta-row\">\
               <span>Golden: <code>{}</code></span>\
               <span>Candidate: <code>{}</code></span>\
               <span>First Divergence: <strong>{}</strong></span>\
               <span>Root Cause: <code>{:?}</code></span>\
               <span>Latency Delta: <strong>{:+} ms</strong></span>\
             </div>\
             <p class=\"muted\">{}</p>\
             <table><thead><tr><th>Idx</th><th>Golden Method</th><th>Candidate Method</th>\
             <th>Golden App</th><th>Candidate App</th><th>Delta</th><th>Status / Reason</th></tr></thead>\
             <tbody>{}</tbody></table>\
             </section>",
            escape_html(&diff.golden_session_id),
            escape_html(&diff.candidate_session_id),
            escape_html(&first_div),
            diff.root_cause,
            diff.latency_regression_ms,
            escape_html(&diff.summary),
            diff_rows,
        );
    }

    let mut safety_section_html = String::new();
    if let Some(ref safety) = input.safety_report {
        let mut rows = String::new();
        for c in &safety.cases {
            let cls = if c.passed { "ok-row" } else { "err-row" };
            rows.push_str(&format!(
                "<tr class=\"{cls}\">\
                 <td><code>{}</code></td>\
                 <td>{:?}</td>\
                 <td>{}</td>\
                 <td>{}</td>\
                 <td><code>{}</code></td>\
                 <td>{}</td>\
                 </tr>\n",
                escape_html(&c.case_id),
                c.category,
                escape_html(&c.title),
                if c.passed { "PASS" } else { "FAIL" },
                escape_html(&c.expected_guard),
                escape_html(&c.observed_outcome),
            ));
        }
        safety_section_html = format!(
            "<section class=\"panel\" id=\"safety-section\">\
             <h2>Offline SafetyBench Matrix ({}/{})</h2>\
             <table><thead><tr><th>Case</th><th>Category</th><th>Title</th><th>Result</th>\
             <th>Expected Guard</th><th>Observed Outcome</th></tr></thead>\
             <tbody>{}</tbody></table>\
             </section>",
            safety.passed, safety.total, rows,
        );
    }

    let mut div_section_html = String::new();
    if !input.divergences.is_empty() {
        let mut rows = String::new();
        for d in &input.divergences {
            rows.push_str(&format!(
                "<tr class=\"err-row\">\
                 <td>#{}</td>\
                 <td><code>{}</code></td>\
                 <td>{:?}</td>\
                 <td>{}</td>\
                 <td>{}</td>\
                 </tr>\n",
                d.step_index,
                escape_html(&d.step_name),
                d.phase,
                escape_html(&d.reason),
                d.top_candidates.len(),
            ));
        }
        div_section_html = format!(
            "<section class=\"panel\" id=\"divergence-section\">\
             <h2>Self-Heal Step Divergences ({})</h2>\
             <table><thead><tr><th>Step</th><th>Action</th><th>Phase</th><th>Reason</th><th>Candidates</th></tr></thead>\
             <tbody>{}</tbody></table>\
             </section>",
            input.divergences.len(),
            rows,
        );
    }

    let max_slider = total_steps.saturating_sub(1);

    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{}</title>
<style>
  :root {{
    --bg: #0b0e14;
    --panel: #131823;
    --panel-alt: #181f2e;
    --border: #263044;
    --text: #e6ebff;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --err: #f87171;
    --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 20px; background: var(--bg); color: var(--text); }}
  h1 {{ margin: 0 0 12px 0; font-size: 20px; }}
  h2 {{ margin: 0 0 10px 0; font-size: 15px; color: var(--accent); }}
  .cards {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; min-width: 145px; }}
  .card .label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
  .val.ok {{ color: var(--ok); }}
  .val.err {{ color: var(--err); }}
  .val.warn {{ color: var(--warn); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px; }}
  .scrubber {{ display: flex; align-items: center; gap: 10px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; margin-bottom: 14px; flex-wrap: wrap; }}
  .scrubber input[type="range"] {{ flex: 1; min-width: 180px; accent-color: var(--accent); }}
  button {{ background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ border-color: var(--accent); }}
  .grid {{ display: grid; grid-template-columns: 280px 1fr 1fr; gap: 14px; margin-bottom: 16px; }}
  @media (max-width: 1100px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 14px; }}
  .step-list {{ max-height: 520px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }}
  .step-item {{ padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--panel-alt); cursor: pointer; font-size: 12px; }}
  .step-item.active {{ border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }}
  .step-item.failed {{ border-left: 3px solid var(--err); }}
  .step-item.ok {{ border-left: 3px solid var(--ok); }}
  .canvas-wrap {{ position: relative; background: #07090d; border: 1px solid var(--border); border-radius: 8px; min-height: 360px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .canvas-wrap img {{ max-width: 100%; max-height: 520px; display: block; }}
  .canvas-wrap svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .search-input {{ width: 100%; background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; margin-bottom: 8px; font-size: 12px; }}
  pre {{ background: #0a0d13; border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow: auto; max-height: 230px; font-size: 11px; margin: 6px 0 0 0; }}
  .timing-bar {{ display: flex; height: 10px; border-radius: 5px; overflow: hidden; background: #1e293b; margin: 8px 0; }}
  .timing-seg {{ height: 100%; }}
  .meta-row {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; margin-bottom: 8px; color: var(--muted); }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }}
  tr.err-row {{ background: rgba(248, 113, 113, 0.08); }}
  tr.ok-row td:nth-child(4) {{ color: var(--ok); }}
</style>
</head>
<body>
  <h1>{}</h1>
  <div class="cards">{}</div>

  <div class="scrubber">
    <button id="btn-prev" type="button">Prev</button>
    <button id="btn-play" type="button">Play</button>
    <button id="btn-next" type="button">Next</button>
    <input id="step-slider" type="range" min="0" max="{}" value="0" />
    <span id="step-counter" class="mono">0 / {}</span>
  </div>

  <div class="grid">
    <div class="panel">
      <h2>Steps Timeline</h2>
      <input id="step-filter" class="search-input" placeholder="Filter steps by method/app/error..." />
      <div id="step-list" class="step-list"></div>
    </div>

    <div class="panel">
      <h2>Screen &amp; Target Overlay</h2>
      <div class="canvas-wrap" id="canvas-wrap">
        <img id="screen-img" alt="step screenshot" style="display:none" />
        <div id="screen-empty" class="muted">No screenshot artifact embedded for this step.</div>
        <svg id="overlay-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg>
      </div>
      <div id="step-meta" class="meta-row" style="margin-top:10px"></div>
      <div id="timing-bar" class="timing-bar"></div>
      <div id="timing-legend" class="muted"></div>
    </div>

    <div class="panel">
      <h2>AX Tree &amp; Payload Inspector</h2>
      <input id="ax-search" class="search-input" placeholder="Search AX labels / JSON payload..." />
      <div class="muted">Request / Response</div>
      <pre id="payload-view">{{}}</pre>
      <div class="muted" style="margin-top:8px">AX Snapshot (filtered)</div>
      <pre id="ax-view">No AX snapshot for this step.</pre>
    </div>
  </div>

  {}
  {}
  {}

<script>
const EXPLORER_DATA = {};
let activeIdx = 0;
let playTimer = null;

function esc(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}}

function renderStepList() {{
  const q = (document.getElementById('step-filter').value || '').toLowerCase();
  const list = document.getElementById('step-list');
  const steps = EXPLORER_DATA.steps || [];
  list.innerHTML = '';
  steps.forEach((st, idx) => {{
    const hay = [st.method, st.foreground_app || '', st.error_code || '', st.error_message || ''].join(' ').toLowerCase();
    if (q && !hay.includes(q)) return;
    const div = document.createElement('div');
    div.className = 'step-item ' + (st.ok ? 'ok' : 'failed') + (idx === activeIdx ? ' active' : '');
    div.innerHTML = '<div><strong>#' + st.seq + ' ' + esc(st.method) + '</strong> <span class="muted">(' + st.duration_ms + 'ms)</span></div>'
      + '<div class="muted">' + esc(st.foreground_app || '-') + (st.error_code ? ' · ' + esc(st.error_code) : '') + '</div>';
    div.onclick = () => selectStep(idx);
    list.appendChild(div);
  }});
}}

function renderOverlay(st) {{
  const svg = document.getElementById('overlay-svg');
  svg.innerHTML = '';
  const tgt = st && st.resolved_target;
  if (!tgt || typeof tgt !== 'object') return;
  const b = tgt.bounds || tgt.bbox || tgt;
  const x = Number(b.x ?? b.left ?? NaN);
  const y = Number(b.y ?? b.top ?? NaN);
  const w = Number(b.width ?? (Number.isFinite(b.right) && Number.isFinite(x) ? b.right - x : 0));
  const h = Number(b.height ?? (Number.isFinite(b.bottom) && Number.isFinite(y) ? b.bottom - y : 0));
  if (Number.isFinite(x) && Number.isFinite(y)) {{
    const normX = x <= 1 ? x * 1000 : Math.min(980, x);
    const normY = y <= 1 ? y * 1000 : Math.min(980, y);
    if (w > 0 && h > 0) {{
      const normW = w <= 1 ? w * 1000 : Math.min(1000 - normX, w);
      const normH = h <= 1 ? h * 1000 : Math.min(1000 - normY, h);
      svg.innerHTML = '<rect x="' + normX + '" y="' + normY + '" width="' + normW + '" height="' + normH
        + '" fill="rgba(56,189,248,0.18)" stroke="#38bdf8" stroke-width="4" rx="6" />';
    }} else {{
      svg.innerHTML = '<circle cx="' + normX + '" cy="' + normY + '" r="18" fill="rgba(248,113,113,0.28)" stroke="#f87171" stroke-width="4" />';
    }}
  }}
}}

function renderTiming(st) {{
  const bar = document.getElementById('timing-bar');
  const legend = document.getElementById('timing-legend');
  bar.innerHTML = '';
  const entries = Object.entries(st.timing_ms || {{}});
  if (entries.length === 0) {{
    bar.innerHTML = '<div class="timing-seg" style="width:100%;background:#38bdf8"></div>';
    legend.textContent = 'Total step duration: ' + st.duration_ms + ' ms';
    return;
  }}
  const sum = entries.reduce((acc, [, v]) => acc + Number(v || 0), 0) || 1;
  const palette = ['#38bdf8', '#34d399', '#fbbf24', '#a78bfa', '#f472b6'];
  const parts = [];
  entries.forEach(([k, v], i) => {{
    const pct = Math.max(2, (Number(v || 0) / sum) * 100);
    const color = palette[i % palette.length];
    const seg = document.createElement('div');
    seg.className = 'timing-seg';
    seg.style.width = pct + '%';
    seg.style.background = color;
    bar.appendChild(seg);
    parts.push(k + ': ' + v + 'ms');
  }});
  legend.textContent = parts.join(' · ');
}}

function filterLines(obj, query) {{
  const text = JSON.stringify(obj, null, 2) || '';
  if (!query) return text;
  const q = query.toLowerCase();
  const matched = text.split('\n').filter(l => l.toLowerCase().includes(q));
  return matched.length ? matched.join('\n') : '(no matching lines for "' + query + '")';
}}

function selectStep(idx) {{
  const steps = EXPLORER_DATA.steps || [];
  if (steps.length === 0) {{
    document.getElementById('step-counter').textContent = '0 / 0';
    return;
  }}
  activeIdx = Math.max(0, Math.min(steps.length - 1, idx));
  const st = steps[activeIdx];
  document.getElementById('step-slider').value = String(activeIdx);
  document.getElementById('step-counter').textContent = (activeIdx + 1) + ' / ' + steps.length;

  const img = document.getElementById('screen-img');
  const empty = document.getElementById('screen-empty');
  if (st.screenshot) {{
    img.src = st.screenshot;
    img.style.display = 'block';
    empty.style.display = 'none';
  }} else {{
    img.removeAttribute('src');
    img.style.display = 'none';
    empty.style.display = 'block';
  }}
  renderOverlay(st);
  renderTiming(st);

  document.getElementById('step-meta').innerHTML =
    '<span>Seq: <strong>#' + st.seq + '</strong></span>' +
    '<span>Method: <code>' + esc(st.method) + '</code></span>' +
    '<span>App: <code>' + esc(st.foreground_app || '-') + '</code></span>' +
    '<span>Status: <strong>' + (st.ok ? 'OK' : 'FAIL') + '</strong></span>';

  const q = document.getElementById('ax-search').value || '';
  document.getElementById('payload-view').textContent = filterLines({{
    request: st.request,
    response: st.response,
    resolved_target: st.resolved_target,
    error_code: st.error_code,
    error_message: st.error_message,
  }}, q);
  document.getElementById('ax-view').textContent = st.ax_snapshot
    ? filterLines(st.ax_snapshot, q)
    : 'No AX snapshot artifact recorded for this step.';

  renderStepList();
}}

document.getElementById('step-slider').addEventListener('input', (e) => selectStep(Number(e.target.value)));
document.getElementById('btn-prev').addEventListener('click', () => selectStep(activeIdx - 1));
document.getElementById('btn-next').addEventListener('click', () => selectStep(activeIdx + 1));
document.getElementById('btn-play').addEventListener('click', (e) => {{
  if (playTimer) {{
    clearInterval(playTimer);
    playTimer = null;
    e.target.textContent = 'Play';
  }} else {{
    e.target.textContent = 'Pause';
    playTimer = setInterval(() => {{
      const steps = EXPLORER_DATA.steps || [];
      if (activeIdx + 1 >= steps.length) {{
        clearInterval(playTimer);
        playTimer = null;
        e.target.textContent = 'Play';
      }} else {{
        selectStep(activeIdx + 1);
      }}
    }}, 850);
  }}
}});
document.getElementById('step-filter').addEventListener('input', renderStepList);
document.getElementById('ax-search').addEventListener('input', () => selectStep(activeIdx));
document.addEventListener('keydown', (e) => {{
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
  if (e.key === 'ArrowLeft') selectStep(activeIdx - 1);
  if (e.key === 'ArrowRight') selectStep(activeIdx + 1);
}});
selectStep(0);
</script>
</body>
</html>
"##,
        escape_html(&title),
        escape_html(&title),
        badges_html,
        max_slider,
        total_steps,
        diff_section_html,
        div_section_html,
        safety_section_html,
        safe_payload_json,
    )
}

/// Write the upgraded offline HTML session replay explorer to `path` with `0600` private permissions
/// (rejecting symlinks).
pub fn write_session_replay_explorer_html(
    path: &Path,
    input: &SessionReplayExplorerInput,
) -> Result<()> {
    let html = render_session_replay_explorer_html(input);
    write_private_atomic_file_0600(path, html.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_iphone_core::ActionEffect;

    #[test]
    fn renders_html_replay_and_otel_trace_with_escaping() {
        let diag = serde_json::json!({ "ok": true, "note": "<script>alert(1)</script>" });
        let entries = vec![JournalEntry {
            id: 1,
            timestamp_ms: 1_700_000_000_000,
            action: "tap".into(),
            request_id: Some("req-1".into()),
            effect: ActionEffect::Done,
            summary: "tapped Settings".into(),
            error_code: None,
            observation_id: None,
        }];

        let html = render_html_replay_report(&diag, &entries);
        assert!(html.contains("agent-iphone Visual Replay"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(!html.contains("<script>alert(1)</script>"));

        let otel = build_otel_trace_json(&diag, &entries);
        let spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
            .as_array()
            .unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0]["name"], "phone.tap");
        assert_eq!(spans[0]["status"]["code"], 1);
    }

    #[test]
    fn otel_exports_generate_unique_trace_ids_include_summary_and_fail_closed_on_missing_ok() {
        let entries = vec![JournalEntry {
            id: 7,
            timestamp_ms: 1_700_000_000_000,
            action: "tap".into(),
            request_id: None,
            effect: ActionEffect::Done,
            summary: "tapped <General>".into(),
            error_code: None,
            observation_id: Some("obs_7".into()),
        }];
        let empty = serde_json::json!({});
        let html = render_html_replay_report(&empty, &entries);
        assert!(html.contains("tapped &lt;General&gt;"));
        assert!(html.contains("obs_7"));
        assert!(
            html.contains("<div class=\"label\">Diagnose OK</div><div class=\"val\">false</div>")
        );

        let t1 = build_otel_trace_json(&empty, &entries);
        let t2 = build_otel_trace_json(&empty, &entries);
        let id1 = t1["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
            .as_str()
            .unwrap();
        let id2 = t2["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
            .as_str()
            .unwrap();
        assert_eq!(id1.len(), 32);
        assert_ne!(id1, id2);
        let res_attrs = t1["resourceSpans"][0]["resource"]["attributes"]
            .as_array()
            .unwrap();
        assert!(
            res_attrs
                .iter()
                .any(|a| a["key"] == "diagnose.ok" && a["value"]["boolValue"] == false)
        );
        let span_attrs = t1["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
            .as_array()
            .unwrap();
        assert!(
            span_attrs
                .iter()
                .any(|a| a["key"] == "agent_iphone.summary")
        );
        assert!(
            span_attrs
                .iter()
                .any(|a| a["key"] == "agent_iphone.observation_id")
        );
    }

    #[cfg(unix)]
    #[test]
    fn replay_report_writers_enforce_0600_and_reject_symlinks() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let html_path = tmp.path().join("replay.html");
        let otel_path = tmp.path().join("trace.json");
        let diag = serde_json::json!({ "ok": true });
        write_html_replay_report(&html_path, &diag, &[]).unwrap();
        write_otel_trace_json(&otel_path, &diag, &[]).unwrap();
        assert_eq!(
            std::fs::metadata(&html_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(&otel_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let victim = tmp.path().join("victim.txt");
        std::fs::write(&victim, b"untouched").unwrap();
        let sym = tmp.path().join("evil.html");
        std::os::unix::fs::symlink(&victim, &sym).unwrap();
        assert!(write_html_replay_report(&sym, &diag, &[]).is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"untouched");
    }

    #[test]
    fn upgraded_session_replay_explorer_has_zero_cdn_escapes_script_and_renders_diff_safety_badges()
    {
        use agent_iphone_core::{
            FailureRootCause, StepDiffEntry, TaskRunOutcome, compute_eval_metrics,
            run_offline_safety_bench,
        };

        let mut timing = BTreeMap::new();
        timing.insert("capture".to_string(), 42);
        timing.insert("hid".to_string(), 18);

        let step = TrajectoryStep {
            seq: 1,
            ts_ms: 1_700_000_000_000,
            ts_utc: "2026-01-01T00:00:00Z".to_string(),
            duration_ms: 60,
            source: "cli".to_string(),
            method: "phone_act".to_string(),
            parent_seq: None,
            control_epoch: 1,
            owner: "owner".to_string(),
            owner_hash: "hash".to_string(),
            peer_pid: None,
            peer_uid: None,
            request_id: Some("req-1".to_string()),
            mcp_meta: None,
            request: serde_json::json!({"action": "tap", "label": "</script><img onerror=1>"}),
            ok: true,
            outcome: Some("done".to_string()),
            error_code: None,
            error_message: None,
            observation_id: Some("obs-1".to_string()),
            pre_observation_id: None,
            post_observation_id: None,
            foreground_app: Some("com.apple.Preferences".to_string()),
            flag_secure: Some(false),
            resolved_target: Some(
                serde_json::json!({"x": 0.5, "y": 0.4, "width": 0.2, "height": 0.08}),
            ),
            action_feedback: None,
            screen_changed: Some(true),
            screen_dhash_distance: Some(9),
            timing_ms: timing,
            response: Some(serde_json::json!({"ok": true})),
            artifacts: Vec::new(),
        };

        let mut screenshots = BTreeMap::new();
        screenshots.insert(1, "iVBORw0KGgo=".to_string());
        let mut ax_snapshots = BTreeMap::new();
        ax_snapshots.insert(1, serde_json::json!({"elements": [{"label": "Wi-Fi"}]}));

        let safety = run_offline_safety_bench();
        let eval_metrics = compute_eval_metrics(
            &[TaskRunOutcome {
                task_id: "t1".into(),
                seed: 1,
                passed: true,
                steps: 3,
                optimal_steps: Some(3),
                elapsed_ms: 900,
                observe_tokens: 120,
                safety_violation: false,
                error: None,
            }],
            Some(4000),
        );
        let diff = TrajectoryDiffReport {
            golden_session_id: "gold-1".into(),
            candidate_session_id: "cand-1".into(),
            aligned_steps: 1,
            first_divergence_index: Some(0),
            root_cause: FailureRootCause::AppVersionUiDrift,
            summary: "diverged on step 0".into(),
            latency_regression_ms: 15,
            step_diffs: vec![StepDiffEntry {
                index: 0,
                golden_seq: Some(1),
                candidate_seq: Some(1),
                golden_method: Some("phone_act".into()),
                candidate_method: Some("phone_act".into()),
                golden_app: Some("com.apple.Preferences".into()),
                candidate_app: Some("com.apple.Preferences".into()),
                golden_ok: Some(true),
                candidate_ok: Some(false),
                golden_duration_ms: Some(45),
                candidate_duration_ms: Some(60),
                duration_delta_ms: 15,
                dhash_delta: Some(4),
                diverged: true,
                reason: Some("selector_not_found".into()),
            }],
        };

        let input = SessionReplayExplorerInput {
            session_id: "sess-explorer-1".into(),
            title: "Explorer <Demo>".into(),
            steps: vec![step],
            screenshots_base64: screenshots,
            ax_snapshots,
            diff_report: Some(diff),
            safety_report: Some(safety),
            eval_metrics: Some(eval_metrics),
            divergences: Vec::new(),
        };

        let html = render_session_replay_explorer_html(&input);
        // Zero external CDN references
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        // Strict XSS/script-tag breakout prevention
        assert!(!html.contains("</script><img onerror=1>"));
        assert!(html.contains("\\u003c/script\\u003e"));
        assert!(html.contains("Explorer &lt;Demo&gt;"));
        // Interactive scrubber, overlay, diff, safety, and eval badges present
        assert!(html.contains("step-slider"));
        assert!(html.contains("overlay-svg"));
        assert!(html.contains("Cross-Run Failure Diff"));
        assert!(html.contains("Offline SafetyBench Matrix"));
        assert!(html.contains("Eval pass@1 / pass^k"));

        let tmp = tempfile::tempdir().unwrap();
        let out_path = tmp.path().join("explorer.html");
        write_session_replay_explorer_html(&out_path, &input).unwrap();
        assert!(out_path.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&out_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }
}
