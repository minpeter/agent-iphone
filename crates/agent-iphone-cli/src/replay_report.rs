//! Interactive HTML Visual Replay Report (`diagnose --html`) & OTel JSON Trace Export (`--otel-out`).

use std::path::Path;

use agent_iphone_core::JournalEntry;
use anyhow::Result;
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
        r#"<!doctype html>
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
"#,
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
}
