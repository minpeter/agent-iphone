//! CoreDevice diagnostics & iOS crash report listing/fetching (`CrashReports` via AFC,
//! CoreDevice `SystemCrashLogs`, and `com.apple.mobile.diagnostics_relay`).

use idevice::IdeviceService;
use idevice::services::afc::{AfcClient, opcode::AfcFopenMode};
use idevice::services::diagnostics_relay::DiagnosticsRelayClient;
use idevice::usbmuxd::Connection as UsbmuxConnection;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ProtocolError, ProtocolResult};
use crate::types::plist_to_json;

/// Default AFC directory containing iOS crash reports (`.ips`, `.crash`, `.synced`).
pub const AFC_CRASH_REPORTS_DIR: &str = "/CrashReports";
/// Canonical lockdown service name for `diagnostics_relay`.
pub const DIAGNOSTICS_RELAY_SERVICE: &str = "com.apple.mobile.diagnostics_relay";

/// Filter options for listing crash reports.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashFilter {
    /// Optional substring filter matching the process or filename (case-insensitive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process: Option<String>,
    /// Maximum number of crash report entries to return.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// Whether to include files inside `Retired/` subdirectories.
    #[serde(default)]
    pub include_retired: bool,
}

/// Metadata for a single iOS crash report file on the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashReportEntry {
    pub name: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_name: Option<String>,
    pub is_ips: bool,
}

/// Structured summary extracted from an `.ips` (JSON header + body) or legacy `.crash` report.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashReportSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bug_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

/// Full crash report content alongside its parsed [`CrashReportSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashReportContent {
    pub entry: CrashReportEntry,
    pub summary: CrashReportSummary,
    pub raw_text: String,
}

/// Infer the crashing process name from a standard iOS crash filename
/// (e.g. `MyApp-2026-04-01-120000.ips` -> `MyApp`).
pub fn infer_process_name(filename: &str) -> Option<String> {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    let stem = base
        .strip_suffix(".ips.synced")
        .or_else(|| base.strip_suffix(".ips"))
        .or_else(|| base.strip_suffix(".crash"))
        .or_else(|| base.strip_suffix(".synced"))
        .unwrap_or(base);
    if stem.is_empty() {
        return None;
    }
    // Split before `-YYYY-MM-DD` if present.
    let bytes = stem.as_bytes();
    for idx in 0..bytes.len().saturating_sub(10) {
        if bytes[idx] == b'-'
            && bytes[idx + 1..idx + 5].iter().all(u8::is_ascii_digit)
            && bytes[idx + 5] == b'-'
            && bytes[idx + 6..idx + 8].iter().all(u8::is_ascii_digit)
        {
            let prefix = &stem[..idx];
            if !prefix.is_empty() {
                return Some(prefix.to_owned());
            }
        }
    }
    Some(stem.to_owned())
}

/// True when `filename` looks like an iOS crash/panic report (`.ips`, `.crash`, `.ips.synced`).
pub fn is_crash_report_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.ends_with(".ips")
        || lower.ends_with(".ips.synced")
        || lower.ends_with(".crash")
        || lower.ends_with(".panic")
}

/// Parse a structured [`CrashReportSummary`] from an `.ips` (two-JSON-document) or legacy `.crash` report.
pub fn parse_crash_summary(filename: &str, raw_text: &str) -> CrashReportSummary {
    let mut summary = CrashReportSummary {
        app_name: infer_process_name(filename),
        ..CrashReportSummary::default()
    };

    let trimmed = raw_text.trim();
    if trimmed.starts_with('{') {
        let mut lines = trimmed.lines();
        if let Some(header_line) = lines.next() {
            if let Ok(header) = serde_json::from_str::<Value>(header_line) {
                if let Some(app) = header.get("app_name").and_then(Value::as_str) {
                    summary.app_name = Some(app.to_owned());
                }
                if let Some(bid) = header.get("bundleID").and_then(Value::as_str) {
                    summary.bundle_id = Some(bid.to_owned());
                }
                if let Some(os) = header.get("os_version").and_then(Value::as_str) {
                    summary.os_version = Some(os.to_owned());
                }
                if let Some(bug) = header.get("bug_type").and_then(Value::as_str) {
                    summary.bug_type = Some(bug.to_owned());
                }
                if let Some(ts) = header.get("timestamp").and_then(Value::as_str) {
                    summary.timestamp = Some(ts.to_owned());
                }
            }
        }
        let body_str: String = lines.collect::<Vec<_>>().join("\n");
        if let Ok(body) = serde_json::from_str::<Value>(body_str.trim()) {
            if let Some(exc) = body
                .get("exception")
                .and_then(|e| e.get("type"))
                .and_then(Value::as_str)
            {
                summary.exception_type = Some(exc.to_owned());
            }
            if let Some(term) = body
                .get("termination")
                .and_then(|t| t.get("indicator").or_else(|| t.get("reason")))
                .and_then(Value::as_str)
            {
                summary.termination_reason = Some(term.to_owned());
            }
            if summary.app_name.is_none() {
                summary.app_name = body
                    .get("procName")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
            }
        }
        return summary;
    }

    // Legacy text `.crash` header parsing.
    for line in trimmed.lines().take(40) {
        if let Some(rest) = line.strip_prefix("Process:") {
            let proc_name = rest.trim().split('[').next().unwrap_or("").trim();
            if !proc_name.is_empty() {
                summary.app_name = Some(proc_name.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("Identifier:") {
            let id = rest.trim();
            if !id.is_empty() {
                summary.bundle_id = Some(id.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("OS Version:") {
            let os = rest.trim();
            if !os.is_empty() {
                summary.os_version = Some(os.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("Exception Type:") {
            let exc = rest.trim();
            if !exc.is_empty() {
                summary.exception_type = Some(exc.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("Termination Reason:") {
            let term = rest.trim();
            if !term.is_empty() {
                summary.termination_reason = Some(term.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("Date/Time:") {
            let ts = rest.trim();
            if !ts.is_empty() {
                summary.timestamp = Some(ts.to_owned());
            }
        }
    }

    summary
}

/// Filter and sort a list of [`CrashReportEntry`] values according to `filter`.
pub fn filter_crash_entries(
    mut entries: Vec<CrashReportEntry>,
    filter: &CrashFilter,
) -> Vec<CrashReportEntry> {
    if !filter.include_retired {
        entries.retain(|e| !e.path.contains("/Retired/"));
    }
    if let Some(proc_filter) = filter
        .process
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let needle = proc_filter.to_ascii_lowercase();
        entries.retain(|e| {
            e.name.to_ascii_lowercase().contains(&needle)
                || e.process_name
                    .as_deref()
                    .is_some_and(|p| p.to_ascii_lowercase().contains(&needle))
        });
    }
    entries.sort_by(|a, b| b.name.cmp(&a.name));
    if let Some(limit) = filter.limit {
        entries.truncate(limit);
    }
    entries
}

/// List crash reports from an active AFC connection (`CrashReports` root).
///
/// Filters, sorts newest-first, and truncates to `filter.limit` *before* calling
/// `afc.get_file_info` so directories with hundreds of crash logs do not incur
/// N+1 AFC stat roundtrips.
pub async fn list_crash_reports_afc(
    afc: &mut AfcClient,
    base_dir: Option<&str>,
    filter: &CrashFilter,
) -> ProtocolResult<Vec<CrashReportEntry>> {
    let dir = base_dir.unwrap_or(AFC_CRASH_REPORTS_DIR);
    let mut dirs_to_scan = vec![dir.to_owned()];
    if filter.include_retired {
        dirs_to_scan.push(format!("{}/Retired", dir.trim_end_matches('/')));
    }

    let mut entries = Vec::new();
    for scan_dir in dirs_to_scan {
        let Ok(names) = afc.list_dir(&scan_dir).await else {
            continue;
        };
        entries.extend(build_crash_candidates(&scan_dir, names));
    }

    let mut entries = filter_crash_entries(entries, filter);
    for entry in &mut entries {
        entry.size_bytes = afc
            .get_file_info(&entry.path)
            .await
            .ok()
            .map(|info| info.size as u64);
    }

    Ok(entries)
}

/// Build un-statted [`CrashReportEntry`] candidates from a single AFC directory listing.
fn build_crash_candidates(
    scan_dir: &str,
    names: impl IntoIterator<Item = String>,
) -> Vec<CrashReportEntry> {
    let base = scan_dir.trim_end_matches('/');
    let mut out = Vec::new();
    for name in names {
        if name == "." || name == ".." || !is_crash_report_filename(&name) {
            continue;
        }
        let full_path = format!("{base}/{name}");
        out.push(CrashReportEntry {
            is_ips: name.to_ascii_lowercase().contains(".ips"),
            process_name: infer_process_name(&name),
            name,
            path: full_path,
            size_bytes: None,
            modified_at: None,
        });
    }
    out
}

/// Connect to a USB-attached iOS device via AFC (`com.apple.afc`), list matching crash
/// reports (filtering/limiting before statting), and fetch up to `max_summary_reads`
/// full report summaries. Returns `(device_udid, reports)`.
pub async fn fetch_usb_crash_reports_afc(
    udid_filter: Option<&str>,
    filter: &CrashFilter,
    max_summary_reads: usize,
) -> ProtocolResult<(String, Vec<CrashReportContent>)> {
    let mut mux = crate::muxd::connection().await?;
    let devs = mux.get_devices().await?;
    let dev = devs
        .into_iter()
        .find(|d| {
            d.connection_type == UsbmuxConnection::Usb
                && udid_filter.is_none_or(|want| d.udid.eq_ignore_ascii_case(want))
        })
        .ok_or_else(|| {
            ProtocolError::DeviceNotFound(
                udid_filter
                    .map(|u| format!("no USB device matching UDID {u}"))
                    .unwrap_or_else(|| "no USB iOS device connected".to_owned()),
            )
        })?;
    let udid = dev.udid.clone();
    let provider = dev.to_provider(crate::muxd::addr().await, "agent-iphone-crashes");
    let mut afc = AfcClient::connect(&provider).await?;
    let entries = list_crash_reports_afc(&mut afc, None, filter).await?;
    let mut reports = Vec::new();
    for entry in entries.into_iter().take(max_summary_reads) {
        if let Ok(content) = read_crash_report_afc(&mut afc, &entry.path).await {
            reports.push(content);
        }
    }
    Ok((udid, reports))
}

/// Read and summarize a single crash report file from an active AFC connection.
pub async fn read_crash_report_afc(
    afc: &mut AfcClient,
    path: &str,
) -> ProtocolResult<CrashReportContent> {
    let mut fd = afc.open(path, AfcFopenMode::RdOnly).await?;
    let bytes = fd.read_entire().await?;
    let _ = fd.close().await;
    let raw_text = String::from_utf8_lossy(&bytes).into_owned();
    let name = path.rsplit('/').next().unwrap_or(path).to_owned();
    let summary = parse_crash_summary(&name, &raw_text);
    let entry = CrashReportEntry {
        is_ips: name.to_ascii_lowercase().contains(".ips"),
        process_name: summary
            .app_name
            .clone()
            .or_else(|| infer_process_name(&name)),
        name,
        path: path.to_owned(),
        size_bytes: Some(bytes.len() as u64),
        modified_at: summary.timestamp.clone(),
    };
    Ok(CrashReportContent {
        entry,
        summary,
        raw_text,
    })
}

/// Query `IORegistry` diagnostics via `com.apple.mobile.diagnostics_relay`.
pub async fn fetch_diagnostics_ioregistry(
    client: &mut DiagnosticsRelayClient,
    current_plane: Option<&str>,
    entry_name: Option<&str>,
    entry_class: Option<&str>,
) -> ProtocolResult<Option<Value>> {
    let dict = client
        .ioregistry(current_plane, entry_name, entry_class)
        .await?;
    Ok(dict.map(|d| plist_to_json(&plist::Value::Dictionary(d))))
}

/// Query `MobileGestalt` diagnostic keys via `com.apple.mobile.diagnostics_relay`.
pub async fn fetch_diagnostics_mobilegestalt(
    client: &mut DiagnosticsRelayClient,
    keys: Option<Vec<String>>,
) -> ProtocolResult<Value> {
    let dict = client.mobilegestalt(keys).await?;
    Ok(dict
        .map(|d| plist_to_json(&plist::Value::Dictionary(d)))
        .unwrap_or(Value::Null))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ips_and_legacy_crash_summaries() {
        let ips = r#"{"app_name":"MyApp","bundleID":"com.example.myapp","os_version":"iPhone OS 27.3 (27D50)","bug_type":"309","timestamp":"2026-04-01 12:00:00.00 +0900"}
{"procName":"MyApp","exception":{"type":"EXC_BAD_ACCESS"},"termination":{"indicator":"Namespace SIGNAL, Code 11 Segmentation fault: 11"}}"#;

        let summary = parse_crash_summary("MyApp-2026-04-01-120000.ips", ips);
        assert_eq!(summary.app_name.as_deref(), Some("MyApp"));
        assert_eq!(summary.bundle_id.as_deref(), Some("com.example.myapp"));
        assert_eq!(summary.exception_type.as_deref(), Some("EXC_BAD_ACCESS"));
        assert_eq!(
            summary.termination_reason.as_deref(),
            Some("Namespace SIGNAL, Code 11 Segmentation fault: 11")
        );

        let legacy = "Process: SpringBoard [55]\nIdentifier: com.apple.springboard\nOS Version: iOS 27.3\nException Type: EXC_CRASH (SIGABRT)\n";
        let legacy_sum = parse_crash_summary("SpringBoard-2026-04-01-120000.crash", legacy);
        assert_eq!(legacy_sum.app_name.as_deref(), Some("SpringBoard"));
        assert_eq!(
            legacy_sum.bundle_id.as_deref(),
            Some("com.apple.springboard")
        );
        assert_eq!(
            legacy_sum.exception_type.as_deref(),
            Some("EXC_CRASH (SIGABRT)")
        );
    }

    #[test]
    fn filters_crash_entries_by_process_retired_and_limit() {
        let entries = vec![
            CrashReportEntry {
                name: "MyApp-2026-04-01-100000.ips".into(),
                path: "/CrashReports/MyApp-2026-04-01-100000.ips".into(),
                size_bytes: Some(1200),
                modified_at: None,
                process_name: Some("MyApp".into()),
                is_ips: true,
            },
            CrashReportEntry {
                name: "MyApp-2026-04-02-100000.ips".into(),
                path: "/CrashReports/MyApp-2026-04-02-100000.ips".into(),
                size_bytes: Some(1400),
                modified_at: None,
                process_name: Some("MyApp".into()),
                is_ips: true,
            },
            CrashReportEntry {
                name: "MyApp-2026-03-01-100000.ips".into(),
                path: "/CrashReports/Retired/MyApp-2026-03-01-100000.ips".into(),
                size_bytes: Some(900),
                modified_at: None,
                process_name: Some("MyApp".into()),
                is_ips: true,
            },
            CrashReportEntry {
                name: "OtherApp-2026-04-02-110000.ips".into(),
                path: "/CrashReports/OtherApp-2026-04-02-110000.ips".into(),
                size_bytes: Some(800),
                modified_at: None,
                process_name: Some("OtherApp".into()),
                is_ips: true,
            },
        ];

        let filtered = filter_crash_entries(
            entries,
            &CrashFilter {
                process: Some("myapp".into()),
                limit: Some(1),
                include_retired: false,
            },
        );
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "MyApp-2026-04-02-100000.ips");
    }

    #[test]
    fn builds_unstatted_candidates_and_filters_before_statting() {
        let mut raw_names = vec![".".to_owned(), "..".to_owned(), "README.txt".to_owned()];
        for idx in 0..50 {
            raw_names.push(format!("MyApp-2026-04-{idx:02}-100000.ips"));
            raw_names.push(format!("Other-2026-04-{idx:02}-100000.ips"));
        }
        let candidates = build_crash_candidates("/CrashReports/", raw_names);
        assert_eq!(candidates.len(), 100);
        assert!(candidates.iter().all(|c| c.size_bytes.is_none()));

        let filtered = filter_crash_entries(
            candidates,
            &CrashFilter {
                process: Some("MyApp".into()),
                limit: Some(5),
                include_retired: false,
            },
        );
        assert_eq!(filtered.len(), 5);
        assert_eq!(filtered[0].name, "MyApp-2026-04-49-100000.ips");
        assert_eq!(filtered[4].name, "MyApp-2026-04-45-100000.ips");
    }
}
