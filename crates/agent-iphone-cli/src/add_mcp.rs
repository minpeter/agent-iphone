//! One-command MCP client registrar (`agent-iphone add-mcp`).
//!
//! Generates or merges `mcpServers.agent-iphone` entries for Claude Desktop,
//! Cursor, Codex, and Antigravity without clobbering existing MCP servers.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum McpClientTarget {
    Claude,
    Cursor,
    Codex,
    Antigravity,
}

impl McpClientTarget {
    pub fn parse_list(raw: &str) -> Result<Vec<Self>> {
        let lower = raw.trim().to_ascii_lowercase();
        if lower == "all" {
            return Ok(vec![
                Self::Claude,
                Self::Cursor,
                Self::Codex,
                Self::Antigravity,
            ]);
        }
        let mut out = Vec::new();
        for part in lower.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let target = match part {
                "claude" | "claude-desktop" | "claude-code" => Self::Claude,
                "cursor" => Self::Cursor,
                "codex" => Self::Codex,
                "antigravity" | "agy" => Self::Antigravity,
                other => bail!(
                    "Unsupported --client {other:?}; expected claude, cursor, codex, antigravity, or all"
                ),
            };
            if !out.contains(&target) {
                out.push(target);
            }
        }
        if out.is_empty() {
            bail!("--client must specify at least one client target");
        }
        Ok(out)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Cursor => "cursor",
            Self::Codex => "codex",
            Self::Antigravity => "antigravity",
        }
    }

    /// Standard MCP JSON configuration file path for this client under `home`.
    pub fn config_path(self, home: &Path) -> PathBuf {
        match self {
            Self::Claude => {
                #[cfg(target_os = "macos")]
                {
                    home.join("Library")
                        .join("Application Support")
                        .join("Claude")
                        .join("claude_desktop_config.json")
                }
                #[cfg(not(target_os = "macos"))]
                {
                    home.join(".config")
                        .join("Claude")
                        .join("claude_desktop_config.json")
                }
            }
            Self::Cursor => home.join(".cursor").join("mcp.json"),
            Self::Codex => home.join(".codex").join("mcp.json"),
            Self::Antigravity => home
                .join(".gemini")
                .join("antigravity")
                .join("mcp_config.json"),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct AddMcpOptions {
    pub clients: Vec<McpClientTarget>,
    pub http_url: Option<String>,
    pub compact: bool,
    pub allow_control: bool,
    pub dry_run: bool,
    pub home_override: Option<PathBuf>,
    pub binary_override: Option<String>,
    pub bearer_token: Option<String>,
}

fn validate_http_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| {
            anyhow::anyhow!("Invalid --http URL {raw:?}: must start with http:// or https://")
        })?;
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("Invalid --http URL {raw:?}: must not contain whitespace or control characters");
    }
    let host_part = rest.split('/').next().unwrap_or("");
    if host_part.is_empty() || host_part.starts_with(':') {
        bail!("Invalid --http URL {raw:?}: missing host");
    }
    if trimmed.ends_with("/mcp") {
        Ok(trimmed.to_string())
    } else {
        Ok(format!("{}/mcp", trimmed.trim_end_matches('/')))
    }
}

fn resolve_mcp_binary_command(override_cmd: Option<&str>) -> String {
    if let Some(custom) = override_cmd.map(str::trim).filter(|s| !s.is_empty()) {
        return custom.to_string();
    }
    let bin_name = if cfg!(windows) {
        "agent-iphone-mcp.exe"
    } else {
        "agent-iphone-mcp"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let sibling = parent.join(bin_name);
        if sibling.is_file() {
            return sibling.display().to_string();
        }
    }
    "agent-iphone-mcp".to_string()
}

/// Build the `mcpServers.agent-iphone` JSON entry for stdio or Streamable HTTP mode,
/// validating `--http` URLs and stdio-only flag combinations.
pub fn build_mcp_server_entry_checked(opts: &AddMcpOptions) -> Result<Value> {
    if let Some(ref url) = opts.http_url {
        let endpoint = validate_http_url(url)?;
        let mut obj = Map::new();
        obj.insert("type".into(), Value::String("http".into()));
        obj.insert("url".into(), Value::String(endpoint));
        if let Some(tok) = opts
            .bearer_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            obj.insert(
                "headers".into(),
                serde_json::json!({ "Authorization": format!("Bearer {tok}") }),
            );
        }
        return Ok(Value::Object(obj));
    }

    let mut args: Vec<String> = Vec::new();
    if opts.allow_control {
        args.push("--allow-control".into());
    }
    if opts.compact {
        args.push("--profile".into());
        args.push("compact".into());
    }
    Ok(serde_json::json!({
        "command": resolve_mcp_binary_command(opts.binary_override.as_deref()),
        "args": args,
    }))
}

/// Merge `entry` into `path` under `mcpServers["agent-iphone"]` without removing other servers.
pub fn upsert_mcp_config_file(path: &Path, entry: &Value, dry_run: bool) -> Result<Value> {
    let mut root: Map<String, Value> = if path.exists() {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed reading {}", path.display()))?;
        if raw.trim().is_empty() {
            Map::new()
        } else {
            serde_json::from_str(&raw)
                .with_context(|| format!("Invalid JSON in {}", path.display()))?
        }
    } else {
        Map::new()
    };

    let servers = root
        .entry("mcpServers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !servers.is_object() {
        bail!(
            "Existing `mcpServers` in {} is not a JSON object; refusing to overwrite",
            path.display()
        );
    }
    if let Some(obj) = servers.as_object_mut() {
        obj.insert("agent-iphone".to_string(), entry.clone());
    }

    let updated = Value::Object(root);
    if !dry_run {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed creating {}", parent.display()))?;
        }
        let pretty = serde_json::to_string_pretty(&updated)?;
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("mcp.json");
        let tmp_name = format!(
            ".{file_name}.tmp.{}.{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let tmp_path = path.with_file_name(tmp_name);
        std::fs::write(&tmp_path, format!("{pretty}\n"))
            .with_context(|| format!("Failed writing temp config {}", tmp_path.display()))?;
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
            return Err(err).with_context(|| format!("Failed renaming into {}", path.display()));
        }
    }
    Ok(updated)
}

#[derive(Debug, Clone, Serialize)]
struct RegisteredClientReport {
    client: String,
    config_path: String,
    written: bool,
    entry: Value,
}

/// Execute `agent-iphone add-mcp` across all selected client targets.
pub fn run_add_mcp(opts: &AddMcpOptions) -> Result<Value> {
    let home = match opts.home_override {
        Some(ref h) => h.clone(),
        None => dirs::home_dir().context("Could not determine home directory")?,
    };
    let entry = build_mcp_server_entry_checked(opts)?;
    let mut warnings: Vec<String> = Vec::new();
    if opts.http_url.is_some() && (opts.allow_control || opts.compact) {
        warnings.push(
            "In --http mode, --allow-control and --compact are configured on the HTTP MCP server process rather than the client config entry."
                .to_string(),
        );
    }
    let mut results = Vec::new();
    for client in &opts.clients {
        let path = client.config_path(&home);
        let _ = upsert_mcp_config_file(&path, &entry, opts.dry_run)?;
        results.push(RegisteredClientReport {
            client: client.as_str().to_string(),
            config_path: path.display().to_string(),
            written: !opts.dry_run,
            entry: entry.clone(),
        });
    }
    let mut out = serde_json::json!({
        "ok": true,
        "dry_run": opts.dry_run,
        "compact": opts.compact,
        "transport": if opts.http_url.is_some() { "http" } else { "stdio" },
        "registered": results,
    });
    if !warnings.is_empty()
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert("warnings".into(), serde_json::json!(warnings));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_and_all_client_targets() {
        let all = McpClientTarget::parse_list("all").unwrap();
        assert_eq!(all.len(), 4);
        let one = McpClientTarget::parse_list("cursor,antigravity").unwrap();
        assert_eq!(
            one,
            vec![McpClientTarget::Cursor, McpClientTarget::Antigravity]
        );
        assert!(McpClientTarget::parse_list("unknown-client").is_err());
    }

    #[test]
    fn merges_mcp_config_preserving_existing_servers_and_supports_dry_run() {
        let tmp = tempfile::tempdir().unwrap();
        let cursor_path = McpClientTarget::Cursor.config_path(tmp.path());
        std::fs::create_dir_all(cursor_path.parent().unwrap()).unwrap();
        std::fs::write(
            &cursor_path,
            r#"{"mcpServers":{"existing":{"command":"foo"}}}"#,
        )
        .unwrap();

        let dry_opts = AddMcpOptions {
            clients: vec![McpClientTarget::Cursor],
            http_url: None,
            compact: true,
            allow_control: true,
            dry_run: true,
            home_override: Some(tmp.path().to_path_buf()),
            binary_override: Some("agent-iphone-mcp".into()),
            bearer_token: None,
        };
        let dry_res = run_add_mcp(&dry_opts).unwrap();
        assert_eq!(dry_res["dry_run"], true);
        let unchanged = std::fs::read_to_string(&cursor_path).unwrap();
        assert!(!unchanged.contains("agent-iphone"));

        let write_opts = AddMcpOptions {
            dry_run: false,
            ..dry_opts
        };
        let write_res = run_add_mcp(&write_opts).unwrap();
        assert_eq!(write_res["ok"], true);
        let updated: Value =
            serde_json::from_str(&std::fs::read_to_string(&cursor_path).unwrap()).unwrap();
        assert_eq!(updated["mcpServers"]["existing"]["command"], "foo");
        assert_eq!(
            updated["mcpServers"]["agent-iphone"]["command"],
            "agent-iphone-mcp"
        );
        assert_eq!(
            updated["mcpServers"]["agent-iphone"]["args"],
            serde_json::json!(["--allow-control", "--profile", "compact"])
        );
    }

    #[test]
    fn builds_http_entry_with_mcp_suffix() {
        let opts = AddMcpOptions {
            clients: vec![McpClientTarget::Claude],
            http_url: Some("http://127.0.0.1:8787".into()),
            compact: false,
            allow_control: false,
            dry_run: true,
            home_override: None,
            binary_override: None,
            bearer_token: Some("tok-123".into()),
        };
        let entry = build_mcp_server_entry_checked(&opts).unwrap();
        assert_eq!(entry["type"], "http");
        assert_eq!(entry["url"], "http://127.0.0.1:8787/mcp");
        assert_eq!(entry["headers"]["Authorization"], "Bearer tok-123");
    }

    #[test]
    fn rejects_malformed_http_urls_and_non_object_mcp_servers() {
        for bad in [
            "",
            "   ",
            "not-a-url",
            "http://",
            "http://:8787",
            "http://127.0.0.1:8787 bad",
        ] {
            let opts = AddMcpOptions {
                clients: vec![McpClientTarget::Claude],
                http_url: Some(bad.into()),
                ..Default::default()
            };
            assert!(
                build_mcp_server_entry_checked(&opts).is_err(),
                "expected error for malformed URL {bad:?}"
            );
        }

        let tmp = tempfile::tempdir().unwrap();
        let bad_cfg = tmp.path().join("mcp.json");
        std::fs::write(&bad_cfg, r#"{"mcpServers": ["not-an-object"]}"#).unwrap();
        let entry = serde_json::json!({"command": "agent-iphone-mcp", "args": []});
        assert!(upsert_mcp_config_file(&bad_cfg, &entry, false).is_err());
        let preserved = std::fs::read_to_string(&bad_cfg).unwrap();
        assert!(preserved.contains("not-an-object"));
    }
}
