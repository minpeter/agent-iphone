//! One-command MCP client registrar (`agent-iphone add-mcp`).
//!
//! Generates or merges `agent-iphone` MCP server entries across Claude Code
//! (`~/.claude.json`), Claude Desktop (`claude_desktop_config.json`), Cursor
//! (`~/.cursor/mcp.json`), Codex (`~/.codex/config.toml`), Antigravity
//! (`~/.gemini/antigravity/mcp_config.json`), and OpenClaw
//! (`~/.openclaw/openclaw.json`) without clobbering existing MCP servers or TOML
//! comments.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const SERVER_NAME: &str = "agent-iphone";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum McpClientTarget {
    /// Claude Code CLI (`~/.claude.json`, or `<project>/.mcp.json`).
    ClaudeCode,
    /// Claude Desktop app (`claude_desktop_config.json`).
    ClaudeDesktop,
    /// Cursor IDE (`~/.cursor/mcp.json`).
    Cursor,
    /// OpenAI Codex CLI (`~/.codex/config.toml`, TOML `[mcp_servers.agent-iphone]`).
    Codex,
    /// Antigravity (`~/.gemini/antigravity/mcp_config.json`).
    Antigravity,
    /// OpenClaw (`~/.openclaw/openclaw.json`).
    OpenClaw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpConfigFormat {
    Json,
    Toml,
}

impl McpClientTarget {
    pub fn parse_list(raw: &str) -> Result<Vec<Self>> {
        let lower = raw.trim().to_ascii_lowercase().replace('_', "-");
        if lower == "all" {
            return Ok(vec![
                Self::ClaudeCode,
                Self::ClaudeDesktop,
                Self::Cursor,
                Self::Codex,
                Self::Antigravity,
                Self::OpenClaw,
            ]);
        }
        let mut out = Vec::new();
        for part in lower.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let target = match part {
                "claude" | "claude-code" => Self::ClaudeCode,
                "claude-desktop" => Self::ClaudeDesktop,
                "cursor" => Self::Cursor,
                "codex" => Self::Codex,
                "antigravity" | "agy" => Self::Antigravity,
                "openclaw" => Self::OpenClaw,
                other => bail!(
                    "Unsupported --client {other:?}; expected claude, claude-code, claude-desktop, cursor, codex, antigravity, openclaw, or all"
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
            Self::ClaudeCode => "claude",
            Self::ClaudeDesktop => "claude-desktop",
            Self::Cursor => "cursor",
            Self::Codex => "codex",
            Self::Antigravity => "antigravity",
            Self::OpenClaw => "openclaw",
        }
    }

    pub const fn format(self) -> McpConfigFormat {
        match self {
            Self::Codex => McpConfigFormat::Toml,
            _ => McpConfigFormat::Json,
        }
    }

    /// Standard MCP configuration file path for this client under `home`.
    pub fn config_path(self, home: &Path) -> PathBuf {
        self.config_path_with_project(home, None)
    }

    /// Standard MCP configuration file path for this client, optionally scoping
    /// Claude Code to `<project_dir>/.mcp.json`.
    pub fn config_path_with_project(self, home: &Path, project_dir: Option<&Path>) -> PathBuf {
        match self {
            Self::ClaudeCode => match project_dir {
                Some(dir) => dir.join(".mcp.json"),
                None => home.join(".claude.json"),
            },
            Self::ClaudeDesktop => claude_desktop_config_path(home),
            Self::Cursor => home.join(".cursor").join("mcp.json"),
            Self::Codex => home.join(".codex").join("config.toml"),
            Self::Antigravity => home
                .join(".gemini")
                .join("antigravity")
                .join("mcp_config.json"),
            Self::OpenClaw => home.join(".openclaw").join("openclaw.json"),
        }
    }
}

fn claude_desktop_config_path(home: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        home.join("Library")
            .join("Application Support")
            .join("Claude")
            .join("claude_desktop_config.json")
    }
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Roaming"));
        base.join("Claude").join("claude_desktop_config.json")
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        home.join(".config")
            .join("Claude")
            .join("claude_desktop_config.json")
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
    pub project_dir: Option<PathBuf>,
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

fn build_stdio_args(opts: &AddMcpOptions) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    if opts.allow_control {
        args.push("--allow-control".into());
    }
    if opts.compact {
        args.push("--profile".into());
        args.push("compact".into());
    }
    args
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

    Ok(serde_json::json!({
        "command": resolve_mcp_binary_command(opts.binary_override.as_deref()),
        "args": build_stdio_args(opts),
    }))
}

fn escape_toml_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Render the `[mcp_servers.agent-iphone]` TOML table body for Codex `config.toml`.
pub fn build_codex_toml_section(opts: &AddMcpOptions) -> Result<String> {
    let mut lines = vec![format!("[mcp_servers.{SERVER_NAME}]")];
    if let Some(ref url) = opts.http_url {
        let endpoint = validate_http_url(url)?;
        lines.push(format!("url = {}", escape_toml_string(&endpoint)));
        if let Some(tok) = opts
            .bearer_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let auth = format!("Bearer {tok}");
            lines.push(format!(
                "http_headers = {{ Authorization = {} }}",
                escape_toml_string(&auth)
            ));
        }
    } else {
        let cmd = resolve_mcp_binary_command(opts.binary_override.as_deref());
        let args = build_stdio_args(opts);
        let rendered_args = args
            .iter()
            .map(|a| escape_toml_string(a))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("command = {}", escape_toml_string(&cmd)));
        lines.push(format!("args = [{rendered_args}]"));
    }
    Ok(lines.join("\n"))
}

fn parse_toml_table_header(line: &str) -> Option<Vec<String>> {
    let t = line.trim();
    if !t.starts_with('[') || t.starts_with("[[") {
        return None;
    }
    let without_open = t.strip_prefix('[')?;
    // Strip trailing inline comment outside quotes before locating closing ']'.
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut close_idx = None;
    for (idx, ch) in without_open.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            ']' => {
                close_idx = Some(idx);
                break;
            }
            '#' => break,
            _ => {}
        }
    }
    let inner = without_open[..close_idx?].trim();
    if inner.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut esc = false;
    for ch in inner.chars() {
        if esc {
            current.push(ch);
            esc = false;
            continue;
        }
        if let Some(q) = quote {
            if q == '"' && ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '.' => {
                let seg = current.trim().to_owned();
                if seg.is_empty() {
                    return None;
                }
                parts.push(seg);
                current.clear();
            }
            c => current.push(c),
        }
    }
    let seg = current.trim().to_owned();
    if seg.is_empty() {
        return None;
    }
    parts.push(seg);
    Some(parts)
}

fn is_target_codex_section(header: &[String]) -> bool {
    header.len() >= 2 && header[0] == "mcp_servers" && header[1] == SERVER_NAME
}

/// Pure-Rust, comment-preserving upsert of `[mcp_servers.agent-iphone]` in Codex `config.toml`.
pub fn upsert_codex_toml_str(existing: Option<&str>, section: &str) -> String {
    let Some(raw) = existing.filter(|s| !s.trim().is_empty()) else {
        return format!("{section}\n");
    };

    let lines: Vec<&str> = raw.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len() + 6);
    let mut i = 0usize;
    let mut replaced = false;

    while i < lines.len() {
        let line = lines[i];
        if let Some(header) = parse_toml_table_header(line)
            && is_target_codex_section(&header)
        {
            if !replaced {
                out.push(section.to_owned());
                replaced = true;
            }
            // Skip lines belonging to the existing `[mcp_servers.agent-iphone]` section
            // (and any nested `[mcp_servers.agent-iphone.*]` subsections) until the next table.
            i += 1;
            while i < lines.len() {
                let trimmed = lines[i].trim();
                if trimmed.starts_with('[') {
                    if let Some(next_hdr) = parse_toml_table_header(lines[i])
                        && is_target_codex_section(&next_hdr)
                    {
                        i += 1;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            // Ensure a clean blank separator before a following table header.
            if i < lines.len() && !out.last().is_some_and(|l| l.is_empty()) {
                out.push(String::new());
            }
            continue;
        }
        out.push(line.to_owned());
        i += 1;
    }

    if !replaced {
        while out.last().is_some_and(|l| l.trim().is_empty()) {
            out.pop();
        }
        if !out.is_empty() {
            out.push(String::new());
        }
        out.push(section.to_owned());
    }

    let mut rendered = out.join("\n");
    if !rendered.ends_with('\n') {
        rendered.push('\n');
    }
    rendered
}

fn write_text_atomic(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed creating {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mcp.config");
    let tmp_name = format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, content)
        .with_context(|| format!("Failed writing temp config {}", tmp_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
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
        return Err(err).with_context(|| format!("Failed renaming into {}", path.display()));
    }
    Ok(())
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
        obj.insert(SERVER_NAME.to_string(), entry.clone());
    }

    let updated = Value::Object(root);
    if !dry_run {
        let pretty = serde_json::to_string_pretty(&updated)?;
        write_text_atomic(path, &format!("{pretty}\n"))?;
    }
    Ok(updated)
}

/// Upsert `[mcp_servers.agent-iphone]` in a Codex TOML file, preserving comments and other tables.
pub fn upsert_codex_config_file(path: &Path, section: &str, dry_run: bool) -> Result<String> {
    let existing = if path.exists() {
        Some(
            std::fs::read_to_string(path)
                .with_context(|| format!("Failed reading {}", path.display()))?,
        )
    } else {
        None
    };
    let updated = upsert_codex_toml_str(existing.as_deref(), section);
    if !dry_run {
        write_text_atomic(path, &updated)?;
    }
    Ok(updated)
}

#[derive(Debug, Clone, Serialize)]
struct RegisteredClientReport {
    client: String,
    format: &'static str,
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
    let codex_section = if opts.clients.contains(&McpClientTarget::Codex) {
        Some(build_codex_toml_section(opts)?)
    } else {
        None
    };
    let mut warnings: Vec<String> = Vec::new();
    if opts.http_url.is_some() && (opts.allow_control || opts.compact) {
        warnings.push(
            "In --http mode, --allow-control and --compact are configured on the HTTP MCP server process rather than the client config entry."
                .to_string(),
        );
    }
    let mut results = Vec::new();
    for client in &opts.clients {
        let path = match opts.project_dir.as_deref() {
            Some(dir) => client.config_path_with_project(&home, Some(dir)),
            None => client.config_path(&home),
        };
        let (fmt_label, report_entry) = match client.format() {
            McpConfigFormat::Json => {
                let _ = upsert_mcp_config_file(&path, &entry, opts.dry_run)?;
                ("json", entry.clone())
            }
            McpConfigFormat::Toml => {
                let section = codex_section
                    .as_deref()
                    .expect("codex section rendered when Codex target present");
                let _ = upsert_codex_config_file(&path, section, opts.dry_run)?;
                ("toml", Value::String(section.to_owned()))
            }
        };
        results.push(RegisteredClientReport {
            client: client.as_str().to_string(),
            format: fmt_label,
            config_path: path.display().to_string(),
            written: !opts.dry_run,
            entry: report_entry,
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
    fn parses_all_supported_client_targets_and_aliases() {
        let all = McpClientTarget::parse_list("all").unwrap();
        assert_eq!(
            all,
            vec![
                McpClientTarget::ClaudeCode,
                McpClientTarget::ClaudeDesktop,
                McpClientTarget::Cursor,
                McpClientTarget::Codex,
                McpClientTarget::Antigravity,
                McpClientTarget::OpenClaw,
            ]
        );
        assert_eq!(
            McpClientTarget::parse_list("claude,claude-code,claude-desktop").unwrap(),
            vec![McpClientTarget::ClaudeCode, McpClientTarget::ClaudeDesktop]
        );
        assert_eq!(
            McpClientTarget::parse_list("cursor,agy,openclaw").unwrap(),
            vec![
                McpClientTarget::Cursor,
                McpClientTarget::Antigravity,
                McpClientTarget::OpenClaw,
            ]
        );
        assert!(McpClientTarget::parse_list("unknown-client").is_err());
    }

    #[test]
    fn resolves_canonical_paths_for_claude_code_desktop_codex_cursor_antigravity_and_openclaw() {
        let home = Path::new("/tmp/test-home");
        assert_eq!(
            McpClientTarget::ClaudeCode.config_path(home),
            home.join(".claude.json")
        );
        assert_eq!(
            McpClientTarget::ClaudeCode
                .config_path_with_project(home, Some(Path::new("/tmp/my-proj"))),
            PathBuf::from("/tmp/my-proj/.mcp.json")
        );
        let desktop = McpClientTarget::ClaudeDesktop.config_path(home);
        assert!(
            desktop.ends_with("claude_desktop_config.json"),
            "unexpected Claude Desktop path: {}",
            desktop.display()
        );
        assert_eq!(
            McpClientTarget::Cursor.config_path(home),
            home.join(".cursor/mcp.json")
        );
        assert_eq!(
            McpClientTarget::Codex.config_path(home),
            home.join(".codex/config.toml")
        );
        assert_eq!(
            McpClientTarget::Antigravity.config_path(home),
            home.join(".gemini/antigravity/mcp_config.json")
        );
        assert_eq!(
            McpClientTarget::OpenClaw.config_path(home),
            home.join(".openclaw/openclaw.json")
        );
    }

    #[test]
    fn merges_json_mcp_config_preserving_existing_servers_and_supports_dry_run() {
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
            project_dir: None,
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
    fn upserts_codex_config_toml_preserving_comments_and_other_tables() {
        let tmp = tempfile::tempdir().unwrap();
        let codex_path = McpClientTarget::Codex.config_path(tmp.path());
        std::fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
        std::fs::write(
            &codex_path,
            "# User Codex config\nmodel = \"o3\"\n\n[mcp_servers.other]\ncommand = \"other-mcp\"\nargs = []\n\n[mcp_servers.agent-iphone]\ncommand = \"old-bin\"\nargs = []\n",
        )
        .unwrap();

        let opts = AddMcpOptions {
            clients: vec![McpClientTarget::Codex],
            http_url: None,
            compact: true,
            allow_control: false,
            dry_run: false,
            home_override: Some(tmp.path().to_path_buf()),
            project_dir: None,
            binary_override: Some("/usr/local/bin/agent-iphone-mcp".into()),
            bearer_token: None,
        };
        let res = run_add_mcp(&opts).unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["registered"][0]["format"], "toml");
        assert!(
            res["registered"][0]["config_path"]
                .as_str()
                .unwrap()
                .ends_with("config.toml")
        );

        let content = std::fs::read_to_string(&codex_path).unwrap();
        assert!(content.contains("# User Codex config"));
        assert!(content.contains("model = \"o3\""));
        assert!(content.contains("[mcp_servers.other]"));
        assert!(content.contains("command = \"other-mcp\""));
        assert!(content.contains("[mcp_servers.agent-iphone]"));
        assert!(content.contains("command = \"/usr/local/bin/agent-iphone-mcp\""));
        assert!(content.contains("args = [\"--profile\", \"compact\"]"));
        assert!(!content.contains("old-bin"));
    }

    #[test]
    fn writes_claude_code_to_dot_claude_json_and_openclaw_to_openclaw_json() {
        let tmp = tempfile::tempdir().unwrap();
        let opts = AddMcpOptions {
            clients: vec![McpClientTarget::ClaudeCode, McpClientTarget::OpenClaw],
            http_url: None,
            compact: false,
            allow_control: false,
            dry_run: false,
            home_override: Some(tmp.path().to_path_buf()),
            project_dir: None,
            binary_override: Some("agent-iphone-mcp".into()),
            bearer_token: None,
        };
        let res = run_add_mcp(&opts).unwrap();
        assert_eq!(res["ok"], true);

        let claude_json: Value = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join(".claude.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            claude_json["mcpServers"]["agent-iphone"]["command"],
            "agent-iphone-mcp"
        );
        let openclaw_json: Value = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join(".openclaw/openclaw.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            openclaw_json["mcpServers"]["agent-iphone"]["command"],
            "agent-iphone-mcp"
        );
    }

    #[test]
    fn builds_http_entry_with_mcp_suffix_for_json_and_codex_toml() {
        let opts = AddMcpOptions {
            clients: vec![McpClientTarget::ClaudeCode, McpClientTarget::Codex],
            http_url: Some("http://127.0.0.1:8787".into()),
            compact: false,
            allow_control: false,
            dry_run: true,
            home_override: None,
            project_dir: None,
            binary_override: None,
            bearer_token: Some("example-test-placeholder".into()),
        };
        let entry = build_mcp_server_entry_checked(&opts).unwrap();
        assert_eq!(entry["type"], "http");
        assert_eq!(entry["url"], "http://127.0.0.1:8787/mcp");
        assert_eq!(
            entry["headers"]["Authorization"],
            "Bearer example-test-placeholder"
        );

        let toml = build_codex_toml_section(&opts).unwrap();
        assert!(toml.contains("[mcp_servers.agent-iphone]"));
        assert!(toml.contains("url = \"http://127.0.0.1:8787/mcp\""));
        assert!(toml.contains("Authorization = \"Bearer example-test-placeholder\""));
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
                clients: vec![McpClientTarget::ClaudeCode],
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
