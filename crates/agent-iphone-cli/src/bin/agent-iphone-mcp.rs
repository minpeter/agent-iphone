//! Dedicated `agent-iphone-mcp` stdio server binary (drop-in replacement for Python `agent-iphone-mcp`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::Arc;

use agent_iphone_core::{
    AndroidAdbDriver, CompositeSecretProvider, ConnectionConfig, ControlPolicy, IosSimulatorDriver,
    LOCK_POLICY_ENV, LockPolicy, PhoneClient, SecretHandle, SecretProvider, TargetPlatform,
    X86SimDriver, default_ipc_endpoint,
};
use agent_iphone_mcp::{
    HttpMcpConfig, McpServer, SchemaProfile, ToolProfile, serve_http, validate_catalog,
};

#[allow(dead_code)]
#[path = "../config_file.rs"]
mod config_file;
use agent_iphone_protocol::{
    PairingSecret, RelayMcpHandler, WanRelayBridgeConfig, WanRelayMuxBridge,
};
use anyhow::Result;
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "agent-iphone-mcp",
    version,
    about = "Zero-Python Rust MCP stdio server for physical iOS 27+ automation."
)]
struct McpCli {
    /// Explicitly authorize mutating device control (default: read-only).
    #[arg(long, env = "AGENT_IPHONE_ALLOW_CONTROL")]
    allow_control: bool,

    /// Require out-of-band human `ApprovalCard` decision (`agent-iphone approve` or `serve-mirror`)
    /// for risky actions and `fill-secret`; LLM `confirm_risky: true` cannot bypass this gate.
    #[arg(long, env = "AGENT_IPHONE_REQUIRE_HUMAN_APPROVAL")]
    require_human_approval: bool,

    /// Require cryptographic WebAuthn ES256 passkey verification for ALL approval decisions (even on loopback/CLI).
    #[arg(long, env = "AGENT_IPHONE_REQUIRE_PASSKEY")]
    require_passkey: bool,

    /// Validate actions without sending HID events.
    #[arg(long)]
    dry_run: bool,

    /// Use deterministic in-memory mock backend.
    #[arg(long)]
    mock: bool,

    /// Target device platform: `ios` (physical iOS, default), `simulator` (Xcode iOS Simulator), or `android` (ADB).
    #[arg(long, default_value = "ios", env = "AGENT_IPHONE_PLATFORM")]
    platform: String,

    /// Target device UDID.
    #[arg(long, env = "AGENT_IPHONE_UDID")]
    udid: Option<String>,

    /// Transport override: auto, usb, wifi, tunneld.
    #[arg(long, env = "AGENT_IPHONE_TRANSPORT")]
    transport: Option<String>,

    /// Direct Wi-Fi iPhone IP address.
    #[arg(long, env = "AGENT_IPHONE_WIFI_HOST")]
    wifi_host: Option<String>,

    /// Direct Wi-Fi RemotePairing TCP port.
    #[arg(long, env = "AGENT_IPHONE_WIFI_PORT")]
    wifi_port: Option<u16>,

    /// Tailscale WAN IPv4/IPv6 address (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
    #[arg(long, env = "AGENT_IPHONE_TAILNET_IP")]
    tailnet_ip: Option<String>,

    /// Optional WebDriverAgent HTTP endpoint URL (e.g. `http://127.0.0.1:8100`) for iOS 17..=26 fallback.
    #[arg(long, env = "AGENT_IPHONE_WDA_URL")]
    wda_url: Option<String>,

    /// Bypass any running local daemon socket and connect directly in-process.
    #[arg(long)]
    no_daemon: bool,

    /// Optional comma-separated subset of MCP tools to expose.
    #[arg(long)]
    tools: Option<String>,

    /// Tool surface profile: full (default, 30 tools) or compact (5 multiplexed tools).
    #[arg(long, default_value = "full", env = "AGENT_IPHONE_TOOL_PROFILE")]
    profile: String,

    /// Serve Streamable HTTP MCP on this loopback bind address (e.g. `127.0.0.1:8787`) instead of stdio.
    #[arg(long, env = "AGENT_IPHONE_MCP_HTTP", conflicts_with = "relay_addr")]
    http: Option<String>,

    /// Optional Bearer token required on `POST /mcp` when `--http` is enabled.
    #[arg(long, env = "AGENT_IPHONE_MCP_TOKEN")]
    bearer_token: Option<String>,

    /// Explicitly allow binding `--http` to a non-loopback address.
    #[arg(long)]
    allow_non_loopback: bool,

    /// Opt-in OAuth 2.1 authorization endpoints on `--http` (requires `--oauth-consent-token`).
    #[arg(long, env = "AGENT_IPHONE_ENABLE_OAUTH")]
    enable_oauth: bool,

    /// Out-of-band operator consent secret required on `POST /oauth/authorize` when `--enable-oauth` is set.
    #[arg(long, env = "AGENT_IPHONE_OAUTH_CONSENT_TOKEN")]
    oauth_consent_token: Option<String>,

    /// JSON Schema profile for tools/list: strict_mcp, gemini (default), openai, openai_strict, anthropic_strict, deepseek_strict, openapi.
    #[arg(long, default_value = "gemini", env = "AGENT_IPHONE_SCHEMA_PROFILE")]
    schema_profile: String,

    /// Print the validated MCP tools/list catalog as JSON and exit (zero device I/O).
    #[arg(long)]
    print_tools: bool,

    /// Connect outbound to an untrusted E2E-encrypted WAN relay hub (`host:port`) instead of stdio.
    #[arg(long, env = "AGENT_IPHONE_RELAY_ADDR", conflicts_with = "http")]
    relay_addr: Option<SocketAddr>,

    /// Shared WAN relay room identifier (required with `--relay-addr`).
    #[arg(long, env = "AGENT_IPHONE_RELAY_ROOM")]
    relay_room: Option<String>,

    /// Optional shared WAN relay handshake session identifier (defaults to `--relay-room`).
    #[arg(long, env = "AGENT_IPHONE_RELAY_SESSION")]
    relay_session: Option<String>,

    /// Opaque SecretHandle URI resolving to the 32-byte Base64URL WAN relay pairing secret (required with `--relay-addr`).
    #[arg(long, env = "AGENT_IPHONE_RELAY_SECRET_HANDLE")]
    relay_secret_handle: Option<String>,

    /// Optional local TCP target (`ip:port`) allowlisted for multiplexed WAN relay forwarding.
    #[arg(long)]
    relay_forward_target: Option<SocketAddr>,

    /// Unheld control-lock admission policy: `auto` (default sliding lease), `strict` (require explicit lock), or `advisory`.
    #[arg(long, env = LOCK_POLICY_ENV)]
    lock_policy: Option<String>,

    /// Strictly opt-in trajectory & diagnostic capture directory ("ultimate mode").
    /// Disabled by default; env-var alternative requires BOTH `AGENT_IPHONE_TRAJECTORY_CAPTURE=1`
    /// and `AGENT_IPHONE_TRAJECTORY_DIR=<DIR>`.
    #[arg(long)]
    trajectory_dir: Option<std::path::PathBuf>,
}

struct McpRelayAdapter(Arc<McpServer>);

#[async_trait::async_trait]
impl RelayMcpHandler for McpRelayAdapter {
    async fn handle_mcp_json(&self, request_json: &str) -> String {
        match self.0.handle_json_line(request_json).await {
            Some(resp) => serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string()),
            None => String::new(),
        }
    }
}

const TOKIO_WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

fn main() -> Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(TOKIO_WORKER_STACK_BYTES)
        .build()?
        .block_on(Box::pin(async_main()))
}

async fn async_main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let args = McpCli::parse();
    let profile = SchemaProfile::parse(&args.schema_profile).map_err(anyhow::Error::msg)?;
    let tool_profile = ToolProfile::parse(&args.profile).map_err(anyhow::Error::msg)?;
    let platform = TargetPlatform::parse(&args.platform).ok_or_else(|| {
        anyhow::anyhow!(
            "Unsupported --platform {:?}; expected 'ios', 'simulator', or 'android'",
            args.platform
        )
    })?;
    let has_socket_env = std::env::var_os(agent_iphone_core::SOCKET_ENV_VAR)
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    let has_direct_target = platform != TargetPlatform::PhysicalIos
        || args.wifi_host.is_some()
        || args.tailnet_ip.is_some()
        || args.wda_url.is_some()
        || args.transport.is_some();
    let user_cfg =
        config_file::load_config_at(&config_file::default_config_path()).unwrap_or_default();
    let trajectory_cfg = agent_iphone_core::TrajectoryConfig::resolve_with_config(
        args.trajectory_dir.as_deref(),
        user_cfg.trajectory_capture_enabled(),
        user_cfg.trajectory_dir_path(),
    )
    .and_then(|c| c.filter_for_device(args.mock, args.udid.as_deref()));
    let daemon_endpoint = if args.mock
        || args.print_tools
        || args.no_daemon
        || args.dry_run
        || (!has_socket_env && has_direct_target)
    {
        None
    } else {
        let ep = default_ipc_endpoint();
        if let Some(ref wanted_traj) = trajectory_cfg {
            // Only forward to a running daemon if it is already capturing to the same root_dir.
            let matches = match agent_iphone_core::call_ipc(
                &ep,
                "trajectory_status",
                serde_json::Value::Object(serde_json::Map::new()),
            )
            .await
            {
                Ok(val) => {
                    let enabled = val
                        .pointer("/trajectory_capture/enabled")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let root = val
                        .pointer("/trajectory_capture/root_dir")
                        .and_then(serde_json::Value::as_str)
                        .map(std::path::Path::new);
                    enabled && root == Some(wanted_traj.root_dir.as_path())
                }
                Err(_) => false,
            };
            if matches { Some(ep) } else { None }
        } else {
            Some(ep)
        }
    };

    let cfg = ConnectionConfig {
        udid: args.udid,
        transport: args.transport,
        wifi_host: args.wifi_host,
        wifi_port: args.wifi_port,
        tailnet_ip: args.tailnet_ip,
        tailnet_rtt_ms: None,
        tunneld_addr: None,
        timeout_secs: None,
    };

    let udid_for_isolation = cfg.udid.clone();
    let base_client = if args.mock || args.print_tools {
        PhoneClient::mock(args.allow_control, args.dry_run)
    } else {
        let client = match platform {
            TargetPlatform::PhysicalIos => {
                if let Some(ref wda_url) = args.wda_url {
                    PhoneClient::wda(wda_url, args.allow_control, args.dry_run)?
                } else {
                    PhoneClient::ios(cfg, args.allow_control, args.dry_run)
                }
            }
            TargetPlatform::IosSimulator => {
                let sim_udid = cfg.udid.unwrap_or_else(|| "booted".to_string());
                let mut drv = IosSimulatorDriver::new(sim_udid);
                if let Some(ref wda_url) = args.wda_url {
                    drv = drv.with_wda_url(wda_url)?;
                }
                PhoneClient::new(
                    Arc::new(drv),
                    ControlPolicy::new(args.allow_control, args.dry_run),
                )
            }
            TargetPlatform::X86Sim => PhoneClient::new(
                Arc::new(X86SimDriver::new(cfg.udid)),
                ControlPolicy::new(args.allow_control, args.dry_run),
            ),
            TargetPlatform::AndroidAdb => PhoneClient::new(
                Arc::new(AndroidAdbDriver::new(cfg.udid)),
                ControlPolicy::new(args.allow_control, args.dry_run),
            ),
        };
        client.with_isolated_device_runtime(udid_for_isolation.as_deref())?
    };
    let default_lock_policy = user_cfg.parsed_lock_policy().unwrap_or(LockPolicy::Strict);
    let lock_policy = match args.lock_policy.as_deref() {
        Some(raw) => LockPolicy::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Unsupported --lock-policy {:?}; expected 'auto', 'strict', or 'advisory'",
                raw
            )
        })?,
        None => LockPolicy::from_env_or(default_lock_policy),
    };
    let client = Arc::new(
        base_client
            .with_lock_policy(lock_policy)
            .with_require_human_approval(args.require_human_approval)
            .with_always_require_passkey(args.require_passkey)
            .with_trajectory_config(trajectory_cfg, "mcp")
            .with_trajectory_dual_capture(user_cfg.trajectory_dual_capture_enabled()),
    );

    let filter: Option<Vec<String>> = args.tools.map(|s| {
        s.split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect()
    });
    let server = Arc::new(
        McpServer::with_profiles(client, filter.as_deref(), profile, tool_profile)
            .with_lock_policy(lock_policy)
            .with_optional_daemon_endpoint(daemon_endpoint),
    );
    if args.print_tools {
        let violations = validate_catalog(server.tools(), profile);
        let payload = serde_json::json!({
            "ok": violations.is_empty(),
            "schema_profile": profile.as_str(),
            "tool_profile": tool_profile.as_str(),
            "tool_count": server.tools().len(),
            "violations": violations,
            "tools": server.tools(),
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        if !violations.is_empty() {
            anyhow::bail!(
                "schema validation failed with {} violation(s)",
                violations.len()
            );
        }
        return Ok(());
    }
    if let Some(relay_addr) = args.relay_addr {
        let room_id = args
            .relay_room
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!("`--relay-addr` requires a non-empty `--relay-room <ROOM>`")
            })?
            .to_string();
        let secret_handle_raw = args
            .relay_secret_handle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!("`--relay-addr` requires a non-empty `--relay-secret-handle <URI>`")
            })?;
        let parsed_handle = SecretHandle::parse_uri(secret_handle_raw)?;
        let resolved = CompositeSecretProvider::default_production()
            .resolve(&parsed_handle)
            .await?;
        let pairing_secret = PairingSecret::from_base64url(resolved.as_str()?)?;
        server.register_agent_pid_guard();
        // B3: Derive shared handshake `session_id` from `--relay-session` or `room_id`
        // (freshness comes from per-connection ephemeral X25519 keys + 16-byte random nonces).
        // B4: `WanRelayBridgeConfig::new` defaults `allowed_ports = Some(empty)` (deny ALL OpenTcp)
        // unless `--relay-forward-target` explicitly allowlists a single target port.
        let session_id = args
            .relay_session
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&room_id)
            .to_string();
        let mut bridge_cfg =
            WanRelayBridgeConfig::new(relay_addr, room_id.clone(), session_id, pairing_secret);
        bridge_cfg.mcp_handler = Some(Arc::new(McpRelayAdapter(Arc::clone(&server))));
        if let Some(target) = args.relay_forward_target {
            bridge_cfg.target_host = target.ip();
            bridge_cfg.allowed_ports = Some(BTreeSet::from([target.port()]));
        }
        // B3: Keep the outbound WAN relay bridge alive across peer disconnects, one-shot
        // `relay ping` probes, and pair/idle timeouts by automatically re-registering the room.
        struct AbortOnDrop(tokio::task::JoinHandle<()>);
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                self.0.abort();
            }
        }
        let _watchdog = AbortOnDrop(server.spawn_idle_watchdog());
        let mut backoff = std::time::Duration::from_millis(250);
        let relay_res: Result<()> = async {
            loop {
                let session_started = std::time::Instant::now();
                let mut bridge = tokio::select! {
                    res = WanRelayMuxBridge::connect_and_spawn(bridge_cfg.clone()) => match res {
                        Ok(b) => {
                            eprintln!(
                                "agent-iphone-mcp outbound WAN relay bridge connected to {relay_addr} (room={room_id})"
                            );
                            b
                        }
                        Err(err) => {
                            eprintln!(
                                "agent-iphone-mcp WAN relay bridge connect/pair failed ({err}); retrying in {}ms",
                                backoff.as_millis()
                            );
                            tokio::select! {
                                _ = tokio::time::sleep(backoff) => {
                                    backoff = (backoff * 2).min(std::time::Duration::from_secs(5));
                                    continue;
                                }
                                _ = agent_iphone_core::wait_for_shutdown_signal() => return Ok(()),
                            }
                        }
                    },
                    _ = agent_iphone_core::wait_for_shutdown_signal() => return Ok(()),
                };
                tokio::select! {
                    _ = bridge.wait_closed() => {
                        if session_started.elapsed() >= std::time::Duration::from_secs(1) {
                            backoff = std::time::Duration::from_millis(250);
                        }
                        eprintln!(
                            "agent-iphone-mcp WAN relay session closed (room={room_id}); re-registering in {}ms...",
                            backoff.as_millis()
                        );
                        tokio::select! {
                            _ = tokio::time::sleep(backoff) => {
                                backoff = (backoff * 2).min(std::time::Duration::from_secs(5));
                                continue;
                            }
                            _ = agent_iphone_core::wait_for_shutdown_signal() => return Ok(()),
                        }
                    }
                    _ = agent_iphone_core::wait_for_shutdown_signal() => {
                        bridge.shutdown();
                        return Ok(());
                    }
                }
            }
        }
        .await;
        drop(_watchdog);
        server.teardown_on_shutdown().await;
        return relay_res;
    }
    if let Some(bind_raw) = args.http {
        let bind_addr: SocketAddr = bind_raw.parse()?;
        let cfg = HttpMcpConfig {
            bind_addr,
            bearer_token: args.bearer_token,
            allow_non_loopback: args.allow_non_loopback,
            enable_oauth: args.enable_oauth,
            oauth_consent_token: args.oauth_consent_token,
        };
        serve_http(server, cfg).await?;
        return Ok(());
    }
    server.run_stdio().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_cli_parses_require_passkey_and_wan_relay_flags() {
        let parsed = McpCli::try_parse_from([
            "agent-iphone-mcp",
            "--mock",
            "--require-passkey",
            "--relay-addr",
            "127.0.0.1:9443",
            "--relay-room",
            "lab-iphone-1",
            "--relay-secret-handle",
            "env://AGENT_RELAY_SECRET",
            "--relay-forward-target",
            "127.0.0.1:8765",
        ])
        .unwrap();
        assert!(parsed.require_passkey);
        assert_eq!(
            parsed.relay_addr,
            Some("127.0.0.1:9443".parse::<SocketAddr>().unwrap())
        );
        assert_eq!(parsed.relay_room.as_deref(), Some("lab-iphone-1"));
        assert_eq!(
            parsed.relay_secret_handle.as_deref(),
            Some("env://AGENT_RELAY_SECRET")
        );
        assert_eq!(
            parsed.relay_forward_target,
            Some("127.0.0.1:8765".parse::<SocketAddr>().unwrap())
        );
    }

    #[tokio::test]
    async fn mcp_relay_adapter_handles_json_rpc_initialize() {
        let client = Arc::new(PhoneClient::mock(false, false));
        let server = Arc::new(McpServer::new(client, None));
        let adapter = McpRelayAdapter(server);
        let reply = adapter
            .handle_mcp_json(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}"#,
            )
            .await;
        let parsed: serde_json::Value = serde_json::from_str(&reply).unwrap();
        assert_eq!(parsed["id"], 1);
        assert!(parsed["result"]["serverInfo"]["name"].is_string());
    }
}
