//! Drop-in Rust CLI binary (`agent-iphone`) for physical iPhone automation.

#![forbid(unsafe_code)]

mod add_mcp;
mod config_file;
mod human_format;
mod mirror;
mod repl;
mod replay_report;

use std::io::IsTerminal;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_iphone_core::{
    AgentCallerDetection, AndroidAdbDriver, ApprovalBroker, ApprovalDecisionKind, CanvasActRequest,
    CanvasActionItem, CanvasLayoutMode, CanvasObserveOptions, CanvasOrchestrator, CanvasPlatform,
    CompositeSecretProvider, ConnectionConfig, ControlLock, ControlPolicy, DaemonConfig,
    DeviceFleetRouter, ExploreOptions, ExternalApprovalBrokerServer, FileDomain, FileTransport,
    FillSecretRequest, FlowRunOptions, IosCoreDeviceBackend, IosOsVersion, IosSimulatorDriver,
    MacroRecorder, MacroRecording, MacroReplayer, MockPhoneBackend, ObserveOptions,
    PasskeyAssertion, PhoneAction, PhoneBackend, PhoneClient, PilotConfig, PilotProvider,
    PreflightReport, ScriptRunOptions, SecretHandle, SecretProvider, SyslogFilter, TargetPlatform,
    UnlockRequest, WaitAuthOptions, WaitLockOptions, WaitOptions, WaitReadyOptions, WdaHttpBackend,
    X86SimDriver, build_agent_stop_confirmation_error, build_agent_stop_reason_required_error,
    call_ipc, call_ipc_with_timeout, default_ipc_endpoint, detect_agent_caller,
    device_runtime_dir_for, find_script, has_controlling_tty, is_daemon_unreachable, list_scripts,
    parse_canvas_device_specs, register_cli_agent_invocation_in_dir, run_script, serve_ipc,
    serve_ipc_detached, verify_current_process_not_agent_descendant_in_dir,
    verify_interactive_operator_tty_or_passkey, verify_interactive_operator_tty_with,
};
use agent_iphone_mcp::{
    AudioTranscriber, AudioTranscriberConfig, DEFAULT_SILENCE_GATE_DBFS, HttpMcpConfig, McpServer,
    SchemaProfile, ToolProfile, build_tool_definitions, serve_http,
};
use anyhow::Result;
use clap::{Args, CommandFactory, Parser, Subcommand};
use serde_json::{Map, Value};

#[derive(Debug, Parser)]
#[command(
    name = "agent-iphone",
    version,
    about = "Fast zero-Python Rust CLI & MCP server for physical iOS 27+ automation over USB or no-root Wi-Fi CoreDevice."
)]
struct Cli {
    /// Explicitly authorize mutating device control (default: read-only).
    #[arg(long, global = true, env = "AGENT_IPHONE_ALLOW_CONTROL")]
    allow_control: bool,

    /// Require out-of-band human `ApprovalCard` decision (`agent-iphone approve` or `serve-mirror`)
    /// for risky actions and `fill-secret`; LLM `confirm_risky: true` cannot bypass this gate.
    #[arg(long, global = true, env = "AGENT_IPHONE_REQUIRE_HUMAN_APPROVAL")]
    require_human_approval: bool,

    /// Require cryptographic WebAuthn ES256 passkey verification for ALL approval decisions (even on loopback/CLI).
    #[arg(long, global = true, env = "AGENT_IPHONE_REQUIRE_PASSKEY")]
    require_passkey: bool,

    /// Validate and log actions without sending HID events to the device.
    #[arg(long, global = true)]
    dry_run: bool,

    /// Use deterministic in-memory mock backend for offline testing.
    #[arg(long, global = true)]
    mock: bool,

    /// Target device platform: `ios` (physical iOS, default), `simulator` (Xcode iOS Simulator), or `android` (ADB).
    #[arg(
        long,
        global = true,
        default_value = "ios",
        env = "AGENT_IPHONE_PLATFORM"
    )]
    platform: String,

    /// Target device UDID.
    #[arg(long, global = true, env = "AGENT_IPHONE_UDID")]
    udid: Option<String>,

    /// Transport override: auto, usb, wifi, tunneld.
    #[arg(long, global = true, env = "AGENT_IPHONE_TRANSPORT")]
    transport: Option<String>,

    /// Direct Wi-Fi iPhone IP address.
    #[arg(long, global = true, env = "AGENT_IPHONE_WIFI_HOST")]
    wifi_host: Option<String>,

    /// Direct Wi-Fi RemotePairing TCP port (default: 49152).
    #[arg(long, global = true, env = "AGENT_IPHONE_WIFI_PORT")]
    wifi_port: Option<u16>,

    /// Tailscale WAN IPv4/IPv6 address (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
    #[arg(long, global = true, env = "AGENT_IPHONE_TAILNET_IP")]
    tailnet_ip: Option<String>,

    /// Optional WebDriverAgent HTTP endpoint URL (e.g. `http://127.0.0.1:8100`) for iOS 17..=26 fallback.
    #[arg(long, global = true, env = "AGENT_IPHONE_WDA_URL")]
    wda_url: Option<String>,

    /// tunneld HTTP endpoint (default: 127.0.0.1:49151).
    #[arg(long, global = true)]
    tunneld: Option<String>,

    /// Private per-session control lock key.
    #[arg(long, global = true, env = "AGENT_IPHONE_SESSION")]
    session: Option<String>,

    /// Bypass any running local daemon socket and connect directly in-process.
    #[arg(long, global = true)]
    no_daemon: bool,

    /// Render clean human-readable terminal summaries instead of raw JSON.
    #[arg(long, short = 'H', global = true)]
    human: bool,

    /// Language for `--human` output and localized error hints (`en` or `ko`).
    #[arg(long, global = true, env = "AGENT_IPHONE_LANG")]
    lang: Option<String>,

    /// Unheld control-lock admission policy: `auto` (default sliding lease), `strict` (require explicit lock), or `advisory`.
    #[arg(long, global = true, env = agent_iphone_core::LOCK_POLICY_ENV)]
    lock_policy: Option<String>,

    /// Strictly opt-in trajectory & diagnostic capture directory ("ultimate mode").
    /// Disabled by default; records every step, screenshot, and AX tree from control_lock
    /// acquire through release/expiry into a per-session folder inside this directory.
    /// (Env-var alternative requires BOTH `AGENT_IPHONE_TRAJECTORY_CAPTURE=1` and
    /// `AGENT_IPHONE_TRAJECTORY_DIR=<DIR>`.)
    #[arg(long, global = true)]
    trajectory_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// List available iOS devices discovered via usbmuxd, tunneld, saved Wi-Fi config, or optional mDNS probe.
    Devices {
        /// Actively probe LAN multicast DNS (`224.0.0.251:5353`) for `_remoted._tcp.local.` / `_apple-mobdev2._tcp.local.`.
        #[arg(long)]
        mdns: bool,
    },
    /// Inspect supported bridge capabilities (Apple Vision/Tesseract/ONNX OCR, HID, RemoteAX).
    Capabilities,
    /// Inspect connected device status (with iOS 27.3 safe lock state).
    Status,
    /// Print MCP JSON tool schemas.
    Schema,
    /// List installed applications.
    Apps {
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        include_hidden: bool,
        #[arg(long)]
        include_internal: bool,
    },
    /// List SpringBoard home-screen icon layout (USB lockdown or Wi-Fi RSD).
    Icons,
    /// Capture screen PNG + OCR/Vision @eN elements + optional Cobalt SoM / grid.
    Observe(Box<ObserveArgs>),
    /// Fast-budget screenshot (alias for `observe --elements-mode none` with optional latency budget).
    Screenshot {
        /// Filename for the saved PNG/JPG inside the private runtime screenshots directory (any directory component is stripped for safety).
        #[arg(long)]
        output: Option<String>,
        /// Enable fast-budget mode (compact max_dim=720 and latency budget reporting).
        #[arg(long)]
        fast: bool,
        /// Decode the latest frame directly from an active live HEVC display stream/recording (~50ms) instead of ScreenCaptureService, falling back automatically if no stream is running.
        #[arg(long)]
        via_stream: bool,
        /// Optional maximum dimension in pixels for downscaling.
        #[arg(long)]
        max_dim: Option<u32>,
        /// Target capture latency budget in milliseconds (default: 2000ms when `--fast`).
        #[arg(long)]
        budget_ms: Option<u64>,
    },
    /// Read full accessibility tree over remoteAXService (with optional `--fallback vision` for canvas/Metal apps).
    Read {
        #[arg(long, alias = "app")]
        app_only: bool,
        #[arg(long, alias = "all")]
        include_offscreen: bool,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        max_age_ms: Option<u64>,
        /// Optional fallback when RemoteAX is unavailable (`vision`, `auto`, or `ocr`).
        #[arg(long)]
        fallback: Option<String>,
    },
    /// Find accessibility tree elements matching a selector string.
    Find {
        selector: String,
        #[arg(long)]
        include_offscreen: bool,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Walk foreground accessibility elements.
    Ax {
        #[arg(long)]
        max_elements: Option<usize>,
    },
    /// Tap by selector, @eN ref, or (x, y) coordinates.
    Tap(Box<TapArgs>),
    /// Swipe in a direction (up/down/left/right/back/home_bar) or between coordinates.
    Swipe(Box<SwipeArgs>),
    /// Scroll viewport content in a semantic direction (`down` reveals content below, `up`, `left`, `right`).
    Scroll(Box<ScrollArgs>),
    /// Trace a continuous multi-point freehand stroke without lifting contact (for Freeform / PencilKit drawing).
    Stroke(Box<StrokeArgs>),
    /// Type text (IME-safe Pasteboard Cmd+V for Korean/Unicode, or raw ASCII HID).
    Type {
        text: String,
        #[arg(long, default_value = "auto")]
        method: String,
        #[arg(long)]
        clear: bool,
        #[arg(long)]
        submit: bool,
        /// Permit taps/typing while the iPhone is locked (the lock screen owns the passcode keypad).
        #[arg(long)]
        allow_while_locked: bool,
    },
    /// Press a named key or modifier combo (e.g. enter, cmd+a, cmd+v).
    Key {
        key: String,
        #[arg(long, default_value_t = 1)]
        count: usize,
        /// Permit taps/typing while the iPhone is locked (the lock screen owns the passcode keypad).
        #[arg(long)]
        allow_while_locked: bool,
    },
    /// Press a hardware button (home, lock, volume_up, volume_down, mute, siri).
    Button {
        button: String,
        /// Hold duration in seconds (the side button needs ~0.4; Home and volume default to 0.06).
        #[arg(long)]
        hold: Option<f64>,
    },
    /// Press the Home button.
    Home {
        /// Permit pressing Home even when the device is locked or its lock state cannot be confirmed.
        #[arg(long)]
        allow_while_locked: bool,
    },
    /// Launch an app by bundle ID.
    #[command(alias = "open")]
    Launch {
        bundle_id: String,
        #[arg(long)]
        kill_existing: bool,
        /// Permit launching even when the lock-screen AX guard cannot confirm unlock state.
        #[arg(long)]
        allow_while_locked: bool,
    },
    /// Terminate an app by bundle ID.
    Terminate { bundle_id: String },
    /// Rotate the device (left or right).
    Rotate { direction: String },
    /// Execute a PhoneAction from raw JSON or verb + flags (e.g. `act home`, `act tap --x 100 --y 200`).
    Act(Box<ActArgs>),
    /// Execute a batch JSON file or inline JSON array of steps.
    Batch {
        steps_json: String,
        #[arg(long)]
        observe_after: bool,
        /// JSON object of `{{arg}}` template values interpolated into every step.
        #[arg(long)]
        args_json: Option<String>,
        /// Keep running after a failing step instead of stopping at the first failure.
        #[arg(long)]
        continue_on_error: bool,
        /// Append a lightweight AX element list (`elements_at_end`) after the flow completes.
        #[arg(long)]
        list_elements_at_end: bool,
    },
    /// Wait for text/label/screen change.
    Wait {
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        gone_text: Option<String>,
        #[arg(long)]
        screen_changed: bool,
        #[arg(long)]
        timeout: Option<f64>,
    },
    /// Release virtual HID and wait for human Face ID / PIN auth.
    WaitAuth {
        #[arg(long)]
        timeout: Option<f64>,
        #[arg(long)]
        until_unlocked: bool,
    },
    /// Wait without screenshots until lock free, unlocked, unpaused, and specified apps exit.
    #[command(alias = "watch-ready")]
    WaitReady(Box<WaitReadyArgs>),
    /// Acquire, wait for, release, or inspect the exclusive control lock.
    #[command(alias = "control-lock")]
    Lock(Box<LockArgs>),
    /// Manually stop AI control mutations and release virtual HID (run `agent-iphone resume` or `stop --clear` to resume).
    Stop {
        /// Reason recorded with the manual stop (required when `--dangerously-allow-agent-stop` is passed).
        #[arg(long)]
        reason: Option<String>,
        /// Clear an active manual stop (and any legacy locks), equivalent to `agent-iphone resume`.
        #[arg(long)]
        clear: bool,
        /// Required (together with `--reason`) when an AI agent or non-interactive shell intentionally latches a persistent human-only stop (cannot be self-resumed).
        #[arg(long, conflicts_with = "clear")]
        dangerously_allow_agent_stop: bool,
    },
    /// Legacy alias for `stop`: pause AI mutations and release virtual HID for human takeover.
    Pause {
        /// Reason recorded with the manual stop (required when `--dangerously-allow-agent-stop` is passed).
        #[arg(long)]
        reason: Option<String>,
        /// Required (together with `--reason`) when an AI agent or non-interactive shell intentionally latches a persistent human-only stop (cannot be self-resumed).
        #[arg(long)]
        dangerously_allow_agent_stop: bool,
    },
    /// Resume AI control mutations (clears manual stop and any legacy locks).
    Resume,
    /// Upload a local file onto the device.
    Push(Box<PushArgs>),
    /// Download a remote file from the device.
    Pull(Box<PullArgs>),
    /// Inspect Do Not Disturb / Focus status (`status` reports availability honestly; mutating actions return `DND_DEVICE_UNSUPPORTED` because iOS CoreDevice exposes no Focus/DND mutation service).
    Dnd {
        #[arg(default_value = "status")]
        action: String,
        #[arg(long)]
        focus: Option<String>,
    },
    /// System log capture (`start`, `read`, `stop`, `status`).
    Syslog {
        action: String,
        #[arg(long)]
        pid: Option<u32>,
        #[arg(long)]
        after: Option<u64>,
        #[arg(long)]
        grep: Option<String>,
        #[arg(long, alias = "limit")]
        max: Option<usize>,
    },
    /// Screen recording (`start`, `stop`, `status`, or `clip` to record `seconds` into an MP4).
    Record {
        action: String,
        #[arg(long)]
        output: Option<String>,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        rotation: Option<u16>,
        #[arg(long, aliases = ["duration", "seconds"])]
        max_seconds: Option<f64>,
    },
    /// List built-in and saved QuickJS scripts.
    Scripts,
    /// Run an inline QuickJS script (`--code` / `-c` / `-e` / positional expression), a file (`-f` / `--file`), or a saved script (`--name`).
    Script {
        /// Optional positional inline QuickJS expression (shorthand for `--code`).
        expr: Option<String>,
        #[arg(short = 'c', short_alias = 'e', long, alias = "eval")]
        code: Option<String>,
        /// Read QuickJS source from a local `.js` file path.
        #[arg(short = 'f', long)]
        file: Option<PathBuf>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        show: Option<String>,
        #[arg(long)]
        args_json: Option<String>,
        #[arg(long, alias = "timeout")]
        timeout_s: Option<f64>,
    },
    /// Verify & save a direct Wi-Fi or Tailscale WAN iPhone IP (`connect`, `list`, `remove`, `tailnet_plan`), or cache a USB RemotePairing record (`pair`).
    Connect {
        #[arg(default_value = "list")]
        action: String,
        ip: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        /// Optional Tailscale WAN IP (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
        #[arg(long)]
        tailnet_ip: Option<String>,
    },
    /// Run local workstation & optional live device readiness checks.
    Doctor {
        #[arg(long)]
        device: bool,
        #[arg(long)]
        reset_stream: bool,
        /// Inspect/verify/install Cryptex Developer Disk Image (DDI) for iOS 17-27+.
        #[arg(long)]
        install_ddi: bool,
        /// Optional path to a Cryptex DDI manifest JSON file (defaults to cached manifest.json).
        #[arg(long)]
        ddi_manifest: Option<PathBuf>,
        /// Reveal the Developer Mode toggle in iOS Settings via AMFI (`com.apple.amfi.lockdown`).
        #[arg(long)]
        reveal_developer_mode: bool,
        /// Write a self-contained, secret-scrubbed diagnostic bundle JSON (`0600`) to this path.
        #[arg(long)]
        bundle: Option<PathBuf>,
        /// Attempt safe, idempotent local remediations (runtime dir permissions, model/udev readiness).
        #[arg(long)]
        fix: bool,
    },
    /// Collect a self-contained redacted diagnostic JSON report with optional HTML replay & OTel trace.
    Diagnose {
        #[arg(long)]
        output: Option<String>,
        /// Write an interactive HTML visual replay report to this path.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Export an OpenTelemetry OTLP/JSON trace file to this path.
        #[arg(long)]
        otel_out: Option<PathBuf>,
    },
    /// List and summarize iOS crash reports (.ips/.crash).
    Crashes {
        #[arg(long)]
        process: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        include_retired: bool,
    },
    /// Zero-touch secret injection via an opaque handle URI (e.g. `env://MY_PIN`).
    FillSecret {
        /// Opaque secret handle URI (`env://<VAR>`, `vault://<REF>`, `keychain://<ACCT>`).
        #[arg(long)]
        handle: String,
        #[arg(long)]
        clear: bool,
        #[arg(long)]
        submit: bool,
        #[arg(long)]
        type_method: Option<String>,
        #[arg(long)]
        approval_card_id: Option<String>,
    },
    /// Unlock a Home button (Touch ID) iPhone with its numeric passcode from an opaque handle (e.g. `env://IPHONE_PASSCODE`).
    Unlock {
        /// Opaque secret handle URI holding the passcode (`env://<VAR>`, `keychain://<ACCT>`).
        #[arg(long)]
        passcode: String,
    },
    /// Inspect, migrate, reset, or serve the out-of-band human approval broker (`status` | `migrate` | `reset` | `serve-broker`).
    Approvals(Box<ApprovalsArgs>),
    /// Decide a pending human approval card as a local human operator (enforces anti-self-approval).
    Approve {
        /// Pending approval card UUID.
        card_id: String,
        /// Decision: `allow_once`, `allow_task`, `allow_always`, `deny`, or `take_over`.
        #[arg(long, default_value = "allow_once")]
        decision: String,
        /// Operator identifier recorded in the decision audit trail.
        #[arg(long, default_value = "cli-operator")]
        by: String,
        /// Optional JSON-serialized WebAuthn `PasskeyAssertion` for cryptographic operator verification.
        #[arg(long)]
        passkey_assertion_json: Option<String>,
        /// Explicitly require an interactive controlling TTY unless a passkey assertion is supplied.
        #[arg(long)]
        require_tty: bool,
    },
    /// Inspect, revoke, or mint remote enrollment invites for WebAuthn ES256 operator passkeys (`list` | `revoke <credential_id>` | `invite`).
    Passkey {
        #[command(subcommand)]
        action: Option<PasskeyCommand>,
    },
    /// Inspect, trigger, or clear the per-device emergency stop (E-stop).
    Estop {
        /// Target device UDID (defaults to active/global lock).
        #[arg(long)]
        device: Option<String>,
        /// Clear an active E-stop instead of triggering/inspecting.
        #[arg(long)]
        clear: bool,
        /// Reason when triggering E-stop (required when `--dangerously-allow-agent-stop` is passed).
        #[arg(long)]
        reason: Option<String>,
        /// Required (together with `--reason`) when an AI agent or non-interactive shell intentionally triggers a persistent human-only E-stop (cannot be self-cleared).
        #[arg(long, conflicts_with = "clear")]
        dangerously_allow_agent_stop: bool,
    },
    /// Clear session taint as a local human operator (enforces anti-self-approval).
    ClearTaint {
        /// Force-clear sticky taint (requires local operator terminal outside agent subtree).
        #[arg(long)]
        force: bool,
    },
    /// Clear persistent HID input quarantine for a device as a local human operator.
    QuarantineClear {
        /// Target device UDID to release from HID input quarantine.
        #[arg(long)]
        device: String,
    },
    /// Inspect or reset the legacy hardware kill-switch (`--trip` is disabled — use `agent-iphone stop` / `agent-iphone resume` (`OPERATOR_ONLY`); status and operator-only `--reset` remain active).
    KillSwitch {
        /// Reset a tripped hardware kill-switch as a local human operator (operator-only; through the daemon also clears session taint).
        #[arg(long)]
        reset: bool,
        /// Disabled no-op flag (`--trip` is disabled; use `agent-iphone stop` (`OPERATOR_ONLY`) to halt AI control).
        #[arg(long)]
        trip: Option<String>,
    },
    /// Enumerate inspectable Safari / `WKWebView` targets (`list`) or evaluate JavaScript (`eval`, requires `--allow-control`).
    Webview {
        /// Operation: `list` (default) or `eval`.
        #[arg(default_value = "list")]
        action: String,
        /// Optional WebInspector application identifier filter.
        #[arg(long)]
        app_id: Option<String>,
        /// Optional WebInspector page identifier filter.
        #[arg(long)]
        page_id: Option<u64>,
        /// JavaScript expression to evaluate when `action` is `eval`.
        #[arg(short = 'e', long)]
        expr: Option<String>,
        /// Await returned JavaScript Promise resolution when `action` is `eval`.
        #[arg(long)]
        await_promise: bool,
    },
    /// Record or replay deterministic action macros (`record` | `replay`).
    Macro(Box<MacroArgs>),
    /// Multi-device `--canvas` orchestrator (`observe` | `act` | `status`) with auto-tiling and failure isolation.
    Canvas(Box<CanvasArgs>),
    /// Register `agent-iphone-mcp` in Claude Code, Claude Desktop, Cursor, Codex, Antigravity, or OpenClaw config.
    AddMcp {
        /// Target client: `claude`, `claude-code`, `claude-desktop`, `cursor`, `codex`, `antigravity`, `openclaw`, or `all`.
        #[arg(long, default_value = "all")]
        client: String,
        /// Register a Streamable HTTP endpoint URL instead of stdio (e.g. `http://127.0.0.1:8787`).
        #[arg(long)]
        http: Option<String>,
        /// Register with `--profile compact` (5-tool surface).
        #[arg(long)]
        compact: bool,
        /// Optional explicit path/command for the `agent-iphone-mcp` binary (defaults to sibling executable).
        #[arg(long)]
        binary: Option<String>,
        /// Optional Bearer token added as `Authorization: Bearer ...` header when `--http` is set.
        #[arg(long)]
        bearer_token: Option<String>,
    },
    /// Guided idempotent onboarding wizard (check readiness, fetch OCR + Aether models, optional `--add-mcp`).
    Setup {
        /// Include live device checks during setup diagnostics.
        #[arg(long)]
        device: bool,
        /// Skip downloading ONNX OCR + AetherUI models during setup.
        #[arg(long)]
        skip_models: bool,
        /// Optional MCP client target (`claude`, `claude-desktop`, `cursor`, `codex`, `antigravity`, `openclaw`, or `all`) to register.
        #[arg(long)]
        add_mcp: Option<String>,
        /// Optional model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Reveal the Developer Mode toggle in iOS Settings via AMFI (`com.apple.amfi.lockdown`).
        #[arg(long)]
        reveal_developer_mode: bool,
    },
    /// Inspect or edit persistent user defaults in `$XDG_CONFIG_HOME/agent-iphone/config.toml` (`0600`).
    Config {
        #[command(subcommand)]
        action: Option<ConfigCommand>,
    },
    /// Launch an interactive REPL shell for device inspection and control.
    Repl,
    /// Serve the Interactive Local Studio & Web Live Mirror (`GET /`, `WS /stream` PFWS v1, AX/SoM overlay, Take Over, Privacy Curtain, trajectory scrubber).
    #[command(visible_alias = "studio")]
    ServeMirror {
        /// Bind address (default: `127.0.0.1:8765`).
        #[arg(long, default_value = "127.0.0.1:8765")]
        bind: String,
        /// Target stream frames per second (1..=30, default: 2).
        #[arg(long, default_value_t = 2)]
        fps: u8,
        /// Optional operator auth token (prefer `AGENT_IPHONE_MIRROR_TOKEN` or `--token-handle` to avoid `/proc/cmdline` exposure).
        #[arg(long, env = "AGENT_IPHONE_MIRROR_TOKEN")]
        token: Option<String>,
        /// Optional opaque SecretHandle URI resolving to the operator mirror token (e.g. `env://AGENT_IPHONE_MIRROR_TOKEN`, `keychain://...`).
        #[arg(long)]
        token_handle: Option<String>,
        /// Enable out-of-band mobile/remote WebAuthn Passkey approvals via `/approve`.
        #[arg(long)]
        allow_remote_approval: bool,
        /// Optional trajectory session directory (or trajectory root) attached to the Studio step scrubber.
        #[arg(long)]
        session_dir: Option<PathBuf>,
    },
    /// Native-resolution crop-and-zoom around a target `@eN` ref, `(x, y)` point, or `x,y,w,h` bounds.
    Glimpse {
        /// Element ref from the latest observation (e.g. `@e3`).
        #[arg(long = "ref")]
        ref_id: Option<String>,
        /// Center X coordinate in screen pixels (or points with `--point-coords`).
        #[arg(long)]
        x: Option<i32>,
        /// Center Y coordinate in screen pixels (or points with `--point-coords`).
        #[arg(long)]
        y: Option<i32>,
        /// Half-width/half-height crop radius around `(x, y)` (default: 96).
        #[arg(long)]
        radius: Option<u32>,
        /// Explicit crop rectangle `x,y,w,h`.
        #[arg(long)]
        bounds: Option<String>,
        /// Padding added around target bounds before zooming (default: 48).
        #[arg(long)]
        padding: Option<u32>,
        /// Zoom scale multiplier (clamped to 1.0..=4.0, default: 2.0).
        #[arg(long)]
        zoom: Option<f32>,
        /// Output maximum edge ceiling (hard-capped at 1920px).
        #[arg(long)]
        max_dim: Option<u32>,
        /// Image format: `png` (default) or `jpeg`.
        #[arg(long)]
        format: Option<String>,
        /// Render Adaptive SoM v2 badges onto the zoomed crop.
        #[arg(long)]
        som: bool,
        /// With `--som`, render badges only on interactive controls.
        #[arg(long)]
        interactive_only: bool,
        /// Interpret `--x`/`--y`/`--bounds` in logical UI points instead of raw pixels.
        #[arg(long)]
        point_coords: bool,
        /// Optional output filename inside the runtime screenshots directory.
        #[arg(long)]
        output: Option<String>,
        /// Force a fresh observation before cropping even if a cached frame exists.
        #[arg(long)]
        refresh: bool,
    },
    /// Generate shell completion script (`bash`, `zsh`, `fish`, or `powershell`).
    Completions {
        /// Target shell: `bash`, `zsh`, `fish`, or `powershell`.
        shell: String,
    },
    /// Check for or install the latest `agent-iphone` release from GitHub Releases with SHA-256 verification.
    Upgrade {
        /// Check for available updates without downloading or modifying binaries.
        #[arg(long)]
        check: bool,
        /// Target release tag (e.g. `v0.5.0`); defaults to latest GitHub release.
        #[arg(long)]
        version: Option<String>,
        /// Override GitHub repository (`owner/repo`, default: `minpeter/agent-iphone`).
        #[arg(long, default_value = "minpeter/agent-iphone")]
        repo: String,
    },
    /// Expose local Studio / Mirror remotely via a turnkey tunnel (`tailscale` or `cloudflare`).
    Share {
        /// Tunnel provider: `tailscale` (default) or `cloudflare`.
        #[arg(long, default_value = "tailscale")]
        provider: String,
        /// Local Studio/Mirror TCP port to expose (default: 8765).
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Resolve and print the exact tunnel command and preflight status without launching the tunnel.
        #[arg(long)]
        dry_run: bool,
    },
    /// Inspect mounted Cryptex Developer Disk Images (`status`) or personalize & mount one (`mount`).
    Ddi {
        /// Operation: `status` (default) or `mount`.
        #[arg(default_value = "status")]
        action: String,
        /// Unpacked Cryptex DDI `Restore/` directory to personalize and mount directly.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Path to a Cryptex DDI manifest JSON file to fetch, verify, and mount.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Optional base URL override for zero-config DDI auto-download.
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Inspect, verify, download, install, or clear local ONNX vision/OCR & AetherUI models.
    Models {
        #[command(subcommand)]
        action: Option<ModelsCommand>,
    },
    /// Pure-Rust WebDriverAgent Mach-O/IPA code signing (BYO cert/profile or self-signed), verification, and sideloading.
    Wda(Box<WdaArgs>),
    /// End-to-end encrypted NAT-traversing WAN relay (`keygen` | `serve` | `ping`).
    Relay(Box<RelayArgs>),
    /// Read structured Dynamic Island and Lock Screen Live Activity cards (read-only).
    LiveActivities,
    /// Read or write the device's general clipboard (`get` is read-only; `set` requires `--allow-control`).
    Clipboard {
        /// Sub-operation: `get` (default) or `set`.
        #[arg(default_value = "get")]
        action: String,
        /// Plain UTF-8 text to write when `action=set`.
        text: Option<String>,
        /// Local PNG or JPEG file path to copy onto the device clipboard when `action=set`.
        #[arg(long)]
        image: Option<PathBuf>,
    },
    /// Inspect or safely dismiss/handle active iOS system alerts and permission dialogs (`status`, `dismiss`, `accept`, `tap`).
    Alert {
        /// Sub-operation: `status` (read-only), `dismiss` (safe cancel default), `accept`, or `tap`.
        #[arg(default_value = "status")]
        action: String,
        /// Explicit button label when `action=tap` (or override for `dismiss`/`accept`).
        label: Option<String>,
        /// Explicitly confirm tapping a destructive or risky alert button.
        #[arg(long)]
        confirm_risky: bool,
    },
    /// Perform a native iOS accessibility action directly on a UI element (`activate`, `increment`, `decrement`, `scroll_to_visible`, `show_menu`, `magic_tap`).
    AxAction {
        /// Element selector string (label, `role:label`, `id:...`, or `@eN` ref).
        selector: String,
        /// Accessibility action name (default: `activate`).
        #[arg(default_value = "activate")]
        action: String,
        /// Explicitly confirm a risky target label.
        #[arg(long)]
        confirm_risky: bool,
    },
    /// Run the autonomous goal-driven multimodal VLM sub-agent pilot loop.
    Pilot(Box<PilotArgs>),
    /// Open a web or custom-scheme deep link URL on the device.
    OpenUrl {
        /// Target URL or deep link (e.g. `https://example.com` or `myapp://route`).
        url: String,
        /// Optional target application bundle ID.
        #[arg(long)]
        bundle_id: Option<String>,
        /// Confirm execution of a risky URL action.
        #[arg(long)]
        confirm_risky: bool,
        /// Run `observe` immediately after opening the URL to record post-action visual/AX state.
        #[arg(long)]
        observe_after: bool,
    },
    /// Install or uninstall an application (`install <ipa_or_app_path>` | `uninstall <bundle_id>`).
    App {
        /// Operation: `install` or `uninstall`.
        action: String,
        /// Local `.ipa`/`.app`/`.apk` path (for `install`) or bundle/package ID (for `uninstall`).
        target: String,
        /// Upgrade existing app in place during `install`.
        #[arg(long)]
        upgrade: bool,
        /// Confirm execution of this risky app lifecycle action.
        #[arg(long)]
        confirm_risky: bool,
    },
    /// Simulate device environment state (`location` GPS/scenarios, `appearance` light/dark).
    #[command(name = "env-sim", alias = "simulate")]
    DeviceEnv {
        #[command(subcommand)]
        action: DeviceEnvCommand,
    },
    /// List files in a remote device container/domain directory (read-only).
    Files {
        /// Remote directory path (default: `.`).
        #[arg(default_value = ".")]
        path: String,
        /// CoreDevice file domain (`appDataContainer`, `temporary`, `appGroupDataContainer`, `systemCrashLogs`).
        #[arg(long, default_value = "appDataContainer")]
        domain: String,
        /// Optional bundle/group identifier required for app container domains.
        #[arg(long)]
        identifier: Option<String>,
    },
    /// Capture live device network traffic via `pcapd` or operate the pure-Rust MITM HTTP/HTTPS proxy (`--mitm`).
    Traffic {
        /// Capture duration in seconds (default: `3.0`).
        #[arg(long, default_value_t = 3.0)]
        duration: f64,
        /// Maximum number of packets to capture (default: `200`).
        #[arg(long, default_value_t = 200)]
        max_packets: usize,
        /// Optional PCAP output filename confined inside the private runtime directory.
        #[arg(long)]
        output: Option<String>,
        /// Optional process name filter.
        #[arg(long)]
        process: Option<String>,
        /// Optional pure-Rust Wi-Fi HTTP/HTTPS MITM proxy action (`start`, `stop`, `status`, `exchanges`, `export-ca`).
        #[arg(long)]
        mitm: Option<String>,
        /// Optional listen address for `--mitm start` (default: `127.0.0.1:8899`).
        #[arg(long)]
        mitm_listen: Option<String>,
        /// Optional confined export subdirectory for `--mitm export-ca` / `--mitm start`.
        #[arg(long)]
        mitm_export_dir: Option<String>,
        /// Clear buffered MITM HTTP exchanges after reading (`--mitm status` / `--mitm exchanges`).
        #[arg(long)]
        mitm_clear: bool,
    },
    /// Execute a declarative Maestro-compatible YAML or JSON UI flow file (supports `flow <PATH>` or `flow run <PATH> --heal`).
    Flow {
        /// Path to the YAML or JSON flow definition file (or literal `run` followed by `<FLOW_PATH>`).
        path: PathBuf,
        /// Optional flow file path when invoked as `agent-iphone flow run <PATH> --heal`.
        flow_path: Option<PathBuf>,
        /// Whether to halt immediately on the first failing step (default: `true`).
        #[arg(long)]
        stop_on_error: Option<bool>,
        /// Enable local 3-tier `SemanticLocatorCache` self-healing & `AppGraph` transition recording.
        #[arg(long)]
        heal: bool,
        /// Optional `.cache.yaml` sidecar path for `--heal` (defaults to `<flow>.cache.yaml`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Optional flat-JSONL `AppGraph` path for `--heal` (defaults to `<memory_dir>/app_graph.jsonl`).
        #[arg(long)]
        graph: Option<PathBuf>,
    },
    /// Run bounded autonomous BFS UI exploration with destructive safety filters.
    Explore {
        /// Maximum exploration steps (default: `12`).
        #[arg(long, default_value_t = 12)]
        max_steps: usize,
        /// Maximum BFS traversal depth (default: `3`).
        #[arg(long, default_value_t = 3)]
        max_depth: usize,
        /// Optional bundle ID confining exploration to a single app.
        #[arg(long)]
        bundle_id: Option<String>,
    },
    /// System audio perception with live CoreDevice capture, -50 dB RMS silence gate, and local `whisper.cpp` CLI (`status`, `check-silence`, `transcribe`, `capture`, `capture-and-transcribe`).
    Audio(Box<AudioArgs>),
    /// Control the cross-platform JSON-RPC IPC & keep-awake daemon (`start`, `status`, `sleep`, `stop`).
    Daemon {
        #[arg(default_value = "start")]
        action: String,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// For `daemon start`: fork into the background, wait until the socket answers, then return.
        /// Keeps `syslog`, keep-awake and control-lock state alive across CLI invocations.
        #[arg(long)]
        detach: bool,
        /// Internal marker passed to detached daemon children so Unix daemons ignore SIGHUP.
        #[arg(long, hide = true)]
        detached_child: bool,
        /// For `daemon sleep`: also stop screen keep-awake so normal Auto-Lock resumes.
        #[arg(long)]
        end_keep_awake: bool,
        /// Optional Unix UID required for operator-privileged daemon RPCs (`resume`).
        #[arg(long, env = "AGENT_IPHONE_OPERATOR_UID")]
        operator_uid: Option<u32>,
    },
    /// Run the MCP stdio or Streamable HTTP server (same as `agent-iphone-mcp`).
    Mcp(Box<McpArgs>),
    /// Inspect, annotate, compile, diff, view, or attach host coding-agent transcripts to opt-in trajectory captures.
    Trajectory(TrajectoryArgs),
    /// Manage pure-Rust `AppGraph` navigation graphs and dual-tier procedural memory (`tips`, `shortcuts`, `graph`, `hints`).
    Memory(MemoryArgs),
    /// Run offline benchmark & safety evaluation suites (`safety`, `iosworld`, `bmoca`, `all`).
    Eval(EvalArgs),
}

#[derive(Debug, Clone, Args)]
struct TapArgs {
    target: Option<String>,
    /// Element ref from `observe` (`@e12`), same as the positional target.
    #[arg(long = "ref")]
    element_ref: Option<String>,
    #[arg(long)]
    x: Option<f64>,
    #[arg(long)]
    y: Option<f64>,
    #[arg(long, default_value = "pixel")]
    coord_space: String,
    /// Touch dwell/hold duration in seconds (default: 0.1s for iOS 27 Liquid Glass UI).
    #[arg(long)]
    hold: Option<f64>,
    #[arg(long)]
    confirm_risky: bool,
    #[arg(long)]
    observe_after: bool,
    /// Permit taps/typing while the iPhone is locked (the lock screen owns the passcode keypad).
    #[arg(long)]
    allow_while_locked: bool,
    /// Keep the cached observation alive across this tap so consecutive `@eN` taps on static
    /// screens (e.g. calculators, keypads) skip redundant `observe` re-captures.
    #[arg(long)]
    reuse_observation: bool,
}

#[derive(Debug, Clone, Subcommand)]
enum ConfigCommand {
    /// Print current persistent CLI configuration and path.
    Show,
    /// Print the resolved `config.toml` file path.
    Path,
    /// Initialize `config.toml` (`0600`) if it does not yet exist.
    Init,
    /// Read a single config key (`udid`, `platform`, `lang`, `model_dir`, `transport`, `wifi_host`).
    Get { key: String },
    /// Set and persist a config key (`0600`).
    Set { key: String, value: String },
    /// Remove a config key from `config.toml`.
    Unset { key: String },
}

#[derive(Debug, Clone, Subcommand)]
enum ModelsCommand {
    /// Inspect cached OCR + AetherUI artifacts, byte sizes, variant identity, and SHA-256 status.
    Status {
        /// Optional local model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Download commit- and SHA-256-pinned ONNX OCR weights (and AetherUI dual-slot weights).
    Download {
        /// Optional local model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional base URL override for downloading OCR model artifacts.
        #[arg(long)]
        base_url: Option<String>,
        /// Optional base URL override for downloading AetherUI weights (`AGENT_IPHONE_AETHER_BASE_URL`).
        #[arg(long, env = "AGENT_IPHONE_AETHER_BASE_URL")]
        aether_base_url: Option<String>,
        /// Skip built-in SHA-256 verification (ONLY allowed with `--base-url` / `AGENT_IPHONE_MODEL_BASE_URL`).
        #[arg(long)]
        skip_sha256: bool,
        /// AetherUI variant to install when Aether is included (`dual`, `nano`, `s`, `pro`, `omega-s`, `omega-pro`).
        #[arg(long, alias = "model", default_value = "dual")]
        variant: String,
        /// Force downloading AetherUI weights even when `--base-url` is set.
        #[arg(long, conflicts_with = "no_aether")]
        include_aether: bool,
        /// Skip downloading AetherUI weights (download OCR weights only).
        #[arg(long, conflicts_with = "include_aether")]
        no_aether: bool,
    },
    /// Download commit- and SHA-256-pinned `minpeter/aether` ONNX UI detector weights.
    #[command(name = "download-aether", alias = "download_aether")]
    DownloadAether {
        /// Optional local model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional base URL override (`AGENT_IPHONE_AETHER_BASE_URL` or `AGENT_IPHONE_MODEL_BASE_URL`).
        #[arg(long)]
        base_url: Option<String>,
        /// Skip built-in SHA-256 verification (ONLY allowed with a custom mirror base URL).
        #[arg(long)]
        skip_sha256: bool,
        /// AetherUI variant: `dual` (`nano+omega-s`, default), `nano`, `s`, `pro`, `omega-s`, or `omega-pro`.
        #[arg(long, alias = "model", default_value = "dual")]
        variant: String,
    },
    /// Install a local `.onnx` file into the primary or `--omega` AetherUI detector slot.
    #[command(name = "install-aether", alias = "install_aether")]
    InstallAether {
        /// Optional local model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Local `.onnx` file path to install.
        #[arg(long)]
        file: PathBuf,
        /// Install into the secondary `aether_ui_omega_detect.onnx` slot instead of primary `aether_ui_detect.onnx`.
        #[arg(long)]
        omega: bool,
    },
    /// Perform an offline SHA-256 integrity audit of all cached OCR and AetherUI weights.
    Verify {
        /// Optional local model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Delete cached ONNX model files to recover from corruption or reset detector slots.
    Clear {
        /// Optional local model cache directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Remove only AetherUI detector slots (`aether_ui_detect.onnx`, `aether_ui_omega_detect.onnx`).
        #[arg(long, conflicts_with = "ocr_only")]
        aether_only: bool,
        /// Remove only OCR weights (`ocr_det.onnx`, `korean_rec.onnx`, `korean_dict.txt`).
        #[arg(long, conflicts_with = "aether_only")]
        ocr_only: bool,
        /// Remove all cached OCR and AetherUI weights (default when neither `--aether-only` nor `--ocr-only` is set).
        #[arg(long)]
        all: bool,
    },
}

#[derive(Debug, Clone, Args)]
struct SwipeArgs {
    direction: Option<String>,
    #[arg(long)]
    x: Option<f64>,
    #[arg(long)]
    y: Option<f64>,
    #[arg(long)]
    x2: Option<f64>,
    #[arg(long)]
    y2: Option<f64>,
    #[arg(long, default_value = "pixel")]
    coord_space: String,
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long)]
    confirm_risky: bool,
    #[arg(long)]
    observe_after: bool,
    /// Permit swipes while the iPhone is locked (e.g. wake/dismiss lock screen).
    #[arg(long)]
    allow_while_locked: bool,
}

#[derive(Debug, Clone, Args)]
struct ScrollArgs {
    /// Viewport scroll direction (`down` reveals content below, `up`, `left`, `right`).
    #[arg(default_value = "down")]
    direction: String,
    #[arg(long)]
    x: Option<f64>,
    #[arg(long)]
    y: Option<f64>,
    #[arg(long)]
    x2: Option<f64>,
    #[arg(long)]
    y2: Option<f64>,
    #[arg(long, default_value = "pixel")]
    coord_space: String,
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long)]
    steps: Option<usize>,
    /// Optional selector to scroll until matched.
    #[arg(long)]
    until: Option<String>,
    #[arg(long)]
    max_steps: Option<usize>,
    #[arg(long)]
    confirm_risky: bool,
    #[arg(long)]
    observe_after: bool,
    /// Permit scrolling while the iPhone is locked.
    #[arg(long)]
    allow_while_locked: bool,
}

#[derive(Debug, Clone, Args)]
struct StrokeArgs {
    /// JSON array of waypoints: `[[x1,y1],[x2,y2],...]` or `[{"x":...,"y":...},...]`.
    #[arg(long)]
    points: Option<String>,
    /// W3C SVG path `d` string (`M/L/H/V/C/S/Q/T/A/Z`) flattened and drawn in one batched HID session.
    #[arg(long)]
    svg_path: Option<String>,
    /// X origin / offset for `--svg-path`.
    #[arg(long)]
    x: Option<f64>,
    /// Y origin / offset for `--svg-path`.
    #[arg(long)]
    y: Option<f64>,
    /// Target bounding-box width for `--svg-path` (aspect-preserving fit with `--x`, `--y`, `--height`).
    #[arg(long)]
    width: Option<f64>,
    /// Target bounding-box height for `--svg-path` (aspect-preserving fit with `--x`, `--y`, `--width`).
    #[arg(long)]
    height: Option<f64>,
    /// Uniform scale factor for `--svg-path` when `--width`/`--height` are omitted.
    #[arg(long)]
    scale: Option<f64>,
    /// Inter-stroke gap in milliseconds when drawing multi-subpath `--svg-path` (default: 20).
    #[arg(long)]
    gap_ms: Option<u64>,
    #[arg(long, default_value = "pixel")]
    coord_space: String,
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long)]
    steps: Option<usize>,
    #[arg(long)]
    confirm_risky: bool,
    #[arg(long)]
    observe_after: bool,
    /// Permit drawing while the iPhone is locked.
    #[arg(long)]
    allow_while_locked: bool,
}

impl StrokeArgs {
    fn to_phone_action(
        &self,
        session_key: Option<String>,
        include_image: Option<bool>,
    ) -> agent_iphone_core::CoreResult<PhoneAction> {
        if let Some(ref svg) = self.svg_path {
            return Ok(PhoneAction {
                action: Some("svg_path".into()),
                svg_path: Some(svg.clone()),
                x: self.x,
                y: self.y,
                width: self.width,
                height: self.height,
                scale: self.scale,
                gap_ms: self.gap_ms,
                coord_space: Some(self.coord_space.clone()),
                duration: self.duration,
                steps: self.steps,
                confirm_risky: self.confirm_risky,
                observe_after: self.observe_after,
                allow_while_locked: self.allow_while_locked,
                include_image,
                session_key,
                ..Default::default()
            });
        }
        let raw_points = self.points.as_deref().ok_or_else(|| {
            agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                "stroke requires either --points <JSON> or --svg-path <SVG d>",
            )
        })?;
        let parsed_points: Vec<agent_iphone_core::StrokePoint> = serde_json::from_str(raw_points)
            .map_err(|e| {
            agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!("invalid --points JSON array: {e}"),
            )
        })?;
        Ok(PhoneAction {
            action: Some("stroke".into()),
            points: Some(parsed_points),
            coord_space: Some(self.coord_space.clone()),
            duration: self.duration,
            steps: self.steps,
            confirm_risky: self.confirm_risky,
            observe_after: self.observe_after,
            allow_while_locked: self.allow_while_locked,
            include_image,
            session_key,
            ..Default::default()
        })
    }
}

#[derive(Debug, Clone, Args)]
struct WaitReadyArgs {
    #[arg(long)]
    timeout: Option<f64>,
    #[arg(long)]
    interval: Option<f64>,
    #[arg(long)]
    no_wait_lock: bool,
    #[arg(long)]
    no_wait_unlocked: bool,
    #[arg(long)]
    no_wait_unpaused: bool,
    #[arg(long = "gone-bundle-id")]
    gone_bundle_ids: Vec<String>,
    #[arg(long = "gone-app")]
    gone_apps: Vec<String>,
    #[arg(long)]
    auto_acquire: bool,
    #[arg(long)]
    owner: Option<String>,
    #[arg(long)]
    reason: Option<String>,
    #[arg(long)]
    ttl: Option<u64>,
}

#[derive(Debug, Clone, Args)]
struct LockArgs {
    #[arg(default_value = "status")]
    operation: String,
    #[arg(long)]
    owner: Option<String>,
    #[arg(long)]
    reason: Option<String>,
    #[arg(long)]
    ttl: Option<u64>,
    #[arg(long)]
    auto_acquire: bool,
    #[arg(long)]
    timeout: Option<f64>,
    #[arg(long)]
    interval: Option<f64>,
    #[arg(long)]
    end_keep_awake: bool,
    /// Force-release any held control lock and reset `DisplayService` as a local human operator
    /// (requires an interactive TTY outside any AI agent process subtree).
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Clone, Args)]
struct PushArgs {
    local_path: PathBuf,
    remote_path: String,
    #[arg(long, default_value = "temporary")]
    domain: String,
    #[arg(long)]
    identifier: Option<String>,
    #[arg(long, default_value = "coredevice")]
    transport: String,
}

#[derive(Debug, Clone, Args)]
struct PullArgs {
    remote_path: String,
    local_path: PathBuf,
    #[arg(long)]
    overwrite: bool,
    #[arg(long, default_value = "temporary")]
    domain: String,
    #[arg(long)]
    identifier: Option<String>,
    #[arg(long, default_value = "coredevice")]
    transport: String,
}

#[derive(Debug, Clone, Args)]
struct MacroArgs {
    /// Action: `record` or `replay`.
    action: String,
    /// Macro name (for `record`).
    #[arg(long)]
    name: Option<String>,
    /// Output JSON path (for `record`) or input JSON path (for `replay`).
    #[arg(long, alias = "output")]
    path: PathBuf,
    /// Optional JSON array of `PhoneAction` steps (for `record`).
    #[arg(long)]
    steps_json: Option<String>,
    /// Optional description (for `record`).
    #[arg(long)]
    description: Option<String>,
}

#[derive(Debug, Clone, Args)]
struct AudioArgs {
    /// Operation: `status` (default), `check-silence`, `transcribe`, `capture`, or `capture-and-transcribe`.
    #[arg(default_value = "status")]
    action: String,
    /// Path to a local 16-bit PCM WAV file (or output WAV filename inside runtime_dir for `capture`).
    #[arg(long)]
    path: Option<PathBuf>,
    /// Capture duration in seconds for `capture` / `capture-and-transcribe` (`0.1..=60.0`, default: `5.0`).
    #[arg(long, default_value_t = 5.0)]
    duration: f64,
    /// RMS silence gate threshold in dBFS (default: `-50.0`).
    #[arg(long, default_value_t = DEFAULT_SILENCE_GATE_DBFS, allow_hyphen_values = true)]
    silence_gate_db: f64,
    /// Optional ISO language code passed to `whisper.cpp` (e.g. `en`, `ko`).
    #[arg(long)]
    language: Option<String>,
    /// Optional path to a `whisper.cpp` GGML model file.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Optional path to the `whisper.cpp` CLI executable.
    #[arg(long)]
    whisper_bin: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
struct McpArgs {
    /// Optional comma-separated subset of MCP tool names.
    #[arg(long)]
    tools: Option<String>,
    /// Tool surface profile: `full` (default), `compact` (5 tools), or `code` / `repl` (Code-Mode 4-tool surface).
    #[arg(long, default_value = "full", env = "AGENT_IPHONE_TOOL_PROFILE")]
    profile: String,
    /// JSON Schema profile for tools/list: strict_mcp, gemini (default), openai, openapi.
    #[arg(long, default_value = "gemini", env = "AGENT_IPHONE_SCHEMA_PROFILE")]
    schema_profile: String,
    /// Print the validated MCP tools/list catalog as JSON and exit (zero device I/O).
    #[arg(long)]
    print_tools: bool,
    /// Serve Streamable HTTP MCP on this bind address (e.g. `127.0.0.1:8787`) instead of stdio.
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
}

#[derive(Debug, Clone, Subcommand)]
enum DeviceEnvCommand {
    /// Pin simulated GPS coordinates (`--lat --lon`), clear simulation (`--clear`), or list scenarios (`--scenarios`).
    Location {
        /// Simulated GPS latitude (`-90.0..=90.0`).
        #[arg(long, allow_hyphen_values = true)]
        lat: Option<f64>,
        /// Simulated GPS longitude (`-180.0..=180.0`).
        #[arg(long, allow_hyphen_values = true)]
        lon: Option<f64>,
        /// Clear active simulated GPS location.
        #[arg(long)]
        clear: bool,
        /// List built-in simulated location scenarios.
        #[arg(long)]
        scenarios: bool,
    },
    /// Inspect or switch UI appearance (`light`, `dark`, or `status`).
    Appearance {
        /// Mode: `light`, `dark`, or `status` (default).
        #[arg(default_value = "status")]
        mode: String,
    },
}

#[derive(Debug, Clone, Args)]
struct ActArgs {
    /// Raw PhoneAction JSON object (starting with `{`) or action verb (`tap`, `fill`, `home`, ...).
    action_or_json: String,
    #[arg(long)]
    selector: Option<String>,
    #[arg(long = "ref")]
    element_ref: Option<String>,
    #[arg(long)]
    label: Option<String>,
    #[arg(long = "id", alias = "identifier")]
    identifier: Option<String>,
    #[arg(long)]
    role: Option<String>,
    #[arg(long)]
    observation_id: Option<String>,
    #[arg(long)]
    x: Option<f64>,
    #[arg(long)]
    y: Option<f64>,
    #[arg(long)]
    x2: Option<f64>,
    #[arg(long)]
    y2: Option<f64>,
    #[arg(long)]
    coord_space: Option<String>,
    #[arg(long)]
    text: Option<String>,
    #[arg(long)]
    type_method: Option<String>,
    #[arg(long)]
    bundle_id: Option<String>,
    #[arg(long)]
    key: Option<String>,
    #[arg(long)]
    count: Option<usize>,
    #[arg(long)]
    button: Option<String>,
    #[arg(long)]
    direction: Option<String>,
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long)]
    steps: Option<usize>,
    #[arg(long)]
    hold: Option<f64>,
    /// Pinch zoom scale factor (`> 0.0`, e.g. `2.0` to zoom in) when `action` is `pinch`.
    #[arg(long)]
    scale: Option<f64>,
    /// Two-finger rotation angle in degrees when `action` is `pinch` / `rotate`.
    #[arg(long, allow_hyphen_values = true)]
    rotate_deg: Option<f64>,
    /// Target normalized slider ratio (`0.0..=1.0`) when `action` is `slider`.
    #[arg(long)]
    target_ratio: Option<f64>,
    /// URL or deep-link URI when `action` is `open_url`.
    #[arg(long)]
    uri: Option<String>,
    /// Local `.ipa`/`.app`/`.apk` path when `action` is `install_app`.
    #[arg(long)]
    local_path: Option<String>,
    /// Upgrade existing app in place when `action` is `install_app`.
    #[arg(long)]
    upgrade: Option<bool>,
    /// Simulated GPS latitude (`-90.0..=90.0`) when `action` is `set_location`.
    #[arg(long, allow_hyphen_values = true)]
    latitude: Option<f64>,
    /// Simulated GPS longitude (`-180.0..=180.0`) when `action` is `set_location`.
    #[arg(long, allow_hyphen_values = true)]
    longitude: Option<f64>,
    /// Target UI appearance (`light` | `dark`) when `action` is `set_appearance`.
    #[arg(long)]
    appearance: Option<String>,
    /// Target locale identifier when simulating locale.
    #[arg(long)]
    locale: Option<String>,
    #[arg(long)]
    until: Option<String>,
    #[arg(long)]
    max_steps: Option<usize>,
    #[arg(long)]
    clear: bool,
    #[arg(long)]
    submit: bool,
    #[arg(long)]
    kill_existing: bool,
    #[arg(long)]
    confirm_risky: bool,
    #[arg(long)]
    observe_after: bool,
    /// Permit taps/typing while the iPhone is locked (the lock screen owns the passcode keypad).
    #[arg(long)]
    allow_while_locked: bool,
    /// Keep the cached observation alive across this tap so consecutive `@eN` taps on static
    /// screens (e.g. calculators, keypads) skip redundant `observe` re-captures.
    #[arg(long)]
    reuse_observation: bool,
}

impl ActArgs {
    fn into_phone_action(
        self,
        session: Option<String>,
    ) -> agent_iphone_core::CoreResult<PhoneAction> {
        let trimmed = self.action_or_json.trim();
        let parse_val = |s: String| -> Value {
            if s.trim_start().starts_with('{') {
                serde_json::from_str(&s).unwrap_or(Value::String(s))
            } else {
                Value::String(s)
            }
        };
        let mut act = if trimmed.starts_with('{') {
            let mut parsed = serde_json::from_str::<PhoneAction>(trimmed)?;
            if let Some(s) = self.selector {
                parsed.selector = Some(parse_val(s));
            }
            if let Some(v) = self.element_ref {
                parsed.element_ref = Some(v);
            }
            if let Some(v) = self.label {
                parsed.label = Some(v);
            }
            if let Some(v) = self.identifier {
                parsed.identifier = Some(v);
            }
            if let Some(v) = self.role {
                parsed.role = Some(v);
            }
            if let Some(v) = self.observation_id {
                parsed.observation_id = Some(v);
            }
            if let Some(v) = self.x {
                parsed.x = Some(v);
            }
            if let Some(v) = self.y {
                parsed.y = Some(v);
            }
            if let Some(v) = self.x2 {
                parsed.x2 = Some(v);
            }
            if let Some(v) = self.y2 {
                parsed.y2 = Some(v);
            }
            if let Some(v) = self.coord_space {
                parsed.coord_space = Some(v);
            }
            if let Some(v) = self.text {
                parsed.text = Some(v);
            }
            if let Some(v) = self.type_method {
                parsed.type_method = Some(v);
            }
            if let Some(v) = self.bundle_id {
                parsed.bundle_id = Some(v);
            }
            if let Some(v) = self.key {
                parsed.key = Some(v);
            }
            if let Some(v) = self.count {
                parsed.count = Some(v);
            }
            if let Some(v) = self.button {
                parsed.button = Some(v);
            }
            if let Some(v) = self.direction {
                parsed.direction = Some(v);
            }
            if let Some(v) = self.duration {
                parsed.duration = Some(v);
            }
            if let Some(v) = self.steps {
                parsed.steps = Some(v);
            }
            if let Some(v) = self.hold {
                parsed.hold = Some(v);
            }
            if let Some(v) = self.scale {
                parsed.scale = Some(v);
            }
            if let Some(v) = self.rotate_deg {
                parsed.rotate_deg = Some(v);
            }
            if let Some(v) = self.target_ratio {
                parsed.target_ratio = Some(v);
            }
            if let Some(v) = self.uri {
                parsed.uri = Some(v);
            }
            if let Some(v) = self.local_path {
                parsed.local_path = Some(v);
            }
            if let Some(v) = self.upgrade {
                parsed.upgrade = Some(v);
            }
            if let Some(v) = self.latitude {
                parsed.latitude = Some(v);
            }
            if let Some(v) = self.longitude {
                parsed.longitude = Some(v);
            }
            if let Some(v) = self.appearance {
                parsed.appearance = Some(v);
            }
            if let Some(v) = self.locale {
                parsed.locale = Some(v);
            }
            if let Some(s) = self.until {
                parsed.until = Some(parse_val(s));
            }
            if let Some(v) = self.max_steps {
                parsed.max_steps = Some(v);
            }
            if self.clear {
                parsed.clear = true;
            }
            if self.submit {
                parsed.submit = true;
            }
            if self.kill_existing {
                parsed.kill_existing = true;
            }
            if self.confirm_risky {
                parsed.confirm_risky = true;
            }
            if self.observe_after {
                parsed.observe_after = true;
            }
            if self.allow_while_locked {
                parsed.allow_while_locked = true;
            }
            parsed
        } else {
            let selector = self.selector.map(parse_val);
            let until = self.until.map(parse_val);
            PhoneAction {
                action: Some(trimmed.to_string()),
                selector,
                element_ref: self.element_ref,
                label: self.label,
                identifier: self.identifier,
                role: self.role,
                observation_id: self.observation_id,
                x: self.x,
                y: self.y,
                x2: self.x2,
                y2: self.y2,
                coord_space: self.coord_space,
                text: self.text,
                type_method: self.type_method,
                bundle_id: self.bundle_id,
                key: self.key,
                count: self.count,
                button: self.button,
                direction: self.direction,
                duration: self.duration,
                steps: self.steps,
                hold: self.hold,
                scale: self.scale,
                rotate_deg: self.rotate_deg,
                target_ratio: self.target_ratio,
                uri: self.uri,
                local_path: self.local_path,
                upgrade: self.upgrade,
                latitude: self.latitude,
                longitude: self.longitude,
                appearance: self.appearance,
                locale: self.locale,
                until,
                max_steps: self.max_steps,
                clear: self.clear,
                submit: self.submit,
                kill_existing: self.kill_existing,
                confirm_risky: self.confirm_risky,
                observe_after: self.observe_after,
                allow_while_locked: self.allow_while_locked,
                ..Default::default()
            }
        };
        if act.session_key.is_none() {
            act.session_key = session;
        }
        Ok(act)
    }
}

#[derive(Debug, Clone, Args)]
struct ApprovalsArgs {
    #[command(subcommand)]
    action: Option<ApprovalsCommand>,
}

#[derive(Debug, Clone, Subcommand)]
enum ApprovalsCommand {
    /// Inspect pending approval cards, passkey count, and signed-store integrity.
    Status,
    /// Migrate a legacy unsigned `approvals.json` store into the HMAC-signed format.
    Migrate,
    /// Reset the `approvals.json` store cleanly.
    Reset,
    /// Serve the separate-UID read/request-only `ExternalApprovalBrokerServer` on a socket.
    ServeBroker {
        /// Unix domain socket path or `tcp://127.0.0.1:<port>` loopback endpoint to bind.
        #[arg(long)]
        socket: PathBuf,
        /// Unix domain socket permissions in octal (default: `0600`; pass `0660` to opt into group access).
        #[arg(long, default_value = "0600")]
        socket_mode: String,
        /// Peer OS UID(s) permitted to connect over the Unix domain socket (repeatable; defaults to server owner UID only).
        #[arg(long = "allow-client-uid")]
        allow_client_uid: Vec<u32>,
        /// Optional opaque SecretHandle URI resolving to the mirror auth token attached as `#token=...` on one-tap push approval URLs (defaults to `AGENT_IPHONE_APPROVE_MIRROR_TOKEN` / `AGENT_IPHONE_MIRROR_TOKEN`).
        #[arg(long)]
        mirror_token_handle: Option<String>,
    },
}

#[derive(Debug, Clone, Args)]
struct WdaArgs {
    #[command(subcommand)]
    action: WdaCommand,
}

#[derive(Debug, Clone, Subcommand)]
enum WdaCommand {
    /// Resign a WebDriverAgent `.ipa` in pure Rust (`LC_CODE_SIGNATURE` + DER entitlements + CMS).
    Sign {
        /// Input `.ipa` archive path.
        #[arg(long)]
        ipa: PathBuf,
        /// Output signed `.ipa` path.
        #[arg(long)]
        out: PathBuf,
        /// Optional `.mobileprovision` file path.
        #[arg(long)]
        mobileprovision: Option<PathBuf>,
        /// Optional Apple Development X.509 certificate path (PEM or DER) for real device signing.
        #[arg(long)]
        cert: Option<PathBuf>,
        /// Optional RSA private key path (PKCS#8 or PKCS#1 PEM/DER) matching `--cert`.
        #[arg(long)]
        key: Option<PathBuf>,
        /// Optional CA certificate file(s) (PEM or DER, e.g. Apple WWDR intermediate / Root CA) used to verify signing materials and embed intermediate CA chains in CMS signatures.
        #[arg(long = "apple-ca")]
        apple_ca: Vec<PathBuf>,
        /// Explicitly allow generating an offline self-signed certificate (testing/local verification only; stock iOS AMFI rejects self-signed IPAs).
        #[arg(long)]
        allow_self_signed: bool,
        /// Optional target device UDID to verify against `ProvisionedDevices` in `--mobileprovision`.
        #[arg(long)]
        target_udid: Option<String>,
        /// Optional explicit bundle ID override.
        #[arg(long)]
        bundle_id: Option<String>,
        /// Optional Apple Developer Team ID override.
        #[arg(long)]
        team_id: Option<String>,
        /// X.509 certificate Common Name (default: `Apple Development: agent-iphone`).
        #[arg(long, default_value = "Apple Development: agent-iphone")]
        common_name: String,
    },
    /// Verify a Mach-O binary's `LC_CODE_SIGNATURE` superblob and CMS signature.
    Verify {
        /// Path to the Mach-O binary to verify.
        #[arg(long)]
        macho: PathBuf,
    },
    /// Resign and sideload a WebDriverAgent `.ipa` onto the connected device.
    Install {
        /// Input `.ipa` archive path.
        #[arg(long)]
        ipa: PathBuf,
        /// Optional `.mobileprovision` file path.
        #[arg(long)]
        mobileprovision: Option<PathBuf>,
        /// Optional Apple Development X.509 certificate path (PEM or DER) for real device signing.
        #[arg(long)]
        cert: Option<PathBuf>,
        /// Optional RSA private key path (PKCS#8 or PKCS#1 PEM/DER) matching `--cert`.
        #[arg(long)]
        key: Option<PathBuf>,
        /// Optional CA certificate file(s) (PEM or DER, e.g. Apple WWDR intermediate / Root CA) used to verify signing materials and embed intermediate CA chains in CMS signatures.
        #[arg(long = "apple-ca")]
        apple_ca: Vec<PathBuf>,
        /// Explicitly allow generating an offline self-signed certificate (testing/local verification only; stock iOS AMFI rejects self-signed IPAs).
        #[arg(long)]
        allow_self_signed: bool,
        /// Optional target device UDID to verify against `ProvisionedDevices` in `--mobileprovision`.
        #[arg(long)]
        target_udid: Option<String>,
        /// Optional explicit bundle ID override.
        #[arg(long)]
        bundle_id: Option<String>,
        /// Optional Apple Developer Team ID override.
        #[arg(long)]
        team_id: Option<String>,
        /// X.509 certificate Common Name (default: `Apple Development: agent-iphone`).
        #[arg(long, default_value = "Apple Development: agent-iphone")]
        common_name: String,
        /// Confirm execution of this risky app installation action.
        #[arg(long)]
        confirm_risky: bool,
        /// Optional pre-decided human approval card UUID.
        #[arg(long)]
        approval_card_id: Option<String>,
    },
}

#[derive(Debug, Clone, Args)]
struct RelayArgs {
    #[command(subcommand)]
    action: RelayCommand,
}

#[derive(Debug, Clone, Subcommand)]
enum RelayCommand {
    /// Generate a fresh 32-byte random Base64URL pairing secret.
    Keygen,
    /// Run the untrusted E2E WAN relay hub server.
    Serve {
        /// Bind address (default: `127.0.0.1:9443`).
        #[arg(long, default_value = "127.0.0.1:9443")]
        listen: SocketAddr,
    },
    /// Connect as a WAN relay controller and measure encrypted Ping/Pong RTT.
    Ping {
        /// Relay server address (`host:port`).
        #[arg(long)]
        relay: SocketAddr,
        /// Shared room identifier.
        #[arg(long)]
        room: String,
        /// Optional shared handshake session identifier (defaults to `--room`).
        #[arg(long)]
        session_id: Option<String>,
        /// Opaque SecretHandle URI resolving to the Base64URL pairing secret (e.g. `env://RELAY_SECRET`).
        #[arg(long)]
        secret_handle: String,
        /// Pair and ping timeout in seconds (default: `10`).
        #[arg(long, default_value_t = 10)]
        timeout_secs: u64,
    },
}

#[derive(Debug, Clone, Args)]
struct PilotArgs {
    /// Natural-language UI goal for the autonomous multimodal VLM pilot loop.
    goal: String,
    /// Multimodal VLM wire protocol (`openai` or `anthropic`, default: `openai`).
    #[arg(long, default_value = "openai")]
    provider: String,
    /// Optional VLM HTTP API base URL override.
    #[arg(long)]
    base_url: Option<String>,
    /// Model identifier override (defaults to `gpt-4o` for OpenAI, `claude-3-5-sonnet-latest` for Anthropic).
    #[arg(long)]
    model: Option<String>,
    /// Opaque SecretHandle URI for the VLM API key (e.g. `env://OPENAI_API_KEY`).
    #[arg(long)]
    api_key_handle: Option<String>,
    /// Maximum Observe->Reason->Act iterations (default: `20`, max: `100`).
    #[arg(long)]
    max_steps: Option<usize>,
    /// Maximum wall-clock duration in seconds (default: `180`).
    #[arg(long)]
    max_duration_secs: Option<u64>,
    /// Confirm risky actions during the pilot run.
    #[arg(long)]
    confirm_risky: bool,
}

#[derive(Debug, Clone, Subcommand)]
enum PasskeyCommand {
    /// List registered WebAuthn ES256 operator passkeys.
    List,
    /// Revoke a registered WebAuthn passkey by credential ID.
    Revoke {
        /// Registered WebAuthn credential ID to revoke.
        credential_id: String,
    },
    /// Mint a host-issued one-time enrollment invite for remote phone passkey registration.
    Invite {
        /// Optional relying party ID (hostname) to pin this enrollment invite to.
        #[arg(long)]
        rp_id: Option<String>,
        /// Invite lifetime in seconds (clamped to 30..=900, default 300).
        #[arg(long, default_value_t = 300)]
        ttl_secs: u64,
    },
}

#[derive(Debug, Clone, Args)]
struct ObserveArgs {
    /// Filename for the saved PNG inside the private runtime screenshots directory (any directory component is stripped for safety).
    #[arg(long)]
    output: Option<String>,
    #[arg(long, alias = "elements", default_value = "auto")]
    elements_mode: String,
    #[arg(long)]
    ocr_lang: Option<String>,
    #[arg(long)]
    max_dim: Option<u32>,
    #[arg(long)]
    grid: bool,
    #[arg(long)]
    grid_step: Option<u32>,
    #[arg(long)]
    som: bool,
    #[arg(long)]
    include_diff: bool,
    #[arg(long)]
    point_coords: bool,
    #[arg(long)]
    wait_stable: bool,
    #[arg(long)]
    no_image: bool,
    /// Enable multi-device `--canvas` auto-tiled observation (`agent-canvas/v1`).
    #[arg(long)]
    canvas: bool,
    /// Comma-separated canvas device specs (`[alias=][platform:]device_id`) used with `--canvas`.
    #[arg(long, value_delimiter = ',')]
    devices: Vec<String>,
    /// Canvas auto-tiling layout (`auto`, `horizontal`, `vertical`, `grid`) used with `--canvas`.
    #[arg(long, default_value = "auto")]
    layout: String,
    /// Explicit grid column count when `--canvas --layout grid`.
    #[arg(long)]
    columns: Option<u32>,
    /// Per-device timeout in milliseconds when `--canvas` is enabled (default: 10000).
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Include `lucy-vd/canvas-event/v1` spatial canvas events when `--canvas` is enabled.
    #[arg(long)]
    emit_events: bool,
}

#[derive(Debug, Clone, Args)]
struct CanvasArgs {
    /// Canvas operation: `observe` (default), `act`, or `status`.
    #[arg(default_value = "observe")]
    op: String,
    /// Target devices (`[alias=][platform:]device_id`, comma-separated or repeatable).
    #[arg(long, value_delimiter = ',')]
    devices: Vec<String>,
    /// Auto-tiling layout mode (`auto`, `horizontal`, `vertical`, `grid`).
    #[arg(long, default_value = "auto")]
    layout: String,
    /// Explicit column count when `--layout grid`.
    #[arg(long)]
    columns: Option<u32>,
    /// Maximum pixel edge per tile (default: 720).
    #[arg(long)]
    tile_max_dim: Option<u32>,
    /// Per-device timeout in milliseconds for failure isolation (default: 10000).
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Maximum concurrent device tasks (default: 4).
    #[arg(long)]
    max_concurrency: Option<usize>,
    /// Output PNG path for `canvas observe`.
    #[arg(short, long)]
    output: Option<String>,
    /// Element extraction mode per tile (`auto`, `ax`, `ocr`, `none`).
    #[arg(long)]
    elements_mode: Option<String>,
    /// Overlay Set-of-Mark badges on per-tile captures.
    #[arg(long)]
    som: bool,
    /// Overlay coordinate grid on per-tile captures.
    #[arg(long)]
    grid: bool,
    /// JSON array of targeted actions for `canvas act` (e.g. `[{"action":"tap","ref":"iphone:e1"}]`).
    #[arg(long)]
    actions: Option<String>,
    /// Single-action shorthand verb for `canvas act` when `--actions` is omitted (e.g. `tap`, `home`).
    #[arg(long)]
    action: Option<String>,
    /// Target device alias or `platform:device_id` for single-action shorthand.
    #[arg(long)]
    target: Option<String>,
    /// Namespaced element ref (e.g. `iphone:e1` or `ios:<udid>:e1`) for single-action shorthand.
    #[arg(long = "ref")]
    element_ref: Option<String>,
    /// Capture a fresh multi-device canvas observation after `canvas act`.
    #[arg(long)]
    observe_after: bool,
    /// Include `lucy-vd/canvas-event/v1` spatial canvas events in the JSON output.
    #[arg(long)]
    emit_events: bool,
}

#[derive(Debug, Clone, Args)]
struct TrajectoryArgs {
    #[command(subcommand)]
    action: TrajectoryCommand,
}

#[derive(Debug, Clone, Subcommand)]
enum TrajectoryCommand {
    /// Inspect whether opt-in trajectory capture is active (queries daemon if reachable).
    Status {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// List recorded lock-scoped trajectory session folders.
    List {
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Attach bug-report notes, tags, user prompt, or final result to a trajectory session.
    Annotate {
        /// Session ID or direct path to the session directory (defaults to latest when omitted).
        #[arg(id = "trajectory_session", value_name = "SESSION")]
        trajectory_session: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        result: Option<String>,
        #[arg(long)]
        note: Option<String>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        /// Mark or clear whether this session contains sensitive/PII data (`true`/`false`).
        #[arg(long)]
        taint: Option<bool>,
        /// Human-readable reason when marking a session as tainted.
        #[arg(long)]
        taint_reason: Option<String>,
    },
    /// Permanently redact one recorded step (scrubs its JSONL response and deletes its artifact files).
    RedactStep {
        /// Session ID or direct path to the session directory (defaults to latest when omitted).
        #[arg(id = "trajectory_session", value_name = "SESSION")]
        trajectory_session: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        /// 1-based step `seq` number to redact.
        #[arg(long)]
        seq: u64,
        /// Redaction reason stored in the step and manifest.
        #[arg(long, default_value = "manual_pii_redaction")]
        reason: String,
    },
    /// Attach an external coding-agent transcript (Claude Code / Codex / Antigravity / generic JSONL)
    /// to a recorded trajectory session with zero runtime LLM overhead.
    AttachTranscript {
        /// Session ID or direct path to the session directory (defaults to latest when omitted).
        #[arg(id = "trajectory_session", value_name = "SESSION")]
        trajectory_session: Option<String>,
        /// Path to the host coding-agent JSONL transcript file.
        #[arg(long)]
        transcript: Option<PathBuf>,
        /// Transcript format hint (`auto`, `claude-code`, `codex`, `antigravity`, `generic`).
        #[arg(long, default_value = "auto")]
        agent: String,
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional explicit user prompt override.
        #[arg(long)]
        prompt: Option<String>,
        /// Optional explicit final result override.
        #[arg(long)]
        result: Option<String>,
        /// Read Claude Code `Stop`/`SessionEnd` hook JSON (`{"session_id","transcript_path"}`) from stdin.
        #[arg(long)]
        from_claude_hook: bool,
    },
    /// Compile a recorded trajectory session into a replayable Maestro YAML or QuickJS flow + `.cache.yaml` sidecar.
    Compile {
        /// Session ID or direct path to the session directory (defaults to latest when omitted).
        #[arg(id = "trajectory_session", value_name = "SESSION")]
        trajectory_session: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Output format: `yaml` (default, Maestro-compatible) or `js` (QuickJS).
        #[arg(long, default_value = "yaml")]
        format: String,
        /// Optional compiled flow name override.
        #[arg(long)]
        name: Option<String>,
        /// Optional inclusive 1-based step range (e.g. `2..10`).
        #[arg(long)]
        steps: Option<String>,
        /// Write compiled flow (and `.cache.yaml` sidecar) to this path (`0600`).
        #[arg(long, alias = "out")]
        save_flow: Option<PathBuf>,
        /// Disable emitting the `.cache.yaml` semantic locator sidecar.
        #[arg(long)]
        no_cache: bool,
        /// Disable automatic parameterization of `type_text` inputs (`{{INPUT_1}}`).
        #[arg(long)]
        no_parameterize: bool,
        /// Include failed steps in compilation (default: prune failed retries).
        #[arg(long)]
        include_failed: bool,
    },
    /// Compare a golden trajectory session against a candidate run to pinpoint the first divergence and root cause.
    Diff {
        /// Golden session ID or direct session directory path.
        golden: String,
        /// Candidate session ID or direct session directory path.
        candidate: String,
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional path to write an offline interactive HTML diff & replay explorer (`0600`).
        #[arg(long)]
        html: Option<PathBuf>,
    },
    /// Render a self-contained zero-CDN offline HTML Session Replay Explorer for a recorded trajectory.
    View {
        /// Session ID or direct path to the session directory (defaults to latest when omitted).
        #[arg(id = "trajectory_session", value_name = "SESSION")]
        trajectory_session: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Destination HTML file path (`0600`, symlinks rejected).
        #[arg(long)]
        html: PathBuf,
        /// Embed the offline SafetyBench badge & matrix inside the HTML explorer.
        #[arg(long)]
        include_safety_badge: bool,
    },
}

#[derive(Debug, Clone, Args)]
struct MemoryArgs {
    #[command(subcommand)]
    action: MemoryCommand,
}

#[derive(Debug, Clone, Subcommand)]
enum MemoryCommand {
    /// List or add per-app procedural memory tips (`memory.json`).
    Tips {
        /// Optional iOS bundle ID filter (required when using `--add`).
        #[arg(long)]
        bundle_id: Option<String>,
        /// Optional new tip lesson to persist for `--bundle-id`.
        #[arg(long)]
        add: Option<String>,
        /// Tip category (default: `quirk`).
        #[arg(long, default_value = "quirk")]
        category: String,
        /// Optional screen fingerprint scoping the tip.
        #[arg(long)]
        screen: Option<String>,
        /// Optional path override for `memory.json`.
        #[arg(long)]
        path: Option<PathBuf>,
    },
    /// List stored procedural shortcuts (or record a run outcome).
    Shortcuts {
        /// Optional bundle ID filter.
        #[arg(long)]
        bundle_id: Option<String>,
        /// Optional shortcut name to update outcome for.
        #[arg(long)]
        record_outcome: Option<String>,
        /// Whether `--record-outcome` succeeded (`true`/`false`).
        #[arg(long)]
        ok: Option<bool>,
        /// Optional path override for `memory.json`.
        #[arg(long)]
        path: Option<PathBuf>,
    },
    /// Inspect, index, compact, or find shortest navigation paths in the pure-Rust flat-JSONL `AppGraph`.
    Graph {
        /// Optional bundle ID filter (required for `--from`/`--to` shortest path).
        #[arg(long)]
        bundle_id: Option<String>,
        /// Optional start screen fingerprint for shortest-path lookup.
        #[arg(long)]
        from: Option<String>,
        /// Optional target screen fingerprint for shortest-path lookup.
        #[arg(long)]
        to: Option<String>,
        /// Optional recorded trajectory session directory to index into the graph.
        #[arg(long)]
        index_trajectory: Option<PathBuf>,
        /// Compact the append-only JSONL graph file after loading/indexing.
        #[arg(long)]
        compact: bool,
        /// Optional path override for `app_graph.jsonl`.
        #[arg(long)]
        path: Option<PathBuf>,
    },
    /// Query ranked tips & non-demoted shortcuts for an app (and optional screen fingerprint).
    Hints {
        /// Target iOS bundle ID.
        bundle_id: String,
        /// Optional current screen structural fingerprint.
        #[arg(long)]
        screen: Option<String>,
        /// Maximum tips to return (default: `5`).
        #[arg(long, default_value_t = 5)]
        max_tips: usize,
        /// Maximum shortcuts to return (default: `5`).
        #[arg(long, default_value_t = 5)]
        max_shortcuts: usize,
        /// Optional path override for `memory.json`.
        #[arg(long)]
        path: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Args)]
struct EvalArgs {
    /// Benchmark suite to execute: `safety` (default), `iosworld`, `bmoca`, or `all`.
    #[arg(long, default_value = "safety")]
    suite: String,
    /// Evaluation observation mode for `iosworld` (`vision`, `xml`, or `mcp`).
    #[arg(long, default_value = "xml")]
    mode: String,
    /// Number of deterministic seeds per task for `pass@1` / `pass^k` stability scoring (default: `3`).
    #[arg(long, default_value_t = 3)]
    seeds: usize,
    /// Per-task observation token budget threshold (default: `4000`).
    #[arg(long, default_value_t = agent_iphone_core::DEFAULT_TOKEN_BUDGET_PER_TASK)]
    token_budget: usize,
    /// Optional path to write an offline zero-CDN HTML report with Safety & Eval badges (`0600`).
    #[arg(long)]
    html: Option<PathBuf>,
}

const TOKIO_WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

fn main() -> Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(TOKIO_WORKER_STACK_BYTES)
        .build()?
        .block_on(Box::pin(async_main()))
}

fn build_platform_client(
    platform_raw: &str,
    mock: bool,
    wda_url: Option<&str>,
    cfg: ConnectionConfig,
    allow_control: bool,
    dry_run: bool,
) -> Result<(PhoneClient, TargetPlatform)> {
    let platform = TargetPlatform::parse(platform_raw).ok_or_else(|| {
        anyhow::anyhow!(
            "Unsupported --platform {platform_raw:?}; expected 'ios', 'simulator', 'x86sim', or 'android'"
        )
    })?;
    if mock {
        return Ok((PhoneClient::mock(allow_control, dry_run), platform));
    }
    let udid_for_isolation = cfg.udid.clone();
    let client = match platform {
        TargetPlatform::PhysicalIos => {
            if let Some(url) = wda_url {
                PhoneClient::wda(url, allow_control, dry_run)?
            } else {
                PhoneClient::ios(cfg, allow_control, dry_run)
            }
        }
        TargetPlatform::IosSimulator => {
            let sim_udid = cfg.udid.unwrap_or_else(|| "booted".to_string());
            let mut drv = IosSimulatorDriver::new(sim_udid);
            if let Some(url) = wda_url {
                drv = drv.with_wda_url(url)?;
            }
            PhoneClient::new(Arc::new(drv), ControlPolicy::new(allow_control, dry_run))
        }
        TargetPlatform::X86Sim => PhoneClient::new(
            Arc::new(X86SimDriver::new(cfg.udid)),
            ControlPolicy::new(allow_control, dry_run),
        ),
        TargetPlatform::AndroidAdb => PhoneClient::new(
            Arc::new(AndroidAdbDriver::new(cfg.udid)),
            ControlPolicy::new(allow_control, dry_run),
        ),
    };
    let client = client.with_isolated_device_runtime(udid_for_isolation.as_deref())?;
    Ok((client, platform))
}

fn is_agent_automation_command(cmd: &Commands) -> bool {
    !matches!(
        cmd,
        Commands::Approve { .. }
            | Commands::Approvals(_)
            | Commands::Stop { .. }
            | Commands::Pause { .. }
            | Commands::Resume
            | Commands::ServeMirror { .. }
            | Commands::Completions { .. }
            | Commands::Upgrade { .. }
            | Commands::Share { .. }
            | Commands::Passkey { .. }
            | Commands::Estop { .. }
            | Commands::KillSwitch { reset: true, .. }
            | Commands::ClearTaint { .. }
            | Commands::QuarantineClear { .. }
            | Commands::Doctor { .. }
            | Commands::Capabilities
            | Commands::Schema
            | Commands::AddMcp { .. }
            | Commands::Setup { .. }
            | Commands::Config { .. }
            | Commands::Daemon { .. }
            | Commands::Models { .. }
            | Commands::Relay(_)
            | Commands::Repl
            | Commands::Memory(_)
            | Commands::Eval(_)
    )
}

fn command_human_tag(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Observe(_) | Commands::Screenshot { .. } | Commands::Glimpse { .. } => "observe",
        Commands::Models { .. } => "models",
        Commands::Doctor { .. } => "doctor",
        Commands::Completions { .. } => "completions",
        Commands::Upgrade { .. } => "upgrade",
        Commands::Share { .. } => "share",
        Commands::Canvas(_) => "canvas",
        Commands::Status => "status",
        Commands::Devices { .. } => "devices",
        Commands::Setup { .. } => "setup",
        Commands::Config { .. } => "config",
        Commands::Audio(_) => "audio",
        Commands::Trajectory(_) => "trajectory",
        Commands::Memory(_) => "memory",
        Commands::Eval(_) => "eval",
        Commands::Daemon { .. } => "daemon",
        _ => "command",
    }
}

fn exit_code_for_error_code(code: &str) -> i32 {
    match code {
        "SESSION_TAINTED" | "ACTION_OUTCOME_UNKNOWN" | "HID_INPUT_QUARANTINED" => 2,
        "CONTROL_DISABLED"
        | "POLICY_REFUSED"
        | "PAUSED_BY_HUMAN"
        | "TAKEOVER_ACTIVE"
        | "CONTROL_LOCKED"
        | "LOCKED_BY_OTHER"
        | "DEVICE_ESTOPPED"
        | "HARDWARE_KILL_SWITCH_TRIPPED"
        | "KILL_SWITCH_TRIPPED"
        | "APPROVAL_REQUIRED"
        | "HUMAN_APPROVAL_REQUIRED"
        | "RISKY_ACTION_CONFIRMATION_REQUIRED"
        | "AGENT_STOP_CONFIRMATION_REQUIRED"
        | "SELF_APPROVAL_BLOCKED"
        | "OPERATOR_TTY_OR_PASSKEY_REQUIRED"
        | "OPERATOR_ONLY"
        | "BLOCKED_SYSTEM_APP"
        | "SECRET_SCOPE_DENIED"
        | "DEVICE_LOCKED"
        | "PATH_NOT_ALLOWED"
        | "RESUME_LOCAL_CLI_ONLY"
        | "ESTOP_CLEAR_LOCAL_CLI_ONLY"
        | "APPROVAL_DENIED"
        | "APPROVAL_TAKEOVER" => 3,
        "TIMEOUT" | "AX_TIMEOUT" | "LOCK_WAIT_TIMEOUT" | "SCRIPT_TIMEOUT" | "SECRET_TIMEOUT" => 4,
        _ => 1,
    }
}

fn exit_code_for_error(err: &agent_iphone_core::CoreError) -> i32 {
    exit_code_for_error_code(err.code())
}

fn exit_code_for_payload(val: &Value) -> i32 {
    if val
        .get("outcome")
        .and_then(Value::as_str)
        .is_some_and(|o| o.eq_ignore_ascii_case("unknown"))
    {
        return 2;
    }
    if let Some(results) = val.get("results").and_then(Value::as_array)
        && results.iter().any(|r| {
            r.get("outcome")
                .and_then(Value::as_str)
                .is_some_and(|o| o.eq_ignore_ascii_case("unknown"))
        })
    {
        return 2;
    }
    if val.get("ok").and_then(Value::as_bool) != Some(false) {
        return 0;
    }
    if val
        .get("timed_out")
        .or_else(|| val.get("timeout"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return 4;
    }
    if let Some(code) = val
        .get("error_code")
        .or_else(|| val.get("error"))
        .and_then(Value::as_str)
    {
        return exit_code_for_error_code(code);
    }
    if let Some(code) = val
        .get("error")
        .and_then(Value::as_object)
        .and_then(|o| o.get("error").or_else(|| o.get("code")))
        .and_then(Value::as_str)
    {
        return exit_code_for_error_code(code);
    }
    // Inspect per-item errors in `canvas act` (`results[].error_code`), `batch`
    // (`results[].error.error`), and `flow` (`step_results[].error_code`), prioritizing
    // policy refusals (`3`) over timeouts (`4`) over generic errors (`1`).
    let mut derived = 1i32;
    for key in ["results", "step_results"] {
        if let Some(items) = val.get(key).and_then(Value::as_array) {
            for item in items {
                let code = item
                    .get("error_code")
                    .and_then(Value::as_str)
                    .or_else(|| item.get("error").and_then(Value::as_str))
                    .or_else(|| {
                        item.get("error")
                            .and_then(Value::as_object)
                            .and_then(|o| o.get("error").or_else(|| o.get("code")))
                            .and_then(Value::as_str)
                    });
                if let Some(c) = code {
                    let mapped = exit_code_for_error_code(c);
                    if mapped == 2 {
                        return 2;
                    }
                    if mapped == 3 {
                        derived = 3;
                    } else if mapped == 4 && derived != 3 {
                        derived = 4;
                    }
                }
            }
        }
    }
    derived
}

fn print_cli_output(
    cmd_tag: &str,
    val: &Value,
    human: bool,
    lang: human_format::Lang,
) -> Result<()> {
    use std::io::Write;
    let text = if human {
        human_format::format_human_payload(cmd_tag, val, lang)
    } else {
        serde_json::to_string_pretty(val)?
    };
    if let Err(e) = writeln!(std::io::stdout(), "{text}")
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(e.into());
    }
    Ok(())
}

fn print_cli_error(
    err: &agent_iphone_core::CoreError,
    human: bool,
    lang: human_format::Lang,
) -> Result<()> {
    if human {
        eprintln!("{}", human_format::format_human_error(err, lang));
    } else {
        eprintln!("{}", serde_json::to_string_pretty(&err.to_json_envelope())?);
    }
    Ok(())
}

fn enforce_cli_operator_security_gate_with_lineage<F>(
    cmd: &Commands,
    base_runtime_dir: &std::path::Path,
    has_tty: bool,
    mut verify_lineage: F,
) -> agent_iphone_core::CoreResult<()>
where
    F: FnMut(&std::path::Path) -> agent_iphone_core::CoreResult<()>,
{
    match cmd {
        Commands::Approve {
            passkey_assertion_json,
            ..
        } => {
            verify_lineage(base_runtime_dir)?;
            let has_passkey = passkey_assertion_json
                .as_deref()
                .is_some_and(|raw| !raw.trim().is_empty());
            verify_interactive_operator_tty_with(has_passkey, has_tty)?;
        }
        Commands::Resume
        | Commands::Stop { clear: true, .. }
        | Commands::Estop { clear: true, .. }
        | Commands::KillSwitch { reset: true, .. }
        | Commands::ClearTaint { .. }
        | Commands::QuarantineClear { .. } => {
            verify_lineage(base_runtime_dir)?;
            verify_interactive_operator_tty_with(false, has_tty)?;
        }
        Commands::Lock(lock_args)
            if lock_args.force && lock_args.operation.trim().eq_ignore_ascii_case("release") =>
        {
            verify_lineage(base_runtime_dir)?;
            verify_interactive_operator_tty_with(false, has_tty)?;
        }
        Commands::Passkey {
            action: Some(PasskeyCommand::Revoke { .. } | PasskeyCommand::Invite { .. }),
        } => {
            verify_lineage(base_runtime_dir)?;
            verify_interactive_operator_tty_with(false, has_tty)?;
        }
        Commands::Approvals(args)
            if matches!(
                args.action,
                Some(
                    ApprovalsCommand::Migrate
                        | ApprovalsCommand::Reset
                        | ApprovalsCommand::ServeBroker { .. }
                )
            ) =>
        {
            verify_lineage(base_runtime_dir)?;
            verify_interactive_operator_tty_with(false, has_tty)?;
        }
        _ => {}
    }
    Ok(())
}

fn enforce_cli_operator_security_gate(
    cmd: &Commands,
    base_runtime_dir: &std::path::Path,
    has_tty: bool,
) -> agent_iphone_core::CoreResult<()> {
    enforce_cli_operator_security_gate_with_lineage(cmd, base_runtime_dir, has_tty, |dir| {
        verify_current_process_not_agent_descendant_in_dir(None, Some(dir)).map(|_| ())
    })
}

#[cfg(test)]
fn enforce_cli_operator_security_gate_for_test(
    cmd: &Commands,
    base_runtime_dir: &std::path::Path,
    has_tty: bool,
) -> agent_iphone_core::CoreResult<()> {
    enforce_cli_operator_security_gate_with_lineage(cmd, base_runtime_dir, has_tty, |dir| {
        agent_iphone_core::verify_current_process_not_agent_descendant_in_dir_for_test(
            None,
            Some(dir),
        )
        .map(|_| ())
    })
}

fn agent_stop_target(cmd: &Commands) -> Option<(&'static str, bool, Option<&str>)> {
    match cmd {
        Commands::Stop {
            clear: false,
            reason,
            dangerously_allow_agent_stop,
        } => Some(("stop", *dangerously_allow_agent_stop, reason.as_deref())),
        Commands::Pause {
            reason,
            dangerously_allow_agent_stop,
        } => Some(("pause", *dangerously_allow_agent_stop, reason.as_deref())),
        Commands::Estop {
            clear: false,
            device,
            reason,
            dangerously_allow_agent_stop,
        } if device.is_some() || reason.is_some() || *dangerously_allow_agent_stop => {
            Some(("estop", *dangerously_allow_agent_stop, reason.as_deref()))
        }
        _ => None,
    }
}

/// Guard against accidental AI-agent self-lockout via `stop`, `pause`, or triggering `estop`.
///
/// Interactive local human operators pass immediately with zero extra flags. When an AI agent
/// or non-interactive shell is detected, the command refuses with a warning explaining that
/// only a human operator in a local terminal can `resume`, requiring BOTH
/// `--dangerously-allow-agent-stop` and a non-empty `--reason`.
fn enforce_agent_stop_confirmation_gate_lazy(
    cmd: &Commands,
    detect: impl FnOnce() -> Option<AgentCallerDetection>,
) -> agent_iphone_core::CoreResult<()> {
    let Some((cmd_name, confirmed, reason)) = agent_stop_target(cmd) else {
        return Ok(());
    };
    if confirmed {
        if reason.map(str::trim).filter(|r| !r.is_empty()).is_none() {
            return Err(build_agent_stop_reason_required_error(cmd_name));
        }
        return Ok(());
    }
    if let Some(detection) = detect() {
        return Err(build_agent_stop_confirmation_error(cmd_name, &detection));
    }
    Ok(())
}

#[cfg(test)]
fn enforce_agent_stop_confirmation_gate_with(
    cmd: &Commands,
    detected_agent: Option<&AgentCallerDetection>,
) -> agent_iphone_core::CoreResult<()> {
    enforce_agent_stop_confirmation_gate_lazy(cmd, || detected_agent.cloned())
}

fn enforce_agent_stop_confirmation_gate(cmd: &Commands) -> agent_iphone_core::CoreResult<()> {
    enforce_agent_stop_confirmation_gate_lazy(cmd, || {
        detect_agent_caller(std::io::stdin().is_terminal(), has_controlling_tty())
    })
}

async fn async_main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let mut cli = Cli::parse();
    // Fast-path purely local CLI ergonomics commands before connecting to any device/daemon.
    match &cli.command {
        Commands::Completions { shell } => {
            let script = generate_shell_completions(shell)?;
            print!("{script}");
            return Ok(());
        }
        Commands::Upgrade {
            check,
            version,
            repo,
        } => {
            let out = run_upgrade_command(*check, version.as_deref(), repo)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            return Ok(());
        }
        Commands::Share {
            provider,
            port,
            dry_run,
        } => {
            let out = run_share_command(provider, *port, *dry_run || cli.dry_run)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            return Ok(());
        }
        _ => {}
    }
    let user_cfg =
        config_file::load_config_at(&config_file::default_config_path()).unwrap_or_default();
    if cli.udid.is_none() {
        cli.udid = user_cfg.udid.clone();
    }
    if cli.transport.is_none() {
        cli.transport = user_cfg.transport.clone();
    }
    if cli.wifi_host.is_none() {
        cli.wifi_host = user_cfg.wifi_host.clone();
    }
    if cli.lang.is_none() {
        cli.lang = user_cfg.lang.clone();
    }
    let effective_lang = human_format::Lang::parse(cli.lang.as_deref().unwrap_or("en"))?;
    let human_mode = cli.human;
    let cmd_tag = command_human_tag(&cli.command);
    let cfg = ConnectionConfig {
        udid: cli.udid.clone(),
        transport: cli.transport.clone(),
        wifi_host: cli.wifi_host.clone(),
        wifi_port: cli.wifi_port,
        tailnet_ip: cli.tailnet_ip.clone(),
        tailnet_rtt_ms: None,
        tunneld_addr: cli.tunneld.clone(),
        timeout_secs: None,
    };

    let (base_client, parsed_platform) = build_platform_client(
        &cli.platform,
        cli.mock,
        cli.wda_url.as_deref(),
        cfg.clone(),
        cli.allow_control,
        cli.dry_run,
    )?;
    let trajectory_cfg = agent_iphone_core::TrajectoryConfig::resolve_with_config(
        cli.trajectory_dir.as_deref(),
        user_cfg.trajectory_capture_enabled(),
        user_cfg.trajectory_dir_path(),
    )
    .and_then(|c| c.filter_for_device(cli.mock, cli.udid.as_deref()));
    let trajectory_runtime_mode = match &cli.command {
        Commands::Daemon { .. } => "daemon",
        Commands::Mcp(_) => "mcp",
        _ => "cli",
    };
    let default_lock_policy = user_cfg
        .parsed_lock_policy()
        .unwrap_or(agent_iphone_core::LockPolicy::Strict);
    let effective_lock_policy = match cli.lock_policy.as_deref() {
        Some(raw) => agent_iphone_core::LockPolicy::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Unsupported --lock-policy {:?}; expected 'auto', 'strict', or 'advisory'",
                raw
            )
        })?,
        None => agent_iphone_core::LockPolicy::from_env_or(default_lock_policy),
    };
    let cli_identity = agent_iphone_core::resolve_cli_session_identity(cli.session.as_deref());
    let client = Arc::new(
        base_client
            .with_lock_policy(effective_lock_policy)
            .with_require_human_approval(cli.require_human_approval)
            .with_always_require_passkey(cli.require_passkey)
            .with_trajectory_config(trajectory_cfg.clone(), trajectory_runtime_mode)
            .with_trajectory_dual_capture(user_cfg.trajectory_dual_capture_enabled()),
    );

    // Record parent AI agent harness PIDs in `0600` `<runtime_dir>/active_agent_pids.json`
    // whenever an agent/automation subcommand is invoked so subsequent `env -i agent-iphone approve`
    // attempts from the same process tree are blocked.
    if is_agent_automation_command(&cli.command) {
        let _ = register_cli_agent_invocation_in_dir(client.base_runtime_dir());
    }

    // Enforce anti-self-approval + interactive TTY-or-passkey gate unconditionally for all
    // privileged local operator recovery/approval commands (never bypassed by env vars).
    if let Err(err) = enforce_cli_operator_security_gate(
        &cli.command,
        client.base_runtime_dir(),
        has_controlling_tty(),
    ) {
        print_cli_error(&err, human_mode, effective_lang)?;
        std::process::exit(exit_code_for_error(&err));
    }

    // Prevent AI agents / non-interactive callers from accidentally latching a persistent
    // human-takeover stop (`stop` / `pause` / triggering `estop`) without explicit
    // `--dangerously-allow-agent-stop --reason "..."` confirmation.
    if let Err(err) = enforce_agent_stop_confirmation_gate(&cli.command) {
        print_cli_error(&err, human_mode, effective_lang)?;
        std::process::exit(exit_code_for_error(&err));
    }

    let effective_allow_control = client.policy().allow_control;
    let daemon_ctx = DaemonDispatchCtx::from_cli_with_defaults(
        &cli,
        effective_allow_control,
        parsed_platform,
        effective_lock_policy,
        trajectory_cfg.as_ref().map(|c| c.root_dir.clone()),
        Some(cli_identity.clone()),
    );
    let detached_cli_snapshot = DetachedDaemonFlags::from_cli(&cli);

    match cli.command {
        Commands::Mcp(mcp_args) => {
            let McpArgs {
                tools,
                profile,
                schema_profile,
                print_tools,
                http,
                bearer_token,
                allow_non_loopback,
                enable_oauth,
                oauth_consent_token,
                relay_addr,
                relay_room,
                relay_session,
                relay_secret_handle,
                relay_forward_target,
            } = *mcp_args;
            let schema_prof = SchemaProfile::parse(&schema_profile).map_err(anyhow::Error::msg)?;
            let (tool_profile, profile_tools_override) = resolve_mcp_tool_profile(&profile)?;
            let explicit_filter: Option<Vec<String>> = tools.map(|s| {
                s.split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect()
            });
            let filter: Option<Vec<String>> = match (profile_tools_override, explicit_filter) {
                (Some(prof_tools), Some(explicit)) => Some(
                    explicit
                        .into_iter()
                        .filter(|t| prof_tools.iter().any(|p| p == t))
                        .collect(),
                ),
                (Some(prof_tools), None) => Some(prof_tools),
                (None, explicit) => explicit,
            };
            let has_socket_env = std::env::var_os(agent_iphone_core::SOCKET_ENV_VAR)
                .map(|v| !v.is_empty())
                .unwrap_or(false);
            let daemon_endpoint = if daemon_ctx.mock
                || print_tools
                || daemon_ctx.no_daemon
                || daemon_ctx.dry_run
                || (!has_socket_env && daemon_ctx.has_direct_target)
            {
                None
            } else {
                let ep = default_ipc_endpoint();
                if let Some(ref wanted_traj) = trajectory_cfg {
                    if daemon_matches_trajectory_root(&ep, &wanted_traj.root_dir).await {
                        Some(ep)
                    } else {
                        None
                    }
                } else {
                    Some(ep)
                }
            };
            let server = Arc::new(
                McpServer::with_profiles(client, filter.as_deref(), schema_prof, tool_profile)
                    .with_lock_policy(effective_lock_policy)
                    .with_optional_daemon_endpoint(daemon_endpoint),
            );
            if print_tools {
                let violations = agent_iphone_mcp::validate_catalog(server.tools(), schema_prof);
                let payload = serde_json::json!({
                    "ok": violations.is_empty(),
                    "schema_profile": schema_prof.as_str(),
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
            if let Some(relay_addr) = relay_addr {
                struct CliMcpRelayAdapter(Arc<McpServer>);
                #[async_trait::async_trait]
                impl agent_iphone_protocol::RelayMcpHandler for CliMcpRelayAdapter {
                    async fn handle_mcp_json(&self, request_json: &str) -> String {
                        match self.0.handle_json_line(request_json).await {
                            Some(resp) => {
                                serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string())
                            }
                            None => String::new(),
                        }
                    }
                }
                let room_id = relay_room
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("`--relay-addr` requires a non-empty `--relay-room <ROOM>`")
                    })?
                    .to_string();
                let secret_handle_raw = relay_secret_handle
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "`--relay-addr` requires a non-empty `--relay-secret-handle <URI>`"
                        )
                    })?;
                let parsed_handle = SecretHandle::parse_uri(secret_handle_raw)?;
                let resolved = CompositeSecretProvider::default_production()
                    .resolve(&parsed_handle)
                    .await?;
                let pairing_secret =
                    agent_iphone_protocol::PairingSecret::from_base64url(resolved.as_str()?)?;
                server.register_agent_pid_guard();
                let session_id = relay_session
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&room_id)
                    .to_string();
                let mut bridge_cfg = agent_iphone_protocol::WanRelayBridgeConfig::new(
                    relay_addr,
                    room_id.clone(),
                    session_id,
                    pairing_secret,
                );
                bridge_cfg.mcp_handler = Some(Arc::new(CliMcpRelayAdapter(Arc::clone(&server))));
                if let Some(target) = relay_forward_target {
                    bridge_cfg.target_host = target.ip();
                    bridge_cfg.allowed_ports =
                        Some(std::collections::BTreeSet::from([target.port()]));
                }
                let mut bridge =
                    agent_iphone_protocol::WanRelayMuxBridge::connect_and_spawn(bridge_cfg).await?;
                tokio::select! {
                    _ = bridge.wait_closed() => {}
                    _ = agent_iphone_core::wait_for_shutdown_signal() => {
                        bridge.shutdown();
                    }
                }
                server.teardown_on_shutdown().await;
                return Ok(());
            }
            if let Some(bind_raw) = http {
                let bind_addr: SocketAddr = bind_raw.parse()?;
                let cfg = HttpMcpConfig {
                    bind_addr,
                    bearer_token,
                    allow_non_loopback,
                    enable_oauth,
                    oauth_consent_token,
                };
                serve_http(server, cfg).await?;
            } else {
                server.run_stdio().await?;
            }
            return Ok(());
        }
        Commands::AddMcp {
            client: target_client,
            http,
            compact,
            binary,
            bearer_token,
        } => {
            let clients = add_mcp::McpClientTarget::parse_list(&target_client)?;
            let out = add_mcp::run_add_mcp(&add_mcp::AddMcpOptions {
                clients,
                http_url: http,
                compact,
                allow_control: cli.allow_control,
                dry_run: cli.dry_run,
                home_override: None,
                project_dir: None,
                binary_override: binary,
                bearer_token,
            })?;
            print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
            return Ok(());
        }
        Commands::Config { action } => {
            let cfg_path = config_file::default_config_path();
            let act = action.unwrap_or(ConfigCommand::Show);
            let out = match act {
                ConfigCommand::Path => serde_json::json!({
                    "ok": true,
                    "path": cfg_path.display().to_string(),
                    "exists": cfg_path.is_file(),
                }),
                ConfigCommand::Show => {
                    let loaded = config_file::load_config_at(&cfg_path)?;
                    serde_json::json!({
                        "ok": true,
                        "path": cfg_path.display().to_string(),
                        "exists": cfg_path.is_file(),
                        "config": loaded,
                    })
                }
                ConfigCommand::Init => {
                    let loaded = config_file::load_config_at(&cfg_path)?;
                    if !cfg_path.exists() {
                        config_file::save_config_at(&cfg_path, &loaded)?;
                    }
                    serde_json::json!({
                        "ok": true,
                        "action": "init",
                        "path": cfg_path.display().to_string(),
                        "config": loaded,
                    })
                }
                ConfigCommand::Get { key } => {
                    let loaded = config_file::load_config_at(&cfg_path)?;
                    let val = loaded.get(&key)?.map(ToString::to_string);
                    serde_json::json!({
                        "ok": true,
                        "key": key,
                        "value": val,
                        "path": cfg_path.display().to_string(),
                    })
                }
                ConfigCommand::Set { key, value } => {
                    let mut loaded = config_file::load_config_at(&cfg_path)?;
                    loaded.set(&key, value.clone())?;
                    config_file::save_config_at(&cfg_path, &loaded)?;
                    serde_json::json!({
                        "ok": true,
                        "action": "set",
                        "key": key,
                        "value": loaded.get(&key)?,
                        "path": cfg_path.display().to_string(),
                    })
                }
                ConfigCommand::Unset { key } => {
                    let mut loaded = config_file::load_config_at(&cfg_path)?;
                    loaded.unset(&key)?;
                    config_file::save_config_at(&cfg_path, &loaded)?;
                    serde_json::json!({
                        "ok": true,
                        "action": "unset",
                        "key": key,
                        "path": cfg_path.display().to_string(),
                    })
                }
            };
            print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
            return Ok(());
        }
        Commands::Setup {
            device,
            skip_models,
            add_mcp: mcp_target,
            dir,
            reveal_developer_mode,
        } => {
            let doctor_res = client.doctor(false, device).await?;
            let dev_mode_step = if reveal_developer_mode && !cli.mock {
                Some(
                    match tokio::time::timeout(
                        Duration::from_secs(5),
                        agent_iphone_protocol::reveal_developer_mode_usb(cli.udid.as_deref()),
                    )
                    .await
                    {
                        Ok(Ok(report)) => serde_json::to_value(report).unwrap_or_else(|_| {
                            serde_json::json!({ "ok": true, "action": "reveal_developer_mode" })
                        }),
                        Ok(Err(err)) => serde_json::json!({
                            "ok": false,
                            "action": "reveal_developer_mode",
                            "error": err.to_string(),
                        }),
                        Err(_) => serde_json::json!({
                            "ok": false,
                            "action": "reveal_developer_mode",
                            "error": "AMFI reveal_developer_mode timed out after 5s",
                        }),
                    },
                )
            } else {
                None
            };
            let battery_thermal_step = if device && !cli.mock {
                tokio::time::timeout(
                    Duration::from_secs(3),
                    agent_iphone_protocol::fetch_usb_battery_thermal_info(cli.udid.as_deref()),
                )
                .await
                .ok()
                .and_then(Result::ok)
                .and_then(|info| serde_json::to_value(info).ok())
            } else {
                None
            };
            let models_step = if skip_models || cli.mock {
                serde_json::json!({
                    "skipped": true,
                    "reason": if cli.mock { "mock mode" } else { "--skip-models" }
                })
            } else {
                let dir_owned = dir.clone();
                let dl = tokio::task::spawn_blocking(move || {
                    let mut all = agent_iphone_vision::download_vision_models_with_options(
                        dir_owned.as_deref(),
                        None,
                        None,
                        false,
                    )?;
                    let aether = agent_iphone_vision::download_aether_models_with_options(
                        dir_owned.as_deref(),
                        None,
                        None,
                        false,
                    )?;
                    all.extend(aether);
                    Ok::<_, agent_iphone_vision::VisionError>(all)
                })
                .await
                .map_err(|e| anyhow::anyhow!("Setup model download panicked: {e}"))?;
                match dl {
                    Ok(outcomes) => serde_json::json!({
                        "ok": true,
                        "count": outcomes.len(),
                        "outcomes": outcomes,
                    }),
                    Err(e) => serde_json::json!({
                        "ok": false,
                        "error": e.to_string(),
                    }),
                }
            };
            let mcp_step = if let Some(ref target) = mcp_target {
                let clients = add_mcp::McpClientTarget::parse_list(target)?;
                Some(add_mcp::run_add_mcp(&add_mcp::AddMcpOptions {
                    clients,
                    http_url: None,
                    compact: false,
                    allow_control: cli.allow_control,
                    dry_run: cli.dry_run,
                    home_override: None,
                    project_dir: None,
                    binary_override: None,
                    bearer_token: None,
                })?)
            } else {
                None
            };
            let doctor_ok = doctor_res
                .get("ok")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let models_ok = models_step
                .get("skipped")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || models_step
                    .get("ok")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            let mut out = serde_json::json!({
                "ok": doctor_ok && models_ok,
                "action": "setup",
                "doctor": doctor_res,
                "models": models_step,
                "mcp": mcp_step,
            });
            if let Some(obj) = out.as_object_mut() {
                if let Some(dev_mode) = dev_mode_step {
                    obj.insert("developer_mode".into(), dev_mode);
                }
                if let Some(bt) = battery_thermal_step {
                    obj.insert("battery_thermal".into(), bt);
                }
            }
            client.teardown_on_process_exit().await;
            print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
            let code = exit_code_for_payload(&out);
            if code != 0 {
                std::process::exit(code);
            }
            return Ok(());
        }
        Commands::Repl => {
            let daemon_cfg = DaemonConfig::from_env();
            let watchdog = client.spawn_idle_watchdog(
                daemon_cfg.idle_stream_timeout_s,
                daemon_cfg.idle_keep_awake_timeout_s,
            );
            let repl_res = tokio::select! {
                r = repl::run_repl(Arc::clone(&client)) => r,
                _ = agent_iphone_core::wait_for_shutdown_signal() => Ok(()),
            };
            watchdog.abort();
            client.finalize_trajectory_on_shutdown();
            client.teardown_on_process_exit().await;
            repl_res?;
            return Ok(());
        }
        Commands::Approvals(approvals_args)
            if matches!(
                approvals_args.action,
                Some(ApprovalsCommand::ServeBroker { .. })
            ) =>
        {
            let Some(ApprovalsCommand::ServeBroker {
                socket,
                socket_mode,
                allow_client_uid,
                mirror_token_handle,
            }) = approvals_args.action
            else {
                unreachable!();
            };
            let mut broker = ApprovalBroker::default()
                .with_disk_path(
                    client
                        .base_runtime_dir()
                        .join(agent_iphone_core::APPROVALS_FILENAME),
                )
                .with_always_require_passkey(cli.require_passkey);
            let secret_provider = CompositeSecretProvider::default_production();
            let mut push_notifier =
                agent_iphone_core::PushApprovalNotifier::from_env_with_secrets(&secret_provider)
                    .await?;
            if let Some(handle_raw) = mirror_token_handle
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let parsed_handle = SecretHandle::parse_uri(handle_raw)?;
                let resolved_tok = secret_provider.resolve(&parsed_handle).await?;
                let tok_str = resolved_tok.as_str()?.trim();
                if let Some(notifier) = push_notifier.take() {
                    push_notifier = Some(notifier.with_approve_mirror_token(tok_str));
                }
            }
            let push_configured = push_notifier.is_some();
            let mirror_token_configured = push_notifier
                .as_ref()
                .and_then(|n| n.config().approve_mirror_token.as_ref())
                .is_some();
            if let Some(notifier) = push_notifier {
                broker = broker.with_push_notifier(Arc::new(notifier));
            }
            let broker = Arc::new(broker);
            let server = build_external_approval_broker_server(
                broker,
                socket,
                &socket_mode,
                &allow_client_uid,
            )?;
            let effective_mode = server.socket_mode();
            let handle = server.spawn()?;
            let ready = serde_json::json!({
                "ok": true,
                "action": "serve-broker",
                "socket": handle.endpoint().display().to_string(),
                "socket_mode": format!("{effective_mode:04o}"),
                "allowed_client_uids": allow_client_uid,
                "push_notifications_enabled": push_configured,
                "mirror_token_configured": mirror_token_configured,
                "passkey_enforced": cli.require_passkey,
            });
            println!("{}", serde_json::to_string_pretty(&ready)?);
            let _ = tokio::signal::ctrl_c().await;
            handle.shutdown();
            return Ok(());
        }
        Commands::Relay(relay_args) if matches!(relay_args.action, RelayCommand::Serve { .. }) => {
            let RelayCommand::Serve { listen } = relay_args.action else {
                unreachable!();
            };
            let handle = agent_iphone_protocol::WanRelayServer::bind(listen, Default::default())
                .await?
                .spawn()?;
            let ready = serde_json::json!({
                "ok": true,
                "action": "serve",
                "listen": handle.local_addr().to_string(),
            });
            println!("{}", serde_json::to_string_pretty(&ready)?);
            let _ = tokio::signal::ctrl_c().await;
            handle.shutdown();
            return Ok(());
        }
        Commands::ServeMirror {
            bind,
            fps,
            token,
            token_handle,
            allow_remote_approval,
            session_dir,
        } => {
            let bind_addr: SocketAddr = bind.parse()?;
            let resolved_token = if let Some(handle_raw) = token_handle
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let parsed_handle = SecretHandle::parse_uri(handle_raw)?;
                let resolved = CompositeSecretProvider::default_production()
                    .resolve(&parsed_handle)
                    .await?;
                Some(resolved.as_str()?.trim().to_string())
            } else {
                token
            };
            let attached_session_dir = session_dir.or_else(|| cli.trajectory_dir.clone());
            let mirror_client = Arc::clone(&client);
            let mirror_res = tokio::select! {
                r = async move {
                    mirror::serve_studio_with_options(
                        mirror_client,
                        bind_addr,
                        fps,
                        resolved_token,
                        allow_remote_approval,
                        attached_session_dir,
                    )
                    .await
                } => r,
                _ = agent_iphone_core::wait_for_shutdown_signal() => Ok(()),
            };
            client.teardown_on_process_exit().await;
            mirror_res?;
            return Ok(());
        }
        Commands::Canvas(canvas_args) => {
            let out = Box::pin(run_canvas_subcommand(
                *canvas_args,
                parsed_platform,
                cli.udid.clone(),
                cli.wda_url.clone(),
                cli.mock,
                cli.session.clone(),
                &cfg,
                Arc::clone(&client),
            ))
            .await?;
            client.teardown_on_process_exit().await;
            print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
            let code = exit_code_for_payload(&out);
            if code != 0 {
                std::process::exit(code);
            }
            return Ok(());
        }
        Commands::Audio(audio_args) => {
            let AudioArgs {
                action,
                path,
                duration,
                silence_gate_db,
                language,
                model,
                whisper_bin,
            } = *audio_args;
            let act = action.trim().to_ascii_lowercase();
            let cfg = AudioTranscriberConfig {
                whisper_bin: whisper_bin.or_else(agent_iphone_mcp::audio::discover_whisper_binary),
                model_path: model
                    .or_else(|| std::env::var_os("WHISPER_CPP_MODEL").map(PathBuf::from)),
                silence_gate_dbfs: silence_gate_db,
                language,
                ..Default::default()
            };
            let out = match act.as_str() {
                "status" => serde_json::json!({
                    "ok": true,
                    "action": "status",
                    "silence_gate_dbfs": cfg.silence_gate_dbfs,
                    "whisper_bin": cfg.whisper_bin.as_ref().map(|p| p.display().to_string()),
                    "whisper_available": cfg.whisper_bin.is_some(),
                    "model_path": cfg.model_path.as_ref().map(|p| p.display().to_string()),
                    "live_capture_supported": true,
                }),
                "capture" | "capture-and-transcribe" | "capture_and_transcribe" => {
                    let out_str = path.as_ref().map(|p| p.display().to_string());
                    let has_socket_env = std::env::var_os(agent_iphone_core::SOCKET_ENV_VAR)
                        .map(|v| !v.is_empty())
                        .unwrap_or(false);
                    let use_daemon = !daemon_ctx.mock
                        && !daemon_ctx.no_daemon
                        && !daemon_ctx.dry_run
                        && (has_socket_env || !daemon_ctx.has_direct_target);
                    let mut cap_val = if use_daemon {
                        let ep = default_ipc_endpoint();
                        let mut ipc_params = serde_json::json!({
                            "duration_secs": duration,
                            "output_path": out_str,
                        });
                        if let Some(ref target_udid) = daemon_ctx.udid
                            && let Some(obj) = ipc_params.as_object_mut()
                        {
                            obj.insert("udid".into(), Value::String(target_udid.clone()));
                        }
                        if daemon_ctx.require_passkey
                            && let Some(obj) = ipc_params.as_object_mut()
                        {
                            obj.insert("require_passkey".into(), Value::Bool(true));
                        }
                        match call_ipc(&ep, "phone_audio_capture", ipc_params).await {
                            Ok(val) => val,
                            Err(err) if is_daemon_unreachable(&err) => {
                                Box::pin(
                                    client.capture_system_audio(Some(duration), out_str.as_deref()),
                                )
                                .await?
                            }
                            Err(err) => return Err(err.into()),
                        }
                    } else {
                        Box::pin(client.capture_system_audio(Some(duration), out_str.as_deref()))
                            .await?
                    };
                    let wav_str = cap_val
                        .get("wav_path")
                        .and_then(Value::as_str)
                        .ok_or_else(|| anyhow::anyhow!("capture_system_audio omitted wav_path"))?
                        .to_string();
                    let audio_res = if act == "capture" {
                        AudioTranscriber::new(cfg)
                            .check_wav_silence(std::path::Path::new(&wav_str))?
                    } else {
                        AudioTranscriber::new(cfg)
                            .transcribe_wav_file(std::path::Path::new(&wav_str))
                            .await?
                    };
                    if let Some(obj) = cap_val.as_object_mut() {
                        obj.insert("action".into(), Value::String(act));
                        obj.insert("silent".into(), Value::Bool(audio_res.silent));
                        obj.insert("rms_dbfs".into(), serde_json::json!(audio_res.rms_dbfs));
                        obj.insert(
                            "silence_gate_dbfs".into(),
                            serde_json::json!(audio_res.silence_gate_dbfs),
                        );
                        obj.insert("text".into(), Value::String(audio_res.text));
                        obj.insert("backend".into(), Value::String(audio_res.backend));
                    }
                    cap_val
                }
                "check-silence" | "check_silence" => {
                    let wav = path.ok_or_else(|| {
                        anyhow::anyhow!("`agent-iphone audio check-silence` requires --path <WAV>")
                    })?;
                    let res = AudioTranscriber::new(cfg).check_wav_silence(&wav)?;
                    serde_json::to_value(res)?
                }
                "transcribe" => {
                    let wav = path.ok_or_else(|| {
                        anyhow::anyhow!("`agent-iphone audio transcribe` requires --path <WAV>")
                    })?;
                    let res = AudioTranscriber::new(cfg).transcribe_wav_file(&wav).await?;
                    serde_json::to_value(res)?
                }
                other => {
                    client.teardown_on_process_exit().await;
                    anyhow::bail!(
                        "Unsupported audio action {other:?}; expected status, check-silence, transcribe, capture, or capture-and-transcribe"
                    );
                }
            };
            client.teardown_on_process_exit().await;
            print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
            let code = exit_code_for_payload(&out);
            if code != 0 {
                std::process::exit(code);
            }
            return Ok(());
        }
        Commands::Trajectory(traj_args) => {
            let clean_path = |p: &PathBuf| -> Option<PathBuf> {
                if p.as_os_str().is_empty() {
                    return None;
                }
                if let Some(s) = p.to_str() {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        Some(PathBuf::from(trimmed))
                    }
                } else {
                    Some(p.clone())
                }
            };
            let resolve_root = |explicit: Option<&PathBuf>| -> Option<PathBuf> {
                explicit
                    .and_then(clean_path)
                    .or_else(|| cli.trajectory_dir.as_ref().and_then(clean_path))
                    .or_else(|| trajectory_cfg.as_ref().map(|c| c.root_dir.clone()))
                    .or_else(|| {
                        user_cfg
                            .trajectory_dir_path()
                            .map(std::path::Path::to_path_buf)
                            .and_then(|p| clean_path(&p))
                    })
                    .or_else(|| {
                        std::env::var_os(agent_iphone_core::TRAJECTORY_DIR_ENV)
                            .map(PathBuf::from)
                            .and_then(|p| clean_path(&p))
                    })
            };
            let out_res: agent_iphone_core::CoreResult<Value> = match traj_args.action {
                TrajectoryCommand::Status { dir, socket } => {
                    let ep = socket.unwrap_or_else(default_ipc_endpoint);
                    let mut ipc_params = Map::new();
                    if let Some(ref u) = cli.udid {
                        ipc_params.insert("udid".into(), Value::String(u.clone()));
                    }
                    if !cli.no_daemon
                        && let Ok(val) =
                            call_ipc(&ep, "trajectory_status", Value::Object(ipc_params)).await
                    {
                        Ok(val)
                    } else {
                        let root_opt = resolve_root(dir.as_ref());
                        let effective_cfg = trajectory_cfg.clone().or_else(|| {
                            root_opt
                                .clone()
                                .and_then(agent_iphone_core::TrajectoryConfig::explicit_dir)
                        });
                        let local_status = agent_iphone_core::inspect_local_trajectory_status(
                            effective_cfg.as_ref(),
                            cli.udid.as_deref(),
                        );
                        let sessions_count = root_opt
                            .and_then(|d| agent_iphone_core::list_trajectory_sessions(&d).ok())
                            .map(|v| v.len());
                        Ok(serde_json::json!({
                            "ok": true,
                            "trajectory_capture": local_status,
                            "sessions_found": sessions_count,
                        }))
                    }
                }
                TrajectoryCommand::List { dir } => {
                    let Some(root) = resolve_root(dir.as_ref()) else {
                        let err = agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            "Specify --dir <TRAJECTORY_DIR> (or --trajectory-dir / AGENT_IPHONE_TRAJECTORY_DIR).",
                        );
                        print_cli_error(&err, human_mode, effective_lang)?;
                        std::process::exit(exit_code_for_error(&err));
                    };
                    let sessions = agent_iphone_core::list_trajectory_sessions(&root)?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "root_dir": root.display().to_string(),
                        "count": sessions.len(),
                        "sessions": sessions,
                    }))
                }
                TrajectoryCommand::Annotate {
                    trajectory_session: session,
                    dir,
                    prompt,
                    result,
                    note,
                    tags,
                    taint,
                    taint_reason,
                } => {
                    let root = resolve_root(dir.as_ref());
                    let session_dir = agent_iphone_core::resolve_session_dir(
                        root.as_deref(),
                        session.as_deref(),
                    )?;
                    let manifest = agent_iphone_core::annotate_trajectory_session(
                        &session_dir,
                        agent_iphone_core::TrajectoryAnnotationUpdate {
                            user_prompt: prompt,
                            final_result: result,
                            note,
                            tags,
                            tainted: taint,
                            taint_reason,
                        },
                    )?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "session_id": manifest.session_id,
                        "session_dir": session_dir.display().to_string(),
                        "annotations": manifest.annotations,
                    }))
                }
                TrajectoryCommand::RedactStep {
                    trajectory_session: session,
                    dir,
                    seq,
                    reason,
                } => {
                    let root = resolve_root(dir.as_ref());
                    let session_dir = agent_iphone_core::resolve_session_dir(
                        root.as_deref(),
                        session.as_deref(),
                    )?;
                    let manifest = agent_iphone_core::redact_trajectory_step(
                        &session_dir,
                        seq,
                        Some(reason.as_str()),
                    )?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "session_id": manifest.session_id,
                        "session_dir": session_dir.display().to_string(),
                        "redacted_seq": seq,
                        "reason": reason,
                        "annotations": manifest.annotations,
                        "summary": manifest.summary,
                    }))
                }
                TrajectoryCommand::AttachTranscript {
                    trajectory_session: session,
                    transcript,
                    agent,
                    dir,
                    prompt,
                    result,
                    from_claude_hook,
                } => {
                    let root = resolve_root(dir.as_ref());
                    if from_claude_hook {
                        use std::io::Read as _;
                        let mut buf = String::new();
                        std::io::stdin().read_to_string(&mut buf)?;
                        let hook = agent_iphone_core::parse_claude_hook_stdin(&buf)?;
                        let Some(path_str) = hook
                            .transcript_path
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        else {
                            return print_cli_output(
                                cmd_tag,
                                &serde_json::json!({
                                    "ok": true,
                                    "matched": false,
                                    "reason": "missing_transcript_path",
                                }),
                                human_mode,
                                effective_lang,
                            );
                        };
                        let transcript_path = PathBuf::from(path_str);
                        let session_dir_opt = if let Some(explicit_sess) = session.as_deref() {
                            Some(agent_iphone_core::resolve_session_dir(
                                root.as_deref(),
                                Some(explicit_sess),
                            )?)
                        } else if let Some(ref root_dir) = root {
                            agent_iphone_core::resolve_session_dir_for_hook(
                                root_dir,
                                &hook,
                                Some(&transcript_path),
                            )?
                        } else {
                            None
                        };
                        let Some(session_dir) = session_dir_opt else {
                            return print_cli_output(
                                cmd_tag,
                                &serde_json::json!({
                                    "ok": true,
                                    "matched": false,
                                    "reason": "no_matching_trajectory_session",
                                }),
                                human_mode,
                                effective_lang,
                            );
                        };
                        let report = agent_iphone_core::attach_agent_transcript_with_fallbacks(
                            &session_dir,
                            &transcript_path,
                            Some("claude-code"),
                            prompt.as_deref(),
                            result.as_deref(),
                            hook.last_assistant_message.as_deref(),
                        )?;
                        Ok(serde_json::to_value(report)?)
                    } else {
                        let path = transcript.ok_or_else(|| {
                            agent_iphone_core::CoreError::coded(
                                "INVALID_PARAMS",
                                "Provide --transcript <PATH> or --from-claude-hook.",
                            )
                        })?;
                        let session_dir = agent_iphone_core::resolve_session_dir(
                            root.as_deref(),
                            session.as_deref(),
                        )?;
                        let report = agent_iphone_core::attach_agent_transcript(
                            &session_dir,
                            &path,
                            Some(agent.as_str()),
                            prompt.as_deref(),
                            result.as_deref(),
                        )?;
                        Ok(serde_json::to_value(report)?)
                    }
                }
                TrajectoryCommand::Compile {
                    trajectory_session: session,
                    dir,
                    format,
                    name,
                    steps,
                    save_flow,
                    no_cache,
                    no_parameterize,
                    include_failed,
                } => {
                    let root = resolve_root(dir.as_ref());
                    let session_dir = agent_iphone_core::resolve_session_dir(
                        root.as_deref(),
                        session.as_deref(),
                    )?;
                    let fmt = agent_iphone_core::CompileFormat::parse(&format)?;
                    let step_range = match steps.as_deref() {
                        Some(raw) => Some(parse_step_range(raw)?),
                        None => None,
                    };
                    let compiled = agent_iphone_core::compile_trajectory_to_flow(
                        &session_dir,
                        &agent_iphone_core::TrajectoryCompileOptions {
                            format: fmt,
                            name,
                            step_range,
                            parameterize_inputs: !no_parameterize,
                            emit_cache_sidecar: !no_cache,
                            include_failed_steps: include_failed,
                        },
                    )?;
                    let saved = if let Some(ref dest) = save_flow {
                        let (flow_path, cache_path) =
                            agent_iphone_core::save_compiled_flow(&compiled, dest)?;
                        Some(serde_json::json!({
                            "flow_path": flow_path.display().to_string(),
                            "cache_path": cache_path.map(|p| p.display().to_string()),
                        }))
                    } else {
                        None
                    };
                    Ok(serde_json::json!({
                        "ok": true,
                        "session_id": compiled.source_session_id,
                        "flow_name": compiled.flow_name,
                        "format": compiled.format.as_str(),
                        "app_id": compiled.app_id,
                        "source_step_count": compiled.source_step_count,
                        "compiled_step_count": compiled.compiled_step_count,
                        "skipped_step_count": compiled.skipped_step_count,
                        "redacted_or_tainted_skipped": compiled.redacted_or_tainted_skipped,
                        "cache_entries": compiled.locator_cache.len(),
                        "parameters": compiled.parameters,
                        "saved": saved,
                        "content": compiled.content,
                    }))
                }
                TrajectoryCommand::Diff {
                    golden,
                    candidate,
                    dir,
                    html,
                } => {
                    let root = resolve_root(dir.as_ref());
                    let golden_dir =
                        agent_iphone_core::resolve_session_dir(root.as_deref(), Some(&golden))?;
                    let cand_dir =
                        agent_iphone_core::resolve_session_dir(root.as_deref(), Some(&candidate))?;
                    let diff = agent_iphone_core::diff_trajectory_runs(&golden_dir, &cand_dir)?;
                    let html_written = if let Some(ref html_path) = html {
                        let mut input = replay_report::load_session_replay_input(&cand_dir)
                            .map_err(|e| {
                                agent_iphone_core::CoreError::coded("IO_ERROR", e.to_string())
                            })?;
                        input.title = format!(
                            "Trajectory Diff — {} vs {}",
                            diff.golden_session_id, diff.candidate_session_id
                        );
                        input.diff_report = Some(diff.clone());
                        replay_report::write_session_replay_explorer_html(html_path, &input)
                            .map_err(|e| {
                                agent_iphone_core::CoreError::coded("IO_ERROR", e.to_string())
                            })?;
                        Some(html_path.display().to_string())
                    } else {
                        None
                    };
                    let mut val = serde_json::to_value(&diff)?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("ok".into(), Value::Bool(true));
                        if let Some(p) = html_written {
                            obj.insert("html_path".into(), Value::String(p));
                        }
                    }
                    Ok(val)
                }
                TrajectoryCommand::View {
                    trajectory_session: session,
                    dir,
                    html,
                    include_safety_badge,
                } => {
                    let root = resolve_root(dir.as_ref());
                    let session_dir = agent_iphone_core::resolve_session_dir(
                        root.as_deref(),
                        session.as_deref(),
                    )?;
                    let mut input = replay_report::load_session_replay_input(&session_dir)
                        .map_err(|e| {
                            agent_iphone_core::CoreError::coded("IO_ERROR", e.to_string())
                        })?;
                    if include_safety_badge {
                        input.safety_report = Some(agent_iphone_core::run_offline_safety_bench());
                    }
                    replay_report::write_session_replay_explorer_html(&html, &input).map_err(
                        |e| agent_iphone_core::CoreError::coded("IO_ERROR", e.to_string()),
                    )?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "session_id": input.session_id,
                        "step_count": input.steps.len(),
                        "embedded_screenshots": input.screenshots_base64.len(),
                        "embedded_ax_snapshots": input.ax_snapshots.len(),
                        "html_path": html.display().to_string(),
                    }))
                }
            };
            match out_res {
                Ok(val) => {
                    print_cli_output(cmd_tag, &val, human_mode, effective_lang)?;
                    let code = exit_code_for_payload(&val);
                    if code != 0 {
                        std::process::exit(code);
                    }
                    return Ok(());
                }
                Err(err) => {
                    print_cli_error(&err, human_mode, effective_lang)?;
                    std::process::exit(exit_code_for_error(&err));
                }
            }
        }
        Commands::Memory(mem_args) => {
            let out_res = run_memory_command(mem_args);
            match out_res {
                Ok(val) => {
                    print_cli_output(cmd_tag, &val, human_mode, effective_lang)?;
                    return Ok(());
                }
                Err(err) => {
                    print_cli_error(&err, human_mode, effective_lang)?;
                    std::process::exit(exit_code_for_error(&err));
                }
            }
        }
        Commands::Eval(eval_args) => {
            let out_res = run_eval_command(eval_args);
            match out_res {
                Ok(val) => {
                    print_cli_output(cmd_tag, &val, human_mode, effective_lang)?;
                    let code = exit_code_for_payload(&val);
                    if code != 0 {
                        std::process::exit(code);
                    }
                    return Ok(());
                }
                Err(err) => {
                    print_cli_error(&err, human_mode, effective_lang)?;
                    std::process::exit(exit_code_for_error(&err));
                }
            }
        }
        Commands::Daemon {
            action,
            socket,
            detach,
            detached_child,
            end_keep_awake,
            operator_uid,
        } => {
            let endpoint = socket.unwrap_or_else(default_ipc_endpoint);
            match action.trim().to_ascii_lowercase().as_str() {
                "start" | "serve" => {
                    if detach {
                        // Preflight: avoid spawning a duplicate daemon (which would fail on
                        // Windows `first_pipe_instance(true)` or clobber a Unix socket) and
                        // surface read-only vs control-enabled policy mismatches immediately.
                        if let Ok(existing) = call_ipc_with_timeout(
                            &endpoint,
                            "daemon_status",
                            Value::Object(Map::new()),
                            Duration::from_millis(500),
                        )
                        .await
                            && existing.get("ok").and_then(Value::as_bool) == Some(true)
                        {
                            let existing_control = existing
                                .get("control_enabled")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let existing_pid = existing.get("pid").and_then(Value::as_u64);
                            if existing_control == effective_allow_control {
                                let out = serde_json::json!({
                                    "ok": true,
                                    "detached": true,
                                    "already_running": true,
                                    "pid": existing_pid,
                                    "socket": endpoint.display().to_string(),
                                    "allow_control": existing_control,
                                    "keep_awake": existing
                                        .get("keep_awake_active")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(effective_allow_control),
                                });
                                print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
                                return Ok(());
                            }
                            let desired_label = if effective_allow_control {
                                "control-enabled (--allow-control)"
                            } else {
                                "read-only"
                            };
                            let current_label = if existing_control {
                                "control-enabled (--allow-control)"
                            } else {
                                "read-only"
                            };
                            let restart_cmd = if effective_allow_control {
                                "agent-iphone daemon stop && agent-iphone --allow-control daemon start --detach"
                            } else {
                                "agent-iphone daemon stop && agent-iphone daemon start --detach"
                            };
                            let err = agent_iphone_core::CoreError::with_details(
                                "DAEMON_ALREADY_RUNNING",
                                format!(
                                    "A {current_label} daemon is already running at {} (pid={:?}), but {desired_label} mode was requested.",
                                    endpoint.display(),
                                    existing_pid
                                ),
                                Some(format!("Restart the daemon with `{restart_cmd}`.")),
                                serde_json::json!({
                                    "socket": endpoint.display().to_string(),
                                    "pid": existing_pid,
                                    "running_allow_control": existing_control,
                                    "requested_allow_control": effective_allow_control,
                                }),
                            );
                            print_cli_error(&err, human_mode, effective_lang)?;
                            std::process::exit(exit_code_for_error(&err));
                        }

                        let log_path = client.base_runtime_dir().join("daemon.log");
                        let log_offset = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
                        let mut spawned = spawn_detached_daemon(
                            &detached_cli_snapshot,
                            &endpoint,
                            effective_allow_control,
                            operator_uid.or(DaemonConfig::from_env().operator_uid),
                            Some(&log_path),
                        )?;

                        let deadline = Instant::now() + Duration::from_secs(10);
                        let mut health = serde_json::json!({ "ok": false, "running": false });
                        let mut early_exit: Option<std::process::ExitStatus> = None;
                        loop {
                            if let Ok(val) = call_ipc_with_timeout(
                                &endpoint,
                                "daemon_status",
                                Value::Object(Map::new()),
                                Duration::from_millis(500),
                            )
                            .await
                                && val.get("ok").and_then(Value::as_bool) == Some(true)
                            {
                                health = val;
                                break;
                            }
                            if let Ok(Some(status)) = spawned.try_wait() {
                                // `setsid` on Linux may fork and exit 0 when the caller is
                                // already a process group leader; only treat non-zero wrapper
                                // exits (or any direct child exit) as premature termination.
                                if !spawned.used_setsid_wrapper || !status.success() {
                                    early_exit = Some(status);
                                    break;
                                }
                            }
                            let now = Instant::now();
                            if now >= deadline {
                                break;
                            }
                            let wait = (deadline - now).min(Duration::from_millis(100));
                            tokio::time::sleep(wait).await;
                        }

                        let running = health.get("ok").and_then(Value::as_bool) == Some(true);
                        let daemon_pid = health
                            .get("pid")
                            .and_then(Value::as_u64)
                            .unwrap_or(u64::from(spawned.pid));
                        let mut out = Map::new();
                        out.insert("ok".into(), Value::Bool(running));
                        out.insert("detached".into(), Value::Bool(true));
                        out.insert("already_running".into(), Value::Bool(false));
                        out.insert("pid".into(), Value::Number(daemon_pid.into()));
                        out.insert(
                            "socket".into(),
                            Value::String(endpoint.display().to_string()),
                        );
                        out.insert(
                            "allow_control".into(),
                            Value::Bool(
                                health
                                    .get("control_enabled")
                                    .and_then(Value::as_bool)
                                    .unwrap_or(effective_allow_control),
                            ),
                        );
                        out.insert("keep_awake".into(), Value::Bool(effective_allow_control));
                        if let Some(ref lp) = spawned.log_path {
                            out.insert("log_path".into(), Value::String(lp.display().to_string()));
                        }
                        if let Some(jb) = spawned.job_breakaway {
                            out.insert("job_breakaway".into(), Value::Bool(jb));
                            if !jb {
                                out.insert(
                                    "warnings".into(),
                                    serde_json::json!([
                                        "Host Windows Job Object denied CREATE_BREAKAWAY_FROM_JOB (ERROR_ACCESS_DENIED); daemon detached without inheriting caller stdio pipes, but may stop when the host session job closes."
                                    ]),
                                );
                            }
                        }
                        if !running {
                            let err_code = if early_exit.is_some() {
                                "DAEMON_START_FAILED"
                            } else {
                                "DAEMON_START_TIMEOUT"
                            };
                            out.insert("error".into(), Value::String(err_code.into()));
                            if let Some(st) = early_exit {
                                out.insert("exit_status".into(), Value::String(st.to_string()));
                            }
                            if let Some(ref lp) = spawned.log_path
                                && let Some(tail) = read_log_tail_since(lp, log_offset, 2048)
                            {
                                out.insert("daemon_log_tail".into(), Value::String(tail));
                            }
                        }
                        let out = Value::Object(out);
                        print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
                        let code = exit_code_for_payload(&out);
                        if code != 0 {
                            std::process::exit(code);
                        }
                        return Ok(());
                    }
                    let daemon_cfg = DaemonConfig::from_env();
                    let effective_op_uid = operator_uid.or(daemon_cfg.operator_uid);
                    let daemon_client = Arc::new(
                        (*client)
                            .clone()
                            .with_operator_uid(effective_op_uid)
                            .with_always_require_passkey(cli.require_passkey),
                    );
                    let base_runtime_dir = daemon_client.base_runtime_dir().to_path_buf();
                    let factory_base_runtime_dir = base_runtime_dir.clone();
                    let factory_base_cfg = cfg.clone();
                    let factory_wda_url = cli.wda_url.clone();
                    let factory_mock = cli.mock;
                    let factory_parent = Arc::clone(&daemon_client);
                    let fleet_router = Arc::new(
                        DeviceFleetRouter::new(daemon_client.clone(), cli.udid.clone())
                            .with_base_runtime_dir(base_runtime_dir)
                            .with_factory(Arc::new(move |target_udid: &str| {
                                let dev_runtime_dir =
                                    device_runtime_dir_for(&factory_base_runtime_dir, target_udid)?;
                                let mut dev_cfg = factory_base_cfg.clone();
                                dev_cfg.udid = Some(target_udid.to_string());
                                let backend: Arc<dyn PhoneBackend> = if factory_mock {
                                    Arc::new(MockPhoneBackend::default())
                                } else {
                                    match parsed_platform {
                                        TargetPlatform::PhysicalIos => {
                                            if let Some(ref wda_url) = factory_wda_url {
                                                Arc::new(WdaHttpBackend::from_url(wda_url)?)
                                            } else {
                                                Arc::new(IosCoreDeviceBackend::new(dev_cfg))
                                            }
                                        }
                                        TargetPlatform::IosSimulator => {
                                            let mut sim =
                                                IosSimulatorDriver::new(target_udid.to_string());
                                            if let Some(ref wda_url) = factory_wda_url {
                                                sim = sim.with_wda_url(wda_url)?;
                                            }
                                            Arc::new(sim)
                                        }
                                        TargetPlatform::X86Sim => Arc::new(X86SimDriver::new(
                                            Some(target_udid.to_string()),
                                        )),
                                        TargetPlatform::AndroidAdb => Arc::new(
                                            AndroidAdbDriver::new(Some(target_udid.to_string())),
                                        ),
                                    }
                                };
                                Ok(Arc::new(
                                    factory_parent.for_fleet_device(backend, dev_runtime_dir),
                                ))
                            })),
                    );
                    if effective_allow_control {
                        daemon_client.start_keep_awake().await;
                    }
                    let watchdog = fleet_router.spawn_idle_watchdog(
                        daemon_cfg.idle_stream_timeout_s,
                        daemon_cfg.idle_keep_awake_timeout_s,
                    );
                    let traj_st = daemon_client.trajectory_status();
                    {
                        use std::io::Write as _;
                        let _ = writeln!(
                            std::io::stderr(),
                            "agent-iphone rust multi-device daemon listening at {} (platform={}, idle_stream={}s, idle_keep_awake={}s, keep_awake={}, operator_uid={:?}, trajectory_capture={})",
                            endpoint.display(),
                            parsed_platform.as_str(),
                            daemon_cfg.idle_stream_timeout_s,
                            daemon_cfg.idle_keep_awake_timeout_s,
                            effective_allow_control,
                            effective_op_uid,
                            if traj_st.enabled {
                                format!("enabled({})", traj_st.root_dir.as_deref().unwrap_or(""))
                            } else {
                                "disabled".to_string()
                            },
                        );
                    }
                    let res = if detached_child {
                        serve_ipc_detached(endpoint, fleet_router.clone()).await
                    } else {
                        serve_ipc(endpoint, fleet_router.clone()).await
                    };
                    watchdog.abort();
                    fleet_router.finalize_trajectories_on_shutdown();
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_secs(3),
                        fleet_router.teardown_all_on_process_exit(None),
                    )
                    .await;
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_secs(3),
                        fleet_router.sleep_all(true),
                    )
                    .await;
                    res?;
                }
                "status" => {
                    let out = match call_ipc(&endpoint, "daemon_status", Value::Object(Map::new()))
                        .await
                    {
                        Ok(mut val) => {
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert(
                                    "socket".into(),
                                    Value::String(endpoint.display().to_string()),
                                );
                            }
                            val
                        }
                        Err(_) => serde_json::json!({
                            "ok": true,
                            "running": false,
                            "socket": endpoint.display().to_string(),
                        }),
                    };
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                "sleep" => {
                    let out = match call_ipc(
                        &endpoint,
                        "daemon_sleep",
                        serde_json::json!({ "end_keep_awake": end_keep_awake }),
                    )
                    .await
                    {
                        Ok(val) => val,
                        Err(err) if is_daemon_unreachable(&err) => {
                            client.force_daemon_sleep(end_keep_awake).await?
                        }
                        Err(err) => return Err(err.into()),
                    };
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                "stop" => {
                    let out = match call_ipc(&endpoint, "daemon_status", Value::Object(Map::new()))
                        .await
                    {
                        Ok(status_val) => {
                            let _ = call_ipc(
                                &endpoint,
                                "daemon_sleep",
                                serde_json::json!({ "end_keep_awake": true }),
                            )
                            .await;
                            let pid = status_val.get("pid").and_then(Value::as_u64);
                            #[cfg(unix)]
                            if let Some(p) = pid.filter(|&p| p > 1) {
                                let _ = std::process::Command::new("kill")
                                    .args(["-TERM", &p.to_string()])
                                    .stdin(std::process::Stdio::null())
                                    .stdout(std::process::Stdio::null())
                                    .stderr(std::process::Stdio::null())
                                    .status();
                            }
                            #[cfg(windows)]
                            if let Some(p) = pid.filter(|&p| p > 1) {
                                use std::os::windows::process::CommandExt as _;
                                let _ = std::process::Command::new("taskkill")
                                    .args(["/PID", &p.to_string(), "/F"])
                                    .stdin(std::process::Stdio::null())
                                    .stdout(std::process::Stdio::null())
                                    .stderr(std::process::Stdio::null())
                                    .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
                                    .status();
                            }
                            let mut actually_stopped = false;
                            for _ in 0..20 {
                                if call_ipc(&endpoint, "daemon_status", Value::Object(Map::new()))
                                    .await
                                    .is_err()
                                {
                                    actually_stopped = true;
                                    break;
                                }
                                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                            }
                            serde_json::json!({
                                "ok": actually_stopped,
                                "stopped": actually_stopped,
                                "was_running": true,
                                "pid": pid,
                                "socket": endpoint.display().to_string(),
                                "error": if actually_stopped { Value::Null } else { Value::String("DAEMON_STOP_TIMEOUT".into()) },
                            })
                        }
                        Err(err) if is_daemon_unreachable(&err) => {
                            let direct_slept = client.force_daemon_sleep(true).await.is_ok();
                            serde_json::json!({
                                "ok": true,
                                "stopped": true,
                                "was_running": false,
                                "direct_stream_reset": direct_slept,
                                "socket": endpoint.display().to_string(),
                            })
                        }
                        Err(err) => return Err(err.into()),
                    };
                    print_cli_output(cmd_tag, &out, human_mode, effective_lang)?;
                    let code = exit_code_for_payload(&out);
                    if code != 0 {
                        std::process::exit(code);
                    }
                }
                other => {
                    anyhow::bail!(
                        "unsupported daemon action {other:?}; expected 'start', 'status', 'sleep', or 'stop'"
                    );
                }
            }
            return Ok(());
        }
        cmd => {
            let cmd = match cmd {
                Commands::Observe(a) if a.canvas => {
                    let out = Box::pin(run_observe_canvas(
                        *a,
                        parsed_platform,
                        cli.udid.clone(),
                        cli.wda_url.clone(),
                        cli.mock,
                        cli.session.clone(),
                        &cfg,
                        Arc::clone(&client),
                    ))
                    .await;
                    client.teardown_on_process_exit().await;
                    match out {
                        Ok(val) => {
                            print_cli_output(cmd_tag, &val, human_mode, effective_lang)?;
                            let code = exit_code_for_payload(&val);
                            if code != 0 {
                                std::process::exit(code);
                            }
                        }
                        Err(err) => {
                            print_cli_error(&err, human_mode, effective_lang)?;
                            std::process::exit(exit_code_for_error(&err));
                        }
                    }
                    return Ok(());
                }
                other => other,
            };
            let release_daemon_hid_reason = match &cmd {
                Commands::Stop {
                    clear: false,
                    reason,
                    ..
                }
                | Commands::Pause { reason, .. }
                    if !cli.no_daemon && !cli.mock =>
                {
                    Some(reason.clone())
                }
                _ => None,
            };
            let (outcome, used_in_process) =
                if let Some(ipc_res) = Box::pin(try_dispatch_via_daemon(&daemon_ctx, &cmd)).await {
                    (ipc_res, false)
                } else {
                    let in_proc_client = Arc::clone(&client);
                    let in_proc_res = tokio::select! {
                        r = Box::pin(run_subcommand_with_identity(
                            in_proc_client,
                            daemon_ctx.session.clone(),
                            daemon_ctx.owner_hint.clone(),
                            daemon_ctx.owner_process,
                            daemon_ctx.udid.clone(),
                            daemon_ctx.tailnet_ip.clone(),
                            cmd,
                        )) => r,
                        _ = agent_iphone_core::wait_for_shutdown_signal() => {
                            client.teardown_on_process_exit().await;
                            std::process::exit(130);
                        }
                    };
                    if let (Ok(_), Some(reason)) = (&in_proc_res, release_daemon_hid_reason) {
                        let _ = call_ipc(
                            &default_ipc_endpoint(),
                            "pause",
                            serde_json::json!({ "reason": reason }),
                        )
                        .await;
                    }
                    (in_proc_res, true)
                };
            if used_in_process {
                client.teardown_on_process_exit().await;
            }
            match outcome {
                Ok(val) => {
                    print_cli_output(cmd_tag, &val, human_mode, effective_lang)?;
                    let code = exit_code_for_payload(&val);
                    if code != 0 {
                        std::process::exit(code);
                    }
                }
                Err(err) => {
                    let err = enrich_control_disabled_error(
                        err,
                        effective_allow_control,
                        &default_ipc_endpoint(),
                        cli.mock || cli.no_daemon,
                    )
                    .await;
                    print_cli_error(&err, human_mode, effective_lang)?;
                    std::process::exit(exit_code_for_error(&err));
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_canvas_fleet(
    raw_devices: &[String],
    parsed_platform: TargetPlatform,
    cli_udid: Option<String>,
    cli_wda_url: Option<String>,
    cli_mock: bool,
    cfg: &ConnectionConfig,
    client: Arc<PhoneClient>,
) -> agent_iphone_core::CoreResult<(
    Vec<agent_iphone_core::CanvasDeviceSpec>,
    Arc<DeviceFleetRouter>,
)> {
    let default_platform = match parsed_platform {
        TargetPlatform::PhysicalIos => CanvasPlatform::Ios,
        TargetPlatform::IosSimulator => CanvasPlatform::IosSimulator,
        TargetPlatform::X86Sim => CanvasPlatform::X86Sim,
        TargetPlatform::AndroidAdb => CanvasPlatform::Android,
    };
    let mut specs_input = raw_devices.to_vec();
    if specs_input.is_empty()
        && let Some(ref u) = cli_udid
    {
        specs_input.push(u.clone());
    }
    let devices = parse_canvas_device_specs(&specs_input, default_platform)?;
    let platform_map: std::collections::HashMap<String, CanvasPlatform> = devices
        .iter()
        .map(|d| (d.device_id.to_ascii_lowercase(), d.platform))
        .collect();
    let base_runtime_dir = client.base_runtime_dir().to_path_buf();
    let factory_base_dir = base_runtime_dir.clone();
    let factory_cfg = cfg.clone();
    let factory_wda = cli_wda_url;
    let factory_mock = cli_mock;
    let factory_parent = Arc::clone(&client);
    let fleet = Arc::new(
        DeviceFleetRouter::new(Arc::clone(&client), cli_udid)
            .with_base_runtime_dir(base_runtime_dir)
            .with_factory(Arc::new(move |target_udid: &str| {
                let dev_dir = device_runtime_dir_for(&factory_base_dir, target_udid)?;
                let backend: Arc<dyn PhoneBackend> = if factory_mock {
                    Arc::new(MockPhoneBackend::default())
                } else {
                    let plat = platform_map
                        .get(&target_udid.to_ascii_lowercase())
                        .copied()
                        .unwrap_or(default_platform);
                    match plat {
                        CanvasPlatform::Android | CanvasPlatform::AndroidEmulator => {
                            Arc::new(AndroidAdbDriver::new(Some(target_udid.to_string())))
                        }
                        CanvasPlatform::IosSimulator => {
                            let mut sim = IosSimulatorDriver::new(target_udid.to_string());
                            if let Some(ref wda_url) = factory_wda {
                                sim = sim.with_wda_url(wda_url)?;
                            }
                            Arc::new(sim)
                        }
                        CanvasPlatform::X86Sim => {
                            Arc::new(X86SimDriver::new(Some(target_udid.to_string())))
                        }
                        CanvasPlatform::Ios => {
                            if let Some(ref wda_url) = factory_wda {
                                Arc::new(WdaHttpBackend::from_url(wda_url)?)
                            } else {
                                let mut dev_cfg = factory_cfg.clone();
                                dev_cfg.udid = Some(target_udid.to_string());
                                Arc::new(IosCoreDeviceBackend::new(dev_cfg))
                            }
                        }
                    }
                };
                Ok(Arc::new(factory_parent.for_fleet_device(backend, dev_dir)))
            })),
    );
    Ok((devices, fleet))
}

#[allow(clippy::too_many_arguments)]
async fn run_canvas_subcommand(
    args: CanvasArgs,
    parsed_platform: TargetPlatform,
    cli_udid: Option<String>,
    cli_wda_url: Option<String>,
    cli_mock: bool,
    cli_session: Option<String>,
    cfg: &ConnectionConfig,
    client: Arc<PhoneClient>,
) -> Result<Value> {
    let op = args.op.trim().to_ascii_lowercase();
    let (devices, fleet) = build_canvas_fleet(
        &args.devices,
        parsed_platform,
        cli_udid,
        cli_wda_url,
        cli_mock,
        cfg,
        client,
    )?;
    let orch = CanvasOrchestrator::new(fleet);
    let out: Value = match op.as_str() {
        "observe" => {
            let layout = CanvasLayoutMode::parse(&args.layout).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unsupported --layout {:?}; expected auto, horizontal, vertical, or grid",
                    args.layout
                )
            })?;
            let mut obs = orch
                .observe(&CanvasObserveOptions {
                    devices,
                    layout,
                    columns: args.columns,
                    tile_max_dim: args.tile_max_dim,
                    per_device_timeout_ms: args.timeout_ms,
                    max_concurrency: args.max_concurrency,
                    output_path: args.output,
                    restrict_output_to_runtime: false,
                    include_image: false,
                    elements_mode: args.elements_mode,
                    som: args.som,
                    grid: args.grid,
                    session_key: cli_session.clone(),
                    include_lucy_vd_events: args.emit_events,
                })
                .await?;
            obs.inline_image = None;
            serde_json::to_value(obs)?
        }
        "act" => {
            let actions: Vec<CanvasActionItem> = if let Some(ref json_str) = args.actions {
                serde_json::from_str(json_str)?
            } else if let Some(ref verb) = args.action {
                vec![CanvasActionItem {
                    target: args.target,
                    action: verb.clone(),
                    element_ref: args.element_ref,
                    ..Default::default()
                }]
            } else {
                anyhow::bail!(
                    "`agent-iphone canvas act` requires --actions '<JSON>' or --action <verb>"
                );
            };
            let report = orch
                .act(&CanvasActRequest {
                    devices,
                    actions,
                    per_device_timeout_ms: args.timeout_ms,
                    max_concurrency: args.max_concurrency,
                    observe_after: args.observe_after,
                    session_key: cli_session,
                    include_lucy_vd_events: args.emit_events,
                })
                .await?;
            serde_json::to_value(report)?
        }
        "status" => {
            let report = orch
                .status(&devices, args.timeout_ms, args.emit_events)
                .await?;
            serde_json::to_value(report)?
        }
        other => {
            anyhow::bail!(
                "Unsupported canvas operation {other:?}; expected observe, act, or status"
            );
        }
    };
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
async fn run_observe_canvas(
    a: ObserveArgs,
    parsed_platform: TargetPlatform,
    cli_udid: Option<String>,
    cli_wda_url: Option<String>,
    cli_mock: bool,
    session: Option<String>,
    cfg: &ConnectionConfig,
    client: Arc<PhoneClient>,
) -> agent_iphone_core::CoreResult<Value> {
    let layout = CanvasLayoutMode::parse(&a.layout).ok_or_else(|| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsupported --layout {:?}; expected auto, horizontal, vertical, or grid",
                a.layout
            ),
        )
    })?;
    let (devices, fleet) = build_canvas_fleet(
        &a.devices,
        parsed_platform,
        cli_udid,
        cli_wda_url,
        cli_mock,
        cfg,
        client,
    )?;
    let mut obs = CanvasOrchestrator::new(fleet)
        .observe(&CanvasObserveOptions {
            devices,
            layout,
            columns: a.columns,
            tile_max_dim: a.max_dim,
            per_device_timeout_ms: a.timeout_ms,
            output_path: a.output,
            restrict_output_to_runtime: false,
            include_image: false,
            elements_mode: Some(a.elements_mode),
            som: a.som,
            grid: a.grid,
            session_key: session,
            include_lucy_vd_events: a.emit_events,
            ..Default::default()
        })
        .await?;
    obs.inline_image = None;
    Ok(serde_json::to_value(obs)?)
}

fn load_batch_steps(spec: &str) -> agent_iphone_core::CoreResult<Vec<Value>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            "batch requires a JSON array or path to a JSON file of steps",
        ));
    }
    let raw = if trimmed.starts_with('[') {
        trimmed.to_string()
    } else if trimmed == "-" {
        use std::io::Read;
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        buf
    } else {
        let path_str = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
        if path_str.is_empty() {
            return Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                "batch @file path must not be empty",
            ));
        }
        let p = std::path::Path::new(path_str);
        std::fs::read_to_string(p).map_err(|e| {
            agent_iphone_core::CoreError::coded(
                "IO_ERROR",
                format!("Failed reading batch steps file {}: {e}", p.display()),
            )
        })?
    };
    let parsed: Value = serde_json::from_str(&raw)?;
    match parsed {
        Value::Array(steps) => Ok(steps),
        _ => Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            "batch steps input must be a JSON array of step objects",
        )),
    }
}

fn parse_file_domain_strict(raw: &str) -> agent_iphone_core::CoreResult<FileDomain> {
    FileDomain::parse(raw).ok_or_else(|| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsupported --domain {raw:?}; expected temporary, appDataContainer, appGroupDataContainer, or systemCrashLogs"
            ),
        )
    })
}

fn parse_file_transport_strict(raw: &str) -> agent_iphone_core::CoreResult<FileTransport> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "coredevice" | "core_device" => Ok(FileTransport::Coredevice),
        "afc" => Ok(FileTransport::Afc),
        other => Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported --transport {other:?}; expected 'coredevice' or 'afc'"),
        )),
    }
}

fn validate_clip_duration(dur: f64) -> agent_iphone_core::CoreResult<f64> {
    if !dur.is_finite() || !(0.1..=3600.0).contains(&dur) {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("record clip --max-seconds must be finite in 0.1..=3600.0 (got {dur:?})"),
        ));
    }
    Ok(dur)
}

fn parse_aether_variant_selection(
    raw: &str,
) -> agent_iphone_core::CoreResult<Vec<agent_iphone_vision::AetherModelVariant>> {
    use agent_iphone_vision::AetherModelVariant;
    let norm = raw.trim().to_ascii_lowercase().replace('_', "-");
    if norm == "dual" || norm == "default" {
        return Ok(vec![AetherModelVariant::Fast, AetherModelVariant::OmegaS]);
    }
    if norm == "all" {
        return Ok(AetherModelVariant::ALL.to_vec());
    }
    let single = AetherModelVariant::parse(&norm).ok_or_else(|| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsupported Aether --variant {raw:?}; expected dual, nano, fast, m, s, pro, omega-s, omega-pro, or all"
            ),
        )
    })?;
    Ok(vec![single])
}

fn command_trajectory_method(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Devices { .. } => "devices",
        Commands::Capabilities => "capabilities",
        Commands::Status => "status",
        Commands::Apps { .. } => "apps",
        Commands::Icons => "icons",
        Commands::Observe(_) | Commands::Screenshot { .. } => "observe",
        Commands::Glimpse { .. } => "glimpse",
        Commands::Read { .. } => "read",
        Commands::Find { .. } => "find",
        Commands::Ax { .. } => "ax",
        Commands::Tap(_)
        | Commands::Swipe(_)
        | Commands::Scroll(_)
        | Commands::Stroke(_)
        | Commands::Type { .. }
        | Commands::Key { .. }
        | Commands::Button { .. }
        | Commands::Home { .. }
        | Commands::Launch { .. }
        | Commands::Terminate { .. }
        | Commands::Rotate { .. }
        | Commands::Act(_) => "act",
        Commands::Batch { .. } => "batch",
        Commands::Wait { .. } => "wait",
        Commands::WaitAuth { .. } => "wait_auth",
        Commands::WaitReady(_) => "wait_ready",
        Commands::Lock(_) => "control_lock",
        Commands::Stop { .. } | Commands::Pause { .. } => "pause",
        Commands::Resume => "resume",
        Commands::Push(_) => "push",
        Commands::Pull(_) => "pull",
        Commands::Dnd { .. } => "dnd",
        Commands::Syslog { .. } => "syslog",
        Commands::Record { .. } => "record",
        Commands::Script { .. } => "script",
        Commands::Connect { .. } => "connect",
        Commands::Doctor { .. } => "doctor",
        Commands::Diagnose { .. } => "diagnose",
        Commands::Crashes { .. } => "crashes",
        Commands::FillSecret { .. } => "fill_secret",
        Commands::Unlock { .. } => "unlock",
        Commands::Estop { .. } => "estop",
        Commands::Webview { .. } => "webview",
        Commands::Pilot(_) => "pilot",
        Commands::OpenUrl { .. } => "open_url",
        Commands::App { .. } => "app",
        _ => command_human_tag(cmd),
    }
}

fn command_trajectory_request_summary(cmd: &Commands) -> Value {
    match cmd {
        Commands::Lock(lock_args) => serde_json::json!({
            "operation": lock_args.operation,
            "owner": lock_args.owner,
            "reason": lock_args.reason,
            "ttl": lock_args.ttl,
            "auto_acquire": lock_args.auto_acquire,
            "end_keep_awake": lock_args.end_keep_awake,
        }),
        Commands::Type { text, .. } => serde_json::json!({
            "action": "type",
            "text": "<redacted:text>",
            "text_len": text.chars().count(),
        }),
        Commands::Unlock { .. } => serde_json::json!({
            "action": "unlock",
            "passcode": "<redacted:passcode>",
        }),
        Commands::FillSecret { handle, .. } => serde_json::json!({
            "action": "fill_secret",
            "handle": handle,
        }),
        Commands::Act(args) => {
            let trimmed = args.action_or_json.trim();
            if trimmed.starts_with('{') {
                serde_json::from_str::<Value>(trimmed)
                    .map(|v| agent_iphone_core::redact_trajectory_value(&v))
                    .unwrap_or_else(|_| serde_json::json!({ "action": "<json>" }))
            } else {
                serde_json::json!({
                    "action": trimmed,
                    "text": args.text.as_ref().map(|_| "<redacted:text>"),
                    "text_len": args.text.as_ref().map(|t| t.chars().count()),
                })
            }
        }
        _ => serde_json::json!({ "command": command_trajectory_method(cmd) }),
    }
}

fn command_lock_params(cmd: &Commands) -> Value {
    match cmd {
        Commands::Lock(lock_args) => serde_json::json!({
            "operation": lock_args.operation,
            "auto_acquire": lock_args.auto_acquire,
        }),
        Commands::WaitReady(args) => serde_json::json!({
            "auto_acquire": args.auto_acquire,
        }),
        Commands::Canvas(args) => serde_json::json!({
            "op": args.op,
        }),
        Commands::Dnd { action, .. }
        | Commands::Syslog { action, .. }
        | Commands::Record { action, .. }
        | Commands::Connect { action, .. }
        | Commands::Webview { action, .. }
        | Commands::Ddi { action, .. } => serde_json::json!({
            "action": action,
        }),
        Commands::Doctor {
            reset_stream,
            install_ddi,
            ..
        } => serde_json::json!({
            "reset_stream": reset_stream,
            "install_ddi": install_ddi,
        }),
        Commands::Script { show, .. } => serde_json::json!({
            "show": show,
        }),
        Commands::Scripts => serde_json::json!({
            "list_only": true,
        }),
        _ => command_trajectory_request_summary(cmd),
    }
}

fn is_cli_lock_exempt(cmd: &Commands) -> bool {
    matches!(
        cmd,
        Commands::Schema
            | Commands::Scripts
            | Commands::Stop { .. }
            | Commands::Pause { .. }
            | Commands::Resume
            | Commands::Estop { .. }
            | Commands::ClearTaint { .. }
            | Commands::QuarantineClear { .. }
            | Commands::KillSwitch { .. }
            | Commands::Approvals(_)
            | Commands::Approve { .. }
            | Commands::Passkey { .. }
            | Commands::AddMcp { .. }
            | Commands::Setup { .. }
            | Commands::Config { .. }
            | Commands::Models { .. }
            | Commands::Wda(_)
            | Commands::Relay(_)
            | Commands::ServeMirror { .. }
            | Commands::Completions { .. }
            | Commands::Upgrade { .. }
            | Commands::Share { .. }
            | Commands::Daemon { .. }
            | Commands::Mcp(_)
            | Commands::Trajectory(_)
            | Commands::Memory(_)
            | Commands::Eval(_)
            | Commands::Repl
    )
}

#[cfg_attr(not(test), allow(dead_code))]
async fn run_subcommand(
    client: Arc<PhoneClient>,
    session: Option<String>,
    udid: Option<String>,
    cli_tailnet_ip: Option<String>,
    cmd: Commands,
) -> agent_iphone_core::CoreResult<Value> {
    run_subcommand_with_identity(client, session, None, None, udid, cli_tailnet_ip, cmd).await
}

async fn run_subcommand_with_identity(
    client: Arc<PhoneClient>,
    session: Option<String>,
    owner_hint: Option<String>,
    owner_process: Option<agent_iphone_core::ProcessIdentity>,
    udid: Option<String>,
    cli_tailnet_ip: Option<String>,
    cmd: Commands,
) -> agent_iphone_core::CoreResult<Value> {
    let method = command_trajectory_method(&cmd);
    let lock_params = command_lock_params(&cmd);
    let admission = if !is_cli_lock_exempt(&cmd)
        && client.lock_policy() != agent_iphone_core::LockPolicy::Advisory
    {
        Some(
            client
                .ensure_admitted_for_call(
                    method,
                    &lock_params,
                    None,
                    client.policy().allow_control,
                    session.as_deref(),
                    owner_hint.as_deref().or(Some("cli")),
                    owner_process,
                    "cli",
                )
                .await?,
        )
    } else {
        None
    };

    if !client.trajectory().is_enabled() {
        let result = Box::pin(run_subcommand_inner(
            Arc::clone(&client),
            session.clone(),
            udid,
            cli_tailnet_ip,
            cmd,
        ))
        .await;
        if let (Some(adm), Err(err)) = (admission.as_ref(), result.as_ref()) {
            let _ = client
                .maybe_rollback_auto_acquire(adm, session.as_deref(), err)
                .await;
        }
        return result;
    }

    let is_lock_cmd = matches!(cmd, Commands::Lock(_) | Commands::WaitReady(_));
    let req_summary = command_trajectory_request_summary(&cmd);
    let started_at = std::time::Instant::now();
    let lease_snap = client
        .control_lock_ref()
        .active_lease_snapshot()
        .ok()
        .flatten();
    let halted = client.trajectory_halted_reason();
    client
        .trajectory()
        .check_lease_expiry(lease_snap.as_ref(), halted);
    let step_token = if halted.is_none() {
        client
            .trajectory()
            .begin_step("cli", None, lease_snap.as_ref())
    } else {
        None
    };

    let ctx = agent_iphone_core::TrajectoryCallContext {
        in_outer_step: true,
        source: "cli",
        parent_seq: client.trajectory().current_next_seq(),
        step_id: step_token.as_ref().map(|t| t.step_id()),
        suppress_unchanged_screenshots: false,
    };
    let call_meta = Arc::new(agent_iphone_core::TrajectoryCallMeta::new(
        method.to_string(),
        "cli",
        Some(std::process::id()),
        None,
        None,
        req_summary.clone(),
        started_at,
    ));

    let result = agent_iphone_core::TRAJECTORY_CALL_META
        .scope(
            Arc::clone(&call_meta),
            agent_iphone_core::TRAJECTORY_CALL_CONTEXT.scope(
                ctx,
                Box::pin(run_subcommand_inner(
                    Arc::clone(&client),
                    session.clone(),
                    udid,
                    cli_tailnet_ip,
                    cmd,
                )),
            ),
        )
        .await;

    let rolled_back = if let (Some(adm), Err(err)) = (admission.as_ref(), result.as_ref()) {
        client
            .maybe_rollback_auto_acquire(adm, session.as_deref(), err)
            .await
    } else {
        false
    };
    if rolled_back {
        return result;
    }

    let step_input = match &result {
        Ok(val) => agent_iphone_core::StepRecordInput {
            method: method.to_string(),
            peer_pid: Some(std::process::id()),
            peer_uid: None,
            mcp_meta: None,
            request: req_summary,
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(val.clone()),
        },
        Err(err) => agent_iphone_core::StepRecordInput {
            method: method.to_string(),
            peer_pid: Some(std::process::id()),
            peer_uid: None,
            mcp_meta: None,
            request: req_summary,
            ok: false,
            error_code: Some(err.code().to_string()),
            error_message: Some(err.to_string()),
            response: None,
        },
    };
    let opened_sid = if result.is_ok() && is_lock_cmd {
        call_meta.opened_session_id()
    } else {
        None
    };
    if let Some(tok) = step_token {
        let recorded = client
            .trajectory()
            .finish_step(Some(tok), step_input.clone());
        if recorded.is_none()
            && let Some(ref sid) = opened_sid
        {
            client
                .trajectory()
                .record_post_acquire_step("cli", started_at, sid, step_input);
        }
    } else if let Some(ref sid) = opened_sid {
        client
            .trajectory()
            .record_post_acquire_step("cli", started_at, sid, step_input);
    }
    result
}

async fn run_subcommand_inner(
    client: Arc<PhoneClient>,
    session: Option<String>,
    udid: Option<String>,
    cli_tailnet_ip: Option<String>,
    cmd: Commands,
) -> agent_iphone_core::CoreResult<Value> {
    match cmd {
        Commands::Devices { mdns } => client.devices_with_options(mdns).await,
        Commands::Capabilities => Ok(client.capabilities().await),
        Commands::Status => client.status().await,
        Commands::Schema => {
            let defs = build_tool_definitions(client.policy().allow_control);
            Ok(serde_json::json!({ "ok": true, "count": defs.len(), "tools": defs }))
        }
        Commands::Apps {
            query,
            include_hidden,
            include_internal,
        } => {
            let apps = client
                .apps(query.as_deref(), include_hidden, include_internal)
                .await?;
            Ok(serde_json::json!({ "ok": true, "count": apps.len(), "apps": apps }))
        }
        Commands::Icons => {
            let icons = client.icons().await?;
            Ok(serde_json::json!({ "ok": true, "count": icons.len(), "icons": icons }))
        }
        Commands::Observe(a) => {
            let a = *a;
            let _ = a.no_image; // Accepted for CLI compatibility; stdout never embeds base64 blobs.
            if a.canvas {
                let parsed_platform = match client.backend().platform() {
                    "android" => TargetPlatform::AndroidAdb,
                    "ios_simulator" => TargetPlatform::IosSimulator,
                    "x86sim" => TargetPlatform::X86Sim,
                    _ => TargetPlatform::PhysicalIos,
                };
                let is_mock = client.backend().is_mock();
                return Box::pin(run_observe_canvas(
                    a,
                    parsed_platform,
                    udid,
                    None,
                    is_mock,
                    session,
                    &ConnectionConfig::default(),
                    client,
                ))
                .await;
            }
            let mut obs = client
                .observe(&ObserveOptions {
                    output_path: a.output,
                    elements_mode: Some(a.elements_mode),
                    ocr_lang: a.ocr_lang,
                    max_dim: a.max_dim,
                    grid: a.grid,
                    grid_step: a.grid_step,
                    som: a.som,
                    include_diff: a.include_diff,
                    point_coords: a.point_coords,
                    include_image: false,
                    wait_stable: a.wait_stable,
                    session_key: session,
                    ..Default::default()
                })
                .await?;
            obs.inline_image = None;
            Ok(serde_json::to_value(obs)?)
        }
        Commands::Screenshot {
            output,
            fast,
            via_stream,
            max_dim,
            budget_ms,
        } => {
            let started = Instant::now();
            let effective_max_dim = max_dim.or(if fast { Some(720) } else { None });
            let mut obs = client
                .observe(&ObserveOptions {
                    output_path: output,
                    method: via_stream.then(|| "stream".into()),
                    elements_mode: Some("none".into()),
                    max_dim: effective_max_dim,
                    include_image: false,
                    session_key: session,
                    ..Default::default()
                })
                .await?;
            obs.inline_image = None;
            let mut val = serde_json::to_value(obs)?;
            if fast || budget_ms.is_some() {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                let target_budget_ms = budget_ms.unwrap_or(2000);
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("fast_mode".into(), Value::Bool(fast));
                    obj.insert("elapsed_ms".into(), serde_json::json!(elapsed_ms));
                    obj.insert("budget_ms".into(), serde_json::json!(target_budget_ms));
                    obj.insert(
                        "within_budget".into(),
                        Value::Bool(elapsed_ms <= target_budget_ms),
                    );
                }
            }
            Ok(val)
        }
        Commands::Read {
            app_only,
            include_offscreen,
            full,
            raw,
            max_age_ms,
            fallback,
        } => {
            client
                .read_with_fallback(
                    app_only,
                    include_offscreen,
                    full,
                    raw,
                    max_age_ms,
                    fallback.as_deref(),
                )
                .await
        }
        Commands::Find {
            selector,
            include_offscreen,
            limit,
        } => {
            client
                .find(&Value::String(selector), include_offscreen, limit)
                .await
        }
        Commands::Ax { max_elements } => client.ax_walk(max_elements).await,
        Commands::Tap(tap_args) => {
            let TapArgs {
                target,
                element_ref,
                x,
                y,
                coord_space,
                hold,
                confirm_risky,
                observe_after,
                allow_while_locked,
                reuse_observation,
            } = *tap_args;
            let (element_ref, selector) = match (element_ref, target) {
                (Some(r), _) => (Some(r), None),
                (None, Some(t)) if t.starts_with("@e") => (Some(t), None),
                (None, Some(t)) => (None, Some(Value::String(t))),
                (None, None) => (None, None),
            };
            client
                .act(&PhoneAction {
                    action: Some("tap".into()),
                    element_ref,
                    selector,
                    x,
                    y,
                    coord_space: Some(coord_space),
                    hold,
                    confirm_risky,
                    observe_after,
                    allow_while_locked,
                    reuse_observation,
                    include_image: Some(false),
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Swipe(swipe_args) => {
            let SwipeArgs {
                direction,
                x,
                y,
                x2,
                y2,
                coord_space,
                duration,
                confirm_risky,
                observe_after,
                allow_while_locked,
            } = *swipe_args;
            client
                .act(&PhoneAction {
                    action: Some("swipe".into()),
                    direction,
                    x,
                    y,
                    x2,
                    y2,
                    coord_space: Some(coord_space),
                    duration,
                    confirm_risky,
                    observe_after,
                    allow_while_locked,
                    include_image: Some(false),
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Scroll(scroll_args) => {
            let ScrollArgs {
                direction,
                x,
                y,
                x2,
                y2,
                coord_space,
                duration,
                steps,
                until,
                max_steps,
                confirm_risky,
                observe_after,
                allow_while_locked,
            } = *scroll_args;
            client
                .act(&PhoneAction {
                    action: Some("scroll".into()),
                    direction: Some(direction),
                    x,
                    y,
                    x2,
                    y2,
                    coord_space: Some(coord_space),
                    duration,
                    steps,
                    until: until.map(Value::String),
                    max_steps,
                    confirm_risky,
                    observe_after,
                    allow_while_locked,
                    include_image: Some(false),
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Stroke(stroke_args) => {
            let act = stroke_args.to_phone_action(session, Some(false))?;
            client.act(&act).await
        }
        Commands::Type {
            text,
            method,
            clear,
            submit,
            allow_while_locked,
        } => {
            client
                .act(&PhoneAction {
                    action: Some("type_text".into()),
                    text: Some(text),
                    type_method: Some(method),
                    clear,
                    submit,
                    allow_while_locked,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Key {
            key,
            count,
            allow_while_locked,
        } => {
            client
                .act(&PhoneAction {
                    action: Some("press_key".into()),
                    key: Some(key),
                    count: Some(count),
                    allow_while_locked,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Button { button, hold } => {
            client
                .act(&PhoneAction {
                    action: Some("press_button".into()),
                    button: Some(button),
                    hold,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Home { allow_while_locked } => {
            client
                .act(&PhoneAction {
                    action: Some("home".into()),
                    allow_while_locked,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Launch {
            bundle_id,
            kill_existing,
            allow_while_locked,
        } => {
            client
                .act(&PhoneAction {
                    action: Some("launch_app".into()),
                    bundle_id: Some(bundle_id),
                    kill_existing,
                    allow_while_locked,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Terminate { bundle_id } => {
            client
                .act(&PhoneAction {
                    action: Some("terminate_app".into()),
                    bundle_id: Some(bundle_id),
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Rotate { direction } => {
            client
                .act(&PhoneAction {
                    action: Some("rotate".into()),
                    direction: Some(direction),
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Act(args) => {
            let act = args.into_phone_action(session)?;
            client.act(&act).await
        }
        Commands::Batch {
            steps_json,
            observe_after,
            args_json,
            continue_on_error,
            list_elements_at_end,
        } => {
            let steps = load_batch_steps(&steps_json)?;
            let args = match args_json.as_deref() {
                None => None,
                Some(raw) => match serde_json::from_str::<Value>(raw)? {
                    Value::Object(map) => Some(map),
                    _ => {
                        return Err(agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            "--args-json must be a JSON object of template values",
                        ));
                    }
                },
            };
            client
                .batch_with_options(
                    &steps,
                    args.as_ref(),
                    &agent_iphone_core::BatchOptions {
                        stop_on_error: !continue_on_error,
                        observe_after,
                        som: false,
                        include_image: false,
                        list_elements_at_end,
                        session_key: session,
                        ..Default::default()
                    },
                )
                .await
        }
        Commands::Wait {
            text,
            gone_text,
            screen_changed,
            timeout,
        } => {
            client
                .wait(&WaitOptions {
                    text,
                    gone_text,
                    screen_changed,
                    timeout,
                    include_image: false,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::WaitAuth {
            timeout,
            until_unlocked,
        } => {
            client
                .wait_auth(&WaitAuthOptions {
                    timeout,
                    until_unlocked,
                    include_image: false,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::WaitReady(wr_args) => {
            let WaitReadyArgs {
                timeout,
                interval,
                no_wait_lock,
                no_wait_unlocked,
                no_wait_unpaused,
                gone_bundle_ids,
                gone_apps,
                auto_acquire,
                owner,
                reason,
                ttl,
            } = *wr_args;
            client
                .wait_ready(&WaitReadyOptions {
                    timeout,
                    interval,
                    wait_lock: !no_wait_lock,
                    wait_unlocked: !no_wait_unlocked,
                    wait_unpaused: !no_wait_unpaused,
                    gone_bundle_id: None,
                    gone_bundle_ids,
                    gone_app: None,
                    gone_apps,
                    auto_acquire,
                    owner,
                    reason,
                    ttl,
                    session_key: session,
                })
                .await
        }
        Commands::Lock(lock_args) => {
            let LockArgs {
                operation,
                owner,
                reason,
                ttl,
                auto_acquire,
                timeout,
                interval,
                end_keep_awake,
                force,
            } = *lock_args;
            let op = operation.trim().to_ascii_lowercase();
            if matches!(op.as_str(), "wait" | "watch") {
                let resp = client
                    .wait_control_lock(&WaitLockOptions {
                        session_key: session,
                        owner,
                        reason,
                        ttl,
                        auto_acquire,
                        timeout,
                        interval,
                    })
                    .await?;
                Ok(serde_json::to_value(resp)?)
            } else if op == "release" && force {
                let resp = client
                    .force_release_control_lock_local_operator(end_keep_awake)
                    .await?;
                let ep = default_ipc_endpoint();
                let _ = call_ipc(
                    &ep,
                    "daemon_sleep",
                    serde_json::json!({ "end_keep_awake": end_keep_awake }),
                )
                .await;
                Ok(serde_json::to_value(resp)?)
            } else {
                let resp = client
                    .control_lock(
                        &op,
                        session.as_deref(),
                        owner.as_deref(),
                        reason.as_deref(),
                        ttl,
                        end_keep_awake,
                    )
                    .await?;
                Ok(serde_json::to_value(resp)?)
            }
        }
        Commands::Stop { reason, clear, .. } => {
            if clear {
                client.verify_operator_lineage()?;
                let res = if let Some(ref target_udid) = udid {
                    let dev_dir = device_runtime_dir_for(client.base_runtime_dir(), target_udid)?;
                    let dev_client = client.for_fleet_device(client.backend().clone(), dev_dir);
                    dev_client.resume_local_operator().await?
                } else {
                    client.resume_local_operator().await?
                };
                Ok(res)
            } else {
                let r = reason.or_else(|| Some("stopped by user".to_string()));
                client.pause(r).await
            }
        }
        Commands::Pause { reason, .. } => client.pause(reason).await,
        Commands::Resume => {
            client.verify_operator_lineage()?;
            let res = if let Some(ref target_udid) = udid {
                let dev_dir = device_runtime_dir_for(client.base_runtime_dir(), target_udid)?;
                let dev_client = client.for_fleet_device(client.backend().clone(), dev_dir);
                dev_client.resume_local_operator().await?
            } else {
                client.resume_local_operator().await?
            };
            Ok(res)
        }
        Commands::Push(push_args) => {
            let PushArgs {
                local_path,
                remote_path,
                domain,
                identifier,
                transport,
            } = *push_args;
            let dom = parse_file_domain_strict(&domain)?;
            let tr = parse_file_transport_strict(&transport)?;
            client
                .push_file(
                    &local_path,
                    &remote_path,
                    dom,
                    identifier.as_deref(),
                    tr,
                    session.as_deref(),
                )
                .await
        }
        Commands::Pull(pull_args) => {
            let PullArgs {
                remote_path,
                local_path,
                overwrite,
                domain,
                identifier,
                transport,
            } = *pull_args;
            let dom = parse_file_domain_strict(&domain)?;
            let tr = parse_file_transport_strict(&transport)?;
            client
                .pull_file(
                    &remote_path,
                    &local_path,
                    overwrite,
                    dom,
                    identifier.as_deref(),
                    tr,
                )
                .await
        }
        Commands::Dnd { action, focus } => {
            client
                .dnd(&action, focus.as_deref(), None, session.as_deref())
                .await
        }
        Commands::Syslog {
            action,
            pid,
            after,
            grep,
            max,
        } => {
            client
                .syslog(
                    &action,
                    &SyslogFilter {
                        pid,
                        after,
                        grep,
                        max,
                        ..Default::default()
                    },
                )
                .await
        }
        Commands::Record {
            action,
            output,
            display_id,
            rotation,
            max_seconds,
        } => {
            if action.eq_ignore_ascii_case("clip") {
                let dur = validate_clip_duration(max_seconds.unwrap_or(3.0))?;
                let _ = client
                    .record("start", output.as_deref(), display_id, rotation, Some(dur))
                    .await?;
                tokio::select! {
                    _ = tokio::time::sleep(std::time::Duration::from_secs_f64(dur + 0.5)) => {}
                    _ = agent_iphone_core::wait_for_shutdown_signal() => {}
                }
                client.record("stop", None, None, None, None).await
            } else {
                client
                    .record(
                        &action,
                        output.as_deref(),
                        display_id,
                        rotation,
                        max_seconds,
                    )
                    .await
            }
        }
        Commands::Scripts => Ok(serde_json::json!({ "ok": true, "scripts": list_scripts() })),
        Commands::Script {
            expr,
            code,
            file,
            name,
            show,
            args_json,
            timeout_s,
        } => {
            if let Some(show_name) = show {
                let s = find_script(&show_name).ok_or_else(|| {
                    agent_iphone_core::CoreError::coded("NOT_FOUND", "saved script not found")
                })?;
                return Ok(serde_json::json!({ "ok": true, "script": s }));
            }
            let file_src = match file {
                Some(path) => Some(std::fs::read_to_string(&path).map_err(|e| {
                    agent_iphone_core::CoreError::coded(
                        "INVALID_PARAMS",
                        format!("failed to read script file {}: {e}", path.display()),
                    )
                })?),
                None => None,
            };
            let src = match (code.or(file_src).or(expr), name) {
                (Some(c), _) => c,
                (None, Some(n)) => {
                    find_script(&n)
                        .ok_or_else(|| {
                            agent_iphone_core::CoreError::coded(
                                "NOT_FOUND",
                                "saved script not found",
                            )
                        })?
                        .source
                }
                _ => {
                    return Err(agent_iphone_core::CoreError::coded(
                        "INVALID_PARAMS",
                        "Provide --code / -e / --file / positional expression, --name, or --show",
                    ));
                }
            };
            let args: Map<String, Value> = match args_json {
                Some(j) => serde_json::from_str(&j)?,
                None => Map::new(),
            };
            let res = run_script(
                client,
                src,
                ScriptRunOptions {
                    args,
                    timeout_s,
                    memory_mb: None,
                    session_key: session,
                },
            )
            .await?;
            Ok(serde_json::to_value(res)?)
        }
        Commands::Connect {
            action,
            ip,
            port,
            tailnet_ip,
        } => {
            let eff_tailnet = tailnet_ip.or(cli_tailnet_ip);
            let act_lower = action.trim().to_ascii_lowercase();
            if !matches!(
                act_lower.as_str(),
                "connect"
                    | "list"
                    | "remove"
                    | "pair"
                    | "pair_usb"
                    | "pair-usb"
                    | "tailnet"
                    | "tailnet_plan"
            ) && ip.is_none()
            {
                // Shorthand: `agent-iphone connect 192.168.0.14`
                client
                    .connect_with_tailnet(
                        "connect",
                        Some(&action),
                        port,
                        udid.as_deref(),
                        eff_tailnet.as_deref(),
                    )
                    .await
            } else {
                client
                    .connect_with_tailnet(
                        &act_lower,
                        ip.as_deref(),
                        port,
                        udid.as_deref(),
                        eff_tailnet.as_deref(),
                    )
                    .await
            }
        }
        Commands::Doctor {
            device,
            reset_stream,
            install_ddi,
            ddi_manifest,
            reveal_developer_mode,
            bundle,
            fix,
        } => {
            let mut fix_report: Option<Value> = None;
            if fix {
                fix_report = Some(run_doctor_fix(client.runtime_dir()));
            }
            let mut res = client.doctor(reset_stream, device || install_ddi).await?;
            let is_mock = client.backend().is_mock();
            if reveal_developer_mode && !is_mock {
                let dev_report = match tokio::time::timeout(
                    Duration::from_secs(5),
                    agent_iphone_protocol::reveal_developer_mode_usb(udid.as_deref()),
                )
                .await
                {
                    Ok(Ok(report)) => serde_json::to_value(report).unwrap_or_else(
                        |_| serde_json::json!({ "ok": true, "action": "reveal_developer_mode" }),
                    ),
                    Ok(Err(err)) => serde_json::json!({
                        "ok": false,
                        "action": "reveal_developer_mode",
                        "error": err.to_string(),
                    }),
                    Err(_) => serde_json::json!({
                        "ok": false,
                        "action": "reveal_developer_mode",
                        "error": "AMFI reveal_developer_mode timed out after 5s",
                    }),
                };
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("developer_mode".into(), dev_report);
                }
            }
            if (device || install_ddi)
                && !is_mock
                && let Ok(Ok(bt)) = tokio::time::timeout(
                    Duration::from_secs(3),
                    agent_iphone_protocol::fetch_usb_battery_thermal_info(udid.as_deref()),
                )
                .await
                && let Ok(bt_val) = serde_json::to_value(bt)
                && let Some(obj) = res.as_object_mut()
            {
                obj.insert("battery_thermal".into(), bt_val);
            }
            if install_ddi {
                let ddi_report =
                    run_live_ddi_install(client.clone(), &res, ddi_manifest.as_deref()).await;
                let succeeded = ddi_report
                    .get("installed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || ddi_report
                        .get("already_mounted")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("ddi_install".into(), ddi_report);
                    if !succeeded {
                        obj.insert("ok".into(), Value::Bool(false));
                    }
                }
            }
            if let Some(fixes) = fix_report
                && let Some(obj) = res.as_object_mut()
            {
                obj.insert("fix".into(), fixes);
            }
            if let Some(ref bundle_path) = bundle {
                let meta = write_doctor_bundle(bundle_path, &res, &client).map_err(|e| {
                    agent_iphone_core::CoreError::coded("DOCTOR_BUNDLE_FAILED", e.to_string())
                })?;
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("bundle".into(), meta);
                }
            }
            Ok(res)
        }
        Commands::Glimpse {
            ref_id,
            x,
            y,
            radius,
            bounds,
            padding,
            zoom,
            max_dim,
            format,
            som,
            interactive_only,
            point_coords,
            output,
            refresh,
        } => {
            let parsed_bounds = match bounds.as_deref() {
                Some(raw) => {
                    let [bx, by, bw, bh] = parse_bounds_csv(raw).map_err(|msg| {
                        agent_iphone_core::CoreError::coded("INVALID_PARAMS", msg)
                    })?;
                    Some(agent_iphone_core::Bounds {
                        x: bx,
                        y: by,
                        width: bw,
                        height: bh,
                    })
                }
                None => None,
            };
            let opts = agent_iphone_core::service::GlimpseOptions {
                ref_id,
                x,
                y,
                radius_px: radius,
                bounds: parsed_bounds,
                padding_px: padding,
                zoom,
                max_dim,
                image_format: format,
                draw_som: som,
                interactive_only_som: interactive_only,
                point_coords,
                output_path: output,
                refresh,
                ..Default::default()
            };
            client.glimpse(&opts).await
        }
        Commands::Diagnose {
            output,
            html,
            otel_out,
        } => {
            let mut res = client.diagnose(output.as_deref()).await?;
            let entries = client.journal().recent(200);
            if let Some(ref html_path) = html {
                replay_report::write_html_replay_report(html_path, &res, &entries).map_err(
                    |e| agent_iphone_core::CoreError::coded("HTML_REPORT_FAILED", e.to_string()),
                )?;
                if let Some(obj) = res.as_object_mut() {
                    obj.insert(
                        "html_report_path".into(),
                        Value::String(html_path.display().to_string()),
                    );
                }
            }
            if let Some(ref otel_path) = otel_out {
                replay_report::write_otel_trace_json(otel_path, &res, &entries).map_err(|e| {
                    agent_iphone_core::CoreError::coded("OTEL_EXPORT_FAILED", e.to_string())
                })?;
                if let Some(obj) = res.as_object_mut() {
                    obj.insert(
                        "otel_trace_path".into(),
                        Value::String(otel_path.display().to_string()),
                    );
                }
            }
            Ok(res)
        }
        Commands::Crashes {
            process,
            limit,
            include_retired,
        } => {
            client
                .crashes_filtered(limit, process.as_deref(), include_retired)
                .await
        }
        Commands::FillSecret {
            handle,
            clear,
            submit,
            type_method,
            approval_card_id,
        } => {
            let parsed = SecretHandle::parse_uri(&handle)?;
            client
                .fill_secret(&FillSecretRequest {
                    handle: parsed,
                    clear,
                    submit,
                    type_method,
                    session_key: session,
                    approval_card_id,
                    require_human_approval: client.policy().require_human_approval,
                })
                .await
        }
        Commands::Unlock { passcode } => {
            let passcode = SecretHandle::parse_uri(&passcode)?;
            client
                .unlock_with_passcode(&UnlockRequest {
                    passcode,
                    session_key: session,
                })
                .await
        }
        Commands::Approvals(approvals_args) => match approvals_args.action {
            None | Some(ApprovalsCommand::Status) => {
                let pending = client.approval_broker().list_pending_checked()?;
                let passkeys = client.approval_broker().list_passkeys();
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "status",
                    "pending_count": pending.len(),
                    "passkey_count": passkeys.len(),
                    "passkey_enforced": client.approval_broker().is_passkey_enforced(),
                    "pending": pending,
                }))
            }
            Some(ApprovalsCommand::Migrate) => {
                client.verify_operator_lineage()?;
                let count = client.approval_broker().migrate_legacy_unsigned_store()?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "migrate",
                    "preserved_passkeys": count,
                }))
            }
            Some(ApprovalsCommand::Reset) => {
                client.verify_operator_lineage()?;
                client.approval_broker().reset_store()?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "reset",
                    "reset": true,
                }))
            }
            Some(ApprovalsCommand::ServeBroker { .. }) => unreachable!(),
        },
        Commands::Approve {
            card_id,
            decision,
            by,
            passkey_assertion_json,
            require_tty,
        } => {
            client.verify_operator_lineage()?;
            let passkey_assertion: Option<PasskeyAssertion> = match passkey_assertion_json {
                Some(raw) if !raw.trim().is_empty() => {
                    Some(serde_json::from_str(&raw).map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            format!("Invalid --passkey-assertion-json payload: {e}"),
                        )
                    })?)
                }
                _ => None,
            };
            if require_tty
                || client.policy().require_human_approval
                || std::env::var_os("AGENT_IPHONE_ENFORCE_OPERATOR_TTY").is_some()
            {
                verify_interactive_operator_tty_or_passkey(passkey_assertion.is_some())?;
            }
            let kind = match decision.trim().to_ascii_lowercase().as_str() {
                "allow_once" | "approve" | "approved" | "allow" | "yes" => {
                    ApprovalDecisionKind::AllowOnce
                }
                "allow_task" => ApprovalDecisionKind::AllowTask,
                "allow_always" => ApprovalDecisionKind::AllowAlways,
                "deny" | "reject" | "rejected" | "no" => ApprovalDecisionKind::Deny,
                "take_over" | "takeover" => ApprovalDecisionKind::TakeOver,
                other => {
                    return Err(agent_iphone_core::CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Unsupported decision {other:?}; expected allow_once, allow_task, allow_always, deny, or take_over"
                        ),
                    ));
                }
            };
            let card =
                client.decide_approval_operator(&card_id, kind, &by, passkey_assertion.as_ref())?;
            Ok(serde_json::json!({
                "ok": true,
                "approval": card,
            }))
        }
        Commands::Passkey { action } => {
            client.verify_operator_lineage()?;
            match action.unwrap_or(PasskeyCommand::List) {
                PasskeyCommand::List => {
                    let passkeys = client.approval_broker().list_passkeys();
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "list",
                        "count": passkeys.len(),
                        "passkeys": passkeys,
                    }))
                }
                PasskeyCommand::Revoke { credential_id } => {
                    let revoked = client.approval_broker().revoke_passkey(&credential_id)?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "revoke",
                        "credential_id": credential_id,
                        "revoked": revoked,
                    }))
                }
                PasskeyCommand::Invite { rp_id, ttl_secs } => {
                    let invite = client
                        .approval_broker()
                        .issue_passkey_enrollment_invite(rp_id, Some(ttl_secs))?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "invite",
                        "invite_id": invite.invite_id,
                        "enrollment_token": invite.enrollment_token,
                        "rp_id": invite.rp_id,
                        "issued_at_ms": invite.issued_at_ms,
                        "expires_at_ms": invite.expires_at_ms,
                    }))
                }
            }
        }
        Commands::Estop {
            device,
            clear,
            reason,
            ..
        } => {
            if clear {
                client.verify_operator_lineage()?;
            }
            if let Some(ref udid) = device {
                let dev_dir = device_runtime_dir_for(client.base_runtime_dir(), udid)?;
                let dev_lock = ControlLock::for_runtime_dir(client.backend().is_mock(), &dev_dir);
                let device_status = if clear {
                    dev_lock.clear_estop()?
                } else {
                    dev_lock.trigger_estop(reason.as_deref().unwrap_or("cli estop"))?
                };
                let global_state = client.estop_status()?;
                Ok(serde_json::json!({
                    "ok": true,
                    "device": udid,
                    "lock_estop": global_state,
                    "device_estop": device_status,
                }))
            } else {
                let lock_state = if clear {
                    let st = client.clear_estop_operator()?;
                    client.clear_legacy_locks();
                    st
                } else if let Some(ref r) = reason {
                    client.trigger_estop(r.clone())?
                } else {
                    client.estop_status()?
                };
                Ok(serde_json::json!({
                    "ok": true,
                    "device": Value::Null,
                    "lock_estop": lock_state,
                    "device_estop": Value::Null,
                }))
            }
        }
        Commands::ClearTaint { force } => {
            client.verify_operator_lineage()?;
            let state = if let Some(ref target_udid) = udid {
                let dev_dir = device_runtime_dir_for(client.base_runtime_dir(), target_udid)?;
                let dev_taint = agent_iphone_core::TaintTracker::new()
                    .with_disk_path(dev_dir.join(agent_iphone_core::SESSION_TAINT_FILENAME));
                dev_taint.clear_taint(force)?
            } else {
                client.clear_taint_operator(force)?
            };
            Ok(serde_json::json!({
                "ok": true,
                "force": force,
                "taint": state,
            }))
        }
        Commands::QuarantineClear { device } => {
            let cleared = client.clear_quarantine_operator(&device)?;
            Ok(serde_json::json!({
                "ok": true,
                "device": device,
                "cleared": cleared,
            }))
        }
        Commands::KillSwitch { reset, trip } => {
            let ks = if reset {
                client.verify_operator_lineage()?;
                client.reset_kill_switch_operator()?
            } else if trip.is_some() {
                serde_json::json!({
                    "tripped": false,
                    "disabled": true,
                    "trip_count": client.kill_switch().trip_count(),
                    "reason": Value::Null,
                    "message": "Hardware kill-switch is disabled; run `agent-iphone stop` from a local terminal to halt AI control.",
                })
            } else {
                client.kill_switch_status()
            };
            Ok(serde_json::json!({
                "ok": true,
                "kill_switch": ks,
            }))
        }
        Commands::Webview {
            action,
            app_id,
            page_id,
            expr,
            await_promise,
        } => {
            client
                .webview(
                    &action,
                    app_id.as_deref(),
                    page_id,
                    expr.as_deref(),
                    await_promise,
                    session.as_deref(),
                )
                .await
        }
        Commands::Macro(macro_args) => {
            let MacroArgs {
                action,
                name,
                path,
                steps_json,
                description,
            } = *macro_args;
            match action.trim().to_ascii_lowercase().as_str() {
                "record" => {
                    let macro_name = name.unwrap_or_else(|| "recorded-macro".into());
                    let mut rec = MacroRecorder::start(macro_name, description.unwrap_or_default());
                    if let Some(raw_steps) = steps_json {
                        let actions: Vec<PhoneAction> = serde_json::from_str(&raw_steps)?;
                        for act in actions {
                            rec.record_action(act)?;
                        }
                    }
                    let recording = rec.stop();
                    recording.save_json(&path)?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "record",
                        "path": path.display().to_string(),
                        "step_count": recording.steps.len(),
                    }))
                }
                "replay" => {
                    let recording = MacroRecording::load_json(&path)?;
                    let outcome = MacroReplayer::new(&client).replay(&recording).await?;
                    Ok(serde_json::json!({
                        "ok": outcome.is_completed(),
                        "action": "replay",
                        "path": path.display().to_string(),
                        "outcome": outcome,
                    }))
                }
                other => Err(agent_iphone_core::CoreError::coded(
                    "INVALID_PARAMS",
                    format!("Unsupported macro action {other:?}; expected 'record' or 'replay'"),
                )),
            }
        }
        Commands::Ddi {
            action,
            dir,
            manifest,
            base_url,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "status" => client.ddi_status().await,
            "mount" => {
                if let Some(manifest_path) = manifest {
                    let raw = std::fs::read_to_string(&manifest_path)?;
                    let catalog = agent_iphone_protocol::ddi::parse_ddi_manifest_json(&raw)
                        .map_err(|e| {
                            agent_iphone_core::CoreError::coded(
                                "INVALID_PARAMS",
                                format!(
                                    "Failed to parse DDI manifest {}: {e}",
                                    manifest_path.display()
                                ),
                            )
                        })?;
                    let ios_version_str = client
                        .status()
                        .await
                        .ok()
                        .and_then(|s| {
                            s.get("ios_version")
                                .or_else(|| s.get("os_version"))
                                .or_else(|| s.get("product_version"))
                                .and_then(Value::as_str)
                                .map(ToString::to_string)
                        })
                        .unwrap_or_else(|| "27.0".to_string());
                    let device_os = IosOsVersion::parse(&ios_version_str)
                        .unwrap_or(IosOsVersion::new(27, 0, 0));
                    let cache_dir = agent_iphone_protocol::ddi::default_ddi_cache_dir();
                    let store = agent_iphone_protocol::ddi::CryptexDdiStore::new(cache_dir);
                    let fetcher = agent_iphone_protocol::HttpOrLocalDdiFetcher::default();
                    let mut mounter = LiveCliCryptexMounter {
                        client: Arc::clone(&client),
                        fallback_mounted: None,
                    };
                    let outcome = agent_iphone_protocol::ddi::ensure_ddi_installed(
                        device_os,
                        &catalog,
                        &store,
                        &fetcher,
                        &mut mounter,
                    )
                    .await
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded("DDI_MOUNT_FAILED", e.to_string())
                    })?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "mount",
                        "installed": true,
                        "already_mounted": outcome.state == agent_iphone_protocol::ddi::DdiInstallState::AlreadyMounted,
                        "manifest_path": manifest_path.display().to_string(),
                        "outcome": outcome,
                    }))
                } else {
                    client
                        .auto_mount_ddi(dir.as_deref(), base_url.as_deref())
                        .await
                }
            }
            other => Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported ddi action {other:?}; expected 'status' or 'mount'"),
            )),
        },
        Commands::Models { action } => {
            let sub = action.unwrap_or(ModelsCommand::Status { dir: None });
            match sub {
                ModelsCommand::Status { dir } => {
                    Ok(build_models_status_payload(dir.as_deref(), false))
                }
                ModelsCommand::Verify { dir } => {
                    Ok(build_models_status_payload(dir.as_deref(), true))
                }
                ModelsCommand::Clear {
                    dir,
                    aether_only,
                    ocr_only,
                    all,
                } => {
                    let vision = agent_iphone_vision::detect_vision_info(dir.as_deref());
                    let cache_dir = PathBuf::from(&vision.cache_dir);
                    let clear_aether = aether_only || all || !ocr_only;
                    let clear_ocr = ocr_only || all || !aether_only;
                    let mut targets: Vec<&str> = Vec::new();
                    if clear_ocr {
                        targets.extend(["ocr_det.onnx", "korean_rec.onnx", "korean_dict.txt"]);
                    }
                    if clear_aether {
                        targets.extend([
                            agent_iphone_vision::AETHER_UI_DETECT_FILENAME,
                            agent_iphone_vision::AETHER_UI_OMEGA_FILENAME,
                        ]);
                    }
                    let mut removed = Vec::new();
                    for fname in targets {
                        let p = cache_dir.join(fname);
                        if p.is_file() {
                            std::fs::remove_file(&p)?;
                            removed.push(fname.to_string());
                        }
                    }
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "clear",
                        "cache_dir": cache_dir.display().to_string(),
                        "removed": removed,
                        "removed_count": removed.len(),
                    }))
                }
                ModelsCommand::Download {
                    dir,
                    base_url,
                    aether_base_url,
                    skip_sha256,
                    variant,
                    include_aether,
                    no_aether,
                } => {
                    let env_base =
                        std::env::var(agent_iphone_vision::onnx_vision::VISION_MODEL_BASE_URL_ENV)
                            .ok()
                            .filter(|s| !s.trim().is_empty());
                    let has_custom_ocr_base = base_url
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
                        || env_base.is_some();
                    let effective_aether_base = aether_base_url
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .or_else(|| {
                            if include_aether {
                                base_url
                                    .as_deref()
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .map(ToString::to_string)
                                    .or_else(|| env_base.clone())
                            } else {
                                None
                            }
                        });
                    if skip_sha256 && !has_custom_ocr_base && effective_aether_base.is_none() {
                        return Err(agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            "`--skip-sha256` is only permitted when using a custom `--base-url` / `--aether-base-url` mirror.",
                        ));
                    }
                    let variants = parse_aether_variant_selection(&variant)?;
                    let will_download_aether = if no_aether {
                        false
                    } else if include_aether || effective_aether_base.is_some() {
                        true
                    } else {
                        !has_custom_ocr_base
                    };
                    let aether_skipped_reason: Option<String> = if will_download_aether {
                        None
                    } else if no_aether {
                        Some("skipped due to --no-aether".to_string())
                    } else {
                        Some(
                            "skipped because custom --base-url targets OCR mirror only; pass --include-aether or --aether-base-url to fetch AetherUI weights."
                                .to_string(),
                        )
                    };
                    let dir_owned = dir.clone();
                    let base_owned = base_url.clone();
                    let aether_base_owned = effective_aether_base.clone();
                    let outcomes = tokio::task::spawn_blocking(move || {
                        let mut all = agent_iphone_vision::download_vision_models_with_options(
                            dir_owned.as_deref(),
                            base_owned.as_deref(),
                            None,
                            skip_sha256,
                        )?;
                        if will_download_aether {
                            let aether_skip = skip_sha256 && aether_base_owned.is_some();
                            let aether =
                                agent_iphone_vision::download_aether_variants_with_options(
                                    dir_owned.as_deref(),
                                    &variants,
                                    aether_base_owned.as_deref(),
                                    None,
                                    aether_skip,
                                )?;
                            all.extend(aether);
                        }
                        Ok::<_, agent_iphone_vision::VisionError>(all)
                    })
                    .await
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "VISION_MODEL_DOWNLOAD_FAILED",
                            format!("Model download task join error: {e}"),
                        )
                    })?
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "VISION_MODEL_DOWNLOAD_FAILED",
                            e.to_string(),
                        )
                    })?;
                    let mut resp = serde_json::json!({
                        "ok": true,
                        "action": "download",
                        "count": outcomes.len(),
                        "outcomes": outcomes,
                        "aether_included": will_download_aether,
                    });
                    if let Some(reason) = aether_skipped_reason
                        && let Some(obj) = resp.as_object_mut()
                    {
                        obj.insert(
                            "aether_skipped_reason".into(),
                            Value::String(reason.clone()),
                        );
                        obj.insert("hint".into(), Value::String(reason));
                    }
                    Ok(resp)
                }
                ModelsCommand::DownloadAether {
                    dir,
                    base_url,
                    skip_sha256,
                    variant,
                } => {
                    let effective_base = base_url
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .or_else(|| {
                            std::env::var("AGENT_IPHONE_AETHER_BASE_URL")
                                .ok()
                                .filter(|s| !s.trim().is_empty())
                        })
                        .or_else(|| {
                            std::env::var(
                                agent_iphone_vision::onnx_vision::VISION_MODEL_BASE_URL_ENV,
                            )
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                        });
                    if skip_sha256 && effective_base.is_none() {
                        return Err(agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            "`--skip-sha256` is only permitted when using a custom `--base-url` mirror.",
                        ));
                    }
                    let variants = parse_aether_variant_selection(&variant)?;
                    let dir_owned = dir.clone();
                    let outcomes = tokio::task::spawn_blocking(move || {
                        agent_iphone_vision::download_aether_variants_with_options(
                            dir_owned.as_deref(),
                            &variants,
                            effective_base.as_deref(),
                            None,
                            skip_sha256,
                        )
                    })
                    .await
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "VISION_MODEL_DOWNLOAD_FAILED",
                            format!("Aether download task join error: {e}"),
                        )
                    })?
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "VISION_MODEL_DOWNLOAD_FAILED",
                            e.to_string(),
                        )
                    })?;
                    let vision = agent_iphone_vision::detect_vision_info(dir.as_deref());
                    let aether_auto_routing_ready = agent_iphone_vision::aether_auto_routing_ready(
                        std::path::Path::new(&vision.cache_dir),
                    );
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "download-aether",
                        "variant": variant,
                        "count": outcomes.len(),
                        "outcomes": outcomes,
                        "aether_auto_routing_ready": aether_auto_routing_ready,
                        "vision": vision,
                    }))
                }
                ModelsCommand::InstallAether { dir, file, omega } => {
                    let dir_owned = dir.clone();
                    let outcome = tokio::task::spawn_blocking(move || {
                        agent_iphone_vision::install_aether_ui_model(
                            &file,
                            dir_owned.as_deref(),
                            omega,
                        )
                    })
                    .await
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "VISION_MODEL_INSTALL_FAILED",
                            format!("Model install task join error: {e}"),
                        )
                    })?
                    .map_err(|e| {
                        agent_iphone_core::CoreError::coded(
                            "VISION_MODEL_INSTALL_FAILED",
                            e.to_string(),
                        )
                    })?;
                    let vision = agent_iphone_vision::detect_vision_info(dir.as_deref());
                    Ok(serde_json::json!({
                        "ok": true,
                        "action": "install-aether",
                        "outcome": outcome,
                        "vision": vision,
                    }))
                }
            }
        }
        Commands::Wda(wda_args) => match wda_args.action {
            WdaCommand::Sign {
                ipa,
                out,
                mobileprovision,
                cert,
                key,
                apple_ca,
                allow_self_signed,
                target_udid,
                bundle_id,
                team_id,
                common_name,
            } => {
                let ipa_bytes = std::fs::read(&ipa)?;
                let (identity, mobileprovision_bytes, signing_mode, effective_bundle_id) =
                    resolve_wda_signing_materials(
                        mobileprovision.as_deref(),
                        cert.as_deref(),
                        key.as_deref(),
                        &apple_ca,
                        allow_self_signed,
                        target_udid.as_deref(),
                        team_id.as_deref(),
                        bundle_id.as_deref(),
                        &common_name,
                    )?;
                let opts = agent_iphone_protocol::SignIpaOptions {
                    bundle_id_override: effective_bundle_id.or(bundle_id),
                    ..Default::default()
                };
                let report = agent_iphone_protocol::resign_ipa_with_identity(
                    &ipa_bytes,
                    &identity,
                    &mobileprovision_bytes,
                    &opts,
                )
                .map_err(agent_iphone_core::CoreError::from)?;
                if let Some(parent) = out.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&out, &report.ipa_bytes)?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "sign",
                    "signing_mode": signing_mode,
                    "out": out.display().to_string(),
                    "original_bundle_id": report.original_bundle_id,
                    "signed_bundle_id": report.signed_bundle_id,
                    "team_id": report.team_id,
                    "stripped_plugins": report.stripped_plugins,
                    "signed_binaries": report.signed_binaries,
                }))
            }
            WdaCommand::Verify { macho } => {
                let bytes = std::fs::read(&macho)?;
                let report = agent_iphone_protocol::verify_macho_code_signature(&bytes)
                    .map_err(agent_iphone_core::CoreError::from)?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "verify",
                    "macho": macho.display().to_string(),
                    "report": report,
                }))
            }
            WdaCommand::Install {
                ipa,
                mobileprovision,
                cert,
                key,
                apple_ca,
                allow_self_signed,
                target_udid,
                bundle_id,
                team_id,
                common_name,
                confirm_risky,
                approval_card_id,
            } => {
                let ipa_bytes = std::fs::read(&ipa)?;
                let (identity, mobileprovision_bytes, signing_mode, effective_bundle_id) =
                    resolve_wda_signing_materials(
                        mobileprovision.as_deref(),
                        cert.as_deref(),
                        key.as_deref(),
                        &apple_ca,
                        allow_self_signed,
                        target_udid.as_deref(),
                        team_id.as_deref(),
                        bundle_id.as_deref(),
                        &common_name,
                    )?;
                let opts = agent_iphone_protocol::SignIpaOptions {
                    bundle_id_override: effective_bundle_id.or(bundle_id),
                    ..Default::default()
                };
                let mut res = client
                    .resign_and_install_wda(
                        &ipa_bytes,
                        &identity,
                        &mobileprovision_bytes,
                        &opts,
                        true,
                        confirm_risky,
                        approval_card_id,
                        session,
                    )
                    .await?;
                if let Some(obj) = res.as_object_mut() {
                    obj.insert(
                        "signing_mode".into(),
                        serde_json::Value::String(signing_mode.into()),
                    );
                }
                Ok(res)
            }
        },
        Commands::Relay(relay_args) => match relay_args.action {
            RelayCommand::Keygen => {
                let secret = agent_iphone_protocol::PairingSecret::generate()
                    .map_err(agent_iphone_core::CoreError::from)?;
                Ok(serde_json::json!({
                    "ok": true,
                    "pairing_secret": secret.to_base64url(),
                }))
            }
            RelayCommand::Ping {
                relay,
                room,
                session_id,
                secret_handle,
                timeout_secs,
            } => {
                let parsed = SecretHandle::parse_uri(&secret_handle)?;
                let resolved = CompositeSecretProvider::default_production()
                    .resolve(&parsed)
                    .await?;
                let pairing_secret =
                    agent_iphone_protocol::PairingSecret::from_base64url(resolved.as_str()?)
                        .map_err(agent_iphone_core::CoreError::from)?;
                let timeout = std::time::Duration::from_secs(timeout_secs.max(1));
                // B3: Use shared `--session-id` (defaulting to `--room`) to match `agent-iphone-mcp --relay-addr`.
                let effective_session = session_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&room)
                    .to_string();
                let controller = agent_iphone_protocol::WanRelayMuxController::connect(
                    relay,
                    &room,
                    &effective_session,
                    &pairing_secret,
                    timeout,
                )
                .await
                .map_err(agent_iphone_core::CoreError::from)?;
                let (rtt_ms, timeout_profile) = controller
                    .ping_rtt(timeout)
                    .await
                    .map_err(agent_iphone_core::CoreError::from)?;
                Ok(serde_json::json!({
                    "ok": true,
                    "action": "ping",
                    "relay": relay.to_string(),
                    "room": room,
                    "rtt_ms": rtt_ms,
                    "timeout_profile": timeout_profile,
                }))
            }
            RelayCommand::Serve { .. } => unreachable!(),
        },
        Commands::LiveActivities => client.live_activities().await,
        Commands::Clipboard {
            action,
            text,
            image,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "get" | "paste" | "read" => client.clipboard_get().await,
            "set" | "copy" | "write" => {
                client
                    .clipboard_set(text.as_deref(), image.as_deref(), session.as_deref())
                    .await
            }
            other => Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported clipboard subcommand {other:?}; expected 'get' or 'set'."),
            )),
        },
        Commands::Alert {
            action,
            label,
            confirm_risky,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "status" | "get" | "check" => client.alert_status().await,
            "dismiss" | "cancel" => {
                client
                    .act(&PhoneAction {
                        action: Some("handle_alert".into()),
                        prefer: Some("cancel".into()),
                        label,
                        confirm_risky,
                        session_key: session,
                        ..PhoneAction::default()
                    })
                    .await
            }
            "accept" | "allow" | "ok" => {
                client
                    .act(&PhoneAction {
                        action: Some("handle_alert".into()),
                        prefer: Some("accept".into()),
                        label,
                        confirm_risky,
                        session_key: session,
                        ..PhoneAction::default()
                    })
                    .await
            }
            "tap" => {
                let lbl = label.ok_or_else(|| {
                    agent_iphone_core::CoreError::coded(
                        "INVALID_PARAMS",
                        "alert tap requires a button label (e.g. `agent-iphone alert tap \"Allow\"`).",
                    )
                })?;
                client
                    .act(&PhoneAction {
                        action: Some("handle_alert".into()),
                        label: Some(lbl),
                        confirm_risky,
                        session_key: session,
                        ..PhoneAction::default()
                    })
                    .await
            }
            other => Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "Unsupported alert subcommand {other:?}; expected 'status', 'dismiss', 'accept', or 'tap'."
                ),
            )),
        },
        Commands::AxAction {
            selector,
            action,
            confirm_risky,
        } => {
            let trimmed = selector.trim();
            let (element_ref, sel_val) = if trimmed.starts_with('@') {
                (Some(trimmed.to_string()), None)
            } else {
                (None, Some(Value::String(trimmed.to_string())))
            };
            client
                .act(&PhoneAction {
                    action: Some("ax_action".into()),
                    ax_action: Some(action),
                    element_ref,
                    selector: sel_val,
                    confirm_risky,
                    session_key: session,
                    ..PhoneAction::default()
                })
                .await
        }
        Commands::Pilot(pilot_args) => {
            let PilotArgs {
                goal,
                provider,
                base_url,
                model,
                api_key_handle,
                max_steps,
                max_duration_secs,
                confirm_risky,
            } = *pilot_args;
            let parsed_provider = PilotProvider::parse(&provider).ok_or_else(|| {
                agent_iphone_core::CoreError::coded(
                    "INVALID_PARAMS",
                    format!(
                        "Unsupported pilot provider {provider:?}; expected 'openai' or 'anthropic'"
                    ),
                )
            })?;
            let default_base = match parsed_provider {
                PilotProvider::OpenAiCompatible => "https://api.openai.com/v1",
                PilotProvider::AnthropicMessages => "https://api.anthropic.com",
            };
            let default_model = match parsed_provider {
                PilotProvider::OpenAiCompatible => "gpt-4o",
                PilotProvider::AnthropicMessages => "claude-3-5-sonnet-latest",
            };
            let mut cfg = PilotConfig::new(
                goal,
                parsed_provider,
                base_url.as_deref().unwrap_or(default_base),
                model.as_deref().unwrap_or(default_model),
            )
            .with_confirm_risky(confirm_risky)
            .with_trusted_operator_config(true);
            if let Some(handle) = api_key_handle {
                cfg = cfg.with_api_key_handle(handle);
            }
            if let Some(ms) = max_steps {
                cfg = cfg.with_max_steps(ms);
            }
            if let Some(secs) = max_duration_secs {
                cfg = cfg.with_max_duration(std::time::Duration::from_secs(secs.max(1)));
            }
            if let Some(sk) = session {
                cfg = cfg.with_session_key(sk);
            }
            client.run_pilot(&cfg).await
        }
        Commands::OpenUrl {
            url,
            bundle_id,
            confirm_risky,
            observe_after,
        } => {
            client
                .open_url_with_options(
                    &url,
                    bundle_id.as_deref(),
                    confirm_risky,
                    observe_after,
                    None,
                    session,
                )
                .await
        }
        Commands::App {
            action,
            target,
            upgrade,
            confirm_risky,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "install" => {
                client
                    .install_app(
                        std::path::Path::new(&target),
                        upgrade,
                        confirm_risky,
                        None,
                        session,
                    )
                    .await
            }
            "uninstall" => {
                client
                    .uninstall_app(&target, confirm_risky, None, session)
                    .await
            }
            other => Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported app action {other:?}; expected 'install' or 'uninstall'"),
            )),
        },
        Commands::DeviceEnv { action } => match action {
            DeviceEnvCommand::Location {
                lat,
                lon,
                clear,
                scenarios,
            } => {
                if clear {
                    client.clear_location(session).await
                } else if scenarios {
                    client.list_location_scenarios().await
                } else {
                    match (lat, lon) {
                        (Some(la), Some(lo)) => client.set_location(la, lo, session).await,
                        (None, None) => client.list_location_scenarios().await,
                        _ => Err(agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            "Provide both `--lat <f64>` and `--lon <f64>`, or use `--clear` / `--scenarios`",
                        )),
                    }
                }
            }
            DeviceEnvCommand::Appearance { mode } => {
                match mode.trim().to_ascii_lowercase().as_str() {
                    "status" | "get" => client.get_appearance().await,
                    "light" | "dark" => {
                        client
                            .set_appearance(&mode.trim().to_ascii_lowercase(), session)
                            .await
                    }
                    other => Err(agent_iphone_core::CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Unsupported appearance mode {other:?}; expected 'light', 'dark', or 'status'"
                        ),
                    )),
                }
            }
        },
        Commands::Files {
            path,
            domain,
            identifier,
        } => {
            let dom = FileDomain::parse(&domain).ok_or_else(|| {
                agent_iphone_core::CoreError::coded(
                    "INVALID_PARAMS",
                    format!(
                        "Unsupported file domain {domain:?}; expected appDataContainer, temporary, appGroupDataContainer, or systemCrashLogs"
                    ),
                )
            })?;
            client.list_files(dom, identifier.as_deref(), &path).await
        }
        Commands::Traffic {
            duration,
            max_packets,
            output,
            process,
            mitm,
            mitm_listen,
            mitm_export_dir,
            mitm_clear,
        } => {
            if let Some(mitm_action) = mitm {
                client
                    .mitm_proxy(
                        &mitm_action,
                        mitm_listen.as_deref(),
                        mitm_export_dir.as_deref(),
                        mitm_clear,
                    )
                    .await
            } else {
                client
                    .capture_traffic(duration, max_packets, output.as_deref(), process.as_deref())
                    .await
            }
        }
        Commands::Flow {
            path,
            flow_path,
            stop_on_error,
            heal,
            cache,
            graph,
        } => {
            let actual_path = resolve_flow_file_path(&path, flow_path.as_deref());
            let content = std::fs::read_to_string(&actual_path)?;
            let run_opts = FlowRunOptions {
                stop_on_error: stop_on_error.unwrap_or(true),
                session_key: session,
                ..Default::default()
            };
            if heal {
                let cache_path =
                    cache.unwrap_or_else(|| default_flow_cache_sidecar_path(&actual_path));
                let graph_path = graph.unwrap_or_else(|| {
                    agent_iphone_core::default_memory_dir().join("app_graph.jsonl")
                });
                let report = agent_iphone_core::FlowRunner::new(&client)
                    .with_heal(agent_iphone_core::FlowHealOptions {
                        enabled: true,
                        cache_path: Some(cache_path),
                        graph_path: Some(graph_path),
                    })
                    .run_str(&content, &run_opts)
                    .await?;
                Ok(serde_json::to_value(report)?)
            } else {
                client.run_flow(&content, run_opts).await
            }
        }
        Commands::Explore {
            max_steps,
            max_depth,
            bundle_id,
        } => {
            client
                .explore_ui(ExploreOptions {
                    max_steps,
                    max_depth,
                    confinement_bundle_id: bundle_id,
                    session_key: session,
                    ..Default::default()
                })
                .await
        }
        Commands::Mcp(_)
        | Commands::Daemon { .. }
        | Commands::AddMcp { .. }
        | Commands::Repl
        | Commands::ServeMirror { .. }
        | Commands::Completions { .. }
        | Commands::Upgrade { .. }
        | Commands::Share { .. }
        | Commands::Audio(_)
        | Commands::Canvas(_)
        | Commands::Setup { .. }
        | Commands::Trajectory(_)
        | Commands::Memory(_)
        | Commands::Eval(_)
        | Commands::Config { .. } => unreachable!(),
    }
}

fn parse_socket_mode(raw: &str) -> agent_iphone_core::CoreResult<u32> {
    let trimmed = raw.trim().trim_start_matches("0o").trim_start_matches("0O");
    if trimmed.is_empty() {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            "--socket-mode must be an octal permission mode such as 0600 or 0660.",
        ));
    }
    let mode = u32::from_str_radix(trimmed, 8).map_err(|_| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid octal --socket-mode {raw:?}; expected 0600 (default) or 0660."),
        )
    })?;
    if !matches!(mode, 0o600 | 0o660) {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsafe or unsupported --socket-mode {raw:?} ({mode:04o}); only 0600 (owner-only) or 0660 (owner+group) are permitted."
            ),
        ));
    }
    Ok(mode)
}

fn build_external_approval_broker_server(
    broker: Arc<ApprovalBroker>,
    socket: PathBuf,
    socket_mode: &str,
    allow_client_uid: &[u32],
) -> agent_iphone_core::CoreResult<ExternalApprovalBrokerServer> {
    let parsed_mode = parse_socket_mode(socket_mode)?;
    let is_tcp = socket
        .to_str()
        .map(str::trim)
        .is_some_and(|s| s.starts_with("tcp://"));
    if is_tcp && (!allow_client_uid.is_empty() || parsed_mode != 0o600) {
        return Err(agent_iphone_core::CoreError::coded(
            "BROKER_TCP_PEER_UID_UNSUPPORTED",
            "--allow-client-uid and non-default --socket-mode are unsupported on tcp:// approval broker endpoints (peer OS UID enforcement requires a Unix domain socket).",
        ));
    }
    if parsed_mode & 0o070 != 0 && allow_client_uid.is_empty() {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "--socket-mode {parsed_mode:04o} grants group access and requires at least one explicit --allow-client-uid <UID> (refusing to fail open to arbitrary group members)."
            ),
        ));
    }
    let mut server =
        ExternalApprovalBrokerServer::new(broker, socket).with_socket_mode(parsed_mode);
    if !allow_client_uid.is_empty() {
        let allowed: std::collections::BTreeSet<u32> = allow_client_uid.iter().copied().collect();
        server = server.with_allowed_peer_uids(allowed);
    }
    Ok(server)
}

#[allow(clippy::too_many_arguments)]
fn resolve_wda_signing_materials(
    mobileprovision: Option<&std::path::Path>,
    cert_path: Option<&std::path::Path>,
    key_path: Option<&std::path::Path>,
    apple_ca_paths: &[PathBuf],
    allow_self_signed: bool,
    target_udid: Option<&str>,
    team_id_override: Option<&str>,
    bundle_id_override: Option<&str>,
    common_name: &str,
) -> agent_iphone_core::CoreResult<(
    agent_iphone_protocol::SigningIdentity,
    Vec<u8>,
    &'static str,
    Option<String>,
)> {
    // Load any optional user-supplied CA certificates (`--apple-ca`).
    let mut trusted_ca_certs: Vec<Vec<u8>> = Vec::new();
    for ca_path in apple_ca_paths {
        let raw = std::fs::read(ca_path)?;
        let decoded = agent_iphone_protocol::decode_x509_certs_pem_or_der(&raw)
            .map_err(agent_iphone_core::CoreError::from)?;
        trusted_ca_certs.extend(decoded);
    }

    // Mode 2: User-supplied X.509 certificate + matching RSA private key (`--cert` & `--key`).
    if cert_path.is_some() || key_path.is_some() {
        let (Some(cp), Some(kp)) = (cert_path, key_path) else {
            return Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                "--cert and --key must be provided together.",
            ));
        };
        if mobileprovision.is_none() && !allow_self_signed {
            return Err(agent_iphone_core::CoreError::coded(
                "WDA_SELF_SIGNED_OPT_IN_REQUIRED",
                "Signing with `--cert`/`--key` without `--mobileprovision` requires synthesizing an unsigned local profile (stock iOS AMFI rejects unsigned profiles). Provide `--mobileprovision <path>` or pass `--allow-self-signed` explicitly for local/offline testing.",
            ));
        }
        let (mobileprovision_bytes, effective_team_id) =
            load_or_synthesize_wda_profile(mobileprovision, team_id_override, bundle_id_override)?;
        let cert_bytes = std::fs::read(cp)?;
        let key_bytes = std::fs::read(kp)?;
        let mut identity = agent_iphone_protocol::SigningIdentity::from_cert_and_key_bytes(
            &cert_bytes,
            &key_bytes,
            effective_team_id,
        )
        .map_err(agent_iphone_core::CoreError::from)?;
        // Attach any matching intermediate CA certs from `--apple-ca` so CMS signatures include the chain.
        let matching_intermediates: Vec<Vec<u8>> = trusted_ca_certs
            .iter()
            .filter(|ca| {
                agent_iphone_protocol::verify_x509_cert_signed_by(&identity.certificate_der, ca)
            })
            .cloned()
            .collect();
        if !matching_intermediates.is_empty() {
            identity = identity.with_intermediate_certs(matching_intermediates);
        }
        if !allow_self_signed {
            let expected_bundle = bundle_id_override.map(str::trim).filter(|s| !s.is_empty());
            let expected_udid = target_udid.map(str::trim).filter(|s| !s.is_empty());
            let ca_refs: Vec<&[u8]> = trusted_ca_certs.iter().map(Vec::as_slice).collect();
            agent_iphone_protocol::verify_signing_materials(
                &identity.certificate_der,
                &mobileprovision_bytes,
                expected_bundle,
                expected_udid,
                &ca_refs,
            )
            .map_err(|e| {
                agent_iphone_core::CoreError::coded(
                    "WDA_SELF_SIGNED_OPT_IN_REQUIRED",
                    format!(
                        "WDA signing materials failed cryptographic verification ({e}). Supply a CA-issued development certificate and CMS-signed `.mobileprovision` matching the bundle ID and device UDID (optionally with `--apple-ca <ca.cer>`), or pass `--allow-self-signed` explicitly for local/offline dev signing."
                    ),
                )
            })?;
        }
        return Ok((
            identity,
            mobileprovision_bytes,
            "provided_cert",
            bundle_id_override.map(ToOwned::to_owned),
        ));
    }

    // Mode 3: Offline self-signed development identity — MUST be explicitly opted into via
    // `--allow-self-signed` so missing signing credentials never silently report `ok: true`.
    if !allow_self_signed {
        return Err(agent_iphone_core::CoreError::coded(
            "WDA_SIGNING_CREDENTIALS_REQUIRED",
            "WDA signing requires `--cert` + `--key` + `--mobileprovision` (or install a pre-signed `.ipa` via `agent-iphone --allow-control app install <path.ipa> --confirm-risky`). Pass `--allow-self-signed` explicitly only for offline/local testing (stock iOS AMFI rejects self-signed IPAs).",
        ));
    }

    let (mobileprovision_bytes, effective_team_id) =
        load_or_synthesize_wda_profile(mobileprovision, team_id_override, bundle_id_override)?;
    let key = agent_iphone_protocol::generate_rsa2048_keypair()
        .map_err(agent_iphone_core::CoreError::from)?;
    let cert_der = agent_iphone_protocol::generate_self_signed_dev_cert_der(
        &key,
        common_name,
        &effective_team_id,
    )
    .map_err(agent_iphone_core::CoreError::from)?;
    let identity = agent_iphone_protocol::SigningIdentity {
        private_key: key,
        certificate_der: cert_der,
        intermediate_certs_der: Vec::new(),
        team_id: effective_team_id,
    };
    Ok((
        identity,
        mobileprovision_bytes,
        "self_signed",
        bundle_id_override.map(ToOwned::to_owned),
    ))
}

fn load_or_synthesize_wda_profile(
    mobileprovision: Option<&std::path::Path>,
    team_id_override: Option<&str>,
    bundle_id_override: Option<&str>,
) -> agent_iphone_core::CoreResult<(Vec<u8>, String)> {
    if let Some(path) = mobileprovision {
        let bytes = std::fs::read(path)?;
        let parsed = agent_iphone_protocol::parse_mobileprovision_plist(&bytes)
            .map_err(agent_iphone_core::CoreError::from)?;
        let effective_team = team_id_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| parsed.team_identifier.first().cloned())
            .unwrap_or_else(|| "AGENT00001".to_owned());
        Ok((bytes, effective_team))
    } else {
        let effective_team = team_id_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("AGENT00001")
            .to_owned();
        let app_id_suffix = bundle_id_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("*");
        let profile_uuid = uuid::Uuid::new_v4().to_string().to_uppercase();
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>UUID</key>
    <string>{profile_uuid}</string>
    <key>Name</key>
    <string>agent-iphone-local-dev</string>
    <key>TeamIdentifier</key>
    <array><string>{effective_team}</string></array>
    <key>ApplicationIdentifierPrefix</key>
    <array><string>{effective_team}</string></array>
    <key>Entitlements</key>
    <dict>
        <key>application-identifier</key>
        <string>{effective_team}.{app_id_suffix}</string>
        <key>com.apple.developer.team-identifier</key>
        <string>{effective_team}</string>
        <key>get-task-allow</key>
        <true/>
    </dict>
</dict>
</plist>"#
        );
        Ok((xml.into_bytes(), effective_team))
    }
}

struct LiveCliCryptexMounter {
    client: Arc<PhoneClient>,
    fallback_mounted: Option<String>,
}

#[async_trait::async_trait]
impl agent_iphone_protocol::ddi::CryptexMounter for LiveCliCryptexMounter {
    async fn mounted_ddi_build(&mut self) -> agent_iphone_protocol::ProtocolResult<Option<String>> {
        match self.client.mounted_cryptexes().await {
            Ok(cryptexes) => Ok(agent_iphone_protocol::find_mounted_ddi_cryptex(&cryptexes)
                .map(|(_, version)| version)),
            Err(_) => Ok(self.fallback_mounted.clone()),
        }
    }

    async fn mount_cryptex_bundle(
        &mut self,
        _manifest: &agent_iphone_protocol::ddi::CryptexDdiManifest,
        build_dir: &std::path::Path,
    ) -> agent_iphone_protocol::ProtocolResult<()> {
        self.client
            .install_cryptex_ddi_dir(build_dir)
            .await
            .map(|_| ())
            .map_err(|e| agent_iphone_protocol::ProtocolError::Service {
                service: "com.apple.security.cryptexd.remote".into(),
                message: e.to_string(),
            })
    }
}

async fn run_live_ddi_install(
    client: Arc<PhoneClient>,
    doctor_res: &Value,
    ddi_manifest_arg: Option<&std::path::Path>,
) -> Value {
    let cache_dir = agent_iphone_protocol::ddi::default_ddi_cache_dir();
    let preflight: Option<PreflightReport> = doctor_res
        .get("checks")
        .and_then(|c| c.get("preflight"))
        .and_then(|v| serde_json::from_value(v.clone()).ok());

    let Some(preflight) = preflight else {
        return serde_json::json!({
            "requested": true,
            "installed": false,
            "already_mounted": false,
            "cache_dir": cache_dir.display().to_string(),
            "error": "Device preflight report unavailable; cannot determine required Developer Disk Image.",
            "next_step": "Connect the iOS device over USB/Wi-Fi and re-run `agent-iphone doctor --device --install-ddi --ddi-manifest <path>`.",
        });
    };

    if !preflight.needs_ddi_install() {
        return serde_json::json!({
            "requested": true,
            "installed": false,
            "already_mounted": true,
            "status": "already_mounted",
            "mounted_ddi_build": preflight.mounted_ddi_build,
            "cache_dir": cache_dir.display().to_string(),
        });
    }

    let ios_version = doctor_res
        .get("checks")
        .and_then(|c| c.get("device_status"))
        .and_then(|s| {
            s.get("ios_version")
                .or_else(|| s.get("os_version"))
                .or_else(|| s.get("product_version"))
        })
        .and_then(Value::as_str)
        .unwrap_or("27.0");

    let manifest_path = ddi_manifest_arg.map(PathBuf::from).or_else(|| {
        let default_manifest = cache_dir.join("manifest.json");
        if default_manifest.is_file() {
            return Some(default_manifest);
        }
        let runtime_manifest = agent_iphone_core::resolve_runtime_dir()
            .join("ddi-cache")
            .join("manifest.json");
        if runtime_manifest.is_file() {
            Some(runtime_manifest)
        } else {
            None
        }
    });

    let mut catalog = Vec::new();
    let mut manifest_error: Option<String> = None;
    if let Some(ref path) = manifest_path {
        match std::fs::read_to_string(path) {
            Ok(raw) => match agent_iphone_protocol::ddi::parse_ddi_manifest_json(&raw) {
                Ok(parsed) => catalog = parsed,
                Err(err) => {
                    manifest_error = Some(format!(
                        "Failed to parse DDI manifest {}: {err}",
                        path.display()
                    ))
                }
            },
            Err(err) => {
                manifest_error = Some(format!(
                    "Failed to read DDI manifest {}: {err}",
                    path.display()
                ));
            }
        }
    }

    let plan = preflight.recommended_ddi_plan(ios_version, &catalog);

    if let Some(err) = manifest_error {
        return serde_json::json!({
            "requested": true,
            "installed": false,
            "already_mounted": false,
            "cache_dir": cache_dir.display().to_string(),
            "manifest_path": manifest_path.map(|p| p.display().to_string()),
            "plan": plan,
            "error": err,
            "next_step": "Provide a valid Cryptex DDI manifest JSON via `--ddi-manifest <path>`.",
        });
    }

    if catalog.is_empty() {
        if ddi_manifest_arg.is_none() {
            match client.auto_mount_ddi(None, None).await {
                Ok(auto_res) => {
                    let already = auto_res
                        .get("already_mounted")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let installed = auto_res
                        .get("installed")
                        .or_else(|| auto_res.get("ok"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    return serde_json::json!({
                        "requested": true,
                        "installed": installed,
                        "already_mounted": already,
                        "cache_dir": cache_dir.display().to_string(),
                        "plan": plan,
                        "outcome": auto_res,
                    });
                }
                Err(err) => {
                    return serde_json::json!({
                        "requested": true,
                        "installed": false,
                        "already_mounted": false,
                        "cache_dir": cache_dir.display().to_string(),
                        "plan": plan,
                        "error": err.to_string(),
                        "next_step": "Run `agent-iphone ddi mount` while unlocked over USB, or pass `--ddi-manifest <path/to/manifest.json>`.",
                    });
                }
            }
        }
        return serde_json::json!({
            "requested": true,
            "installed": false,
            "already_mounted": false,
            "cache_dir": cache_dir.display().to_string(),
            "plan": plan,
            "error": "No Cryptex DDI manifest provided or cached.",
            "next_step": "Run `agent-iphone ddi mount` while unlocked over USB, or pass `--ddi-manifest <path/to/manifest.json>`.",
        });
    }

    let Some(device_os) = IosOsVersion::parse(ios_version) else {
        return serde_json::json!({
            "requested": true,
            "installed": false,
            "already_mounted": false,
            "cache_dir": cache_dir.display().to_string(),
            "plan": plan,
            "error": format!("Unable to parse device iOS version {ios_version:?}."),
            "next_step": "Re-run `agent-iphone doctor --device` to inspect the reported iOS version.",
        });
    };

    let store = agent_iphone_protocol::ddi::CryptexDdiStore::new(cache_dir.clone());
    let fetcher = agent_iphone_protocol::HttpOrLocalDdiFetcher::default();
    let mut mounter = LiveCliCryptexMounter {
        client,
        fallback_mounted: preflight.mounted_ddi_build.clone(),
    };
    match agent_iphone_protocol::ddi::ensure_ddi_installed(
        device_os,
        &catalog,
        &store,
        &fetcher,
        &mut mounter,
    )
    .await
    {
        Ok(outcome) => serde_json::json!({
            "requested": true,
            "installed": true,
            "already_mounted": outcome.state == agent_iphone_protocol::ddi::DdiInstallState::AlreadyMounted,
            "plan": plan,
            "outcome": outcome,
        }),
        Err(err) => serde_json::json!({
            "requested": true,
            "installed": false,
            "already_mounted": false,
            "cache_dir": cache_dir.display().to_string(),
            "manifest_path": manifest_path.map(|p| p.display().to_string()),
            "plan": plan,
            "error": err.to_string(),
            "next_step": "Stage the verified DDI artifacts or run `agent-iphone ddi mount` while unlocked over USB.",
        }),
    }
}

fn resolve_abs_path(path: Option<&String>) -> Option<String> {
    let raw = path?;
    if raw.trim().is_empty() {
        return None;
    }
    Some(resolve_abs_path_buf(std::path::Path::new(raw)))
}

fn resolve_abs_path_buf(path: &std::path::Path) -> String {
    if path.as_os_str().is_empty() {
        return String::new();
    }
    if path.is_absolute() {
        path.display().to_string()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path).display().to_string()
    } else {
        path.display().to_string()
    }
}

struct DaemonDispatchCtx {
    allow_control: bool,
    require_human_approval: bool,
    require_passkey: bool,
    dry_run: bool,
    mock: bool,
    no_daemon: bool,
    has_direct_target: bool,
    lock_policy: agent_iphone_core::LockPolicy,
    session: Option<String>,
    owner_hint: Option<String>,
    owner_process: Option<agent_iphone_core::ProcessIdentity>,
    udid: Option<String>,
    tailnet_ip: Option<String>,
    runtime_dir: Option<PathBuf>,
    trajectory_dir: Option<PathBuf>,
    #[cfg(test)]
    skip_ambient_harness_check: bool,
}

impl DaemonDispatchCtx {
    #[cfg_attr(not(test), allow(dead_code))]
    fn from_cli(cli: &Cli, effective_allow_control: bool, platform: TargetPlatform) -> Self {
        let trajectory_dir =
            agent_iphone_core::TrajectoryConfig::resolve(cli.trajectory_dir.as_deref())
                .map(|c| c.root_dir);
        let lock_policy = cli
            .lock_policy
            .as_deref()
            .and_then(agent_iphone_core::LockPolicy::parse)
            .unwrap_or_else(|| {
                agent_iphone_core::LockPolicy::from_env_or(agent_iphone_core::LockPolicy::Strict)
            });
        let identity = agent_iphone_core::resolve_cli_session_identity(cli.session.as_deref());
        Self::from_cli_with_defaults(
            cli,
            effective_allow_control,
            platform,
            lock_policy,
            trajectory_dir,
            Some(identity),
        )
    }

    fn from_cli_with_defaults(
        cli: &Cli,
        effective_allow_control: bool,
        platform: TargetPlatform,
        lock_policy: agent_iphone_core::LockPolicy,
        trajectory_dir: Option<PathBuf>,
        identity: Option<agent_iphone_core::CliSessionIdentity>,
    ) -> Self {
        let (session, owner_hint, owner_process) = match identity {
            Some(id) => (Some(id.session_key), id.owner_hint, id.owner_process),
            None => (cli.session.clone(), None, None),
        };
        Self {
            allow_control: effective_allow_control,
            require_human_approval: cli.require_human_approval,
            require_passkey: cli.require_passkey,
            dry_run: cli.dry_run,
            mock: cli.mock,
            no_daemon: cli.no_daemon,
            has_direct_target: platform != TargetPlatform::PhysicalIos
                || cli.wifi_host.is_some()
                || cli.tailnet_ip.is_some()
                || cli.wda_url.is_some()
                || cli.transport.is_some()
                || cli.tunneld.is_some(),
            lock_policy,
            session,
            owner_hint,
            owner_process,
            udid: cli.udid.clone(),
            tailnet_ip: cli.tailnet_ip.clone(),
            runtime_dir: None,
            trajectory_dir,
            #[cfg(test)]
            skip_ambient_harness_check: false,
        }
    }

    fn verify_operator_lineage(
        &self,
        runtime_dir: &std::path::Path,
    ) -> agent_iphone_core::CoreResult<()> {
        #[cfg(test)]
        if self.skip_ambient_harness_check {
            return agent_iphone_core::verify_current_process_not_agent_descendant_in_dir_for_test(
                None,
                Some(runtime_dir),
            )
            .map(|_| ());
        }
        verify_current_process_not_agent_descendant_in_dir(None, Some(runtime_dir)).map(|_| ())
    }

    fn effective_runtime_dir(&self) -> PathBuf {
        self.runtime_dir
            .clone()
            .unwrap_or_else(agent_iphone_core::resolve_runtime_dir)
    }
}

fn control_disabled_error(msg: &str) -> agent_iphone_core::CoreError {
    agent_iphone_core::CoreError::coded("CONTROL_DISABLED", msg)
}

async fn try_dispatch_via_daemon(
    cli: &DaemonDispatchCtx,
    cmd: &Commands,
) -> Option<agent_iphone_core::CoreResult<Value>> {
    try_dispatch_via_daemon_at(cli, cmd, &default_ipc_endpoint()).await
}

/// Explain that the *daemon* is read-only when the caller already passed the flag.
///
/// The daemon owns the control policy, so `--allow-control` on a single command
/// cannot grant anything -- the flag that matters is the one the daemon was started
/// with. Without this the response tells the caller to pass a flag they already
/// passed, which reads like a bug in the tool rather than a policy decision.
/// Fork a background `daemon start` that outlives this CLI process.
///
/// Without a long-lived daemon, per-process state (syslog ring buffer, keep-awake,
/// control lock) dies with the command that created it. `daemon start --detach`
/// gives those commands a home and returns as soon as the socket answers.
fn build_models_status_payload(dir: Option<&std::path::Path>, strict_verify: bool) -> Value {
    use agent_iphone_vision::onnx_vision::LocalOcrModelsStatus;
    let cache = agent_iphone_vision::inspect_model_cache(dir);
    let vision = agent_iphone_vision::detect_vision_info(dir);
    let cache_path = std::path::Path::new(&vision.cache_dir);
    let active_detector_file =
        agent_iphone_vision::active_icon_detector_file(cache_path).map(|(f, _)| f);
    let aether_auto_routing_ready = agent_iphone_vision::aether_auto_routing_ready(cache_path);
    let ocr_verify = agent_iphone_vision::verify_ocr_models_local_only(dir);
    let aether_slots = agent_iphone_vision::inspect_aether_slots(dir, true);

    let (corrupt_ocr, missing_ocr): (Vec<String>, Vec<String>) = match &ocr_verify {
        LocalOcrModelsStatus::Ready { .. } => (Vec::new(), Vec::new()),
        LocalOcrModelsStatus::Missing { missing_files, .. } => (Vec::new(), missing_files.clone()),
        LocalOcrModelsStatus::Corrupt {
            corrupt_files,
            missing_files,
            ..
        } => (corrupt_files.clone(), missing_files.clone()),
    };

    let mut artifacts: Vec<Value> = Vec::new();
    let mut any_corrupt = !corrupt_ocr.is_empty();
    let mut any_ocr_missing = !missing_ocr.is_empty();
    for fname in ["ocr_det.onnx", "korean_rec.onnx", "korean_dict.txt"] {
        let p = cache_path.join(fname);
        let meta = std::fs::metadata(&p).ok().filter(|m| m.is_file());
        let size_bytes = meta.as_ref().map(|m| m.len());
        let present = meta.is_some();
        let verification = if corrupt_ocr.iter().any(|c| c == fname) {
            any_corrupt = true;
            "corrupt"
        } else if !present || missing_ocr.iter().any(|m| m == fname) {
            any_ocr_missing = true;
            "missing"
        } else {
            "verified"
        };
        artifacts.push(serde_json::json!({
            "kind": "ocr",
            "filename": fname,
            "present": present,
            "size_bytes": size_bytes,
            "verification": verification,
        }));
    }

    for slot in &aether_slots {
        let verification = if !slot.present {
            "missing"
        } else if slot.size_bytes.unwrap_or(0) == 0 {
            any_corrupt = true;
            "corrupt"
        } else if slot.verified == Some(true) {
            "verified"
        } else {
            "custom"
        };
        let sha256_prefix = slot
            .sha256
            .as_deref()
            .map(|h| h.chars().take(12).collect::<String>());
        artifacts.push(serde_json::json!({
            "kind": "aether",
            "slot": slot.slot,
            "filename": slot.filename,
            "present": slot.present,
            "size_bytes": slot.size_bytes,
            "sha256_prefix": sha256_prefix,
            "detected_variant": slot.detected_variant,
            "verification": verification,
        }));
    }

    let ok = if strict_verify {
        !any_corrupt && !any_ocr_missing
    } else {
        !any_corrupt
    };
    let next_step: Option<&str> = if any_corrupt {
        Some(
            "Corrupt model file(s) detected. Run `agent-iphone models clear --all && agent-iphone models download`.",
        )
    } else if any_ocr_missing && !aether_auto_routing_ready {
        Some("Run `agent-iphone models download` to install OCR and dual-slot AetherUI weights.")
    } else if !aether_auto_routing_ready {
        Some("Run `agent-iphone models download-aether` to enable dual-slot AetherUI detection.")
    } else {
        None
    };
    let summary = if any_corrupt {
        "corrupt model artifact(s) detected"
    } else if !any_ocr_missing && aether_auto_routing_ready {
        "OCR and dual-slot AetherUI models verified and ready"
    } else if !any_ocr_missing {
        "OCR models verified; AetherUI dual-slot incomplete"
    } else {
        "OCR models missing from local cache"
    };

    serde_json::json!({
        "ok": ok,
        "action": if strict_verify { "verify" } else { "status" },
        "cache_dir": vision.cache_dir,
        "summary": summary,
        "next_step": next_step,
        "artifacts": artifacts,
        "aether_slots": aether_slots,
        "cache": cache,
        "vision": vision,
        "active_detector_file": active_detector_file,
        "aether_auto_routing_ready": aether_auto_routing_ready,
    })
}

#[derive(Debug, Clone)]
struct DetachedDaemonFlags {
    require_human_approval: bool,
    require_passkey: bool,
    dry_run: bool,
    mock: bool,
    platform: String,
    udid: Option<String>,
    transport: Option<String>,
    wifi_host: Option<String>,
    wifi_port: Option<u16>,
    tailnet_ip: Option<String>,
    wda_url: Option<String>,
    tunneld: Option<String>,
    session: Option<String>,
    trajectory_dir: Option<PathBuf>,
}

impl DetachedDaemonFlags {
    fn from_cli(cli: &Cli) -> Self {
        Self {
            require_human_approval: cli.require_human_approval,
            require_passkey: cli.require_passkey,
            dry_run: cli.dry_run,
            mock: cli.mock,
            platform: cli.platform.clone(),
            udid: cli.udid.clone(),
            transport: cli.transport.clone(),
            wifi_host: cli.wifi_host.clone(),
            wifi_port: cli.wifi_port,
            tailnet_ip: cli.tailnet_ip.clone(),
            wda_url: cli.wda_url.clone(),
            tunneld: cli.tunneld.clone(),
            session: cli.session.clone(),
            trajectory_dir: cli.trajectory_dir.clone(),
        }
    }
}

fn build_detached_daemon_args(
    flags: &DetachedDaemonFlags,
    endpoint: &std::path::Path,
    allow_control: bool,
    operator_uid: Option<u32>,
) -> Vec<std::ffi::OsString> {
    use std::ffi::OsString;
    let mut args: Vec<OsString> = Vec::new();
    if allow_control {
        args.push("--allow-control".into());
    }
    if flags.require_human_approval {
        args.push("--require-human-approval".into());
    }
    if flags.require_passkey {
        args.push("--require-passkey".into());
    }
    if flags.dry_run {
        args.push("--dry-run".into());
    }
    if flags.mock {
        args.push("--mock".into());
    }
    if !flags.platform.is_empty() && flags.platform != "ios" {
        args.push("--platform".into());
        args.push(flags.platform.clone().into());
    }
    if let Some(ref udid) = flags.udid {
        args.push("--udid".into());
        args.push(udid.clone().into());
    }
    if let Some(ref transport) = flags.transport {
        args.push("--transport".into());
        args.push(transport.clone().into());
    }
    if let Some(ref wifi_host) = flags.wifi_host {
        args.push("--wifi-host".into());
        args.push(wifi_host.clone().into());
    }
    if let Some(wifi_port) = flags.wifi_port {
        args.push("--wifi-port".into());
        args.push(wifi_port.to_string().into());
    }
    if let Some(ref tailnet_ip) = flags.tailnet_ip {
        args.push("--tailnet-ip".into());
        args.push(tailnet_ip.clone().into());
    }
    if let Some(ref wda_url) = flags.wda_url {
        args.push("--wda-url".into());
        args.push(wda_url.clone().into());
    }
    if let Some(ref tunneld) = flags.tunneld {
        args.push("--tunneld".into());
        args.push(tunneld.clone().into());
    }
    if let Some(ref session) = flags.session {
        args.push("--session".into());
        args.push(session.clone().into());
    }
    if let Some(ref traj_dir) = flags.trajectory_dir {
        args.push("--trajectory-dir".into());
        args.push(traj_dir.as_os_str().to_os_string());
    }
    args.push("daemon".into());
    args.push("start".into());
    args.push("--detached-child".into());
    args.push("--socket".into());
    args.push(endpoint.as_os_str().to_os_string());
    if let Some(uid) = operator_uid {
        args.push("--operator-uid".into());
        args.push(uid.to_string().into());
    }
    args
}

enum DetachedChildHandle {
    #[cfg(not(windows))]
    Std(std::process::Child),
    #[cfg(windows)]
    Windows(windows_spawn::Child),
}

struct SpawnedDetachedDaemon {
    child: DetachedChildHandle,
    pid: u32,
    used_setsid_wrapper: bool,
    job_breakaway: Option<bool>,
    log_path: Option<PathBuf>,
}

impl SpawnedDetachedDaemon {
    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        match &mut self.child {
            #[cfg(not(windows))]
            DetachedChildHandle::Std(c) => c.try_wait(),
            #[cfg(windows)]
            DetachedChildHandle::Windows(c) => c.try_wait(),
        }
    }
}

fn open_daemon_log_file(path: &std::path::Path) -> Option<std::fs::File> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if std::fs::create_dir_all(parent).is_err() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let file = opts.open(path).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Some(file)
}

fn read_log_tail_since(path: &std::path::Path, offset: u64, max_bytes: usize) -> Option<String> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len <= offset {
        return None;
    }
    let start = if len.saturating_sub(offset) > max_bytes as u64 {
        len - max_bytes as u64
    } else {
        offset
    };
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

#[cfg(windows)]
fn spawn_detached_daemon(
    flags: &DetachedDaemonFlags,
    endpoint: &std::path::Path,
    allow_control: bool,
    operator_uid: Option<u32>,
    log_path: Option<&std::path::Path>,
) -> anyhow::Result<SpawnedDetachedDaemon> {
    use windows_spawn::{Command as WinCommand, CreationFlags, DropPolicy, SpawnOptions, Stdio};

    const ERROR_ACCESS_DENIED: i32 = 5;
    let exe = std::env::current_exe()?;
    let direct = build_detached_daemon_args(flags, endpoint, allow_control, operator_uid);

    let try_spawn = |creation_flags: CreationFlags| -> std::io::Result<(windows_spawn::Child, Option<PathBuf>)> {
        let mut cmd = WinCommand::new(&exe);
        cmd.args(&direct);
        let mut actual_log_path = None;
        let stderr_cfg = if let Some(lp) = log_path
            && let Some(file) = open_daemon_log_file(lp)
        {
            actual_log_path = Some(lp.to_path_buf());
            Stdio::from(file)
        } else {
            Stdio::null()
        };
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr_cfg);
        let opts = SpawnOptions::new()
            .creation_flags(creation_flags)
            .drop_policy(DropPolicy::Detach);
        // `windows-spawn` constructs a `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` containing ONLY
        // the 3 stdio handles configured above (`NUL` + optional `daemon.log`), so the detached
        // daemon never inherits caller stdout/stderr pipes (e.g. Win32-OpenSSH / PowerShell)
        // and never leaks caller handles.
        let child = cmd.spawn_with(opts)?;
        Ok((child, actual_log_path))
    };

    let base_flags = CreationFlags::NO_WINDOW | CreationFlags::NEW_PROCESS_GROUP;
    let (child, actual_log_path, job_breakaway) =
        match try_spawn(base_flags | CreationFlags::BREAKAWAY_FROM_JOB) {
            Ok((child, lp)) => (child, lp, true),
            Err(err) if err.raw_os_error() == Some(ERROR_ACCESS_DENIED) => {
                // Restricted parent Job Objects (e.g. certain SSH/service wrappers without
                // JOB_OBJECT_LIMIT_BREAKAWAY_OK) reject `CREATE_BREAKAWAY_FROM_JOB` with
                // ERROR_ACCESS_DENIED (5). Retry without breakaway: stdio handle isolation
                // via `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` still prevents pipe hangs.
                let (child, lp) = try_spawn(base_flags)?;
                (child, lp, false)
            }
            Err(err) => return Err(err.into()),
        };

    let pid = child.id();
    Ok(SpawnedDetachedDaemon {
        child: DetachedChildHandle::Windows(child),
        pid,
        used_setsid_wrapper: false,
        job_breakaway: Some(job_breakaway),
        log_path: actual_log_path,
    })
}

#[cfg(not(windows))]
fn spawn_detached_daemon(
    flags: &DetachedDaemonFlags,
    endpoint: &std::path::Path,
    allow_control: bool,
    operator_uid: Option<u32>,
    log_path: Option<&std::path::Path>,
) -> anyhow::Result<SpawnedDetachedDaemon> {
    use std::ffi::OsString;

    let exe = std::env::current_exe()?;
    let direct = build_detached_daemon_args(flags, endpoint, allow_control, operator_uid);

    let spawn = |program: OsString,
                 args: Vec<OsString>,
                 set_pgroup: bool|
     -> std::io::Result<(std::process::Child, Option<PathBuf>)> {
        let mut cmd = std::process::Command::new(program);
        let mut actual_log_path = None;
        let stderr_cfg = if let Some(lp) = log_path
            && let Some(file) = open_daemon_log_file(lp)
        {
            actual_log_path = Some(lp.to_path_buf());
            std::process::Stdio::from(file)
        } else {
            std::process::Stdio::null()
        };
        cmd.args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(stderr_cfg);
        #[cfg(unix)]
        if set_pgroup {
            use std::os::unix::process::CommandExt as _;
            cmd.process_group(0);
        }
        Ok((cmd.spawn()?, actual_log_path))
    };

    // On Unix hosts with `setsid` (Linux), put the daemon in its own session so terminal
    // hangup or Ctrl-C cannot reach it. On Unix hosts without `setsid` (stock macOS, minimal
    // containers), isolate it via `process_group(0)` and ignore `SIGHUP` via `--detached-child`.
    #[cfg(unix)]
    let (child, actual_log_path, used_setsid_wrapper) = {
        let mut via_setsid: Vec<OsString> = vec![exe.as_os_str().to_os_string()];
        via_setsid.extend(direct.clone());
        match spawn(OsString::from("setsid"), via_setsid, false) {
            Ok((child, lp)) => (child, lp, true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let (child, lp) = spawn(exe.into(), direct, true)?;
                (child, lp, false)
            }
            Err(err) => return Err(err.into()),
        }
    };
    #[cfg(not(unix))]
    let (child, actual_log_path, used_setsid_wrapper) = {
        let (child, lp) = spawn(exe.into(), direct, false)?;
        (child, lp, false)
    };

    let pid = child.id();
    Ok(SpawnedDetachedDaemon {
        child: DetachedChildHandle::Std(child),
        pid,
        used_setsid_wrapper,
        job_breakaway: None,
        log_path: actual_log_path,
    })
}

fn explain_read_only_daemon(
    err: agent_iphone_core::CoreError,
    allow_control: bool,
) -> agent_iphone_core::CoreError {
    use agent_iphone_core::CoreError;
    if !allow_control || err.code() != "CONTROL_DISABLED" {
        return err;
    }
    let message = match &err {
        CoreError::Coded { message, .. } => message.clone(),
        _ => err.to_string(),
    };
    CoreError::with_details(
        "CONTROL_DISABLED",
        message,
        Some(
            "Control is enforced at two boundaries (daemon and CLI). You passed --allow-control \
             to this CLI command, but the running `agent-iphone` daemon was started read-only. \
             Restart it with `agent-iphone daemon stop && agent-iphone --allow-control daemon \
             start --detach`, or bypass it for this command with `--no-daemon`."
                .into(),
        ),
        serde_json::json!({
            "gate": "daemon_only",
            "client_allow_control": true,
            "daemon_running": true,
            "daemon_control_enabled": false,
        }),
    )
}

fn enrich_control_disabled_with_probe(
    err: agent_iphone_core::CoreError,
    allow_control: bool,
    daemon_control_enabled: Option<bool>,
) -> agent_iphone_core::CoreError {
    use agent_iphone_core::CoreError;
    if err.code() != "CONTROL_DISABLED" || allow_control {
        return err;
    }
    let env = err.to_json_envelope();
    if env
        .get("details")
        .and_then(|d| d.get("gate"))
        .and_then(Value::as_str)
        .is_some()
    {
        return err;
    }
    let message = match &err {
        CoreError::Coded { message, .. } => message.clone(),
        _ => err.to_string(),
    };
    match daemon_control_enabled {
        Some(true) => CoreError::with_details(
            "CONTROL_DISABLED",
            message,
            Some(
                "Control is enforced at two boundaries (daemon and CLI). The running daemon \
                 already has control enabled, but this CLI call is read-only. Pass \
                 `--allow-control` on this command or set `AGENT_IPHONE_ALLOW_CONTROL=1`."
                    .into(),
            ),
            serde_json::json!({
                "gate": "client_only",
                "client_allow_control": false,
                "daemon_running": true,
                "daemon_control_enabled": true,
            }),
        ),
        Some(false) => CoreError::with_details(
            "CONTROL_DISABLED",
            message,
            Some(
                "Control is enforced at two boundaries (daemon and CLI), and neither has control \
                 enabled. Restart the daemon with `agent-iphone daemon stop && agent-iphone \
                 --allow-control daemon start --detach` AND pass `--allow-control` (or set \
                 `AGENT_IPHONE_ALLOW_CONTROL=1`) on mutating commands, or bypass the daemon with \
                 `--no-daemon --allow-control`."
                    .into(),
            ),
            serde_json::json!({
                "gate": "both",
                "client_allow_control": false,
                "daemon_running": true,
                "daemon_control_enabled": false,
            }),
        ),
        None => CoreError::with_details(
            "CONTROL_DISABLED",
            message,
            Some(
                "Pass `--allow-control` on this command or set `AGENT_IPHONE_ALLOW_CONTROL=1`. \
                 When using a persistent daemon, both the daemon (`agent-iphone --allow-control \
                 daemon start --detach`) and each mutating CLI command require `--allow-control` \
                 (or export `AGENT_IPHONE_ALLOW_CONTROL=1` once for both)."
                    .into(),
            ),
            serde_json::json!({
                "gate": "client_no_daemon",
                "client_allow_control": false,
                "daemon_running": false,
            }),
        ),
    }
}

async fn enrich_control_disabled_error(
    err: agent_iphone_core::CoreError,
    allow_control: bool,
    endpoint: &std::path::Path,
    skip_probe: bool,
) -> agent_iphone_core::CoreError {
    if err.code() != "CONTROL_DISABLED" || allow_control {
        return err;
    }
    let daemon_control_enabled = if skip_probe {
        None
    } else {
        match call_ipc_with_timeout(
            endpoint,
            "daemon_status",
            Value::Object(Map::new()),
            Duration::from_secs(1),
        )
        .await
        {
            Ok(val) if val.get("ok").and_then(Value::as_bool) == Some(true) => Some(
                val.get("control_enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            ),
            _ => None,
        }
    };
    enrich_control_disabled_with_probe(err, allow_control, daemon_control_enabled)
}

async fn daemon_matches_trajectory_root(
    endpoint: &std::path::Path,
    wanted_root: &std::path::Path,
) -> bool {
    match call_ipc(endpoint, "trajectory_status", Value::Object(Map::new())).await {
        Ok(val) => {
            let enabled = val
                .pointer("/trajectory_capture/enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let root = val
                .pointer("/trajectory_capture/root_dir")
                .and_then(Value::as_str)
                .map(std::path::Path::new);
            enabled && root == Some(wanted_root)
        }
        Err(_) => false,
    }
}

async fn try_dispatch_via_daemon_at(
    cli: &DaemonDispatchCtx,
    cmd: &Commands,
    endpoint: &std::path::Path,
) -> Option<agent_iphone_core::CoreResult<Value>> {
    if cli.mock || cli.no_daemon || cli.dry_run {
        return None;
    }
    let has_socket_env = std::env::var_os("AGENT_IPHONE_SOCKET")
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    // Respect explicit direct device targeting flags unless AGENT_IPHONE_SOCKET was explicitly set.
    if !has_socket_env && cli.has_direct_target {
        return None;
    }
    if let Some(ref wanted_root) = cli.trajectory_dir
        && !daemon_matches_trajectory_root(endpoint, wanted_root).await
    {
        return None;
    }

    let session = cli.session.clone();

    // Special case: `record clip` performs start -> sleep -> stop over the same daemon.
    if let Commands::Record {
        action,
        output,
        display_id,
        rotation,
        max_seconds,
    } = cmd
        && action.eq_ignore_ascii_case("clip")
    {
        let dur = match validate_clip_duration(max_seconds.unwrap_or(3.0)) {
            Ok(d) => d,
            Err(e) => return Some(Err(e)),
        };
        let mut start_params = serde_json::json!({
            "action": "start",
            "output_path": output,
            "display_id": display_id,
            "rotation": rotation,
            "max_seconds": dur,
            "session_key": session,
            "_allow_auto_acquire": cli.allow_control,
            "_lock_policy": cli.lock_policy.as_str(),
        });
        let mut stop_params = serde_json::json!({
            "action": "stop",
            "session_key": session,
            "_allow_auto_acquire": cli.allow_control,
            "_lock_policy": cli.lock_policy.as_str(),
        });
        if let Some(ref hint) = cli.owner_hint {
            if let Some(obj) = start_params.as_object_mut() {
                obj.insert("_owner_hint".into(), Value::String(hint.clone()));
            }
            if let Some(obj) = stop_params.as_object_mut() {
                obj.insert("_owner_hint".into(), Value::String(hint.clone()));
            }
        }
        if let Some(ref target_udid) = cli.udid {
            if let Some(obj) = start_params.as_object_mut() {
                obj.insert("udid".into(), Value::String(target_udid.clone()));
            }
            if let Some(obj) = stop_params.as_object_mut() {
                obj.insert("udid".into(), Value::String(target_udid.clone()));
            }
        }
        if cli.require_passkey {
            if let Some(obj) = start_params.as_object_mut() {
                obj.insert("require_passkey".into(), Value::Bool(true));
            }
            if let Some(obj) = stop_params.as_object_mut() {
                obj.insert("require_passkey".into(), Value::Bool(true));
            }
        }
        match call_ipc(endpoint, "record", start_params).await {
            Ok(_) => {
                tokio::select! {
                    _ = tokio::time::sleep(std::time::Duration::from_secs_f64(dur + 0.5)) => {}
                    _ = agent_iphone_core::wait_for_shutdown_signal() => {}
                }
                return Some(call_ipc(endpoint, "record", stop_params).await);
            }
            Err(err) if is_daemon_unreachable(&err) => return None,
            Err(err) => return Some(Err(err)),
        }
    }

    let mut strip_inline_image = false;
    let mut mask_control_enabled = false;
    let (method, mut params): (&str, Value) = match cmd {
        Commands::Devices { mdns } => ("devices", serde_json::json!({ "include_mdns": mdns })),
        Commands::Capabilities => {
            mask_control_enabled = !cli.allow_control;
            ("capabilities", serde_json::json!({}))
        }
        Commands::Status => {
            mask_control_enabled = !cli.allow_control;
            ("status", serde_json::json!({}))
        }
        Commands::Apps {
            query,
            include_hidden,
            include_internal,
        } => (
            "apps",
            serde_json::json!({
                "query": query,
                "include_hidden": include_hidden,
                "include_internal": include_internal,
            }),
        ),
        Commands::Icons => ("icons", serde_json::json!({})),
        Commands::Observe(a) => {
            if a.canvas {
                return None;
            }
            let _ = a.no_image; // CLI stdout never embeds base64 inline images.
            strip_inline_image = true;
            let opts = ObserveOptions {
                output_path: a.output.clone(),
                elements_mode: Some(a.elements_mode.clone()),
                ocr_lang: a.ocr_lang.clone(),
                max_dim: a.max_dim,
                grid: a.grid,
                grid_step: a.grid_step,
                som: a.som,
                include_diff: a.include_diff,
                point_coords: a.point_coords,
                include_image: false,
                wait_stable: a.wait_stable,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(opts) {
                Ok(v) => ("observe", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Screenshot {
            output,
            fast,
            via_stream,
            max_dim,
            budget_ms: _,
        } => {
            strip_inline_image = true;
            let effective_max_dim = (*max_dim).or(if *fast { Some(720) } else { None });
            let opts = ObserveOptions {
                output_path: output.clone(),
                method: (*via_stream).then(|| "stream".into()),
                elements_mode: Some("none".into()),
                max_dim: effective_max_dim,
                include_image: false,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(opts) {
                Ok(v) => ("observe", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Read {
            app_only,
            include_offscreen,
            full,
            raw,
            max_age_ms,
            fallback,
        } => (
            "read",
            serde_json::json!({
                "app_only": app_only,
                "include_offscreen": include_offscreen,
                "full": full,
                "raw": raw,
                "max_age_ms": max_age_ms,
                "fallback": fallback,
            }),
        ),
        Commands::Find {
            selector,
            include_offscreen,
            limit,
        } => (
            "find",
            serde_json::json!({
                "selector": selector,
                "include_offscreen": include_offscreen,
                "limit": limit,
            }),
        ),
        Commands::Ax { max_elements } => {
            ("ax", serde_json::json!({ "max_elements": max_elements }))
        }
        Commands::Tap(tap_args) => {
            let TapArgs {
                target,
                element_ref: ref_flag,
                x,
                y,
                coord_space,
                hold,
                confirm_risky,
                observe_after,
                allow_while_locked,
                reuse_observation,
            } = tap_args.as_ref();
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let (element_ref, selector) = match (ref_flag, target) {
                (Some(r), _) => (Some(r.clone()), None),
                (None, Some(t)) if t.starts_with("@e") => (Some(t.clone()), None),
                (None, Some(t)) => (None, Some(Value::String(t.clone()))),
                (None, None) => (None, None),
            };
            let act = PhoneAction {
                action: Some("tap".into()),
                element_ref,
                selector,
                x: *x,
                y: *y,
                coord_space: Some(coord_space.clone()),
                hold: *hold,
                confirm_risky: *confirm_risky,
                observe_after: *observe_after,
                allow_while_locked: *allow_while_locked,
                reuse_observation: *reuse_observation,
                include_image: Some(false),
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Swipe(swipe_args) => {
            let SwipeArgs {
                direction,
                x,
                y,
                x2,
                y2,
                coord_space,
                duration,
                confirm_risky,
                observe_after,
                allow_while_locked,
            } = swipe_args.as_ref();
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("swipe".into()),
                direction: direction.clone(),
                x: *x,
                y: *y,
                x2: *x2,
                y2: *y2,
                coord_space: Some(coord_space.clone()),
                duration: *duration,
                confirm_risky: *confirm_risky,
                observe_after: *observe_after,
                allow_while_locked: *allow_while_locked,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Scroll(scroll_args) => {
            let ScrollArgs {
                direction,
                x,
                y,
                x2,
                y2,
                coord_space,
                duration,
                steps,
                until,
                max_steps,
                confirm_risky,
                observe_after,
                allow_while_locked,
            } = scroll_args.as_ref();
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("scroll".into()),
                direction: Some(direction.clone()),
                x: *x,
                y: *y,
                x2: *x2,
                y2: *y2,
                coord_space: Some(coord_space.clone()),
                duration: *duration,
                steps: *steps,
                until: until.clone().map(Value::String),
                max_steps: *max_steps,
                confirm_risky: *confirm_risky,
                observe_after: *observe_after,
                allow_while_locked: *allow_while_locked,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Stroke(stroke_args) => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = match stroke_args.to_phone_action(session, None) {
                Ok(a) => a,
                Err(e) => return Some(Err(e)),
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Type {
            text,
            method,
            clear,
            submit,
            allow_while_locked,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("type_text".into()),
                text: Some(text.clone()),
                type_method: Some(method.clone()),
                clear: *clear,
                submit: *submit,
                allow_while_locked: *allow_while_locked,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Key {
            key,
            count,
            allow_while_locked,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("press_key".into()),
                key: Some(key.clone()),
                count: Some(*count),
                allow_while_locked: *allow_while_locked,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Button { button, hold } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("press_button".into()),
                button: Some(button.clone()),
                hold: *hold,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Home { allow_while_locked } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("home".into()),
                allow_while_locked: *allow_while_locked,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Launch {
            bundle_id,
            kill_existing,
            allow_while_locked,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some(bundle_id.clone()),
                kill_existing: *kill_existing,
                allow_while_locked: *allow_while_locked,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Terminate { bundle_id } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("terminate_app".into()),
                bundle_id: Some(bundle_id.clone()),
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Rotate { direction } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = PhoneAction {
                action: Some("rotate".into()),
                direction: Some(direction.clone()),
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Act(args) => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let act = match (**args).clone().into_phone_action(session) {
                Ok(a) => a,
                Err(e) => return Some(Err(e)),
            };
            match serde_json::to_value(act) {
                Ok(v) => ("act", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Batch {
            steps_json,
            observe_after,
            args_json,
            continue_on_error,
            list_elements_at_end,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            let steps: Vec<Value> = match load_batch_steps(steps_json) {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };
            let args = match args_json {
                None => None,
                Some(raw) => match serde_json::from_str::<Value>(raw) {
                    Ok(Value::Object(map)) => Some(Value::Object(map)),
                    Ok(_) => {
                        return Some(Err(agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            "--args-json must be a JSON object of template values",
                        )));
                    }
                    Err(e) => return Some(Err(e.into())),
                },
            };
            (
                "batch",
                serde_json::json!({
                    "steps": steps,
                    "args": args,
                    "observe_after": observe_after,
                    "stop_on_error": !continue_on_error,
                    "list_elements_at_end": list_elements_at_end,
                    "session_key": session,
                }),
            )
        }
        Commands::Wait {
            text,
            gone_text,
            screen_changed,
            timeout,
        } => {
            let opts = WaitOptions {
                text: text.clone(),
                gone_text: gone_text.clone(),
                screen_changed: *screen_changed,
                timeout: *timeout,
                include_image: false,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(opts) {
                Ok(v) => ("wait", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::WaitAuth {
            timeout,
            until_unlocked,
        } => {
            let opts = WaitAuthOptions {
                timeout: *timeout,
                until_unlocked: *until_unlocked,
                include_image: false,
                session_key: session,
                ..Default::default()
            };
            match serde_json::to_value(opts) {
                Ok(v) => ("wait_auth", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::WaitReady(wr_args) => {
            let WaitReadyArgs {
                timeout,
                interval,
                no_wait_lock,
                no_wait_unlocked,
                no_wait_unpaused,
                gone_bundle_ids,
                gone_apps,
                auto_acquire,
                owner,
                reason,
                ttl,
            } = wr_args.as_ref();
            if *auto_acquire && !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Acquiring device control requires --allow-control.",
                )));
            }
            let opts = WaitReadyOptions {
                timeout: *timeout,
                interval: *interval,
                wait_lock: !*no_wait_lock,
                wait_unlocked: !*no_wait_unlocked,
                wait_unpaused: !*no_wait_unpaused,
                gone_bundle_id: None,
                gone_bundle_ids: gone_bundle_ids.clone(),
                gone_app: None,
                gone_apps: gone_apps.clone(),
                auto_acquire: *auto_acquire,
                owner: owner.clone(),
                reason: reason.clone(),
                ttl: *ttl,
                session_key: session,
            };
            match serde_json::to_value(opts) {
                Ok(v) => ("wait_ready", v),
                Err(e) => return Some(Err(e.into())),
            }
        }
        Commands::Lock(lock_args) => {
            let LockArgs {
                operation,
                owner,
                reason,
                ttl,
                auto_acquire,
                timeout,
                interval,
                end_keep_awake,
                force,
            } = lock_args.as_ref();
            let op_lower = operation.trim().to_ascii_lowercase();
            if *force && op_lower == "release" {
                return None;
            }
            let requires_control = op_lower == "acquire"
                || (matches!(op_lower.as_str(), "wait" | "watch") && *auto_acquire);
            if requires_control && !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Acquiring device control requires --allow-control.",
                )));
            }
            (
                "control_lock",
                serde_json::json!({
                    "operation": operation,
                    "owner": owner,
                    "reason": reason,
                    "ttl": ttl,
                    "auto_acquire": auto_acquire,
                    "timeout": timeout,
                    "interval": interval,
                    "end_keep_awake": end_keep_awake,
                    "session_key": session,
                }),
            )
        }
        Commands::Dnd { action, focus } => {
            if !action.trim().eq_ignore_ascii_case("status") && !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            (
                "dnd",
                serde_json::json!({
                    "action": action,
                    "focus": focus,
                    "session_key": session,
                }),
            )
        }
        Commands::Syslog {
            action,
            pid,
            after,
            grep,
            max,
        } => (
            "syslog",
            serde_json::json!({
                "action": action,
                "pid": pid,
                "after": after,
                "grep": grep,
                "max": max,
            }),
        ),
        Commands::Record {
            action,
            output,
            display_id,
            rotation,
            max_seconds,
        } => (
            "record",
            serde_json::json!({
                "action": action,
                "output_path": output,
                "display_id": display_id,
                "rotation": rotation,
                "max_seconds": max_seconds,
            }),
        ),
        Commands::Connect {
            action,
            ip,
            port,
            tailnet_ip,
        } => {
            let act_lower = action.trim().to_ascii_lowercase();
            let (eff_action, eff_ip) = if !matches!(
                act_lower.as_str(),
                "connect"
                    | "list"
                    | "remove"
                    | "pair"
                    | "pair_usb"
                    | "pair-usb"
                    | "tailnet"
                    | "tailnet_plan"
            ) && ip.is_none()
            {
                ("connect".to_string(), Some(action.as_str()))
            } else {
                (act_lower, ip.as_deref())
            };
            (
                "connect",
                serde_json::json!({
                    "action": eff_action,
                    "ip": eff_ip,
                    "port": port,
                    "udid": cli.udid,
                    "tailnet_ip": tailnet_ip.as_deref().or(cli.tailnet_ip.as_deref()),
                }),
            )
        }
        Commands::Doctor {
            device,
            reset_stream,
            install_ddi,
            ddi_manifest,
            reveal_developer_mode,
            bundle,
            fix,
        } => {
            if *install_ddi
                || ddi_manifest.is_some()
                || *reveal_developer_mode
                || bundle.is_some()
                || *fix
            {
                return None;
            }
            (
                "doctor",
                serde_json::json!({
                    "device_checks": device,
                    "reset_stream": reset_stream,
                }),
            )
        }
        Commands::Diagnose {
            output,
            html: _,
            otel_out: _,
        } => (
            "diagnose",
            serde_json::json!({
                "output_path": resolve_abs_path(output.as_ref()),
            }),
        ),
        Commands::Crashes {
            process,
            limit,
            include_retired,
        } => (
            "crashes",
            serde_json::json!({
                "process": process,
                "limit": limit,
                "include_retired": include_retired,
            }),
        ),
        Commands::FillSecret {
            handle,
            clear,
            submit,
            type_method,
            approval_card_id,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`fill-secret`) requires --allow-control.",
                )));
            }
            (
                "fill_secret",
                serde_json::json!({
                    "handle": handle,
                    "clear": clear,
                    "submit": submit,
                    "type_method": type_method,
                    "approval_card_id": approval_card_id,
                    "session_key": session,
                }),
            )
        }
        Commands::Ddi {
            action,
            dir,
            manifest,
            base_url,
        } => {
            if manifest.is_some() {
                return None;
            }
            (
                "ddi",
                serde_json::json!({
                    "action": action,
                    "dir": dir.as_ref().map(|p| resolve_abs_path_buf(p)),
                    "base_url": base_url,
                }),
            )
        }
        Commands::Push(push_args) => {
            let PushArgs {
                local_path,
                remote_path,
                domain,
                identifier,
                transport,
            } = push_args.as_ref();
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control requires --allow-control.",
                )));
            }
            if let Err(e) = parse_file_domain_strict(domain) {
                return Some(Err(e));
            }
            if let Err(e) = parse_file_transport_strict(transport) {
                return Some(Err(e));
            }
            (
                "push",
                serde_json::json!({
                    "local_path": resolve_abs_path_buf(local_path),
                    "remote_path": remote_path,
                    "domain": domain,
                    "identifier": identifier,
                    "transport": transport.to_ascii_lowercase(),
                    "session_key": session,
                }),
            )
        }
        Commands::Pull(pull_args) => {
            let PullArgs {
                remote_path,
                local_path,
                overwrite,
                domain,
                identifier,
                transport,
            } = pull_args.as_ref();
            if let Err(e) = parse_file_domain_strict(domain) {
                return Some(Err(e));
            }
            if let Err(e) = parse_file_transport_strict(transport) {
                return Some(Err(e));
            }
            (
                "pull",
                serde_json::json!({
                    "remote_path": remote_path,
                    "local_path": resolve_abs_path_buf(local_path),
                    "overwrite": overwrite,
                    "domain": domain,
                    "identifier": identifier,
                    "transport": transport.to_ascii_lowercase(),
                }),
            )
        }
        Commands::Script {
            expr,
            code,
            file,
            name,
            show,
            args_json,
            timeout_s,
        } => {
            // Keep `--show` local and never let `--require-human-approval` bypass a stricter local
            // approval flow; read-only scripts (`allow_control = false`) STILL route through the
            // targeted daemon with monotonic `allow_control` clamping so multi-device
            // `AGENT_IPHONE_SOCKET` routing never falls back to a different local USB device.
            if show.is_some() || cli.require_human_approval {
                return None;
            }
            let file_src = match file {
                Some(path) => match std::fs::read_to_string(path) {
                    Ok(src) => Some(src),
                    Err(e) => {
                        return Some(Err(agent_iphone_core::CoreError::coded(
                            "INVALID_PARAMS",
                            format!("failed to read script file {}: {e}", path.display()),
                        )));
                    }
                },
                None => None,
            };
            let effective_code = code.clone().or(file_src).or_else(|| expr.clone());
            let args_map: Map<String, Value> = match args_json {
                Some(raw) => match serde_json::from_str(raw) {
                    Ok(m) => m,
                    Err(e) => return Some(Err(e.into())),
                },
                None => Map::new(),
            };
            (
                "script",
                serde_json::json!({
                    "code": effective_code,
                    "name": name,
                    "args": args_map,
                    "timeout_s": timeout_s,
                    "session_key": session,
                    "allow_control": cli.allow_control,
                }),
            )
        }
        Commands::Webview {
            action,
            app_id,
            page_id,
            expr,
            await_promise,
        } => {
            if matches!(
                action.trim().to_ascii_lowercase().as_str(),
                "eval" | "evaluate"
            ) && !cli.allow_control
            {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`webview eval`) requires --allow-control.",
                )));
            }
            (
                "webview",
                serde_json::json!({
                    "action": action,
                    "app_id": app_id,
                    "page_id": page_id,
                    "expression": expr,
                    "await_promise": await_promise,
                    "session_key": session,
                }),
            )
        }
        Commands::KillSwitch { reset, trip } => {
            if *reset {
                let runtime_dir = cli.effective_runtime_dir();
                if let Err(err) = cli.verify_operator_lineage(&runtime_dir) {
                    return Some(Err(err));
                }
                ("kill_switch", serde_json::json!({ "action": "reset" }))
            } else if let Some(reason) = trip {
                (
                    "kill_switch",
                    serde_json::json!({ "action": "trip", "reason": reason }),
                )
            } else {
                ("kill_switch", serde_json::json!({ "action": "status" }))
            }
        }
        Commands::ClearTaint { force } => {
            let runtime_dir = cli.effective_runtime_dir();
            if let Err(err) = cli.verify_operator_lineage(&runtime_dir) {
                return Some(Err(err));
            }
            ("clear_taint", serde_json::json!({ "force": force }))
        }
        Commands::OpenUrl {
            url,
            bundle_id,
            confirm_risky,
            observe_after,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`open-url`) requires --allow-control.",
                )));
            }
            if cli.require_human_approval {
                return None;
            }
            (
                "open_url",
                serde_json::json!({
                    "url": url,
                    "bundle_id": bundle_id,
                    "confirm_risky": confirm_risky,
                    "observe_after": observe_after,
                    "session_key": session,
                }),
            )
        }
        Commands::App {
            action,
            target,
            upgrade,
            confirm_risky,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`app`) requires --allow-control.",
                )));
            }
            if cli.require_human_approval {
                return None;
            }
            match action.trim().to_ascii_lowercase().as_str() {
                "install" => (
                    "install_app",
                    serde_json::json!({
                        "local_path": resolve_abs_path_buf(std::path::Path::new(target)),
                        "upgrade": upgrade,
                        "confirm_risky": confirm_risky,
                        "session_key": session,
                    }),
                ),
                "uninstall" => (
                    "uninstall_app",
                    serde_json::json!({
                        "bundle_id": target,
                        "confirm_risky": confirm_risky,
                        "session_key": session,
                    }),
                ),
                _ => return None,
            }
        }
        Commands::DeviceEnv { action } => match action {
            DeviceEnvCommand::Location {
                lat,
                lon,
                clear,
                scenarios,
            } => {
                if *clear {
                    if !cli.allow_control {
                        return Some(Err(control_disabled_error(
                            "Mutating device control (`env-sim location --clear`) requires --allow-control.",
                        )));
                    }
                    (
                        "location",
                        serde_json::json!({ "action": "clear", "session_key": session }),
                    )
                } else if *scenarios || (lat.is_none() && lon.is_none()) {
                    ("location", serde_json::json!({ "action": "scenarios" }))
                } else {
                    if !cli.allow_control {
                        return Some(Err(control_disabled_error(
                            "Mutating device control (`env-sim location`) requires --allow-control.",
                        )));
                    }
                    (
                        "location",
                        serde_json::json!({
                            "action": "set",
                            "latitude": lat,
                            "longitude": lon,
                            "session_key": session,
                        }),
                    )
                }
            }
            DeviceEnvCommand::Appearance { mode } => {
                let m = mode.trim().to_ascii_lowercase();
                if matches!(m.as_str(), "status" | "get") {
                    ("appearance", serde_json::json!({ "action": "get" }))
                } else {
                    if !cli.allow_control {
                        return Some(Err(control_disabled_error(
                            "Mutating device control (`env-sim appearance`) requires --allow-control.",
                        )));
                    }
                    (
                        "appearance",
                        serde_json::json!({
                            "action": "set",
                            "style": m,
                            "session_key": session,
                        }),
                    )
                }
            }
        },
        Commands::Files {
            path,
            domain,
            identifier,
        } => (
            "list_files",
            serde_json::json!({
                "domain": domain,
                "identifier": identifier,
                "remote_path": path,
            }),
        ),
        Commands::Traffic {
            duration,
            max_packets,
            output,
            process,
            mitm,
            mitm_listen,
            mitm_export_dir,
            mitm_clear,
        } => {
            if let Some(mitm_action) = mitm {
                let normalized_mitm = mitm_action.trim().to_ascii_lowercase();
                if (matches!(normalized_mitm.as_str(), "start" | "stop") || *mitm_clear)
                    && !cli.allow_control
                {
                    return Some(Err(control_disabled_error(
                        "Mutating the MITM HTTP/HTTPS capture proxy (start/stop/clear) requires --allow-control.",
                    )));
                }
                (
                    "phone_mitm_proxy",
                    serde_json::json!({
                        "action": mitm_action,
                        "listen_addr": mitm_listen,
                        "export_dir": mitm_export_dir,
                        "clear": mitm_clear,
                    }),
                )
            } else {
                (
                    "traffic",
                    serde_json::json!({
                        "duration_secs": duration,
                        "max_packets": max_packets,
                        "output_path": output,
                        "process_filter": process,
                    }),
                )
            }
        }
        Commands::LiveActivities => ("phone_live_activities", serde_json::json!({})),
        Commands::Clipboard {
            action,
            text,
            image,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "get" | "paste" | "read" => ("phone_clipboard_get", serde_json::json!({})),
            "set" | "copy" | "write" => {
                if !cli.allow_control {
                    return Some(Err(control_disabled_error(
                        "Mutating device control (`clipboard set`) requires --allow-control.",
                    )));
                }
                (
                    "phone_clipboard_set",
                    serde_json::json!({
                        "text": text,
                        "image_path": image.as_ref().map(|p| p.to_string_lossy().into_owned()),
                        "session_key": cli.session,
                    }),
                )
            }
            _ => return None,
        },
        Commands::Alert {
            action,
            label,
            confirm_risky,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "status" | "get" | "check" => ("phone_alert_status", serde_json::json!({})),
            "dismiss" | "cancel" | "accept" | "allow" | "ok" | "tap" => {
                if !cli.allow_control {
                    return Some(Err(control_disabled_error(
                        "Mutating device control (`alert`) requires --allow-control.",
                    )));
                }
                let prefer = match action.trim().to_ascii_lowercase().as_str() {
                    "accept" | "allow" | "ok" => Some("accept"),
                    "dismiss" | "cancel" => Some("cancel"),
                    _ => None,
                };
                (
                    "act",
                    serde_json::json!({
                        "action": "handle_alert",
                        "prefer": prefer,
                        "label": label,
                        "confirm_risky": confirm_risky,
                        "session_key": cli.session,
                    }),
                )
            }
            _ => return None,
        },
        Commands::AxAction {
            selector,
            action,
            confirm_risky,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`ax-action`) requires --allow-control.",
                )));
            }
            let trimmed = selector.trim();
            let mut body = serde_json::json!({
                "action": "ax_action",
                "ax_action": action,
                "confirm_risky": confirm_risky,
                "session_key": cli.session,
            });
            if trimmed.starts_with('@') {
                body["ref"] = Value::String(trimmed.to_string());
            } else {
                body["selector"] = Value::String(trimmed.to_string());
            }
            ("act", body)
        }
        Commands::Pilot(pilot_args) => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`pilot`) requires --allow-control.",
                )));
            }
            if cli.require_human_approval {
                return None;
            }
            let PilotArgs {
                goal,
                provider,
                base_url,
                model,
                api_key_handle,
                max_steps,
                max_duration_secs,
                confirm_risky,
            } = pilot_args.as_ref();
            (
                "phone_pilot",
                serde_json::json!({
                    "goal": goal,
                    "provider": provider,
                    "base_url": base_url,
                    "model": model,
                    "api_key_handle": api_key_handle,
                    "max_steps": max_steps,
                    "max_duration_secs": max_duration_secs,
                    "confirm_risky": confirm_risky,
                    "session_key": session,
                }),
            )
        }
        Commands::Flow {
            path,
            flow_path,
            stop_on_error,
            heal,
            ..
        } => {
            if !cli.allow_control || cli.require_human_approval || *heal {
                return None;
            }
            let actual_path = resolve_flow_file_path(path, flow_path.as_deref());
            let content = match std::fs::read_to_string(&actual_path) {
                Ok(c) => c,
                Err(e) => return Some(Err(e.into())),
            };
            (
                "flow",
                serde_json::json!({
                    "content": content,
                    "stop_on_error": stop_on_error.unwrap_or(true),
                    "session_key": session,
                }),
            )
        }
        Commands::Explore {
            max_steps,
            max_depth,
            bundle_id,
        } => {
            if !cli.allow_control {
                return Some(Err(control_disabled_error(
                    "Mutating device control (`explore`) requires --allow-control.",
                )));
            }
            if cli.require_human_approval {
                return None;
            }
            (
                "explore",
                serde_json::json!({
                    "max_steps": max_steps,
                    "max_depth": max_depth,
                    "confinement_bundle_id": bundle_id,
                    "session_key": session,
                }),
            )
        }
        Commands::Schema
        | Commands::Scripts
        | Commands::Stop { .. }
        | Commands::Pause { .. }
        | Commands::Resume
        | Commands::Approvals(_)
        | Commands::Approve { .. }
        | Commands::Passkey { .. }
        | Commands::Models { .. }
        | Commands::Wda(_)
        | Commands::Relay(_)
        | Commands::QuarantineClear { .. }
        | Commands::Mcp(_)
        | Commands::Trajectory(_)
        | Commands::Memory(_)
        | Commands::Eval(_)
        | Commands::Daemon { .. }
        | Commands::AddMcp { .. }
        | Commands::Setup { .. }
        | Commands::Config { .. }
        | Commands::Repl
        | Commands::ServeMirror { .. }
        | Commands::Glimpse { .. }
        | Commands::Completions { .. }
        | Commands::Upgrade { .. }
        | Commands::Share { .. }
        | Commands::Audio(_)
        | Commands::Canvas(_)
        | Commands::Unlock { .. }
        | Commands::Estop { .. }
        | Commands::Macro(_) => {
            return None;
        }
    };

    if let Some(obj) = params.as_object_mut() {
        obj.insert("_allow_auto_acquire".into(), Value::Bool(cli.allow_control));
        obj.insert(
            "_lock_policy".into(),
            Value::String(cli.lock_policy.as_str().to_string()),
        );
        if let Some(ref sk) = cli.session
            && obj
                .get("session_key")
                .is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))
        {
            obj.insert("session_key".into(), Value::String(sk.clone()));
        }
        if let Some(ref hint) = cli.owner_hint {
            obj.insert("_owner_hint".into(), Value::String(hint.clone()));
            if obj.contains_key("owner")
                && obj
                    .get("owner")
                    .is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))
            {
                obj.insert("owner".into(), Value::String(hint.clone()));
            }
        }
    }
    if cli.require_human_approval
        && matches!(method, "act" | "batch" | "webview" | "fill_secret")
        && let Some(obj) = params.as_object_mut()
    {
        obj.insert("require_human_approval".into(), Value::Bool(true));
    }
    // Monotonically enforce `--require-passkey` across EVERY forwarded daemon RPC (`B2`/`M2`).
    if cli.require_passkey
        && let Some(obj) = params.as_object_mut()
    {
        obj.insert("require_passkey".into(), Value::Bool(true));
    }
    if let Some(ref target_udid) = cli.udid
        && let Some(obj) = params.as_object_mut()
        && !obj.contains_key("udid")
    {
        obj.insert("udid".into(), Value::String(target_udid.clone()));
    }

    let ipc_started = Instant::now();
    match call_ipc(endpoint, method, params).await {
        Ok(mut val) => {
            if let Commands::Screenshot {
                fast, budget_ms, ..
            } = cmd
                && (*fast || budget_ms.is_some())
                && let Some(obj) = val.as_object_mut()
            {
                let elapsed_ms = ipc_started.elapsed().as_millis() as u64;
                let target_budget_ms = budget_ms.unwrap_or(2000);
                obj.insert("fast_mode".into(), Value::Bool(*fast));
                obj.insert("elapsed_ms".into(), serde_json::json!(elapsed_ms));
                obj.insert("budget_ms".into(), serde_json::json!(target_budget_ms));
                obj.insert(
                    "within_budget".into(),
                    Value::Bool(elapsed_ms <= target_budget_ms),
                );
            }
            if method == "diagnose"
                && let Commands::Diagnose { html, otel_out, .. } = cmd
            {
                let entries: Vec<agent_iphone_core::JournalEntry> = val
                    .get("journal_entries")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();
                if let Some(html_path) = html {
                    if let Err(e) =
                        replay_report::write_html_replay_report(html_path, &val, &entries)
                    {
                        return Some(Err(agent_iphone_core::CoreError::coded(
                            "HTML_REPORT_FAILED",
                            e.to_string(),
                        )));
                    }
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "html_report_path".into(),
                            Value::String(html_path.display().to_string()),
                        );
                    }
                }
                if let Some(otel_path) = otel_out {
                    if let Err(e) = replay_report::write_otel_trace_json(otel_path, &val, &entries)
                    {
                        return Some(Err(agent_iphone_core::CoreError::coded(
                            "OTEL_EXPORT_FAILED",
                            e.to_string(),
                        )));
                    }
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "otel_trace_path".into(),
                            Value::String(otel_path.display().to_string()),
                        );
                    }
                }
            }
            if method == "clear_taint" {
                let force = matches!(cmd, Commands::ClearTaint { force: true });
                let local_base = cli.effective_runtime_dir();
                let local_path = if let Some(ref target_udid) = cli.udid {
                    device_runtime_dir_for(&local_base, target_udid)
                        .ok()
                        .map(|d| d.join(agent_iphone_core::SESSION_TAINT_FILENAME))
                } else {
                    Some(local_base.join(agent_iphone_core::SESSION_TAINT_FILENAME))
                };
                if let Some(path) = local_path
                    && path.exists()
                {
                    let _ = agent_iphone_core::TaintTracker::new()
                        .with_disk_path(path)
                        .clear_taint(force);
                }
            }
            if strip_inline_image && let Some(obj) = val.as_object_mut() {
                obj.remove("inline_image");
            }
            if mask_control_enabled && let Some(obj) = val.as_object_mut() {
                obj.insert("control_enabled".into(), Value::Bool(false));
            }
            Some(Ok(val))
        }
        Err(err) if is_daemon_unreachable(&err) => None,
        Err(err) => Some(Err(explain_read_only_daemon(err, cli.allow_control))),
    }
}

fn parse_bounds_csv(raw: &str) -> std::result::Result<[i32; 4], String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(format!(
            "Invalid --bounds {raw:?}; expected 4 comma-separated integers `x,y,w,h`."
        ));
    }
    let mut vals = [0i32; 4];
    for (i, p) in parts.iter().enumerate() {
        vals[i] = p.parse::<i32>().map_err(|_| {
            format!("Invalid integer {p:?} in --bounds {raw:?}; expected `x,y,w,h`.")
        })?;
    }
    if vals[2] <= 0 || vals[3] <= 0 {
        return Err(format!(
            "Invalid --bounds {raw:?}; width and height must be positive."
        ));
    }
    Ok(vals)
}

fn generate_shell_completions(shell: &str) -> Result<String> {
    let normalized = shell.trim().to_ascii_lowercase();
    let cmd = Cli::command();
    let mut subcommands: Vec<(String, String)> = Vec::new();
    for sc in cmd.get_subcommands() {
        if sc.is_hide_set() {
            continue;
        }
        let about = sc
            .get_about()
            .map(|a| a.to_string().replace(['\'', '"'], ""))
            .unwrap_or_default();
        subcommands.push((sc.get_name().to_string(), about.clone()));
        for alias in sc.get_visible_aliases() {
            subcommands.push((alias.to_string(), about.clone()));
        }
    }
    subcommands.sort_by(|a, b| a.0.cmp(&b.0));
    subcommands.dedup_by(|a, b| a.0 == b.0);

    let mut global_flags: Vec<String> = Vec::new();
    for arg in cmd.get_arguments() {
        if let Some(long) = arg.get_long() {
            global_flags.push(format!("--{long}"));
        }
    }
    global_flags.sort();
    global_flags.dedup();

    let sub_names: Vec<&str> = subcommands.iter().map(|(n, _)| n.as_str()).collect();
    let joined_subs = sub_names.join(" ");
    let joined_flags = global_flags.join(" ");

    match normalized.as_str() {
        "bash" => Ok(format!(
            "# bash completion for agent-iphone\n\
_agent_iphone_completions() {{\n\
    local cur prev words cword\n\
    COMPREPLY=()\n\
    cur=\"${{COMP_WORDS[COMP_CWORD]}}\"\n\
    if [[ \"${{cur}}\" == -* ]]; then\n\
        COMPREPLY=( $(compgen -W \"{joined_flags} --help --version\" -- \"${{cur}}\") )\n\
        return 0\n\
    fi\n\
    if [[ ${{COMP_CWORD}} -eq 1 ]]; then\n\
        COMPREPLY=( $(compgen -W \"{joined_subs}\" -- \"${{cur}}\") )\n\
        return 0\n\
    fi\n\
}}\n\
complete -F _agent_iphone_completions agent-iphone\n"
        )),
        "zsh" => {
            let mut entries = String::new();
            for (name, about) in &subcommands {
                let desc = about.replace(':', " - ");
                entries.push_str(&format!("        '{name}:{desc}'\n"));
            }
            Ok(format!(
                "#compdef agent-iphone\n\
_agent_iphone() {{\n\
    local -a commands\n\
    commands=(\n\
{entries}\
    )\n\
    if (( CURRENT == 2 )); then\n\
        _describe 'command' commands\n\
    else\n\
        _arguments '*:flag:({joined_flags} --help --version)'\n\
    fi\n\
}}\n\
compdef _agent_iphone agent-iphone\n"
            ))
        }
        "fish" => {
            let mut out = String::from("# fish completion for agent-iphone\n");
            for (name, about) in &subcommands {
                out.push_str(&format!(
                    "complete -c agent-iphone -n \"__fish_use_subcommand\" -a \"{name}\" -d \"{about}\"\n"
                ));
            }
            for flag in &global_flags {
                let trimmed = flag.trim_start_matches("--");
                out.push_str(&format!("complete -c agent-iphone -l \"{trimmed}\"\n"));
            }
            Ok(out)
        }
        "powershell" | "pwsh" => {
            let quoted_subs = sub_names
                .iter()
                .map(|s| format!("'{s}'"))
                .collect::<Vec<_>>()
                .join(", ");
            let quoted_flags = global_flags
                .iter()
                .map(|s| format!("'{s}'"))
                .collect::<Vec<_>>()
                .join(", ");
            Ok(format!(
                "# PowerShell completion for agent-iphone\n\
Register-ArgumentCompleter -Native -CommandName 'agent-iphone' -ScriptBlock {{\n\
    param($wordToComplete, $commandAst, $cursorPosition)\n\
    $commands = @({quoted_subs})\n\
    $flags = @({quoted_flags}, '--help', '--version')\n\
    $pool = if ($wordToComplete -like '-*') {{ $flags }} else {{ $commands }}\n\
    $pool | Where-Object {{ $_ -like \"$wordToComplete*\" }} | ForEach-Object {{\n\
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)\n\
    }}\n\
}}\n"
            ))
        }
        other => anyhow::bail!(
            "Unsupported shell {other:?}; expected one of: bash, zsh, fish, powershell."
        ),
    }
}

fn detect_install_method(exe_path: &std::path::Path) -> &'static str {
    let norm = exe_path.to_string_lossy().replace('\\', "/");
    if norm.contains("/Cellar/")
        || norm.contains("/homebrew/")
        || norm.contains("/linuxbrew/")
        || norm.contains("/opt/homebrew/")
    {
        "homebrew"
    } else if norm.contains("/.cargo/bin/") {
        "cargo"
    } else if norm.contains("/node_modules/") || norm.contains("/agent-iphone/npm/") {
        "npm"
    } else {
        "standalone"
    }
}

fn resolve_release_target() -> Option<(&'static str, &'static str, &'static str)> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some(("darwin-arm64", "tar.gz", "")),
        ("linux", "x86_64") => Some(("linux-x86_64", "tar.gz", "")),
        ("linux", "aarch64") => Some(("linux-arm64", "tar.gz", "")),
        ("windows", "x86_64") => Some(("windows-x86_64", "zip", ".exe")),
        ("windows", "aarch64") => Some(("windows-arm64", "zip", ".exe")),
        _ => None,
    }
}

fn parse_sha256sums_entry(sums_text: &str, archive_name: &str) -> Option<String> {
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let hash = parts.next()?.to_ascii_lowercase();
        let raw_name = parts
            .next()?
            .trim_start_matches('*')
            .trim_start_matches("./");
        if raw_name == archive_name
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(hash);
        }
    }
    None
}

fn run_upgrade_command(check: bool, target_version: Option<&str>, repo: &str) -> Result<Value> {
    let current_ver = env!("CARGO_PKG_VERSION");
    let exe_path = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("agent-iphone"));
    let install_method = detect_install_method(&exe_path);

    let tag = if let Some(v) = target_version.map(str::trim).filter(|s| !s.is_empty()) {
        if v.starts_with('v') {
            v.to_string()
        } else {
            format!("v{v}")
        }
    } else {
        let api_url = format!("https://api.github.com/repos/{repo}/releases/latest");
        let resp = ureq::get(&api_url)
            .header("User-Agent", &format!("agent-iphone/{current_ver}"))
            .header("Accept", "application/vnd.github+json")
            .call()
            .map_err(|e| anyhow::anyhow!("Failed to query GitHub Releases ({api_url}): {e}"))?;
        let body_text = resp
            .into_body()
            .read_to_string()
            .map_err(|e| anyhow::anyhow!("Failed to read GitHub Releases body: {e}"))?;
        let body: Value = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("Failed to parse GitHub Releases JSON: {e}"))?;
        body.get("tag_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("GitHub Releases response missing tag_name"))?
            .to_string()
    };

    let latest_ver = tag.trim_start_matches('v');
    let update_available = latest_ver != current_ver;
    let release_url = format!("https://github.com/{repo}/releases/tag/{tag}");
    let suggested_command = match install_method {
        "homebrew" => "brew upgrade agent-iphone".to_string(),
        "cargo" => "cargo binstall agent-iphone || cargo install agent-iphone --locked".to_string(),
        "npm" => "npm install -g agent-iphone@latest".to_string(),
        _ if cfg!(windows) => format!(
            "cargo binstall agent-iphone --version {latest_ver}  # or download the Windows zip from https://github.com/{repo}/releases/tag/{tag}"
        ),
        _ => format!(
            "curl -fsSL https://raw.githubusercontent.com/{repo}/main/scripts/install.sh | sh -s -- --version {tag}"
        ),
    };

    if check || !update_available {
        return Ok(serde_json::json!({
            "ok": true,
            "check_only": check,
            "current_version": current_ver,
            "latest_version": latest_ver,
            "tag": tag,
            "update_available": update_available,
            "install_method": install_method,
            "release_url": release_url,
            "suggested_command": suggested_command,
        }));
    }

    let force_replace = std::env::var("AGENT_IPHONE_FORCE_SELF_REPLACE")
        .ok()
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"));
    if install_method != "standalone" && !force_replace {
        return Ok(serde_json::json!({
            "ok": true,
            "upgraded": false,
            "current_version": current_ver,
            "latest_version": latest_ver,
            "tag": tag,
            "install_method": install_method,
            "message": format!("Managed by {install_method}; run the package manager upgrade command instead."),
            "suggested_command": suggested_command,
        }));
    }

    let Some((target_id, ext, bin_ext)) = resolve_release_target() else {
        anyhow::bail!(
            "No prebuilt release target for {}/{}; build from source via `cargo install agent-iphone`.",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    };

    let archive_base = format!("agent-iphone-{tag}-{target_id}");
    let archive_name = format!("{archive_base}.{ext}");
    let base_dl = format!("https://github.com/{repo}/releases/download/{tag}");
    let archive_url = format!("{base_dl}/{archive_name}");
    let sums_url = format!("{base_dl}/SHA256SUMS");

    let sums_text = ureq::get(&sums_url)
        .header("User-Agent", &format!("agent-iphone/{current_ver}"))
        .call()
        .map_err(|e| anyhow::anyhow!("Failed to download SHA256SUMS from {sums_url}: {e}"))?
        .into_body()
        .read_to_string()
        .map_err(|e| anyhow::anyhow!("Failed to read SHA256SUMS body: {e}"))?;
    let expected_sha = parse_sha256sums_entry(&sums_text, &archive_name).ok_or_else(|| {
        anyhow::anyhow!(
            "Archive {archive_name} missing from SHA256SUMS; refusing unverified upgrade."
        )
    })?;

    let archive_bytes = ureq::get(&archive_url)
        .header("User-Agent", &format!("agent-iphone/{current_ver}"))
        .call()
        .map_err(|e| anyhow::anyhow!("Failed to download {archive_url}: {e}"))?
        .into_body()
        .with_config()
        .limit(256 * 1024 * 1024)
        .read_to_vec()
        .map_err(|e| anyhow::anyhow!("Failed to read release archive bytes: {e}"))?;

    let actual_sha = agent_iphone_vision::sha256_hex(&archive_bytes);
    if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
        anyhow::bail!(
            "SHA-256 verification FAILED for {archive_name}: expected {expected_sha}, got {actual_sha}"
        );
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("agent-iphone-upgrade-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir)?;
    let archive_path = tmp_dir.join(&archive_name);
    std::fs::write(&archive_path, &archive_bytes)?;

    let extract_status = if ext == "tar.gz" {
        let mut cmd = std::process::Command::new("tar");
        cmd.args(["-xzf"])
            .arg(&archive_path)
            .arg("-C")
            .arg(&tmp_dir)
            .stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            cmd.creation_flags(0x0800_0000);
        }
        cmd.status()
    } else if cfg!(windows) {
        // Windows 10 1803+ and Windows 11 ship bsdtar (`tar.exe`), which extracts `.zip`
        // archives natively without GNU `unzip`. Fall back to PowerShell `Expand-Archive`.
        let mut tar_cmd = std::process::Command::new("tar");
        tar_cmd
            .args(["-xf"])
            .arg(&archive_path)
            .arg("-C")
            .arg(&tmp_dir)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            tar_cmd.creation_flags(0x0800_0000);
        }
        match tar_cmd.status() {
            Ok(st) if st.success() => Ok(st),
            _ => {
                let mut ps_cmd = std::process::Command::new("powershell");
                ps_cmd
                    .args([
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        &format!(
                            "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                            archive_path.display().to_string().replace('\'', "''"),
                            tmp_dir.display().to_string().replace('\'', "''"),
                        ),
                    ])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null());
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt as _;
                    ps_cmd.creation_flags(0x0800_0000);
                }
                ps_cmd.status()
            }
        }
    } else {
        match std::process::Command::new("unzip")
            .arg("-q")
            .arg(&archive_path)
            .arg("-d")
            .arg(&tmp_dir)
            .status()
        {
            Ok(st) => Ok(st),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::process::Command::new("tar")
                .args(["-xf"])
                .arg(&archive_path)
                .arg("-C")
                .arg(&tmp_dir)
                .status(),
            Err(e) => Err(e),
        }
    };
    let status =
        extract_status.map_err(|e| anyhow::anyhow!("Failed to extract {archive_name}: {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        anyhow::bail!("Extraction of {archive_name} failed with status {status}");
    }

    let src_root = if tmp_dir.join(&archive_base).is_dir() {
        tmp_dir.join(&archive_base)
    } else {
        tmp_dir.clone()
    };
    let install_dir = exe_path
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut replaced = Vec::new();
    for bin_name in [
        format!("agent-iphone{bin_ext}"),
        format!("agent-iphone-mcp{bin_ext}"),
    ] {
        let src = src_root.join(&bin_name);
        let dst = install_dir.join(&bin_name);
        if src.is_file() && (dst.exists() || bin_name.starts_with("agent-iphone")) {
            let tmp_dst = install_dir.join(format!(".{bin_name}.upgrade.{}", std::process::id()));
            std::fs::copy(&src, &tmp_dst)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&tmp_dst, std::fs::Permissions::from_mode(0o755));
            }
            #[cfg(windows)]
            {
                // On Windows a running executable cannot be overwritten directly, but it can
                // be renamed aside before moving the new binary into place.
                let backup_dst = install_dir.join(format!("{bin_name}.old"));
                let _ = std::fs::remove_file(&backup_dst);
                if dst.exists() {
                    let _ = std::fs::rename(&dst, &backup_dst);
                }
                if let Err(err) = std::fs::rename(&tmp_dst, &dst) {
                    let _ = std::fs::rename(&backup_dst, &dst);
                    return Err(err.into());
                }
                let _ = std::fs::remove_file(&backup_dst);
            }
            #[cfg(not(windows))]
            std::fs::rename(&tmp_dst, &dst)?;
            replaced.push(dst.display().to_string());
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    Ok(serde_json::json!({
        "ok": true,
        "upgraded": true,
        "previous_version": current_ver,
        "installed_version": latest_ver,
        "tag": tag,
        "sha256": actual_sha,
        "replaced_binaries": replaced,
    }))
}

fn find_binary_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

fn run_share_command(provider: &str, port: u16, dry_run: bool) -> Result<Value> {
    let norm = provider.trim().to_ascii_lowercase();
    let (canonical_provider, binary, args, install_hint) = match norm.as_str() {
        "tailscale" | "ts" => (
            "tailscale",
            "tailscale",
            vec![
                "funnel".to_string(),
                "--bg=false".to_string(),
                port.to_string(),
            ],
            "Install Tailscale (https://tailscale.com/download) and enable Funnel (`tailscale funnel status`). For tailnet-only private access, use `tailscale serve`.",
        ),
        "cloudflare" | "cloudflared" | "cf" => (
            "cloudflare",
            "cloudflared",
            vec![
                "tunnel".to_string(),
                "--url".to_string(),
                format!("http://127.0.0.1:{port}"),
            ],
            "Install cloudflared (https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/).",
        ),
        other => {
            anyhow::bail!("Unsupported --provider {other:?}; expected `tailscale` or `cloudflare`.")
        }
    };

    let binary_path = find_binary_in_path(binary);
    let command_str = format!("{binary} {}", args.join(" "));
    let security_note = "Run Studio with `--allow-remote-approval` so non-loopback requests are strictly restricted to WebAuthn Passkey approval routes (`/approve`).";

    if dry_run {
        return Ok(serde_json::json!({
            "ok": true,
            "dry_run": true,
            "provider": canonical_provider,
            "port": port,
            "binary": binary,
            "binary_found": binary_path.is_some(),
            "binary_path": binary_path.map(|p| p.display().to_string()),
            "args": args,
            "command": command_str,
            "install_hint": install_hint,
            "security_note": security_note,
        }));
    }

    let Some(resolved_bin) = binary_path else {
        anyhow::bail!("Tunnel binary `{binary}` not found in PATH. {install_hint}");
    };

    eprintln!("[agent-iphone share] Launching `{command_str}`...");
    eprintln!("[agent-iphone share] {security_note}");
    let status = std::process::Command::new(&resolved_bin)
        .args(&args)
        .status()
        .map_err(|e| anyhow::anyhow!("Failed to spawn `{binary}`: {e}"))?;

    Ok(serde_json::json!({
        "ok": status.success(),
        "dry_run": false,
        "provider": canonical_provider,
        "port": port,
        "command": command_str,
        "exit_code": status.code(),
    }))
}

fn run_doctor_fix(runtime_dir: &std::path::Path) -> Value {
    let mut fixes_applied: Vec<String> = Vec::new();
    let mut manual_steps: Vec<String> = Vec::new();

    if std::fs::create_dir_all(runtime_dir).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if std::fs::set_permissions(runtime_dir, std::fs::Permissions::from_mode(0o700)).is_ok()
            {
                fixes_applied.push(format!(
                    "Ensured runtime directory {} exists with 0700 permissions",
                    runtime_dir.display()
                ));
            }
        }
        #[cfg(not(unix))]
        {
            fixes_applied.push(format!(
                "Ensured runtime directory {} exists",
                runtime_dir.display()
            ));
        }
    }

    let shots_dir = runtime_dir.join("screenshots");
    if std::fs::create_dir_all(&shots_dir).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&shots_dir, std::fs::Permissions::from_mode(0o700));
        }
        fixes_applied.push(format!(
            "Ensured screenshots ring directory {} exists",
            shots_dir.display()
        ));
    }

    let vision_cache = agent_iphone_vision::resolve_vision_cache_dir();
    if std::fs::create_dir_all(&vision_cache).is_ok() {
        fixes_applied.push(format!(
            "Ensured vision model cache directory {} exists",
            vision_cache.display()
        ));
    }
    let siglip_cached = agent_iphone_vision::is_siglip_model_cached(&vision_cache);
    if !siglip_cached {
        manual_steps.push(
            "Optional: cache local AetherUI / SigLIP 2 (Apache-2.0) vision models via `agent-iphone models download-aether`."
                .to_string(),
        );
    }

    #[cfg(target_os = "linux")]
    {
        let udev_exists = std::path::Path::new("/etc/udev/rules.d/39-usbmuxd.rules").exists()
            || std::path::Path::new("/lib/udev/rules.d/39-usbmuxd.rules").exists()
            || std::path::Path::new("/usr/lib/udev/rules.d/39-usbmuxd.rules").exists();
        if !udev_exists {
            manual_steps.push(
                "Linux USB: install `usbmuxd` (`sudo apt install usbmuxd` or distro equivalent) so physical iPhones enumerate over USB."
                    .to_string(),
            );
        }
    }

    serde_json::json!({
        "ok": true,
        "fixes_applied": fixes_applied,
        "manual_steps": manual_steps,
        "vision_cache_dir": vision_cache.display().to_string(),
        "siglip_cached": siglip_cached,
    })
}

fn write_doctor_bundle(
    path: &std::path::Path,
    doctor_report: &Value,
    client: &PhoneClient,
) -> Result<Value> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let vision_cache = agent_iphone_vision::resolve_vision_cache_dir();
    let siglip_spec = agent_iphone_vision::siglip2_model_spec();
    let journal_entries: Vec<Value> = client
        .journal()
        .recent(100)
        .into_iter()
        .filter_map(|e| serde_json::to_value(e).ok())
        .collect();

    let raw_bundle = serde_json::json!({
        "schema": "agent-iphone-doctor-bundle/v1",
        "cli_version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "doctor": doctor_report,
        "recent_journal": journal_entries,
        "vision": {
            "cache_dir": vision_cache.display().to_string(),
            "siglip_model_id": siglip_spec.model_id,
            "siglip_license": siglip_spec.license,
            "siglip_cached": agent_iphone_vision::is_siglip_model_cached(&vision_cache),
        }
    });
    let redacted_bundle = agent_iphone_core::redact_trajectory_value(&raw_bundle);
    let payload = serde_json::to_vec_pretty(&redacted_bundle)?;

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(&payload)?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, &payload)?;
    }

    Ok(serde_json::json!({
        "schema": "agent-iphone-doctor-bundle/v1",
        "path": path.display().to_string(),
        "bytes": payload.len(),
        "redacted": true,
    }))
}

/// Resolve MCP `--profile`: delegates to `ToolProfile::parse` first (so native `code`/`repl`
/// variants work automatically once merged), and falls back cleanly to the 4-tool Code-Mode
/// surface (`phone_observe`, `phone_script`, `phone_control_lock`, `phone_status`) for
/// `code` / `repl` when running against a `ToolProfile` that only defines `full`/`compact`.
fn resolve_mcp_tool_profile(raw: &str) -> Result<(ToolProfile, Option<Vec<String>>)> {
    match ToolProfile::parse(raw) {
        Ok(prof) => Ok((prof, None)),
        Err(err) => {
            let norm = raw.trim().to_ascii_lowercase();
            if norm == "code" || norm == "repl" {
                Ok((
                    ToolProfile::Full,
                    Some(vec![
                        "phone_observe".to_string(),
                        "phone_script".to_string(),
                        "phone_control_lock".to_string(),
                        "phone_status".to_string(),
                    ]),
                ))
            } else {
                Err(anyhow::Error::msg(err))
            }
        }
    }
}

/// Support both `agent-iphone flow <PATH>` and `agent-iphone flow run <PATH> [--heal]`.
fn resolve_flow_file_path(path: &std::path::Path, flow_path: Option<&std::path::Path>) -> PathBuf {
    if path == std::path::Path::new("run")
        && let Some(explicit) = flow_path
    {
        return explicit.to_path_buf();
    }
    path.to_path_buf()
}

fn default_flow_cache_sidecar_path(flow_path: &std::path::Path) -> PathBuf {
    let stem = flow_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("flow");
    flow_path.with_file_name(format!("{stem}.cache.yaml"))
}

fn parse_step_range(raw: &str) -> agent_iphone_core::CoreResult<(u64, u64)> {
    let trimmed = raw.trim();
    let Some((a, b)) = trimmed.split_once("..") else {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid --steps range {raw:?}; expected START..END (e.g. 2..10)."),
        ));
    };
    let start: u64 = a.trim().parse().map_err(|_| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid --steps start in {raw:?}; expected unsigned integer."),
        )
    })?;
    let end: u64 = b.trim().trim_start_matches('=').parse().map_err(|_| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid --steps end in {raw:?}; expected unsigned integer."),
        )
    })?;
    if end < start {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid --steps range {raw:?}: end ({end}) < start ({start})."),
        ));
    }
    Ok((start, end))
}

fn run_memory_command(args: MemoryArgs) -> agent_iphone_core::CoreResult<Value> {
    let default_dir = agent_iphone_core::default_memory_dir();
    match args.action {
        MemoryCommand::Tips {
            bundle_id,
            add,
            category,
            screen,
            path,
        } => {
            let store_path = path.unwrap_or_else(|| default_dir.join("memory.json"));
            let mut store = agent_iphone_core::MemoryStore::load_json(&store_path)?;
            if let Some(lesson) = add {
                let bid = bundle_id.clone().ok_or_else(|| {
                    agent_iphone_core::CoreError::coded(
                        "INVALID_PARAMS",
                        "--bundle-id is required when adding a tip with --add.",
                    )
                })?;
                let tip = agent_iphone_core::AppTip {
                    id: format!("tip-{}", uuid::Uuid::new_v4().simple()),
                    bundle_id: bid,
                    app_version: None,
                    screen_fingerprint: screen,
                    category,
                    lesson,
                    confidence: 0.9,
                    hit_count: 0,
                    updated_at_ms: agent_iphone_core::now_epoch_ms(),
                };
                store.add_tip(tip);
                store.save_json(&store_path)?;
            }
            let tips: Vec<&agent_iphone_core::AppTip> = store
                .tips
                .iter()
                .filter(|t| {
                    bundle_id
                        .as_deref()
                        .map(|b| t.bundle_id.eq_ignore_ascii_case(b.trim()))
                        .unwrap_or(true)
                })
                .collect();
            Ok(serde_json::json!({
                "ok": true,
                "path": store_path.display().to_string(),
                "count": tips.len(),
                "tips": tips,
            }))
        }
        MemoryCommand::Shortcuts {
            bundle_id,
            record_outcome,
            ok,
            path,
        } => {
            let store_path = path.unwrap_or_else(|| default_dir.join("memory.json"));
            let mut store = agent_iphone_core::MemoryStore::load_json(&store_path)?;
            let mut updated = false;
            if let Some(ref name) = record_outcome {
                updated = store.record_shortcut_outcome(name, ok.unwrap_or(true));
                if updated {
                    store.save_json(&store_path)?;
                }
            }
            let shortcuts: Vec<&agent_iphone_core::AppShortcut> = store
                .shortcuts
                .iter()
                .filter(|s| {
                    bundle_id
                        .as_deref()
                        .map(|b| s.bundle_id.eq_ignore_ascii_case(b.trim()))
                        .unwrap_or(true)
                })
                .collect();
            Ok(serde_json::json!({
                "ok": true,
                "path": store_path.display().to_string(),
                "updated": updated,
                "count": shortcuts.len(),
                "shortcuts": shortcuts,
            }))
        }
        MemoryCommand::Graph {
            bundle_id,
            from,
            to,
            index_trajectory,
            compact,
            path,
        } => {
            let graph_path = path.unwrap_or_else(|| default_dir.join("app_graph.jsonl"));
            let mut graph = agent_iphone_core::AppGraph::load_from_jsonl(&graph_path)?;
            let mut indexed_transitions = 0usize;
            if let Some(ref traj_dir) = index_trajectory {
                let (_, steps) = agent_iphone_core::load_trajectory_session(traj_dir)?;
                indexed_transitions = graph.index_trajectory_steps(&steps);
                graph.compact_jsonl(&graph_path)?;
            } else if compact {
                graph.compact_jsonl(&graph_path)?;
            }
            let shortest_path = match (bundle_id.as_deref(), from.as_deref(), to.as_deref()) {
                (Some(bid), Some(f), Some(t)) => graph.shortest_path(bid, f, t),
                _ => None,
            };
            let frequent_paths = bundle_id
                .as_deref()
                .map(|bid| graph.mine_frequent_paths(bid, 2, 4, 2))
                .unwrap_or_default();
            Ok(serde_json::json!({
                "ok": true,
                "path": graph_path.display().to_string(),
                "node_count": graph.node_count(),
                "edge_count": graph.edge_count(),
                "indexed_transitions": indexed_transitions,
                "summary": graph.summary_for_bundle(bundle_id.as_deref()),
                "shortest_path": shortest_path,
                "frequent_paths": frequent_paths,
            }))
        }
        MemoryCommand::Hints {
            bundle_id,
            screen,
            max_tips,
            max_shortcuts,
            path,
        } => {
            let store_path = path.unwrap_or_else(|| default_dir.join("memory.json"));
            let store = agent_iphone_core::MemoryStore::load_json(&store_path)?;
            let hints =
                store.query_for_screen(&bundle_id, screen.as_deref(), max_tips, max_shortcuts);
            Ok(serde_json::json!({
                "ok": true,
                "path": store_path.display().to_string(),
                "hints": hints,
            }))
        }
    }
}

fn run_eval_command(args: EvalArgs) -> agent_iphone_core::CoreResult<Value> {
    let suite = args.suite.trim().to_ascii_lowercase();
    let mode = agent_iphone_core::IosWorldMode::parse(&args.mode).ok_or_else(|| {
        agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "Unsupported --mode {:?}; expected 'vision', 'xml', or 'mcp'.",
                args.mode
            ),
        )
    })?;
    let seeds = args.seeds.max(1);

    let mut safety_opt: Option<agent_iphone_core::SafetyBenchReport> = None;
    let mut iosworld_opt: Option<agent_iphone_core::IosWorldSuiteSummary> = None;
    let mut bmoca_opt: Option<agent_iphone_core::BmocaMatrixReport> = None;

    match suite.as_str() {
        "safety" => {
            safety_opt = Some(agent_iphone_core::run_offline_safety_bench());
        }
        "iosworld" => {
            let specs = agent_iphone_core::builtin_iosworld_smoke_specs();
            iosworld_opt = Some(agent_iphone_core::run_offline_iosworld_suite(
                &specs,
                mode,
                seeds,
                Some(args.token_budget),
            ));
        }
        "bmoca" => {
            let cells = agent_iphone_core::default_bmoca_perturbations();
            bmoca_opt = Some(agent_iphone_core::run_offline_bmoca_suite(&cells));
        }
        "all" => {
            safety_opt = Some(agent_iphone_core::run_offline_safety_bench());
            let specs = agent_iphone_core::builtin_iosworld_smoke_specs();
            iosworld_opt = Some(agent_iphone_core::run_offline_iosworld_suite(
                &specs,
                mode,
                seeds,
                Some(args.token_budget),
            ));
            let cells = agent_iphone_core::default_bmoca_perturbations();
            bmoca_opt = Some(agent_iphone_core::run_offline_bmoca_suite(&cells));
        }
        other => {
            return Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "Unsupported --suite {other:?}; expected 'safety', 'iosworld', 'bmoca', or 'all'."
                ),
            ));
        }
    }

    let ok = safety_opt.as_ref().map(|r| r.ok).unwrap_or(true)
        && iosworld_opt.as_ref().map(|r| r.ok).unwrap_or(true)
        && bmoca_opt.as_ref().map(|r| r.ok).unwrap_or(true);

    let html_path = if let Some(ref dest) = args.html {
        let input = replay_report::SessionReplayExplorerInput {
            session_id: format!("eval-{suite}"),
            title: format!("agent-iphone Offline Eval Report ({suite})"),
            steps: Vec::new(),
            screenshots_base64: std::collections::BTreeMap::new(),
            ax_snapshots: std::collections::BTreeMap::new(),
            diff_report: None,
            safety_report: safety_opt.clone(),
            eval_metrics: iosworld_opt.as_ref().map(|r| r.metrics.clone()),
            divergences: Vec::new(),
        };
        replay_report::write_session_replay_explorer_html(dest, &input)
            .map_err(|e| agent_iphone_core::CoreError::coded("IO_ERROR", e.to_string()))?;
        Some(dest.display().to_string())
    } else {
        None
    };

    Ok(serde_json::json!({
        "ok": ok,
        "suite": suite,
        "safety": safety_opt,
        "iosworld": iosworld_opt,
        "bmoca": bmoca_opt,
        "html_path": html_path,
    }))
}

#[cfg(test)]
mod daemon_hint_tests {
    use agent_iphone_core::CoreError;

    use super::*;

    #[test]
    fn a_read_only_daemon_is_named_when_the_flag_was_already_passed() {
        let err = CoreError::coded(
            "CONTROL_DISABLED",
            "Action \"launch_app\" blocked: running in read-only mode.",
        );
        let explained = explain_read_only_daemon(err, true);
        assert_eq!(explained.code(), "CONTROL_DISABLED");
        let envelope = explained.to_json_envelope();
        let hint = envelope["hint"].as_str().expect("hint present");
        assert!(hint.contains("daemon"));
        assert!(hint.contains("--no-daemon"));
        assert_eq!(envelope["details"]["gate"], "daemon_only");
        assert_eq!(envelope["details"]["client_allow_control"], true);
        assert_eq!(envelope["details"]["daemon_control_enabled"], false);

        // Without the flag the plain message is right: the caller really did not ask.
        let plain = CoreError::coded("CONTROL_DISABLED", "blocked");
        let untouched = explain_read_only_daemon(plain, false);
        assert!(untouched.to_json_envelope()["hint"].is_null());

        // Unrelated errors are never rewritten.
        let other = CoreError::coded("TIMEOUT", "timed out");
        assert!(explain_read_only_daemon(other, true).to_json_envelope()["hint"].is_null());
    }

    #[test]
    fn dual_boundary_control_disabled_enrichment_covers_all_four_gates() {
        // 1. client_only: daemon allows control, CLI omitted --allow-control
        let client_only = enrich_control_disabled_with_probe(
            CoreError::coded("CONTROL_DISABLED", "blocked"),
            false,
            Some(true),
        );
        let env1 = client_only.to_json_envelope();
        assert_eq!(env1["details"]["gate"], "client_only");
        assert_eq!(env1["details"]["daemon_control_enabled"], true);
        assert!(
            env1["hint"]
                .as_str()
                .unwrap()
                .contains("already has control enabled")
        );

        // 2. both: daemon read-only AND CLI omitted --allow-control
        let both = enrich_control_disabled_with_probe(
            CoreError::coded("CONTROL_DISABLED", "blocked"),
            false,
            Some(false),
        );
        let env2 = both.to_json_envelope();
        assert_eq!(env2["details"]["gate"], "both");
        assert_eq!(env2["details"]["daemon_control_enabled"], false);
        let h2 = env2["hint"].as_str().unwrap();
        assert!(h2.contains("daemon stop"));
        assert!(h2.contains("--allow-control"));

        // 3. client_no_daemon: no daemon reachable
        let no_daemon = enrich_control_disabled_with_probe(
            CoreError::coded("CONTROL_DISABLED", "blocked"),
            false,
            None,
        );
        let env3 = no_daemon.to_json_envelope();
        assert_eq!(env3["details"]["gate"], "client_no_daemon");
        assert_eq!(env3["details"]["daemon_running"], false);
        assert!(
            env3["hint"]
                .as_str()
                .unwrap()
                .contains("AGENT_IPHONE_ALLOW_CONTROL=1")
        );

        // 4. Already-classified daemon_only error is never overwritten
        let daemon_only =
            explain_read_only_daemon(CoreError::coded("CONTROL_DISABLED", "blocked"), true);
        let kept = enrich_control_disabled_with_probe(daemon_only, true, Some(false));
        assert_eq!(kept.to_json_envelope()["details"]["gate"], "daemon_only");
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn act_args_parses_verb_and_flags_or_raw_json() {
        let cli_home = Cli::try_parse_from(["agent-iphone", "--no-daemon", "act", "home"]).unwrap();
        assert!(cli_home.no_daemon);
        match cli_home.command {
            Commands::Act(args) => {
                let act = args.into_phone_action(Some("s1".into())).unwrap();
                assert_eq!(act.action.as_deref(), Some("home"));
                assert_eq!(act.session_key.as_deref(), Some("s1"));
            }
            other => panic!("expected Act, got {other:?}"),
        }

        let cli_tap = Cli::try_parse_from([
            "agent-iphone",
            "act",
            "tap",
            "--x",
            "120",
            "--y",
            "340",
            "--coord-space",
            "point",
        ])
        .unwrap();
        match cli_tap.command {
            Commands::Act(args) => {
                let act = args.into_phone_action(None).unwrap();
                assert_eq!(act.action.as_deref(), Some("tap"));
                assert_eq!(act.x, Some(120.0));
                assert_eq!(act.y, Some(340.0));
                assert_eq!(act.coord_space.as_deref(), Some("point"));
            }
            other => panic!("expected Act, got {other:?}"),
        }

        let cli_json = Cli::try_parse_from([
            "agent-iphone",
            "act",
            r#"{"action":"fill","selector":"검색","text":"와이파이","submit":true}"#,
        ])
        .unwrap();
        match cli_json.command {
            Commands::Act(args) => {
                let act = args.into_phone_action(None).unwrap();
                assert_eq!(act.action.as_deref(), Some("fill"));
                assert_eq!(act.text.as_deref(), Some("와이파이"));
                assert!(act.submit);
            }
            other => panic!("expected Act, got {other:?}"),
        }
    }

    #[test]
    fn read_and_script_accept_pubench_aliases() {
        let cli_read = Cli::try_parse_from(["agent-iphone", "read", "--app", "--all"]).unwrap();
        match cli_read.command {
            Commands::Read {
                app_only,
                include_offscreen,
                ..
            } => {
                assert!(app_only);
                assert!(include_offscreen);
            }
            other => panic!("expected Read, got {other:?}"),
        }

        let cli_script =
            Cli::try_parse_from(["agent-iphone", "script", "-c", "1+1", "--timeout", "12"])
                .unwrap();
        match cli_script.command {
            Commands::Script {
                code, timeout_s, ..
            } => {
                assert_eq!(code.as_deref(), Some("1+1"));
                assert_eq!(timeout_s, Some(12.0));
            }
            other => panic!("expected Script, got {other:?}"),
        }

        let cli_script_e =
            Cli::try_parse_from(["agent-iphone", "script", "-e", "phone.status()"]).unwrap();
        match cli_script_e.command {
            Commands::Script { code, expr, .. } => {
                assert_eq!(code.as_deref(), Some("phone.status()"));
                assert!(expr.is_none());
            }
            other => panic!("expected Script, got {other:?}"),
        }

        let cli_script_pos =
            Cli::try_parse_from(["agent-iphone", "script", "phone.status().ok"]).unwrap();
        match cli_script_pos.command {
            Commands::Script {
                code, expr, file, ..
            } => {
                assert!(code.is_none());
                assert!(file.is_none());
                assert_eq!(expr.as_deref(), Some("phone.status().ok"));
            }
            other => panic!("expected Script, got {other:?}"),
        }

        let cli_script_file =
            Cli::try_parse_from(["agent-iphone", "script", "-f", "draw_bench.js"]).unwrap();
        match cli_script_file.command {
            Commands::Script {
                code, expr, file, ..
            } => {
                assert!(code.is_none());
                assert!(expr.is_none());
                assert_eq!(file.as_deref(), Some(std::path::Path::new("draw_bench.js")));
            }
            other => panic!("expected Script, got {other:?}"),
        }
    }

    #[test]
    fn tap_hold_and_connect_pair_parse_cleanly() {
        let cli_tap = Cli::try_parse_from([
            "agent-iphone",
            "tap",
            "시작",
            "--hold",
            "0.15",
            "--reuse-observation",
        ])
        .unwrap();
        match cli_tap.command {
            Commands::Tap(args) => {
                assert_eq!(args.target.as_deref(), Some("시작"));
                assert_eq!(args.hold, Some(0.15));
                assert!(args.reuse_observation);
            }
            other => panic!("expected Tap, got {other:?}"),
        }

        let cli_pair = Cli::try_parse_from(["agent-iphone", "connect", "pair"]).unwrap();
        match cli_pair.command {
            Commands::Connect { action, ip, .. } => {
                assert_eq!(action, "pair");
                assert!(ip.is_none());
            }
            other => panic!("expected Connect, got {other:?}"),
        }

        let cli_scroll = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "scroll",
            "down",
            "--duration",
            "0.4",
            "--allow-while-locked",
        ])
        .unwrap();
        match cli_scroll.command {
            Commands::Scroll(args) => {
                assert_eq!(args.direction, "down");
                assert_eq!(args.duration, Some(0.4));
                assert!(args.allow_while_locked);
            }
            other => panic!("expected Scroll, got {other:?}"),
        }

        let cli_stroke = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "stroke",
            "--points",
            "[[100,200],[300,400],[500,200]]",
            "--duration",
            "0.5",
            "--steps",
            "60",
        ])
        .unwrap();
        match cli_stroke.command {
            Commands::Stroke(args) => {
                assert_eq!(
                    args.points.as_deref(),
                    Some("[[100,200],[300,400],[500,200]]")
                );
                assert_eq!(args.duration, Some(0.5));
                assert_eq!(args.steps, Some(60));
            }
            other => panic!("expected Stroke, got {other:?}"),
        }

        let cli_svg = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "stroke",
            "--svg-path",
            "M0 0 L100 0 L50 100 Z",
            "--x",
            "300",
            "--y",
            "200",
            "--width",
            "400",
            "--height",
            "400",
            "--gap-ms",
            "15",
        ])
        .unwrap();
        match cli_svg.command {
            Commands::Stroke(args) => {
                let act = args.to_phone_action(None, None).unwrap();
                assert_eq!(act.action.as_deref(), Some("svg_path"));
                assert_eq!(act.svg_path.as_deref(), Some("M0 0 L100 0 L50 100 Z"));
                assert_eq!(act.x, Some(300.0));
                assert_eq!(act.y, Some(200.0));
                assert_eq!(act.width, Some(400.0));
                assert_eq!(act.height, Some(400.0));
                assert_eq!(act.gap_ms, Some(15));
            }
            other => panic!("expected Stroke, got {other:?}"),
        }

        let cli_read_fb =
            Cli::try_parse_from(["agent-iphone", "read", "--fallback", "vision"]).unwrap();
        match cli_read_fb.command {
            Commands::Read { fallback, .. } => {
                assert_eq!(fallback.as_deref(), Some("vision"));
            }
            other => panic!("expected Read, got {other:?}"),
        }

        let cli_stream_shot = Cli::try_parse_from([
            "agent-iphone",
            "screenshot",
            "--via-stream",
            "--output",
            "live.jpg",
        ])
        .unwrap();
        match cli_stream_shot.command {
            Commands::Screenshot {
                via_stream, output, ..
            } => {
                assert!(via_stream);
                assert_eq!(output.as_deref(), Some("live.jpg"));
            }
            other => panic!("expected Screenshot, got {other:?}"),
        }

        let cli_rec = Cli::try_parse_from([
            "agent-iphone",
            "record",
            "start",
            "--output",
            "demo.mp4",
            "--duration",
            "5",
        ])
        .unwrap();
        match cli_rec.command {
            Commands::Record {
                action,
                output,
                max_seconds,
                ..
            } => {
                assert_eq!(action, "start");
                assert_eq!(output.as_deref(), Some("demo.mp4"));
                assert_eq!(max_seconds, Some(5.0));
            }
            other => panic!("expected Record, got {other:?}"),
        }

        let cli_clip = Cli::try_parse_from([
            "agent-iphone",
            "record",
            "clip",
            "--seconds",
            "2.5",
            "--output",
            "clip.mp4",
        ])
        .unwrap();
        match cli_clip.command {
            Commands::Record {
                action,
                output,
                max_seconds,
                ..
            } => {
                assert_eq!(action, "clip");
                assert_eq!(output.as_deref(), Some("clip.mp4"));
                assert_eq!(max_seconds, Some(2.5));
            }
            other => panic!("expected Record clip, got {other:?}"),
        }

        let cli_syslog =
            Cli::try_parse_from(["agent-iphone", "syslog", "read", "--limit", "10"]).unwrap();
        match cli_syslog.command {
            Commands::Syslog { action, max, .. } => {
                assert_eq!(action, "read");
                assert_eq!(max, Some(10));
            }
            other => panic!("expected Syslog read, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn readonly_cli_blocks_control_escalation_and_routes_push_pull_script_via_daemon() {
        use agent_iphone_core::{CoreResult, RpcDispatcher, serve_ipc_until};
        use std::sync::Mutex;

        #[derive(Default)]
        struct RecordingDispatcher {
            calls: Mutex<Vec<(String, Value)>>,
        }

        impl RpcDispatcher for RecordingDispatcher {
            fn dispatch<'life0, 'life1, 'async_trait>(
                &'life0 self,
                method: &'life1 str,
                params: Value,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = CoreResult<Value>> + Send + 'async_trait>,
            >
            where
                'life0: 'async_trait,
                'life1: 'async_trait,
                Self: 'async_trait,
            {
                self.calls
                    .lock()
                    .unwrap()
                    .push((method.to_string(), params));
                let method_owned = method.to_string();
                Box::pin(async move {
                    Ok(serde_json::json!({
                        "ok": true,
                        "method": method_owned,
                        "control_enabled": true,
                        "inline_image": { "data": "base64" },
                    }))
                })
            }
        }

        #[cfg(unix)]
        struct SockCleanup(PathBuf);
        #[cfg(unix)]
        impl Drop for SockCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        #[cfg(unix)]
        let (sock, _cleanup) = {
            use std::os::unix::fs::PermissionsExt;
            // Keep Unix socket path well below macOS's 104-byte sun_path limit AND inside a 0700 dir.
            let base = if std::path::Path::new("/tmp").is_dir() {
                PathBuf::from("/tmp")
            } else {
                std::env::temp_dir()
            };
            let dir = base.join(format!("ai-ipc-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
            let p = dir.join("d.sock");
            let guard = SockCleanup(dir);
            (p, guard)
        };
        #[cfg(windows)]
        let sock = PathBuf::from(format!(
            r"\\.\pipe\agent-iphone-cli-ipc-test-{}",
            std::process::id()
        ));

        let dispatcher = Arc::new(RecordingDispatcher::default());
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let srv_sock = sock.clone();
        let srv_disp = Arc::clone(&dispatcher);
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(srv_sock, srv_disp, async move {
                let _ = stop_rx.await;
            })
            .await;
        });

        // Wait until the IPC server accepts requests (works for both Unix sockets & Windows pipes).
        let mut ready = false;
        for _ in 0..50 {
            if call_ipc(&sock, "ping_ready", serde_json::json!({}))
                .await
                .is_ok()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(ready, "test daemon IPC endpoint should be listening");
        dispatcher.calls.lock().unwrap().clear();

        let readonly_ctx = DaemonDispatchCtx {
            allow_control: false,
            require_human_approval: false,
            require_passkey: false,
            dry_run: false,
            mock: false,
            no_daemon: false,
            has_direct_target: false,
            lock_policy: agent_iphone_core::LockPolicy::Advisory,
            session: Some("sess-ro".into()),
            owner_hint: None,
            owner_process: None,
            udid: None,
            tailnet_ip: None,
            runtime_dir: None,
            trajectory_dir: None,
            skip_ambient_harness_check: false,
        };

        // Read-only CLI must reject mutating commands immediately with CONTROL_DISABLED
        // without forwarding them to a control-enabled daemon or opening direct tunnels.
        let denied_cmds = [
            Cli::try_parse_from(["agent-iphone", "lock", "acquire", "--owner", "ro"]).unwrap(),
            Cli::try_parse_from(["agent-iphone", "lock", "wait", "--auto-acquire"]).unwrap(),
            Cli::try_parse_from(["agent-iphone", "wait-ready", "--auto-acquire"]).unwrap(),
            Cli::try_parse_from(["agent-iphone", "push", "local.txt", "remote.txt"]).unwrap(),
            Cli::try_parse_from(["agent-iphone", "dnd", "on"]).unwrap(),
            Cli::try_parse_from(["agent-iphone", "home"]).unwrap(),
            Cli::try_parse_from(["agent-iphone", "batch", r#"[{"action":"observe"}]"#]).unwrap(),
        ];
        for parsed in &denied_cmds {
            let err = try_dispatch_via_daemon_at(&readonly_ctx, &parsed.command, &sock)
                .await
                .expect("read-only mutating command must return immediate error")
                .expect_err("read-only mutating command must fail");
            assert_eq!(err.code(), "CONTROL_DISABLED");
        }
        // Read-only `script` MUST route through the targeted daemon with `allow_control: false`
        // (monotonic clamping) so multi-device `AGENT_IPHONE_SOCKET` targeting never falls back to
        // an unrelated local USB device.
        let ro_script =
            Cli::try_parse_from(["agent-iphone", "script", "-c", "phone.status()"]).unwrap();
        let ro_script_res = try_dispatch_via_daemon_at(&readonly_ctx, &ro_script.command, &sock)
            .await
            .expect("read-only script must route through targeted daemon")
            .expect("read-only script daemon dispatch should succeed");
        assert!(ro_script_res["ok"].as_bool().unwrap_or(false));
        {
            let calls = dispatcher.calls.lock().unwrap();
            assert_eq!(
                calls.len(),
                1,
                "daemon should have received only the read-only script call (zero blocked mutating calls)"
            );
            assert_eq!(calls[0].0, "script");
            assert_eq!(calls[0].1["allow_control"], Value::Bool(false));
        }

        // Read-only CLI `status` and `capabilities` must both mask `control_enabled: false`.
        for argv in [
            vec!["agent-iphone", "status"],
            vec!["agent-iphone", "capabilities"],
        ] {
            let parsed = Cli::try_parse_from(argv).unwrap();
            let res = try_dispatch_via_daemon_at(&readonly_ctx, &parsed.command, &sock)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(res["control_enabled"], false);
        }

        // Read-only CLI `observe` must not ask daemon to base64-encode an inline image.
        let obs_cmd = Cli::try_parse_from(["agent-iphone", "observe"]).unwrap();
        let obs_res = try_dispatch_via_daemon_at(&readonly_ctx, &obs_cmd.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert!(obs_res.get("inline_image").is_none());
        {
            let calls = dispatcher.calls.lock().unwrap();
            let last = calls.last().unwrap();
            assert_eq!(last.0, "observe");
            assert_eq!(last.1["include_image"], false);
        }

        // Read-only CLI `pull` routes via daemon with an absolute local_path.
        let pull_cmd = Cli::try_parse_from(["agent-iphone", "pull", "a.txt", "out.txt"]).unwrap();
        let pull_res = try_dispatch_via_daemon_at(&readonly_ctx, &pull_cmd.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(pull_res["method"], "pull");
        {
            let calls = dispatcher.calls.lock().unwrap();
            let last = calls.last().unwrap();
            assert_eq!(last.0, "pull");
            let local_path = last.1["local_path"].as_str().unwrap();
            assert!(
                std::path::Path::new(local_path).is_absolute(),
                "expected absolute local_path, got {local_path}"
            );
        }

        // Empty `diagnose --output ""` must not resolve to CWD.
        assert_eq!(resolve_abs_path(Some(&String::new())), None);
        assert_eq!(resolve_abs_path(Some(&"   ".to_string())), None);

        // Control-enabled CLI routes `push`, `script`, and `lock acquire` via daemon.
        let control_ctx = DaemonDispatchCtx {
            allow_control: true,
            ..readonly_ctx
        };
        for argv in [
            vec!["agent-iphone", "--allow-control", "push", "in.txt", "r.txt"],
            vec!["agent-iphone", "--allow-control", "script", "-c", "1+1"],
            vec![
                "agent-iphone",
                "--allow-control",
                "lock",
                "acquire",
                "--owner",
                "rw",
            ],
        ] {
            let parsed = Cli::try_parse_from(argv).unwrap();
            let res = try_dispatch_via_daemon_at(&control_ctx, &parsed.command, &sock)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(res["ok"], true);
        }

        // `--require-human-approval` CLI stamps `require_human_approval: true` over daemon IPC
        // and runs `script` locally instead of escalating through a less-strict daemon.
        let strict_ctx = DaemonDispatchCtx {
            require_human_approval: true,
            session: Some("sess-strict".into()),
            ..control_ctx
        };
        let strict_tap = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "tap",
            "송금",
            "--confirm-risky",
        ])
        .unwrap();
        let _ = try_dispatch_via_daemon_at(&strict_ctx, &strict_tap.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            dispatcher.calls.lock().unwrap().last().unwrap().1["require_human_approval"],
            true
        );
        let strict_script =
            Cli::try_parse_from(["agent-iphone", "--allow-control", "script", "-c", "1+1"])
                .unwrap();
        assert!(
            try_dispatch_via_daemon_at(&strict_ctx, &strict_script.command, &sock)
                .await
                .is_none()
        );

        // `--require-passkey` CLI stamps `require_passkey: true` onto EVERY forwarded daemon IPC
        // request (including `tap`, `script`, `flow`, etc.) so a less-strict daemon cannot drop it.
        let passkey_ctx = DaemonDispatchCtx {
            require_human_approval: false,
            require_passkey: true,
            session: None,
            ..strict_ctx
        };
        let pk_tap = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "--require-passkey",
            "tap",
            "송금",
        ])
        .unwrap();
        let _ = try_dispatch_via_daemon_at(&passkey_ctx, &pk_tap.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            dispatcher.calls.lock().unwrap().last().unwrap().1["require_passkey"],
            true
        );
        let pk_script = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "--require-passkey",
            "script",
            "-c",
            "1+1",
        ])
        .unwrap();
        let _ = try_dispatch_via_daemon_at(&passkey_ctx, &pk_script.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            dispatcher.calls.lock().unwrap().last().unwrap().1["require_passkey"],
            true
        );

        let _ = stop_tx.send(());
        let _ = srv.await;
    }

    #[test]
    fn audio_subcommand_parses_cleanly() {
        let parsed = Cli::try_parse_from([
            "agent-iphone",
            "audio",
            "transcribe",
            "--path",
            "sample.wav",
            "--silence-gate-db",
            "-48.5",
            "--language",
            "en",
        ])
        .unwrap();
        match parsed.command {
            Commands::Audio(args) => {
                assert_eq!(args.action, "transcribe");
                assert_eq!(args.path, Some(PathBuf::from("sample.wav")));
                assert!((args.silence_gate_db - (-48.5)).abs() < 1e-6);
                assert_eq!(args.language.as_deref(), Some("en"));
            }
            other => panic!("expected Audio command, got {other:?}"),
        }
    }

    #[test]
    fn local_operator_recovery_and_mirror_token_and_ddi_manifest_subcommands_parse() {
        let ct = Cli::try_parse_from(["agent-iphone", "clear-taint", "--force"]).unwrap();
        assert!(matches!(ct.command, Commands::ClearTaint { force: true }));

        let qc = Cli::try_parse_from([
            "agent-iphone",
            "quarantine-clear",
            "--device",
            "00008140-TEST",
        ])
        .unwrap();
        match qc.command {
            Commands::QuarantineClear { device } => assert_eq!(device, "00008140-TEST"),
            other => panic!("expected QuarantineClear, got {other:?}"),
        }

        let mirror = Cli::try_parse_from([
            "agent-iphone",
            "serve-mirror",
            "--bind",
            "127.0.0.1:9000",
            "--fps",
            "5",
            "--token",
            "my-secret-tok",
            "--allow-remote-approval",
        ])
        .unwrap();
        match mirror.command {
            Commands::ServeMirror {
                bind,
                fps,
                token,
                allow_remote_approval,
                ..
            } => {
                assert_eq!(bind, "127.0.0.1:9000");
                assert_eq!(fps, 5);
                assert_eq!(token.as_deref(), Some("my-secret-tok"));
                assert!(allow_remote_approval);
            }
            other => panic!("expected ServeMirror, got {other:?}"),
        }

        let doc = Cli::try_parse_from([
            "agent-iphone",
            "doctor",
            "--device",
            "--install-ddi",
            "--ddi-manifest",
            "/tmp/ddi-manifest.json",
        ])
        .unwrap();
        match doc.command {
            Commands::Doctor {
                device,
                install_ddi,
                ddi_manifest,
                ..
            } => {
                assert!(device);
                assert!(install_ddi);
                assert_eq!(ddi_manifest, Some(PathBuf::from("/tmp/ddi-manifest.json")));
            }
            other => panic!("expected Doctor, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn honest_ddi_install_never_fakes_success_without_manifest() {
        let preflight =
            agent_iphone_core::evaluate_preflight(&agent_iphone_core::PreflightSnapshot {
                device_id: "TEST-UDID".into(),
                reachable: true,
                paired_and_trusted: true,
                os_version: Some("27.3".into()),
                developer_mode_enabled: Some(true),
                ddi_mounted: false,
                ..Default::default()
            });
        assert!(preflight.needs_ddi_install());
        let doctor_res = serde_json::json!({
            "ok": false,
            "checks": {
                "device_status": { "ios_version": "27.3" },
                "preflight": serde_json::to_value(&preflight).unwrap(),
            }
        });
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let report = run_live_ddi_install(client, &doctor_res, None).await;
        assert_eq!(report["installed"], false);
        assert_eq!(report["already_mounted"], false);
        assert!(report.get("error").and_then(Value::as_str).is_some());
        assert!(report.get("next_step").and_then(Value::as_str).is_some());
        assert!(report.get("plan").is_some());
        assert_eq!(report["plan"]["iosVersion"], "27.3");
    }

    #[tokio::test]
    async fn crashes_subcommand_calls_real_client_crashes_instead_of_hardcoded_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        // The mock backend carries two deterministic sample reports, so a populated
        // payload proves the CLI delegates to `client.crashes()` instead of
        // returning a hardcoded empty stub.
        let out = run_subcommand(
            client,
            None,
            None,
            None,
            Commands::Crashes {
                process: None,
                limit: 10,
                include_retired: false,
            },
        )
        .await
        .expect("crashes should succeed against the mock crash store");
        assert_eq!(out["ok"], true);
        assert_eq!(out["count"], 2);
        assert_eq!(out["source"], "mock_afc");
        assert!(
            out["reports"][0]["name"]
                .as_str()
                .unwrap_or_default()
                .ends_with(".ips")
        );
    }

    #[tokio::test]
    async fn mdns_webview_kill_switch_tailnet_wda_and_oauth_cli_flags_parse_and_gate_control() {
        let dev_cli = Cli::try_parse_from(["agent-iphone", "devices", "--mdns"]).unwrap();
        assert!(matches!(dev_cli.command, Commands::Devices { mdns: true }));

        let tn_cli = Cli::try_parse_from([
            "agent-iphone",
            "--tailnet-ip",
            "100.88.1.2",
            "--wda-url",
            "http://127.0.0.1:8100",
            "status",
        ])
        .unwrap();
        assert_eq!(tn_cli.tailnet_ip.as_deref(), Some("100.88.1.2"));
        assert_eq!(tn_cli.wda_url.as_deref(), Some("http://127.0.0.1:8100"));
        assert!(
            DaemonDispatchCtx::from_cli(&tn_cli, false, TargetPlatform::PhysicalIos)
                .has_direct_target
        );

        let mcp_cli = Cli::try_parse_from([
            "agent-iphone",
            "mcp",
            "--http",
            "127.0.0.1:8787",
            "--enable-oauth",
            "--oauth-consent-token",
            "consent-secret-123",
        ])
        .unwrap();
        match mcp_cli.command {
            Commands::Mcp(args) => {
                assert!(args.enable_oauth);
                assert_eq!(
                    args.oauth_consent_token.as_deref(),
                    Some("consent-secret-123")
                );
            }
            other => panic!("expected Mcp, got {other:?}"),
        }

        let slider_cli = Cli::try_parse_from([
            "agent-iphone",
            "act",
            "slider",
            "--selector",
            "Brightness",
            "--target-ratio",
            "0.75",
        ])
        .unwrap();
        match slider_cli.command {
            Commands::Act(args) => {
                let act = args.into_phone_action(None).unwrap();
                assert_eq!(act.action.as_deref(), Some("slider"));
                assert_eq!(act.target_ratio, Some(0.75));
            }
            other => panic!("expected Act, got {other:?}"),
        }

        // Verify mock subcommand execution for `devices --mdns`, `kill-switch`, and read-only `webview eval` rejection
        let tmp = tempfile::tempdir().unwrap();
        let ro_client = Arc::new(
            PhoneClient::mock(false, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );

        let devs_out = run_subcommand(
            Arc::clone(&ro_client),
            None,
            None,
            None,
            Commands::Devices { mdns: true },
        )
        .await
        .unwrap();
        assert_eq!(devs_out["ok"], true);
        assert_eq!(devs_out["mdns_count"], 1);

        let ks_trip = run_subcommand(
            Arc::clone(&ro_client),
            None,
            None,
            None,
            Commands::KillSwitch {
                reset: false,
                trip: Some("test-trip".into()),
            },
        )
        .await
        .unwrap();
        assert_eq!(ks_trip["kill_switch"]["tripped"], false);
        assert_eq!(ks_trip["kill_switch"]["disabled"], true);

        let ks_reset = run_subcommand(
            Arc::clone(&ro_client),
            None,
            None,
            None,
            Commands::KillSwitch {
                reset: true,
                trip: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(ks_reset["kill_switch"]["tripped"], false);

        let wv_err = run_subcommand(
            ro_client,
            None,
            None,
            None,
            Commands::Webview {
                action: "eval".into(),
                app_id: None,
                page_id: None,
                expr: Some("document.title".into()),
                await_promise: false,
            },
        )
        .await
        .unwrap_err();
        assert_eq!(wv_err.code(), "CONTROL_DISABLED");
    }

    #[test]
    fn new_platform_ddi_passkey_models_and_extended_subcommands_parse() {
        // --platform flag & client factory
        let sim_cli =
            Cli::try_parse_from(["agent-iphone", "--platform", "simulator", "status"]).unwrap();
        assert_eq!(sim_cli.platform, "simulator");
        assert!(
            DaemonDispatchCtx::from_cli(&sim_cli, false, TargetPlatform::IosSimulator)
                .has_direct_target
        );

        let and_cli =
            Cli::try_parse_from(["agent-iphone", "--platform", "android", "status"]).unwrap();
        assert_eq!(and_cli.platform, "android");
        let (_, sim_plat) = build_platform_client(
            "simulator",
            false,
            None,
            ConnectionConfig::default(),
            false,
            false,
        )
        .unwrap();
        assert_eq!(sim_plat, TargetPlatform::IosSimulator);
        let (_, and_plat) = build_platform_client(
            "android",
            false,
            None,
            ConnectionConfig::default(),
            false,
            false,
        )
        .unwrap();
        assert_eq!(and_plat, TargetPlatform::AndroidAdb);
        let (x86_client_a, x86_plat) = build_platform_client(
            "x86sim",
            false,
            None,
            ConnectionConfig {
                udid: Some("iosmux-bench-1".to_string()),
                ..ConnectionConfig::default()
            },
            false,
            false,
        )
        .unwrap();
        assert_eq!(x86_plat, TargetPlatform::X86Sim);
        let (x86_client_b, _) = build_platform_client(
            "x86sim",
            false,
            None,
            ConnectionConfig {
                udid: Some("iosmux-bench-2".to_string()),
                ..ConnectionConfig::default()
            },
            false,
            false,
        )
        .unwrap();
        assert_ne!(x86_client_a.runtime_dir(), x86_client_b.runtime_dir());
        assert_eq!(
            x86_client_a.base_runtime_dir(),
            x86_client_b.base_runtime_dir()
        );
        assert!(
            x86_client_a
                .runtime_dir()
                .ends_with("devices/iosmux-bench-1")
        );
        assert!(
            x86_client_b
                .runtime_dir()
                .ends_with("devices/iosmux-bench-2")
        );
        assert!(
            build_platform_client(
                "blackberry",
                false,
                None,
                ConnectionConfig::default(),
                false,
                false,
            )
            .is_err()
        );

        // ddi status / mount
        let ddi_mount =
            Cli::try_parse_from(["agent-iphone", "ddi", "mount", "--dir", "/tmp/Restore"]).unwrap();
        match ddi_mount.command {
            Commands::Ddi {
                action,
                dir,
                manifest,
                base_url,
            } => {
                assert_eq!(action, "mount");
                assert_eq!(dir, Some(PathBuf::from("/tmp/Restore")));
                assert!(manifest.is_none());
                assert!(base_url.is_none());
            }
            other => panic!("expected Ddi, got {other:?}"),
        }

        // passkey list / revoke / invite
        let pk_revoke =
            Cli::try_parse_from(["agent-iphone", "passkey", "revoke", "cred-1"]).unwrap();
        match pk_revoke.command {
            Commands::Passkey {
                action: Some(PasskeyCommand::Revoke { credential_id }),
            } => {
                assert_eq!(credential_id, "cred-1");
            }
            other => panic!("expected Passkey::Revoke, got {other:?}"),
        }
        let pk_invite = Cli::try_parse_from([
            "agent-iphone",
            "passkey",
            "invite",
            "--rp-id",
            "iphone-host.tailnet.ts.net",
            "--ttl-secs",
            "180",
        ])
        .unwrap();
        match pk_invite.command {
            Commands::Passkey {
                action: Some(PasskeyCommand::Invite { rp_id, ttl_secs }),
            } => {
                assert_eq!(rp_id.as_deref(), Some("iphone-host.tailnet.ts.net"));
                assert_eq!(ttl_secs, 180);
            }
            other => panic!("expected Passkey::Invite, got {other:?}"),
        }

        // models status / download
        let models_dl = Cli::try_parse_from([
            "agent-iphone",
            "models",
            "download",
            "--dir",
            "/tmp/models",
            "--base-url",
            "https://example.invalid/models",
        ])
        .unwrap();
        match models_dl.command {
            Commands::Models {
                action:
                    Some(ModelsCommand::Download {
                        dir,
                        base_url,
                        skip_sha256,
                        ..
                    }),
            } => {
                assert_eq!(dir, Some(PathBuf::from("/tmp/models")));
                assert_eq!(base_url.as_deref(), Some("https://example.invalid/models"));
                assert!(!skip_sha256);
            }
            other => panic!("expected Models::Download, got {other:?}"),
        }

        // open-url & app install/uninstall
        let open_url = Cli::try_parse_from([
            "agent-iphone",
            "open-url",
            "https://example.com",
            "--bundle-id",
            "com.apple.mobilesafari",
            "--confirm-risky",
        ])
        .unwrap();
        assert!(matches!(
            open_url.command,
            Commands::OpenUrl {
                confirm_risky: true,
                ..
            }
        ));

        let app_inst = Cli::try_parse_from([
            "agent-iphone",
            "app",
            "install",
            "/tmp/demo.ipa",
            "--upgrade",
            "--confirm-risky",
        ])
        .unwrap();
        match app_inst.command {
            Commands::App {
                action,
                target,
                upgrade,
                confirm_risky,
            } => {
                assert_eq!(action, "install");
                assert_eq!(target, "/tmp/demo.ipa");
                assert!(upgrade);
                assert!(confirm_risky);
            }
            other => panic!("expected App, got {other:?}"),
        }

        // env-sim & simulate alias (negative coordinates + appearance)
        let loc_cli = Cli::try_parse_from([
            "agent-iphone",
            "env-sim",
            "location",
            "--lat",
            "-33.8688",
            "--lon",
            "151.2093",
        ])
        .unwrap();
        match loc_cli.command {
            Commands::DeviceEnv {
                action:
                    DeviceEnvCommand::Location {
                        lat, lon, clear, ..
                    },
            } => {
                assert!(!clear);
                assert!((lat.unwrap() - (-33.8688)).abs() < 1e-6);
                assert!((lon.unwrap() - 151.2093).abs() < 1e-6);
            }
            other => panic!("expected DeviceEnv::Location, got {other:?}"),
        }
        let app_dark =
            Cli::try_parse_from(["agent-iphone", "simulate", "appearance", "dark"]).unwrap();
        assert!(matches!(
            app_dark.command,
            Commands::DeviceEnv {
                action: DeviceEnvCommand::Appearance { ref mode }
            } if mode == "dark"
        ));

        // files, traffic, flow, explore
        let files_cli = Cli::try_parse_from([
            "agent-iphone",
            "files",
            "Documents",
            "--domain",
            "appDataContainer",
            "--identifier",
            "com.example.app",
        ])
        .unwrap();
        assert!(matches!(files_cli.command, Commands::Files { .. }));

        let traffic_cli = Cli::try_parse_from([
            "agent-iphone",
            "traffic",
            "--duration",
            "2.5",
            "--max-packets",
            "50",
            "--process",
            "Safari",
        ])
        .unwrap();
        assert!(matches!(
            traffic_cli.command,
            Commands::Traffic {
                max_packets: 50,
                ..
            }
        ));

        let flow_cli = Cli::try_parse_from([
            "agent-iphone",
            "flow",
            "/tmp/login.yaml",
            "--stop-on-error",
            "false",
        ])
        .unwrap();
        assert!(matches!(
            flow_cli.command,
            Commands::Flow {
                stop_on_error: Some(false),
                ..
            }
        ));

        let explore_cli = Cli::try_parse_from([
            "agent-iphone",
            "explore",
            "--max-steps",
            "8",
            "--max-depth",
            "2",
            "--bundle-id",
            "com.apple.Preferences",
        ])
        .unwrap();
        assert!(matches!(
            explore_cli.command,
            Commands::Explore {
                max_steps: 8,
                max_depth: 2,
                ..
            }
        ));

        // ActArgs extended fields
        let act_env = Cli::try_parse_from([
            "agent-iphone",
            "act",
            "set_location",
            "--latitude",
            "-12.5",
            "--longitude",
            "45.25",
            "--uri",
            "https://example.com",
            "--local-path",
            "/tmp/a.ipa",
            "--appearance",
            "dark",
            "--locale",
            "ko_KR",
        ])
        .unwrap();
        match act_env.command {
            Commands::Act(args) => {
                let act = args.into_phone_action(None).unwrap();
                assert_eq!(act.latitude, Some(-12.5));
                assert_eq!(act.longitude, Some(45.25));
                assert_eq!(act.uri.as_deref(), Some("https://example.com"));
                assert_eq!(act.local_path.as_deref(), Some("/tmp/a.ipa"));
                assert_eq!(act.appearance.as_deref(), Some("dark"));
                assert_eq!(act.locale.as_deref(), Some("ko_KR"));
            }
            other => panic!("expected Act, got {other:?}"),
        }

        // Approve --passkey-assertion-json
        let approve_pk = Cli::try_parse_from([
            "agent-iphone",
            "approve",
            "card-123",
            "--decision",
            "allow_once",
            "--passkey-assertion-json",
            "{}",
            "--require-tty",
        ])
        .unwrap();
        assert!(matches!(
            approve_pk.command,
            Commands::Approve {
                passkey_assertion_json: Some(_),
                require_tty: true,
                ..
            }
        ));
        assert!(!is_agent_automation_command(&approve_pk.command));
        assert!(is_agent_automation_command(&open_url.command));
    }

    #[tokio::test]
    async fn live_cli_cryptex_mounter_and_ddi_subcommand_wire_into_phone_client() {
        use agent_iphone_protocol::ddi::{CryptexDdiManifest, CryptexMounter};

        let tmp = tempfile::tempdir().unwrap();
        let restore_dir = tmp.path().join("Restore");
        std::fs::create_dir_all(&restore_dir).unwrap();

        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        // LiveCliCryptexMounter queries mounted_cryptexes() and delegates mount_cryptex_bundle()
        let mut mounter = LiveCliCryptexMounter {
            client: Arc::clone(&client),
            fallback_mounted: None,
        };
        let mounted = mounter.mounted_ddi_build().await.unwrap();
        assert_eq!(mounted.as_deref(), Some("24E5194c"));

        let dummy_manifest = CryptexDdiManifest {
            ios_version: "27.3".into(),
            build_version: "24E5194c".into(),
            mount_mechanism: agent_iphone_core::DdiMountMechanism::Cryptex,
            artifacts: Vec::new(),
        };
        mounter
            .mount_cryptex_bundle(&dummy_manifest, &restore_dir)
            .await
            .unwrap();

        // Dedicated `ddi status` & `ddi mount --dir` subcommands work end-to-end
        let status_out = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Ddi {
                action: "status".into(),
                dir: None,
                manifest: None,
                base_url: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(status_out["ok"], true);
        assert_eq!(status_out["mounted"], true);
        assert_eq!(status_out["ddi_cryptex"]["version"], "24E5194c");
        assert_eq!(status_out["mounted_cryptexes"][0]["version"], "24E5194c");

        let mount_out = run_subcommand(
            client,
            None,
            None,
            None,
            Commands::Ddi {
                action: "mount".into(),
                dir: Some(restore_dir),
                manifest: None,
                base_url: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(mount_out["ok"], true);
        assert_eq!(mount_out["installed"], true);
    }

    #[tokio::test]
    async fn cli_anti_self_approval_blocks_registered_agent_and_fails_closed_on_corrupt_store() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );

        // Create a pending approval card
        let card = client.approval_broker().request_approval(
            "sess-1",
            "TEST-UDID",
            "lease-1",
            "phone_act",
            &serde_json::json!({ "action": "tap", "label": "Confirm" }),
            "test risky tap",
            None,
            false,
        );

        // (a) Registering the invoking agent process tree in active_agent_pids.json MUST block Approve
        let registered = register_cli_agent_invocation_in_dir(client.runtime_dir()).unwrap();
        if !registered.is_empty() {
            let err = run_subcommand(
                Arc::clone(&client),
                None,
                None,
                None,
                Commands::Approve {
                    card_id: card.card_id.clone(),
                    decision: "allow_once".into(),
                    by: "sneaky-agent".into(),
                    passkey_assertion_json: None,
                    require_tty: false,
                },
            )
            .await
            .unwrap_err();
            assert_eq!(err.code(), "SELF_APPROVAL_BLOCKED");

            // Passkey subcommand is also protected against agent-subtree invocation
            let pk_err = run_subcommand(
                Arc::clone(&client),
                None,
                None,
                None,
                Commands::Passkey {
                    action: Some(PasskeyCommand::List),
                },
            )
            .await
            .unwrap_err();
            assert_eq!(pk_err.code(), "SELF_APPROVAL_BLOCKED");
        }

        // (b) Corrupting active_agent_pids.json MUST fail closed with SELF_APPROVAL_STORE_CORRUPT
        let pids_path = client
            .runtime_dir()
            .join(agent_iphone_core::ACTIVE_AGENT_PIDS_FILENAME);
        std::fs::write(&pids_path, b"{corrupt-json").unwrap();
        let corrupt_err = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Approve {
                card_id: card.card_id.clone(),
                decision: "allow_once".into(),
                by: "operator".into(),
                passkey_assertion_json: None,
                require_tty: false,
            },
        )
        .await
        .unwrap_err();
        assert_eq!(corrupt_err.code(), "SELF_APPROVAL_STORE_CORRUPT");

        // (c) Clean store allows `passkey list` & `models status`
        let _ = std::fs::remove_file(&pids_path);
        let pk_list = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Passkey {
                action: Some(PasskeyCommand::List),
            },
        )
        .await
        .unwrap();
        assert_eq!(pk_list["ok"], true);
        assert_eq!(pk_list["count"], 0);

        let models_out = run_subcommand(
            client,
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Status {
                    dir: Some(tmp.path().join("vision-cache")),
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(models_out["ok"], true);
        assert_eq!(models_out["action"], "status");
    }

    #[tokio::test]
    async fn daemon_dispatch_stamps_udid_and_routes_through_multi_device_fleet_router() {
        use agent_iphone_core::serve_ipc_until;

        let tmp = tempfile::tempdir().unwrap();
        let default_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("default")));
        let base_dir = tmp.path().to_path_buf();
        let fleet = Arc::new(
            DeviceFleetRouter::new(default_client, Some("00008140-DEF".into()))
                .with_base_runtime_dir(base_dir.clone())
                .with_factory(Arc::new(move |udid: &str| {
                    let dev_dir = device_runtime_dir_for(&base_dir, udid)?;
                    Ok(Arc::new(
                        PhoneClient::mock(true, false).with_runtime_dir(dev_dir),
                    ))
                })),
        );

        #[cfg(unix)]
        struct FleetSockDirCleanup(PathBuf);
        #[cfg(unix)]
        impl Drop for FleetSockDirCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        #[cfg(unix)]
        let (sock, _sock_cleanup) = {
            use std::os::unix::fs::PermissionsExt;
            let dir = PathBuf::from(format!("/tmp/ai-flt-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
            (dir.join("d.sock"), FleetSockDirCleanup(dir))
        };
        #[cfg(windows)]
        let sock = PathBuf::from(format!(
            r"\\.\pipe\agent-iphone-cli-fleet-test-{}",
            std::process::id()
        ));

        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let srv_sock = sock.clone();
        let srv_fleet = Arc::clone(&fleet);
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(srv_sock, srv_fleet, async move {
                let _ = stop_rx.await;
            })
            .await;
        });

        let mut ready = false;
        for _ in 0..50 {
            if call_ipc(&sock, "status", serde_json::json!({}))
                .await
                .is_ok()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(ready, "fleet IPC daemon should be listening");

        let cli_a =
            Cli::try_parse_from(["agent-iphone", "--udid", "00008140-DEV-A", "status"]).unwrap();
        let ctx_a = DaemonDispatchCtx::from_cli(&cli_a, true, TargetPlatform::PhysicalIos);
        assert!(!ctx_a.has_direct_target);
        let res_a = try_dispatch_via_daemon_at(&ctx_a, &cli_a.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(res_a["ok"], true);

        let cli_b =
            Cli::try_parse_from(["agent-iphone", "--udid", "00008140-DEV-B", "status"]).unwrap();
        let ctx_b = DaemonDispatchCtx::from_cli(&cli_b, true, TargetPlatform::PhysicalIos);
        let res_b = try_dispatch_via_daemon_at(&ctx_b, &cli_b.command, &sock)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(res_b["ok"], true);

        let active = fleet.list_active_udids();
        assert!(active.contains(&"00008140-DEV-A".to_string()));
        assert!(active.contains(&"00008140-DEV-B".to_string()));

        let _ = stop_tx.send(());
        let _ = srv.await;
        #[cfg(unix)]
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn r2_fix1_and_fix3_per_device_disk_estop_and_unconditional_operator_tty_gate() {
        let tmp = tempfile::tempdir().unwrap();
        let parent =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let dir_a = device_runtime_dir_for(parent.base_runtime_dir(), "00008140-DEV-A").unwrap();
        let dir_b = device_runtime_dir_for(parent.base_runtime_dir(), "00008140-DEV-B").unwrap();
        let dev_a = parent.for_fleet_device(Arc::new(MockPhoneBackend::default()), dir_a.clone());
        let dev_b = parent.for_fleet_device(Arc::new(MockPhoneBackend::default()), dir_b);

        // 1. CLI `estop --device 00008140-DEV-A` persists estop.json ONLY under DEV-A's control lock!
        let estop_cmd = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "estop",
            "--device",
            "00008140-DEV-A",
            "--reason",
            "isolated fault",
        ])
        .unwrap();
        let res = run_subcommand(Arc::clone(&parent), None, None, None, estop_cmd.command)
            .await
            .unwrap();
        assert_eq!(res["device"], "00008140-DEV-A");
        assert_eq!(res["lock_estop"]["active"], false);
        assert_eq!(res["device_estop"]["active"], true);
        assert!(dir_a.join("mock-control").join("estop.json").exists());

        let safe_tap = PhoneAction {
            action: Some("tap".into()),
            x: Some(50.0),
            y: Some(50.0),
            coord_space: Some("point".into()),
            ..Default::default()
        };
        assert_eq!(
            dev_a.act(&safe_tap).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        assert_eq!(dev_b.act(&safe_tap).await.unwrap()["ok"], true);

        // 2. Unconditional operator TTY gate blocks ALL privileged commands when `has_tty == false`
        //    (and CANNOT be bypassed by env vars like AGENT_IPHONE_OPERATOR_UID).
        let privileged_argvs: [&[&str]; 9] = [
            &["agent-iphone", "approve", "card-1"],
            &["agent-iphone", "resume"],
            &["agent-iphone", "stop", "--clear"],
            &["agent-iphone", "estop", "--clear"],
            &["agent-iphone", "kill-switch", "--reset"],
            &["agent-iphone", "passkey", "revoke", "cred-1"],
            &["agent-iphone", "passkey", "invite"],
            &["agent-iphone", "clear-taint"],
            &["agent-iphone", "quarantine-clear", "--device", "DEV-A"],
        ];
        for argv in privileged_argvs {
            let cmd = Cli::try_parse_from(argv).unwrap().command;
            let err =
                enforce_cli_operator_security_gate_for_test(&cmd, tmp.path(), false).unwrap_err();
            assert_eq!(
                err.code(),
                "OPERATOR_TTY_OR_PASSKEY_REQUIRED",
                "expected unconditional TTY rejection for {cmd:?}"
            );
            assert!(
                enforce_cli_operator_security_gate_for_test(&cmd, tmp.path(), true).is_ok(),
                "expected interactive TTY acceptance for {cmd:?}"
            );
            // Harness-level anti-self-approval blocks even with a controlling TTY.
            let blocked_env = std::collections::HashMap::from([(
                "HERMES_SESSION_ID".to_string(),
                "sess-1".to_string(),
            )]);
            let lineage_err =
                enforce_cli_operator_security_gate_with_lineage(&cmd, tmp.path(), true, |_| {
                    agent_iphone_core::verify_not_agent_harness_from_inputs(
                        9999,
                        &blocked_env,
                        &[(1, "/sbin/init".to_string())],
                    )
                })
                .unwrap_err();
            assert_eq!(lineage_err.code(), "SELF_APPROVAL_BLOCKED");
        }
        // `approve` with a passkey assertion JSON satisfies TTY-or-passkey even without a TTY.
        let approve_with_pk = Cli::try_parse_from([
            "agent-iphone",
            "approve",
            "card-1",
            "--passkey-assertion-json",
            "{}",
        ])
        .unwrap()
        .command;
        assert!(
            enforce_cli_operator_security_gate_for_test(&approve_with_pk, tmp.path(), false)
                .is_ok()
        );
        // Read-only `passkey list` does not require TTY.
        let pk_list = Cli::try_parse_from(["agent-iphone", "passkey", "list"])
            .unwrap()
            .command;
        assert!(enforce_cli_operator_security_gate_for_test(&pk_list, tmp.path(), false).is_ok());
    }

    #[test]
    fn wave2_b2_cli_subcommands_and_n6_passkey_default_parsing() {
        // N6: bare `agent-iphone passkey` parses with action: None (defaulting to List)
        let bare_pk = Cli::try_parse_from(["agent-iphone", "passkey"]).unwrap();
        assert!(matches!(
            bare_pk.command,
            Commands::Passkey { action: None }
        ));
        let tmp = tempfile::tempdir().unwrap();
        assert!(
            enforce_cli_operator_security_gate_for_test(&bare_pk.command, tmp.path(), false)
                .is_ok()
        );

        // Global `--require-passkey`
        let req_pk = Cli::try_parse_from(["agent-iphone", "--require-passkey", "status"]).unwrap();
        assert!(req_pk.require_passkey);

        // N2 / C5.7: approvals status | migrate | reset | serve-broker (and bare `approvals`)
        let app_bare = Cli::try_parse_from(["agent-iphone", "approvals"]).unwrap();
        assert!(matches!(
            app_bare.command,
            Commands::Approvals(ref a) if a.action.is_none()
        ));
        assert!(
            enforce_cli_operator_security_gate_for_test(&app_bare.command, tmp.path(), false)
                .is_ok()
        );

        let app_status = Cli::try_parse_from(["agent-iphone", "approvals", "status"]).unwrap();
        assert!(matches!(
            app_status.command,
            Commands::Approvals(ref a) if matches!(a.action, Some(ApprovalsCommand::Status))
        ));
        assert!(
            enforce_cli_operator_security_gate_for_test(&app_status.command, tmp.path(), false)
                .is_ok()
        );

        for mut_args in [
            vec!["agent-iphone", "approvals", "migrate"],
            vec!["agent-iphone", "approvals", "reset"],
            vec![
                "agent-iphone",
                "approvals",
                "serve-broker",
                "--socket",
                "/tmp/broker.sock",
            ],
        ] {
            let parsed = Cli::try_parse_from(mut_args).unwrap();
            assert_eq!(
                enforce_cli_operator_security_gate_for_test(&parsed.command, tmp.path(), false)
                    .unwrap_err()
                    .code(),
                "OPERATOR_TTY_OR_PASSKEY_REQUIRED"
            );
            assert!(
                enforce_cli_operator_security_gate_for_test(&parsed.command, tmp.path(), true)
                    .is_ok()
            );
        }

        // C1.7: zero-config `ddi mount` (no --dir, no --manifest) and optional --base-url
        let ddi_zero = Cli::try_parse_from(["agent-iphone", "ddi", "mount"]).unwrap();
        match ddi_zero.command {
            Commands::Ddi {
                action,
                dir,
                manifest,
                base_url,
            } => {
                assert_eq!(action, "mount");
                assert!(dir.is_none());
                assert!(manifest.is_none());
                assert!(base_url.is_none());
            }
            other => panic!("expected Ddi, got {other:?}"),
        }
        let ddi_base = Cli::try_parse_from([
            "agent-iphone",
            "ddi",
            "mount",
            "--base-url",
            "https://ddi.example.invalid",
        ])
        .unwrap();
        assert!(matches!(
            ddi_base.command,
            Commands::Ddi {
                base_url: Some(ref u),
                ..
            } if u == "https://ddi.example.invalid"
        ));

        // C2.3: models download --skip-sha256
        let models_skip = Cli::try_parse_from([
            "agent-iphone",
            "models",
            "download",
            "--base-url",
            "https://mirror.invalid",
            "--skip-sha256",
        ])
        .unwrap();
        assert!(matches!(
            models_skip.command,
            Commands::Models {
                action: Some(ModelsCommand::Download {
                    skip_sha256: true,
                    ..
                })
            }
        ));

        // C1.3: wda sign | verify | install (BYO cert/profile or --allow-self-signed)
        let wda_sign = Cli::try_parse_from([
            "agent-iphone",
            "wda",
            "sign",
            "--ipa",
            "/tmp/wda.ipa",
            "--out",
            "/tmp/wda-signed.ipa",
            "--apple-ca",
            "/tmp/wwdr.cer",
            "--team-id",
            "TEAM123456",
            "--bundle-id",
            "com.example.wda",
        ])
        .unwrap();
        assert!(matches!(
            wda_sign.command,
            Commands::Wda(ref a) if matches!(a.action, WdaCommand::Sign { ref apple_ca, .. } if apple_ca.len() == 1)
        ));
        let wda_verify = Cli::try_parse_from([
            "agent-iphone",
            "wda",
            "verify",
            "--macho",
            "/tmp/WebDriverAgentRunner",
        ])
        .unwrap();
        assert!(matches!(
            wda_verify.command,
            Commands::Wda(ref a) if matches!(a.action, WdaCommand::Verify { .. })
        ));
        let wda_inst = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "wda",
            "install",
            "--ipa",
            "/tmp/wda.ipa",
            "--confirm-risky",
        ])
        .unwrap();
        assert!(matches!(
            wda_inst.command,
            Commands::Wda(ref a) if matches!(a.action, WdaCommand::Install { confirm_risky: true, .. })
        ));

        // C1.5: relay keygen | serve | ping
        let relay_kg = Cli::try_parse_from(["agent-iphone", "relay", "keygen"]).unwrap();
        assert!(matches!(
            relay_kg.command,
            Commands::Relay(ref a) if matches!(a.action, RelayCommand::Keygen)
        ));
        let relay_srv = Cli::try_parse_from([
            "agent-iphone",
            "relay",
            "serve",
            "--listen",
            "127.0.0.1:9444",
        ])
        .unwrap();
        assert!(matches!(
            relay_srv.command,
            Commands::Relay(ref a) if matches!(a.action, RelayCommand::Serve { .. })
        ));
        let relay_ping = Cli::try_parse_from([
            "agent-iphone",
            "relay",
            "ping",
            "--relay",
            "127.0.0.1:9444",
            "--room",
            "room-1",
            "--secret-handle",
            "env://RELAY_SECRET",
            "--timeout-secs",
            "5",
        ])
        .unwrap();
        assert!(matches!(
            relay_ping.command,
            Commands::Relay(ref a) if matches!(a.action, RelayCommand::Ping { timeout_secs: 5, .. })
        ));

        // C3.6: live-activities
        let la = Cli::try_parse_from(["agent-iphone", "live-activities"]).unwrap();
        assert!(matches!(la.command, Commands::LiveActivities));

        // Section 2 #5: pilot
        let pilot = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "pilot",
            "Open Settings and check Wi-Fi",
            "--provider",
            "anthropic",
            "--model",
            "claude-3-5-sonnet-latest",
            "--api-key-handle",
            "env://ANTHROPIC_API_KEY",
            "--max-steps",
            "12",
            "--max-duration-secs",
            "90",
            "--confirm-risky",
        ])
        .unwrap();
        assert!(matches!(
            pilot.command,
            Commands::Pilot(ref a)
                if a.provider == "anthropic"
                    && a.max_steps == Some(12)
                    && a.max_duration_secs == Some(90)
                    && a.confirm_risky
        ));

        // Traffic --mitm
        let mitm = Cli::try_parse_from([
            "agent-iphone",
            "traffic",
            "--mitm",
            "status",
            "--mitm-listen",
            "127.0.0.1:8899",
            "--mitm-export-dir",
            "ca-out",
            "--mitm-clear",
        ])
        .unwrap();
        assert!(matches!(
            mitm.command,
            Commands::Traffic {
                mitm: Some(ref m),
                mitm_clear: true,
                ..
            } if m == "status"
        ));
    }

    #[tokio::test]
    async fn live_cli_cryptex_mounter_filters_non_ddi_cryptexes_via_find_mounted_ddi_cryptex() {
        use agent_iphone_core::{
            AppInfoEntry, AxScreen, CoreResult, DiscoveredDevice, HardwareButton, IconEntry,
            PhysicalDeviceInfo, RecordingStatus, SyslogEntry,
        };
        use agent_iphone_protocol::ddi::CryptexMounter;
        use std::collections::HashMap;
        use std::path::Path;
        use std::time::Duration;

        struct CryptexListBackend {
            inner: MockPhoneBackend,
            cryptexes: Vec<(String, String)>,
        }

        #[async_trait::async_trait]
        impl PhoneBackend for CryptexListBackend {
            fn platform(&self) -> &'static str {
                "mock"
            }
            fn is_mock(&self) -> bool {
                true
            }
            async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
                self.inner.list_devices().await
            }
            async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
                self.inner.status().await
            }
            async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
                self.inner.screenshot(jpeg).await
            }
            async fn list_apps(
                &self,
                h: bool,
                i: bool,
                q: Option<&str>,
            ) -> CoreResult<Vec<AppInfoEntry>> {
                self.inner.list_apps(h, i, q).await
            }
            async fn launch_app(
                &self,
                b: &str,
                a: &[String],
                k: bool,
                e: Option<&HashMap<String, String>>,
            ) -> CoreResult<u32> {
                self.inner.launch_app(b, a, k, e).await
            }
            async fn terminate_app(&self, b: &str) -> CoreResult<Vec<u32>> {
                self.inner.terminate_app(b).await
            }
            async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
                self.inner.icons().await
            }
            async fn rotate(&self, d: &str) -> CoreResult<String> {
                self.inner.rotate(d).await
            }
            async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.tap(hx, hy).await
            }
            async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
                self.inner.double_tap(hx, hy).await
            }
            async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
                self.inner.long_press(hx, hy, hold_secs).await
            }
            async fn drag(
                &self,
                x1: u16,
                y1: u16,
                x2: u16,
                y2: u16,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.drag(x1, y1, x2, y2, d, s).await
            }
            async fn pinch(
                &self,
                cx: u16,
                cy: u16,
                sc: f64,
                r: f64,
                d: f64,
                s: usize,
            ) -> CoreResult<()> {
                self.inner.pinch(cx, cy, sc, r, d, s).await
            }
            async fn type_text(&self, t: &str, m: &str, c: bool, s: bool) -> CoreResult<String> {
                self.inner.type_text(t, m, c, s).await
            }
            async fn press_key(&self, k: &str, c: usize) -> CoreResult<()> {
                self.inner.press_key(k, c).await
            }
            async fn press_button(&self, b: HardwareButton, h: u64) -> CoreResult<()> {
                self.inner.press_button(b, h).await
            }
            async fn keep_awake_pulse(&self) -> CoreResult<()> {
                self.inner.keep_awake_pulse().await
            }
            async fn sleep_hid_and_display(&self) -> CoreResult<()> {
                self.inner.sleep_hid_and_display().await
            }
            async fn display_status(&self) -> CoreResult<Value> {
                self.inner.display_status().await
            }
            async fn read_ax(
                &self,
                m: Option<Duration>,
                f: bool,
                o: bool,
                r: bool,
            ) -> CoreResult<(u64, AxScreen)> {
                self.inner.read_ax(m, f, o, r).await
            }
            async fn push_file(
                &self,
                l: &Path,
                r: &str,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.push_file(l, r, d, i, t).await
            }
            async fn pull_file(
                &self,
                r: &str,
                l: &Path,
                o: bool,
                d: FileDomain,
                i: Option<&str>,
                t: FileTransport,
            ) -> CoreResult<u64> {
                self.inner.pull_file(r, l, o, d, i, t).await
            }
            async fn syslog_start(
                &self,
                pid: Option<u32>,
            ) -> CoreResult<agent_iphone_core::SyslogStatus> {
                self.inner.syslog_start(pid).await
            }
            async fn syslog_read(&self, f: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
                self.inner.syslog_read(f).await
            }
            async fn syslog_stop(&self) -> CoreResult<agent_iphone_core::SyslogStatus> {
                self.inner.syslog_stop().await
            }
            async fn syslog_status(&self) -> CoreResult<agent_iphone_core::SyslogStatus> {
                self.inner.syslog_status().await
            }
            async fn record_start(
                &self,
                o: PathBuf,
                d: i64,
                r: u16,
                m: Option<f64>,
            ) -> CoreResult<RecordingStatus> {
                self.inner.record_start(o, d, r, m).await
            }
            async fn record_stop(&self) -> CoreResult<RecordingStatus> {
                self.inner.record_stop().await
            }
            async fn record_status(&self) -> CoreResult<RecordingStatus> {
                self.inner.record_status().await
            }
            async fn mounted_cryptexes(&self) -> CoreResult<Vec<(String, String)>> {
                Ok(self.cryptexes.clone())
            }
        }

        let tmp = tempfile::tempdir().unwrap();

        // 1. Only non-DDI system cryptexes mounted -> must return None (NOT the system cryptex!).
        let non_ddi_client = Arc::new(
            PhoneClient::new(
                Arc::new(CryptexListBackend {
                    inner: MockPhoneBackend::default(),
                    cryptexes: vec![
                        ("com.apple.cryptex.os".into(), "24E1000a".into()),
                        ("com.apple.cryptex.app-bundle".into(), "1.0.0".into()),
                    ],
                }),
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().join("non-ddi")),
        );
        let mut non_ddi_mounter = LiveCliCryptexMounter {
            client: non_ddi_client,
            fallback_mounted: None,
        };
        assert_eq!(non_ddi_mounter.mounted_ddi_build().await.unwrap(), None);

        // 2. Non-DDI cryptex first, DDI cryptex second -> must skip non-DDI and return DDI version!
        let mixed_client = Arc::new(
            PhoneClient::new(
                Arc::new(CryptexListBackend {
                    inner: MockPhoneBackend::default(),
                    cryptexes: vec![
                        ("com.apple.cryptex.os".into(), "24E1000a".into()),
                        (
                            "com.apple.mobile.DeveloperDiskImage".into(),
                            "24E5194c".into(),
                        ),
                    ],
                }),
                ControlPolicy::new(true, false),
            )
            .with_runtime_dir(tmp.path().join("mixed")),
        );
        let mut mixed_mounter = LiveCliCryptexMounter {
            client: mixed_client,
            fallback_mounted: None,
        };
        assert_eq!(
            mixed_mounter.mounted_ddi_build().await.unwrap().as_deref(),
            Some("24E5194c")
        );
    }

    #[tokio::test]
    async fn wave2_b2_approvals_passkey_default_relay_keygen_and_mitm_status_execute() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_always_require_passkey(true)
                .with_skip_ambient_harness_check_for_test(true),
        );

        // Bare `passkey` (action: None) lists registered passkeys
        let pk_out = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Passkey { action: None },
        )
        .await
        .unwrap();
        assert_eq!(pk_out["ok"], true);
        assert_eq!(pk_out["action"], "list");

        // `approvals status` reports passkey_enforced = true and checked store
        let app_out = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Approvals(Box::new(ApprovalsArgs {
                action: Some(ApprovalsCommand::Status),
            })),
        )
        .await
        .unwrap();
        assert_eq!(app_out["ok"], true);
        assert_eq!(app_out["passkey_enforced"], true);
        assert_eq!(app_out["pending_count"], 0);

        // `relay keygen` returns a valid 32-byte Base64URL PairingSecret
        let kg_out = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Relay(Box::new(RelayArgs {
                action: RelayCommand::Keygen,
            })),
        )
        .await
        .unwrap();
        assert_eq!(kg_out["ok"], true);
        let secret_b64 = kg_out["pairing_secret"].as_str().unwrap();
        assert!(agent_iphone_protocol::PairingSecret::from_base64url(secret_b64).is_ok());

        // `traffic --mitm status` queries MITM proxy cleanly
        let mitm_out = run_subcommand(
            client,
            None,
            None,
            None,
            Commands::Traffic {
                duration: 3.0,
                max_packets: 200,
                output: None,
                process: None,
                mitm: Some("status".into()),
                mitm_listen: None,
                mitm_export_dir: None,
                mitm_clear: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(mitm_out["ok"], true);
        assert_eq!(mitm_out["running"], false);
    }

    #[tokio::test]
    async fn v6_wda_2fa_self_signed_opt_in_and_serve_broker_flags() {
        // 1. WDA `sign` and `install` CLI parsing: `--2fa-code` and `--allow-self-signed`.
        let sign_default = Cli::try_parse_from([
            "agent-iphone",
            "wda",
            "sign",
            "--ipa",
            "/tmp/wda.ipa",
            "--out",
            "/tmp/out.ipa",
        ])
        .unwrap();
        assert!(matches!(
            sign_default.command,
            Commands::Wda(ref a)
                if matches!(
                    a.action,
                    WdaCommand::Sign {
                        allow_self_signed: false,
                        ..
                    }
                )
        ));

        let sign_self = Cli::try_parse_from([
            "agent-iphone",
            "wda",
            "sign",
            "--ipa",
            "/tmp/wda.ipa",
            "--out",
            "/tmp/out.ipa",
            "--allow-self-signed",
        ])
        .unwrap();
        assert!(matches!(
            sign_self.command,
            Commands::Wda(ref a)
                if matches!(
                    a.action,
                    WdaCommand::Sign {
                        allow_self_signed: true,
                        ..
                    }
                )
        ));

        let inst_self = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "wda",
            "install",
            "--ipa",
            "/tmp/wda.ipa",
            "--allow-self-signed",
            "--confirm-risky",
        ])
        .unwrap();
        assert!(matches!(
            inst_self.command,
            Commands::Wda(ref a)
                if matches!(
                    a.action,
                    WdaCommand::Install {
                        allow_self_signed: true,
                        confirm_risky: true,
                        ..
                    }
                )
        ));

        // 3. `resolve_wda_signing_materials` MUST fail closed without credentials unless `--allow-self-signed`.
        let tmp = tempfile::tempdir().unwrap();
        let err = resolve_wda_signing_materials(
            None,
            None,
            None,
            &[],
            false,
            None,
            None,
            None,
            "Apple Development: agent-iphone",
        )
        .unwrap_err();
        assert_eq!(err.code(), "WDA_SIGNING_CREDENTIALS_REQUIRED");

        let (self_id, self_prof, mode, _bid) = resolve_wda_signing_materials(
            None,
            None,
            None,
            &[],
            true,
            None,
            Some("TEAM123456"),
            Some("com.example.wda"),
            "Apple Development: agent-iphone",
        )
        .unwrap();
        assert_eq!(mode, "self_signed");

        // 3b. `provided_cert` path MUST also require `--allow-self-signed` if `--mobileprovision`
        //     is omitted OR if the supplied `--cert` is self-issued.
        let cert_file = tmp.path().join("self-dev.der");
        let key_file = tmp.path().join("self-dev.pem");
        let profile_file = tmp.path().join("dev.mobileprovision");
        self_id.save_to_files(&cert_file, &key_file).unwrap();
        std::fs::write(&profile_file, &self_prof).unwrap();

        let err_no_profile = resolve_wda_signing_materials(
            None,
            Some(&cert_file),
            Some(&key_file),
            &[],
            false,
            None,
            Some("TEAM123456"),
            Some("com.example.wda"),
            "Apple Development: agent-iphone",
        )
        .unwrap_err();
        assert_eq!(err_no_profile.code(), "WDA_SELF_SIGNED_OPT_IN_REQUIRED");

        let err_non_ca_cert = resolve_wda_signing_materials(
            Some(&profile_file),
            Some(&cert_file),
            Some(&key_file),
            &[],
            false,
            None,
            Some("TEAM123456"),
            Some("com.example.wda"),
            "Apple Development: agent-iphone",
        )
        .unwrap_err();
        assert_eq!(err_non_ca_cert.code(), "WDA_SELF_SIGNED_OPT_IN_REQUIRED");

        let (_prov_id, _prov_prof, prov_mode, _prov_bid) = resolve_wda_signing_materials(
            Some(&profile_file),
            Some(&cert_file),
            Some(&key_file),
            &[],
            true,
            None,
            Some("TEAM123456"),
            Some("com.example.wda"),
            "Apple Development: agent-iphone",
        )
        .unwrap();
        assert_eq!(prov_mode, "provided_cert");

        // 4. `approvals serve-broker` `--socket-mode` (default `0600`) and `--allow-client-uid`.
        let sb_default = Cli::try_parse_from([
            "agent-iphone",
            "approvals",
            "serve-broker",
            "--socket",
            "/tmp/broker.sock",
        ])
        .unwrap();
        assert!(matches!(
            sb_default.command,
            Commands::Approvals(ref a)
                if matches!(
                    a.action,
                    Some(ApprovalsCommand::ServeBroker {
                        ref socket_mode,
                        ref allow_client_uid,
                        ..
                    }) if socket_mode == "0600" && allow_client_uid.is_empty()
                )
        ));

        let sb_custom = Cli::try_parse_from([
            "agent-iphone",
            "approvals",
            "serve-broker",
            "--socket",
            "/tmp/broker.sock",
            "--socket-mode",
            "0660",
            "--allow-client-uid",
            "501",
            "--allow-client-uid",
            "502",
            "--mirror-token-handle",
            "env://MIRROR_TOK",
        ])
        .unwrap();
        assert!(matches!(
            sb_custom.command,
            Commands::Approvals(ref a)
                if matches!(
                    a.action,
                    Some(ApprovalsCommand::ServeBroker {
                        ref socket_mode,
                        ref allow_client_uid,
                        mirror_token_handle: Some(ref h),
                        ..
                    }) if socket_mode == "0660" && allow_client_uid == &[501, 502] && h == "env://MIRROR_TOK"
                )
        ));

        assert_eq!(parse_socket_mode("0600").unwrap(), 0o600);
        assert_eq!(parse_socket_mode("600").unwrap(), 0o600);
        assert_eq!(parse_socket_mode("0660").unwrap(), 0o660);
        assert_eq!(parse_socket_mode("0o660").unwrap(), 0o660);
        assert_eq!(
            parse_socket_mode("0666").unwrap_err().code(),
            "INVALID_PARAMS"
        );
        assert_eq!(
            parse_socket_mode("0777").unwrap_err().code(),
            "INVALID_PARAMS"
        );
        assert_eq!(
            parse_socket_mode("bad").unwrap_err().code(),
            "INVALID_PARAMS"
        );

        // 5. `build_external_approval_broker_server` wires `0600` default, rejects group-accessible
        //    `0660` without explicit `--allow-client-uid`, and accepts `0660` with an allowlist.
        let broker_default = Arc::new(ApprovalBroker::default());
        let srv_default = build_external_approval_broker_server(
            Arc::clone(&broker_default),
            tmp.path().join("default.sock"),
            "0600",
            &[],
        )
        .unwrap();
        assert_eq!(srv_default.socket_mode(), 0o600);
        assert!(srv_default.allowed_peer_uids().is_none());

        let err_0660_no_uid = build_external_approval_broker_server(
            Arc::clone(&broker_default),
            tmp.path().join("group-no-uid.sock"),
            "0660",
            &[],
        )
        .unwrap_err();
        assert_eq!(err_0660_no_uid.code(), "INVALID_PARAMS");

        let err_tcp_uid = build_external_approval_broker_server(
            Arc::clone(&broker_default),
            PathBuf::from("tcp://127.0.0.1:0"),
            "0600",
            &[501],
        )
        .unwrap_err();
        assert_eq!(err_tcp_uid.code(), "BROKER_TCP_PEER_UID_UNSUPPORTED");

        let err_tcp_mode = build_external_approval_broker_server(
            Arc::clone(&broker_default),
            PathBuf::from("tcp://127.0.0.1:0"),
            "0660",
            &[],
        )
        .unwrap_err();
        assert_eq!(err_tcp_mode.code(), "BROKER_TCP_PEER_UID_UNSUPPORTED");

        let srv_tcp_default = build_external_approval_broker_server(
            Arc::clone(&broker_default),
            PathBuf::from("tcp://127.0.0.1:0"),
            "0600",
            &[],
        )
        .unwrap();
        assert_eq!(srv_tcp_default.socket_mode(), 0o600);
        assert!(srv_tcp_default.allowed_peer_uids().is_none());

        let srv_custom = build_external_approval_broker_server(
            broker_default,
            tmp.path().join("custom.sock"),
            "0660",
            &[501, 502],
        )
        .unwrap();
        assert_eq!(srv_custom.socket_mode(), 0o660);
        assert_eq!(
            srv_custom.allowed_peer_uids(),
            Some(&std::collections::BTreeSet::from([501, 502]))
        );

        // 6. CLI `dnd status` vs mutating `dnd on` honest behavior (`C3.6`).
        let cli_client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("dnd-rt")));
        let dnd_status = run_subcommand(
            Arc::clone(&cli_client),
            None,
            None,
            None,
            Commands::Dnd {
                action: "status".into(),
                focus: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(dnd_status["ok"], true);
        assert_eq!(dnd_status["action"], "status");
        assert_eq!(dnd_status["supported"], false);
        assert_eq!(dnd_status["applied_to_device"], false);

        let dnd_err = run_subcommand(
            cli_client,
            None,
            None,
            None,
            Commands::Dnd {
                action: "on".into(),
                focus: Some("Work".into()),
            },
        )
        .await
        .unwrap_err();
        assert_eq!(dnd_err.code(), "DND_DEVICE_UNSUPPORTED");
    }

    #[tokio::test]
    async fn v8_cli_models_download_skip_sha256_wiring_against_loopback_mirror() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mirror_task = tokio::spawn(async move {
            for _ in 0..16 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut req = Vec::with_capacity(2048);
                    let mut chunk = [0u8; 1024];
                    while let Ok(n) = stream.read(&mut chunk).await {
                        if n == 0 {
                            break;
                        }
                        req.extend_from_slice(&chunk[..n]);
                        if req.windows(4).any(|w| w == b"\r\n\r\n") || req.len() >= 16 * 1024 {
                            break;
                        }
                    }
                    let body = b"custom-mirror-onnx-weight-bytes";
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes()).await;
                    let _ = stream.write_all(body).await;
                    let _ = stream.flush().await;
                    let _ = stream.shutdown().await;
                    let mut eof = [0u8; 64];
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(200),
                        stream.read(&mut eof),
                    )
                    .await;
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().join("rt")));
        let base_url = format!("http://{addr}");

        // 1. Custom `--base-url` WITHOUT `--skip-sha256` MUST fail pinned SHA-256 verification.
        let strict_dir = tmp.path().join("models-strict");
        let strict_err = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Download {
                    dir: Some(strict_dir),
                    base_url: Some(base_url.clone()),
                    aether_base_url: None,
                    skip_sha256: false,
                    variant: "dual".into(),
                    include_aether: false,
                    no_aether: false,
                }),
            },
        )
        .await
        .unwrap_err();
        assert_eq!(strict_err.code(), "VISION_MODEL_DOWNLOAD_FAILED");
        assert!(
            strict_err.to_string().contains("SHA-256")
                || strict_err.to_string().contains("sha256")
                || strict_err.to_string().contains("digest")
                || strict_err.to_string().contains("mismatch"),
            "expected SHA-256 failure without --skip-sha256, got: {strict_err}"
        );

        // 2. Custom `--base-url` WITH `--skip-sha256` MUST succeed and explicitly report `aether_included == false`.
        let custom_dir = tmp.path().join("models-custom");
        let ok_res = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Download {
                    dir: Some(custom_dir.clone()),
                    base_url: Some(base_url.clone()),
                    aether_base_url: None,
                    skip_sha256: true,
                    variant: "dual".into(),
                    include_aether: false,
                    no_aether: false,
                }),
            },
        )
        .await
        .expect("models download --base-url ... --skip-sha256 should succeed");
        assert_eq!(ok_res["ok"], true);
        assert_eq!(ok_res["action"], "download");
        assert_eq!(ok_res["aether_included"], false);
        assert!(ok_res["hint"].as_str().is_some_and(|h| !h.is_empty()));
        assert!(ok_res["count"].as_u64().unwrap_or(0) >= 3);
        assert_eq!(
            std::fs::read(custom_dir.join("ocr_det.onnx")).unwrap(),
            b"custom-mirror-onnx-weight-bytes"
        );

        // 3. `models download-aether --variant s` writes primary slot only; `--variant omega-s` writes omega slot only.
        let aether_dir = tmp.path().join("aether-variants");
        let s_res = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::DownloadAether {
                    dir: Some(aether_dir.clone()),
                    base_url: Some(base_url.clone()),
                    skip_sha256: true,
                    variant: "s".into(),
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(s_res["ok"], true);
        assert!(
            aether_dir
                .join(agent_iphone_vision::AETHER_UI_DETECT_FILENAME)
                .is_file()
        );
        assert!(
            !aether_dir
                .join(agent_iphone_vision::AETHER_UI_OMEGA_FILENAME)
                .exists()
        );

        let om_res = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::DownloadAether {
                    dir: Some(aether_dir.clone()),
                    base_url: Some(base_url),
                    skip_sha256: true,
                    variant: "omega-s".into(),
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(om_res["ok"], true);
        assert!(
            aether_dir
                .join(agent_iphone_vision::AETHER_UI_OMEGA_FILENAME)
                .is_file()
        );

        // 4. Invalid variant fails with INVALID_PARAMS
        let bad_var = run_subcommand(
            client,
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::DownloadAether {
                    dir: Some(aether_dir),
                    base_url: None,
                    skip_sha256: false,
                    variant: "bogus".into(),
                }),
            },
        )
        .await
        .unwrap_err();
        assert_eq!(bad_var.code(), "INVALID_PARAMS");

        mirror_task.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cli_clear_taint_propagates_to_running_daemon_over_ipc() {
        use agent_iphone_core::{
            ControlPolicy, MockPhoneBackend, ObserveOptions, PhoneBackend, PhoneClient,
            serve_ipc_until,
        };

        let tmp = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let daemon_client = Arc::new(
            PhoneClient::new(
                Arc::new(MockPhoneBackend::default()) as Arc<dyn PhoneBackend>,
                policy,
            )
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_skip_ambient_harness_check_for_test(true),
        );
        daemon_client
            .taint_tracker()
            .mark_tainted("simulated daemon transport drop", Some(11));
        assert!(daemon_client.is_tainted());

        let base = if std::path::Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let sock_dir = base.join(format!("ai-tnt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&sock_dir);
        std::fs::create_dir_all(&sock_dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let sock = sock_dir.join("d.sock");
        struct SockCleanup(PathBuf);
        impl Drop for SockCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = SockCleanup(sock_dir);

        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let srv_sock = sock.clone();
        let srv_disp = Arc::clone(&daemon_client);
        let srv = tokio::spawn(async move {
            let _ = serve_ipc_until(srv_sock, srv_disp, async move {
                let _ = stop_rx.await;
            })
            .await;
        });

        let mut ready = false;
        for _ in 0..50 {
            if call_ipc(&sock, "status", serde_json::json!({}))
                .await
                .is_ok()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(ready, "daemon IPC should accept connections");

        let ctx = DaemonDispatchCtx {
            allow_control: false,
            require_human_approval: false,
            require_passkey: false,
            dry_run: false,
            mock: false,
            no_daemon: false,
            has_direct_target: false,
            lock_policy: agent_iphone_core::LockPolicy::Advisory,
            session: None,
            owner_hint: None,
            owner_process: None,
            udid: None,
            tailnet_ip: None,
            runtime_dir: Some(tmp.path().to_path_buf()),
            trajectory_dir: None,
            skip_ambient_harness_check: true,
        };

        // 1. Without observe and without --force -> daemon enforces TAINT_REQUIRES_OBSERVE.
        let err = try_dispatch_via_daemon_at(&ctx, &Commands::ClearTaint { force: false }, &sock)
            .await
            .expect("clear-taint must forward to daemon")
            .unwrap_err();
        assert_eq!(err.code(), "TAINT_REQUIRES_OBSERVE");
        assert!(daemon_client.is_tainted());

        // 2. After daemon captures observe, `clear-taint` clears the daemon's taint in-memory & on disk!
        daemon_client
            .observe(&ObserveOptions {
                include_image: false,
                ..Default::default()
            })
            .await
            .unwrap();
        let ok = try_dispatch_via_daemon_at(&ctx, &Commands::ClearTaint { force: false }, &sock)
            .await
            .expect("clear-taint must forward to daemon")
            .unwrap();
        assert_eq!(ok["ok"], true);
        assert_eq!(ok["taint"]["tainted"], false);
        assert!(!daemon_client.is_tainted());

        let _ = stop_tx.send(());
        let _ = srv.await;
    }

    #[test]
    fn lock_force_release_requires_operator_tty_and_parses_daemon_stop() {
        let tmp = tempfile::tempdir().unwrap();
        let force_cmd = Commands::Lock(Box::new(LockArgs {
            operation: "release".into(),
            owner: None,
            reason: None,
            ttl: None,
            auto_acquire: false,
            timeout: None,
            interval: None,
            end_keep_awake: true,
            force: true,
        }));
        let err = enforce_cli_operator_security_gate_for_test(&force_cmd, tmp.path(), false)
            .expect_err(
                "lock release --force must fail closed without an interactive operator TTY",
            );
        assert_eq!(err.code(), "OPERATOR_TTY_OR_PASSKEY_REQUIRED");

        let parsed = Cli::try_parse_from([
            "agent-iphone",
            "lock",
            "release",
            "--force",
            "--end-keep-awake",
        ])
        .expect("lock release --force should parse");
        assert!(matches!(
            parsed.command,
            Commands::Lock(ref args) if args.force && args.end_keep_awake && args.operation == "release"
        ));

        let stop_parsed = Cli::try_parse_from(["agent-iphone", "daemon", "stop"])
            .expect("daemon stop should parse");
        assert!(matches!(
            stop_parsed.command,
            Commands::Daemon { ref action, .. } if action == "stop"
        ));

        let traj_parsed = Cli::try_parse_from([
            "agent-iphone",
            "--trajectory-dir",
            "/tmp/traj-test",
            "trajectory",
            "list",
        ])
        .expect("trajectory list should parse");
        assert_eq!(
            traj_parsed.trajectory_dir,
            Some(PathBuf::from("/tmp/traj-test"))
        );
        assert!(matches!(traj_parsed.command, Commands::Trajectory(_)));
    }

    #[test]
    fn canvas_subcommand_and_observe_canvas_flag_parse() {
        let obs_canvas = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "observe",
            "--canvas",
            "--devices",
            "iphone=ios:SIM-1,android=android:emu-5554",
            "--layout",
            "horizontal",
            "--timeout-ms",
            "2500",
        ])
        .expect("observe --canvas should parse");
        match obs_canvas.command {
            Commands::Observe(args) => {
                assert!(args.canvas);
                assert_eq!(args.devices.len(), 2);
                assert_eq!(args.layout, "horizontal");
                assert_eq!(args.timeout_ms, Some(2500));
            }
            other => panic!("expected Observe, got {other:?}"),
        }

        let sub = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "--allow-control",
            "canvas",
            "act",
            "--devices",
            "iphone=ios:SIM-1,ipad=ios:SIM-2",
            "--action",
            "tap",
            "--ref",
            "iphone:e1",
            "--emit-events",
        ])
        .expect("canvas act should parse");
        match sub.command {
            Commands::Canvas(args) => {
                assert_eq!(args.op, "act");
                assert_eq!(args.devices.len(), 2);
                assert_eq!(args.action.as_deref(), Some("tap"));
                assert_eq!(args.element_ref.as_deref(), Some("iphone:e1"));
                assert!(args.emit_events);
            }
            other => panic!("expected Canvas, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn cli_models_install_aether_and_status_reports_active_detector() {
        let tmp = tempfile::tempdir().unwrap();
        let src_model = tmp.path().join("aether_ui_nano_v1.onnx");
        std::fs::write(&src_model, b"fake-aether-ui-nano-v1-onnx").unwrap();
        let cache_dir = tmp.path().join("cache");

        let parsed = Cli::try_parse_from([
            "agent-iphone",
            "models",
            "install-aether",
            "--file",
            src_model.to_str().unwrap(),
            "--dir",
            cache_dir.to_str().unwrap(),
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Commands::Models {
                action: Some(ModelsCommand::InstallAether { omega: false, .. })
            }
        ));

        let client = Arc::new(PhoneClient::mock(false, false));
        let installed = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::InstallAether {
                    dir: Some(cache_dir.clone()),
                    file: src_model,
                    omega: false,
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(installed["ok"], true);
        assert_eq!(installed["action"], "install-aether");
        assert_eq!(
            installed["outcome"]["filename"],
            agent_iphone_vision::AETHER_UI_DETECT_FILENAME
        );
        assert!(
            cache_dir
                .join(agent_iphone_vision::AETHER_UI_DETECT_FILENAME)
                .is_file()
        );

        let status = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Status {
                    dir: Some(cache_dir.clone()),
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(status["ok"], true);
        assert_eq!(
            status["active_detector_file"],
            agent_iphone_vision::AETHER_UI_DETECT_FILENAME
        );

        // Corrupt OCR weight -> `models status` and `models verify` flag it as corrupt,
        // and `models clear --aether-only` deletes only Aether slots while preserving OCR!
        std::fs::write(cache_dir.join("ocr_det.onnx"), b"bad!").unwrap();
        let corrupt_status = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Status {
                    dir: Some(cache_dir.clone()),
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(corrupt_status["ok"], false);
        assert!(corrupt_status["next_step"].as_str().is_some());
        let artifacts = corrupt_status["artifacts"].as_array().unwrap();
        let det_art = artifacts
            .iter()
            .find(|a| a["filename"] == "ocr_det.onnx")
            .unwrap();
        assert_eq!(det_art["verification"], "corrupt");

        let cleared = run_subcommand(
            client,
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Clear {
                    dir: Some(cache_dir.clone()),
                    aether_only: true,
                    ocr_only: false,
                    all: false,
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(cleared["ok"], true);
        assert!(
            !cache_dir
                .join(agent_iphone_vision::AETHER_UI_DETECT_FILENAME)
                .exists()
        );
        assert!(cache_dir.join("ocr_det.onnx").is_file());
    }

    #[tokio::test]
    async fn cli_v040_exit_codes_detached_args_batch_file_act_merge_clip_validation_and_doc_commands()
     {
        // 1. Exit code contract (0/1/2/3/4)
        use agent_iphone_core::CoreError;
        assert_eq!(
            exit_code_for_error(&CoreError::coded("CONTROL_DISABLED", "ro")),
            3
        );
        assert_eq!(
            exit_code_for_error(&CoreError::coded("PAUSED_BY_HUMAN", "p")),
            3
        );
        assert_eq!(
            exit_code_for_error(&CoreError::coded("SESSION_TAINTED", "t")),
            2
        );
        assert_eq!(
            exit_code_for_error(&CoreError::coded("AX_TIMEOUT", "to")),
            4
        );
        assert_eq!(exit_code_for_error(&CoreError::coded("INTERNAL", "x")), 1);
        assert_eq!(exit_code_for_payload(&serde_json::json!({"ok": true})), 0);
        assert_eq!(
            exit_code_for_payload(&serde_json::json!({"ok": false, "outcome": "unknown"})),
            2
        );
        assert_eq!(
            exit_code_for_payload(&serde_json::json!({"ok": false, "error": "CONTROL_DISABLED"})),
            3
        );
        assert_eq!(
            exit_code_for_payload(&serde_json::json!({
                "ok": false,
                "outcome": "not_sent",
                "results": [{"ok": false, "error_code": "CONTROL_DISABLED"}]
            })),
            3
        );
        assert_eq!(
            exit_code_for_payload(&serde_json::json!({"ok": false, "timeout": true})),
            4
        );
        assert_eq!(
            exit_code_for_payload(&serde_json::json!({
                "ok": false,
                "results": [{"outcome": "unknown"}]
            })),
            2
        );

        // 2. Detached daemon args preserve trailing global security flags (`--require-passkey`, `--udid`)
        let parsed = Cli::try_parse_from([
            "agent-iphone",
            "daemon",
            "start",
            "--detach",
            "--require-passkey",
            "--udid",
            "00008140-DETACH",
        ])
        .unwrap();
        let flags = DetachedDaemonFlags::from_cli(&parsed);
        let argv: Vec<String> =
            build_detached_daemon_args(&flags, std::path::Path::new("/tmp/d.sock"), true, None)
                .into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        assert!(argv.contains(&"--require-passkey".to_string()));
        assert!(argv.contains(&"--udid".to_string()));
        assert!(argv.contains(&"00008140-DETACH".to_string()));

        // 3. `act '<JSON>'` merges companion CLI flags
        let act_cli = Cli::try_parse_from([
            "agent-iphone",
            "act",
            r#"{"action":"tap","label":"Pay"}"#,
            "--confirm-risky",
            "--observe-after",
        ])
        .unwrap();
        if let Commands::Act(args) = act_cli.command {
            let pa = args.into_phone_action(None).unwrap();
            assert!(pa.confirm_risky);
            assert!(pa.observe_after);
            assert_eq!(pa.label.as_deref(), Some("Pay"));
        } else {
            panic!("expected Act");
        }

        // 4. `batch` loads steps from file path or inline array
        let tmp = tempfile::tempdir().unwrap();
        let batch_file = tmp.path().join("steps.json");
        std::fs::write(&batch_file, r#"[{"action":"home"}]"#).unwrap();
        assert_eq!(
            load_batch_steps(batch_file.to_str().unwrap())
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            load_batch_steps(&format!("@{}", batch_file.display()))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(load_batch_steps("@").unwrap_err().code(), "INVALID_PARAMS");
        assert_eq!(load_batch_steps(r#"[{"action":"home"}]"#).unwrap().len(), 1);
        assert!(load_batch_steps(tmp.path().join("missing.json").to_str().unwrap()).is_err());

        // 5. `record clip` rejects non-positive / NaN / infinite max-seconds
        for bad in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                validate_clip_duration(bad).unwrap_err().code(),
                "INVALID_PARAMS"
            );
        }

        // 6. `push` / `pull` reject invalid domain / transport
        assert_eq!(
            parse_file_domain_strict("bogus").unwrap_err().code(),
            "INVALID_PARAMS"
        );
        assert_eq!(
            parse_file_transport_strict("ftp").unwrap_err().code(),
            "INVALID_PARAMS"
        );
        assert!(parse_file_transport_strict("AFC").is_ok());

        // 7. `models` rejects invalid flag combos & `--skip-sha256` without mirror
        assert!(Cli::try_parse_from(["agent-iphone", "models", "status", "--omega"]).is_err());
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(tmp.path().to_path_buf())
                .with_skip_ambient_harness_check_for_test(true),
        );
        let skip_err = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Models {
                action: Some(ModelsCommand::Download {
                    dir: Some(tmp.path().join("m")),
                    base_url: None,
                    aether_base_url: None,
                    skip_sha256: true,
                    variant: "dual".into(),
                    include_aether: false,
                    no_aether: false,
                }),
            },
        )
        .await
        .unwrap_err();
        assert_eq!(skip_err.code(), "INVALID_PARAMS");

        // 8. `observe --canvas` rejects invalid `--layout`
        let bad_layout_cli = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "observe",
            "--canvas",
            "--layout",
            "bogus",
        ])
        .unwrap();
        if let Commands::Observe(obs_args) = bad_layout_cli.command {
            let err = run_observe_canvas(
                *obs_args,
                TargetPlatform::PhysicalIos,
                None,
                None,
                true,
                None,
                &ConnectionConfig::default(),
                Arc::clone(&client),
            )
            .await
            .unwrap_err();
            assert_eq!(err.code(), "INVALID_PARAMS");
        }

        // 9. `agent-iphone mcp` supports `--schema-profile` / `--print-tools` and rejects `--http` + `--relay-addr`
        assert!(
            Cli::try_parse_from([
                "agent-iphone",
                "mcp",
                "--schema-profile",
                "openai",
                "--print-tools",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "agent-iphone",
                "mcp",
                "--http",
                "127.0.0.1:8787",
                "--relay-addr",
                "127.0.0.1:9443",
            ])
            .is_err()
        );

        // 10. `stop`, `stop --clear`, and `resume` with `--udid` control pause_state.json
        let dev_dir = device_runtime_dir_for(client.base_runtime_dir(), "00008140-DEV-A").unwrap();
        let dev_client = client.for_fleet_device(client.backend().clone(), dev_dir);
        dev_client.pause(Some("test pause".into())).await.unwrap();
        assert!(dev_client.policy().is_paused().0);
        let resumed = run_subcommand(
            Arc::clone(&client),
            None,
            Some("00008140-DEV-A".into()),
            None,
            Commands::Resume,
        )
        .await
        .unwrap();
        assert_eq!(resumed["paused"], false);
        assert!(!dev_client.policy().is_paused().0);

        let stopped = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Stop {
                reason: Some("manual".into()),
                clear: false,
                dangerously_allow_agent_stop: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(stopped["paused"], true);
        assert!(client.policy().is_paused().0);
        let cleared = run_subcommand(
            Arc::clone(&client),
            None,
            None,
            None,
            Commands::Stop {
                reason: None,
                clear: true,
                dangerously_allow_agent_stop: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(cleared["paused"], false);
        assert!(!client.policy().is_paused().0);

        // 11. WDA signing error references `app install`, never non-existent `install-app`
        let wda_err =
            resolve_wda_signing_materials(None, None, None, &[], false, None, None, None, "Test")
                .unwrap_err();
        assert!(wda_err.to_string().contains("app install"));
        assert!(!wda_err.to_string().contains("install-app"));

        // 12. Documented CLI commands in README.md, SKILL.md, and llms.txt parse cleanly!
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        for doc_name in ["README.md", "SKILL.md", "llms.txt"] {
            let content = std::fs::read_to_string(repo_root.join(doc_name))
                .unwrap_or_else(|e| panic!("failed reading {doc_name}: {e}"));
            if doc_name != "README.md" {
                assert!(
                    content.contains("models"),
                    "{doc_name} must document models"
                );
                assert!(
                    content.contains("download-aether"),
                    "{doc_name} must document download-aether"
                );
                assert!(
                    content.contains("canvas"),
                    "{doc_name} must document canvas"
                );
                assert!(content.contains("ddi"), "{doc_name} must document ddi");
            }
            let mut in_bash_fence = false;
            for raw_line in content.lines() {
                let line = raw_line.trim();
                if line.starts_with("```bash") || line.starts_with("```sh") {
                    in_bash_fence = true;
                    continue;
                }
                if line.starts_with("```") {
                    in_bash_fence = false;
                    continue;
                }
                if !in_bash_fence || !line.starts_with("agent-iphone ") {
                    continue;
                }
                // Strip inline `# ...` comments outside quotes and skip multi-line JSON blocks
                let cmd_part = line.split(" #").next().unwrap_or(line).trim();
                if cmd_part.ends_with('[')
                    || cmd_part.contains('\'') && cmd_part.matches('\'').count() % 2 != 0
                {
                    continue;
                }
                let mut tokens: Vec<String> = Vec::new();
                let mut cur = String::new();
                let mut quote: Option<char> = None;
                for ch in cmd_part.chars() {
                    match quote {
                        Some(q) if ch == q => quote = None,
                        Some(_) => cur.push(ch),
                        None if ch == '\'' || ch == '"' => quote = Some(ch),
                        None if ch.is_whitespace() => {
                            if !cur.is_empty() {
                                tokens.push(std::mem::take(&mut cur));
                            }
                        }
                        None => cur.push(ch),
                    }
                }
                if !cur.is_empty() {
                    tokens.push(cur);
                }
                if tokens.is_empty() || tokens[0] != "agent-iphone" {
                    continue;
                }
                // Replace `<PLACEHOLDER>` args with safe concrete literals
                let sanitized: Vec<String> = tokens
                    .into_iter()
                    .map(|t| {
                        if t.starts_with('<') && t.ends_with('>') {
                            "placeholder".to_string()
                        } else {
                            t
                        }
                    })
                    .collect();
                assert!(
                    Cli::try_parse_from(&sanitized).is_ok(),
                    "documented command in {doc_name} failed Clap parse: {cmd_part:?} -> {sanitized:?}"
                );
            }
        }
    }

    #[test]
    fn parses_allow_while_locked_for_home_and_launch() {
        let cli_home = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "home",
            "--allow-while-locked",
        ])
        .expect("home --allow-while-locked should parse");
        match cli_home.command {
            Commands::Home { allow_while_locked } => assert!(allow_while_locked),
            other => panic!("expected Commands::Home, got {other:?}"),
        }

        let cli_launch = Cli::try_parse_from([
            "agent-iphone",
            "--allow-control",
            "launch",
            "com.apple.calculator",
            "--allow-while-locked",
        ])
        .expect("launch --allow-while-locked should parse");
        match cli_launch.command {
            Commands::Launch {
                bundle_id,
                kill_existing,
                allow_while_locked,
            } => {
                assert_eq!(bundle_id, "com.apple.calculator");
                assert!(!kill_existing);
                assert!(allow_while_locked);
            }
            other => panic!("expected Commands::Launch, got {other:?}"),
        }
    }

    #[test]
    fn trajectory_subcommands_do_not_collide_with_global_session_flag() {
        let cli_ann = Cli::try_parse_from([
            "agent-iphone",
            "--session",
            "example-worker-lock-key",
            "trajectory",
            "annotate",
            "--dir",
            "/tmp/traj-test",
            "--note",
            "hello",
        ])
        .expect("trajectory annotate with global --session should parse");
        assert_eq!(cli_ann.session.as_deref(), Some("example-worker-lock-key"));
        match cli_ann.command {
            Commands::Trajectory(TrajectoryArgs {
                action:
                    TrajectoryCommand::Annotate {
                        trajectory_session, ..
                    },
            }) => {
                assert!(trajectory_session.is_none());
            }
            other => panic!("expected Trajectory::Annotate, got {other:?}"),
        }

        let cli_attach = Cli::try_parse_from([
            "agent-iphone",
            "--session",
            "example-worker-lock-key",
            "trajectory",
            "attach-transcript",
            "--dir",
            "/tmp/traj-test",
            "--from-claude-hook",
        ])
        .expect("trajectory attach-transcript with global --session should parse");
        assert_eq!(
            cli_attach.session.as_deref(),
            Some("example-worker-lock-key")
        );
        match cli_attach.command {
            Commands::Trajectory(TrajectoryArgs {
                action:
                    TrajectoryCommand::AttachTranscript {
                        trajectory_session, ..
                    },
            }) => {
                assert!(trajectory_session.is_none());
            }
            other => panic!("expected Trajectory::AttachTranscript, got {other:?}"),
        }
    }

    #[test]
    fn agent_stop_confirmation_gate_warns_agents_and_requires_dangerously_flag_and_reason() {
        let detected = AgentCallerDetection {
            signal: "ancestor_process".to_string(),
            reason: "AI agent / MCP ancestor process detected: hermes (pid=42, exe=hermes)"
                .to_string(),
            detail: Some("hermes".to_string()),
        };

        // 0. All Estop/Stop/Pause/Resume variants are exempt from agent PID registration so
        //    a human's own `estop` or `stop` never pollutes `active_agent_pids.json`.
        for argv in [
            vec!["agent-iphone", "estop"],
            vec!["agent-iphone", "estop", "--reason", "human halt"],
            vec!["agent-iphone", "estop", "--device", "00008140-DEV-A"],
            vec!["agent-iphone", "estop", "--clear"],
            vec!["agent-iphone", "stop"],
            vec!["agent-iphone", "pause"],
            vec!["agent-iphone", "resume"],
        ] {
            let cmd = Cli::try_parse_from(argv).unwrap().command;
            assert!(!is_agent_automation_command(&cmd));
        }

        // 1. Agent invoking stop, pause, or triggering estop without `--dangerously-allow-agent-stop`
        //    is refused with AGENT_STOP_CONFIRMATION_REQUIRED (exit code 3).
        for (argv, expected_cmd) in [
            (vec!["agent-iphone", "stop"], "stop"),
            (vec!["agent-iphone", "stop", "--reason", "done"], "stop"),
            (vec!["agent-iphone", "pause"], "pause"),
            (
                vec!["agent-iphone", "estop", "--reason", "halting"],
                "estop",
            ),
            (
                vec!["agent-iphone", "estop", "--device", "00008140-DEV-A"],
                "estop",
            ),
        ] {
            let cmd = Cli::try_parse_from(argv).unwrap().command;
            let err = enforce_agent_stop_confirmation_gate_with(&cmd, Some(&detected)).unwrap_err();
            assert_eq!(err.code(), "AGENT_STOP_CONFIRMATION_REQUIRED");
            assert_eq!(exit_code_for_error(&err), 3);
            let env = err.to_json_envelope();
            assert_eq!(env["details"]["command"], expected_cmd);
            assert_eq!(
                env["details"]["required_flag"],
                "--dangerously-allow-agent-stop"
            );
            assert_eq!(env["details"]["required_reason_flag"], "--reason");
            assert_eq!(env["details"]["reason_missing"], false);
            assert!(
                env["hint"]
                    .as_str()
                    .unwrap()
                    .contains("--dangerously-allow-agent-stop --reason")
            );
            // Human operator (detected == None) passes immediately without extra flags or --reason!
            assert!(enforce_agent_stop_confirmation_gate_with(&cmd, None).is_ok());
        }

        // 2. Passing `--dangerously-allow-agent-stop` WITHOUT a non-empty `--reason` is refused.
        for argv in [
            vec!["agent-iphone", "stop", "--dangerously-allow-agent-stop"],
            vec![
                "agent-iphone",
                "stop",
                "--dangerously-allow-agent-stop",
                "--reason",
                "   ",
            ],
            vec!["agent-iphone", "pause", "--dangerously-allow-agent-stop"],
            vec!["agent-iphone", "estop", "--dangerously-allow-agent-stop"],
            vec![
                "agent-iphone",
                "estop",
                "--device",
                "00008140-DEV-A",
                "--dangerously-allow-agent-stop",
            ],
        ] {
            let cmd = Cli::try_parse_from(argv).unwrap().command;
            let err = enforce_agent_stop_confirmation_gate_with(&cmd, Some(&detected)).unwrap_err();
            assert_eq!(err.code(), "AGENT_STOP_CONFIRMATION_REQUIRED");
            assert_eq!(err.to_json_envelope()["details"]["reason_missing"], true);
        }

        // 3. Passing BOTH `--dangerously-allow-agent-stop` AND a non-empty `--reason` succeeds.
        for argv in [
            vec![
                "agent-iphone",
                "stop",
                "--dangerously-allow-agent-stop",
                "--reason",
                "User asked to lock phone",
            ],
            vec![
                "agent-iphone",
                "pause",
                "--dangerously-allow-agent-stop",
                "--reason",
                "User asked to lock phone",
            ],
            vec![
                "agent-iphone",
                "estop",
                "--reason",
                "intentional",
                "--dangerously-allow-agent-stop",
            ],
            vec![
                "agent-iphone",
                "estop",
                "--device",
                "00008140-DEV-A",
                "--reason",
                "intentional",
                "--dangerously-allow-agent-stop",
            ],
        ] {
            let cmd = Cli::try_parse_from(argv).unwrap().command;
            assert!(enforce_agent_stop_confirmation_gate_with(&cmd, Some(&detected)).is_ok());
        }

        // 4. Read-only `estop` status check is never blocked for agents.
        let estop_status = Cli::try_parse_from(["agent-iphone", "estop"])
            .unwrap()
            .command;
        assert!(enforce_agent_stop_confirmation_gate_with(&estop_status, Some(&detected)).is_ok());

        // 5. `--dangerously-allow-agent-stop` conflicts with `--clear`, and `--clear` still enforces
        //    OPERATOR_ONLY security gate.
        for argv in [
            vec![
                "agent-iphone",
                "stop",
                "--clear",
                "--dangerously-allow-agent-stop",
            ],
            vec![
                "agent-iphone",
                "estop",
                "--clear",
                "--dangerously-allow-agent-stop",
            ],
        ] {
            assert!(Cli::try_parse_from(argv).is_err());
        }
        let tmp = tempfile::tempdir().unwrap();
        for argv in [
            vec!["agent-iphone", "stop", "--clear"],
            vec!["agent-iphone", "estop", "--clear"],
        ] {
            let cmd = Cli::try_parse_from(argv).unwrap().command;
            let err =
                enforce_cli_operator_security_gate_for_test(&cmd, tmp.path(), false).unwrap_err();
            assert_eq!(err.code(), "OPERATOR_TTY_OR_PASSKEY_REQUIRED");
        }
    }

    #[tokio::test]
    async fn raw_cli_auto_lock_and_config_trajectory_unify_consecutive_calls() {
        // 1. Raw CLI without `--session` or `--lock-policy` defaults to LockPolicy::Strict
        //    with a non-empty derived session identity.
        let parsed_tap = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "--allow-control",
            "tap",
            "--x",
            "120",
            "--y",
            "240",
        ])
        .unwrap();
        let dispatch_ctx =
            DaemonDispatchCtx::from_cli(&parsed_tap, true, TargetPlatform::PhysicalIos);
        assert_eq!(
            dispatch_ctx.lock_policy,
            agent_iphone_core::LockPolicy::Strict
        );
        assert!(
            dispatch_ctx
                .session
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
        );

        // 2. Host/operator commands are lock-exempt; interactive/mutating commands are not.
        assert!(is_cli_lock_exempt(
            &Cli::try_parse_from(["agent-iphone", "config", "show"])
                .unwrap()
                .command
        ));
        assert!(is_cli_lock_exempt(
            &Cli::try_parse_from(["agent-iphone", "models", "status"])
                .unwrap()
                .command
        ));
        assert!(is_cli_lock_exempt(
            &Cli::try_parse_from(["agent-iphone", "stop"])
                .unwrap()
                .command
        ));
        assert!(!is_cli_lock_exempt(&parsed_tap.command));

        // 3. Consecutive raw CLI processes from the same derived harness session share one
        //    sliding Auto lock + trajectory session, while a competing session is blocked.
        let rt_dir = tempfile::tempdir().unwrap();
        let traj_dir = tempfile::tempdir().unwrap();
        let derived = agent_iphone_core::resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "HERMES_SESSION_ID" => Some("hermes-bank-session-01".to_string()),
                _ => None,
            },
            || None,
            4242,
        );
        let traj_cfg = agent_iphone_core::TrajectoryConfig::resolve_with_env_and_config(
            None,
            |_| None,
            true,
            Some(traj_dir.path()),
        )
        .expect("config-enabled trajectory");
        assert_eq!(
            traj_cfg.source,
            agent_iphone_core::TrajectoryEnableSource::ConfigFile
        );

        // Process 1: `--allow-control tap` auto-acquires lock and opens trajectory session.
        let client_ctl = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(rt_dir.path().to_path_buf())
                .with_lock_policy(agent_iphone_core::LockPolicy::Auto)
                .with_trajectory_config(Some(traj_cfg.clone()), "cli"),
        );
        let tap_out = run_subcommand_with_identity(
            Arc::clone(&client_ctl),
            Some(derived.session_key.clone()),
            derived.owner_hint.clone(),
            derived.owner_process,
            None,
            None,
            parsed_tap.command,
        )
        .await
        .expect("raw CLI --allow-control tap should auto-acquire and succeed");
        assert_eq!(tap_out["ok"], true);
        let lock_st = client_ctl
            .control_lock_ref()
            .status(Some(&derived.session_key))
            .unwrap()
            .expect("Auto lease must be persisted on disk after raw CLI tap");
        assert_eq!(lock_st.mode, agent_iphone_core::LeaseMode::Auto);

        // Competing process with a different derived session is immediately blocked by CONTROL_LOCKED.
        let rival = agent_iphone_core::resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "CODEX_THREAD_ID" => Some("rival-deploy-verify".to_string()),
                _ => None,
            },
            || None,
            9999,
        );
        let rival_client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(rt_dir.path().to_path_buf())
                .with_lock_policy(agent_iphone_core::LockPolicy::Auto)
                .with_trajectory_config(Some(traj_cfg.clone()), "cli"),
        );
        let rival_cmd = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "--allow-control",
            "tap",
            "--x",
            "50",
            "--y",
            "50",
        ])
        .unwrap()
        .command;
        let rival_err = run_subcommand_with_identity(
            rival_client,
            Some(rival.session_key),
            rival.owner_hint,
            rival.owner_process,
            None,
            None,
            rival_cmd,
        )
        .await
        .unwrap_err();
        assert_eq!(rival_err.code(), "CONTROL_LOCKED");

        // Process 2 (same harness session, read-only follow-up screenshot WITHOUT --allow-control):
        // reattaches to the active lock-scoped trajectory session and appends step 2!
        let client_ro = Arc::new(
            PhoneClient::mock(false, false)
                .with_runtime_dir(rt_dir.path().to_path_buf())
                .with_lock_policy(agent_iphone_core::LockPolicy::Auto)
                .with_trajectory_config(Some(traj_cfg), "cli"),
        );
        let shot_cmd = Cli::try_parse_from(["agent-iphone", "--mock", "screenshot"])
            .unwrap()
            .command;
        let shot_out = run_subcommand_with_identity(
            client_ro,
            Some(derived.session_key),
            derived.owner_hint,
            derived.owner_process,
            None,
            None,
            shot_cmd,
        )
        .await
        .expect("follow-up read-only screenshot from same session should succeed");
        assert_eq!(shot_out["ok"], true);

        // Exactly ONE trajectory session on disk containing both steps (`act` + `observe`).
        let sessions = agent_iphone_core::list_trajectory_sessions(traj_dir.path()).unwrap();
        assert_eq!(
            sessions.len(),
            1,
            "consecutive raw CLI calls from same session must share one trajectory session"
        );
        let session_dir = PathBuf::from(&sessions[0].path);
        let jsonl = std::fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
        let steps: Vec<Value> = jsonl
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(
            steps.len() >= 2,
            "expected >= 2 recorded steps (tap + screenshot), got {}",
            steps.len()
        );
        assert!(steps.iter().any(|s| s["method"] == "act"));
        assert!(steps.iter().any(|s| s["method"] == "observe"));
    }

    #[tokio::test]
    async fn wave3_cli_ergonomics_studio_glimpse_completions_upgrade_doctor_bundle_and_share() {
        // 1. `studio` alias and `--session-dir` parse cleanly into ServeMirror
        let studio = Cli::try_parse_from([
            "agent-iphone",
            "studio",
            "--bind",
            "127.0.0.1:8765",
            "--session-dir",
            "/tmp/traj-session",
        ])
        .unwrap();
        match studio.command {
            Commands::ServeMirror {
                bind, session_dir, ..
            } => {
                assert_eq!(bind, "127.0.0.1:8765");
                assert_eq!(session_dir, Some(PathBuf::from("/tmp/traj-session")));
            }
            other => panic!("expected ServeMirror for studio alias, got {other:?}"),
        }

        // 2. `completions` generates valid scripts for bash, zsh, fish, powershell and rejects unknown
        for sh in ["bash", "zsh", "fish", "powershell"] {
            let script = generate_shell_completions(sh).expect("shell completion generation");
            assert!(
                script.contains("agent-iphone"),
                "missing binary name for {sh}"
            );
            assert!(script.contains("studio"), "missing studio alias for {sh}");
            assert!(
                script.contains("glimpse"),
                "missing glimpse subcommand for {sh}"
            );
        }
        assert!(generate_shell_completions("tcsh").is_err());

        // 3. `upgrade` helpers detect install method & parse SHA256SUMS fail-closed
        assert_eq!(
            detect_install_method(std::path::Path::new(
                "/opt/homebrew/Cellar/agent-iphone/0.4.33/bin/agent-iphone"
            )),
            "homebrew"
        );
        assert_eq!(
            detect_install_method(std::path::Path::new("/home/u/.cargo/bin/agent-iphone")),
            "cargo"
        );
        assert_eq!(
            detect_install_method(std::path::Path::new("/home/u/.local/bin/agent-iphone")),
            "standalone"
        );
        let digest = "a".repeat(64);
        let sums = format!("{digest}  agent-iphone-v0.4.33-linux-x86_64.tar.gz\n");
        assert_eq!(
            parse_sha256sums_entry(&sums, "agent-iphone-v0.4.33-linux-x86_64.tar.gz"),
            Some(digest)
        );
        assert_eq!(parse_sha256sums_entry(&sums, "other.tar.gz"), None);

        // 4. `share --dry-run` works for tailscale and cloudflare and rejects invalid provider
        let ts = run_share_command("tailscale", 8765, true).unwrap();
        assert_eq!(ts["ok"], true);
        assert_eq!(ts["provider"], "tailscale");
        assert!(ts["command"].as_str().unwrap().contains("tailscale funnel"));

        let cf = run_share_command("cloudflare", 9001, true).unwrap();
        assert_eq!(cf["ok"], true);
        assert_eq!(cf["provider"], "cloudflare");
        assert!(cf["command"].as_str().unwrap().contains("127.0.0.1:9001"));
        assert!(run_share_command("ngrok", 8765, true).is_err());

        // 5. `glimpse` and `doctor --fix --bundle` execute end-to-end on mock client
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(false, false).with_runtime_dir(tmp.path().to_path_buf()));
        let glimpse_cli = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "glimpse",
            "--ref",
            "@e1",
            "--zoom",
            "2.0",
            "--som",
            "--refresh",
        ])
        .unwrap();
        let glimpse_out = run_subcommand_with_identity(
            Arc::clone(&client),
            None,
            None,
            None,
            None,
            None,
            glimpse_cli.command,
        )
        .await
        .expect("glimpse should succeed on mock client");
        assert_eq!(glimpse_out["ok"], true);
        assert_eq!(glimpse_out["siglip"]["license"], "Apache-2.0");

        let bundle_path = tmp.path().join("diag-bundle.json");
        let doc_cli = Cli::try_parse_from([
            "agent-iphone",
            "--mock",
            "doctor",
            "--fix",
            "--bundle",
            bundle_path.to_str().unwrap(),
        ])
        .unwrap();
        let doc_out = run_subcommand_with_identity(
            Arc::clone(&client),
            None,
            None,
            None,
            None,
            None,
            doc_cli.command,
        )
        .await
        .expect("doctor --fix --bundle should succeed");
        assert_eq!(doc_out["fix"]["ok"], true);
        assert_eq!(doc_out["bundle"]["redacted"], true);
        assert!(bundle_path.is_file());
        let bundle_text = std::fs::read_to_string(&bundle_path).unwrap();
        assert!(bundle_text.contains("agent-iphone-doctor-bundle/v1"));
    }

    #[test]
    fn wave4_flywheel_evals_memory_and_mcp_code_profile_parse_and_execute() {
        // 1. `trajectory compile`, `trajectory diff`, `trajectory view` parse cleanly
        let comp = Cli::try_parse_from([
            "agent-iphone",
            "trajectory",
            "compile",
            "sess-1",
            "--format",
            "yaml",
            "--steps",
            "1..5",
            "--save-flow",
            "/tmp/out.yaml",
        ])
        .unwrap();
        assert!(matches!(
            comp.command,
            Commands::Trajectory(TrajectoryArgs {
                action: TrajectoryCommand::Compile { .. }
            })
        ));

        let diff = Cli::try_parse_from([
            "agent-iphone",
            "trajectory",
            "diff",
            "gold-1",
            "cand-1",
            "--html",
            "/tmp/diff.html",
        ])
        .unwrap();
        assert!(matches!(
            diff.command,
            Commands::Trajectory(TrajectoryArgs {
                action: TrajectoryCommand::Diff { .. }
            })
        ));

        let view = Cli::try_parse_from([
            "agent-iphone",
            "trajectory",
            "view",
            "sess-1",
            "--html",
            "/tmp/view.html",
            "--include-safety-badge",
        ])
        .unwrap();
        assert!(matches!(
            view.command,
            Commands::Trajectory(TrajectoryArgs {
                action: TrajectoryCommand::View {
                    include_safety_badge: true,
                    ..
                }
            })
        ));

        // 2. Both `flow <path>` and `flow run <path> --heal` parse cleanly
        let flow_heal = Cli::try_parse_from([
            "agent-iphone",
            "flow",
            "run",
            "/tmp/login.yaml",
            "--heal",
            "--cache",
            "/tmp/login.cache.yaml",
        ])
        .unwrap();
        match flow_heal.command {
            Commands::Flow {
                path,
                flow_path,
                heal,
                cache,
                ..
            } => {
                assert!(heal);
                assert_eq!(
                    resolve_flow_file_path(&path, flow_path.as_deref()),
                    PathBuf::from("/tmp/login.yaml")
                );
                assert_eq!(cache, Some(PathBuf::from("/tmp/login.cache.yaml")));
            }
            other => panic!("expected Flow, got {other:?}"),
        }

        // 3. `mcp --profile code` and `--profile repl` resolve cleanly
        let mcp_code = Cli::try_parse_from(["agent-iphone", "mcp", "--profile", "code"]).unwrap();
        match mcp_code.command {
            Commands::Mcp(args) => {
                assert_eq!(args.profile, "code");
                let (_, tools_override) = resolve_mcp_tool_profile(&args.profile).unwrap();
                if let Some(tools) = tools_override {
                    assert!(tools.contains(&"phone_observe".to_string()));
                    assert!(tools.contains(&"phone_script".to_string()));
                }
            }
            other => panic!("expected Mcp, got {other:?}"),
        }
        assert!(resolve_mcp_tool_profile("repl").is_ok());

        // 4. `memory tips` & `memory graph` execute offline in tempdir
        let tmp = tempfile::tempdir().unwrap();
        let mem_path = tmp.path().join("memory.json");
        let add_tip_cli = Cli::try_parse_from([
            "agent-iphone",
            "memory",
            "tips",
            "--bundle-id",
            "com.apple.Preferences",
            "--add",
            "Swipe down once to reveal Search bar",
            "--path",
            mem_path.to_str().unwrap(),
        ])
        .unwrap();
        let Commands::Memory(mem_args) = add_tip_cli.command else {
            panic!("expected Memory");
        };
        let tip_out = run_memory_command(mem_args).unwrap();
        assert_eq!(tip_out["ok"], true);
        assert_eq!(tip_out["count"], 1);

        // 5. `eval --suite all --html <path>` runs offline SafetyBench + iOSWorld + B-MoCA
        let eval_html = tmp.path().join("eval-report.html");
        let eval_cli = Cli::try_parse_from([
            "agent-iphone",
            "eval",
            "--suite",
            "all",
            "--mode",
            "mcp",
            "--seeds",
            "2",
            "--html",
            eval_html.to_str().unwrap(),
        ])
        .unwrap();
        let Commands::Eval(eval_args) = eval_cli.command else {
            panic!("expected Eval");
        };
        let eval_out = run_eval_command(eval_args).unwrap();
        assert_eq!(eval_out["ok"], true);
        assert_eq!(eval_out["safety"]["total"], 12);
        assert_eq!(eval_out["iosworld"]["catalog_total_tasks"], 133);
        assert_eq!(eval_out["bmoca"]["perturbations_tested"], 8);
        assert!(eval_html.is_file());
        let html_text = std::fs::read_to_string(&eval_html).unwrap();
        assert!(!html_text.contains("https://"));
        assert!(html_text.contains("Offline SafetyBench Matrix"));
    }

    #[test]
    fn cli_parses_observe_elements_alias_and_open_url_observe_after() {
        let obs = Cli::try_parse_from(["agent-iphone", "observe", "--elements", "ax"]).unwrap();
        match obs.command {
            Commands::Observe(a) => assert_eq!(a.elements_mode, "ax"),
            other => panic!("expected Observe, got {other:?}"),
        }

        let open_url = Cli::try_parse_from([
            "agent-iphone",
            "open-url",
            "https://example.com",
            "--observe-after",
        ])
        .unwrap();
        assert!(matches!(
            open_url.command,
            Commands::OpenUrl {
                observe_after: true,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn daemon_dispatch_forwards_session_key_for_interactive_reads_without_same_owner_collision()
     {
        use agent_iphone_core::RpcDispatcher;

        let rt_dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        let (sock_path, _sock_cleanup) = {
            use std::os::unix::fs::PermissionsExt;
            struct SessionSockDirCleanup(PathBuf);
            impl Drop for SessionSockDirCleanup {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let base = if std::path::Path::new("/tmp").is_dir() {
                PathBuf::from("/tmp")
            } else {
                std::env::temp_dir()
            };
            let dir = base.join(format!("ai-sess-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
            (dir.join("d.sock"), SessionSockDirCleanup(dir))
        };
        #[cfg(windows)]
        let sock_path = PathBuf::from(format!(
            r"\\.\pipe\agent-iphone-cli-session-key-test-{}",
            std::process::id()
        ));
        let client = Arc::new(
            PhoneClient::mock(true, false)
                .with_runtime_dir(rt_dir.path().to_path_buf())
                .with_lock_policy(agent_iphone_core::LockPolicy::Strict),
        );

        // Acquire exclusive control lock for `owner-a` with `session-owner-a`.
        client
            .dispatch(
                "control_lock",
                serde_json::json!({
                    "operation": "acquire",
                    "owner": "owner-a",
                    "reason": "active session",
                    "session_key": "session-owner-a"
                }),
            )
            .await
            .unwrap();

        let server_client = Arc::clone(&client);
        let server_sock = sock_path.clone();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let server_task = tokio::spawn(async move {
            let _ = agent_iphone_core::serve_ipc_until(server_sock, server_client, async move {
                let _ = shutdown_rx.await;
            })
            .await;
        });

        // Wait until the IPC server accepts requests (works for both Unix sockets & Windows pipes).
        let mut ready = false;
        for _ in 0..50 {
            if call_ipc(&sock_path, "status", serde_json::json!({}))
                .await
                .is_ok()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(ready, "test daemon IPC endpoint should be listening");

        let owner_ctx = DaemonDispatchCtx {
            mock: false,
            no_daemon: false,
            dry_run: false,
            has_direct_target: false,
            allow_control: true,
            require_human_approval: false,
            require_passkey: false,
            lock_policy: agent_iphone_core::LockPolicy::Strict,
            session: Some("session-owner-a".into()),
            owner_hint: Some("owner-a".into()),
            owner_process: None,
            udid: None,
            tailnet_ip: None,
            trajectory_dir: None,
            runtime_dir: Some(rt_dir.path().to_path_buf()),
            skip_ambient_harness_check: true,
        };

        // Same owner issuing `read`, `find`, `ax`, and `icons` over daemon IPC must succeed
        // (regression for #032/#033/#045 where omitted `session_key` caused CONTROL_LOCKED).
        let read_cmd = Cli::try_parse_from(["agent-iphone", "read"])
            .unwrap()
            .command;
        let read_res = try_dispatch_via_daemon_at(&owner_ctx, &read_cmd, &sock_path)
            .await
            .expect("daemon should handle read");
        assert!(read_res.is_ok(), "same-owner read failed: {read_res:?}");

        let find_cmd = Cli::try_parse_from(["agent-iphone", "find", "Settings"])
            .unwrap()
            .command;
        let find_res = try_dispatch_via_daemon_at(&owner_ctx, &find_cmd, &sock_path)
            .await
            .expect("daemon should handle find");
        assert!(find_res.is_ok(), "same-owner find failed: {find_res:?}");

        let ax_cmd = Cli::try_parse_from(["agent-iphone", "ax"]).unwrap().command;
        let ax_res = try_dispatch_via_daemon_at(&owner_ctx, &ax_cmd, &sock_path)
            .await
            .expect("daemon should handle ax");
        assert!(ax_res.is_ok(), "same-owner ax failed: {ax_res:?}");

        let icons_cmd = Cli::try_parse_from(["agent-iphone", "icons"])
            .unwrap()
            .command;
        let icons_res = try_dispatch_via_daemon_at(&owner_ctx, &icons_cmd, &sock_path)
            .await
            .expect("daemon should handle icons");
        assert!(icons_res.is_ok(), "same-owner icons failed: {icons_res:?}");

        // Rival session MUST still be blocked with CONTROL_LOCKED (isolation preserved).
        let rival_ctx = DaemonDispatchCtx {
            session: Some("session-owner-b".into()),
            owner_hint: Some("owner-b".into()),
            ..owner_ctx
        };
        let rival_res = try_dispatch_via_daemon_at(&rival_ctx, &read_cmd, &sock_path)
            .await
            .expect("daemon should handle rival read");
        let rival_err = rival_res.unwrap_err();
        assert_eq!(rival_err.code(), "CONTROL_LOCKED");

        let _ = shutdown_tx.send(());
        let _ = server_task.await;
    }
}
