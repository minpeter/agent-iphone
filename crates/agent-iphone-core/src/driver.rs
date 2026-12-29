//! Multi-platform `DeviceDriver` trait boundary (`PhysicalIos`, `IosSimulator`, `AndroidAdb`)
//! plus real production implementations for [`IosSimulatorDriver`] (`xcrun simctl`) and
//! [`AndroidAdbDriver`] (`adb` + pure-Rust Android UIAutomator XML -> [`AxScreen`] parser).
//!
//! Both concrete drivers implement [`DeviceDriver`] AND [`PhoneBackend`], allowing
//! `PhoneClient::new(Arc::new(driver), policy)` to drive iOS Simulators and Android devices
//! through the full `PhoneClient` / MCP / CLI / Flow / Explorer pipeline with zero glue.

use std::collections::HashMap;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use agent_iphone_protocol::{
    AppInfoEntry, AxAction, AxAppInfo, AxElement, AxRect, AxScreen, ClipboardContent, DeviceClass,
    DiscoveredDevice, FileDomain, FileTransport, HardwareButton, IconEntry, ObjKey, Orientation,
    PhysicalDeviceInfo, RecordingStatus, SyslogEntry, SyslogFilter, SyslogStatus, TransportKind,
};
use async_trait::async_trait;
use base64::Engine as _;
use image::ImageFormat;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Mutex;

use crate::backend::{PhoneBackend, WdaHttpBackend};
use crate::error::{CoreError, CoreResult};

fn default_true() -> bool {
    true
}

/// Target device platform category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetPlatform {
    PhysicalIos,
    IosSimulator,
    X86Sim,
    AndroidAdb,
}

impl TargetPlatform {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalIos => "ios",
            Self::IosSimulator => "ios_simulator",
            Self::X86Sim => "x86sim",
            Self::AndroidAdb => "android",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ios" | "physical_ios" | "iphone" | "ipad" => Some(Self::PhysicalIos),
            "sim" | "simulator" | "ios_simulator" | "ios-simulator" => Some(Self::IosSimulator),
            "x86sim" | "x86-sim" | "x86_sim" | "iosmux" => Some(Self::X86Sim),
            "android" | "adb" | "android_adb" | "android-adb" => Some(Self::AndroidAdb),
            _ => None,
        }
    }
}

/// Capabilities advertised by a concrete [`DeviceDriver`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceDriverCapabilities {
    pub platform: TargetPlatform,
    /// Whether the required host toolchain/runtime is actually available on this host.
    #[serde(default = "default_true")]
    pub host_available: bool,
    pub supports_ax_tree: bool,
    pub supports_hid_touch: bool,
    pub supports_hardware_keys: bool,
    #[serde(default)]
    pub supports_keyboard: bool,
    pub supports_file_transfer: bool,
    pub supports_screen_recording: bool,
    #[serde(default)]
    pub supports_video_recording: bool,
    #[serde(default)]
    pub supports_pinch: bool,
    pub supports_syslog: bool,
}

impl DeviceDriverCapabilities {
    /// Static baseline capabilities for a target platform.
    ///
    /// Use [`DeviceDriverCapabilities::probe_host`] for live host toolchain verification.
    pub const fn for_platform(platform: TargetPlatform) -> Self {
        match platform {
            TargetPlatform::PhysicalIos => Self {
                platform,
                host_available: true,
                supports_ax_tree: true,
                supports_hid_touch: true,
                supports_hardware_keys: true,
                supports_keyboard: true,
                supports_file_transfer: true,
                supports_screen_recording: true,
                supports_video_recording: true,
                supports_pinch: true,
                supports_syslog: true,
            },
            TargetPlatform::IosSimulator => Self {
                platform,
                host_available: cfg!(target_os = "macos"),
                supports_ax_tree: false,
                supports_hid_touch: false,
                supports_hardware_keys: false,
                supports_keyboard: false,
                supports_file_transfer: true,
                supports_screen_recording: true,
                supports_video_recording: cfg!(target_os = "macos"),
                supports_pinch: false,
                supports_syslog: true,
            },
            TargetPlatform::X86Sim => Self {
                platform,
                host_available: cfg!(target_os = "linux"),
                supports_ax_tree: true,
                supports_hid_touch: true,
                supports_hardware_keys: true,
                supports_keyboard: true,
                supports_file_transfer: false,
                supports_screen_recording: true,
                supports_video_recording: false,
                supports_pinch: true,
                supports_syslog: false,
            },
            TargetPlatform::AndroidAdb => Self {
                platform,
                host_available: true,
                supports_ax_tree: true,
                supports_hid_touch: true,
                supports_hardware_keys: true,
                supports_keyboard: true,
                supports_file_transfer: true,
                supports_screen_recording: true,
                supports_video_recording: true,
                supports_pinch: true,
                supports_syslog: true,
            },
        }
    }

    /// Honest runtime capability probe against the current host environment.
    ///
    /// - `PhysicalIos`: pure-Rust CoreDevice (`idevice`) protocol works cross-platform.
    /// - `IosSimulator`: on macOS when `xcrun simctl` + `/usr/bin/osascript` are present,
    ///   full JXA AX/CGEvent + `simctl` video recording parity is enabled.
    /// - `AndroidAdb`: requires runnable `adb` on `PATH` or `$ANDROID_HOME`/`$ANDROID_SDK_ROOT`.
    pub fn probe_host(platform: TargetPlatform) -> Self {
        let mut caps = Self::for_platform(platform);
        match platform {
            TargetPlatform::PhysicalIos => {
                caps.host_available = true;
            }
            TargetPlatform::IosSimulator => {
                let has_simctl = probe_xcrun_simctl();
                let has_osascript = probe_osascript();
                caps.host_available = has_simctl;
                if has_simctl && has_osascript {
                    caps.supports_ax_tree = true;
                    caps.supports_hid_touch = true;
                    caps.supports_hardware_keys = true;
                    caps.supports_keyboard = true;
                    caps.supports_screen_recording = true;
                    caps.supports_video_recording = true;
                    caps.supports_pinch = true;
                } else {
                    caps.supports_ax_tree = false;
                    caps.supports_hid_touch = false;
                    caps.supports_hardware_keys = false;
                    caps.supports_keyboard = false;
                    caps.supports_video_recording = has_simctl;
                    caps.supports_pinch = false;
                }
            }
            TargetPlatform::X86Sim => {
                caps.host_available = probe_x86sim_available();
            }
            TargetPlatform::AndroidAdb => {
                caps.host_available = probe_adb_available();
            }
        }
        caps
    }
}

/// Locate the `adb` binary on `PATH`, `$ANDROID_HOME/platform-tools/adb`, or
/// `$ANDROID_SDK_ROOT/platform-tools/adb`.
pub fn resolve_adb_binary() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "adb.exe" } else { "adb" };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    for env_key in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(root) = std::env::var_os(env_key) {
            let candidate = PathBuf::from(root).join("platform-tools").join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Probe whether `adb` is installed and runnable on the current host.
pub fn probe_adb_available() -> bool {
    let Some(bin) = resolve_adb_binary() else {
        return false;
    };
    let mut cmd = StdCommand::new(bin);
    cmd.arg("version");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.output().map(|o| o.status.success()).unwrap_or(false)
}

/// Probe whether `xcrun simctl` is installed and runnable on this host (macOS only).
pub fn probe_xcrun_simctl() -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    StdCommand::new("xcrun")
        .args(["simctl", "help"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Probe whether macOS `/usr/bin/osascript` is available for JXA AX/CGEvent automation.
pub fn probe_osascript() -> bool {
    cfg!(target_os = "macos") && Path::new("/usr/bin/osascript").is_file()
}

const X86SIM_BIN_ENV: &str = "AGENT_IPHONE_X86SIM_BIN";

/// Resolved `x86sim` executable path plus any required environment overrides
/// (e.g. `X86SIM_ROOT`, `X86SIM_SCRATCH`, and `<app>/bin` on `PATH` when invoking the
/// unpacked native Rust launcher directly instead of the AppImage wrapper).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedX86Sim {
    pub bin: PathBuf,
    pub env: Vec<(String, String)>,
}

fn resolve_x86sim_launcher_from(
    explicit_bin: Option<std::ffi::OsString>,
    env_root: Option<std::ffi::OsString>,
    env_scratch: Option<std::ffi::OsString>,
    env_path: Option<std::ffi::OsString>,
    home_dir: Option<PathBuf>,
) -> Option<ResolvedX86Sim> {
    // 1. Explicit binary override always wins verbatim.
    if let Some(raw_bin) = explicit_bin {
        let trimmed = raw_bin.to_string_lossy().trim().to_string();
        if !trimmed.is_empty() {
            let p = PathBuf::from(&trimmed);
            if p.is_file() {
                return Some(ResolvedX86Sim {
                    bin: p,
                    env: Vec::new(),
                });
            }
        }
    }

    // 2. Prefer the unpacked native Rust launcher under `$X86SIM_ROOT` (default
    //    `~/.local/share/x86sim`) over the AppImage wrapper to avoid ~450-1200ms per-call
    //    FUSE/extract startup overhead. The raw launcher requires `X86SIM_ROOT`,
    //    `X86SIM_SCRATCH`, and `<app>/bin` on `PATH` to locate devices and helper tools.
    let root_dir = env_root
        .filter(|v| !v.to_string_lossy().trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| home_dir.as_ref().map(|h| h.join(".local/share/x86sim")));
    if let Some(root) = root_dir {
        let raw_candidates = [
            root.join("cli/x86sim"),
            root.join("tools/launcher/target/release/x86sim"),
        ];
        if let Some(raw_bin) = raw_candidates.into_iter().find(|p| p.is_file()) {
            let mut env = vec![(
                "X86SIM_ROOT".to_string(),
                root.to_string_lossy().into_owned(),
            )];
            let scratch_dir = env_scratch
                .filter(|v| !v.to_string_lossy().trim().is_empty())
                .map(PathBuf::from)
                .or_else(|| home_dir.as_ref().map(|h| h.join(".cache/x86sim")));
            if let Some(scratch) = scratch_dir {
                env.push((
                    "X86SIM_SCRATCH".to_string(),
                    scratch.to_string_lossy().into_owned(),
                ));
            }
            let app_bin_dir = std::fs::canonicalize(root.join("cli"))
                .ok()
                .and_then(|cli_dir| cli_dir.parent().map(|app_dir| app_dir.join("bin")))
                .filter(|d| d.is_dir())
                .or_else(|| {
                    let fallback = root.join("bin");
                    fallback.is_dir().then_some(fallback)
                });
            if let Some(bin_dir) = app_bin_dir {
                let mut entries: Vec<PathBuf> = env_path
                    .as_deref()
                    .map(|p| std::env::split_paths(p).collect())
                    .unwrap_or_default();
                if !entries.iter().any(|e| e == &bin_dir) {
                    entries.insert(0, bin_dir);
                    if let Ok(joined) = std::env::join_paths(entries) {
                        env.push(("PATH".to_string(), joined.to_string_lossy().into_owned()));
                    }
                }
            }
            return Some(ResolvedX86Sim { bin: raw_bin, env });
        }
    }

    // 3. Fallback to `x86sim` on PATH or `~/.local/bin/x86sim` (AppImage / symlink).
    if let Some(path_var) = env_path {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("x86sim");
            if candidate.is_file() {
                return Some(ResolvedX86Sim {
                    bin: candidate,
                    env: Vec::new(),
                });
            }
        }
    }
    if let Some(home) = home_dir {
        let candidate = home.join(".local/bin/x86sim");
        if candidate.is_file() {
            return Some(ResolvedX86Sim {
                bin: candidate,
                env: Vec::new(),
            });
        }
    }
    None
}

/// Resolve the preferred `x86sim` launcher (native raw launcher with required env overrides
/// when installed, falling back to `PATH` / `~/.local/bin/x86sim`).
pub fn resolve_x86sim_launcher() -> Option<ResolvedX86Sim> {
    resolve_x86sim_launcher_from(
        std::env::var_os(X86SIM_BIN_ENV),
        std::env::var_os("X86SIM_ROOT"),
        std::env::var_os("X86SIM_SCRATCH"),
        std::env::var_os("PATH"),
        std::env::var_os("HOME").map(PathBuf::from),
    )
}

/// Locate the `x86sim` binary (preferring the unpacked native launcher over the AppImage wrapper).
pub fn resolve_x86sim_binary() -> Option<PathBuf> {
    resolve_x86sim_launcher().map(|r| r.bin)
}

/// Probe whether `x86sim` is installed on the current host.
pub fn probe_x86sim_available() -> bool {
    resolve_x86sim_binary().is_some()
}

/// Output returned by a [`SubprocessRunner`] invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubprocessOutput {
    pub status_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl SubprocessOutput {
    pub fn ok(stdout: impl Into<Vec<u8>>) -> Self {
        Self {
            status_code: 0,
            stdout: stdout.into(),
            stderr: Vec::new(),
        }
    }

    pub fn failed(status_code: i32, stderr: impl Into<Vec<u8>>) -> Self {
        Self {
            status_code,
            stdout: Vec::new(),
            stderr: stderr.into(),
        }
    }

    pub fn success(&self) -> bool {
        self.status_code == 0
    }

    pub fn stdout_string(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    pub fn stderr_string(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

/// Injectable async command runner used by [`IosSimulatorDriver`] and [`AndroidAdbDriver`].
///
/// Defaults to [`TokioSubprocessRunner`] in production and can be mocked in unit tests
/// to verify exact `xcrun simctl` / `/usr/bin/osascript` / `adb` invocations on any OS.
#[async_trait]
pub trait SubprocessRunner: Send + Sync {
    async fn run(&self, program: &str, args: &[String]) -> CoreResult<SubprocessOutput>;

    /// Run `program` with `args` and optional environment variable overrides.
    /// Defaults to `self.run(program, args)` for backwards compatibility with existing mocks.
    async fn run_with_env(
        &self,
        program: &str,
        args: &[String],
        _env: &[(String, String)],
    ) -> CoreResult<SubprocessOutput> {
        self.run(program, args).await
    }

    /// Run `program` with `args` and pipe `stdin_bytes` to its standard input.
    /// Defaults to `self.run(program, args)` for backwards compatibility with existing mocks.
    async fn run_with_stdin(
        &self,
        program: &str,
        args: &[String],
        _stdin_bytes: &[u8],
    ) -> CoreResult<SubprocessOutput> {
        self.run(program, args).await
    }

    /// Run `program` with `args`, piped `stdin_bytes`, and optional environment overrides.
    /// Defaults to `self.run_with_stdin(program, args, stdin_bytes)` for backwards compatibility.
    async fn run_with_stdin_and_env(
        &self,
        program: &str,
        args: &[String],
        stdin_bytes: &[u8],
        _env: &[(String, String)],
    ) -> CoreResult<SubprocessOutput> {
        self.run_with_stdin(program, args, stdin_bytes).await
    }
}

/// Production [`SubprocessRunner`] backed by `tokio::process::Command`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioSubprocessRunner;

#[async_trait]
impl SubprocessRunner for TokioSubprocessRunner {
    async fn run(&self, program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
        self.run_with_env(program, args, &[]).await
    }

    async fn run_with_env(
        &self,
        program: &str,
        args: &[String],
        env: &[(String, String)],
    ) -> CoreResult<SubprocessOutput> {
        let mut cmd = tokio::process::Command::new(program);
        cmd.kill_on_drop(true).args(args);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        if !env.is_empty() {
            cmd.envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        }
        let out = cmd.output().await.map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                CoreError::with_hint(
                    "BINARY_NOT_FOUND",
                    format!("Required host executable {program:?} was not found on PATH."),
                    format!("Install {program} and ensure it is available on PATH."),
                )
            } else {
                CoreError::Io(err)
            }
        })?;
        Ok(SubprocessOutput {
            status_code: out.status.code().unwrap_or(-1),
            stdout: out.stdout,
            stderr: out.stderr,
        })
    }

    async fn run_with_stdin(
        &self,
        program: &str,
        args: &[String],
        stdin_bytes: &[u8],
    ) -> CoreResult<SubprocessOutput> {
        self.run_with_stdin_and_env(program, args, stdin_bytes, &[])
            .await
    }

    async fn run_with_stdin_and_env(
        &self,
        program: &str,
        args: &[String],
        stdin_bytes: &[u8],
        env: &[(String, String)],
    ) -> CoreResult<SubprocessOutput> {
        use std::process::Stdio;
        use tokio::io::AsyncWriteExt;

        let mut cmd = tokio::process::Command::new(program);
        cmd.kill_on_drop(true)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        if !env.is_empty() {
            cmd.envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        }
        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                CoreError::with_hint(
                    "BINARY_NOT_FOUND",
                    format!("Required host executable {program:?} was not found on PATH."),
                    format!("Install {program} and ensure it is available on PATH."),
                )
            } else {
                CoreError::Io(err)
            }
        })?;
        let stdin_opt = child.stdin.take();
        let write_fut = async move {
            if let Some(mut stdin) = stdin_opt {
                let res = stdin.write_all(stdin_bytes).await;
                let _ = stdin.shutdown().await;
                drop(stdin);
                res
            } else {
                Ok(())
            }
        };
        let wait_fut = child.wait_with_output();
        let (write_res, wait_res) = tokio::join!(write_fut, wait_fut);
        let out = wait_res?;
        if let Err(err) = write_res
            && err.kind() != std::io::ErrorKind::BrokenPipe
        {
            return Err(CoreError::Io(err));
        }
        Ok(SubprocessOutput {
            status_code: out.status.code().unwrap_or(-1),
            stdout: out.stdout,
            stderr: out.stderr,
        })
    }
}

/// Unified multi-platform device driver trait.
///
/// Any physical iOS, iOS Simulator, or Android ADB driver can implement this
/// minimal surface and plug into `agent-iphone-core`.
#[async_trait]
pub trait DeviceDriver: Send + Sync {
    /// Target platform variant.
    fn target_platform(&self) -> TargetPlatform;

    /// Driver capabilities snapshot.
    fn capabilities(&self) -> DeviceDriverCapabilities {
        DeviceDriverCapabilities::for_platform(self.target_platform())
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>>;
    async fn status(&self) -> CoreResult<PhysicalDeviceInfo>;
    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>>;
    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)>;

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()>;
    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()>;
    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()>;
    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()>;

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String>;
    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()>;
    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()>;

    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>>;
    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32>;
    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>>;
}

/// Adapts any existing `Arc<dyn PhoneBackend>` to the [`DeviceDriver`] trait.
pub struct PhoneBackendDriverAdapter {
    backend: Arc<dyn PhoneBackend>,
    platform: TargetPlatform,
}

impl PhoneBackendDriverAdapter {
    pub fn new(backend: Arc<dyn PhoneBackend>, platform: TargetPlatform) -> Self {
        Self { backend, platform }
    }

    pub fn from_backend(backend: Arc<dyn PhoneBackend>) -> Self {
        let platform =
            TargetPlatform::parse(backend.platform()).unwrap_or(TargetPlatform::PhysicalIos);
        Self { backend, platform }
    }

    pub fn inner(&self) -> &Arc<dyn PhoneBackend> {
        &self.backend
    }
}

#[async_trait]
impl DeviceDriver for PhoneBackendDriverAdapter {
    fn target_platform(&self) -> TargetPlatform {
        self.platform
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        self.backend.list_devices().await
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        self.backend.status().await
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        self.backend.screenshot(jpeg).await
    }

    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        self.backend
            .read_ax(max_age, full, include_offscreen, raw)
            .await
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        self.backend.tap(hx, hy).await
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        self.backend.double_tap(hx, hy).await
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        self.backend.long_press(hx, hy, hold_secs).await
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        self.backend
            .drag(x1, y1, x2, y2, duration_secs, steps)
            .await
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        self.backend
            .type_text(text, type_method, clear, submit)
            .await
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        self.backend.press_key(key_spec, count).await
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        self.backend.press_button(button, hold_ms).await
    }

    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        self.backend
            .list_apps(include_hidden, include_internal, query)
            .await
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        self.backend
            .launch_app(bundle_id, arguments, kill_existing, environment)
            .await
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        self.backend.terminate_app(bundle_id).await
    }
}

// ---------------------------------------------------------------------------
// IosSimulatorDriver (xcrun simctl)
// ---------------------------------------------------------------------------

/// POSIX single-quote a string argument for `adb shell` (escaping `'` as `'\''`) while
/// rejecting control characters (newlines, NUL, etc.) to prevent shell metacharacter injection.
pub fn shell_single_quote(arg: &str) -> CoreResult<String> {
    if arg.chars().any(char::is_control) {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Shell argument {arg:?} contains forbidden control characters."),
        ));
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    Ok(out)
}

/// Strictly confine a relative `remote_path` inside an iOS Simulator app data container root,
/// rejecting empty paths, `..` traversal, control chars, and symlinks resolving outside the container.
fn confine_simulator_container_path(
    container_root: &Path,
    remote_path: &str,
    must_exist: bool,
) -> CoreResult<PathBuf> {
    if container_root.as_os_str().is_empty() {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            "iOS Simulator app container path is empty.",
        ));
    }
    let trimmed = remote_path.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            "Simulator remote_path must be non-empty and contain no control characters.",
        ));
    }
    let rel = Path::new(trimmed.trim_start_matches('/'));
    if rel.as_os_str().is_empty() {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            "Simulator remote_path must reference a file inside the app data container.",
        ));
    }
    for comp in rel.components() {
        if matches!(
            comp,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        ) {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!(
                    "Simulator remote_path {remote_path:?} contains disallowed traversal component."
                ),
            ));
        }
    }
    let canonical_root = std::fs::canonicalize(container_root).map_err(|e| {
        CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!("Simulator app container {container_root:?} is not accessible: {e}"),
        )
    })?;
    let candidate = canonical_root.join(rel);
    let mut cursor = candidate.clone();
    let mut tail = Vec::new();
    loop {
        match std::fs::symlink_metadata(&cursor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let resolved_link = std::fs::canonicalize(&cursor).map_err(|_| {
                        CoreError::coded(
                            "PATH_NOT_ALLOWED",
                            format!("Simulator path {remote_path:?} contains a dangling symlink."),
                        )
                    })?;
                    if !resolved_link.starts_with(&canonical_root) {
                        return Err(CoreError::coded(
                            "PATH_NOT_ALLOWED",
                            format!(
                                "Simulator path {remote_path:?} resolves via symlink outside the app container."
                            ),
                        ));
                    }
                }
                break;
            }
            Err(_) => {
                if let Some(name) = cursor.file_name() {
                    tail.push(name.to_os_string());
                }
                match cursor.parent() {
                    Some(parent) if parent != cursor => cursor = parent.to_path_buf(),
                    _ => break,
                }
            }
        }
    }
    let canonical_ancestor = std::fs::canonicalize(&cursor).map_err(|_| {
        CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!("Simulator path {remote_path:?} has no valid ancestor inside container."),
        )
    })?;
    if !canonical_ancestor.starts_with(&canonical_root) {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!("Simulator path {remote_path:?} escapes the app data container."),
        ));
    }
    let mut resolved = canonical_ancestor;
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    if !resolved.starts_with(&canonical_root) {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!("Simulator path {remote_path:?} escapes the app data container."),
        ));
    }
    if must_exist {
        let final_canonical = std::fs::canonicalize(&resolved).map_err(|e| {
            CoreError::coded(
                "NOT_FOUND",
                format!("Simulator file {remote_path:?} does not exist: {e}"),
            )
        })?;
        if !final_canonical.starts_with(&canonical_root) {
            return Err(CoreError::coded(
                "PATH_NOT_ALLOWED",
                format!("Simulator file {remote_path:?} resolves outside the app data container."),
            ));
        }
        return Ok(final_canonical);
    }
    Ok(resolved)
}

/// macOS JXA (`/usr/bin/osascript -l JavaScript`) Accessibility Tree walker for Xcode Simulator.app.
///
/// Walks `Application("System Events").processes.byName("Simulator")` windows, locates
/// `iOSContentGroup` (falling back to window bounds minus 28pt titlebar), redacts
/// `AXSecureTextField` values to `""`, and emits JSON normalized to Simulator logical points.
const SIM_JXA_AX_DUMP_SCRIPT: &str = r#"
function run(argv) {
  var hint = (argv && argv.length > 0 ? String(argv[0]) : "").toLowerCase();
  var se = Application("System Events");
  var proc = se.processes.byName("Simulator");
  var wins = proc.windows();
  if (!wins || wins.length === 0) {
    throw new Error("No open Simulator.app window found");
  }
  var win = wins[0];
  if (hint && hint !== "booted") {
    for (var i = 0; i < wins.length; i++) {
      var wn = "";
      try { wn = String(wins[i].name() || "").toLowerCase(); } catch (e) {}
      if (wn.indexOf(hint) !== -1) { win = wins[i]; break; }
    }
  }
  var wPos = win.position();
  var wSize = win.size();
  var originX = Number(wPos[0]);
  var originY = Number(wPos[1]) + 28.0;
  var width = Math.max(1.0, Number(wSize[0]));
  var height = Math.max(1.0, Number(wSize[1]) - 28.0);
  var rootEl = win;
  function findContentGroup(el, depth) {
    if (depth > 6) return null;
    try {
      var desc = "";
      try { desc = String(el.description() || ""); } catch (e) {}
      var sub = "";
      try { sub = String(el.subrole() || ""); } catch (e) {}
      if (desc === "iOSContentGroup" || sub === "iOSContentGroup") return el;
      var children = el.uiElements();
      for (var i = 0; i < children.length; i++) {
        var found = findContentGroup(children[i], depth + 1);
        if (found) return found;
      }
    } catch (e) {}
    return null;
  }
  var cg = findContentGroup(win, 0);
  if (cg) {
    try {
      var cPos = cg.position();
      var cSize = cg.size();
      originX = Number(cPos[0]);
      originY = Number(cPos[1]);
      width = Math.max(1.0, Number(cSize[0]));
      height = Math.max(1.0, Number(cSize[1]));
      rootEl = cg;
    } catch (e) {}
  }
  var elements = [];
  var maxNodes = 400;
  function walk(el, depth) {
    if (depth > 24 || elements.length >= maxNodes) return;
    var role = "AXUnknown";
    try { role = String(el.role() || "AXUnknown"); } catch (e) {}
    var label = "";
    try { label = String(el.title() || el.description() || ""); } catch (e) {}
    var value = "";
    if (role !== "AXSecureTextField") {
      try {
        var v = el.value();
        if (v !== null && v !== undefined) value = String(v);
      } catch (e) {}
    }
    var ident = "";
    try { ident = String(el.attributes.byName("AXIdentifier").value() || ""); } catch (e) {}
    var enabled = true;
    try { enabled = Boolean(el.enabled()); } catch (e) {}
    var focused = false;
    try { focused = Boolean(el.focused()); } catch (e) {}
    var frame = null;
    try {
      var p = el.position();
      var s = el.size();
      frame = {
        x: Number(p[0]) - originX,
        y: Number(p[1]) - originY,
        w: Math.max(0.0, Number(s[0])),
        h: Math.max(0.0, Number(s[1]))
      };
    } catch (e) {}
    elements.push({
      role: role,
      label: label,
      value: value,
      identifier: ident,
      enabled: enabled,
      focused: focused,
      frame: frame,
      depth: depth
    });
    try {
      var kids = el.uiElements();
      for (var i = 0; i < kids.length; i++) {
        walk(kids[i], depth + 1);
      }
    } catch (e) {}
  }
  walk(rootEl, 0);
  var winTitle = "";
  try { winTitle = String(win.name() || ""); } catch (e) {}
  return JSON.stringify({
    width: width,
    height: height,
    window_title: winTitle,
    elements: elements
  });
}
"#;

/// macOS JXA (`ObjC.import("CoreGraphics")`) pointer/gesture injector for Xcode Simulator.app.
///
/// Resolves `iOSContentGroup` global screen bounds, maps normalized 16-bit HID `(0..65535)`
/// into macOS screen coordinates, foregrounds Simulator.app, and posts `CGEventCreateMouseEvent`
/// sequences for `tap`, `double_tap`, `long_press`, `drag`, and Option-drag `pinch`.
const SIM_JXA_POINTER_SCRIPT: &str = r#"
ObjC.import("CoreGraphics");
ObjC.import("AppKit");
function findSimulatorContentBounds(hint) {
  var se = Application("System Events");
  var proc = se.processes.byName("Simulator");
  proc.frontmost = true;
  var wins = proc.windows();
  if (!wins || wins.length === 0) {
    throw new Error("No open Simulator.app window found");
  }
  var win = wins[0];
  var h = String(hint || "").toLowerCase();
  if (h && h !== "booted") {
    for (var i = 0; i < wins.length; i++) {
      var wn = "";
      try { wn = String(wins[i].name() || "").toLowerCase(); } catch (e) {}
      if (wn.indexOf(h) !== -1) { win = wins[i]; break; }
    }
  }
  var wPos = win.position();
  var wSize = win.size();
  var ox = Number(wPos[0]);
  var oy = Number(wPos[1]) + 28.0;
  var cw = Math.max(1.0, Number(wSize[0]));
  var ch = Math.max(1.0, Number(wSize[1]) - 28.0);
  function findCG(el, d) {
    if (d > 6) return null;
    try {
      var desc = "";
      try { desc = String(el.description() || ""); } catch (e) {}
      var sub = "";
      try { sub = String(el.subrole() || ""); } catch (e) {}
      if (desc === "iOSContentGroup" || sub === "iOSContentGroup") return el;
      var kids = el.uiElements();
      for (var i = 0; i < kids.length; i++) {
        var r = findCG(kids[i], d + 1);
        if (r) return r;
      }
    } catch (e) {}
    return null;
  }
  var cg = findCG(win, 0);
  if (cg) {
    try {
      var p = cg.position();
      var s = cg.size();
      ox = Number(p[0]);
      oy = Number(p[1]);
      cw = Math.max(1.0, Number(s[0]));
      ch = Math.max(1.0, Number(s[1]));
    } catch (e) {}
  }
  return { x: ox, y: oy, w: cw, h: ch };
}
function postMouse(evType, x, y, flags, clickState) {
  var pt = $.CGPointMake(x, y);
  var ev = $.CGEventCreateMouseEvent(null, evType, pt, $.kCGMouseButtonLeft);
  if (flags) $.CGEventSetFlags(ev, flags);
  if (clickState) $.CGEventSetIntegerValueField(ev, $.kCGMouseEventClickState, clickState);
  $.CGEventPost($.kCGHIDEventTap, ev);
}
function run(argv) {
  var mode = String(argv[0]);
  var hint = String(argv[1] || "booted");
  var b = findSimulatorContentBounds(hint);
  function toGlobal(hx, hy) {
    return {
      x: b.x + (Number(hx) / 65535.0) * b.w,
      y: b.y + (Number(hy) / 65535.0) * b.h
    };
  }
  if (mode === "tap") {
    var p = toGlobal(argv[2], argv[3]);
    postMouse($.kCGEventLeftMouseDown, p.x, p.y, 0, 1);
    delay(0.03);
    postMouse($.kCGEventLeftMouseUp, p.x, p.y, 0, 1);
  } else if (mode === "double_tap") {
    var p = toGlobal(argv[2], argv[3]);
    postMouse($.kCGEventLeftMouseDown, p.x, p.y, 0, 1);
    delay(0.02);
    postMouse($.kCGEventLeftMouseUp, p.x, p.y, 0, 1);
    delay(0.06);
    postMouse($.kCGEventLeftMouseDown, p.x, p.y, 0, 2);
    delay(0.02);
    postMouse($.kCGEventLeftMouseUp, p.x, p.y, 0, 2);
  } else if (mode === "long_press") {
    var p = toGlobal(argv[2], argv[3]);
    var hold = Math.max(0.1, Math.min(15.0, Number(argv[4] || 0.8)));
    postMouse($.kCGEventLeftMouseDown, p.x, p.y, 0, 1);
    delay(hold);
    postMouse($.kCGEventLeftMouseUp, p.x, p.y, 0, 1);
  } else if (mode === "drag") {
    var p1 = toGlobal(argv[2], argv[3]);
    var p2 = toGlobal(argv[4], argv[5]);
    var dur = Math.max(0.05, Math.min(10.0, Number(argv[6] || 0.35)));
    var steps = Math.max(2, Math.min(60, Math.round(Number(argv[7] || 12))));
    postMouse($.kCGEventLeftMouseDown, p1.x, p1.y, 0, 1);
    var dt = dur / steps;
    for (var i = 1; i <= steps; i++) {
      var t = i / steps;
      delay(dt);
      postMouse($.kCGEventLeftMouseDragged, p1.x + (p2.x - p1.x) * t, p1.y + (p2.y - p1.y) * t, 0, 1);
    }
    postMouse($.kCGEventLeftMouseUp, p2.x, p2.y, 0, 1);
  } else if (mode === "pinch") {
    var c = toGlobal(argv[2], argv[3]);
    var scale = Math.max(0.15, Math.min(4.0, Number(argv[4] || 1.5)));
    var rotRad = Number(argv[5] || 0.0) * Math.PI / 180.0;
    var dur = Math.max(0.05, Math.min(10.0, Number(argv[6] || 0.4)));
    var steps = Math.max(4, Math.min(40, Math.round(Number(argv[7] || 12))));
    var baseR = Math.min(b.w, b.h) * 0.18;
    var rStart = scale >= 1.0 ? Math.max(16.0, baseR / scale) : baseR;
    var rEnd = scale >= 1.0 ? Math.min(Math.min(b.w, b.h) * 0.42, baseR * Math.min(scale, 2.0)) : Math.max(14.0, baseR * scale);
    var altFlag = $.kCGEventFlagMaskAlternate;
    var sx = c.x + rStart;
    var sy = c.y;
    postMouse($.kCGEventLeftMouseDown, sx, sy, altFlag, 1);
    var dt = dur / steps;
    for (var i = 1; i <= steps; i++) {
      var t = i / steps;
      var r = rStart + (rEnd - rStart) * t;
      var ang = rotRad * t;
      delay(dt);
      postMouse($.kCGEventLeftMouseDragged, c.x + r * Math.cos(ang), c.y + r * Math.sin(ang), altFlag, 1);
    }
    postMouse($.kCGEventLeftMouseUp, c.x + rEnd * Math.cos(rotRad), c.y + rEnd * Math.sin(rotRad), altFlag, 1);
  }
  return "ok";
}
"#;

/// macOS JXA (`ObjC.import("CoreGraphics")`) keyboard event injector for Xcode Simulator.app.
///
/// Accepts JSON sequence of `{keycode: u16, cmd?: bool, shift?: bool, alt?: bool, ctrl?: bool}`
/// events, foregrounds Simulator.app, and posts `CGEventCreateKeyboardEvent` key-down/key-up pairs.
const SIM_JXA_KEY_SCRIPT: &str = r#"
ObjC.import("CoreGraphics");
function run(argv) {
  var se = Application("System Events");
  try { se.processes.byName("Simulator").frontmost = true; } catch (e) {}
  var events = JSON.parse(String(argv[0] || "[]"));
  for (var i = 0; i < events.length; i++) {
    var spec = events[i];
    var kc = Number(spec.keycode);
    var flags = 0;
    if (spec.cmd) flags |= $.kCGEventFlagMaskCommand;
    if (spec.shift) flags |= $.kCGEventFlagMaskShift;
    if (spec.alt) flags |= $.kCGEventFlagMaskAlternate;
    if (spec.ctrl) flags |= $.kCGEventFlagMaskControl;
    var down = $.CGEventCreateKeyboardEvent(null, kc, true);
    if (flags) $.CGEventSetFlags(down, flags);
    $.CGEventPost($.kCGHIDEventTap, down);
    delay(0.015);
    var up = $.CGEventCreateKeyboardEvent(null, kc, false);
    if (flags) $.CGEventSetFlags(up, flags);
    $.CGEventPost($.kCGHIDEventTap, up);
    delay(0.02);
  }
  return "ok";
}
"#;

/// Map a cross-platform key name or ASCII character to a macOS virtual keycode + shift flag.
pub fn map_key_to_macos_keycode(key_spec: &str) -> Option<(u16, bool)> {
    let trimmed = key_spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    let named = match low.as_str() {
        "enter" | "return" => Some((36, false)),
        "tab" => Some((48, false)),
        "space" => Some((49, false)),
        "backspace" | "delete" | "del" => Some((51, false)),
        "escape" | "esc" => Some((53, false)),
        "forward_del" | "forward_delete" => Some((117, false)),
        "left" | "arrow_left" | "dpad_left" => Some((123, false)),
        "right" | "arrow_right" | "dpad_right" => Some((124, false)),
        "down" | "arrow_down" | "dpad_down" => Some((125, false)),
        "up" | "arrow_up" | "dpad_up" => Some((126, false)),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    match ch {
        'a' => Some((0, false)),
        's' => Some((1, false)),
        'd' => Some((2, false)),
        'f' => Some((3, false)),
        'h' => Some((4, false)),
        'g' => Some((5, false)),
        'z' => Some((6, false)),
        'x' => Some((7, false)),
        'c' => Some((8, false)),
        'v' => Some((9, false)),
        'b' => Some((11, false)),
        'q' => Some((12, false)),
        'w' => Some((13, false)),
        'e' => Some((14, false)),
        'r' => Some((15, false)),
        'y' => Some((16, false)),
        't' => Some((17, false)),
        '1' => Some((18, false)),
        '2' => Some((19, false)),
        '3' => Some((20, false)),
        '4' => Some((21, false)),
        '6' => Some((22, false)),
        '5' => Some((23, false)),
        '=' => Some((24, false)),
        '9' => Some((25, false)),
        '7' => Some((26, false)),
        '-' => Some((27, false)),
        '8' => Some((28, false)),
        '0' => Some((29, false)),
        ']' => Some((30, false)),
        'o' => Some((31, false)),
        'u' => Some((32, false)),
        '[' => Some((33, false)),
        'i' => Some((34, false)),
        'p' => Some((35, false)),
        'l' => Some((37, false)),
        'j' => Some((38, false)),
        '\'' => Some((39, false)),
        'k' => Some((40, false)),
        ';' => Some((41, false)),
        '\\' => Some((42, false)),
        ',' => Some((43, false)),
        '/' => Some((44, false)),
        'n' => Some((45, false)),
        'm' => Some((46, false)),
        '.' => Some((47, false)),
        '`' => Some((50, false)),
        'A'..='Z' => {
            let (kc, _) = map_key_to_macos_keycode(&ch.to_ascii_lowercase().to_string())?;
            Some((kc, true))
        }
        _ => None,
    }
}

fn map_macos_ax_role(raw_role: &str) -> String {
    match raw_role.trim() {
        "AXApplication" => "application",
        "AXWindow" => "window",
        "AXButton" => "button",
        "AXStaticText" => "text",
        "AXTextField" => "text_field",
        "AXSecureTextField" => "secure_text_field",
        "AXTextArea" => "text_area",
        "AXCheckBox" | "AXSwitch" => "switch",
        "AXRadioButton" | "AXTabGroup" => "tab",
        "AXSlider" => "slider",
        "AXLink" => "link",
        "AXImage" => "image",
        "AXScrollArea" => "scroll_view",
        "AXHeading" => "heading",
        "AXCell" | "AXRow" => "cell",
        "AXGroup" => "group",
        other => {
            let stripped = other.strip_prefix("AX").unwrap_or(other);
            if stripped.is_empty() {
                "other"
            } else {
                return stripped.to_ascii_lowercase();
            }
        }
    }
    .to_string()
}

/// Parse JSON output produced by `SIM_JXA_AX_DUMP_SCRIPT` into a normalized [`AxScreen`].
///
/// Guarantees that `AXSecureTextField` values are ALWAYS redacted (`None`) even if present.
pub fn parse_simulator_jxa_ax_json(
    raw: &str,
    default_width: f64,
    default_height: f64,
    include_offscreen: bool,
) -> CoreResult<AxScreen> {
    let val: Value = serde_json::from_str(raw.trim()).map_err(|e| {
        CoreError::coded(
            "SIMULATOR_AX_PARSE_ERROR",
            format!("Failed to parse macOS Simulator JXA AX JSON: {e}"),
        )
    })?;
    let width = val
        .get("width")
        .and_then(Value::as_f64)
        .filter(|w| w.is_finite() && *w > 0.0)
        .unwrap_or(default_width);
    let height = val
        .get("height")
        .and_then(Value::as_f64)
        .filter(|h| h.is_finite() && *h > 0.0)
        .unwrap_or(default_height);

    let mut apps = Vec::new();
    let app_name = val
        .get("app_name")
        .or_else(|| val.get("window_title"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let bundle_id = val
        .get("bundle_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    if app_name.is_some() || bundle_id.is_some() {
        apps.push(AxAppInfo {
            name: app_name,
            pid: 0,
            bundle_id,
        });
    }

    let mut elements = Vec::new();
    if let Some(items) = val.get("elements").and_then(Value::as_array) {
        for (idx, item) in items.iter().enumerate() {
            let raw_role = item
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("AXUnknown");
            let role = map_macos_ax_role(raw_role);
            let label = item
                .get("label")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            // Redact AXSecureTextField values strictly to None.
            let value = if raw_role == "AXSecureTextField" || role == "secure_text_field" {
                None
            } else {
                item.get("value")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            };
            let identifier = item
                .get("identifier")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let enabled = item.get("enabled").and_then(Value::as_bool).unwrap_or(true);
            let focused = item
                .get("focused")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let depth = item.get("depth").and_then(Value::as_u64).unwrap_or(0) as usize;
            let frame = item.get("frame").and_then(|f| {
                Some(AxRect {
                    x: f.get("x")?.as_f64()?,
                    y: f.get("y")?.as_f64()?,
                    w: f.get("w")?.as_f64()?.max(0.0),
                    h: f.get("h")?.as_f64()?.max(0.0),
                })
            });
            let on_screen = frame.is_some_and(|f| {
                f.w > 0.0
                    && f.h > 0.0
                    && f.x < width
                    && f.y < height
                    && (f.x + f.w) > 0.0
                    && (f.y + f.h) > 0.0
            });
            if !include_offscreen && !on_screen {
                continue;
            }
            elements.push(AxElement {
                id: format!("sim_{:04x}", idx + 1),
                role,
                label,
                value,
                identifier,
                hint: None,
                frame,
                traits: Vec::new(),
                enabled,
                selected: false,
                focused,
                parent: None,
                depth,
                pid: 0,
                app_pid: None,
                on_screen,
                raw: None,
                key: None,
            });
        }
    }

    let element_count = elements.len();
    Ok(AxScreen {
        width,
        height,
        apps,
        elements,
        element_count,
    })
}

struct SimulatorRecordingSession {
    output_path: PathBuf,
    width: u16,
    height: u16,
    child: Option<tokio::process::Child>,
}

/// Real Xcode iOS Simulator driver powered by `xcrun simctl`, macOS JXA (`AXUIElement` + `CGEvent`),
/// and optional [`WdaHttpBackend`] delegation.
///
/// Implements both [`DeviceDriver`] and [`PhoneBackend`] so it can be plugged directly
/// into `PhoneClient::new(Arc::new(IosSimulatorDriver::booted()), policy)`.
pub struct IosSimulatorDriver {
    udid: String,
    xcrun_bin: String,
    osascript_bin: String,
    window_hint: Option<String>,
    wda_url: Option<String>,
    wda: Option<Arc<WdaHttpBackend>>,
    runner: Arc<dyn SubprocessRunner>,
    use_runner_for_recording: bool,
    /// When `true` on macOS, try native `AXUIElement`/`CGEvent` C FFI before falling back to JXA.
    use_native_ffi: bool,
    screen_dims: Mutex<(u32, u32, f64)>,
    ax_seq: AtomicU64,
    recording: Mutex<Option<SimulatorRecordingSession>>,
}

impl IosSimulatorDriver {
    /// Create a simulator driver targeting an explicit simulator UDID (or `"booted"`).
    pub fn new(udid: impl Into<String>) -> Self {
        let mut drv = Self::with_runner(udid, Arc::new(TokioSubprocessRunner));
        drv.use_runner_for_recording = false;
        drv.use_native_ffi = crate::macos_sim_ffi::native_macos_ffi_compiled()
            && !crate::macos_sim_ffi::sim_force_jxa_from_env();
        drv
    }

    /// Create a simulator driver targeting the currently `"booted"` iOS Simulator.
    pub fn booted() -> Self {
        Self::new("booted")
    }

    /// Create a simulator driver with an injected [`SubprocessRunner`] (ideal for tests).
    pub fn with_runner(udid: impl Into<String>, runner: Arc<dyn SubprocessRunner>) -> Self {
        let u = udid.into();
        let udid = if u.trim().is_empty() {
            "booted".to_string()
        } else {
            u
        };
        Self {
            udid,
            xcrun_bin: "xcrun".to_string(),
            osascript_bin: "/usr/bin/osascript".to_string(),
            window_hint: None,
            wda_url: None,
            wda: None,
            runner,
            use_runner_for_recording: true,
            use_native_ffi: false,
            screen_dims: Mutex::new((1179, 2556, 3.0)),
            ax_seq: AtomicU64::new(1),
            recording: Mutex::new(None),
        }
    }

    /// Explicitly enable or disable the native macOS `AXUIElement`/`CGEvent` FFI fast path.
    pub fn with_native_ffi(mut self, enabled: bool) -> Self {
        self.use_native_ffi = enabled && crate::macos_sim_ffi::native_macos_ffi_compiled();
        self
    }

    /// Override the `xcrun` binary path.
    pub fn with_xcrun_bin(mut self, bin: impl Into<String>) -> Self {
        self.xcrun_bin = bin.into();
        self
    }

    /// Override the `/usr/bin/osascript` binary path used for JXA automation.
    pub fn with_osascript_bin(mut self, bin: impl Into<String>) -> Self {
        self.osascript_bin = bin.into();
        self
    }

    /// Set an optional Simulator.app window title hint (e.g. `"iPhone 16 Pro"`) for JXA matching.
    pub fn with_window_hint(mut self, hint: impl Into<String>) -> Self {
        let trimmed = hint.into().trim().to_string();
        if !trimmed.is_empty() {
            self.window_hint = Some(trimmed);
        }
        self
    }

    /// Configure an optional WebDriverAgent HTTP endpoint (`http://127.0.0.1:8100`) to delegate
    /// touch, keyboard, and AX tree operations to [`WdaHttpBackend`].
    pub fn with_wda_url(mut self, wda_url: impl Into<String>) -> CoreResult<Self> {
        let url = wda_url.into().trim().to_string();
        let wda = WdaHttpBackend::from_url(&url)?;
        self.wda_url = Some(url);
        self.wda = Some(Arc::new(wda));
        Ok(self)
    }

    pub fn wda_url(&self) -> Option<&str> {
        self.wda_url.as_deref()
    }

    pub fn udid(&self) -> &str {
        &self.udid
    }

    fn jxa_target_hint(&self) -> String {
        self.window_hint
            .clone()
            .unwrap_or_else(|| self.udid.clone())
    }

    async fn simctl(&self, args: &[&str]) -> CoreResult<SubprocessOutput> {
        let mut full = Vec::with_capacity(args.len() + 1);
        full.push("simctl".to_string());
        for a in args {
            full.push((*a).to_string());
        }
        let out = self.runner.run(&self.xcrun_bin, &full).await?;
        if !out.success() {
            return Err(CoreError::with_details(
                "SIMCTL_ERROR",
                format!(
                    "xcrun simctl {} failed (exit {}): {}",
                    args.first().copied().unwrap_or(""),
                    out.status_code,
                    out.stderr_string().trim()
                ),
                Some(
                    "Ensure Xcode Command Line Tools are installed and the simulator is booted."
                        .into(),
                ),
                serde_json::json!({
                    "udid": self.udid,
                    "args": full,
                    "status_code": out.status_code,
                    "stderr": out.stderr_string(),
                }),
            ));
        }
        Ok(out)
    }

    async fn simctl_with_stdin(
        &self,
        args: &[&str],
        stdin_bytes: &[u8],
    ) -> CoreResult<SubprocessOutput> {
        let mut full = Vec::with_capacity(args.len() + 1);
        full.push("simctl".to_string());
        for a in args {
            full.push((*a).to_string());
        }
        let out = self
            .runner
            .run_with_stdin(&self.xcrun_bin, &full, stdin_bytes)
            .await?;
        if !out.success() {
            return Err(CoreError::with_details(
                "SIMCTL_ERROR",
                format!(
                    "xcrun simctl {} failed (exit {}): {}",
                    args.first().copied().unwrap_or(""),
                    out.status_code,
                    out.stderr_string().trim()
                ),
                Some(
                    "Ensure Xcode Command Line Tools are installed and the simulator is booted."
                        .into(),
                ),
                serde_json::json!({
                    "udid": self.udid,
                    "args": full,
                    "status_code": out.status_code,
                    "stderr": out.stderr_string(),
                }),
            ));
        }
        Ok(out)
    }

    async fn try_native_pointer(&self, action: crate::macos_sim_ffi::SimPointerAction) -> bool {
        if !self.use_native_ffi {
            return false;
        }
        let hint = self.jxa_target_hint();
        match tokio::task::spawn_blocking(move || {
            crate::macos_sim_ffi::native_perform_pointer_action(&hint, action)
        })
        .await
        {
            Ok(Ok(())) => true,
            Ok(Err(err)) => {
                tracing::debug!(
                    "macOS native Simulator pointer FFI failed ({err}); falling back to JXA osascript"
                );
                false
            }
            Err(join_err) => {
                tracing::debug!(
                    "macOS native Simulator pointer FFI task panicked ({join_err}); falling back to JXA osascript"
                );
                false
            }
        }
    }

    async fn try_native_keys(&self, events: &[crate::macos_sim_ffi::SimKeyEvent]) -> bool {
        if !self.use_native_ffi {
            return false;
        }
        let owned = events.to_vec();
        match tokio::task::spawn_blocking(move || {
            crate::macos_sim_ffi::native_send_key_events(&owned)
        })
        .await
        {
            Ok(Ok(())) => true,
            Ok(Err(err)) => {
                tracing::debug!(
                    "macOS native Simulator keyboard FFI failed ({err}); falling back to JXA osascript"
                );
                false
            }
            Err(join_err) => {
                tracing::debug!(
                    "macOS native Simulator keyboard FFI task panicked ({join_err}); falling back to JXA osascript"
                );
                false
            }
        }
    }

    async fn try_native_ax_dump(
        &self,
        default_width: f64,
        default_height: f64,
        include_offscreen: bool,
    ) -> Option<AxScreen> {
        if !self.use_native_ffi {
            return None;
        }
        let hint = self.jxa_target_hint();
        match tokio::task::spawn_blocking(move || {
            crate::macos_sim_ffi::native_dump_simulator_ax(&hint)
        })
        .await
        {
            Ok(Ok(dump)) => {
                Some(dump.into_ax_screen(default_width, default_height, include_offscreen))
            }
            Ok(Err(err)) => {
                tracing::debug!(
                    "macOS native Simulator AXUIElement FFI failed ({err}); falling back to JXA osascript"
                );
                None
            }
            Err(join_err) => {
                tracing::debug!(
                    "macOS native Simulator AXUIElement FFI task panicked ({join_err}); falling back to JXA osascript"
                );
                None
            }
        }
    }

    async fn run_jxa(&self, script: &str, script_args: &[String]) -> CoreResult<SubprocessOutput> {
        let mut full = Vec::with_capacity(script_args.len() + 5);
        full.push("-l".to_string());
        full.push("JavaScript".to_string());
        full.push("-e".to_string());
        full.push(script.to_string());
        full.push("--".to_string());
        full.extend(script_args.iter().cloned());
        let out = self.runner.run(&self.osascript_bin, &full).await?;
        if !out.success() {
            return Err(CoreError::with_details(
                "SIMULATOR_JXA_ERROR",
                format!(
                    "osascript JXA Simulator automation failed (exit {}): {}",
                    out.status_code,
                    out.stderr_string().trim()
                ),
                Some("Grant macOS Accessibility permission to the host terminal and ensure Simulator.app is open, or configure --wda-url.".into()),
                serde_json::json!({
                    "udid": self.udid,
                    "status_code": out.status_code,
                    "stderr": out.stderr_string(),
                }),
            ));
        }
        Ok(out)
    }

    /// Install an `.app` bundle onto the simulator (`xcrun simctl install <udid> <path>`).
    pub async fn install_app(&self, app_path: &Path) -> CoreResult<()> {
        let path_str = app_path.to_string_lossy();
        let _ = self.simctl(&["install", &self.udid, &path_str]).await?;
        Ok(())
    }

    /// Uninstall an app by bundle identifier (`xcrun simctl uninstall <udid> <bundle_id>`).
    pub async fn uninstall_app(&self, bundle_id: &str) -> CoreResult<()> {
        let _ = self.simctl(&["uninstall", &self.udid, bundle_id]).await?;
        Ok(())
    }

    /// Open a URL or deep link in the simulator (`xcrun simctl openurl <udid> <url>`).
    pub async fn open_url(&self, url: &str) -> CoreResult<()> {
        let _ = self.simctl(&["openurl", &self.udid, url]).await?;
        Ok(())
    }

    /// Set simulated GPS coordinates (`xcrun simctl location <udid> set <lat>,<lon>`).
    pub async fn set_location(&self, lat: f64, lon: f64) -> CoreResult<()> {
        let coords = format!("{lat},{lon}");
        let _ = self
            .simctl(&["location", &self.udid, "set", &coords])
            .await?;
        Ok(())
    }

    /// Clear simulated GPS location (`xcrun simctl location <udid> clear`).
    pub async fn clear_location(&self) -> CoreResult<()> {
        let _ = self.simctl(&["location", &self.udid, "clear"]).await?;
        Ok(())
    }

    /// Set simulator UI appearance (`dark` or `light`).
    pub async fn set_appearance(&self, mode: &str) -> CoreResult<()> {
        let normalized = mode.trim().to_ascii_lowercase();
        if normalized != "dark" && normalized != "light" {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("appearance must be \"dark\" or \"light\", got {mode:?}"),
            ));
        }
        let _ = self
            .simctl(&["ui", &self.udid, "appearance", &normalized])
            .await?;
        Ok(())
    }

    /// Capture recent simulator logs via `xcrun simctl spawn <udid> log show --last <window> --style compact`.
    pub async fn show_logs(&self, last_window: &str) -> CoreResult<Vec<SyslogEntry>> {
        let window = if last_window.trim().is_empty() {
            "30s"
        } else {
            last_window.trim()
        };
        let out = self
            .simctl(&[
                "spawn", &self.udid, "log", "show", "--last", window, "--style", "compact",
            ])
            .await?;
        Ok(parse_simctl_compact_logs(&out.stdout_string()))
    }
}

/// Parse `xcrun simctl list devices available --json` stdout into [`DiscoveredDevice`] entries.
pub fn parse_simctl_devices_json(raw: &str) -> CoreResult<Vec<DiscoveredDevice>> {
    let val: Value = serde_json::from_str(raw)?;
    let devices_obj = val
        .get("devices")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            CoreError::coded(
                "SIMCTL_PARSE_ERROR",
                "simctl JSON missing top-level \"devices\" object",
            )
        })?;

    let mut out = Vec::new();
    for (runtime_key, list) in devices_obj {
        let ios_version = parse_simctl_runtime_version(runtime_key);
        let Some(entries) = list.as_array() else {
            continue;
        };
        for item in entries {
            let is_available = item
                .get("isAvailable")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if !is_available {
                continue;
            }
            let Some(udid) = item.get("udid").and_then(Value::as_str) else {
                continue;
            };
            let name = item.get("name").and_then(Value::as_str).map(String::from);
            let state = item
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("Unknown");
            let device_type = item
                .get("deviceTypeIdentifier")
                .and_then(Value::as_str)
                .and_then(|s| s.rsplit('.').next())
                .map(String::from);

            out.push(DiscoveredDevice {
                udid: udid.to_string(),
                connection_type: format!("simulator:{state}"),
                transport: TransportKind::Usb,
                name,
                product_type: device_type,
                ios_version: ios_version.clone(),
                address: None,
                port: None,
                paired: state.eq_ignore_ascii_case("booted"),
            });
        }
    }

    // Booted simulators first, then deterministic UDID order.
    out.sort_by(|a, b| b.paired.cmp(&a.paired).then_with(|| a.udid.cmp(&b.udid)));
    Ok(out)
}

fn parse_simctl_runtime_version(runtime_key: &str) -> Option<String> {
    let tail = runtime_key.rsplit('.').next()?;
    let rest = tail.strip_prefix("iOS-")?;
    Some(rest.replace('-', "."))
}

fn parse_simctl_launch_pid(stdout: &str) -> u32 {
    // `xcrun simctl launch` prints `<bundle_id>: <pid>`.
    for line in stdout.lines() {
        if let Some((_, pid_part)) = line.rsplit_once(':') {
            if let Ok(pid) = pid_part.trim().parse::<u32>() {
                return pid;
            }
        }
        if let Ok(pid) = line.trim().parse::<u32>() {
            return pid;
        }
    }
    0
}

fn is_simctl_compact_date(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[8..10].iter().all(u8::is_ascii_digit)
}

fn is_simctl_compact_time(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.len() < 8 {
        return false;
    }
    if !(bytes[2] == b':'
        && bytes[5] == b':'
        && bytes[0..2].iter().all(u8::is_ascii_digit)
        && bytes[3..5].iter().all(u8::is_ascii_digit)
        && bytes[6..8].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    let mut rest = &token[8..];
    // Optional fractional seconds: `.ddd...`
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if frac_len == 0 {
            return false;
        }
        rest = &after_dot[frac_len..];
    }
    // Optional timezone suffix: `Z`, `+HHMM`/`-HHMM`, or `+HH:MM`/`-HH:MM`.
    if rest.is_empty() || rest.eq_ignore_ascii_case("z") {
        return true;
    }
    let tz = rest.as_bytes();
    if matches!(tz.first(), Some(b'+' | b'-')) {
        if tz.len() == 5 {
            return tz[1..5].iter().all(u8::is_ascii_digit);
        }
        if tz.len() == 6 {
            return tz[3] == b':'
                && tz[1..3].iter().all(u8::is_ascii_digit)
                && tz[4..6].iter().all(u8::is_ascii_digit);
        }
    }
    false
}

fn is_simctl_compact_level(token: &str) -> bool {
    matches!(
        token,
        "Df" | "D"
            | "Db"
            | "I"
            | "In"
            | "W"
            | "Wr"
            | "E"
            | "Er"
            | "F"
            | "Ft"
            | "A"
            | "Ac"
            | "U"
            | "Us"
            | "Tr"
            | "T"
    )
}

fn is_simctl_compact_proc_token(token: &str) -> bool {
    let Some((proc_name, rest)) = token.split_once('[') else {
        return false;
    };
    if proc_name.is_empty() {
        return false;
    }
    let Some(inner) = rest.strip_suffix(']') else {
        return false;
    };
    let Some((pid_str, tid_str)) = inner.split_once(':') else {
        return false;
    };
    let tid_hex = tid_str.strip_prefix("0x").unwrap_or(tid_str);
    !pid_str.is_empty()
        && pid_str.bytes().all(|b| b.is_ascii_digit())
        && !tid_hex.is_empty()
        && tid_hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_simctl_compact_header(trimmed: &str) -> Option<(&str, &str, &str, &str, &str)> {
    let (date, rest) = trimmed.split_once(char::is_whitespace)?;
    if !is_simctl_compact_date(date) {
        return None;
    }
    let rest = rest.trim_start();
    let (time, rest) = rest.split_once(char::is_whitespace)?;
    if !is_simctl_compact_time(time) {
        return None;
    }
    let rest = rest.trim_start();
    let (level_tok, rest) = rest.split_once(char::is_whitespace)?;
    if !is_simctl_compact_level(level_tok) {
        return None;
    }
    let rest = rest.trim_start();
    // Locate `Process Name[pid:tid]` (supporting process names with spaces).
    let close_bracket = rest.find(']')?;
    let proc_token = &rest[..=close_bracket];
    let after = &rest[close_bracket + 1..];
    if !after.is_empty() && !after.starts_with(char::is_whitespace) {
        return None;
    }
    if !is_simctl_compact_proc_token(proc_token) {
        return None;
    }
    Some((date, time, level_tok, proc_token, after.trim_start()))
}

fn parse_simctl_compact_logs(raw: &str) -> Vec<SyslogEntry> {
    let mut entries: Vec<SyslogEntry> = Vec::new();
    let mut seq = 1u64;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("Timestamp ")
            || trimmed.starts_with("Filtering the log data")
        {
            continue;
        }
        // Compact format: `2026-01-02 12:34:56.789 Df Process[1234:5678] message`
        if let Some((date, time, level_tok, proc_token, message)) =
            parse_simctl_compact_header(trimmed)
        {
            let timestamp = format!("{date} {time}");
            let level = match level_tok {
                "E" | "F" | "Er" | "Ft" => "error",
                "W" | "Wr" => "warn",
                "D" | "Db" => "debug",
                _ => "info",
            }
            .to_string();
            let (process, pid) = if let Some((p, rest)) = proc_token.split_once('[') {
                let pid_num = rest
                    .split([':', ']'])
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                (p.to_string(), pid_num)
            } else {
                (proc_token.to_string(), 0)
            };
            entries.push(SyslogEntry {
                seq,
                timestamp,
                pid,
                process,
                level,
                subsystem: None,
                category: None,
                message: message.to_string(),
            });
            seq += 1;
        } else if let Some(last) = entries.last_mut() {
            if !last.message.is_empty() {
                last.message.push('\n');
            }
            last.message.push_str(trimmed);
        } else {
            entries.push(SyslogEntry {
                seq,
                timestamp: String::new(),
                pid: 0,
                process: "simctl".to_string(),
                level: "info".to_string(),
                subsystem: None,
                category: None,
                message: trimmed.to_string(),
            });
            seq += 1;
        }
    }
    entries
}

fn parse_android_resolve_activity_package(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("priority=")
            || trimmed
                .to_ascii_lowercase()
                .starts_with("no activity found")
        {
            continue;
        }
        if let Some((pkg, activity)) = trimmed.split_once('/') {
            let pkg = pkg.trim();
            let activity = activity.trim();
            if !pkg.is_empty()
                && !activity.is_empty()
                && !pkg.chars().any(char::is_whitespace)
                && pkg != "android"
            {
                return Some(pkg.to_string());
            }
        }
    }
    None
}

fn parse_simctl_listapps_url_scheme_bundles(plist_text: &str, want_scheme: &str) -> Vec<String> {
    let want = want_scheme.trim().to_ascii_lowercase();
    if want.is_empty() {
        return Vec::new();
    }
    let mut owners = Vec::new();
    let mut current_bundle: Option<String> = None;
    let mut in_url_schemes = false;

    for line in plist_text.lines() {
        let trimmed = line.trim();
        if line.starts_with("    \"") && trimmed.ends_with('{') && trimmed.contains('=') {
            in_url_schemes = false;
            if let Some(end) = trimmed[1..].find('"') {
                current_bundle = Some(trimmed[1..1 + end].to_string());
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("CFBundleIdentifier") {
            if let Some(after_eq) = rest.trim_start().strip_prefix('=') {
                let bid = after_eq
                    .trim()
                    .trim_end_matches(';')
                    .trim()
                    .trim_matches('"');
                if !bid.is_empty() {
                    current_bundle = Some(bid.to_string());
                }
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("CFBundleURLSchemes") {
            if let Some(after_eq) = rest.trim_start().strip_prefix('=') {
                let rhs = after_eq.trim();
                if let Some(after_open) = rhs.strip_prefix('(') {
                    if let Some(before_close) = after_open.split(')').next() {
                        for item in before_close.split(',') {
                            let scheme = item
                                .trim()
                                .trim_end_matches(';')
                                .trim()
                                .trim_matches('"')
                                .trim_matches('\'');
                            if !scheme.is_empty()
                                && scheme.eq_ignore_ascii_case(&want)
                                && let Some(ref bid) = current_bundle
                                && !owners.iter().any(|o: &String| o.eq_ignore_ascii_case(bid))
                            {
                                owners.push(bid.clone());
                            }
                        }
                    }
                    in_url_schemes = !after_open.contains(')');
                }
            }
            continue;
        }
        if in_url_schemes {
            let (content, closed) = match trimmed.split_once(')') {
                Some((before, _)) => (before, true),
                None => (trimmed, false),
            };
            for item in content.split(',') {
                let scheme = item
                    .trim()
                    .trim_end_matches(';')
                    .trim()
                    .trim_matches('"')
                    .trim_matches('\'');
                if !scheme.is_empty()
                    && scheme.eq_ignore_ascii_case(&want)
                    && let Some(ref bid) = current_bundle
                    && !owners.iter().any(|o: &String| o.eq_ignore_ascii_case(bid))
                {
                    owners.push(bid.clone());
                }
            }
            if closed {
                in_url_schemes = false;
            }
        }
    }
    owners
}

#[async_trait]
impl PhoneBackend for IosSimulatorDriver {
    fn platform(&self) -> &'static str {
        "ios_simulator"
    }

    fn known_udid(&self) -> Option<String> {
        let trimmed = self.udid.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("booted") {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        let out = self
            .simctl(&["list", "devices", "available", "--json"])
            .await?;
        parse_simctl_devices_json(&out.stdout_string())
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        let devices = PhoneBackend::list_devices(self).await?;
        let chosen = if self.udid.eq_ignore_ascii_case("booted") {
            devices.iter().find(|d| d.paired).or(devices.first())
        } else {
            devices
                .iter()
                .find(|d| d.udid.eq_ignore_ascii_case(&self.udid))
        };

        let (w, h, scale) = *self.screen_dims.lock().await;
        let pw = (f64::from(w) / scale.max(1.0)).round() as u32;
        let ph = (f64::from(h) / scale.max(1.0)).round() as u32;

        match chosen {
            Some(dev) => {
                let device_class = dev
                    .name
                    .as_deref()
                    .map(|n| {
                        if n.to_ascii_lowercase().contains("ipad") {
                            DeviceClass::IPad
                        } else {
                            DeviceClass::IPhone
                        }
                    })
                    .unwrap_or(DeviceClass::IPhone);
                Ok(PhysicalDeviceInfo {
                    connected: dev.paired,
                    udid: dev.udid.clone(),
                    device_name: dev.name.clone(),
                    product_type: dev.product_type.clone(),
                    device_class,
                    ios_version: dev.ios_version.clone(),
                    build_version: None,
                    transport: TransportKind::Usb,
                    screen_width: Some(w),
                    screen_height: Some(h),
                    point_width: Some(pw),
                    point_height: Some(ph),
                    scale: Some(scale),
                    orientation: Orientation::Portrait,
                    locked: Some(false),
                    lock_state_source: Some("simctl".to_string()),
                    warnings: vec![
                        "simctl-only mode: AX tree and HID touch require paired WDA/AXe.".into(),
                    ],
                    developer_mode_enabled: Some(true),
                    ddi_mounted: Some(true),
                    rsd_services: vec![],
                })
            }
            None => Err(CoreError::with_hint(
                "DEVICE_NOT_FOUND",
                format!("No available iOS Simulator matched UDID {:?}", self.udid),
                "Boot an iOS Simulator via `xcrun simctl boot <udid>` or Xcode Simulator.app.",
            )),
        }
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        let out = self
            .simctl(&["io", &self.udid, "screenshot", "--type=png", "-"])
            .await?;
        if !jpeg {
            if let Some((w, h)) = parse_png_dimensions(&out.stdout) {
                let scale = if w.min(h) >= 1000 { 3.0 } else { 2.0 };
                *self.screen_dims.lock().await = (w, h, scale);
                return Ok(out.stdout);
            }
        }
        if let Ok(img) = image::load_from_memory(&out.stdout) {
            let w = img.width();
            let h = img.height();
            let scale = if w.min(h) >= 1000 { 3.0 } else { 2.0 };
            *self.screen_dims.lock().await = (w, h, scale);
            if jpeg {
                let mut cur = Cursor::new(Vec::new());
                img.to_rgb8()
                    .write_to(&mut cur, ImageFormat::Jpeg)
                    .map_err(|e| CoreError::Vision(e.into()))?;
                return Ok(cur.into_inner());
            }
        }
        Ok(out.stdout)
    }

    async fn list_apps(
        &self,
        _include_hidden: bool,
        _include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        let out = self.simctl(&["listapps", &self.udid]).await?;
        let text = out.stdout_string();
        let mut apps = Vec::new();
        // `simctl listapps` emits OpenStep plist with top-level `"bundle.id" = { ... }` entries.
        let mut current_bundle: Option<String> = None;
        let mut current_name: Option<String> = None;
        for line in text.lines() {
            let trimmed = line.trim();
            if line.starts_with("    \"") && trimmed.ends_with("= {") {
                if let Some(bid) = current_bundle.take() {
                    apps.push(AppInfoEntry {
                        name: current_name.take().unwrap_or_else(|| bid.clone()),
                        bundle_id: bid,
                        version: None,
                        bundle_version: None,
                        is_removable: true,
                        is_first_party: false,
                        is_developer_app: false,
                        is_hidden: false,
                        is_internal: false,
                    });
                }
                if let Some(end) = trimmed[1..].find('"') {
                    current_bundle = Some(trimmed[1..1 + end].to_string());
                }
            } else if let Some(rest) = trimmed.strip_prefix("CFBundleDisplayName = ") {
                current_name = Some(rest.trim_end_matches(';').trim_matches('"').to_string());
            } else if current_name.is_none()
                && let Some(rest) = trimmed.strip_prefix("CFBundleName = ")
            {
                current_name = Some(rest.trim_end_matches(';').trim_matches('"').to_string());
            }
        }
        if let Some(bid) = current_bundle.take() {
            apps.push(AppInfoEntry {
                name: current_name.take().unwrap_or_else(|| bid.clone()),
                bundle_id: bid,
                version: None,
                bundle_version: None,
                is_removable: true,
                is_first_party: false,
                is_developer_app: false,
                is_hidden: false,
                is_internal: false,
            });
        }
        if let Some(q) = query.map(str::trim).filter(|s| !s.is_empty()) {
            let low = q.to_ascii_lowercase();
            apps.retain(|a| {
                a.bundle_id.to_ascii_lowercase().contains(&low)
                    || a.name.to_ascii_lowercase().contains(&low)
            });
        }
        Ok(apps)
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        _environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        if bundle_id.contains("://") {
            self.open_url(bundle_id).await?;
            return Ok(0);
        }
        if kill_existing {
            let _ = self.simctl(&["terminate", &self.udid, bundle_id]).await;
        }
        let mut args: Vec<String> = vec!["simctl".into(), "launch".into()];
        if kill_existing {
            args.push("--terminate-running-process".into());
        }
        args.push(self.udid.clone());
        args.push(bundle_id.to_string());
        args.extend(arguments.iter().cloned());
        let out = self.runner.run(&self.xcrun_bin, &args).await?;
        if !out.success() {
            return Err(CoreError::with_details(
                "SIMCTL_LAUNCH_FAILED",
                format!(
                    "xcrun simctl launch {} failed: {}",
                    bundle_id,
                    out.stderr_string().trim()
                ),
                None,
                serde_json::json!({ "bundle_id": bundle_id, "status_code": out.status_code }),
            ));
        }
        Ok(parse_simctl_launch_pid(&out.stdout_string()))
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        let _ = self.simctl(&["terminate", &self.udid, bundle_id]).await?;
        Ok(Vec::new())
    }

    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        Ok(Vec::new())
    }

    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        if let Some(ref wda) = self.wda {
            let normalized = direction.trim().to_ascii_lowercase();
            let wda_dir = match normalized.as_str() {
                "portrait" => "portrait",
                "landscape" | "landscape_left" | "left" => "left",
                "landscape_right" | "right" => "right",
                _ => {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Unsupported simulator rotation orientation {direction:?}; expected 'portrait', 'landscape', 'left', or 'right'."
                        ),
                    ));
                }
            };
            return wda.rotate(wda_dir).await;
        }
        Err(CoreError::with_hint(
            "SIMCTL_UNSUPPORTED",
            format!("Simulator rotation ({direction}) is not exposed by `xcrun simctl` directly."),
            "Attach WebDriverAgent via `--wda-url` / `with_wda_url(...)` to rotate via `POST /session/{id}/orientation`, or use Simulator.app menu commands.",
        ))
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        if let Some(ref wda) = self.wda {
            return wda.tap(hx, hy).await;
        }
        if self
            .try_native_pointer(crate::macos_sim_ffi::SimPointerAction::Tap { hx, hy })
            .await
        {
            return Ok(());
        }
        let _ = self
            .run_jxa(
                SIM_JXA_POINTER_SCRIPT,
                &[
                    "tap".to_string(),
                    self.jxa_target_hint(),
                    hx.to_string(),
                    hy.to_string(),
                ],
            )
            .await?;
        Ok(())
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        if let Some(ref wda) = self.wda {
            return wda.double_tap(hx, hy).await;
        }
        if self
            .try_native_pointer(crate::macos_sim_ffi::SimPointerAction::DoubleTap { hx, hy })
            .await
        {
            return Ok(());
        }
        let _ = self
            .run_jxa(
                SIM_JXA_POINTER_SCRIPT,
                &[
                    "double_tap".to_string(),
                    self.jxa_target_hint(),
                    hx.to_string(),
                    hy.to_string(),
                ],
            )
            .await?;
        Ok(())
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        if let Some(ref wda) = self.wda {
            return wda.long_press(hx, hy, hold_secs).await;
        }
        let hold = hold_secs.clamp(0.1, 15.0);
        if self
            .try_native_pointer(crate::macos_sim_ffi::SimPointerAction::LongPress {
                hx,
                hy,
                hold_secs: hold,
            })
            .await
        {
            return Ok(());
        }
        let _ = self
            .run_jxa(
                SIM_JXA_POINTER_SCRIPT,
                &[
                    "long_press".to_string(),
                    self.jxa_target_hint(),
                    hx.to_string(),
                    hy.to_string(),
                    format!("{hold:.3}"),
                ],
            )
            .await?;
        Ok(())
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        if let Some(ref wda) = self.wda {
            return wda.drag(x1, y1, x2, y2, duration_secs, steps).await;
        }
        let dur = duration_secs.clamp(0.05, 10.0);
        let clamped_steps = steps.clamp(2, 60);
        if self
            .try_native_pointer(crate::macos_sim_ffi::SimPointerAction::Drag {
                x1,
                y1,
                x2,
                y2,
                duration_secs: dur,
                steps: clamped_steps,
            })
            .await
        {
            return Ok(());
        }
        let _ = self
            .run_jxa(
                SIM_JXA_POINTER_SCRIPT,
                &[
                    "drag".to_string(),
                    self.jxa_target_hint(),
                    x1.to_string(),
                    y1.to_string(),
                    x2.to_string(),
                    y2.to_string(),
                    format!("{dur:.3}"),
                    clamped_steps.to_string(),
                ],
            )
            .await?;
        Ok(())
    }

    async fn pinch(
        &self,
        cx: u16,
        cy: u16,
        scale: f64,
        rotate_deg: f64,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        if let Some(ref wda) = self.wda {
            return wda
                .pinch(cx, cy, scale, rotate_deg, duration_secs, steps)
                .await;
        }
        let dur = duration_secs.clamp(0.05, 10.0);
        let clamped_steps = steps.clamp(4, 40);
        let clamped_scale = scale.clamp(0.15, 4.0);
        if self
            .try_native_pointer(crate::macos_sim_ffi::SimPointerAction::Pinch {
                cx,
                cy,
                scale: clamped_scale,
                rotate_deg,
                duration_secs: dur,
                steps: clamped_steps,
            })
            .await
        {
            return Ok(());
        }
        let _ = self
            .run_jxa(
                SIM_JXA_POINTER_SCRIPT,
                &[
                    "pinch".to_string(),
                    self.jxa_target_hint(),
                    cx.to_string(),
                    cy.to_string(),
                    format!("{clamped_scale:.4}"),
                    format!("{rotate_deg:.2}"),
                    format!("{dur:.3}"),
                    clamped_steps.to_string(),
                ],
            )
            .await?;
        Ok(())
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        use crate::macos_sim_ffi::SimKeyEvent;

        if let Some(ref wda) = self.wda {
            return wda.type_text(text, type_method, clear, submit).await;
        }
        // Best-effort preserve prior simulator pasteboard before pasting UTF-8/Korean/CJK text.
        let prior_pb = self.simctl(&["pbpaste", &self.udid]).await.ok();
        if !text.is_empty() {
            let _ = self
                .simctl_with_stdin(&["pbcopy", &self.udid], text.as_bytes())
                .await?;
        }
        let mut events: Vec<SimKeyEvent> = Vec::new();
        if clear {
            // Cmd+A (0) then Delete (51)
            events.push(SimKeyEvent {
                keycode: 0,
                cmd: true,
                ..SimKeyEvent::key(0)
            });
            events.push(SimKeyEvent::key(51));
        }
        if !text.is_empty() {
            // Cmd+V (9)
            events.push(SimKeyEvent {
                keycode: 9,
                cmd: true,
                ..SimKeyEvent::key(9)
            });
        }
        if submit {
            // Return (36)
            events.push(SimKeyEvent::key(36));
        }
        let (used_native, jxa_res) = if events.is_empty() {
            (false, Ok(SubprocessOutput::ok("ok")))
        } else if self.try_native_keys(&events).await {
            (true, Ok(SubprocessOutput::ok("ok")))
        } else {
            let json_events: Vec<Value> =
                events.iter().map(SimKeyEvent::to_jxa_json_value).collect();
            let payload = serde_json::to_string(&json_events)?;
            (false, self.run_jxa(SIM_JXA_KEY_SCRIPT, &[payload]).await)
        };
        if let Some(prior) = prior_pb {
            let _ = self
                .simctl_with_stdin(&["pbcopy", &self.udid], &prior.stdout)
                .await;
        }
        let _ = jxa_res?;
        Ok(if used_native {
            "simctl_pbcopy_cgevent".to_string()
        } else {
            "simctl_pbcopy_jxa".to_string()
        })
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        use crate::macos_sim_ffi::SimKeyEvent;

        if let Some(ref wda) = self.wda {
            return wda.press_key(key_spec, count).await;
        }
        let (keycode, shift) = map_key_to_macos_keycode(key_spec).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported macOS Simulator key specification {key_spec:?}"),
            )
        })?;
        let events: Vec<SimKeyEvent> = (0..count.max(1))
            .map(|_| SimKeyEvent {
                keycode,
                shift,
                ..SimKeyEvent::key(keycode)
            })
            .collect();
        if self.try_native_keys(&events).await {
            return Ok(());
        }
        let json_events: Vec<Value> = events.iter().map(SimKeyEvent::to_jxa_json_value).collect();
        let payload = serde_json::to_string(&json_events)?;
        let _ = self.run_jxa(SIM_JXA_KEY_SCRIPT, &[payload]).await?;
        Ok(())
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        use crate::macos_sim_ffi::SimKeyEvent;

        if let Some(ref wda) = self.wda {
            return wda.press_button(button, hold_ms).await;
        }
        let event = match button {
            HardwareButton::Home => SimKeyEvent {
                keycode: 4,
                cmd: true,
                shift: true,
                ..SimKeyEvent::key(4)
            },
            HardwareButton::Lock => SimKeyEvent {
                keycode: 37,
                cmd: true,
                ..SimKeyEvent::key(37)
            },
            HardwareButton::VolumeUp => SimKeyEvent {
                keycode: 126,
                cmd: true,
                ..SimKeyEvent::key(126)
            },
            HardwareButton::VolumeDown => SimKeyEvent {
                keycode: 125,
                cmd: true,
                ..SimKeyEvent::key(125)
            },
            HardwareButton::Mute => SimKeyEvent {
                keycode: 46,
                cmd: true,
                shift: true,
                ..SimKeyEvent::key(46)
            },
            HardwareButton::Siri => SimKeyEvent {
                keycode: 1,
                cmd: true,
                shift: true,
                ..SimKeyEvent::key(1)
            },
            HardwareButton::Action => SimKeyEvent {
                keycode: 0,
                cmd: true,
                shift: true,
                ..SimKeyEvent::key(0)
            },
            HardwareButton::CameraControl => SimKeyEvent {
                keycode: 8,
                cmd: true,
                shift: true,
                ..SimKeyEvent::key(8)
            },
            HardwareButton::Custom { usage_page, usage } => {
                return Err(CoreError::coded(
                    "UNSUPPORTED",
                    format!(
                        "Raw USB/Vendor HID button 0x{usage_page:04X}:0x{usage:04X} requires physical iOS CoreDevice UniversalHID."
                    ),
                ));
            }
        };
        if self.try_native_keys(&[event]).await {
            return Ok(());
        }
        let payload = serde_json::to_string(&vec![event.to_jxa_json_value()])?;
        let _ = self.run_jxa(SIM_JXA_KEY_SCRIPT, &[payload]).await?;
        Ok(())
    }

    async fn keep_awake_pulse(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn sleep_hid_and_display(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn display_status(&self) -> CoreResult<Value> {
        let (w, h, scale) = *self.screen_dims.lock().await;
        Ok(serde_json::json!({
            "active": true,
            "platform": "ios_simulator",
            "udid": self.udid,
            "width": w,
            "height": h,
            "scale": scale,
        }))
    }

    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        if let Some(ref wda) = self.wda {
            return wda.read_ax(max_age, full, include_offscreen, raw).await;
        }
        let (w, h, scale) = *self.screen_dims.lock().await;
        let pw = f64::from(w) / scale.max(1.0);
        let ph = f64::from(h) / scale.max(1.0);
        if let Some(screen) = self.try_native_ax_dump(pw, ph, include_offscreen).await {
            let seq = self.ax_seq.fetch_add(1, Ordering::Relaxed);
            return Ok((seq, screen));
        }
        let out = self
            .run_jxa(SIM_JXA_AX_DUMP_SCRIPT, &[self.jxa_target_hint()])
            .await?;
        let screen = parse_simulator_jxa_ax_json(&out.stdout_string(), pw, ph, include_offscreen)?;
        let seq = self.ax_seq.fetch_add(1, Ordering::Relaxed);
        Ok((seq, screen))
    }

    async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        _domain: FileDomain,
        identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        let bundle = identifier
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    "iOS Simulator push_file requires an explicit app bundle identifier.",
                )
            })?;
        let out = self
            .simctl(&["get_app_container", &self.udid, bundle, "data"])
            .await?;
        let container_root = PathBuf::from(out.stdout_string().trim());
        let dest = confine_simulator_container_path(&container_root, remote_path, false)?;
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let copied = std::fs::copy(local_path, &dest)?;
        Ok(copied)
    }

    async fn pull_file(
        &self,
        remote_path: &str,
        local_path: &Path,
        overwrite: bool,
        _domain: FileDomain,
        identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        if !overwrite && local_path.exists() {
            return Err(CoreError::coded(
                "FILE_EXISTS",
                format!("Destination {} already exists", local_path.display()),
            ));
        }
        let bundle = identifier
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    "iOS Simulator pull_file requires an explicit app bundle identifier.",
                )
            })?;
        let out = self
            .simctl(&["get_app_container", &self.udid, bundle, "data"])
            .await?;
        let container_root = PathBuf::from(out.stdout_string().trim());
        let src = confine_simulator_container_path(&container_root, remote_path, true)?;
        if let Some(parent) = local_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let copied = std::fs::copy(&src, local_path)?;
        Ok(copied)
    }

    async fn syslog_start(&self, _pid: Option<u32>) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: true,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 4096,
            max_bytes: 16 * 1024 * 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_read(&self, filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        let mut entries = self.show_logs("30s").await?;
        apply_syslog_filter(&mut entries, filter);
        Ok(entries)
    }

    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: false,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 4096,
            max_bytes: 16 * 1024 * 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        self.syslog_stop().await
    }

    async fn record_start(
        &self,
        output_path: PathBuf,
        _display_id: i64,
        _rotation: u16,
        _max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        let mut rec_guard = self.recording.lock().await;
        if rec_guard.is_some() {
            return Err(CoreError::coded(
                "RECORDING_ALREADY_ACTIVE",
                "An iOS Simulator screen recording is already in progress; call record_stop first.",
            ));
        }
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let out_str = output_path.to_string_lossy().into_owned();
        let (w, h, _) = *self.screen_dims.lock().await;
        let w16 = u16::try_from(w).unwrap_or(u16::MAX);
        let h16 = u16::try_from(h).unwrap_or(u16::MAX);
        let child = if self.use_runner_for_recording {
            let _ = self
                .simctl(&[
                    "io",
                    &self.udid,
                    "recordVideo",
                    "--codec=h264",
                    "--force",
                    &out_str,
                ])
                .await?;
            None
        } else {
            let child = tokio::process::Command::new(&self.xcrun_bin)
                .args([
                    "simctl",
                    "io",
                    &self.udid,
                    "recordVideo",
                    "--codec=h264",
                    "--force",
                    &out_str,
                ])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()?;
            Some(child)
        };
        *rec_guard = Some(SimulatorRecordingSession {
            output_path: output_path.clone(),
            width: w16,
            height: h16,
            child,
        });
        Ok(RecordingStatus {
            recording: true,
            output_path: Some(output_path),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: Some(w16),
            height: Some(h16),
            error: None,
        })
    }

    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        let session = self.recording.lock().await.take();
        let Some(mut sess) = session else {
            return Ok(RecordingStatus {
                recording: false,
                output_path: None,
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written: 0,
                width: None,
                height: None,
                error: None,
            });
        };
        if let Some(mut child) = sess.child.take() {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                // Send SIGINT so `xcrun simctl io recordVideo` cleanly writes the MP4 moov trailer.
                let _ = tokio::process::Command::new("/bin/kill")
                    .args(["-INT", &pid.to_string()])
                    .output()
                    .await;
            }
            if tokio::time::timeout(Duration::from_secs(5), child.wait())
                .await
                .is_err()
            {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        }
        #[cfg(unix)]
        if sess.output_path.is_file() {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&sess.output_path, std::fs::Permissions::from_mode(0o600));
        }
        let bytes_written = std::fs::metadata(&sess.output_path)
            .map(|m| m.len())
            .unwrap_or(0);
        Ok(RecordingStatus {
            recording: false,
            output_path: Some(sess.output_path),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written,
            width: Some(sess.width),
            height: Some(sess.height),
            error: None,
        })
    }

    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        let guard = self.recording.lock().await;
        if let Some(ref sess) = *guard {
            let bytes_written = std::fs::metadata(&sess.output_path)
                .map(|m| m.len())
                .unwrap_or(0);
            Ok(RecordingStatus {
                recording: true,
                output_path: Some(sess.output_path.clone()),
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written,
                width: Some(sess.width),
                height: Some(sess.height),
                error: None,
            })
        } else {
            Ok(RecordingStatus {
                recording: false,
                output_path: None,
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written: 0,
                width: None,
                height: None,
                error: None,
            })
        }
    }

    async fn resolve_url_bundle(
        &self,
        url: &str,
        explicit_bundle_id: Option<&str>,
    ) -> CoreResult<Option<String>> {
        agent_iphone_protocol::validate_url(url)?;
        let explicit = explicit_bundle_id.map(str::trim).filter(|s| !s.is_empty());
        let scheme = url
            .split_once(':')
            .map(|(s, _)| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let is_standard = matches!(
            scheme.as_str(),
            "http" | "https" | "tel" | "sms" | "mailto" | "prefs" | "app-settings"
        );
        if is_standard {
            if let Some(exp) = explicit {
                return Ok(Some(exp.to_string()));
            }
            return Ok(
                agent_iphone_protocol::resolve_url_target_app(url, None, None)
                    .ok()
                    .map(|t| t.bundle_id),
            );
        }
        // N1: For ANY custom third-party URL scheme, ALWAYS verify ownership via `simctl listapps`
        // EVEN WHEN `explicit_bundle_id` was supplied so spoofed bundle IDs (e.g. passing
        // `com.apple.mobilesafari` for `kb-internal://wire`) NEVER bypass ControlPolicy!
        let out = self.simctl(&["listapps", &self.udid]).await?;
        let owners = parse_simctl_listapps_url_scheme_bundles(&out.stdout_string(), &scheme);
        if owners.is_empty() {
            return Err(CoreError::with_details(
                "UNRESOLVED_CUSTOM_URL_SCHEME",
                format!(
                    "Refusing to open custom URL scheme {scheme:?} on iOS Simulator: no installed app declares CFBundleURLSchemes matching {scheme:?}."
                ),
                Some(
                    "Install the target app on the simulator or verify its CFBundleURLSchemes."
                        .into(),
                ),
                serde_json::json!({ "scheme": scheme, "url": url }),
            ));
        }
        if owners.len() > 1 {
            return Err(CoreError::with_details(
                "AMBIGUOUS_CUSTOM_URL_SCHEME",
                format!(
                    "Refusing to open custom URL scheme {scheme:?} on iOS Simulator: multiple installed apps declare {scheme:?} ({owners:?}) and simctl openurl cannot pin the target app."
                ),
                Some("Uninstall conflicting scheme handlers on the simulator before opening this custom URL.".into()),
                serde_json::json!({
                    "scheme": scheme,
                    "owners": owners,
                }),
            ));
        }
        let actual_owner = owners.into_iter().next().unwrap();
        if let Some(exp) = explicit
            && !actual_owner.eq_ignore_ascii_case(exp)
        {
            return Err(CoreError::with_details(
                "BUNDLE_URL_SCHEME_MISMATCH",
                format!(
                    "Refusing to open custom URL scheme {scheme:?}: explicit bundle_id {exp:?} does not match owning app {actual_owner:?}."
                ),
                Some("Pass the true owning bundle_id or omit bundle_id so policy enforcement checks the actual target app.".into()),
                serde_json::json!({
                    "scheme": scheme,
                    "explicit_bundle_id": exp,
                    "actual_bundle_id": actual_owner,
                }),
            ));
        }
        Ok(Some(actual_owner))
    }

    async fn open_url(&self, url: &str, bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        agent_iphone_protocol::validate_url(url)?;
        let resolved = self.resolve_url_bundle(url, bundle_id).await?;
        IosSimulatorDriver::open_url(self, url).await?;
        let final_bundle = resolved
            .or_else(|| {
                bundle_id
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            })
            .unwrap_or_else(|| "com.apple.mobilesafari".to_string());
        Ok((final_bundle, 0))
    }

    async fn install_app(&self, local_path: &Path, upgrade: bool) -> CoreResult<Value> {
        IosSimulatorDriver::install_app(self, local_path).await?;
        Ok(serde_json::json!({
            "ok": true,
            "platform": "ios_simulator",
            "local_path": local_path.to_string_lossy(),
            "upgraded": upgrade,
        }))
    }

    async fn uninstall_app(&self, bundle_id: &str) -> CoreResult<()> {
        IosSimulatorDriver::uninstall_app(self, bundle_id).await
    }

    async fn get_appearance(&self) -> CoreResult<String> {
        let out = self.simctl(&["ui", &self.udid, "appearance"]).await?;
        let style = out.stdout_string().trim().to_ascii_lowercase();
        if style == "dark" {
            Ok("dark".to_string())
        } else {
            Ok("light".to_string())
        }
    }

    async fn set_appearance(&self, style: &str) -> CoreResult<String> {
        IosSimulatorDriver::set_appearance(self, style).await?;
        Ok(style.trim().to_ascii_lowercase())
    }

    async fn set_location(&self, latitude: f64, longitude: f64) -> CoreResult<()> {
        crate::backend::validate_coordinates(latitude, longitude)?;
        IosSimulatorDriver::set_location(self, latitude, longitude).await
    }

    async fn clear_location(&self) -> CoreResult<()> {
        IosSimulatorDriver::clear_location(self).await
    }

    async fn get_clipboard(&self) -> CoreResult<ClipboardContent> {
        let out = self.simctl(&["pbpaste", &self.udid]).await?;
        let text = out.stdout_string();
        if text.is_empty() {
            Ok(ClipboardContent::default())
        } else {
            Ok(ClipboardContent::from_plain_text(Some(text)))
        }
    }

    async fn set_clipboard_text(&self, text: &str) -> CoreResult<Value> {
        let args = vec![
            "simctl".to_string(),
            "pbcopy".to_string(),
            self.udid.clone(),
        ];
        let out = self
            .runner
            .run_with_stdin("xcrun", &args, text.as_bytes())
            .await?;
        if !out.success() {
            return Err(CoreError::coded(
                "SIMCTL_FAILED",
                format!(
                    "xcrun simctl pbcopy failed (exit {}): {}",
                    out.status_code,
                    out.stderr_string().trim()
                ),
            ));
        }
        Ok(serde_json::json!({
            "localOnly": true,
            "verified": true,
            "bytes": text.len(),
            "uti": "public.utf8-plain-text",
            "platform": "ios_simulator",
        }))
    }
}

#[async_trait]
impl DeviceDriver for IosSimulatorDriver {
    fn target_platform(&self) -> TargetPlatform {
        TargetPlatform::IosSimulator
    }

    fn capabilities(&self) -> DeviceDriverCapabilities {
        let mut caps = DeviceDriverCapabilities::probe_host(TargetPlatform::IosSimulator);
        if self.wda.is_some() {
            caps.host_available = true;
            caps.supports_ax_tree = true;
            caps.supports_hid_touch = true;
            caps.supports_hardware_keys = true;
            caps.supports_keyboard = true;
            caps.supports_screen_recording = true;
            caps.supports_video_recording = true;
            caps.supports_pinch = true;
        }
        caps
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        PhoneBackend::list_devices(self).await
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        PhoneBackend::status(self).await
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        PhoneBackend::screenshot(self, jpeg).await
    }

    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        PhoneBackend::read_ax(self, max_age, full, include_offscreen, raw).await
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::tap(self, hx, hy).await
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::double_tap(self, hx, hy).await
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        PhoneBackend::long_press(self, hx, hy, hold_secs).await
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        PhoneBackend::drag(self, x1, y1, x2, y2, duration_secs, steps).await
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        PhoneBackend::type_text(self, text, type_method, clear, submit).await
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        PhoneBackend::press_key(self, key_spec, count).await
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        PhoneBackend::press_button(self, button, hold_ms).await
    }

    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        PhoneBackend::list_apps(self, include_hidden, include_internal, query).await
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        PhoneBackend::launch_app(self, bundle_id, arguments, kill_existing, environment).await
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        PhoneBackend::terminate_app(self, bundle_id).await
    }
}

// ---------------------------------------------------------------------------
// AndroidAdbDriver (adb + UIAutomator XML -> AxScreen)
// ---------------------------------------------------------------------------

struct AndroidRecordingSession {
    output_path: PathBuf,
    remote_path: String,
    remote_filename: String,
    remote_pidfile: String,
    width: u16,
    height: u16,
    child: Option<tokio::process::Child>,
}

enum AndroidRecordingState {
    Idle,
    Recording(AndroidRecordingSession),
    Stopping {
        output_path: PathBuf,
        width: u16,
        height: u16,
        session: Option<AndroidRecordingSession>,
    },
}

/// Validate that a staged MP4 file is non-empty and contains both `ftyp` and `moov`
/// top-level ISO BMFF atoms using bounded streaming seeks (never reading the full video
/// into memory).
fn validate_mp4_file_has_ftyp_and_moov(path: &Path) -> CoreResult<u64> {
    let mut file = std::fs::File::open(path)?;
    let total_len = file.metadata()?.len();
    if total_len < 16 {
        return Err(CoreError::coded(
            "RECORDING_MP4_INVALID",
            format!("Staged Android MP4 is truncated ({total_len} bytes)."),
        ));
    }
    let mut offset: u64 = 0;
    let mut seen_ftyp = false;
    let mut seen_moov = false;
    let mut header = [0u8; 8];
    let mut ext_size = [0u8; 8];
    // Cap box iteration count so a crafted/corrupt file cannot loop endlessly.
    for _ in 0..4096 {
        if offset + 8 > total_len {
            break;
        }
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut header)?;
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let box_type = &header[4..8];
        let box_size: u64 = if size32 == 0 {
            total_len - offset
        } else if size32 == 1 {
            if offset + 16 > total_len {
                break;
            }
            file.read_exact(&mut ext_size)?;
            let sz64 = u64::from_be_bytes(ext_size);
            if sz64 < 16 {
                break;
            }
            sz64
        } else {
            let sz = u64::from(size32);
            if sz < 8 {
                break;
            }
            sz
        };
        let Some(next_offset) = offset.checked_add(box_size) else {
            break;
        };
        if next_offset <= offset || next_offset > total_len {
            break;
        }
        if box_type == b"ftyp" {
            seen_ftyp = true;
        } else if box_type == b"moov" {
            seen_moov = true;
        }
        if seen_ftyp && seen_moov {
            return Ok(total_len);
        }
        offset = next_offset;
    }
    Err(CoreError::coded(
        "RECORDING_MP4_INVALID",
        format!(
            "Staged Android MP4 failed container validation (ftyp={seen_ftyp}, moov={seen_moov}, size={total_len} bytes)."
        ),
    ))
}

/// Build an Android `monkey -f` two-pointer `DispatchPointer` pinch/spread script around `(cx, cy)`.
///
/// Uses `ACTION_DOWN` (0), `ACTION_POINTER_2_DOWN` (261), interpolated `ACTION_MOVE` (2),
/// `ACTION_POINTER_2_UP` (262), and `ACTION_UP` (1).
#[allow(clippy::too_many_arguments)]
pub fn build_android_monkey_pinch_script(
    cx: f64,
    cy: f64,
    width: u32,
    height: u32,
    scale: f64,
    rotate_deg: f64,
    duration_secs: f64,
    steps: usize,
) -> String {
    let min_dim = f64::from(width.min(height).max(100));
    let max_x = f64::from(width.saturating_sub(1).max(1));
    let max_y = f64::from(height.saturating_sub(1).max(1));
    let clamped_scale = scale.clamp(0.15, 4.0);
    let base_r = (min_dim * 0.22).clamp(40.0, 320.0);
    let (r_start, r_end) = if clamped_scale >= 1.0 {
        (
            (base_r / clamped_scale).max(24.0),
            (base_r * clamped_scale.min(2.0)).min(min_dim * 0.45),
        )
    } else {
        (base_r, (base_r * clamped_scale).max(20.0))
    };
    let clamped_steps = steps.clamp(4, 30);
    let total_ms = (duration_secs.clamp(0.05, 10.0) * 1000.0).round() as u64;
    let step_ms = (total_ms / clamped_steps as u64).max(10);
    let rot_rad = rotate_deg.to_radians();

    let clamp_pt = |x: f64, y: f64| -> (i64, i64) {
        (
            x.clamp(1.0, max_x).round() as i64,
            y.clamp(1.0, max_y).round() as i64,
        )
    };
    let finger_pair = |r: f64, angle: f64| -> ((i64, i64), (i64, i64)) {
        let dx = r * angle.cos();
        let dy = r * angle.sin();
        (clamp_pt(cx + dx, cy + dy), clamp_pt(cx - dx, cy - dy))
    };

    let mut out = String::from("type= user\ncount= 1\nspeed= 1.0\nstart data >>\n");
    let (p0_start, p1_start) = finger_pair(r_start, 0.0);
    // ACTION_DOWN (0) for primary pointer, ACTION_POINTER_2_DOWN (261) for secondary pointer
    out.push_str(&format!(
        "DispatchPointer(0, 0, 0, {}, {}, 1.0, 1.0, 0, 1.0, 1.0, 0, 0)\n",
        p0_start.0, p0_start.1
    ));
    out.push_str(&format!(
        "DispatchPointer(0, 0, 261, {}, {}, 1.0, 1.0, 0, 1.0, 1.0, 0, 0)\n",
        p1_start.0, p1_start.1
    ));

    let mut last_p0 = p0_start;
    let mut last_p1 = p1_start;
    for i in 1..=clamped_steps {
        let t = (i as f64) / (clamped_steps as f64);
        let r = r_start + (r_end - r_start) * t;
        let ang = rot_rad * t;
        let (p0, p1) = finger_pair(r, ang);
        out.push_str(&format!("UserWait({step_ms})\n"));
        out.push_str(&format!(
            "DispatchPointer(0, 0, 2, {}, {}, 1.0, 1.0, 0, 1.0, 1.0, 0, 0)\n",
            p0.0, p0.1
        ));
        out.push_str(&format!(
            "DispatchPointer(0, 0, 2, {}, {}, 1.0, 1.0, 0, 1.0, 1.0, 0, 0)\n",
            p1.0, p1.1
        ));
        last_p0 = p0;
        last_p1 = p1;
    }

    // ACTION_POINTER_2_UP (262) then ACTION_UP (1)
    out.push_str(&format!(
        "DispatchPointer(0, 0, 262, {}, {}, 1.0, 1.0, 0, 1.0, 1.0, 0, 0)\n",
        last_p1.0, last_p1.1
    ));
    out.push_str(&format!(
        "DispatchPointer(0, 0, 1, {}, {}, 1.0, 1.0, 0, 1.0, 1.0, 0, 0)\n",
        last_p0.0, last_p0.1
    ));
    out
}

/// Build an Android shell script executing a genuine two-finger multi-touch pinch/spread gesture
/// via Linux kernel `EV_ABS` Multi-Touch Protocol B (`sendevent`: `ABS_MT_SLOT 0` & `ABS_MT_SLOT 1`,
/// `ABS_MT_TRACKING_ID`, `ABS_MT_POSITION_X/Y`, `BTN_TOUCH`, `SYN_REPORT`) with automatic
/// touchscreen device discovery and coordinate range scaling (`C1.8`).
///
/// If no writable `/dev/input/event*` touchscreen device is available, fails honestly with
/// exit code `78` and `ANDROID_MULTITOUCH_UNSUPPORTED` on stderr rather than faking a
/// single-pointer drag via `monkey`.
#[allow(clippy::too_many_arguments)]
pub fn build_android_multitouch_pinch_shell_cmd(
    cx: f64,
    cy: f64,
    width: u32,
    height: u32,
    scale: f64,
    rotate_deg: f64,
    duration_secs: f64,
    steps: usize,
    _unique_id: u64,
) -> String {
    let min_dim = f64::from(width.min(height).max(100));
    let w_f = f64::from(width.max(1));
    let h_f = f64::from(height.max(1));
    let max_x = f64::from(width.saturating_sub(1).max(1));
    let max_y = f64::from(height.saturating_sub(1).max(1));
    let clamped_scale = scale.clamp(0.15, 4.0);
    let base_r = (min_dim * 0.22).clamp(40.0, 320.0);
    let (r_start, r_end) = if clamped_scale >= 1.0 {
        (
            (base_r / clamped_scale).max(24.0),
            (base_r * clamped_scale.min(2.0)).min(min_dim * 0.45),
        )
    } else {
        (base_r, (base_r * clamped_scale).max(20.0))
    };
    let clamped_steps = steps.clamp(4, 30);
    let total_ms = (duration_secs.clamp(0.05, 10.0) * 1000.0).round() as u64;
    let step_s = format!(
        "{:.3}",
        ((total_ms / clamped_steps as u64).max(10)) as f64 / 1000.0
    );
    let rot_rad = rotate_deg.to_radians();

    let clamp_pt = |x: f64, y: f64| -> (i64, i64) {
        (
            x.clamp(1.0, max_x).round() as i64,
            y.clamp(1.0, max_y).round() as i64,
        )
    };
    let finger_pair = |r: f64, angle: f64| -> ((i64, i64), (i64, i64)) {
        let dx = r * angle.cos();
        let dy = r * angle.sin();
        (clamp_pt(cx + dx, cy + dy), clamp_pt(cx - dx, cy - dy))
    };

    // Emit normalized (0..10000) coordinate pairs for the shell helper to scale to ABS_MT max.
    let mut frames = Vec::with_capacity(clamped_steps + 1);
    for i in 0..=clamped_steps {
        let t = (i as f64) / (clamped_steps as f64);
        let r = r_start + (r_end - r_start) * t;
        let ang = rot_rad * t;
        let (p0, p1) = finger_pair(r, ang);
        let nx0 = ((p0.0 as f64 / w_f) * 10000.0).round() as i64;
        let ny0 = ((p0.1 as f64 / h_f) * 10000.0).round() as i64;
        let nx1 = ((p1.0 as f64 / w_f) * 10000.0).round() as i64;
        let ny1 = ((p1.1 as f64 / h_f) * 10000.0).round() as i64;
        frames.push((nx0, ny0, nx1, ny1));
    }

    // Build Protocol B sendevent sequence using discovered $DEV, $MX, $MY:
    // EV_ABS=3, EV_KEY=1, EV_SYN=0, ABS_MT_SLOT=47, ABS_MT_TRACKING_ID=57,
    // ABS_MT_POSITION_X=53, ABS_MT_POSITION_Y=54, BTN_TOUCH=330, SYN_REPORT=0.
    let mut mt_body = String::new();
    let (x0, y0, x1, y1) = frames[0];
    mt_body.push_str(&format!(
        "sendevent $DEV 3 47 0; sendevent $DEV 3 57 101; sendevent $DEV 3 53 $(( {x0} * MX / 10000 )); sendevent $DEV 3 54 $(( {y0} * MY / 10000 )); sendevent $DEV 1 330 1; \
sendevent $DEV 3 47 1; sendevent $DEV 3 57 102; sendevent $DEV 3 53 $(( {x1} * MX / 10000 )); sendevent $DEV 3 54 $(( {y1} * MY / 10000 )); sendevent $DEV 0 0 0\n"
    ));
    for &(fx0, fy0, fx1, fy1) in &frames[1..] {
        mt_body.push_str(&format!(
            "sleep {step_s}; sendevent $DEV 3 47 0; sendevent $DEV 3 53 $(( {fx0} * MX / 10000 )); sendevent $DEV 3 54 $(( {fy0} * MY / 10000 )); \
sendevent $DEV 3 47 1; sendevent $DEV 3 53 $(( {fx1} * MX / 10000 )); sendevent $DEV 3 54 $(( {fy1} * MY / 10000 )); sendevent $DEV 0 0 0\n"
        ));
    }
    mt_body.push_str(
        "sendevent $DEV 3 47 1; sendevent $DEV 3 57 -1; sendevent $DEV 0 0 0; \
sendevent $DEV 3 47 0; sendevent $DEV 3 57 -1; sendevent $DEV 1 330 0; sendevent $DEV 0 0 0\n",
    );

    format!(
        "sh -c 'DEV=\"\"; MX={width}; MY={height}; \
for d in /dev/input/event*; do \
  info=$(getevent -p \"$d\" 2>/dev/null); \
  case \"$info\" in *\"0035\"*\"0036\"*) \
    mx=$(echo \"$info\" | sed -n \"s/.*0035.*max \\([0-9]*\\).*/\\1/p\" | head -n1); \
    my=$(echo \"$info\" | sed -n \"s/.*0036.*max \\([0-9]*\\).*/\\1/p\" | head -n1); \
    if [ -n \"$mx\" ] && [ -n \"$my\" ]; then DEV=\"$d\"; MX=$mx; MY=$my; break; fi;; esac; \
done; \
if [ -n \"$DEV\" ] && [ -w \"$DEV\" ]; then \
  cleanup() {{ sendevent \"$DEV\" 3 47 1 2>/dev/null; sendevent \"$DEV\" 3 57 -1 2>/dev/null; sendevent \"$DEV\" 0 0 0 2>/dev/null; sendevent \"$DEV\" 3 47 0 2>/dev/null; sendevent \"$DEV\" 3 57 -1 2>/dev/null; sendevent \"$DEV\" 1 330 0 2>/dev/null; sendevent \"$DEV\" 0 0 0 2>/dev/null; }}; \
  trap cleanup EXIT; trap \"trap - EXIT; cleanup; exit 130\" INT TERM HUP; set -e;\n{mt_body}trap - EXIT INT TERM HUP; exit 0; \
fi; \
echo \"ANDROID_MULTITOUCH_UNSUPPORTED: no writable /dev/input/event* touchscreen device found\" >&2; exit 78'"
    )
}

/// POSIX single-quote arbitrary UTF-8 clipboard text for `adb shell` (allowing newlines/tabs
/// inside literal single quotes while rejecting NUL bytes).
fn shell_single_quote_clipboard_text(text: &str) -> CoreResult<String> {
    if text.contains('\0') {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            "Clipboard text contains a forbidden NUL byte.",
        ));
    }
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for ch in text.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    Ok(out)
}

fn needs_android_clipboard_paste(text: &str, type_method: &str) -> bool {
    type_method.eq_ignore_ascii_case("clipboard")
        || type_method.eq_ignore_ascii_case("pasteboard")
        || !text.is_ascii()
        || text.chars().any(|c| matches!(c, '\n' | '\r' | '\t'))
        || text.contains("%s")
        || text.starts_with('-')
}

fn cmd_clipboard_output_indicates_unsupported(out: &SubprocessOutput) -> bool {
    let combined = format!("{}\n{}", out.stdout_string(), out.stderr_string()).to_ascii_lowercase();
    combined.contains("unknown command")
        || combined.contains("no shell command")
        || combined.contains("can't find service")
        || combined.contains("cannot find service")
        || combined.contains("unknown option")
        || combined.contains("usage:")
        || combined.contains("exception")
        || combined.contains("java.lang.")
        || combined.contains("permission denial")
        || combined.contains("error:")
}

fn clipboard_readback_matches(raw_stdout: &str, expected: &str) -> bool {
    if raw_stdout == expected {
        return true;
    }
    if let Some(stripped) = raw_stdout.strip_suffix("\r\n")
        && stripped == expected
    {
        return true;
    }
    if let Some(stripped) = raw_stdout.strip_suffix('\n')
        && stripped == expected
    {
        return true;
    }
    false
}

/// Real Android ADB driver implementing both [`DeviceDriver`] and [`PhoneBackend`].
///
/// Supports screenshots (`adb exec-out screencap -p`), full accessibility tree parsing
/// (`adb exec-out uiautomator dump /dev/tty` -> [`AxScreen`]), touch/swipe/pinch/text/keyevent
/// input, app lifecycle, `adb logcat`, background `screenrecord`, and `adb push`/`pull`.
pub struct AndroidAdbDriver {
    serial: Option<String>,
    adb_bin: String,
    runner: Arc<dyn SubprocessRunner>,
    use_runner_for_recording: bool,
    screen_dims: Mutex<(u32, u32)>,
    ax_seq: AtomicU64,
    clipboard_lock: Mutex<()>,
    record_op_lock: Mutex<()>,
    recording: std::sync::Mutex<AndroidRecordingState>,
}

impl AndroidAdbDriver {
    /// Create a production Android ADB driver targeting an optional device serial (`-s <serial>`).
    pub fn new(serial: Option<String>) -> Self {
        let adb_bin = resolve_adb_binary()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "adb".to_string());
        let mut drv =
            Self::with_runner(serial, Arc::new(TokioSubprocessRunner)).with_adb_bin(adb_bin);
        drv.use_runner_for_recording = false;
        drv
    }

    /// Create an Android ADB driver with an injected [`SubprocessRunner`] (for deterministic tests).
    pub fn with_runner(serial: Option<String>, runner: Arc<dyn SubprocessRunner>) -> Self {
        let serial = serial.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        Self {
            serial,
            adb_bin: "adb".to_string(),
            runner,
            use_runner_for_recording: true,
            screen_dims: Mutex::new((1080, 2400)),
            ax_seq: AtomicU64::new(1),
            clipboard_lock: Mutex::new(()),
            record_op_lock: Mutex::new(()),
            recording: std::sync::Mutex::new(AndroidRecordingState::Idle),
        }
    }

    pub fn with_adb_bin(mut self, adb_bin: impl Into<String>) -> Self {
        self.adb_bin = adb_bin.into();
        self
    }

    pub fn serial(&self) -> Option<&str> {
        self.serial.as_deref()
    }

    async fn adb_global(&self, args: &[&str]) -> CoreResult<SubprocessOutput> {
        let full: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let out = self.runner.run(&self.adb_bin, &full).await?;
        if !out.success() {
            return Err(CoreError::with_details(
                "ADB_ERROR",
                format!(
                    "adb {} failed (exit {}): {}",
                    args.first().copied().unwrap_or(""),
                    out.status_code,
                    out.stderr_string().trim()
                ),
                Some(
                    "Verify `adb devices` shows the Android device authorized and connected."
                        .into(),
                ),
                serde_json::json!({
                    "serial": self.serial,
                    "args": full,
                    "status_code": out.status_code,
                    "stderr": out.stderr_string(),
                }),
            ));
        }
        Ok(out)
    }

    async fn adb(&self, args: &[&str]) -> CoreResult<SubprocessOutput> {
        self.adb_with_options(args, None, None, None).await
    }

    async fn adb_with_stdin_redacted(
        &self,
        args: &[&str],
        stdin_bytes: &[u8],
        redacted_args: &[&str],
        sensitive_text: &str,
    ) -> CoreResult<SubprocessOutput> {
        self.adb_with_options(
            args,
            Some(stdin_bytes),
            Some(redacted_args),
            Some(sensitive_text),
        )
        .await
    }

    async fn adb_with_options(
        &self,
        args: &[&str],
        stdin_bytes: Option<&[u8]>,
        redacted_args: Option<&[&str]>,
        sensitive_text: Option<&str>,
    ) -> CoreResult<SubprocessOutput> {
        let mut full = Vec::with_capacity(args.len() + 2);
        if let Some(ref serial) = self.serial {
            full.push("-s".to_string());
            full.push(serial.clone());
        }
        for a in args {
            full.push((*a).to_string());
        }
        let out = match stdin_bytes {
            Some(bytes) => {
                self.runner
                    .run_with_stdin(&self.adb_bin, &full, bytes)
                    .await?
            }
            None => self.runner.run(&self.adb_bin, &full).await?,
        };
        if !out.success() {
            let safe_args: Vec<String> = match redacted_args {
                Some(redacted) => {
                    let mut out_args = Vec::with_capacity(redacted.len() + 2);
                    if let Some(ref serial) = self.serial {
                        out_args.push("-s".to_string());
                        out_args.push(serial.clone());
                    }
                    for a in redacted {
                        out_args.push((*a).to_string());
                    }
                    out_args
                }
                None => full,
            };
            let mut safe_stderr = out.stderr_string();
            if let Some(secret) = sensitive_text.filter(|s| !s.is_empty()) {
                safe_stderr = safe_stderr.replace(secret, "<redacted>");
                let b64 = base64::engine::general_purpose::STANDARD.encode(secret.as_bytes());
                if !b64.is_empty() {
                    safe_stderr = safe_stderr.replace(&b64, "<redacted>");
                }
                let escaped = escape_adb_input_text(secret);
                if !escaped.is_empty() {
                    safe_stderr = safe_stderr.replace(&escaped, "<redacted>");
                }
                safe_stderr = crate::policy::redact_for_logging(&safe_stderr);
            }
            return Err(CoreError::with_details(
                "ADB_ERROR",
                format!(
                    "adb {} failed (exit {}): {}",
                    args.first().copied().unwrap_or(""),
                    out.status_code,
                    safe_stderr.trim()
                ),
                Some(
                    "Verify `adb devices` shows the Android device authorized and connected."
                        .into(),
                ),
                serde_json::json!({
                    "serial": self.serial,
                    "args": safe_args,
                    "status_code": out.status_code,
                    "stderr": safe_stderr,
                }),
            ));
        }
        Ok(out)
    }

    async fn hid_to_pixels(&self, hx: u16, hy: u16) -> (u32, u32) {
        let (w, h) = *self.screen_dims.lock().await;
        let x = ((f64::from(hx) / 65535.0) * f64::from(w.max(1)))
            .round()
            .clamp(0.0, f64::from(w.saturating_sub(1))) as u32;
        let y = ((f64::from(hy) / 65535.0) * f64::from(h.max(1)))
            .round()
            .clamp(0.0, f64::from(h.saturating_sub(1))) as u32;
        (x, y)
    }
}

fn is_adb_user_trust_header(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("User ") && trimmed.contains("(id=")
}

fn is_adb_current_user_trust_header(line: &str) -> bool {
    is_adb_user_trust_header(line) && line.contains("(current)")
}

fn parse_adb_trust_lock_line(line: &str) -> Option<bool> {
    if ["isDeviceLocked=true", "deviceLocked=true", "deviceLocked=1"]
        .iter()
        .any(|marker| line.contains(marker))
    {
        Some(true)
    } else if [
        "isDeviceLocked=false",
        "deviceLocked=false",
        "deviceLocked=0",
    ]
    .iter()
    .any(|marker| line.contains(marker))
    {
        Some(false)
    } else {
        None
    }
}

/// Parse lock state from `dumpsys trust` output.
///
/// Profiles (e.g. Samsung Secure Folder / work profile) have their own `User "..."` block and
/// independent lock state. When an anchored `User "..." (id=...) (current)` header is present,
/// scan that header AND its wrapped continuation lines until the next `User ` header or
/// blank/section line; otherwise fall back to scanning all lines.
fn parse_adb_trust_lock_state(trust_out: &str) -> Option<bool> {
    let mut current_block_lines: Vec<&str> = Vec::new();
    let mut found_current_header = false;
    let mut in_current_block = false;
    let mut current_indent = 0usize;

    for raw_line in trust_out.lines() {
        let trimmed = raw_line.trim();
        let indent = raw_line.len().saturating_sub(raw_line.trim_start().len());
        if is_adb_current_user_trust_header(raw_line) {
            found_current_header = true;
            in_current_block = true;
            current_indent = indent;
            current_block_lines.push(raw_line);
            continue;
        }
        if in_current_block {
            let is_section_header =
                indent <= current_indent && trimmed.ends_with(':') && !trimmed.contains('=');
            if trimmed.is_empty()
                || is_adb_user_trust_header(raw_line)
                || indent < current_indent
                || is_section_header
            {
                in_current_block = false;
            } else {
                current_block_lines.push(raw_line);
            }
        }
    }

    let lines: Vec<&str> = if found_current_header {
        current_block_lines
    } else {
        trust_out.lines().collect()
    };
    let mut saw_unlocked = false;
    for line in lines {
        match parse_adb_trust_lock_line(line) {
            Some(true) => return Some(true),
            Some(false) => saw_unlocked = true,
            None => {}
        }
    }
    if saw_unlocked { Some(false) } else { None }
}

fn contains_key_value_token(line: &str, token: &str) -> bool {
    line.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '{' | '}'))
        .any(|part| part == token)
}

/// Parse lock state from `dumpsys window policy` / `dumpsys window` output.
///
/// Prefers explicit window policy flags and `KeyguardStateMonitor`'s authoritative
/// `mIsShowing=true/false` over `KeyguardServiceDelegate`'s cached `showing=true/false`.
fn parse_adb_window_lock_state(window_out: &str) -> Option<bool> {
    let mut explicit_locked = false;
    let mut explicit_unlocked = false;
    let mut monitor_showing: Option<bool> = None;
    let mut delegate_showing: Option<bool> = None;
    let mut in_keyguard_block = false;
    let mut keyguard_indent = 0usize;

    for raw_line in window_out.lines() {
        let trimmed = raw_line.trim();
        let indent = raw_line.len().saturating_sub(raw_line.trim_start().len());
        if in_keyguard_block && (trimmed.is_empty() || indent <= keyguard_indent) {
            in_keyguard_block = false;
        }
        if !in_keyguard_block
            && (trimmed.contains("KeyguardStateMonitor")
                || trimmed.contains("KeyguardServiceDelegate"))
        {
            in_keyguard_block = true;
            keyguard_indent = indent;
        }

        if [
            "isStatusBarKeyguard=true",
            "mShowingLockscreen=true",
            "mDreamingLockscreen=true",
            "isKeyguardLocked=true",
            "mKeyguardShowing=true",
        ]
        .iter()
        .any(|marker| trimmed.contains(marker))
        {
            explicit_locked = true;
        } else if [
            "isStatusBarKeyguard=false",
            "mShowingLockscreen=false",
            "isKeyguardLocked=false",
            "mKeyguardShowing=false",
        ]
        .iter()
        .any(|marker| trimmed.contains(marker))
        {
            explicit_unlocked = true;
        }

        if in_keyguard_block {
            if trimmed.contains("mIsShowing=true") {
                monitor_showing = Some(true);
            } else if trimmed.contains("mIsShowing=false") {
                monitor_showing = Some(false);
            } else if contains_key_value_token(trimmed, "showing=true") {
                delegate_showing = Some(true);
            } else if contains_key_value_token(trimmed, "showing=false") {
                delegate_showing = Some(false);
            }
        }
    }

    if explicit_locked {
        Some(true)
    } else if let Some(showing) = monitor_showing {
        Some(showing)
    } else if explicit_unlocked {
        Some(false)
    } else {
        delegate_showing
    }
}

/// Resolve Android lock state from `dumpsys window` and `dumpsys trust`.
/// Returns `(None, "unavailable")` rather than fabricating `Some(false)` when unavailable.
fn parse_adb_lock_state(
    window_out: Option<&str>,
    trust_out: Option<&str>,
) -> (Option<bool>, String) {
    let window_locked = window_out.and_then(parse_adb_window_lock_state);
    let trust_locked = trust_out.and_then(parse_adb_trust_lock_state);
    if window_locked == Some(true) {
        (Some(true), "adb_dumpsys_window".to_string())
    } else if trust_locked == Some(true) {
        (Some(true), "adb_dumpsys_trust".to_string())
    } else if trust_locked == Some(false) {
        (Some(false), "adb_dumpsys_trust".to_string())
    } else if window_locked == Some(false) {
        (Some(false), "adb_dumpsys_window".to_string())
    } else {
        (None, "unavailable".to_string())
    }
}

/// Parse `adb devices -l` output into [`DiscoveredDevice`] entries.
pub fn parse_adb_devices_output(raw: &str) -> Vec<DiscoveredDevice> {
    let mut devices = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("List of devices") || trimmed.starts_with('*')
        {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(serial) = parts.next() else {
            continue;
        };
        let Some(state) = parts.next() else {
            continue;
        };
        let mut model: Option<String> = None;
        let mut product: Option<String> = None;
        let mut device_name: Option<String> = None;
        for token in parts {
            if let Some(v) = token.strip_prefix("model:") {
                model = Some(v.replace('_', " "));
            } else if let Some(v) = token.strip_prefix("product:") {
                product = Some(v.to_string());
            } else if let Some(v) = token.strip_prefix("device:") {
                device_name = Some(v.to_string());
            }
        }
        let is_tcp = serial.contains(':');
        let (address, port) = if is_tcp {
            if let Some((host, p)) = serial.rsplit_once(':') {
                (Some(host.to_string()), p.parse::<u16>().ok())
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        devices.push(DiscoveredDevice {
            udid: serial.to_string(),
            connection_type: format!("adb:{state}"),
            transport: if is_tcp {
                TransportKind::Wifi
            } else {
                TransportKind::Usb
            },
            name: model.or(device_name),
            product_type: product,
            ios_version: None,
            address,
            port,
            paired: state == "device",
        });
    }
    devices
}

/// Parse `adb shell wm size` output (`Physical size: WxH` / `Override size: WxH`).
pub fn parse_wm_size(raw: &str) -> Option<(u32, u32)> {
    let mut physical = None;
    let mut override_size = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        let Some((_, dims)) = trimmed.rsplit_once(':') else {
            continue;
        };
        let Some((ws, hs)) = dims.trim().split_once('x') else {
            continue;
        };
        if let (Ok(w), Ok(h)) = (ws.trim().parse::<u32>(), hs.trim().parse::<u32>()) {
            if w > 0 && h > 0 {
                if lower.starts_with("override") {
                    override_size = Some((w, h));
                } else {
                    physical = Some((w, h));
                }
            }
        }
    }
    override_size.or(physical)
}

/// Escape text for `adb shell input text <escaped>`.
pub fn escape_adb_input_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for ch in text.chars() {
        match ch {
            ' ' => out.push_str("%s"),
            '\\' | '"' | '\'' | '(' | ')' | '<' | '>' | '|' | ';' | '&' | '*' | '~' | '$' | '`'
            | '!' | '?' | '[' | ']' | '{' | '}' | '#' => {
                out.push('\\');
                out.push(ch);
            }
            other => out.push(other),
        }
    }
    out
}

/// Map a cross-platform key name to an Android `KeyEvent` integer code.
pub fn map_key_to_android_keycode(key_spec: &str) -> Option<u32> {
    let normalized = key_spec.trim().to_ascii_lowercase();
    if let Ok(raw) = normalized.parse::<u32>() {
        return Some(raw);
    }
    let stripped = normalized.strip_prefix("keycode_").unwrap_or(&normalized);
    match stripped {
        "home" | "ac_home" => Some(3),
        "back" | "escape" | "esc" | "ac_back" => Some(4),
        "up" | "dpad_up" | "arrow_up" => Some(19),
        "down" | "dpad_down" | "arrow_down" => Some(20),
        "left" | "dpad_left" | "arrow_left" => Some(21),
        "right" | "dpad_right" | "arrow_right" => Some(22),
        "volume_up" | "vol_up" => Some(24),
        "volume_down" | "vol_down" => Some(25),
        "power" | "lock" | "sleep" => Some(26),
        "tab" => Some(61),
        "space" => Some(62),
        "enter" | "return" => Some(66),
        "del" | "backspace" | "delete" => Some(67),
        "menu" => Some(82),
        "search" => Some(84),
        "forward_del" => Some(112),
        "move_home" => Some(122),
        "move_end" => Some(123),
        "volume_mute" | "mute" => Some(164),
        "app_switch" | "recents" => Some(187),
        "assist" | "siri" => Some(219),
        "paste" => Some(279),
        _ => None,
    }
}

fn map_android_class_to_role(class_name: &str, clickable: bool) -> String {
    let short = class_name.rsplit('.').next().unwrap_or(class_name);
    let low = short.to_ascii_lowercase();
    if low.contains("button") || low.contains("fab") {
        "button".to_string()
    } else if low.contains("edittext") || low.contains("autocomplete") {
        "text_field".to_string()
    } else if low.contains("switch") || low.contains("toggle") {
        "switch".to_string()
    } else if low.contains("checkbox") || low.contains("radiobutton") {
        "checkbox".to_string()
    } else if low.contains("seekbar") || low.contains("progressbar") {
        "slider".to_string()
    } else if low.contains("textview") {
        "static_text".to_string()
    } else if low.contains("imageview") {
        "image".to_string()
    } else if low.contains("webview") {
        "web_view".to_string()
    } else if low.contains("tab") {
        "tab".to_string()
    } else if low.contains("scrollview") || low.contains("recyclerview") || low.contains("listview")
    {
        "scroll_view".to_string()
    } else if clickable {
        "cell".to_string()
    } else {
        "group".to_string()
    }
}

fn parse_android_bounds(raw: &str) -> Option<AxRect> {
    // Format: "[x1,y1][x2,y2]"
    let trimmed = raw.trim();
    let mid = trimmed.find("][")?;
    let first = trimmed.get(1..mid)?;
    let second = trimmed.get(mid + 2..trimmed.len().checked_sub(1)?)?;
    let (x1s, y1s) = first.split_once(',')?;
    let (x2s, y2s) = second.split_once(',')?;
    let x1: f64 = x1s.trim().parse().ok()?;
    let y1: f64 = y1s.trim().parse().ok()?;
    let x2: f64 = x2s.trim().parse().ok()?;
    let y2: f64 = y2s.trim().parse().ok()?;
    Some(AxRect {
        x: x1,
        y: y1,
        w: (x2 - x1).max(0.0),
        h: (y2 - y1).max(0.0),
    })
}

fn unescape_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        if ch == '&' {
            if let Some(semi_rel) = input[i..].find(';') {
                let entity = &input[i + 1..i + semi_rel];
                let decoded = match entity {
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "amp" => Some('&'),
                    num if num.starts_with("#x") || num.starts_with("#X") => {
                        u32::from_str_radix(&num[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    num if num.starts_with('#') => {
                        num[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(c) = decoded {
                    out.push(c);
                    let target_end = i + semi_rel + 1;
                    while let Some(&(next_i, _)) = chars.peek() {
                        if next_i < target_end {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    continue;
                }
            }
        }
        out.push(ch);
    }
    out
}

fn parse_xml_attributes(tag_body: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    let bytes = tag_body.as_bytes();
    let mut i = 0usize;
    let len = bytes.len();

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] == b'/' {
            break;
        }
        let key_start = i;
        while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'/' {
            i += 1;
        }
        let key = &tag_body[key_start..i];
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            continue;
        }
        i += 1;
        let val_start = i;
        while i < len && bytes[i] != quote {
            i += 1;
        }
        let val = &tag_body[val_start..i];
        if i < len {
            i += 1; // closing quote
        }
        if !key.is_empty() {
            attrs.insert(key.to_string(), unescape_xml_entities(val));
        }
    }
    attrs
}

/// Pure-Rust Android UIAutomator XML parser producing a normalized [`AxScreen`].
///
/// Parses `<node text="..." content-desc="..." resource-id="..." class="..." package="..."
/// clickable="..." enabled="..." focused="..." bounds="[x1,y1][x2,y2]">` hierarchy
/// into cross-platform [`AxElement`] items so our full Selector DSL, `phone_find`,
/// `phone_read`, SoM fusion, and `phone_act` work natively on Android over ADB.
pub fn parse_uiautomator_xml_to_ax_screen(xml: &str, width: f64, height: f64) -> AxScreen {
    let mut elements = Vec::new();
    let mut parent_stack: Vec<String> = Vec::new();
    let mut packages: Vec<String> = Vec::new();
    let mut next_id = 1u64;

    let bytes = xml.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let Some(rel_lt) = xml[i..].find('<') else {
            break;
        };
        let tag_start = i + rel_lt;
        // Find matching '>' outside quotes.
        let mut j = tag_start + 1;
        let mut in_quote: Option<u8> = None;
        while j < len {
            let b = bytes[j];
            if let Some(q) = in_quote {
                if b == q {
                    in_quote = None;
                }
            } else if b == b'"' || b == b'\'' {
                in_quote = Some(b);
            } else if b == b'>' {
                break;
            }
            j += 1;
        }
        if j >= len {
            break;
        }
        let tag_content = xml[tag_start + 1..j].trim();
        i = j + 1;

        if tag_content.starts_with('?') || tag_content.starts_with('!') {
            continue;
        }
        if let Some(closing) = tag_content.strip_prefix('/') {
            if closing.trim() == "node" {
                let _ = parent_stack.pop();
            }
            continue;
        }

        let self_closing = tag_content.ends_with('/');
        let body = tag_content.trim_end_matches('/').trim();
        let (tag_name, attr_part) = match body.find(|c: char| c.is_ascii_whitespace()) {
            Some(pos) => (&body[..pos], &body[pos..]),
            None => (body, ""),
        };

        if tag_name != "node" {
            continue;
        }

        let attrs = parse_xml_attributes(attr_part);
        let elem_id = format!("android_{next_id:04x}");
        next_id += 1;

        let text = attrs
            .get("text")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(String::from);
        let content_desc = attrs
            .get("content-desc")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(String::from);
        let resource_id = attrs
            .get("resource-id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(String::from);
        let class_name = attrs.get("class").map(String::as_str).unwrap_or("");
        let package = attrs
            .get("package")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());

        if let Some(pkg) = package {
            if !packages.iter().any(|p| p == pkg) {
                packages.push(pkg.to_string());
            }
        }

        let clickable = attrs.get("clickable").is_some_and(|v| v == "true");
        let enabled = attrs.get("enabled").map(|v| v == "true").unwrap_or(true);
        let focused = attrs.get("focused").is_some_and(|v| v == "true");
        let selected = attrs.get("selected").is_some_and(|v| v == "true");
        let checked = attrs.get("checked").is_some_and(|v| v == "true");
        let checkable = attrs.get("checkable").is_some_and(|v| v == "true");
        let scrollable = attrs.get("scrollable").is_some_and(|v| v == "true");
        let long_clickable = attrs.get("long-clickable").is_some_and(|v| v == "true");

        let role = map_android_class_to_role(class_name, clickable);
        let frame = attrs.get("bounds").and_then(|b| parse_android_bounds(b));

        let label = text.clone().or_else(|| content_desc.clone());
        let hint = if text.is_some() {
            content_desc.clone()
        } else {
            None
        };
        let value = if checkable {
            Some(if checked { "1" } else { "0" }.to_string())
        } else if role == "text_field" {
            text.clone()
        } else {
            None
        };

        let mut traits = Vec::new();
        if clickable {
            traits.push("clickable".to_string());
        }
        if scrollable {
            traits.push("scrollable".to_string());
        }
        if checkable {
            traits.push("checkable".to_string());
        }
        if checked {
            traits.push("checked".to_string());
        }
        if long_clickable {
            traits.push("long_clickable".to_string());
        }

        let on_screen = frame.is_some_and(|f| {
            f.w > 0.0
                && f.h > 0.0
                && f.x < width
                && f.y < height
                && (f.x + f.w) > 0.0
                && (f.y + f.h) > 0.0
        });

        let depth = parent_stack.len();
        let parent = parent_stack.last().cloned();

        let keep = label.is_some()
            || resource_id.is_some()
            || clickable
            || scrollable
            || focused
            || role == "text_field"
            || role == "switch"
            || role == "checkbox"
            || role == "slider";

        if keep {
            elements.push(AxElement {
                id: elem_id.clone(),
                role,
                label,
                value,
                identifier: resource_id,
                hint,
                frame,
                traits,
                enabled,
                selected,
                focused,
                parent,
                depth,
                pid: 0,
                app_pid: None,
                on_screen,
                raw: None,
                key: None,
            });
        }

        if !self_closing {
            parent_stack.push(elem_id);
        }
    }

    // Prefer non-systemui foreground app first.
    packages.sort_by_key(|p| usize::from(p == "com.android.systemui"));
    let apps = packages
        .into_iter()
        .map(|pkg| AxAppInfo {
            name: Some(pkg.clone()),
            pid: 0,
            bundle_id: Some(pkg),
        })
        .collect();

    let element_count = elements.len();
    AxScreen {
        width,
        height,
        apps,
        elements,
        element_count,
    }
}

/// Parse `adb logcat -d -t <N>` threadtime output into [`SyslogEntry`] records.
pub fn parse_adb_logcat(raw: &str, filter: &SyslogFilter) -> Vec<SyslogEntry> {
    let mut entries = Vec::new();
    let mut seq = 1u64;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("--------- beginning of") {
            continue;
        }
        // Standard threadtime: `12-09 02:01:02.345  1234  5678 I ActivityManager: Start proc`
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() >= 6 && parts[4].len() == 1 {
            let timestamp = format!("{} {}", parts[0], parts[1]);
            let pid = parts[2].parse::<u32>().unwrap_or(0);
            let level = match parts[4] {
                "E" | "F" | "A" => "error",
                "W" => "warn",
                "D" | "V" => "debug",
                _ => "info",
            }
            .to_string();
            let rest = trimmed
                .split_once(&format!(" {} ", parts[4]))
                .map(|(_, r)| r.trim())
                .unwrap_or("");
            let (tag, message) = match rest.split_once(':') {
                Some((t, m)) => (t.trim().to_string(), m.trim().to_string()),
                None => ("logcat".to_string(), rest.to_string()),
            };
            entries.push(SyslogEntry {
                seq,
                timestamp,
                pid,
                process: tag,
                level,
                subsystem: None,
                category: None,
                message,
            });
            seq += 1;
        } else {
            entries.push(SyslogEntry {
                seq,
                timestamp: String::new(),
                pid: 0,
                process: "logcat".to_string(),
                level: "info".to_string(),
                subsystem: None,
                category: None,
                message: trimmed.to_string(),
            });
            seq += 1;
        }
    }
    apply_syslog_filter(&mut entries, filter);
    entries
}

fn apply_syslog_filter(entries: &mut Vec<SyslogEntry>, filter: &SyslogFilter) {
    if let Some(after) = filter.after {
        entries.retain(|e| e.seq > after);
    }
    if let Some(pid) = filter.pid {
        entries.retain(|e| e.pid == pid);
    }
    if !filter.processes.is_empty() {
        entries.retain(|e| {
            filter
                .processes
                .iter()
                .any(|p| e.process.eq_ignore_ascii_case(p))
        });
    }
    if let Some(ref lvl) = filter.level {
        let want = lvl.to_ascii_lowercase();
        entries.retain(|e| e.level.to_ascii_lowercase() == want);
    }
    if let Some(ref grep) = filter.grep {
        let needle = grep.to_ascii_lowercase();
        entries.retain(|e| {
            e.message.to_ascii_lowercase().contains(&needle)
                || e.process.to_ascii_lowercase().contains(&needle)
        });
    }
    if let Some(max) = filter.max {
        if entries.len() > max {
            let start = entries.len() - max;
            entries.drain(..start);
        }
    }
}

#[async_trait]
impl PhoneBackend for AndroidAdbDriver {
    fn platform(&self) -> &'static str {
        "android"
    }

    fn known_udid(&self) -> Option<String> {
        self.serial
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        let out = self.adb_global(&["devices", "-l"]).await?;
        Ok(parse_adb_devices_output(&out.stdout_string()))
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        let wm_out = self.adb(&["shell", "wm", "size"]).await?;
        let (w, h) = parse_wm_size(&wm_out.stdout_string()).unwrap_or((1080, 2400));
        *self.screen_dims.lock().await = (w, h);

        let (release_res, model_res, window_policy_res, trust_res) = tokio::join!(
            self.adb(&["shell", "getprop", "ro.build.version.release"]),
            self.adb(&["shell", "getprop", "ro.product.model"]),
            self.adb(&["shell", "dumpsys", "window", "policy"]),
            self.adb(&["shell", "dumpsys", "trust"]),
        );

        let release = release_res
            .map(|o| o.stdout_string().trim().to_string())
            .ok()
            .filter(|s| !s.is_empty());
        let model = model_res
            .map(|o| o.stdout_string().trim().to_string())
            .ok()
            .filter(|s| !s.is_empty());

        let udid = if let Some(ref s) = self.serial {
            s.clone()
        } else {
            PhoneBackend::list_devices(self)
                .await
                .ok()
                .and_then(|d| d.into_iter().find(|x| x.paired).map(|x| x.udid))
                .unwrap_or_else(|| "android-default".to_string())
        };
        let transport = if udid.contains(':') {
            TransportKind::Wifi
        } else {
            TransportKind::Usb
        };
        let mut window_out = window_policy_res.ok().map(|o| o.stdout_string());
        let trust_out = trust_res.ok().map(|o| o.stdout_string());
        if window_out
            .as_deref()
            .and_then(parse_adb_window_lock_state)
            .is_none()
            && let Ok(full_window) = self.adb(&["shell", "dumpsys", "window"]).await
        {
            window_out = Some(full_window.stdout_string());
        }
        let (locked, lock_state_source) =
            parse_adb_lock_state(window_out.as_deref(), trust_out.as_deref());

        Ok(PhysicalDeviceInfo {
            connected: true,
            udid,
            device_name: model.clone(),
            product_type: model,
            device_class: DeviceClass::Unknown,
            ios_version: release,
            build_version: None,
            transport,
            screen_width: Some(w),
            screen_height: Some(h),
            point_width: Some(w),
            point_height: Some(h),
            scale: Some(1.0),
            orientation: if w > h {
                Orientation::LandscapeLeft
            } else {
                Orientation::Portrait
            },
            locked,
            lock_state_source: Some(lock_state_source),
            warnings: vec![],
            developer_mode_enabled: Some(true),
            ddi_mounted: None,
            rsd_services: vec![],
        })
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        let out = self.adb(&["exec-out", "screencap", "-p"]).await?;
        if !jpeg {
            if let Some((w, h)) = parse_png_dimensions(&out.stdout) {
                *self.screen_dims.lock().await = (w, h);
                return Ok(out.stdout);
            }
        }
        if let Ok(img) = image::load_from_memory(&out.stdout) {
            *self.screen_dims.lock().await = (img.width(), img.height());
            if jpeg {
                let mut cur = Cursor::new(Vec::new());
                img.to_rgb8()
                    .write_to(&mut cur, ImageFormat::Jpeg)
                    .map_err(|e| CoreError::Vision(e.into()))?;
                return Ok(cur.into_inner());
            }
        }
        Ok(out.stdout)
    }

    async fn list_apps(
        &self,
        _include_hidden: bool,
        _include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        let out = self.adb(&["shell", "pm", "list", "packages"]).await?;
        let mut apps: Vec<AppInfoEntry> = out
            .stdout_string()
            .lines()
            .filter_map(|line| line.trim().strip_prefix("package:"))
            .map(str::trim)
            .filter(|pkg| !pkg.is_empty())
            .map(|pkg| AppInfoEntry {
                bundle_id: pkg.to_string(),
                name: pkg.to_string(),
                version: None,
                bundle_version: None,
                is_removable: true,
                is_first_party: pkg.starts_with("com.android.") || pkg.starts_with("com.google."),
                is_developer_app: false,
                is_hidden: false,
                is_internal: false,
            })
            .collect();

        if let Some(q) = query.map(str::trim).filter(|s| !s.is_empty()) {
            let low = q.to_ascii_lowercase();
            apps.retain(|a| a.bundle_id.to_ascii_lowercase().contains(&low));
        }
        Ok(apps)
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        _arguments: &[String],
        kill_existing: bool,
        _environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        let quoted = shell_single_quote(bundle_id)?;
        if bundle_id.contains("://") {
            let _ = self
                .adb(&[
                    "shell",
                    "am",
                    "start",
                    "-a",
                    "android.intent.action.VIEW",
                    "-d",
                    &quoted,
                ])
                .await?;
            return Ok(0);
        }
        if kill_existing {
            let _ = self.adb(&["shell", "am", "force-stop", &quoted]).await;
        }
        let _ = self
            .adb(&[
                "shell",
                "monkey",
                "-p",
                &quoted,
                "-c",
                "android.intent.category.LAUNCHER",
                "1",
            ])
            .await?;
        Ok(0)
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        let quoted = shell_single_quote(bundle_id)?;
        let _ = self.adb(&["shell", "am", "force-stop", &quoted]).await?;
        Ok(Vec::new())
    }

    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        Ok(Vec::new())
    }

    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        let rotation = match direction.trim().to_ascii_lowercase().as_str() {
            "portrait" => "0",
            "right" | "landscape_right" | "90" => "1",
            "upside_down" | "180" => "2",
            "left" | "landscape" | "landscape_left" | "270" => "3",
            other => {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!("unsupported Android rotation {other:?}"),
                ));
            }
        };
        let _ = self
            .adb(&[
                "shell",
                "settings",
                "put",
                "system",
                "accelerometer_rotation",
                "0",
            ])
            .await?;
        let _ = self
            .adb(&[
                "shell",
                "settings",
                "put",
                "system",
                "user_rotation",
                rotation,
            ])
            .await?;
        Ok(direction.to_string())
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        let (x, y) = self.hid_to_pixels(hx, hy).await;
        let xs = x.to_string();
        let ys = y.to_string();
        let _ = self.adb(&["shell", "input", "tap", &xs, &ys]).await?;
        Ok(())
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::tap(self, hx, hy).await?;
        PhoneBackend::tap(self, hx, hy).await
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        let (x, y) = self.hid_to_pixels(hx, hy).await;
        let xs = x.to_string();
        let ys = y.to_string();
        let ms = ((hold_secs.clamp(0.1, 15.0)) * 1000.0).round() as u64;
        let mss = ms.to_string();
        let _ = self
            .adb(&["shell", "input", "swipe", &xs, &ys, &xs, &ys, &mss])
            .await?;
        Ok(())
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        _steps: usize,
    ) -> CoreResult<()> {
        let (px1, py1) = self.hid_to_pixels(x1, y1).await;
        let (px2, py2) = self.hid_to_pixels(x2, y2).await;
        let ms = ((duration_secs.clamp(0.05, 10.0)) * 1000.0).round() as u64;
        let s1 = px1.to_string();
        let s2 = py1.to_string();
        let s3 = px2.to_string();
        let s4 = py2.to_string();
        let sm = ms.to_string();
        let _ = self
            .adb(&["shell", "input", "swipe", &s1, &s2, &s3, &s4, &sm])
            .await?;
        Ok(())
    }

    async fn pinch(
        &self,
        cx: u16,
        cy: u16,
        scale: f64,
        rotate_deg: f64,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        let (px, py) = self.hid_to_pixels(cx, cy).await;
        let (w, h) = *self.screen_dims.lock().await;
        let remote_cmd = build_android_multitouch_pinch_shell_cmd(
            f64::from(px),
            f64::from(py),
            w,
            h,
            scale,
            rotate_deg,
            duration_secs,
            steps,
            0,
        );
        if let Err(err) = self.adb(&["shell", &remote_cmd]).await {
            let msg = err.to_string();
            let details_status = err
                .to_json_envelope()
                .get("details")
                .and_then(|d| d.get("status_code"))
                .and_then(Value::as_i64);
            if msg.contains("ANDROID_MULTITOUCH_UNSUPPORTED") || details_status == Some(78) {
                return Err(CoreError::with_hint(
                    "ANDROID_MULTITOUCH_UNSUPPORTED",
                    "Android multi-touch pinch requires a writable /dev/input/event* touchscreen device; refusing to fake a 2-finger pinch with a single-pointer drag.",
                    "Enable `adb root` on a debug build/emulator so `/dev/input/event*` is writable, or use single-finger `swipe`/`drag` explicitly.",
                ));
            }
            return Err(err);
        }
        Ok(())
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        if text.contains('\0') {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Text input contains a forbidden NUL byte.",
            ));
        }
        let method_used = if text.is_empty() {
            if clear {
                // Move to end and delete up to 32 characters.
                let _ = self.adb(&["shell", "input", "keyevent", "123"]).await;
                let _ = PhoneBackend::press_key(self, "del", 16).await;
            }
            "adb_input"
        } else if needs_android_clipboard_paste(text, type_method) {
            // Serialize Android clipboard snapshot -> set -> readback -> clear -> paste -> restore/clear
            // so concurrent requests cannot overwrite the device clipboard mid-sequence and no typed
            // secret remains in the Android clipboard after pasting.
            let _clip_guard = self.clipboard_lock.lock().await;
            let prior_clipboard: Option<String> = self
                .adb_with_options(&["shell", "cmd", "clipboard", "get-text"], None, None, None)
                .await
                .ok()
                .filter(|o| !cmd_clipboard_output_indicates_unsupported(o))
                .map(|o| {
                    let s = o.stdout_string();
                    s.strip_suffix('\n').unwrap_or(&s).to_string()
                });
            // Pass clipboard text via stdin to `adb shell sh -s` (base64-decoded remotely)
            // so secrets NEVER appear in host `adb` argv (`ps`), and do NOT pass `--` to
            // `cmd clipboard set-text` (which Android's `getNextArgRequired()` can treat as
            // literal `"--"`). Positively verify `cmd clipboard get-text` readback BEFORE
            // clearing the field or sending `KEYCODE_PASTE`!
            let _ = shell_single_quote_clipboard_text(text)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
            let set_script = format!(
                "t=$(printf '%s' '{b64}' | base64 -d && printf x) || exit 2\nt=${{t%x}}\ncmd clipboard set-text \"$t\"\n"
            );
            match self
                .adb_with_stdin_redacted(
                    &["shell", "sh", "-s"],
                    set_script.as_bytes(),
                    &["shell", "sh", "-s"],
                    text,
                )
                .await
            {
                Ok(out) if !cmd_clipboard_output_indicates_unsupported(&out) => {}
                Ok(out) => {
                    let raw_detail = format!(
                        "{} {}",
                        out.stdout_string().trim(),
                        out.stderr_string().trim()
                    );
                    let safe_detail =
                        crate::policy::redact_for_logging(&raw_detail.replace(text, "<redacted>"));
                    return Err(CoreError::with_hint(
                        "ANDROID_UNICODE_INPUT_UNSUPPORTED",
                        format!(
                            "Android `cmd clipboard set-text` rejected or does not support clipboard injection: {}",
                            safe_detail.trim()
                        ),
                        "Ensure Android 10+ `cmd clipboard set-text` is available on the device, or install an ADB IME helper (such as ADBKeyboard) for non-ASCII Unicode input.",
                    ));
                }
                Err(err) => {
                    return Err(CoreError::with_hint(
                        "ANDROID_UNICODE_INPUT_UNSUPPORTED",
                        format!(
                            "Android `cmd clipboard set-text` failed for non-ASCII/multiline text: {err}"
                        ),
                        "Ensure Android 10+ `cmd clipboard set-text` is available on the device, or install an ADB IME helper (such as ADBKeyboard) for non-ASCII Unicode input.",
                    ));
                }
            }

            let paste_result: CoreResult<()> = async {
                // Positive clipboard readback verification BEFORE clearing the field or pasting!
                // Redact any secret text from ADB stderr on error, and check exact readback match
                // first so valid user text containing "error:" or "exception" is not falsely rejected.
                let readback_out = self
                    .adb_with_options(
                        &["shell", "cmd", "clipboard", "get-text"],
                        None,
                        None,
                        Some(text),
                    )
                    .await
                    .map_err(|err| {
                        CoreError::with_hint(
                            "ANDROID_UNICODE_INPUT_UNSUPPORTED",
                            format!("Android `cmd clipboard get-text` readback failed: {err}"),
                            "Ensure Android 10+ `cmd clipboard get-text` is available, or install an ADB IME helper (such as ADBKeyboard).",
                        )
                    })?;
                let readback_stderr_only = SubprocessOutput {
                    status_code: readback_out.status_code,
                    stdout: Vec::new(),
                    stderr: readback_out.stderr.clone(),
                };
                if cmd_clipboard_output_indicates_unsupported(&readback_stderr_only)
                    || !clipboard_readback_matches(&readback_out.stdout_string(), text)
                {
                    return Err(CoreError::with_hint(
                        "ANDROID_UNICODE_INPUT_UNSUPPORTED",
                        "Android clipboard readback (`cmd clipboard get-text`) did not match the expected text; refusing to clear field or paste stale clipboard contents.",
                        "Verify the device supports Android 10+ `cmd clipboard set-text`/`get-text` or install an ADB IME helper (such as ADBKeyboard).",
                    ));
                }
                if clear {
                    let _ = self.adb(&["shell", "input", "keyevent", "123"]).await;
                    let _ = PhoneBackend::press_key(self, "del", 16).await;
                }
                // KEYCODE_PASTE = 279
                let _ = self.adb(&["shell", "input", "keyevent", "279"]).await?;
                Ok(())
            }
            .await;

            // Always restore prior clipboard (or clear to empty) after setting clipboard so secrets
            // never linger on the Android clipboard.
            let restore_text = prior_clipboard.as_deref().unwrap_or("");
            let restore_b64 =
                base64::engine::general_purpose::STANDARD.encode(restore_text.as_bytes());
            let restore_script = format!(
                "t=$(printf '%s' '{restore_b64}' | base64 -d && printf x) || exit 2\nt=${{t%x}}\ncmd clipboard set-text \"$t\"\n"
            );
            let _ = self
                .adb_with_stdin_redacted(
                    &["shell", "sh", "-s"],
                    restore_script.as_bytes(),
                    &["shell", "sh", "-s"],
                    restore_text,
                )
                .await;

            paste_result?;
            "adb_clipboard_paste"
        } else {
            if clear {
                // Move to end and delete up to 32 characters.
                let _ = self.adb(&["shell", "input", "keyevent", "123"]).await;
                let _ = PhoneBackend::press_key(self, "del", 16).await;
            }
            // Pass ASCII/secret input text via stdin to `adb shell sh -s` so resolved
            // secrets NEVER appear in host `adb` process argv (`ps`).
            let input_payload = text.replace(' ', "%s");
            let b64 = base64::engine::general_purpose::STANDARD.encode(input_payload.as_bytes());
            let input_script =
                format!("t=$(printf '%s' '{b64}' | base64 -d) || exit 2\ninput text \"$t\"\n");
            let _ = self
                .adb_with_stdin_redacted(
                    &["shell", "sh", "-s"],
                    input_script.as_bytes(),
                    &["shell", "sh", "-s"],
                    text,
                )
                .await?;
            "adb_input"
        };
        if submit {
            let _ = self.adb(&["shell", "input", "keyevent", "66"]).await?;
        }
        Ok(method_used.to_string())
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        let code = map_key_to_android_keycode(key_spec).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("unsupported Android key specification {key_spec:?}"),
            )
        })?;
        let code_s = code.to_string();
        for _ in 0..count.max(1) {
            let _ = self.adb(&["shell", "input", "keyevent", &code_s]).await?;
        }
        Ok(())
    }

    async fn press_button(&self, button: HardwareButton, _hold_ms: u64) -> CoreResult<()> {
        let keycode = match button {
            HardwareButton::Home => "3",
            HardwareButton::Lock => "26",
            HardwareButton::VolumeUp => "24",
            HardwareButton::VolumeDown => "25",
            HardwareButton::Mute => "164",
            HardwareButton::Siri => "219",
            HardwareButton::CameraControl => "27",
            HardwareButton::Action => {
                return Err(CoreError::coded(
                    "UNSUPPORTED",
                    "HardwareButton::Action has no direct Android KeyEvent equivalent.",
                ));
            }
            HardwareButton::Custom { usage_page, usage } => {
                return Err(CoreError::coded(
                    "UNSUPPORTED",
                    format!(
                        "Raw USB/Vendor HID button 0x{usage_page:04X}:0x{usage:04X} has no direct Android KeyEvent equivalent."
                    ),
                ));
            }
        };
        let _ = self.adb(&["shell", "input", "keyevent", keycode]).await?;
        Ok(())
    }

    async fn keep_awake_pulse(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn sleep_hid_and_display(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn display_status(&self) -> CoreResult<Value> {
        let (w, h) = *self.screen_dims.lock().await;
        Ok(serde_json::json!({
            "active": true,
            "platform": "android",
            "serial": self.serial,
            "width": w,
            "height": h,
        }))
    }

    async fn read_ax(
        &self,
        _max_age: Option<Duration>,
        _full: bool,
        include_offscreen: bool,
        _raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        let out = self
            .adb(&["exec-out", "uiautomator", "dump", "/dev/tty"])
            .await?;
        let raw_stdout = out.stdout_string();
        let xml_slice = match (raw_stdout.find('<'), raw_stdout.rfind('>')) {
            (Some(start), Some(end)) if end >= start => &raw_stdout[start..=end],
            _ => {
                return Err(CoreError::with_details(
                    "AX_UNAVAILABLE",
                    "uiautomator dump did not return valid XML hierarchy.",
                    Some(
                        "Ensure no other UiAutomation service is attached to the Android device."
                            .into(),
                    ),
                    serde_json::json!({ "stdout": raw_stdout }),
                ));
            }
        };
        let (w, h) = *self.screen_dims.lock().await;
        let mut screen = parse_uiautomator_xml_to_ax_screen(xml_slice, f64::from(w), f64::from(h));
        if !include_offscreen {
            screen.elements.retain(|e| e.on_screen);
            screen.element_count = screen.elements.len();
        }
        let seq = self.ax_seq.fetch_add(1, Ordering::Relaxed);
        Ok((seq, screen))
    }

    async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        let local_s = local_path.to_string_lossy();
        let _ = self.adb(&["push", &local_s, remote_path]).await?;
        let sz = std::fs::metadata(local_path).map(|m| m.len()).unwrap_or(0);
        Ok(sz)
    }

    async fn pull_file(
        &self,
        remote_path: &str,
        local_path: &Path,
        overwrite: bool,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        if !overwrite && local_path.exists() {
            return Err(CoreError::coded(
                "FILE_EXISTS",
                format!("Destination {} already exists", local_path.display()),
            ));
        }
        if let Some(parent) = local_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let local_s = local_path.to_string_lossy();
        let _ = self.adb(&["pull", remote_path, &local_s]).await?;
        let sz = std::fs::metadata(local_path).map(|m| m.len()).unwrap_or(0);
        Ok(sz)
    }

    async fn syslog_start(&self, _pid: Option<u32>) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: true,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 4096,
            max_bytes: 16 * 1024 * 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_read(&self, filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        let limit = filter.max.unwrap_or(200).clamp(1, 5000).to_string();
        let out = self.adb(&["logcat", "-d", "-t", &limit]).await?;
        Ok(parse_adb_logcat(&out.stdout_string(), filter))
    }

    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: false,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 4096,
            max_bytes: 16 * 1024 * 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        self.syslog_stop().await
    }

    async fn record_start(
        &self,
        output_path: PathBuf,
        _display_id: i64,
        _rotation: u16,
        max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        let _op_guard = self.record_op_lock.lock().await;
        {
            let rec_guard = self.recording.lock().unwrap_or_else(|e| e.into_inner());
            if !matches!(*rec_guard, AndroidRecordingState::Idle) {
                return Err(CoreError::coded(
                    "RECORDING_ALREADY_ACTIVE",
                    "An Android ADB screen recording is already in progress or finalizing; call record_stop first.",
                ));
            }
        }
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let clamped_secs = max_seconds.unwrap_or(180.0).round().clamp(1.0, 180.0) as u64;
        let limit_s = clamped_secs.to_string();
        let rec_id = uuid::Uuid::new_v4();
        let remote_filename = format!("agent_iphone_rec_{rec_id}.mp4");
        let remote_path = format!("/sdcard/Download/{remote_filename}");
        let remote_pidfile = format!("/data/local/tmp/.agent_iphone_rec_{rec_id}.pid");
        let start_cmd = format!(
            "echo $$ > {remote_pidfile} && exec screenrecord --time-limit {limit_s} {remote_path}"
        );
        let verify_cmd = format!(
            "p=$(cat {remote_pidfile} 2>/dev/null); \
             [ -n \"$p\" ] && [ -r \"/proc/$p/cmdline\" ] && \
             tr '\\0' ' ' < \"/proc/$p/cmdline\" | grep -F \"screenrecord\" | grep -F \"{remote_filename}\" >/dev/null"
        );
        let (w, h) = *self.screen_dims.lock().await;
        let w16 = u16::try_from(w).unwrap_or(u16::MAX);
        let h16 = u16::try_from(h).unwrap_or(u16::MAX);
        let child = if self.use_runner_for_recording {
            let _ = self.adb(&["shell", &start_cmd]).await?;
            if let Err(err) = self.adb(&["shell", &verify_cmd]).await {
                let _ = self.adb(&["shell", "rm", "-f", &remote_pidfile]).await;
                return Err(CoreError::coded(
                    "RECORDING_START_FAILED",
                    format!("Android screenrecord PID verification failed after launch: {err}"),
                ));
            }
            None
        } else {
            let mut cmd = tokio::process::Command::new(&self.adb_bin);
            #[cfg(windows)]
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            if let Some(ref serial) = self.serial {
                cmd.args(["-s", serial.as_str()]);
            }
            let mut child = cmd
                .args(["shell", &start_cmd])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()?;
            // Confirm remote `screenrecord` PID is alive and matches the target recording
            // before returning `Ok` so immediate launch failures fail closed.
            let mut started_ok = false;
            for _ in 0..10 {
                if let Ok(Some(status)) = child.try_wait() {
                    let _ = self.adb(&["shell", "rm", "-f", &remote_pidfile]).await;
                    return Err(CoreError::coded(
                        "RECORDING_START_FAILED",
                        format!("Android screenrecord exited immediately (status: {status})."),
                    ));
                }
                if self.adb(&["shell", &verify_cmd]).await.is_ok() {
                    started_ok = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            if !started_ok {
                let _ = child.kill().await;
                let _ = child.wait().await;
                let _ = self.adb(&["shell", "rm", "-f", &remote_pidfile]).await;
                return Err(CoreError::coded(
                    "RECORDING_START_FAILED",
                    "Timed out waiting for Android screenrecord PID to start cleanly.",
                ));
            }
            Some(child)
        };
        *self.recording.lock().unwrap_or_else(|e| e.into_inner()) =
            AndroidRecordingState::Recording(AndroidRecordingSession {
                output_path: output_path.clone(),
                remote_path,
                remote_filename,
                remote_pidfile,
                width: w16,
                height: h16,
                child,
            });
        Ok(RecordingStatus {
            recording: true,
            output_path: Some(output_path),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: Some(w16),
            height: Some(h16),
            error: None,
        })
    }

    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        // Cancellation-safe RAII guard: if `record_stop` is cancelled mid-await or returns
        // an error, Drop synchronously restores `Stopping { session: Some(sess), .. }` so
        // the recoverable recording session is NEVER lost and the slot never wedges.
        struct RecordingStopGuard<'a> {
            state: &'a std::sync::Mutex<AndroidRecordingState>,
            session: Option<AndroidRecordingSession>,
        }
        impl<'a> RecordingStopGuard<'a> {
            fn session(&self) -> &AndroidRecordingSession {
                self.session
                    .as_ref()
                    .expect("RecordingStopGuard holds session until complete()")
            }
            fn session_mut(&mut self) -> &mut AndroidRecordingSession {
                self.session
                    .as_mut()
                    .expect("RecordingStopGuard holds session until complete()")
            }
            fn complete(mut self) -> AndroidRecordingSession {
                let sess = self
                    .session
                    .take()
                    .expect("RecordingStopGuard holds session until complete()");
                *self.state.lock().unwrap_or_else(|e| e.into_inner()) = AndroidRecordingState::Idle;
                sess
            }
        }
        impl Drop for RecordingStopGuard<'_> {
            fn drop(&mut self) {
                if let Some(sess) = self.session.take() {
                    *self.state.lock().unwrap_or_else(|e| e.into_inner()) =
                        AndroidRecordingState::Stopping {
                            output_path: sess.output_path.clone(),
                            width: sess.width,
                            height: sess.height,
                            session: Some(sess),
                        };
                }
            }
        }

        let _op_guard = self.record_op_lock.lock().await;
        let sess = {
            let mut rec_guard = self.recording.lock().unwrap_or_else(|e| e.into_inner());
            match std::mem::replace(&mut *rec_guard, AndroidRecordingState::Idle) {
                AndroidRecordingState::Idle => {
                    return Ok(RecordingStatus {
                        recording: false,
                        output_path: None,
                        frames: 0,
                        keyframes: 0,
                        rtp_packets: 0,
                        bytes_written: 0,
                        width: None,
                        height: None,
                        error: None,
                    });
                }
                AndroidRecordingState::Recording(s) => {
                    // Hold slot in `Stopping` state while stop/pull/validate runs so no
                    // concurrent `record_start` can grab the slot prematurely.
                    *rec_guard = AndroidRecordingState::Stopping {
                        output_path: s.output_path.clone(),
                        width: s.width,
                        height: s.height,
                        session: None,
                    };
                    s
                }
                AndroidRecordingState::Stopping {
                    output_path,
                    width,
                    height,
                    session,
                } => {
                    let Some(s) = session else {
                        *rec_guard = AndroidRecordingState::Stopping {
                            output_path,
                            width,
                            height,
                            session: None,
                        };
                        return Err(CoreError::coded(
                            "RECORDING_STOP_IN_PROGRESS",
                            "Android recording stop is already in progress.",
                        ));
                    };
                    *rec_guard = AndroidRecordingState::Stopping {
                        output_path: s.output_path.clone(),
                        width: s.width,
                        height: s.height,
                        session: None,
                    };
                    s
                }
            }
        };
        let mut stop_guard = RecordingStopGuard {
            state: &self.recording,
            session: Some(sess),
        };

        // 1. Verify `/proc/$pid/cmdline` still matches `screenrecord` AND our unique remote
        //    filename before sending SIGINT, and propagate signal delivery errors!
        let stop_cmd = format!(
            "if [ -f {pidfile} ]; then pid=$(cat {pidfile} 2>/dev/null); \
             if [ -n \"$pid\" ] && [ -r \"/proc/$pid/cmdline\" ] && tr '\\0' ' ' < \"/proc/$pid/cmdline\" | grep -F \"screenrecord\" | grep -F \"{filename}\" >/dev/null 2>&1; then \
               kill -INT \"$pid\" || exit 1; \
             fi; fi",
            pidfile = stop_guard.session().remote_pidfile,
            filename = stop_guard.session().remote_filename,
        );
        self.adb(&["shell", &stop_cmd]).await?;

        // 2. Wait for local `adb` child (if spawned) AND poll remote `/proc/$pid` until
        //    `screenrecord` explicitly reports EXITED so the MP4 `moov` atom is flushed before pull!
        if let Some(mut child) = stop_guard.session_mut().child.take() {
            if tokio::time::timeout(Duration::from_secs(4), child.wait())
                .await
                .is_err()
            {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        }
        let exit_poll_cmd = format!(
            "p=$(cat {pidfile} 2>/dev/null); \
             if [ -n \"$p\" ] && [ -r \"/proc/$p/cmdline\" ] && tr '\\0' ' ' < \"/proc/$p/cmdline\" | grep -F \"screenrecord\" | grep -F \"{filename}\" >/dev/null 2>&1; then \
               echo RUNNING; \
             else \
               echo EXITED; \
             fi",
            pidfile = stop_guard.session().remote_pidfile,
            filename = stop_guard.session().remote_filename,
        );
        let poll_sleep = if self.use_runner_for_recording {
            Duration::from_millis(5)
        } else {
            Duration::from_millis(150)
        };
        let mut remote_exited = false;
        for _ in 0..35 {
            let out = self.adb(&["shell", &exit_poll_cmd]).await?;
            if out.stdout_string().trim().eq_ignore_ascii_case("EXITED") {
                remote_exited = true;
                break;
            }
            tokio::time::sleep(poll_sleep).await;
        }
        if !remote_exited {
            let remote_keep = stop_guard.session_mut().remote_path.clone();
            return Err(CoreError::with_details(
                "RECORDING_STOP_TIMEOUT",
                format!(
                    "Remote Android screenrecord process did not confirm exit after SIGINT; retained remote recording at {remote_keep}."
                ),
                Some("Retry record_stop once the device finishes flushing the recording.".into()),
                serde_json::json!({ "remote_path": remote_keep }),
            ));
        }

        // 3. Pull into a temporary staging file in the destination directory, validate MP4
        //    (`ftyp` + `moov` atoms), set 0600, and atomically rename before deleting remote MP4!
        let output_path = stop_guard.session_mut().output_path.clone();
        let remote_path = stop_guard.session_mut().remote_path.clone();
        let remote_pidfile = stop_guard.session_mut().remote_pidfile.clone();
        let parent_dir = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent_dir)?;
        let base_name = output_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("recording.mp4");
        let staging_path =
            parent_dir.join(format!(".{base_name}.staging.{}", uuid::Uuid::new_v4()));
        let staging_s = staging_path.to_string_lossy().into_owned();
        if let Err(err) = self.adb(&["pull", &remote_path, &staging_s]).await {
            let _ = std::fs::remove_file(&staging_path);
            return Err(err);
        }
        let bytes_written = match validate_mp4_file_has_ftyp_and_moov(&staging_path) {
            Ok(sz) => sz,
            Err(err) => {
                let _ = std::fs::remove_file(&staging_path);
                return Err(CoreError::with_details(
                    err.code(),
                    format!("{err} Retained remote recording at {remote_path}."),
                    Some(
                        "Retry record_stop or pull the remote MP4 manually via `adb pull`.".into(),
                    ),
                    serde_json::json!({ "remote_path": remote_path }),
                ));
            }
        };

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&staging_path, std::fs::Permissions::from_mode(0o600));
        }
        if let Err(err) = std::fs::rename(&staging_path, &output_path) {
            let _ = std::fs::remove_file(&staging_path);
            return Err(err.into());
        }

        // 4. ONLY AFTER validated staging file was atomically renamed into place:
        //    delete remote MP4 + pidfile and release the recording slot!
        let _ = self
            .adb(&["shell", "rm", "-f", &remote_path, &remote_pidfile])
            .await;
        let finished = stop_guard.complete();

        Ok(RecordingStatus {
            recording: false,
            output_path: Some(finished.output_path),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written,
            width: Some(finished.width),
            height: Some(finished.height),
            error: None,
        })
    }

    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        let guard = self.recording.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            AndroidRecordingState::Recording(sess) => {
                let bytes_written = std::fs::metadata(&sess.output_path)
                    .map(|m| m.len())
                    .unwrap_or(0);
                Ok(RecordingStatus {
                    recording: true,
                    output_path: Some(sess.output_path.clone()),
                    frames: 0,
                    keyframes: 0,
                    rtp_packets: 0,
                    bytes_written,
                    width: Some(sess.width),
                    height: Some(sess.height),
                    error: None,
                })
            }
            AndroidRecordingState::Stopping {
                output_path,
                width,
                height,
                ..
            } => {
                let bytes_written = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
                Ok(RecordingStatus {
                    recording: true,
                    output_path: Some(output_path.clone()),
                    frames: 0,
                    keyframes: 0,
                    rtp_packets: 0,
                    bytes_written,
                    width: Some(*width),
                    height: Some(*height),
                    error: Some("stopping/pending_pull".to_string()),
                })
            }
            AndroidRecordingState::Idle => Ok(RecordingStatus {
                recording: false,
                output_path: None,
                frames: 0,
                keyframes: 0,
                rtp_packets: 0,
                bytes_written: 0,
                width: None,
                height: None,
                error: None,
            }),
        }
    }

    async fn resolve_url_bundle(
        &self,
        url: &str,
        explicit_bundle_id: Option<&str>,
    ) -> CoreResult<Option<String>> {
        agent_iphone_protocol::validate_url(url)?;
        if let Some(explicit) = explicit_bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(Some(explicit.to_string()));
        }
        let scheme = url
            .split_once(':')
            .map(|(s, _)| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let is_standard = matches!(scheme.as_str(), "http" | "https" | "tel" | "sms" | "mailto");
        let quoted_url = shell_single_quote(url)?;
        let resolve_out = self
            .adb(&[
                "shell",
                "cmd",
                "package",
                "resolve-activity",
                "--brief",
                "-a",
                "android.intent.action.VIEW",
                "-d",
                &quoted_url,
            ])
            .await;
        let resolved_pkg = match resolve_out {
            Ok(out) => parse_android_resolve_activity_package(&out.stdout_string()),
            Err(_) if is_standard => None,
            Err(err) => {
                return Err(CoreError::with_details(
                    "UNRESOLVED_CUSTOM_URL_SCHEME",
                    format!(
                        "Refusing to open custom URL scheme {scheme:?} on Android: failed to pre-resolve target package via `cmd package resolve-activity`: {err}"
                    ),
                    Some(
                        "Pass an explicit bundle_id/package name or ensure ADB connectivity."
                            .into(),
                    ),
                    serde_json::json!({ "scheme": scheme, "url": url }),
                ));
            }
        };
        if is_standard {
            return Ok(resolved_pkg);
        }
        if let Some(pkg) = resolved_pkg {
            return Ok(Some(pkg));
        }
        Err(CoreError::with_details(
            "UNRESOLVED_CUSTOM_URL_SCHEME",
            format!(
                "Refusing to open custom URL scheme {scheme:?} on Android: unable to pre-resolve target package via `cmd package resolve-activity`."
            ),
            Some(
                "Pass an explicit bundle_id/package name or ensure the target app is installed."
                    .into(),
            ),
            serde_json::json!({ "scheme": scheme, "url": url }),
        ))
    }

    async fn open_url(&self, url: &str, bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        agent_iphone_protocol::validate_url(url)?;
        let quoted_url = shell_single_quote(url)?;
        let pkg = bundle_id.map(str::trim).filter(|s| !s.is_empty());
        let quoted_pkg = match pkg {
            Some(p) => Some(shell_single_quote(p)?),
            None => None,
        };
        let mut args = vec![
            "shell",
            "am",
            "start",
            "-W",
            "-a",
            "android.intent.action.VIEW",
            "-d",
            quoted_url.as_str(),
        ];
        if let Some(ref qp) = quoted_pkg {
            args.push(qp.as_str());
        }
        let _ = self.adb(&args).await?;
        Ok((pkg.unwrap_or("android.intent.action.VIEW").to_string(), 0))
    }

    async fn install_app(&self, local_path: &Path, upgrade: bool) -> CoreResult<Value> {
        let path_str = local_path.to_string_lossy();
        let out = if upgrade {
            self.adb(&["install", "-r", &path_str]).await?
        } else {
            self.adb(&["install", &path_str]).await?
        };
        Ok(serde_json::json!({
            "ok": true,
            "platform": "android",
            "local_path": path_str,
            "upgraded": upgrade,
            "stdout": out.stdout_string().trim(),
        }))
    }

    async fn uninstall_app(&self, bundle_id: &str) -> CoreResult<()> {
        let _ = self.adb(&["uninstall", bundle_id]).await?;
        Ok(())
    }
}

#[async_trait]
impl DeviceDriver for AndroidAdbDriver {
    fn target_platform(&self) -> TargetPlatform {
        TargetPlatform::AndroidAdb
    }

    fn capabilities(&self) -> DeviceDriverCapabilities {
        DeviceDriverCapabilities::probe_host(TargetPlatform::AndroidAdb)
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        PhoneBackend::list_devices(self).await
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        PhoneBackend::status(self).await
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        PhoneBackend::screenshot(self, jpeg).await
    }

    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        PhoneBackend::read_ax(self, max_age, full, include_offscreen, raw).await
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::tap(self, hx, hy).await
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::double_tap(self, hx, hy).await
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        PhoneBackend::long_press(self, hx, hy, hold_secs).await
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        PhoneBackend::drag(self, x1, y1, x2, y2, duration_secs, steps).await
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        PhoneBackend::type_text(self, text, type_method, clear, submit).await
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        PhoneBackend::press_key(self, key_spec, count).await
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        PhoneBackend::press_button(self, button, hold_ms).await
    }

    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        PhoneBackend::list_apps(self, include_hidden, include_internal, query).await
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        PhoneBackend::launch_app(self, bundle_id, arguments, kill_existing, environment).await
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        PhoneBackend::terminate_app(self, bundle_id).await
    }
}

const DEFAULT_X86SIM_LAUNCH_TIMEOUT_SECS: u64 = 30;
const X86SIM_LAUNCH_TIMEOUT_ENV: &str = "AGENT_IPHONE_X86SIM_LAUNCH_TIMEOUT_SECS";
const DEFAULT_X86SIM_CMD_TIMEOUT_SECS: u64 = 20;
const X86SIM_CMD_TIMEOUT_ENV: &str = "AGENT_IPHONE_X86SIM_CMD_TIMEOUT_SECS";
const X86SIM_STATUS_CACHE_TTL: Duration = Duration::from_secs(5);

fn x86sim_launch_timeout() -> Duration {
    let secs = std::env::var(X86SIM_LAUNCH_TIMEOUT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|s| s.clamp(1, 300))
        .unwrap_or(DEFAULT_X86SIM_LAUNCH_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

fn x86sim_cmd_timeout() -> Duration {
    let secs = std::env::var(X86SIM_CMD_TIMEOUT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|s| s.clamp(1, 300))
        .unwrap_or(DEFAULT_X86SIM_CMD_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

/// Fast zero-decode PNG `(width, height)` parser reading only the 24-byte IHDR header.
fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 24 || &bytes[0..8] != PNG_SIG || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h))
}

/// Native Linux virtual iOS device driver backed by `x86sim` (local iOS arm64 simulator runtime,
/// e.g. `bench-ocr` / `iosmux` virtual devices).
pub struct X86SimDriver {
    phone: Option<String>,
    bin: String,
    env: Vec<(String, String)>,
    runner: Arc<dyn SubprocessRunner>,
    /// Cached physical pixel dimensions `(w, h)` for HID `0..65535` -> pixel coordinate mapping.
    screen_pixels: Mutex<(u32, u32)>,
    /// Cached logical point dimensions `(w, h)` from `snapshot --json`.
    screen_points: Mutex<(f64, f64)>,
    cached_status: Mutex<Option<(std::time::Instant, PhysicalDeviceInfo)>>,
    temp_seq: AtomicU64,
    launch_timeout: Option<Duration>,
    cmd_timeout: Option<Duration>,
    #[cfg(unix)]
    simhid_socket_override: Option<PathBuf>,
}

impl X86SimDriver {
    /// Construct a new `X86SimDriver` targeting an optional device name (`--phone <name>`).
    pub fn new(phone: Option<String>) -> Self {
        let (bin, env) = match resolve_x86sim_launcher() {
            Some(resolved) => (resolved.bin.to_string_lossy().into_owned(), resolved.env),
            None => ("x86sim".to_string(), Vec::new()),
        };
        Self::with_runner_and_env(phone, bin, env, Arc::new(TokioSubprocessRunner))
    }

    pub fn with_runner(
        phone: Option<String>,
        bin: String,
        runner: Arc<dyn SubprocessRunner>,
    ) -> Self {
        Self::with_runner_and_env(phone, bin, Vec::new(), runner)
    }

    pub fn with_runner_and_env(
        phone: Option<String>,
        bin: String,
        env: Vec<(String, String)>,
        runner: Arc<dyn SubprocessRunner>,
    ) -> Self {
        let phone = phone
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("booted"));
        Self {
            phone,
            bin,
            env,
            runner,
            screen_pixels: Mutex::new((804, 1748)),
            screen_points: Mutex::new((402.0, 874.0)),
            cached_status: Mutex::new(None),
            temp_seq: AtomicU64::new(1),
            launch_timeout: None,
            cmd_timeout: None,
            #[cfg(unix)]
            simhid_socket_override: None,
        }
    }

    #[cfg(test)]
    pub fn with_launch_timeout(mut self, timeout: Duration) -> Self {
        self.launch_timeout = Some(timeout);
        self
    }

    #[cfg(test)]
    pub fn with_cmd_timeout(mut self, timeout: Duration) -> Self {
        self.cmd_timeout = Some(timeout);
        self
    }

    #[cfg(all(test, unix))]
    pub fn with_simhid_socket(mut self, path: PathBuf) -> Self {
        self.simhid_socket_override = Some(path);
        self
    }

    fn effective_cmd_timeout(&self) -> Duration {
        self.cmd_timeout.unwrap_or_else(x86sim_cmd_timeout)
    }

    #[cfg(unix)]
    fn resolve_simhid_socket(&self) -> Option<PathBuf> {
        if let Some(ref custom) = self.simhid_socket_override {
            return custom.exists().then(|| custom.clone());
        }
        let phone = self.phone.as_deref()?;
        let root = self
            .env
            .iter()
            .find(|(k, _)| k == "X86SIM_ROOT")
            .map(|(_, v)| PathBuf::from(v))
            .or_else(|| {
                std::env::var_os("X86SIM_ROOT")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .or_else(|| {
                std::env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(|h| PathBuf::from(h).join(".local/share/x86sim"))
            })?;
        for prefix in ["device-a64-", "device-"] {
            let candidate = root
                .join("var")
                .join(format!("{prefix}{phone}"))
                .join("data")
                .join("simhid.sock");
            if candidate.exists() {
                return Some(candidate);
            }
        }
        None
    }

    /// Resample a 16-bit HID polyline to `target_samples` evenly spaced waypoints when requested,
    /// always preserving the exact start and end coordinates.
    #[cfg(unix)]
    fn resample_hid_polyline(points: &[(u16, u16)], samples: Option<usize>) -> Vec<(u16, u16)> {
        let Some(target) = samples else {
            return points.to_vec();
        };
        if target <= 2 || points.len() < 2 || target == points.len() {
            return points.to_vec();
        }
        let mut cum = Vec::with_capacity(points.len());
        cum.push(0.0f64);
        let mut total = 0.0f64;
        for pair in points.windows(2) {
            let dx = f64::from(pair[1].0) - f64::from(pair[0].0);
            let dy = f64::from(pair[1].1) - f64::from(pair[0].1);
            total += (dx * dx + dy * dy).sqrt();
            cum.push(total);
        }
        if total <= 1e-6 {
            return vec![points[0], *points.last().unwrap_or(&points[0])];
        }
        let mut out = Vec::with_capacity(target);
        let mut seg_idx = 0usize;
        for i in 0..target {
            let d = if i + 1 == target {
                total
            } else {
                total * (i as f64) / ((target - 1) as f64)
            };
            while seg_idx + 1 < cum.len() - 1 && cum[seg_idx + 1] < d {
                seg_idx += 1;
            }
            let seg_len = (cum[seg_idx + 1] - cum[seg_idx]).max(1e-9);
            let t = ((d - cum[seg_idx]) / seg_len).clamp(0.0, 1.0);
            let (x0, y0) = points[seg_idx];
            let (x1, y1) = points[seg_idx + 1];
            let x = (f64::from(x0) + (f64::from(x1) - f64::from(x0)) * t)
                .round()
                .clamp(0.0, 65535.0) as u16;
            let y = (f64::from(y0) + (f64::from(y1) - f64::from(y0)) * t)
                .round()
                .clamp(0.0, 65535.0) as u16;
            out.push((x, y));
        }
        out
    }

    #[cfg(unix)]
    async fn send_simhid_strokes(
        sock_path: &Path,
        strokes: &[agent_iphone_protocol::StrokeSegment],
        gap_ms: u64,
    ) -> CoreResult<()> {
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixStream;

        // `indigohid` drops `touch move` events that arrive within 16ms of the prior message
        // (matching SimulatorKit's 60Hz digitizer dedup). Keep every step >= 18ms so zero
        // polyline vertices are silently discarded while still tracing 10-30x faster than
        // spawning per-segment `x86sim swipe` subprocesses.
        const MIN_MOVE_STEP_MS: u64 = 18;

        let mut stream =
            tokio::time::timeout(Duration::from_secs(3), UnixStream::connect(sock_path))
                .await
                .map_err(|_| {
                    CoreError::coded(
                        "X86SIM_HID_TIMEOUT",
                        format!(
                            "Timed out connecting to x86sim simhid socket {}",
                            sock_path.display()
                        ),
                    )
                })?
                .map_err(|e| {
                    CoreError::coded(
                        "X86SIM_HID_ERROR",
                        format!(
                            "Failed connecting to x86sim simhid socket {}: {e}",
                            sock_path.display()
                        ),
                    )
                })?;

        let gap = Duration::from_millis(gap_ms.clamp(10, 2000));
        for (stroke_idx, seg) in strokes.iter().enumerate() {
            if seg.points.len() < 2 {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "stroke requires at least 2 waypoints",
                ));
            }
            let pts = Self::resample_hid_polyline(&seg.points, seg.samples);
            let move_steps = (pts.len() - 1).max(1);
            let dur_ms = (seg.duration_secs.clamp(0.05, 30.0) * 1000.0).round() as u64;
            let step_ms = (dur_ms / move_steps as u64).max(MIN_MOVE_STEP_MS);

            let (x0, y0) = pts[0];
            let down_line = format!(
                "touch down {:.6} {:.6}\n",
                f64::from(x0) / 65535.0,
                f64::from(y0) / 65535.0
            );
            stream.write_all(down_line.as_bytes()).await.map_err(|e| {
                CoreError::coded("X86SIM_HID_ERROR", format!("simhid write failed: {e}"))
            })?;
            stream.flush().await.map_err(|e| {
                CoreError::coded("X86SIM_HID_ERROR", format!("simhid flush failed: {e}"))
            })?;
            tokio::time::sleep(Duration::from_millis(step_ms)).await;

            for &(hx, hy) in pts.iter().skip(1) {
                let move_line = format!(
                    "touch move {:.6} {:.6}\n",
                    f64::from(hx) / 65535.0,
                    f64::from(hy) / 65535.0
                );
                stream.write_all(move_line.as_bytes()).await.map_err(|e| {
                    CoreError::coded("X86SIM_HID_ERROR", format!("simhid write failed: {e}"))
                })?;
                stream.flush().await.map_err(|e| {
                    CoreError::coded("X86SIM_HID_ERROR", format!("simhid flush failed: {e}"))
                })?;
                tokio::time::sleep(Duration::from_millis(step_ms)).await;
            }

            let &(lx, ly) = pts.last().unwrap_or(&pts[0]);
            let up_line = format!(
                "touch up {:.6} {:.6}\n",
                f64::from(lx) / 65535.0,
                f64::from(ly) / 65535.0
            );
            stream.write_all(up_line.as_bytes()).await.map_err(|e| {
                CoreError::coded("X86SIM_HID_ERROR", format!("simhid write failed: {e}"))
            })?;
            stream.flush().await.map_err(|e| {
                CoreError::coded("X86SIM_HID_ERROR", format!("simhid flush failed: {e}"))
            })?;

            if stroke_idx + 1 < strokes.len() {
                let wait_ms = seg.after_ms.map(|ms| ms.clamp(10, 5000));
                tokio::time::sleep(wait_ms.map(Duration::from_millis).unwrap_or(gap)).await;
            }
        }
        Ok(())
    }

    fn is_transient_openurl_timeout(err: &CoreError) -> bool {
        let msg = err.to_string().to_ascii_lowercase();
        err.code() == "TIMEOUT"
            || msg.contains("exit 60")
            || msg.contains("nsposixerrordomain")
            || msg.contains("code=60")
            || msg.contains("timed out")
    }

    fn build_args(&self, args: &[&str]) -> Vec<String> {
        let mut out = Vec::with_capacity(args.len() + 2);
        if let Some(ref phone) = self.phone {
            out.push("--phone".to_string());
            out.push(phone.clone());
        }
        out.extend(args.iter().map(|s| (*s).to_string()));
        out
    }

    fn format_args_for_error(args: &[&str]) -> String {
        if args.first().copied() == Some("type") {
            let mut safe = vec!["type", "<redacted>"];
            for &arg in args.iter().skip(2) {
                if arg.starts_with('-') {
                    safe.push(arg);
                } else {
                    safe.push("<redacted>");
                }
            }
            return safe.join(" ");
        }
        args.join(" ")
    }

    fn scrub_detail_for_args(args: &[&str], detail: &str) -> String {
        if args.first().copied() != Some("type") {
            return detail.to_string();
        }
        let mut scrubbed = detail.to_string();
        for &arg in args.iter().skip(1) {
            if !arg.is_empty() && !arg.starts_with('-') {
                scrubbed = scrubbed.replace(arg, "<redacted>");
            }
        }
        scrubbed
    }

    async fn run_cmd_with_timeout(
        &self,
        args: &[&str],
        timeout: Duration,
        hint_env: &str,
    ) -> CoreResult<SubprocessOutput> {
        let full_args = self.build_args(args);
        let safe_cmd = Self::format_args_for_error(args);
        let out = tokio::time::timeout(
            timeout,
            self.runner.run_with_env(&self.bin, &full_args, &self.env),
        )
        .await
        .map_err(|_| {
            CoreError::with_hint(
                "TIMEOUT",
                format!(
                    "x86sim {safe_cmd} timed out after {:.1}s",
                    timeout.as_secs_f64()
                ),
                format!(
                    "Retry or increase {hint_env} if the simulator requires longer to respond."
                ),
            )
        })??;
        if !out.success() {
            let stderr = out.stderr_string();
            let stdout = out.stdout_string();
            let raw_detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().to_string()
            };
            let detail = Self::scrub_detail_for_args(args, &raw_detail);
            return Err(CoreError::coded(
                "X86SIM_FAILED",
                format!(
                    "x86sim {safe_cmd} failed (exit {}): {detail}",
                    out.status_code
                ),
            ));
        }
        Ok(out)
    }

    async fn run_cmd(&self, args: &[&str]) -> CoreResult<SubprocessOutput> {
        self.run_cmd_with_timeout(args, self.effective_cmd_timeout(), X86SIM_CMD_TIMEOUT_ENV)
            .await
    }

    async fn run_cmd_with_stdin(
        &self,
        args: &[&str],
        stdin: &[u8],
    ) -> CoreResult<SubprocessOutput> {
        let full_args = self.build_args(args);
        let safe_cmd = Self::format_args_for_error(args);
        let timeout = self.effective_cmd_timeout();
        let out = tokio::time::timeout(
            timeout,
            self.runner
                .run_with_stdin_and_env(&self.bin, &full_args, stdin, &self.env),
        )
        .await
        .map_err(|_| {
            CoreError::with_hint(
                "TIMEOUT",
                format!(
                    "x86sim {safe_cmd} timed out after {:.1}s",
                    timeout.as_secs_f64()
                ),
                format!(
                    "Retry or increase {X86SIM_CMD_TIMEOUT_ENV} if the simulator requires longer to respond."
                ),
            )
        })??;
        if !out.success() {
            let stderr = out.stderr_string();
            let detail = Self::scrub_detail_for_args(args, stderr.trim());
            return Err(CoreError::coded(
                "X86SIM_FAILED",
                format!(
                    "x86sim {safe_cmd} failed (exit {}): {detail}",
                    out.status_code
                ),
            ));
        }
        Ok(out)
    }

    async fn hid_to_pixels(&self, hx: u16, hy: u16) -> (u32, u32) {
        let (w, h) = *self.screen_pixels.lock().await;
        let w = w.max(1) as f64;
        let h = h.max(1) as f64;
        let px = ((hx as f64 / 65535.0) * (w - 1.0))
            .round()
            .clamp(0.0, w - 1.0) as u32;
        let py = ((hy as f64 / 65535.0) * (h - 1.0))
            .round()
            .clamp(0.0, h - 1.0) as u32;
        (px, py)
    }

    #[allow(clippy::type_complexity)]
    fn parse_device_list(
        stdout: &str,
    ) -> Vec<(String, String, Option<(u32, u32)>, Option<String>)> {
        let mut devices = Vec::new();
        for raw_line in stdout.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("NAME") || line.starts_with("DIR") {
                continue;
            }
            // Typical line: "device-a64-bench-ocr  iPhone 17 Pro  804x1748  iOS 27.2  bench-ocr"
            let tokens: Vec<&str> = line.split_whitespace().collect();
            if tokens.len() < 2 {
                continue;
            }
            let name = tokens.last().copied().unwrap_or(tokens[0]).to_string();
            let mut dims = None;
            let mut ios_ver = None;
            for (idx, tok) in tokens.iter().enumerate() {
                if let Some((w_s, h_s)) = tok.split_once('x')
                    && let (Ok(w), Ok(h)) = (w_s.parse::<u32>(), h_s.parse::<u32>())
                    && w > 50
                    && h > 50
                {
                    dims = Some((w, h));
                }
                if tok.eq_ignore_ascii_case("iOS")
                    && let Some(next) = tokens.get(idx + 1)
                {
                    ios_ver = Some((*next).to_string());
                }
            }
            let model = if tokens.len() >= 4 {
                tokens[1..tokens.len().saturating_sub(1)].join(" ")
            } else {
                "iPhone".to_string()
            };
            devices.push((name, model, dims, ios_ver));
        }
        devices
    }

    fn parse_snapshot_json(raw: &str) -> CoreResult<AxScreen> {
        let val: Value = serde_json::from_str(raw).map_err(|e| {
            CoreError::coded(
                "X86SIM_PARSE_ERROR",
                format!("Failed to parse x86sim snapshot JSON: {e}"),
            )
        })?;
        let (width, height) = val
            .get("screen")
            .and_then(Value::as_array)
            .filter(|a| a.len() >= 2)
            .map(|a| {
                (
                    a[0].as_f64().unwrap_or(402.0),
                    a[1].as_f64().unwrap_or(874.0),
                )
            })
            .unwrap_or((402.0, 874.0));

        let mut app_map: HashMap<String, (i64, Option<String>)> = HashMap::new();
        if let Some(front) = val.get("front").and_then(Value::as_array) {
            for b in front.iter().filter_map(Value::as_str) {
                app_map
                    .entry(b.to_string())
                    .or_insert((1, Some(b.to_string())));
            }
        }

        let mut elements = Vec::new();
        if let Some(arr) = val.get("elements").and_then(Value::as_array) {
            for (idx, item) in arr.iter().enumerate() {
                let raw_ref = item
                    .get("ref")
                    .and_then(Value::as_str)
                    .map(|s| s.trim_start_matches('@').to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("e{}", idx + 1));
                let role = item
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("element")
                    .to_string();
                let label = item
                    .get("label")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let value = item.get("value").and_then(|v| match v {
                    Value::String(s) if !s.is_empty() => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    Value::Bool(b) => Some(b.to_string()),
                    _ => None,
                });
                let identifier = item
                    .get("id")
                    .or_else(|| item.get("identifier"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let hint = item
                    .get("hint")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let frame = item.get("frame").and_then(|f| {
                    if let Some(a) = f.as_array()
                        && a.len() >= 4
                    {
                        Some(AxRect {
                            x: a[0].as_f64()?,
                            y: a[1].as_f64()?,
                            w: a[2].as_f64()?,
                            h: a[3].as_f64()?,
                        })
                    } else if f.is_object() {
                        Some(AxRect {
                            x: f.get("x")?.as_f64()?,
                            y: f.get("y")?.as_f64()?,
                            w: f.get("w").or_else(|| f.get("width"))?.as_f64()?,
                            h: f.get("h").or_else(|| f.get("height"))?.as_f64()?,
                        })
                    } else {
                        None
                    }
                });
                let pid = item.get("pid").and_then(Value::as_i64).unwrap_or(1);
                if let Some(app_bundle) = item.get("app").and_then(Value::as_str) {
                    app_map.insert(app_bundle.to_string(), (pid, Some(app_bundle.to_string())));
                }
                let traits = item
                    .get("traits")
                    .and_then(Value::as_array)
                    .map(|t| {
                        t.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let enabled = item.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                let selected = item
                    .get("selected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let focused = item
                    .get("focused")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                elements.push(AxElement {
                    id: raw_ref,
                    role,
                    label,
                    value,
                    identifier,
                    hint,
                    frame,
                    traits,
                    enabled,
                    selected,
                    focused,
                    parent: None,
                    depth: 1,
                    pid,
                    app_pid: Some(pid),
                    on_screen: true,
                    raw: None,
                    key: None,
                });
            }
        }

        let apps = app_map
            .into_iter()
            .map(|(bundle, (pid, _))| AxAppInfo {
                name: bundle.rsplit('.').next().map(ToString::to_string),
                pid,
                bundle_id: Some(bundle),
            })
            .collect();
        let element_count = elements.len();
        Ok(AxScreen {
            width,
            height,
            apps,
            elements,
            element_count,
        })
    }
}

#[async_trait]
impl PhoneBackend for X86SimDriver {
    fn platform(&self) -> &'static str {
        "x86sim"
    }

    fn known_udid(&self) -> Option<String> {
        self.phone.clone()
    }

    fn default_ax_probe_timeout(&self) -> Duration {
        Duration::from_millis(8000)
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        let timeout = self.effective_cmd_timeout();
        let out = tokio::time::timeout(
            timeout,
            self.runner
                .run_with_env(&self.bin, &["device".into(), "list".into()], &self.env),
        )
        .await
        .map_err(|_| {
            CoreError::with_hint(
                "TIMEOUT",
                format!(
                    "x86sim device list timed out after {:.1}s",
                    timeout.as_secs_f64()
                ),
                format!(
                    "Retry or increase {X86SIM_CMD_TIMEOUT_ENV} if the simulator requires longer to respond."
                ),
            )
        })??;
        if !out.success() {
            return Err(CoreError::coded(
                "X86SIM_FAILED",
                format!(
                    "x86sim device list failed (exit {}): {}",
                    out.status_code,
                    out.stderr_string().trim()
                ),
            ));
        }
        let parsed = Self::parse_device_list(&out.stdout_string());
        Ok(parsed
            .into_iter()
            .map(|(name, model, _dims, ios_ver)| DiscoveredDevice {
                udid: name.clone(),
                connection_type: "x86sim".to_string(),
                transport: TransportKind::Usb,
                name: Some(name),
                product_type: Some(model),
                ios_version: ios_ver,
                address: None,
                port: None,
                paired: true,
            })
            .collect())
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        if let Some((cached_at, mut info)) = self.cached_status.lock().await.clone()
            && cached_at.elapsed() < X86SIM_STATUS_CACHE_TTL
        {
            let (pw, ph) = *self.screen_pixels.lock().await;
            let (pt_w, pt_h) = *self.screen_points.lock().await;
            let computed_scale = if pt_w >= 1.0 {
                ((f64::from(pw) / pt_w) * 10.0).round() / 10.0
            } else if pw.min(ph) >= 1000 {
                3.0
            } else {
                2.0
            };
            info.screen_width = Some(pw);
            info.screen_height = Some(ph);
            info.point_width = Some(pt_w.round() as u32);
            info.point_height = Some(pt_h.round() as u32);
            info.scale = Some(computed_scale);
            info.orientation = if pw > ph {
                Orientation::LandscapeLeft
            } else {
                Orientation::Portrait
            };
            return Ok(info);
        }
        let timeout = self.effective_cmd_timeout();
        let out = tokio::time::timeout(
            timeout,
            self.runner
                .run_with_env(&self.bin, &["device".into(), "list".into()], &self.env),
        )
        .await
        .map_err(|_| {
            CoreError::with_hint(
                "TIMEOUT",
                format!(
                    "x86sim device list timed out after {:.1}s",
                    timeout.as_secs_f64()
                ),
                format!(
                    "Retry or increase {X86SIM_CMD_TIMEOUT_ENV} if the simulator requires longer to respond."
                ),
            )
        })??;
        let parsed = if out.success() {
            Self::parse_device_list(&out.stdout_string())
        } else {
            Vec::new()
        };
        let picked = self
            .phone
            .as_deref()
            .and_then(|target| parsed.iter().find(|(n, ..)| n == target))
            .or_else(|| parsed.first())
            .cloned();
        let (udid, model, dims, ios_ver) = picked.unwrap_or_else(|| {
            (
                self.phone
                    .clone()
                    .unwrap_or_else(|| "x86sim-default".to_string()),
                "iPhone".to_string(),
                Some((804, 1748)),
                None,
            )
        });
        if let Some((w, h)) = dims {
            *self.screen_pixels.lock().await = (w, h);
        }
        let (pw, ph) = *self.screen_pixels.lock().await;
        let (pt_w, pt_h) = *self.screen_points.lock().await;
        let computed_scale = if pt_w >= 1.0 {
            ((f64::from(pw) / pt_w) * 10.0).round() / 10.0
        } else if pw.min(ph) >= 1000 {
            3.0
        } else {
            2.0
        };
        let is_ipad = model.to_ascii_lowercase().contains("ipad");
        let info = PhysicalDeviceInfo {
            connected: true,
            udid: udid.clone(),
            device_name: Some(udid),
            product_type: Some(model),
            device_class: if is_ipad {
                DeviceClass::IPad
            } else {
                DeviceClass::IPhone
            },
            ios_version: Some(ios_ver.unwrap_or_else(|| "27.0".to_string())),
            build_version: None,
            transport: TransportKind::Usb,
            screen_width: Some(pw),
            screen_height: Some(ph),
            point_width: Some(pt_w.round() as u32),
            point_height: Some(pt_h.round() as u32),
            scale: Some(computed_scale),
            orientation: if pw > ph {
                Orientation::LandscapeLeft
            } else {
                Orientation::Portrait
            },
            locked: Some(false),
            lock_state_source: Some("x86sim".to_string()),
            warnings: vec![],
            developer_mode_enabled: Some(true),
            ddi_mounted: Some(true),
            rsd_services: vec![],
        };
        *self.cached_status.lock().await = Some((std::time::Instant::now(), info.clone()));
        Ok(info)
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        let seq = self.temp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!(
            "agent-iphone-x86sim-{}-{seq}.png",
            std::process::id()
        ));
        let path_str = tmp_path.to_string_lossy().into_owned();
        let res = self.run_cmd(&["screenshot", &path_str]).await;
        let png_bytes = match res {
            Ok(_) => {
                let bytes = std::fs::read(&tmp_path).map_err(|e| {
                    CoreError::coded(
                        "X86SIM_FAILED",
                        format!(
                            "Failed reading x86sim screenshot {}: {e}",
                            tmp_path.display()
                        ),
                    )
                });
                let _ = std::fs::remove_file(&tmp_path);
                bytes?
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(e);
            }
        };
        if !jpeg {
            if let Some((w, h)) = parse_png_dimensions(&png_bytes) {
                *self.screen_pixels.lock().await = (w, h);
                return Ok(png_bytes);
            }
            if let Ok(img) = image::load_from_memory(&png_bytes) {
                *self.screen_pixels.lock().await = (img.width(), img.height());
            }
            return Ok(png_bytes);
        }
        if let Ok(img) = image::load_from_memory(&png_bytes) {
            *self.screen_pixels.lock().await = (img.width(), img.height());
            let mut cur = Cursor::new(Vec::new());
            img.to_rgb8()
                .write_to(&mut cur, ImageFormat::Jpeg)
                .map_err(|e| {
                    CoreError::coded("IMAGE_ENCODE", format!("JPEG encode failed: {e}"))
                })?;
            return Ok(cur.into_inner());
        }
        Ok(png_bytes)
    }

    async fn list_apps(
        &self,
        _include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        let out = self.run_cmd(&["listapps", "--json"]).await?;
        let val: Value = serde_json::from_str(&out.stdout_string()).map_err(|e| {
            CoreError::coded(
                "X86SIM_PARSE_ERROR",
                format!("Failed to parse x86sim listapps JSON: {e}"),
            )
        })?;
        let q = query.map(|s| s.trim().to_ascii_lowercase());
        let mut apps = Vec::new();
        if let Some(map) = val.get("apps").and_then(Value::as_object) {
            for (bundle_id, meta) in map {
                let app_type = meta
                    .get("ApplicationType")
                    .and_then(Value::as_str)
                    .unwrap_or("System");
                let is_internal = app_type.eq_ignore_ascii_case("Internal")
                    || app_type.eq_ignore_ascii_case("Hidden");
                if is_internal && !include_internal {
                    continue;
                }
                let name = meta
                    .get("CFBundleDisplayName")
                    .or_else(|| meta.get("CFBundleName"))
                    .and_then(Value::as_str)
                    .unwrap_or(bundle_id.as_str())
                    .to_string();
                let version = meta
                    .get("CFBundleShortVersionString")
                    .or_else(|| meta.get("CFBundleVersion"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                if let Some(ref needle) = q
                    && !needle.is_empty()
                    && !bundle_id.to_ascii_lowercase().contains(needle)
                    && !name.to_ascii_lowercase().contains(needle)
                {
                    continue;
                }
                apps.push(AppInfoEntry {
                    bundle_id: bundle_id.clone(),
                    name,
                    version,
                    bundle_version: None,
                    is_removable: app_type.eq_ignore_ascii_case("User"),
                    is_first_party: bundle_id.starts_with("com.apple."),
                    is_developer_app: app_type.eq_ignore_ascii_case("User"),
                    is_hidden: false,
                    is_internal,
                });
            }
        }
        apps.sort_by_key(|a| a.name.to_lowercase());
        Ok(apps)
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        _arguments: &[String],
        kill_existing: bool,
        _environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        let timeout = self.launch_timeout.unwrap_or_else(x86sim_launch_timeout);
        let args: &[&str] = if kill_existing {
            &["launch", "--terminate-running-process", bundle_id]
        } else {
            &["launch", bundle_id]
        };
        let out = self
            .run_cmd_with_timeout(args, timeout, X86SIM_LAUNCH_TIMEOUT_ENV)
            .await?;
        let pid = out
            .stdout_string()
            .split_whitespace()
            .rev()
            .find_map(|tok| tok.trim_end_matches(':').parse::<u32>().ok())
            .unwrap_or(0);
        Ok(pid)
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        let _ = self.run_cmd(&["terminate", bundle_id]).await?;
        Ok(vec![])
    }

    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        Ok(vec![])
    }

    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        let dir = match direction.trim().to_ascii_lowercase().as_str() {
            "left" | "landscape_left" | "landscape-left" => "left",
            "right" | "landscape_right" | "landscape-right" => "right",
            _ => "portrait",
        };
        let _ = self.run_cmd(&["rotate", dir]).await?;
        Ok(dir.to_string())
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        let (px, py) = self.hid_to_pixels(hx, hy).await;
        let x_s = px.to_string();
        let y_s = py.to_string();
        let _ = self.run_cmd(&["tap", &x_s, &y_s]).await?;
        Ok(())
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::tap(self, hx, hy).await?;
        tokio::time::sleep(Duration::from_millis(75)).await;
        PhoneBackend::tap(self, hx, hy).await
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        let (px, py) = self.hid_to_pixels(hx, hy).await;
        let ms = (hold_secs.clamp(0.1, 10.0) * 1000.0).round() as u64;
        let x_s = px.to_string();
        let y_s = py.to_string();
        let ms_s = ms.to_string();
        let _ = self
            .run_cmd(&["swipe", &x_s, &y_s, &x_s, &y_s, &ms_s])
            .await?;
        Ok(())
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        _steps: usize,
    ) -> CoreResult<()> {
        let (px1, py1) = self.hid_to_pixels(x1, y1).await;
        let (px2, py2) = self.hid_to_pixels(x2, y2).await;
        let ms = (duration_secs.clamp(0.05, 10.0) * 1000.0).round() as u64;
        let a = px1.to_string();
        let b = py1.to_string();
        let c = px2.to_string();
        let d = py2.to_string();
        let e = ms.to_string();
        let _ = self.run_cmd(&["swipe", &a, &b, &c, &d, &e]).await?;
        Ok(())
    }

    async fn stroke(
        &self,
        points: &[(u16, u16)],
        duration_secs: f64,
        samples: Option<usize>,
    ) -> CoreResult<()> {
        if points.len() < 2 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "stroke requires at least 2 waypoints",
            ));
        }
        let seg = agent_iphone_protocol::StrokeSegment {
            points: points.to_vec(),
            duration_secs,
            samples,
            after_ms: None,
        };
        let _ = PhoneBackend::strokes(self, &[seg], 40).await?;
        Ok(())
    }

    async fn strokes(
        &self,
        strokes: &[agent_iphone_protocol::StrokeSegment],
        gap_ms: u64,
    ) -> CoreResult<usize> {
        if strokes.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "strokes requires at least 1 stroke",
            ));
        }
        #[cfg(unix)]
        if let Some(sock) = self.resolve_simhid_socket() {
            match Self::send_simhid_strokes(&sock, strokes, gap_ms).await {
                Ok(()) => return Ok(strokes.len()),
                Err(err) if err.code() == "INVALID_PARAMS" => return Err(err),
                Err(_) => {
                    // Fall through to subprocess `drag` fallback if simhid socket is unavailable.
                }
            }
        }
        let gap = Duration::from_millis(gap_ms.clamp(10, 2000));
        for (idx, seg) in strokes.iter().enumerate() {
            if seg.points.len() < 2 {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "stroke requires at least 2 waypoints",
                ));
            }
            let segs = seg.points.len() - 1;
            let per_seg_dur = (seg.duration_secs / segs as f64).max(0.05);
            let per_seg_steps = seg.samples.map(|s| (s / segs).max(2)).unwrap_or(6);
            for pair in seg.points.windows(2) {
                PhoneBackend::drag(
                    self,
                    pair[0].0,
                    pair[0].1,
                    pair[1].0,
                    pair[1].1,
                    per_seg_dur,
                    per_seg_steps,
                )
                .await?;
            }
            if idx + 1 < strokes.len() {
                tokio::time::sleep(gap).await;
            }
        }
        Ok(strokes.len())
    }

    async fn pinch(
        &self,
        cx: u16,
        cy: u16,
        scale: f64,
        _rotate_deg: f64,
        duration_secs: f64,
        _steps: usize,
    ) -> CoreResult<()> {
        let (pcx, pcy) = self.hid_to_pixels(cx, cy).await;
        let (w, h) = *self.screen_pixels.lock().await;
        let base_r = (w.min(h) as f64 * 0.18).max(40.0);
        let target_r = (base_r * scale.clamp(0.1, 4.0)).clamp(12.0, w.min(h) as f64 * 0.45);
        let ms = (duration_secs.clamp(0.1, 5.0) * 1000.0).round() as u64;
        let cx_s = pcx.to_string();
        let cy_s = pcy.to_string();
        let r1_s = (base_r.round() as u32).to_string();
        let r2_s = (target_r.round() as u32).to_string();
        let ms_s = ms.to_string();
        let _ = self
            .run_cmd(&["pinch", &cx_s, &cy_s, &r1_s, &r2_s, &ms_s])
            .await?;
        Ok(())
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        let name = match button {
            HardwareButton::Home => "home",
            HardwareButton::Lock => "lock",
            HardwareButton::VolumeUp => "volup",
            HardwareButton::VolumeDown => "voldown",
            HardwareButton::Siri => "siri",
            HardwareButton::Action => "action",
            _ => "home",
        };
        let ms = hold_ms.clamp(50, 5_000);
        let ms_s = ms.to_string();
        let _ = self.run_cmd(&["button", name, &ms_s]).await?;
        Ok(())
    }

    async fn type_text(
        &self,
        text: &str,
        _type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        let mut args: Vec<&str> = vec!["type", text];
        if clear {
            args.push("--clear");
        }
        if submit {
            args.push("--submit");
        }
        match self.run_cmd(&args).await {
            Ok(_) => Ok("x86sim_type".to_string()),
            Err(err)
                if err
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("no focused text field") =>
            {
                Err(CoreError::with_hint(
                    "NO_FOCUSED_FIELD",
                    err.to_string(),
                    "Tap or focus a text field first (or use `fill` with a target selector/coordinates) before typing.",
                ))
            }
            Err(err) => Err(err),
        }
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        let lower = key_spec.trim().to_ascii_lowercase();
        let mapped = match lower.as_str() {
            "enter" | "return" => "return",
            "backspace" | "delete" => "delete",
            "esc" | "escape" => "escape",
            "tab" => "tab",
            "space" => "space",
            "up" | "arrowup" => "up",
            "down" | "arrowdown" => "down",
            "left" | "arrowleft" => "left",
            "right" | "arrowright" => "right",
            other => other,
        };
        for _ in 0..count.max(1) {
            let _ = self.run_cmd(&["key", mapped]).await?;
        }
        Ok(())
    }

    async fn keep_awake_pulse(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn sleep_hid_and_display(&self) -> CoreResult<()> {
        Ok(())
    }

    async fn display_status(&self) -> CoreResult<Value> {
        let (pw, ph) = *self.screen_pixels.lock().await;
        Ok(serde_json::json!({
            "platform": "x86sim",
            "width": pw,
            "height": ph,
            "active": true,
        }))
    }

    async fn push_file(
        &self,
        _local_path: &Path,
        _remote_path: &str,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "push_file is not supported on backend \"x86sim\".",
        ))
    }

    async fn pull_file(
        &self,
        _remote_path: &str,
        _local_path: &Path,
        _overwrite: bool,
        _domain: FileDomain,
        _identifier: Option<&str>,
        _transport: FileTransport,
    ) -> CoreResult<u64> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "pull_file is not supported on backend \"x86sim\".",
        ))
    }

    async fn syslog_start(&self, _pid: Option<u32>) -> CoreResult<SyslogStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "syslog is not supported on backend \"x86sim\".",
        ))
    }

    async fn syslog_read(&self, _filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "syslog is not supported on backend \"x86sim\".",
        ))
    }

    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "syslog is not supported on backend \"x86sim\".",
        ))
    }

    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "syslog is not supported on backend \"x86sim\".",
        ))
    }

    async fn record_start(
        &self,
        _output_path: PathBuf,
        _display_id: i64,
        _rotation: u16,
        _max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "record is not supported on backend \"x86sim\".",
        ))
    }

    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "record is not supported on backend \"x86sim\".",
        ))
    }

    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        Err(CoreError::coded(
            "UNSUPPORTED",
            "record is not supported on backend \"x86sim\".",
        ))
    }

    async fn read_ax(
        &self,
        _max_age: Option<Duration>,
        _full: bool,
        include_offscreen: bool,
        _raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        let out = if include_offscreen {
            self.run_cmd(&["snapshot", "--all", "--json"]).await?
        } else {
            self.run_cmd(&["snapshot", "--json"]).await?
        };
        let screen = Self::parse_snapshot_json(&out.stdout_string())?;
        *self.screen_points.lock().await = (screen.width, screen.height);
        Ok((0, screen))
    }

    async fn open_url(&self, url: &str, bundle_id: Option<&str>) -> CoreResult<(String, u32)> {
        let timeout = self.launch_timeout.unwrap_or_else(x86sim_launch_timeout);
        let first = self
            .run_cmd_with_timeout(&["openurl", url], timeout, X86SIM_LAUNCH_TIMEOUT_ENV)
            .await;
        if let Err(err) = first {
            if Self::is_transient_openurl_timeout(&err) {
                // On cold-started x86sim instances under multi-device load, `openurl` to HTTP(S)
                // URLs can fail with POSIX exit 60 (ETIMEDOUT) while MobileSafari finishes booting.
                // Pre-warm Safari (when appropriate) and retry `openurl` once.
                let is_http = url.starts_with("http://") || url.starts_with("https://");
                let target_bundle = bundle_id.unwrap_or("com.apple.mobilesafari");
                if is_http && target_bundle == "com.apple.mobilesafari" {
                    let _ = self
                        .run_cmd_with_timeout(
                            &["launch", "com.apple.mobilesafari"],
                            timeout,
                            X86SIM_LAUNCH_TIMEOUT_ENV,
                        )
                        .await;
                }
                let retry_backoff = if cfg!(test) {
                    Duration::from_millis(10)
                } else {
                    Duration::from_millis(1000)
                };
                tokio::time::sleep(retry_backoff).await;
                let _ = self
                    .run_cmd_with_timeout(&["openurl", url], timeout, X86SIM_LAUNCH_TIMEOUT_ENV)
                    .await?;
            } else {
                return Err(err);
            }
        }
        Ok((bundle_id.unwrap_or("com.apple.mobilesafari").to_string(), 0))
    }

    async fn get_appearance(&self) -> CoreResult<String> {
        let out = self.run_cmd(&["ui", "appearance"]).await?;
        let s = out.stdout_string().trim().to_ascii_lowercase();
        if s.contains("dark") {
            Ok("dark".to_string())
        } else {
            Ok("light".to_string())
        }
    }

    async fn set_appearance(&self, style: &str) -> CoreResult<String> {
        let s = if style.trim().eq_ignore_ascii_case("dark") {
            "dark"
        } else {
            "light"
        };
        let _ = self.run_cmd(&["ui", "appearance", s]).await?;
        Ok(s.to_string())
    }

    async fn get_clipboard(&self) -> CoreResult<ClipboardContent> {
        let out = self.run_cmd(&["pbpaste"]).await?;
        let text = out.stdout_string();
        if text.is_empty() {
            Ok(ClipboardContent::default())
        } else {
            Ok(ClipboardContent::from_plain_text(Some(text)))
        }
    }

    async fn set_clipboard_text(&self, text: &str) -> CoreResult<Value> {
        let _ = self
            .run_cmd_with_stdin(&["pbcopy"], text.as_bytes())
            .await?;
        Ok(serde_json::json!({
            "localOnly": true,
            "verified": true,
            "bytes": text.len(),
            "uti": "public.utf8-plain-text",
            "platform": "x86sim",
        }))
    }

    async fn ax_perform_action(
        &self,
        _key: Option<ObjKey>,
        element_id: Option<&str>,
        label: Option<&str>,
        action: AxAction,
    ) -> CoreResult<Value> {
        let action_name = match action {
            AxAction::Activate => "activate",
            AxAction::Increment => "increment",
            AxAction::Decrement => "decrement",
            AxAction::ScrollToVisible => "scroll",
            AxAction::ShowMenu => "activate",
            AxAction::MagicTap => "magic_tap",
            AxAction::Custom(_) => "activate",
        };
        let target = element_id
            .map(|id| {
                if id.starts_with('@') {
                    id.to_string()
                } else {
                    format!("@{id}")
                }
            })
            .or_else(|| label.map(ToString::to_string));
        let out = if let Some(ref t) = target {
            self.run_cmd(&["ax-action", action_name, t]).await?
        } else {
            self.run_cmd(&["ax-action", action_name]).await?
        };
        Ok(serde_json::json!({
            "method": "x86sim_ax_action",
            "action": action_name,
            "target": target,
            "output": out.stdout_string().trim(),
        }))
    }
}

#[async_trait]
impl DeviceDriver for X86SimDriver {
    fn target_platform(&self) -> TargetPlatform {
        TargetPlatform::X86Sim
    }

    fn capabilities(&self) -> DeviceDriverCapabilities {
        DeviceDriverCapabilities::probe_host(TargetPlatform::X86Sim)
    }

    async fn list_devices(&self) -> CoreResult<Vec<DiscoveredDevice>> {
        PhoneBackend::list_devices(self).await
    }

    async fn status(&self) -> CoreResult<PhysicalDeviceInfo> {
        PhoneBackend::status(self).await
    }

    async fn screenshot(&self, jpeg: bool) -> CoreResult<Vec<u8>> {
        PhoneBackend::screenshot(self, jpeg).await
    }

    async fn read_ax(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        PhoneBackend::read_ax(self, max_age, full, include_offscreen, raw).await
    }

    async fn tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::tap(self, hx, hy).await
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> CoreResult<()> {
        PhoneBackend::double_tap(self, hx, hy).await
    }

    async fn long_press(&self, hx: u16, hy: u16, hold_secs: f64) -> CoreResult<()> {
        PhoneBackend::long_press(self, hx, hy, hold_secs).await
    }

    async fn drag(
        &self,
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        PhoneBackend::drag(self, x1, y1, x2, y2, duration_secs, steps).await
    }

    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        PhoneBackend::press_button(self, button, hold_ms).await
    }

    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        PhoneBackend::type_text(self, text, type_method, clear, submit).await
    }

    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        PhoneBackend::press_key(self, key_spec, count).await
    }

    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        PhoneBackend::list_apps(self, include_hidden, include_internal, query).await
    }

    async fn launch_app(
        &self,
        bundle_id: &str,
        arguments: &[String],
        kill_existing: bool,
        environment: Option<&HashMap<String, String>>,
    ) -> CoreResult<u32> {
        PhoneBackend::launch_app(self, bundle_id, arguments, kill_existing, environment).await
    }

    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        PhoneBackend::terminate_app(self, bundle_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockPhoneBackend;
    use crate::policy::ControlPolicy;
    use crate::service::{PhoneAction, PhoneClient};
    use image::{Rgb, RgbImage};

    type MockRunnerHandler = Box<dyn Fn(&str, &[String]) -> SubprocessOutput + Send + Sync>;
    type MockStdinCall = (String, Vec<String>, Vec<u8>);

    struct MockSubprocessRunner {
        calls: Mutex<Vec<(String, Vec<String>)>>,
        stdin_calls: Mutex<Vec<MockStdinCall>>,
        handler: MockRunnerHandler,
    }

    impl MockSubprocessRunner {
        fn new<F>(f: F) -> Self
        where
            F: Fn(&str, &[String]) -> SubprocessOutput + Send + Sync + 'static,
        {
            Self {
                calls: Mutex::new(Vec::new()),
                stdin_calls: Mutex::new(Vec::new()),
                handler: Box::new(f),
            }
        }

        async fn recorded_calls(&self) -> Vec<(String, Vec<String>)> {
            self.calls.lock().await.clone()
        }

        async fn recorded_stdin_calls(&self) -> Vec<MockStdinCall> {
            self.stdin_calls.lock().await.clone()
        }
    }

    #[async_trait]
    impl SubprocessRunner for MockSubprocessRunner {
        async fn run(&self, program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
            self.calls
                .lock()
                .await
                .push((program.to_string(), args.to_vec()));
            Ok((self.handler)(program, args))
        }

        async fn run_with_stdin(
            &self,
            program: &str,
            args: &[String],
            stdin: &[u8],
        ) -> CoreResult<SubprocessOutput> {
            self.calls
                .lock()
                .await
                .push((program.to_string(), args.to_vec()));
            self.stdin_calls.lock().await.push((
                program.to_string(),
                args.to_vec(),
                stdin.to_vec(),
            ));
            Ok((self.handler)(program, args))
        }
    }

    fn synthetic_png(w: u32, h: u32) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb([20, 40, 80]));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        cur.into_inner()
    }

    #[test]
    fn parses_target_platforms_and_reports_honest_capabilities() {
        assert_eq!(
            TargetPlatform::parse("ios"),
            Some(TargetPlatform::PhysicalIos)
        );
        assert_eq!(
            TargetPlatform::parse("ios_simulator"),
            Some(TargetPlatform::IosSimulator)
        );
        assert_eq!(
            TargetPlatform::parse("android"),
            Some(TargetPlatform::AndroidAdb)
        );
        assert_eq!(TargetPlatform::AndroidAdb.as_str(), "android");

        let sim_caps = DeviceDriverCapabilities::for_platform(TargetPlatform::IosSimulator);
        assert!(
            !sim_caps.supports_ax_tree,
            "simctl-only iOS Simulator must honestly report supports_ax_tree=false"
        );
        let adb_caps = DeviceDriverCapabilities::for_platform(TargetPlatform::AndroidAdb);
        assert!(adb_caps.supports_ax_tree);

        let probed_sim = DeviceDriverCapabilities::probe_host(TargetPlatform::IosSimulator);
        assert_eq!(probed_sim.platform, TargetPlatform::IosSimulator);
        #[cfg(not(target_os = "macos"))]
        assert!(!probed_sim.host_available);
        let probed_ios = DeviceDriverCapabilities::probe_host(TargetPlatform::PhysicalIos);
        assert!(probed_ios.host_available);
    }

    #[tokio::test]
    async fn adapts_phone_backend_to_device_driver() {
        let mock = Arc::new(MockPhoneBackend::default());
        let driver = PhoneBackendDriverAdapter::new(mock, TargetPlatform::PhysicalIos);
        assert_eq!(driver.target_platform(), TargetPlatform::PhysicalIos);
        assert!(driver.capabilities().supports_ax_tree);
        let status = driver.status().await.unwrap();
        assert!(!status.udid.is_empty());
        driver.tap(1000, 2000).await.unwrap();
    }

    #[test]
    fn parses_simctl_devices_json() {
        let sample = r#"{
            "devices": {
                "com.apple.CoreSimulator.SimRuntime.iOS-18-2": [
                    {
                        "udid": "SIM-SHUTDOWN-0001",
                        "name": "iPhone 15",
                        "state": "Shutdown",
                        "isAvailable": true,
                        "deviceTypeIdentifier": "com.apple.CoreSimulator.SimDeviceType.iPhone-15"
                    },
                    {
                        "udid": "SIM-BOOTED-0002",
                        "name": "iPhone 16 Pro",
                        "state": "Booted",
                        "isAvailable": true,
                        "deviceTypeIdentifier": "com.apple.CoreSimulator.SimDeviceType.iPhone-16-Pro"
                    },
                    {
                        "udid": "SIM-UNAVAIL-0003",
                        "name": "iPhone 14",
                        "state": "Shutdown",
                        "isAvailable": false
                    }
                ]
            }
        }"#;

        let devices = parse_simctl_devices_json(sample).unwrap();
        assert_eq!(devices.len(), 2);
        // Booted simulator must sort first.
        assert_eq!(devices[0].udid, "SIM-BOOTED-0002");
        assert!(devices[0].paired);
        assert_eq!(devices[0].ios_version.as_deref(), Some("18.2"));
        assert_eq!(devices[0].name.as_deref(), Some("iPhone 16 Pro"));
        assert_eq!(devices[0].product_type.as_deref(), Some("iPhone-16-Pro"));
        assert_eq!(devices[1].udid, "SIM-SHUTDOWN-0001");
        assert!(!devices[1].paired);
    }

    #[test]
    fn parses_adb_devices_l_output() {
        let sample = "\
List of devices attached
emulator-5554          device product:sdk_gphone64_x86_64 model:Pixel_8_Pro device:emu64xa transport_id:1
192.168.1.50:5555      device product:husky model:Pixel_8_Pro device:husky transport_id:2
R5CR123456A            unauthorized usb:1-2 transport_id:3
";
        let devices = parse_adb_devices_output(sample);
        assert_eq!(devices.len(), 3);
        assert_eq!(devices[0].udid, "emulator-5554");
        assert!(devices[0].paired);
        assert_eq!(devices[0].transport, TransportKind::Usb);
        assert_eq!(devices[0].name.as_deref(), Some("Pixel 8 Pro"));
        assert_eq!(devices[1].udid, "192.168.1.50:5555");
        assert_eq!(devices[1].transport, TransportKind::Wifi);
        assert_eq!(devices[1].address.as_deref(), Some("192.168.1.50"));
        assert_eq!(devices[1].port, Some(5555));
        assert_eq!(devices[2].udid, "R5CR123456A");
        assert!(!devices[2].paired);
    }

    #[test]
    fn parses_uiautomator_xml_to_normalized_ax_screen() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.android.settings" content-desc="" clickable="false" enabled="true" focused="false" bounds="[0,0][1080,2400]">
    <node index="0" text="Network &amp; internet" resource-id="com.android.settings:id/title" class="android.widget.TextView" package="com.android.settings" content-desc="Network settings" clickable="true" enabled="true" focused="false" bounds="[72,320][980,460]" />
    <node index="1" text="" resource-id="com.android.settings:id/search_btn" class="android.widget.ImageButton" package="com.android.settings" content-desc="Search settings" clickable="true" enabled="true" focused="false" bounds="[920,100][1040,220]" />
    <node index="2" text="Wi-Fi" resource-id="com.android.settings:id/wifi_switch" class="android.widget.Switch" package="com.android.settings" content-desc="" checkable="true" checked="true" clickable="true" enabled="true" focused="true" bounds="[72,500][1008,620]" />
    <node index="3" text="Offscreen" resource-id="com.android.settings:id/off" class="android.widget.Button" package="com.android.settings" content-desc="" clickable="true" enabled="true" focused="false" bounds="[0,2500][400,2600]" />
  </node>
</hierarchy>"#;

        let screen = parse_uiautomator_xml_to_ax_screen(xml, 1080.0, 2400.0);
        assert_eq!(screen.width, 1080.0);
        assert_eq!(screen.height, 2400.0);
        assert_eq!(screen.apps.len(), 1);
        assert_eq!(
            screen.apps[0].bundle_id.as_deref(),
            Some("com.android.settings")
        );
        assert_eq!(screen.elements.len(), 4);

        let net = &screen.elements[0];
        assert_eq!(net.label.as_deref(), Some("Network & internet"));
        assert_eq!(net.hint.as_deref(), Some("Network settings"));
        assert_eq!(
            net.identifier.as_deref(),
            Some("com.android.settings:id/title")
        );
        assert_eq!(net.role, "static_text");
        assert_eq!(
            net.frame,
            Some(AxRect {
                x: 72.0,
                y: 320.0,
                w: 908.0,
                h: 140.0
            })
        );
        assert!(net.on_screen);

        let search = &screen.elements[1];
        assert_eq!(search.label.as_deref(), Some("Search settings"));
        assert_eq!(search.role, "button");

        let sw = &screen.elements[2];
        assert_eq!(sw.role, "switch");
        assert_eq!(sw.value.as_deref(), Some("1"));
        assert!(sw.focused);

        let off = &screen.elements[3];
        assert!(!off.on_screen);
    }

    #[tokio::test]
    async fn phone_client_executes_end_to_end_over_android_adb_driver() {
        let png = synthetic_png(1080, 2400);
        let xml = r#"<hierarchy rotation="0"><node text="Wi-Fi" resource-id="com.android.settings:id/wifi" class="android.widget.Button" package="com.android.settings" content-desc="" clickable="true" enabled="true" focused="false" bounds="[100,400][500,500]" /></hierarchy>UI hierchary dumped to: /dev/tty"#;

        let runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            let joined = args.join(" ");
            if joined.contains("devices -l") {
                SubprocessOutput::ok(
                    "List of devices attached\nemulator-5554 device product:emu model:Pixel_8 device:emu\n",
                )
            } else if joined.contains("wm size") {
                SubprocessOutput::ok("Physical size: 1080x2400\n")
            } else if joined.contains("ro.build.version.release") {
                SubprocessOutput::ok("15\n")
            } else if joined.contains("ro.product.model") {
                SubprocessOutput::ok("Pixel 8\n")
            } else if joined.contains("screencap -p") {
                SubprocessOutput::ok(png.clone())
            } else if joined.contains("uiautomator dump") {
                SubprocessOutput::ok(xml.as_bytes().to_vec())
            } else if joined.contains("pm list packages") {
                SubprocessOutput::ok("package:com.android.settings\npackage:com.example.app\n")
            } else if joined.contains("logcat -d") {
                SubprocessOutput::ok(
                    "12-09 02:01:02.345  1234  5678 I ActivityManager: Displayed com.android.settings\n",
                )
            } else {
                SubprocessOutput::ok("")
            }
        }));

        let driver = Arc::new(AndroidAdbDriver::with_runner(
            Some("emulator-5554".into()),
            runner.clone(),
        ));
        let dir = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(driver.clone(), policy).with_runtime_dir(dir.path().to_path_buf());

        let status = client.status().await.unwrap();
        assert_eq!(status["udid"], "emulator-5554");
        assert_eq!(status["screen_width"], 1080);

        // Find Android element using our cross-platform Selector DSL!
        let found = client
            .find(
                &serde_json::json!("label=\"Wi-Fi\" role=button"),
                false,
                None,
            )
            .await
            .unwrap();
        assert_eq!(found["count"], 1);

        // Tap by selector -> resolves center (300, 450) -> adb -s emulator-5554 shell input tap 300 450!
        let tap_res = client
            .act(&PhoneAction {
                action: Some("tap".into()),
                label: Some("Wi-Fi".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(tap_res["ok"], true);

        // Launch app, type text, press key, read apps & logcat.
        client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("com.android.settings".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        client
            .act(&PhoneAction {
                action: Some("type_text".into()),
                text: Some("hello world".into()),
                submit: true,
                ..Default::default()
            })
            .await
            .unwrap();
        client
            .act(&PhoneAction {
                action: Some("press_key".into()),
                key: Some("escape".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        DeviceDriver::press_key(&*driver, "back", 1).await.unwrap();

        let apps = client.apps(Some("settings"), false, false).await.unwrap();
        assert_eq!(apps.len(), 1);
        assert_eq!(apps[0].bundle_id, "com.android.settings");

        let logs = driver.syslog_read(&SyslogFilter::default()).await.unwrap();
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].process, "ActivityManager");

        let calls = runner.recorded_calls().await;
        assert!(calls.iter().any(|(_, a)| {
            a == &["-s", "emulator-5554", "shell", "input", "tap", "300", "450"]
        }));
        let stdin_calls = runner.recorded_stdin_calls().await;
        assert!(
            calls.iter().all(|(_, a)| {
                let joined = a.join(" ");
                !joined.contains("hello world") && !joined.contains("hello%sworld")
            }),
            "Android type_text must pass payload via stdin, not host adb argv"
        );
        let expected_b64 = base64::engine::general_purpose::STANDARD.encode(b"hello%sworld");
        assert!(stdin_calls.iter().any(|(_, a, stdin)| {
            let script = String::from_utf8_lossy(stdin);
            a == &["-s", "emulator-5554", "shell", "sh", "-s"]
                && script.contains(&expected_b64)
                && script.contains("input text \"$t\"")
        }));
        assert!(
            calls
                .iter()
                .any(|(_, a)| { a == &["-s", "emulator-5554", "shell", "input", "keyevent", "4"] })
        );
    }

    #[tokio::test]
    async fn phone_client_executes_end_to_end_over_ios_simulator_driver() {
        let png = synthetic_png(1179, 2556);
        let devices_json = r#"{
            "devices": {
                "com.apple.CoreSimulator.SimRuntime.iOS-18-2": [
                    {
                        "udid": "SIM-16PRO-ABCD",
                        "name": "iPhone 16 Pro",
                        "state": "Booted",
                        "isAvailable": true
                    }
                ]
            }
        }"#;

        let runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            let joined = args.join(" ");
            if joined.contains("list devices available --json") {
                SubprocessOutput::ok(devices_json)
            } else if joined.contains("screenshot --type=png") {
                SubprocessOutput::ok(png.clone())
            } else if joined.contains("simctl launch") {
                SubprocessOutput::ok("com.apple.Preferences: 7788\n")
            } else if joined.contains("log show") {
                SubprocessOutput::ok(
                    "2026-12-09 02:01:02.100 Df Preferences[7788:1] Loaded main pane\n",
                )
            } else {
                SubprocessOutput::ok("")
            }
        }));

        let driver = Arc::new(IosSimulatorDriver::with_runner("booted", runner.clone()));
        let dir = tempfile::tempdir().unwrap();
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client =
            PhoneClient::new(driver.clone(), policy).with_runtime_dir(dir.path().to_path_buf());

        let status = client.status().await.unwrap();
        assert_eq!(status["udid"], "SIM-16PRO-ABCD");
        assert_eq!(status["ios_version"], "18.2");

        let launch_res = client
            .act(&PhoneAction {
                action: Some("launch_app".into()),
                bundle_id: Some("com.apple.Preferences".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(launch_res["ok"], true);
        assert_eq!(launch_res["pid"], 7788);

        // Simulator-specific helpers
        driver.open_url("https://example.com").await.unwrap();
        driver.set_location(37.5665, 126.9780).await.unwrap();
        driver.set_appearance("dark").await.unwrap();
        driver.clear_location().await.unwrap();
        driver.uninstall_app("com.example.demo").await.unwrap();
        let logs = driver.show_logs("30s").await.unwrap();
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].pid, 7788);

        let calls = runner.recorded_calls().await;
        assert!(
            calls
                .iter()
                .any(|(_, a)| a == &["simctl", "openurl", "booted", "https://example.com"])
        );
        assert!(
            calls
                .iter()
                .any(|(_, a)| a == &["simctl", "location", "booted", "set", "37.5665,126.978"])
        );
        assert!(
            calls
                .iter()
                .any(|(_, a)| a == &["simctl", "ui", "booted", "appearance", "dark"])
        );
    }

    #[tokio::test]
    async fn phone_backend_new_methods_delegate_on_simulator_and_android_drivers() {
        let sim_runner = Arc::new(MockSubprocessRunner::new(|_prog, args| {
            let joined = args.join(" ");
            if joined == "simctl ui booted appearance" {
                SubprocessOutput::ok("dark\n")
            } else {
                SubprocessOutput::ok("")
            }
        }));
        let sim: Arc<dyn PhoneBackend> = Arc::new(IosSimulatorDriver::with_runner(
            "booted",
            sim_runner.clone(),
        ));
        let (bid, _) = sim.open_url("https://example.com", None).await.unwrap();
        assert_eq!(bid, "com.apple.mobilesafari");
        assert_eq!(sim.get_appearance().await.unwrap(), "dark");
        assert_eq!(sim.set_appearance("light").await.unwrap(), "light");
        sim.set_location(37.5, 127.0).await.unwrap();
        sim.clear_location().await.unwrap();
        let _ = sim
            .install_app(Path::new("/tmp/Demo.app"), true)
            .await
            .unwrap();
        sim.uninstall_app("com.example.demo").await.unwrap();

        let sim_calls = sim_runner.recorded_calls().await;
        assert!(
            sim_calls
                .iter()
                .any(|(_, a)| a == &["simctl", "openurl", "booted", "https://example.com"])
        );
        assert!(
            sim_calls
                .iter()
                .any(|(_, a)| a == &["simctl", "install", "booted", "/tmp/Demo.app"])
        );
        assert!(
            sim_calls
                .iter()
                .any(|(_, a)| a == &["simctl", "uninstall", "booted", "com.example.demo"])
        );

        let adb_runner = Arc::new(MockSubprocessRunner::new(|_prog, _args| {
            SubprocessOutput::ok("Success\n")
        }));
        let adb: Arc<dyn PhoneBackend> = Arc::new(AndroidAdbDriver::with_runner(
            Some("emulator-5554".into()),
            adb_runner.clone(),
        ));
        let (pkg, _) = adb
            .open_url("https://example.com", Some("com.android.chrome"))
            .await
            .unwrap();
        assert_eq!(pkg, "com.android.chrome");
        let _ = adb
            .install_app(Path::new("/tmp/app.apk"), true)
            .await
            .unwrap();
        adb.uninstall_app("com.example.android").await.unwrap();

        let adb_calls = adb_runner.recorded_calls().await;
        assert!(adb_calls.iter().any(|(_, a)| {
            a == &[
                "-s",
                "emulator-5554",
                "shell",
                "am",
                "start",
                "-W",
                "-a",
                "android.intent.action.VIEW",
                "-d",
                "'https://example.com'",
                "'com.android.chrome'",
            ]
        }));
        assert!(
            adb_calls
                .iter()
                .any(|(_, a)| a == &["-s", "emulator-5554", "install", "-r", "/tmp/app.apk"])
        );
        assert!(
            adb_calls
                .iter()
                .any(|(_, a)| a == &["-s", "emulator-5554", "uninstall", "com.example.android"])
        );
    }

    #[tokio::test]
    async fn r2_fix5_adb_open_url_quotes_metacharacters_and_simulator_confines_container_paths() {
        // 1. AndroidAdbDriver::open_url safely POSIX-single-quotes shell metacharacters & rejects control chars.
        let adb_runner = Arc::new(MockSubprocessRunner::new(|_prog, _args| {
            SubprocessOutput::ok("Starting: Intent\n")
        }));
        let adb = AndroidAdbDriver::with_runner(Some("emu-1".into()), adb_runner.clone());
        let tricky = "https://example.com/p?a=1&b=2;id$(whoami)'quote'";
        adb.open_url(tricky, None).await.unwrap();
        let calls = adb_runner.recorded_calls().await;
        assert!(calls.iter().any(|(_, a)| {
            a.last().map(String::as_str)
                == Some("'https://example.com/p?a=1&b=2;id$(whoami)'\\''quote'\\'''")
        }));
        assert_eq!(
            shell_single_quote("https://example.com\nrm -rf /")
                .unwrap_err()
                .code(),
            "INVALID_PARAMS"
        );

        // 2. IosSimulatorDriver::push_file/pull_file require bundle identifier and confine paths inside app container.
        let tmp = tempfile::tempdir().unwrap();
        let container_dir = tmp.path().join("sim-container");
        std::fs::create_dir_all(&container_dir).unwrap();
        let host_src = tmp.path().join("upload.txt");
        std::fs::write(&host_src, b"hello sim").unwrap();
        let outside = tmp.path().join("secret.txt");
        std::fs::write(&outside, b"top-secret").unwrap();

        let container_str = container_dir.display().to_string();
        let sim_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            if args.first().map(String::as_str) == Some("simctl")
                && args.get(1).map(String::as_str) == Some("get_app_container")
            {
                SubprocessOutput::ok(format!("{container_str}\n"))
            } else {
                SubprocessOutput::ok("")
            }
        }));
        let sim = IosSimulatorDriver::with_runner("booted", sim_runner);
        // Honest capabilities: on non-macOS without WDA, HID/AX are false; on macOS with osascript+simctl they are true.
        let caps = DeviceDriver::capabilities(&sim);
        assert_eq!(
            caps.supports_hid_touch,
            probe_xcrun_simctl() && probe_osascript()
        );
        assert_eq!(
            caps.supports_ax_tree,
            probe_xcrun_simctl() && probe_osascript()
        );

        // Missing identifier rejected.
        assert_eq!(
            sim.push_file(
                &host_src,
                "/etc/passwd",
                FileDomain::AppDataContainer,
                None,
                FileTransport::default(),
            )
            .await
            .unwrap_err()
            .code(),
            "INVALID_PARAMS"
        );
        assert_eq!(
            sim.pull_file(
                "/etc/passwd",
                &tmp.path().join("out.txt"),
                true,
                FileDomain::AppDataContainer,
                None,
                FileTransport::default(),
            )
            .await
            .unwrap_err()
            .code(),
            "INVALID_PARAMS"
        );

        // Parent traversal `..` rejected.
        assert_eq!(
            sim.push_file(
                &host_src,
                "../escape.txt",
                FileDomain::AppDataContainer,
                Some("com.example.app"),
                FileTransport::default(),
            )
            .await
            .unwrap_err()
            .code(),
            "PATH_NOT_ALLOWED"
        );
        assert_eq!(
            sim.pull_file(
                "../secret.txt",
                &tmp.path().join("stolen.txt"),
                true,
                FileDomain::AppDataContainer,
                Some("com.example.app"),
                FileTransport::default(),
            )
            .await
            .unwrap_err()
            .code(),
            "PATH_NOT_ALLOWED"
        );

        // Valid relative path strictly inside app container succeeds.
        let pushed = sim
            .push_file(
                &host_src,
                "Documents/note.txt",
                FileDomain::AppDataContainer,
                Some("com.example.app"),
                FileTransport::default(),
            )
            .await
            .unwrap();
        assert_eq!(pushed, 9);
        assert_eq!(
            std::fs::read(container_dir.join("Documents/note.txt")).unwrap(),
            b"hello sim"
        );
        let downloaded = tmp.path().join("downloaded.txt");
        let pulled = sim
            .pull_file(
                "Documents/note.txt",
                &downloaded,
                true,
                FileDomain::AppDataContainer,
                Some("com.example.app"),
                FileTransport::default(),
            )
            .await
            .unwrap();
        assert_eq!(pulled, 9);
        assert_eq!(std::fs::read(&downloaded).unwrap(), b"hello sim");
    }

    #[tokio::test]
    async fn b3_android_and_simulator_open_url_no_safari_regression_and_prelaunch_custom_scheme_guard()
     {
        use crate::policy::ControlPolicy;
        use crate::service::PhoneClient;

        let tmp = tempfile::tempdir().unwrap();
        let calls: Arc<std::sync::Mutex<Vec<Vec<String>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let calls_ref = Arc::clone(&calls);

        let adb_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            calls_ref.lock().unwrap().push(args.to_vec());
            let joined = args.join(" ");
            if joined.contains("cmd package resolve-activity") {
                if joined.contains("https://example.com") {
                    SubprocessOutput::ok(
                        "priority=0 preferredOrder=0 match=0x108000 specificIndex=-1 isDefault=true\n\
                         android/com.android.internal.app.ResolverActivity\n",
                    )
                } else if joined.contains("kakaobank://transfer") {
                    SubprocessOutput::ok(
                        "priority=0 preferredOrder=0 match=0x108000 specificIndex=-1 isDefault=true\n\
                         com.kakaobank.channel/com.kakaobank.channel.MainActivity\n",
                    )
                } else {
                    SubprocessOutput::ok("No activity found\n")
                }
            } else {
                SubprocessOutput::ok("Starting: Intent { act=android.intent.action.VIEW }\n")
            }
        }));

        let driver = Arc::new(AndroidAdbDriver::with_runner(
            Some("emulator-5554".into()),
            adb_runner,
        ));
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(driver.clone(), policy)
            .with_runtime_dir(tmp.path().join("android-rt"));

        // 1. Standard https:// URL on Android MUST invoke `am start` WITHOUT `com.apple.mobilesafari`!
        let ok_res = client
            .open_url("https://example.com", None, false, None, None)
            .await
            .unwrap();
        assert_eq!(ok_res["ok"], true);
        let recorded = calls.lock().unwrap().clone();
        let am_start_calls: Vec<&Vec<String>> = recorded
            .iter()
            .filter(|a| a.iter().any(|s| s == "am") && a.iter().any(|s| s == "start"))
            .collect();
        assert_eq!(
            am_start_calls.len(),
            1,
            "expected 1 am start call: {recorded:?}"
        );
        assert!(
            !am_start_calls[0]
                .iter()
                .any(|s| s.contains("com.apple.mobilesafari")),
            "Android am start must NEVER receive com.apple.mobilesafari: {:?}",
            am_start_calls[0]
        );

        // 2. Custom third-party scheme on Android resolves `com.kakaobank.channel`
        //    via `cmd package resolve-activity` and opens cleanly (no hardcoded financial block).
        calls.lock().unwrap().clear();
        let bank_ok = client
            .open_url("kakaobank://transfer", None, false, None, None)
            .await
            .unwrap();
        assert_eq!(bank_ok["ok"], true);
        assert_eq!(bank_ok["bundle_id"], "android.intent.action.VIEW");
        let bank_calls = calls.lock().unwrap().clone();
        assert!(
            bank_calls
                .iter()
                .any(|a| a.iter().any(|s| s == "am") && a.iter().any(|s| s == "start")),
            "am start should be invoked for resolved custom scheme! calls={bank_calls:?}"
        );

        // 3. Unresolvable custom third-party scheme on Android fails closed with UNRESOLVED_CUSTOM_URL_SCHEME.
        calls.lock().unwrap().clear();
        let unknown_err = client
            .open_url("mysterybank://pay", None, false, None, None)
            .await
            .unwrap_err();
        assert_eq!(unknown_err.code(), "UNRESOLVED_CUSTOM_URL_SCHEME");
        assert!(
            !calls
                .lock()
                .unwrap()
                .iter()
                .any(|a| a.iter().any(|s| s == "am") && a.iter().any(|s| s == "start")),
            "am start MUST NOT be invoked for unresolved custom scheme"
        );

        // 4. Android launch_app and terminate_app quote package names with shell_single_quote.
        calls.lock().unwrap().clear();
        PhoneBackend::launch_app(driver.as_ref(), "com.example.safe", &[], true, None)
            .await
            .unwrap();
        PhoneBackend::terminate_app(driver.as_ref(), "com.example.safe")
            .await
            .unwrap();
        let quote_calls = calls.lock().unwrap().clone();
        assert!(
            quote_calls
                .iter()
                .any(|a| a.contains(&"'com.example.safe'".to_string())),
            "expected single-quoted package in launch/terminate calls: {quote_calls:?}"
        );
        assert_eq!(
            PhoneBackend::launch_app(
                driver.as_ref(),
                "com.example.safe\nrm -rf /",
                &[],
                false,
                None,
            )
            .await
            .unwrap_err()
            .code(),
            "INVALID_PARAMS"
        );

        // 5. iOS Simulator resolves custom schemes from `simctl listapps` CFBundleURLSchemes
        //    pre-launch and fails closed on unknown schemes (never falsely com.apple.mobilesafari).
        let sim_calls: Arc<std::sync::Mutex<Vec<Vec<String>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let sim_calls_ref = Arc::clone(&sim_calls);
        let sim_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            sim_calls_ref.lock().unwrap().push(args.to_vec());
            if args.get(1).map(String::as_str) == Some("listapps") {
                SubprocessOutput::ok(
                    r#"{
    "com.kakaobank.channel" =     {
        CFBundleDisplayName = "KakaoBank";
        CFBundleIdentifier = "com.kakaobank.channel";
        CFBundleURLTypes =         (
                        {
                CFBundleURLSchemes =                 (
                    "kakaobank",
                    "kb-internal"
                );
            }
        );
    };
}
"#,
                )
            } else {
                SubprocessOutput::ok("")
            }
        }));
        let sim_driver = Arc::new(IosSimulatorDriver::with_runner("SIM-UDID-1", sim_runner));
        let mut sim_policy = ControlPolicy::new(true, false);
        sim_policy.min_action_interval_ms = 0.0;
        let sim_client =
            PhoneClient::new(sim_driver, sim_policy).with_runtime_dir(tmp.path().join("sim-rt"));

        let sim_bank_ok = sim_client
            .open_url("kb-internal://wire", None, false, None, None)
            .await
            .unwrap();
        assert_eq!(sim_bank_ok["ok"], true);
        assert_eq!(sim_bank_ok["bundle_id"], "com.kakaobank.channel");
        assert!(
            sim_calls
                .lock()
                .unwrap()
                .iter()
                .any(|a| a.get(1).map(String::as_str) == Some("openurl")),
            "simctl openurl should run for resolved custom scheme"
        );

        let sim_unknown_err = sim_client
            .open_url("unknownapp://x", None, false, None, None)
            .await
            .unwrap_err();
        assert_eq!(sim_unknown_err.code(), "UNRESOLVED_CUSTOM_URL_SCHEME");
    }

    #[tokio::test]
    async fn n1_simulator_open_url_rejects_spoofed_bundle_id_for_custom_scheme() {
        let tmp = tempfile::tempdir().unwrap();
        let sim_calls: Arc<std::sync::Mutex<Vec<Vec<String>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let sim_calls_ref = Arc::clone(&sim_calls);
        let sim_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            sim_calls_ref.lock().unwrap().push(args.to_vec());
            if args.get(1).map(String::as_str) == Some("listapps") {
                SubprocessOutput::ok(
                    r#"{
    "com.kakaobank.channel" =     {
        CFBundleDisplayName = "KakaoBank";
        CFBundleIdentifier = "com.kakaobank.channel";
        CFBundleURLTypes =         (
            {
                CFBundleURLSchemes = ("kb-internal");
            }
        );
    };
    "com.example.safe" =     {
        CFBundleDisplayName = "SafeApp";
        CFBundleIdentifier = "com.example.safe";
        CFBundleURLTypes =         (
            {
                CFBundleURLSchemes = ("safeapp");
            }
        );
    };
}"#,
                )
            } else {
                SubprocessOutput::ok("")
            }
        }));
        let sim_driver = Arc::new(IosSimulatorDriver::with_runner("SIM-N1", sim_runner));
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(sim_driver.clone(), policy)
            .with_runtime_dir(tmp.path().join("sim-n1"));

        // Passing explicit bundle_id="com.apple.mobilesafari" for banking scheme `kb-internal://wire`
        // MUST fail with BUNDLE_URL_SCHEME_MISMATCH and NEVER run `simctl openurl`!
        let spoof_err = client
            .open_url(
                "kb-internal://wire",
                Some("com.apple.mobilesafari"),
                false,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert_eq!(spoof_err.code(), "BUNDLE_URL_SCHEME_MISMATCH");
        assert!(
            !sim_calls
                .lock()
                .unwrap()
                .iter()
                .any(|a| a.get(1).map(String::as_str) == Some("openurl")),
            "simctl openurl must NEVER run on spoofed bundle_id"
        );

        // Passing explicit bundle_id for an unknown custom scheme MUST still fail with UNRESOLVED_CUSTOM_URL_SCHEME.
        let unres_err = sim_driver
            .resolve_url_bundle("nonexistent://x", Some("com.apple.mobilesafari"))
            .await
            .unwrap_err();
        assert_eq!(unres_err.code(), "UNRESOLVED_CUSTOM_URL_SCHEME");

        // Passing matching non-sensitive bundle_id for `safeapp://home` succeeds on a clean client!
        let mut safe_policy = ControlPolicy::new(true, false);
        safe_policy.min_action_interval_ms = 0.0;
        let safe_client = PhoneClient::new(sim_driver, safe_policy)
            .with_runtime_dir(tmp.path().join("sim-n1-safe"));
        let ok = safe_client
            .open_url(
                "safeapp://home",
                Some("com.example.safe"),
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(ok["ok"], true);
    }

    #[tokio::test]
    async fn c18_ios_simulator_jxa_ax_touch_keyboard_wda_caps_and_recording() {
        type StdinRecordedCall = (String, Vec<String>, Vec<u8>);
        struct StdinCapturingRunner {
            calls: Mutex<Vec<StdinRecordedCall>>,
            jxa_ax_json: String,
        }

        #[async_trait]
        impl SubprocessRunner for StdinCapturingRunner {
            async fn run(&self, program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                self.run_with_stdin(program, args, &[]).await
            }

            async fn run_with_stdin(
                &self,
                program: &str,
                args: &[String],
                stdin_bytes: &[u8],
            ) -> CoreResult<SubprocessOutput> {
                self.calls.lock().await.push((
                    program.to_string(),
                    args.to_vec(),
                    stdin_bytes.to_vec(),
                ));
                let joined = args.join(" ");
                if program.contains("osascript")
                    && joined.contains("iOSContentGroup")
                    && joined.contains("AXSecureTextField")
                {
                    Ok(SubprocessOutput::ok(self.jxa_ax_json.clone()))
                } else if joined.contains("simctl pbpaste") {
                    Ok(SubprocessOutput::ok(b"prior-clipboard".to_vec()))
                } else if joined.contains("recordVideo") {
                    if let Some(path) = args.last() {
                        let _ = std::fs::write(path, b"ftypmp42-sim-video");
                    }
                    Ok(SubprocessOutput::ok(""))
                } else {
                    Ok(SubprocessOutput::ok("ok"))
                }
            }
        }

        let ax_json = serde_json::json!({
            "width": 393.0,
            "height": 852.0,
            "window_title": "iPhone 16 Pro — iOS 18.2",
            "elements": [
                {
                    "role": "AXButton",
                    "label": "Continue",
                    "value": "",
                    "identifier": "btn_continue",
                    "enabled": true,
                    "focused": false,
                    "frame": {"x": 20.0, "y": 700.0, "w": 353.0, "h": 48.0},
                    "depth": 2
                },
                {
                    "role": "AXSecureTextField",
                    "label": "Password",
                    "value": "LEAKED_SECRET_MUST_BE_REDACTED",
                    "identifier": "pw_field",
                    "enabled": true,
                    "focused": true,
                    "frame": {"x": 20.0, "y": 300.0, "w": 353.0, "h": 44.0},
                    "depth": 2
                }
            ]
        })
        .to_string();

        let runner = Arc::new(StdinCapturingRunner {
            calls: Mutex::new(Vec::new()),
            jxa_ax_json: ax_json,
        });
        let sim = IosSimulatorDriver::with_runner("SIM-JXA-1", runner.clone())
            .with_window_hint("iPhone 16 Pro");

        // 1. AX tree read via JXA + strict AXSecureTextField value redaction.
        let (seq, screen) = PhoneBackend::read_ax(&sim, None, false, false, false)
            .await
            .unwrap();
        assert_eq!(seq, 1);
        assert_eq!(screen.width, 393.0);
        assert_eq!(screen.elements.len(), 2);
        assert_eq!(screen.elements[0].role, "button");
        assert_eq!(screen.elements[0].label.as_deref(), Some("Continue"));
        assert_eq!(screen.elements[1].role, "secure_text_field");
        assert_eq!(
            screen.elements[1].value, None,
            "AXSecureTextField value must ALWAYS be redacted to None"
        );

        // 2. Pointer gestures: tap, double_tap, long_press, drag, Option-drag pinch.
        PhoneBackend::tap(&sim, 32768, 32768).await.unwrap();
        PhoneBackend::double_tap(&sim, 10000, 20000).await.unwrap();
        PhoneBackend::long_press(&sim, 10000, 20000, 0.7)
            .await
            .unwrap();
        PhoneBackend::drag(&sim, 10000, 50000, 10000, 15000, 0.3, 10)
            .await
            .unwrap();
        PhoneBackend::pinch(&sim, 32768, 32768, 1.5, 15.0, 0.4, 12)
            .await
            .unwrap();

        // 3. UTF-8 / Korean type_text saves pasteboard, pbcopy via stdin, Cmd+A/Del/Cmd+V/Return, restores pasteboard.
        let method = PhoneBackend::type_text(&sim, "안녕하세요 Hello", "auto", true, true)
            .await
            .unwrap();
        assert_eq!(method, "simctl_pbcopy_jxa");

        // 4. press_key and press_button via JXA CGEvent.
        PhoneBackend::press_key(&sim, "return", 1).await.unwrap();
        PhoneBackend::press_button(&sim, HardwareButton::Home, 100)
            .await
            .unwrap();
        PhoneBackend::press_button(&sim, HardwareButton::Lock, 100)
            .await
            .unwrap();
        assert_eq!(map_key_to_macos_keycode("return"), Some((36, false)));
        assert_eq!(map_key_to_macos_keycode("A"), Some((0, true)));

        // 5. Recording start / status / stop.
        let tmp = tempfile::tempdir().unwrap();
        let out_mp4 = tmp.path().join("sim_capture.mp4");
        let started = sim
            .record_start(out_mp4.clone(), 0, 0, Some(30.0))
            .await
            .unwrap();
        assert!(started.recording);
        let active = sim.record_status().await.unwrap();
        assert!(active.recording);
        let stopped = sim.record_stop().await.unwrap();
        assert!(!stopped.recording);
        assert_eq!(stopped.bytes_written, b"ftypmp42-sim-video".len() as u64);

        // 6. Verify pbcopy received Korean UTF-8 stdin and then restored prior clipboard.
        let calls = runner.calls.lock().await.clone();
        let pbcopy_stdins: Vec<Vec<u8>> = calls
            .iter()
            .filter(|(_, a, _)| a.get(1).map(String::as_str) == Some("pbcopy"))
            .map(|(_, _, stdin)| stdin.clone())
            .collect();
        assert_eq!(pbcopy_stdins.len(), 2);
        assert_eq!(pbcopy_stdins[0], "안녕하세요 Hello".as_bytes());
        assert_eq!(pbcopy_stdins[1], b"prior-clipboard");

        // 7. WDA URL upgrades capabilities across all OSes.
        let sim_wda = IosSimulatorDriver::with_runner("SIM-WDA", runner)
            .with_wda_url("http://127.0.0.1:8100")
            .unwrap();
        let wda_caps = DeviceDriver::capabilities(&sim_wda);
        assert!(wda_caps.host_available);
        assert!(wda_caps.supports_hid_touch);
        assert!(wda_caps.supports_keyboard);
        assert!(wda_caps.supports_ax_tree);
        assert!(wda_caps.supports_video_recording);
    }

    fn minimal_valid_mp4_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        // `ftyp` box (16 bytes): size=16, type="ftyp", major="isom", minor=0
        buf.extend_from_slice(&16u32.to_be_bytes());
        buf.extend_from_slice(b"ftypisom");
        buf.extend_from_slice(&0u32.to_be_bytes());
        // `moov` box (8 bytes): size=8, type="moov"
        buf.extend_from_slice(&8u32.to_be_bytes());
        buf.extend_from_slice(b"moov");
        buf
    }

    #[tokio::test]
    async fn android_adb_pinch_monkey_script_and_background_screenrecord_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();
        let out_mp4 = tmp.path().join("android_rec.mp4");
        let sample_mp4 = minimal_valid_mp4_bytes();
        let sample_mp4_for_mock = sample_mp4.clone();

        let runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            let joined = args.join(" ");
            if joined.contains("echo EXITED") {
                return SubprocessOutput::ok("EXITED\n");
            }
            if joined.contains("pull ")
                && let Some(dest) = args.last()
            {
                let _ = std::fs::write(dest, &sample_mp4_for_mock);
            }
            SubprocessOutput::ok("")
        }));

        // Verify truncated `moov` atom fails MP4 container bounds check.
        let bad_mp4 = tmp.path().join("truncated_moov.mp4");
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&16u32.to_be_bytes());
        trunc.extend_from_slice(b"ftypisom\x00\x00\x02\x00");
        trunc.extend_from_slice(&999u32.to_be_bytes()); // exceeds file length!
        trunc.extend_from_slice(b"moov\x00\x00\x00\x00");
        std::fs::write(&bad_mp4, &trunc).unwrap();
        assert_eq!(
            validate_mp4_file_has_ftyp_and_moov(&bad_mp4)
                .unwrap_err()
                .code(),
            "RECORDING_MP4_INVALID"
        );

        let adb = AndroidAdbDriver::with_runner(Some("emulator-5554".into()), runner.clone());
        let caps = DeviceDriver::capabilities(&adb);
        assert!(caps.supports_pinch);
        assert!(caps.supports_video_recording);
        assert!(caps.supports_keyboard);

        // 1. Multi-touch pinch executes two-pointer monkey script (ACTION_DOWN=0, POINTER_2_DOWN=261, MOVE=2, POINTER_2_UP=262, UP=1).
        let script =
            build_android_monkey_pinch_script(540.0, 1200.0, 1080, 2400, 1.6, 15.0, 0.4, 6);
        assert!(script.contains("DispatchPointer(0, 0, 0,"));
        assert!(script.contains("DispatchPointer(0, 0, 261,"));
        assert!(script.contains("DispatchPointer(0, 0, 2,"));
        assert!(script.contains("DispatchPointer(0, 0, 262,"));
        assert!(script.contains("DispatchPointer(0, 0, 1,"));

        PhoneBackend::pinch(&adb, 32768, 32768, 1.6, 15.0, 0.4, 6)
            .await
            .unwrap();

        // 2. Screenrecord start (clamps time-limit to 1..=180), status, stop (proc-verified SIGINT, exit poll, staged pull + MP4 validation, atomic rename, 0600, rm -f).
        let started = adb
            .record_start(out_mp4.clone(), 0, 0, Some(999.0))
            .await
            .unwrap();
        assert!(started.recording);
        assert!(adb.record_status().await.unwrap().recording);

        let stopped = adb.record_stop().await.unwrap();
        assert!(!stopped.recording);
        assert_eq!(stopped.bytes_written, sample_mp4.len() as u64);
        assert_eq!(stopped.output_path.as_deref(), Some(out_mp4.as_path()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&out_mp4).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "pulled Android MP4 must be 0600");
        }

        let calls = runner.recorded_calls().await;
        assert!(calls.iter().any(|(_, a)| {
            let j = a.join(" ");
            j.contains("sendevent $DEV 3 47 0")
                && j.contains("sendevent $DEV 3 47 1")
                && j.contains("set -e;")
                && j.contains("if [ -n \"$mx\" ] && [ -n \"$my\" ]; then DEV=\"$d\"")
                && j.contains("ANDROID_MULTITOUCH_UNSUPPORTED")
                && !j.contains("monkey -f")
        }));
        let cmd1 = calls
            .iter()
            .find_map(|(_, a)| {
                a.iter()
                    .find(|s| s.contains("sendevent $DEV 3 47 0"))
                    .cloned()
            })
            .unwrap();
        // R10 regression: verify the generated `sh -c '...'` command has no unescaped single
        // quotes inside the inner body and passes POSIX `sh -n` syntax validation cleanly.
        let inner = cmd1
            .strip_prefix("sh -c '")
            .and_then(|s| s.strip_suffix('\''))
            .expect("pinch command must be wrapped in sh -c '...'");
        assert!(
            !inner.contains('\''),
            "inner Android pinch script must not contain single quotes that close sh -c '...': {inner}"
        );
        #[cfg(unix)]
        {
            let outer_check = std::process::Command::new("sh")
                .args(["-n", "-c", &cmd1])
                .output()
                .expect("run sh -n on outer pinch command");
            assert!(
                outer_check.status.success(),
                "outer Android pinch shell command failed sh -n: {}",
                String::from_utf8_lossy(&outer_check.stderr)
            );
            let inner_check = std::process::Command::new("sh")
                .args(["-n", "-c", inner])
                .output()
                .expect("run sh -n on inner pinch script");
            assert!(
                inner_check.status.success(),
                "inner Android pinch script failed sh -n: {}",
                String::from_utf8_lossy(&inner_check.stderr)
            );
        }
        assert!(calls.iter().any(|(_, a)| {
            let j = a.join(" ");
            j.contains("echo $$ > /data/local/tmp/.agent_iphone_rec_")
                && j.contains(
                    "exec screenrecord --time-limit 180 /sdcard/Download/agent_iphone_rec_",
                )
        }));
        assert!(calls.iter().any(|(_, a)| {
            let j = a.join(" ");
            j.contains("/proc/$p/cmdline")
                && j.contains("grep -F \"screenrecord\"")
                && j.contains("agent_iphone_rec_")
        }));
        assert!(calls.iter().any(|(_, a)| {
            let j = a.join(" ");
            j.contains("/proc/$pid/cmdline")
                && j.contains("grep -F \"screenrecord\"")
                && j.contains("kill -INT \"$pid\"")
                && !j.contains("pkill -INT screenrecord")
        }));
        assert!(calls.iter().any(|(_, a)| a.iter().any(|s| s == "pull")));
        assert!(calls.iter().any(|(_, a)| {
            let j = a.join(" ");
            j.contains("rm -f /sdcard/Download/agent_iphone_rec_")
                && j.contains("/data/local/tmp/.agent_iphone_rec_")
        }));
    }

    #[tokio::test]
    async fn c18_android_unicode_clipboard_paste_and_honest_pinch_error() {
        struct ClipboardStdinMockRunner {
            calls: Mutex<Vec<(Vec<String>, Vec<u8>)>>,
            clipboard: Mutex<String>,
            fail_set: bool,
            fail_set_exc: bool,
            override_readback: Option<String>,
        }

        #[async_trait]
        impl SubprocessRunner for ClipboardStdinMockRunner {
            async fn run(&self, _program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                self.run_with_stdin(_program, args, &[]).await
            }

            async fn run_with_stdin(
                &self,
                _program: &str,
                args: &[String],
                stdin_bytes: &[u8],
            ) -> CoreResult<SubprocessOutput> {
                self.calls
                    .lock()
                    .await
                    .push((args.to_vec(), stdin_bytes.to_vec()));
                let joined = args.join(" ");
                let stdin_str = String::from_utf8_lossy(stdin_bytes);
                if joined.ends_with("shell sh -s") && stdin_str.contains("cmd clipboard set-text") {
                    if self.fail_set {
                        return Ok(SubprocessOutput {
                            status_code: 1,
                            stdout: Vec::new(),
                            stderr: b"Unknown command: set-text".to_vec(),
                        });
                    }
                    if self.fail_set_exc {
                        return Ok(SubprocessOutput::ok(
                            "java.lang.SecurityException: Permission Denial",
                        ));
                    }
                    // Decode the base64 payload from `printf '%s' '<b64>' | base64 -d`.
                    if let Some(after) = stdin_str.split("printf '%s' '").nth(1)
                        && let Some(b64) = after.split('\'').next()
                        && let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(b64)
                    {
                        *self.clipboard.lock().await =
                            String::from_utf8_lossy(&decoded).into_owned();
                    }
                    return Ok(SubprocessOutput::ok(""));
                }
                if joined.contains("cmd clipboard get-text") {
                    if let Some(ref ov) = self.override_readback {
                        return Ok(SubprocessOutput::ok(format!("{ov}\n")));
                    }
                    let cur = self.clipboard.lock().await.clone();
                    return Ok(SubprocessOutput::ok(format!("{cur}\n")));
                }
                Ok(SubprocessOutput::ok(""))
            }
        }

        // 1. Primary path: Korean/CJK/emoji and leading-hyphen text pass via stdin to
        //    `adb shell sh -s` (NO raw text in argv, NO `--` flag), positively verify
        //    `cmd clipboard get-text`, and send `input keyevent 279`.
        let runner = Arc::new(ClipboardStdinMockRunner {
            calls: Mutex::new(Vec::new()),
            clipboard: Mutex::new(String::new()),
            fail_set: false,
            fail_set_exc: false,
            override_readback: None,
        });
        let adb = AndroidAdbDriver::with_runner(Some("pixel-9".into()), runner.clone());
        let method_ko = PhoneBackend::type_text(&adb, "안녕하세요 🚀", "auto", false, true)
            .await
            .unwrap();
        assert_eq!(method_ko, "adb_clipboard_paste");

        let method_dash = PhoneBackend::type_text(&adb, "-한국어", "auto", false, false)
            .await
            .unwrap();
        assert_eq!(method_dash, "adb_clipboard_paste");

        // ASCII also passes via stdin to `adb shell sh -s` so secrets never appear in `ps`.
        let method_ascii = PhoneBackend::type_text(&adb, "hello world", "auto", false, false)
            .await
            .unwrap();
        assert_eq!(method_ascii, "adb_input");

        let calls = runner.calls.lock().await.clone();
        // Raw text MUST NEVER appear in host `adb` argv!
        for (argv, _) in &calls {
            let joined = argv.join(" ");
            assert!(
                !joined.contains("안녕하세요"),
                "argv leaked Korean text: {joined}"
            );
            assert!(
                !joined.contains("-한국어"),
                "argv leaked hyphen text: {joined}"
            );
            assert!(
                !joined.contains("hello world"),
                "argv leaked ASCII text: {joined}"
            );
            assert!(
                !joined.contains("hello%sworld"),
                "argv leaked escaped ASCII text: {joined}"
            );
        }
        // Stdin scripts must NOT pass `--` to `cmd clipboard set-text`!
        assert!(calls.iter().any(|(a, stdin)| {
            let s = String::from_utf8_lossy(stdin);
            a.join(" ").ends_with("shell sh -s")
                && s.contains("cmd clipboard set-text \"$t\"")
                && !s.contains("set-text --")
        }));
        assert!(
            calls
                .iter()
                .any(|(a, _)| a.join(" ").contains("cmd clipboard get-text"))
        );
        assert!(
            calls
                .iter()
                .any(|(a, _)| a.join(" ").contains("input keyevent 279"))
        );
        assert!(calls.iter().any(|(a, stdin)| {
            let s = String::from_utf8_lossy(stdin);
            a.join(" ").ends_with("shell sh -s") && s.contains("input text \"$t\"")
        }));

        // 2a. Fail-closed path: when `cmd clipboard set-text` exits non-zero, fail honestly with
        //     ANDROID_UNICODE_INPUT_UNSUPPORTED and NEVER call `service call clipboard` or paste!
        let fail_runner = Arc::new(ClipboardStdinMockRunner {
            calls: Mutex::new(Vec::new()),
            clipboard: Mutex::new(String::new()),
            fail_set: true,
            fail_set_exc: false,
            override_readback: None,
        });
        let adb_fail =
            AndroidAdbDriver::with_runner(Some("old-android".into()), fail_runner.clone());
        let err_cjk = PhoneBackend::type_text(&adb_fail, "日本語テスト", "auto", false, false)
            .await
            .expect_err("failed cmd clipboard set-text must fail closed");
        assert_eq!(err_cjk.code(), "ANDROID_UNICODE_INPUT_UNSUPPORTED");
        let fail_calls = fail_runner.calls.lock().await.clone();
        assert!(
            !fail_calls
                .iter()
                .any(|(a, _)| a.join(" ").contains("service call clipboard")),
            "must NOT fall back to broken Android-4 service call clipboard"
        );
        assert!(
            !fail_calls
                .iter()
                .any(|(a, _)| a.join(" ").contains("input keyevent 279")),
            "must NOT send KEYCODE_PASTE after clipboard injection failure"
        );

        // 2b. Fail-closed on exit-0 error/exception output from `cmd clipboard set-text`.
        let exc_runner = Arc::new(ClipboardStdinMockRunner {
            calls: Mutex::new(Vec::new()),
            clipboard: Mutex::new(String::new()),
            fail_set: false,
            fail_set_exc: true,
            override_readback: None,
        });
        let adb_exc = AndroidAdbDriver::with_runner(Some("restricted".into()), exc_runner.clone());
        let err_exc = PhoneBackend::type_text(&adb_exc, "中文", "auto", false, false)
            .await
            .expect_err("exit-0 SecurityException must fail closed");
        assert_eq!(err_exc.code(), "ANDROID_UNICODE_INPUT_UNSUPPORTED");
        assert!(
            !exc_runner
                .calls
                .lock()
                .await
                .iter()
                .any(|(a, _)| a.join(" ").contains("input keyevent 279"))
        );

        // 2c. Fail-closed on clipboard readback mismatch (e.g. stale text or literal `"--"`)
        //     BEFORE clearing the field or sending `KEYCODE_PASTE`!
        let mismatch_runner = Arc::new(ClipboardStdinMockRunner {
            calls: Mutex::new(Vec::new()),
            clipboard: Mutex::new(String::new()),
            fail_set: false,
            fail_set_exc: false,
            override_readback: Some("--".to_string()),
        });
        let adb_mm =
            AndroidAdbDriver::with_runner(Some("mismatch".into()), mismatch_runner.clone());
        let err_mm = PhoneBackend::type_text(&adb_mm, "한국어", "auto", true, false)
            .await
            .expect_err("clipboard readback mismatch must fail closed");
        assert_eq!(err_mm.code(), "ANDROID_UNICODE_INPUT_UNSUPPORTED");
        let mm_calls = mismatch_runner.calls.lock().await.clone();
        assert!(
            !mm_calls
                .iter()
                .any(|(a, _)| a.join(" ").contains("input keyevent 123")
                    || a.join(" ").contains("input keyevent 67")
                    || a.join(" ").contains("input keyevent 279")),
            "readback mismatch must NEVER clear field or send KEYCODE_PASTE: {mm_calls:?}"
        );

        // 3. Android pinch without writable /dev/input/event* fails honestly with ANDROID_MULTITOUCH_UNSUPPORTED.
        let unroot_runner = Arc::new(MockSubprocessRunner::new(|_prog, args| {
            let joined = args.join(" ");
            if joined.contains("sendevent $DEV") {
                return SubprocessOutput {
                    status_code: 78,
                    stdout: Vec::new(),
                    stderr: b"ANDROID_MULTITOUCH_UNSUPPORTED: no writable /dev/input/event* touchscreen device found".to_vec(),
                };
            }
            SubprocessOutput::ok("")
        }));
        let adb_unroot = AndroidAdbDriver::with_runner(Some("nonroot".into()), unroot_runner);
        let pinch_err = PhoneBackend::pinch(&adb_unroot, 32768, 32768, 1.5, 0.0, 0.3, 6)
            .await
            .expect_err("non-writable /dev/input/event* must fail honestly");
        assert_eq!(pinch_err.code(), "ANDROID_MULTITOUCH_UNSUPPORTED");
    }

    #[tokio::test]
    async fn c18_ios_simulator_rotate_delegates_to_wda_orientation_endpoint() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Without WDA attached, rotate returns honest SIMCTL_UNSUPPORTED.
        let dummy_runner = Arc::new(MockSubprocessRunner::new(|_, _| SubprocessOutput::ok("")));
        let sim_no_wda = IosSimulatorDriver::with_runner("SIM-NO-WDA", dummy_runner.clone());
        let err = PhoneBackend::rotate(&sim_no_wda, "right")
            .await
            .unwrap_err();
        assert_eq!(err.code(), "SIMCTL_UNSUPPORTED");

        // Spin up a local loopback mock WDA HTTP server to verify POST /session/{id}/orientation.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_bg = Arc::clone(&seen_requests);
        let server_task = tokio::spawn(async move {
            for _ in 0..3 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut chunk = [0u8; 1024];
                let mut header_end = None;
                let mut content_len = 0usize;
                while let Ok(n) = sock.read(&mut chunk).await {
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let end = pos + 4;
                        header_end = Some(end);
                        let headers = String::from_utf8_lossy(&raw[..pos]);
                        for line in headers.lines().skip(1) {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && raw.len() >= end + content_len
                    {
                        break;
                    }
                }
                let req_str = String::from_utf8_lossy(&raw).into_owned();
                seen_bg.lock().await.push(req_str.clone());
                let body = if req_str.starts_with("POST /session ") {
                    r#"{"sessionId":"wda-sim-sess-1","value":{"sessionId":"wda-sim-sess-1"}}"#
                } else {
                    r#"{"value":null,"sessionId":"wda-sim-sess-1"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let sim_wda = IosSimulatorDriver::with_runner("SIM-WDA", dummy_runner)
            .with_wda_url(format!("http://{addr}"))
            .unwrap();
        // Unsupported / unknown orientations MUST fail with INVALID_PARAMS instead of coercing to PORTRAIT.
        for bad in ["upside_down", "portrait_upside_down", "diagonal", ""] {
            let bad_err = PhoneBackend::rotate(&sim_wda, bad)
                .await
                .expect_err(&format!("invalid simulator rotation {bad:?} must fail"));
            assert_eq!(bad_err.code(), "INVALID_PARAMS");
        }
        let orient_land = PhoneBackend::rotate(&sim_wda, "landscape").await.unwrap();
        assert_eq!(orient_land, "LANDSCAPE");
        let orient_port = PhoneBackend::rotate(&sim_wda, "portrait").await.unwrap();
        assert_eq!(orient_port, "PORTRAIT");

        let _ = server_task.await;
        let reqs = seen_requests.lock().await.clone();
        assert!(
            reqs.iter()
                .any(|r| r.contains("POST /session/wda-sim-sess-1/orientation")
                    && r.contains("\"LANDSCAPE\"")),
            "expected WDA orientation LANDSCAPE request: {reqs:?}"
        );
        assert!(
            reqs.iter()
                .any(|r| r.contains("POST /session/wda-sim-sess-1/orientation")
                    && r.contains("\"PORTRAIT\"")),
            "expected WDA orientation PORTRAIT request: {reqs:?}"
        );
    }

    #[tokio::test]
    async fn gpt_p1_android_type_text_redacts_secrets_and_validates_before_clear_and_record_retains_on_pull_fail()
     {
        use std::sync::atomic::AtomicUsize;

        // 1. Failed ASCII stdin `input text` MUST redact raw secret text & base64 from ADB_ERROR.
        let secret_ascii = "SuperSecretPassw0rd!9876";
        let secret_ascii_b64 =
            base64::engine::general_purpose::STANDARD.encode(secret_ascii.as_bytes());
        let ascii_fail_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            let joined = args.join(" ");
            if joined.ends_with("shell sh -s") {
                return SubprocessOutput {
                    status_code: 1,
                    stdout: Vec::new(),
                    stderr: format!("error typing {secret_ascii} ({secret_ascii_b64})")
                        .into_bytes(),
                };
            }
            SubprocessOutput::ok("")
        }));
        let adb_ascii = AndroidAdbDriver::with_runner(Some("sec-1".into()), ascii_fail_runner);
        let ascii_err = PhoneBackend::type_text(&adb_ascii, secret_ascii, "auto", false, false)
            .await
            .unwrap_err();
        let ascii_env = ascii_err.to_json_envelope().to_string();
        assert!(
            !ascii_err.to_string().contains(secret_ascii) && !ascii_env.contains(secret_ascii),
            "ADB_ERROR must NEVER leak typed secret text: {ascii_env}"
        );

        // 2. Failed Unicode clipboard set with `clear: true` MUST fail BEFORE clearing the field
        //    and MUST redact the secret text from error output!
        let secret_unicode = "비밀번호Secret1234";
        let uni_fail_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            let joined = args.join(" ");
            if joined.ends_with("shell sh -s") {
                return SubprocessOutput {
                    status_code: 1,
                    stdout: Vec::new(),
                    stderr: format!("cmd clipboard failed on {secret_unicode}").into_bytes(),
                };
            }
            SubprocessOutput::ok("")
        }));
        let adb_uni = AndroidAdbDriver::with_runner(Some("sec-2".into()), uni_fail_runner.clone());
        let uni_err = PhoneBackend::type_text(&adb_uni, secret_unicode, "auto", true, false)
            .await
            .unwrap_err();
        assert_eq!(uni_err.code(), "ANDROID_UNICODE_INPUT_UNSUPPORTED");
        assert!(
            !uni_err.to_string().contains(secret_unicode)
                && !uni_err
                    .to_json_envelope()
                    .to_string()
                    .contains(secret_unicode),
            "Unicode error must NEVER leak secret text"
        );
        let uni_calls = uni_fail_runner.recorded_calls().await;
        assert!(
            !uni_calls
                .iter()
                .any(|(_, a)| a.join(" ").contains("input keyevent 123")
                    || a.join(" ").contains("input keyevent 67")),
            "failed Unicode clipboard injection must NOT clear existing field: {uni_calls:?}"
        );

        // 3. `record_start` fails closed with RECORDING_START_FAILED if PID verification fails.
        let tmp = tempfile::tempdir().unwrap();
        let bad_start_runner = Arc::new(MockSubprocessRunner::new(|_prog, args| {
            let joined = args.join(" ");
            if joined.contains("/proc/$p/cmdline") {
                return SubprocessOutput {
                    status_code: 1,
                    stdout: Vec::new(),
                    stderr: b"pid not running".to_vec(),
                };
            }
            SubprocessOutput::ok("")
        }));
        let adb_bad_start =
            AndroidAdbDriver::with_runner(Some("rec-fail".into()), bad_start_runner);
        let start_err = adb_bad_start
            .record_start(tmp.path().join("bad.mp4"), 0, 0, Some(10.0))
            .await
            .unwrap_err();
        assert_eq!(start_err.code(), "RECORDING_START_FAILED");

        // 4. `record_stop` polls remote exit (`RUNNING` -> `EXITED`), retains session & remote
        //    MP4 on failed pull AND on corrupt MP4 (missing `moov`), blocks concurrent
        //    `record_start` with `RECORDING_ALREADY_ACTIVE`, and succeeds + atomically renames
        //    + cleans up remote MP4 when retried with valid `ftyp`+`moov`!
        let out_mp4 = tmp.path().join("retry_rec.mp4");
        let sample_mp4 = minimal_valid_mp4_bytes();
        let sample_mp4_mock = sample_mp4.clone();
        // pull_mode: 0 = fail pull, 1 = corrupt MP4 (ftyp only, no moov), 2 = valid MP4
        let pull_mode = Arc::new(AtomicUsize::new(0));
        let pull_mode_bg = Arc::clone(&pull_mode);
        let exit_polls = Arc::new(AtomicUsize::new(0));
        let exit_polls_bg = Arc::clone(&exit_polls);
        let pull_runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            let joined = args.join(" ");
            if joined.contains("echo RUNNING") {
                let n = exit_polls_bg.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    return SubprocessOutput::ok("RUNNING\n");
                }
                return SubprocessOutput::ok("EXITED\n");
            }
            if joined.contains("pull ")
                && let Some(dest) = args.last()
            {
                match pull_mode_bg.load(Ordering::SeqCst) {
                    0 => {
                        return SubprocessOutput {
                            status_code: 1,
                            stdout: Vec::new(),
                            stderr: b"adb: error: remote object pull failed".to_vec(),
                        };
                    }
                    1 => {
                        // Missing `moov` atom (unfinalized MP4)
                        let mut bad_mp4 = Vec::new();
                        bad_mp4.extend_from_slice(&16u32.to_be_bytes());
                        bad_mp4.extend_from_slice(b"ftypisom");
                        bad_mp4.extend_from_slice(&0u32.to_be_bytes());
                        let _ = std::fs::write(dest, &bad_mp4);
                    }
                    _ => {
                        let _ = std::fs::write(dest, &sample_mp4_mock);
                    }
                }
            }
            SubprocessOutput::ok("")
        }));
        let adb_pull = AndroidAdbDriver::with_runner(Some("rec-retry".into()), pull_runner.clone());
        adb_pull
            .record_start(out_mp4.clone(), 0, 0, Some(30.0))
            .await
            .unwrap();

        // 4a. Failed pull retains session & remote MP4 AND blocks new `record_start`.
        let first_stop_err = adb_pull.record_stop().await.unwrap_err();
        assert_eq!(first_stop_err.code(), "ADB_ERROR");
        assert!(adb_pull.record_status().await.unwrap().recording);
        assert!(
            exit_polls.load(Ordering::SeqCst) >= 2,
            "must poll until remote process exits"
        );
        let concurrent_start_err = adb_pull
            .record_start(tmp.path().join("other.mp4"), 0, 0, Some(10.0))
            .await
            .unwrap_err();
        assert_eq!(concurrent_start_err.code(), "RECORDING_ALREADY_ACTIVE");
        assert!(
            !pull_runner.recorded_calls().await.iter().any(|(_, a)| a
                .join(" ")
                .contains("rm -f /sdcard/Download/agent_iphone_rec_")),
            "remote MP4 must NOT be deleted when adb pull fails"
        );

        // 4b. Corrupt MP4 (missing `moov` atom) fails with RECORDING_MP4_INVALID, does NOT
        //     create destination file, and retains remote MP4!
        pull_mode.store(1, Ordering::SeqCst);
        let bad_mp4_err = adb_pull.record_stop().await.unwrap_err();
        assert_eq!(bad_mp4_err.code(), "RECORDING_MP4_INVALID");
        assert!(
            !out_mp4.exists(),
            "invalid staged MP4 must not be renamed to destination"
        );
        assert!(
            !pull_runner.recorded_calls().await.iter().any(|(_, a)| a
                .join(" ")
                .contains("rm -f /sdcard/Download/agent_iphone_rec_")),
            "remote MP4 must NOT be deleted when staged MP4 validation fails"
        );

        // 4c. Retry with valid `ftyp`+`moov` MP4 -> atomically renames, cleans up remote MP4,
        //     and releases the slot!
        pull_mode.store(2, Ordering::SeqCst);
        let recovered = adb_pull.record_stop().await.unwrap();
        assert!(!recovered.recording);
        assert_eq!(recovered.bytes_written, sample_mp4.len() as u64);
        assert!(out_mp4.exists());
        assert!(!adb_pull.record_status().await.unwrap().recording);
        assert!(pull_runner.recorded_calls().await.iter().any(|(_, a)| {
            a.join(" ")
                .contains("rm -f /sdcard/Download/agent_iphone_rec_")
        }));
    }

    #[tokio::test]
    async fn android_clipboard_routes_percent_s_and_dash_and_restores_clipboard_after_paste() {
        assert!(needs_android_clipboard_paste("foo%sbar", "auto"));
        assert!(needs_android_clipboard_paste("-flag", "auto"));
        assert!(!needs_android_clipboard_paste("plain ascii", "auto"));

        struct RestoreCheckRunner {
            clipboard: Mutex<String>,
            calls: Mutex<Vec<(Vec<String>, Vec<u8>)>>,
        }

        #[async_trait]
        impl SubprocessRunner for RestoreCheckRunner {
            async fn run(&self, program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                self.run_with_stdin(program, args, &[]).await
            }

            async fn run_with_stdin(
                &self,
                _program: &str,
                args: &[String],
                stdin_bytes: &[u8],
            ) -> CoreResult<SubprocessOutput> {
                self.calls
                    .lock()
                    .await
                    .push((args.to_vec(), stdin_bytes.to_vec()));
                let joined = args.join(" ");
                let stdin_str = String::from_utf8_lossy(stdin_bytes);
                if joined.ends_with("shell sh -s") && stdin_str.contains("cmd clipboard set-text") {
                    if let Some(after) = stdin_str.split("printf '%s' '").nth(1)
                        && let Some(b64) = after.split('\'').next()
                        && let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(b64)
                    {
                        *self.clipboard.lock().await =
                            String::from_utf8_lossy(&decoded).into_owned();
                    }
                    return Ok(SubprocessOutput::ok(""));
                }
                if joined.contains("cmd clipboard get-text") {
                    let cur = self.clipboard.lock().await.clone();
                    return Ok(SubprocessOutput::ok(format!("{cur}\n")));
                }
                Ok(SubprocessOutput::ok(""))
            }
        }

        let runner = Arc::new(RestoreCheckRunner {
            clipboard: Mutex::new("prior-clipboard-item".to_string()),
            calls: Mutex::new(Vec::new()),
        });
        let adb = AndroidAdbDriver::with_runner(Some("clip-restore".into()), runner.clone());

        let m1 = PhoneBackend::type_text(&adb, "foo%sbar", "auto", false, false)
            .await
            .unwrap();
        assert_eq!(m1, "adb_clipboard_paste");
        assert_eq!(
            *runner.clipboard.lock().await,
            "prior-clipboard-item",
            "clipboard must be restored to prior content after KEYCODE_PASTE"
        );

        let m2 = PhoneBackend::type_text(&adb, "-secret-flag", "auto", false, false)
            .await
            .unwrap();
        assert_eq!(m2, "adb_clipboard_paste");
        assert_eq!(
            *runner.clipboard.lock().await,
            "prior-clipboard-item",
            "clipboard must be restored after pasting leading-hyphen text"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tokio_subprocess_runner_handles_large_stdin_stdout_without_deadlock() {
        let runner = TokioSubprocessRunner;
        // 192 KiB > typical 64 KiB OS pipe buffer: sequential write-then-wait would deadlock!
        let payload = vec![b'x'; 192 * 1024];
        let out = tokio::time::timeout(
            Duration::from_secs(5),
            runner.run_with_stdin("cat", &[], &payload),
        )
        .await
        .expect("run_with_stdin must not deadlock on >64 KiB pipe I/O")
        .unwrap();
        assert_eq!(out.status_code, 0);
        assert_eq!(out.stdout.len(), payload.len());
    }

    #[tokio::test]
    async fn x86sim_driver_parses_snapshot_apps_clipboard_and_ax_action() {
        assert_eq!(
            TargetPlatform::parse("x86sim"),
            Some(TargetPlatform::X86Sim)
        );
        assert_eq!(
            TargetPlatform::parse("iosmux"),
            Some(TargetPlatform::X86Sim)
        );
        assert_eq!(TargetPlatform::X86Sim.as_str(), "x86sim");

        let runner = Arc::new(MockSubprocessRunner::new(|_prog, args| {
            if args.iter().any(|a| a == "snapshot") {
                SubprocessOutput::ok(
                    r#"{"schema":1,"phone":"bench-ocr","screen":[402.0,874.0],"front":["com.apple.Preferences"],"elements":[{"ref":"e1","role":"button","label":"General","frame":[16,120,370,44],"app":"com.apple.Preferences","pid":42}]}"#.as_bytes(),
                )
            } else if args.iter().any(|a| a == "listapps") {
                SubprocessOutput::ok(
                    r#"{"schema":1,"phone":"bench-ocr","apps":{"com.apple.Preferences":{"ApplicationType":"System","CFBundleDisplayName":"Settings","CFBundleShortVersionString":"1.0"}}}"#.as_bytes(),
                )
            } else if args.iter().any(|a| a == "pbpaste") {
                SubprocessOutput::ok(b"hello-x86sim".to_vec())
            } else if args.iter().any(|a| a == "pbcopy") {
                SubprocessOutput::ok(Vec::new())
            } else if args.iter().any(|a| a == "ax-action") {
                SubprocessOutput::ok(b"activated @e1".to_vec())
            } else {
                SubprocessOutput::ok(Vec::new())
            }
        }));

        let drv =
            X86SimDriver::with_runner(Some("bench-ocr".into()), "x86sim".into(), runner.clone());
        let (_, scr) = PhoneBackend::read_ax(&drv, None, false, false, false)
            .await
            .unwrap();
        assert_eq!(scr.width, 402.0);
        assert_eq!(scr.elements.len(), 1);
        assert_eq!(scr.elements[0].id, "e1");
        assert_eq!(scr.elements[0].label.as_deref(), Some("General"));

        let apps = PhoneBackend::list_apps(&drv, false, false, None)
            .await
            .unwrap();
        assert_eq!(apps.len(), 1);
        assert_eq!(apps[0].name, "Settings");

        let set_res = drv.set_clipboard_text("hello-x86sim").await.unwrap();
        assert_eq!(set_res["platform"], "x86sim");
        let clip = drv.get_clipboard().await.unwrap();
        assert_eq!(clip.text.as_deref(), Some("hello-x86sim"));

        let ax_res = drv
            .ax_perform_action(None, Some("e1"), Some("General"), AxAction::Activate)
            .await
            .unwrap();
        assert_eq!(ax_res["method"], "x86sim_ax_action");
        assert_eq!(ax_res["target"], "@e1");
    }

    #[tokio::test]
    async fn x86sim_parse_png_dimensions_and_non_tainting_type_error_and_launch_timeout() {
        // 1. Minimal valid 24-byte PNG signature + IHDR header (1206x2622) without any image payload
        //    proves `screenshot(false)` updates `screen_pixels` via IHDR without invoking PNG decode.
        let mut fake_png = Vec::new();
        fake_png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        fake_png.extend_from_slice(&13u32.to_be_bytes());
        fake_png.extend_from_slice(b"IHDR");
        fake_png.extend_from_slice(&1206u32.to_be_bytes());
        fake_png.extend_from_slice(&2622u32.to_be_bytes());
        assert_eq!(parse_png_dimensions(&fake_png), Some((1206, 2622)));
        assert_eq!(parse_png_dimensions(b"not-a-png"), None);

        let fake_png_for_runner = fake_png.clone();
        let runner = Arc::new(MockSubprocessRunner::new(move |_prog, args| {
            if let Some(pos) = args.iter().position(|a| a == "screenshot")
                && let Some(path) = args.get(pos + 1)
            {
                std::fs::write(path, &fake_png_for_runner).unwrap();
                return SubprocessOutput::ok(Vec::new());
            }
            if args.iter().any(|a| a == "type") {
                return SubprocessOutput {
                    status_code: 1,
                    stdout: Vec::new(),
                    stderr: b"error: no focused text field on screen\n".to_vec(),
                };
            }
            SubprocessOutput::ok(Vec::new())
        }));

        let drv = X86SimDriver::with_runner(Some("iosmux-bench-1".into()), "x86sim".into(), runner);
        let raw = PhoneBackend::screenshot(&drv, false).await.unwrap();
        assert_eq!(raw, fake_png);
        assert_eq!(*drv.screen_pixels.lock().await, (1206, 2622));

        // 2. Deterministic `no focused text field` maps to non-tainting `NO_FOCUSED_FIELD`.
        let err = PhoneBackend::type_text(&drv, "hello", "auto", false, false)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "NO_FOCUSED_FIELD");
        assert_eq!(
            crate::journal::classify_error_effect(&err, true),
            crate::journal::ActionEffect::NotSent
        );

        // 3. `launch_app` enforces bounded timeout instead of hanging indefinitely.
        struct SlowLaunchRunner;
        #[async_trait]
        impl SubprocessRunner for SlowLaunchRunner {
            async fn run(&self, _program: &str, _args: &[String]) -> CoreResult<SubprocessOutput> {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(SubprocessOutput::ok(b"1234".to_vec()))
            }
        }
        let slow_drv = X86SimDriver::with_runner(
            Some("iosmux-bench-2".into()),
            "x86sim".into(),
            Arc::new(SlowLaunchRunner),
        )
        .with_launch_timeout(Duration::from_millis(60));
        let launch_err = PhoneBackend::launch_app(&slow_drv, "com.apple.Health", &[], false, None)
            .await
            .unwrap_err();
        assert_eq!(launch_err.code(), "TIMEOUT");
    }

    #[tokio::test]
    async fn x86sim_raw_launcher_resolution_env_injection_cmd_timeout_and_status_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let app_dir = home.join(".local/share/x86sim/app/0.18.0");
        let app_cli = app_dir.join("cli");
        let app_bin = app_dir.join("bin");
        let raw_bin = app_cli.join("x86sim");
        let wrapper_bin = home.join(".local/bin/x86sim");
        std::fs::create_dir_all(&app_cli).unwrap();
        std::fs::create_dir_all(&app_bin).unwrap();
        std::fs::create_dir_all(wrapper_bin.parent().unwrap()).unwrap();
        std::fs::write(&raw_bin, b"#!/bin/sh\n").unwrap();
        std::fs::write(&wrapper_bin, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        let expected_app_bin = {
            std::os::unix::fs::symlink(&app_cli, home.join(".local/share/x86sim/cli")).unwrap();
            std::fs::canonicalize(&app_bin).unwrap_or(app_bin)
        };
        #[cfg(not(unix))]
        let expected_app_bin = {
            let cli_dir = home.join(".local/share/x86sim/cli");
            let fallback_bin = home.join(".local/share/x86sim/bin");
            std::fs::create_dir_all(&cli_dir).unwrap();
            std::fs::create_dir_all(&fallback_bin).unwrap();
            std::fs::write(cli_dir.join("x86sim"), b"#!/bin/sh\n").unwrap();
            std::fs::canonicalize(&fallback_bin).unwrap_or(fallback_bin)
        };

        // 1. Raw launcher is preferred over `~/.local/bin/x86sim` AppImage wrapper and injects
        //    `X86SIM_ROOT`, `X86SIM_SCRATCH`, and `<app>/bin` on `PATH`.
        let resolved = resolve_x86sim_launcher_from(
            None,
            None,
            None,
            Some(std::ffi::OsString::from("/usr/bin:/bin")),
            Some(home.to_path_buf()),
        )
        .unwrap();
        assert_eq!(resolved.bin, home.join(".local/share/x86sim/cli/x86sim"));
        let env_map: HashMap<String, String> = resolved.env.into_iter().collect();
        assert_eq!(
            env_map.get("X86SIM_ROOT").map(String::as_str),
            Some(home.join(".local/share/x86sim").to_string_lossy().as_ref())
        );
        assert_eq!(
            env_map.get("X86SIM_SCRATCH").map(String::as_str),
            Some(home.join(".cache/x86sim").to_string_lossy().as_ref())
        );
        assert!(
            env_map
                .get("PATH")
                .is_some_and(|p| p.contains(&expected_app_bin.to_string_lossy().into_owned())),
            "resolved PATH should prepend <app>/bin: {env_map:?}"
        );

        // 2. Explicit `AGENT_IPHONE_X86SIM_BIN` override bypasses raw launcher detection.
        let explicit = resolve_x86sim_launcher_from(
            Some(wrapper_bin.as_os_str().to_os_string()),
            None,
            None,
            None,
            Some(home.to_path_buf()),
        )
        .unwrap();
        assert_eq!(explicit.bin, wrapper_bin);
        assert!(explicit.env.is_empty());

        // 3. `X86SimDriver` forwards env overrides, caches `status()` within TTL, and enforces
        //    bounded `cmd_timeout` on regular commands.
        type RecordedEnvCall = (Vec<String>, Vec<(String, String)>);
        struct EnvCountingRunner {
            calls: Mutex<Vec<RecordedEnvCall>>,
            delay: Duration,
        }
        #[async_trait]
        impl SubprocessRunner for EnvCountingRunner {
            async fn run(&self, _program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                self.run_with_env(_program, args, &[]).await
            }
            async fn run_with_env(
                &self,
                _program: &str,
                args: &[String],
                env: &[(String, String)],
            ) -> CoreResult<SubprocessOutput> {
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                self.calls.lock().await.push((args.to_vec(), env.to_vec()));
                Ok(SubprocessOutput::ok(
                    b"device-a64-bench-1  iPhone 17 Pro  804x1748  iOS 27.2  bench-1\n".to_vec(),
                ))
            }
        }

        let runner = Arc::new(EnvCountingRunner {
            calls: Mutex::new(Vec::new()),
            delay: Duration::ZERO,
        });
        let drv = X86SimDriver::with_runner_and_env(
            Some("bench-1".into()),
            "/raw/x86sim".into(),
            vec![("X86SIM_ROOT".into(), "/custom/root".into())],
            runner.clone(),
        );
        let s1 = PhoneBackend::status(&drv).await.unwrap();
        let s2 = PhoneBackend::status(&drv).await.unwrap();
        assert_eq!(s1.udid, "bench-1");
        assert_eq!(s2.udid, "bench-1");
        let calls = runner.calls.lock().await;
        assert_eq!(calls.len(), 1, "second status() within TTL must hit cache");
        assert_eq!(
            calls[0].1,
            vec![("X86SIM_ROOT".to_string(), "/custom/root".to_string())]
        );

        let slow_runner = Arc::new(EnvCountingRunner {
            calls: Mutex::new(Vec::new()),
            delay: Duration::from_secs(5),
        });
        let timeout_drv =
            X86SimDriver::with_runner(Some("bench-1".into()), "/raw/x86sim".into(), slow_runner)
                .with_cmd_timeout(Duration::from_millis(50));
        let tap_err = PhoneBackend::tap(&timeout_drv, 1000, 1000)
            .await
            .unwrap_err();
        assert_eq!(tap_err.code(), "TIMEOUT");
    }

    #[tokio::test]
    async fn x86sim_type_text_redacts_input_on_error_and_status_scale_is_accurate() {
        struct FailTypeAndScaleRunner;
        #[async_trait]
        impl SubprocessRunner for FailTypeAndScaleRunner {
            async fn run(&self, _program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                self.run_with_env(_program, args, &[]).await
            }
            async fn run_with_env(
                &self,
                _program: &str,
                args: &[String],
                _env: &[(String, String)],
            ) -> CoreResult<SubprocessOutput> {
                if args.iter().any(|a| a == "type") {
                    return Ok(SubprocessOutput {
                        status_code: 1,
                        stdout: Vec::new(),
                        stderr: b"x86sim type failed for example-test-placeholder".to_vec(),
                    });
                }
                if args.iter().any(|a| a == "list") {
                    return Ok(SubprocessOutput::ok(
                        b"device-a64-scale-1  iPhone 17 Pro  1206x2622  iOS 27.2  scale-1\n"
                            .to_vec(),
                    ));
                }
                Ok(SubprocessOutput::ok(Vec::new()))
            }
        }

        let drv = X86SimDriver::with_runner(
            Some("scale-1".into()),
            "/raw/x86sim".into(),
            Arc::new(FailTypeAndScaleRunner),
        );
        // 1. Scale for 1206x2622 / 402x874 must be 3.0 (not truncated/hardcoded 2.0).
        let st = PhoneBackend::status(&drv).await.unwrap();
        assert_eq!(st.screen_width, Some(1206));
        assert_eq!(st.screen_height, Some(2622));
        assert_eq!(st.point_width, Some(402));
        assert_eq!(st.point_height, Some(874));
        assert!((st.scale.unwrap_or(0.0) - 3.0).abs() < 1e-6);

        // 2. Failing `type_text` must never echo the typed value in command error text.
        let err = PhoneBackend::type_text(&drv, "example-test-placeholder", "auto", false, false)
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            !msg.contains("example-test-placeholder"),
            "type_text error leaked typed value: {msg}"
        );
        assert!(
            msg.contains("<redacted>"),
            "expected <redacted> placeholder in error: {msg}"
        );

        // 3. `CanvasPlatform::parse("x86sim")` resolves to `CanvasPlatform::X86Sim`.
        assert_eq!(
            crate::canvas::CanvasPlatform::parse("x86sim"),
            Some(crate::canvas::CanvasPlatform::X86Sim)
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn x86sim_strokes_stream_continuous_touch_events_over_simhid_sock() {
        use tokio::io::AsyncReadExt;
        use tokio::net::UnixListener;

        // macOS `SUN_LEN` is 104 bytes and `std::env::temp_dir()` can be ~50 bytes
        // (`/var/folders/.../T/`), so keep the Unix socket path compact under `/tmp`.
        let tmp_dir = std::path::PathBuf::from("/tmp").join(format!(
            "ai-sh-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let sock_path = tmp_dir.join("simhid.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server_task = tokio::spawn(async move {
            let (mut conn, _) = listener.accept().await.unwrap();
            let mut buf = String::new();
            let _ = conn.read_to_string(&mut buf).await;
            buf
        });

        struct PanicRunner;
        #[async_trait]
        impl SubprocessRunner for PanicRunner {
            async fn run(&self, _program: &str, _args: &[String]) -> CoreResult<SubprocessOutput> {
                panic!("subprocess swipe fallback must not be called when simhid.sock is present");
            }
        }

        let drv = X86SimDriver::with_runner(
            Some("qa12-1".into()),
            "/raw/x86sim".into(),
            Arc::new(PanicRunner),
        )
        .with_simhid_socket(sock_path.clone());

        let strokes = vec![
            agent_iphone_protocol::StrokeSegment {
                points: vec![(0, 0), (32768, 32768), (65535, 65535)],
                duration_secs: 0.06,
                samples: None,
                after_ms: None,
            },
            agent_iphone_protocol::StrokeSegment {
                points: vec![(65535, 0), (0, 65535)],
                duration_secs: 0.05,
                samples: None,
                after_ms: None,
            },
        ];
        let count = PhoneBackend::strokes(&drv, &strokes, 20).await.unwrap();
        assert_eq!(count, 2);

        let received = server_task.await.unwrap();
        let lines: Vec<&str> = received.lines().collect();
        // Stroke 1: down + 2 moves + up; Stroke 2: down + 1 move + up => 7 lines total on 1 conn.
        assert_eq!(lines.len(), 7, "unexpected simhid lines: {lines:?}");
        assert!(lines[0].starts_with("touch down 0.000000 0.000000"));
        assert!(lines[1].starts_with("touch move 0.500008 0.500008"));
        assert!(lines[2].starts_with("touch move 1.000000 1.000000"));
        assert!(lines[3].starts_with("touch up 1.000000 1.000000"));
        assert!(lines[4].starts_with("touch down 1.000000 0.000000"));
        assert!(lines[5].starts_with("touch move 0.000000 1.000000"));
        assert!(lines[6].starts_with("touch up 0.000000 1.000000"));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn x86sim_open_url_retries_once_after_posix_exit_60_cold_start() {
        struct ColdOpenUrlRunner {
            calls: Mutex<Vec<Vec<String>>>,
        }
        #[async_trait]
        impl SubprocessRunner for ColdOpenUrlRunner {
            async fn run(&self, _program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                self.run_with_env(_program, args, &[]).await
            }
            async fn run_with_env(
                &self,
                _program: &str,
                args: &[String],
                _env: &[(String, String)],
            ) -> CoreResult<SubprocessOutput> {
                let mut calls = self.calls.lock().await;
                let openurl_attempts = calls
                    .iter()
                    .filter(|c| c.iter().any(|a| a == "openurl"))
                    .count();
                calls.push(args.to_vec());
                if args.iter().any(|a| a == "openurl") && openurl_attempts == 0 {
                    return Ok(SubprocessOutput {
                        status_code: 60,
                        stdout: Vec::new(),
                        stderr: b"NSPOSIXErrorDomain, code=60".to_vec(),
                    });
                }
                Ok(SubprocessOutput::ok(Vec::new()))
            }
        }

        let runner = Arc::new(ColdOpenUrlRunner {
            calls: Mutex::new(Vec::new()),
        });
        let drv =
            X86SimDriver::with_runner(Some("qa12-1".into()), "/raw/x86sim".into(), runner.clone())
                .with_launch_timeout(Duration::from_secs(5));

        let (bundle, _) = PhoneBackend::open_url(&drv, "http://127.0.0.1:8765/draw.html", None)
            .await
            .unwrap();
        assert_eq!(bundle, "com.apple.mobilesafari");
        let calls = runner.calls.lock().await;
        assert_eq!(
            calls.len(),
            3,
            "expected openurl -> launch safari -> openurl retry: {calls:?}"
        );
        assert!(calls[0].iter().any(|a| a == "openurl"));
        assert!(calls[1].iter().any(|a| a == "launch"));
        assert!(calls[2].iter().any(|a| a == "openurl"));
    }

    #[test]
    fn adb_lock_state_parser_handles_current_user_profiles_window_policy_and_unavailable() {
        // Locked Secure Folder profile (id=150) must NOT mark unlocked `(current)` user locked.
        let trust_unlocked_with_locked_profile = "\
 User \"Owner\" (id=0, flags=0x4c13) (current): trustState=UNTRUSTED, trustManaged=0, deviceLocked=0, isActiveUnlockRunning=0\n\
 User \"Dual\" (id=95, flags=0x20001010) (profile with unified challenge): deviceLocked=0\n\
 User \"Folder\" (id=150, flags=0x61010) (profile with separate challenge): deviceLocked=1\n";
        assert_eq!(
            parse_adb_lock_state(None, Some(trust_unlocked_with_locked_profile)),
            (Some(false), "adb_dumpsys_trust".to_string())
        );

        // When the `(current)` user itself has `deviceLocked=1`, report locked.
        let trust_locked = trust_unlocked_with_locked_profile.replace(
            "trustManaged=0, deviceLocked=0",
            "trustManaged=0, deviceLocked=1",
        );
        assert_eq!(
            parse_adb_lock_state(None, Some(&trust_locked)),
            (Some(true), "adb_dumpsys_trust".to_string())
        );

        // Fallback when no anchored `(current):` user line is present.
        assert_eq!(
            parse_adb_lock_state(None, Some("deviceLocked=1")),
            (Some(true), "adb_dumpsys_trust".to_string())
        );
        assert_eq!(
            parse_adb_lock_state(None, Some("deviceLocked=0")),
            (Some(false), "adb_dumpsys_trust".to_string())
        );

        // `dumpsys window policy` lock markers (including One UI KeyguardStateMonitor).
        let window_locked = "  KeyguardServiceDelegate\n    mIsShowing=true\n";
        assert_eq!(
            parse_adb_lock_state(Some(window_locked), Some("deviceLocked=0")),
            (Some(true), "adb_dumpsys_window".to_string())
        );
        assert_eq!(
            parse_adb_lock_state(Some("mShowingLockscreen=false"), None),
            (Some(false), "adb_dumpsys_window".to_string())
        );

        // Unavailable/empty outputs must return `None` + `"unavailable"`, never `Some(false)`.
        assert_eq!(
            parse_adb_lock_state(None, None),
            (None, "unavailable".to_string())
        );
        assert_eq!(
            parse_adb_lock_state(Some(""), Some("")),
            (None, "unavailable".to_string())
        );

        // KeyguardServiceDelegate cached `showing=true` must yield to authoritative
        // nested KeyguardStateMonitor `mIsShowing=false` when trust reports unlocked.
        let delegate_stale_showing = concat!(
            "  KeyguardServiceDelegate\n",
            "    showing=true\n",
            "    showingAndNotOccluded=false\n",
            "    KeyguardStateMonitor\n",
            "      mIsShowing=false\n",
            "      mSimSecure=false\n",
        );
        assert_eq!(
            parse_adb_lock_state(Some(delegate_stale_showing), Some("deviceLocked=0")),
            (Some(false), "adb_dumpsys_trust".to_string())
        );
        assert_eq!(
            parse_adb_window_lock_state(delegate_stale_showing),
            Some(false)
        );

        // Wrapped `(current)` user block (with or without trailing colon) carrying
        // `deviceLocked=1` on a continuation line must report locked (`Some(true)`).
        let wrapped_trust = concat!(
            " User \"Owner\" (id=0, flags=0x4c13) (current)\n",
            "   trustState=UNTRUSTED, trustManaged=0\n",
            "   deviceLocked=1, isActiveUnlockRunning=0\n",
            " User \"Folder\" (id=150, flags=0x61010):\n",
            "   deviceLocked=0\n",
        );
        assert_eq!(
            parse_adb_lock_state(None, Some(wrapped_trust)),
            (Some(true), "adb_dumpsys_trust".to_string())
        );
    }

    #[tokio::test]
    async fn adb_status_falls_back_to_dumpsys_window_when_policy_has_no_lock_state() {
        struct FallbackWindowRunner;
        #[async_trait]
        impl SubprocessRunner for FallbackWindowRunner {
            async fn run(&self, _program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                if args.windows(2).any(|w| w == ["wm", "size"]) {
                    return Ok(SubprocessOutput::ok(b"Physical size: 1080x2400\n".to_vec()));
                }
                if args
                    .windows(3)
                    .any(|w| w == ["dumpsys", "window", "policy"])
                {
                    return Ok(SubprocessOutput::ok(
                        b"WINDOW MANAGER POLICY STATE\n".to_vec(),
                    ));
                }
                if args.windows(2).any(|w| w == ["dumpsys", "window"]) {
                    return Ok(SubprocessOutput::ok(
                        b"  mShowingLockscreen=true\n".to_vec(),
                    ));
                }
                if args.windows(2).any(|w| w == ["dumpsys", "trust"]) {
                    return Ok(SubprocessOutput::ok(Vec::new()));
                }
                Ok(SubprocessOutput::ok(Vec::new()))
            }
        }

        let drv = AndroidAdbDriver::with_runner(
            Some("ser-fallback".into()),
            Arc::new(FallbackWindowRunner),
        );
        let st = PhoneBackend::status(&drv).await.unwrap();
        assert_eq!(st.locked, Some(true));
        assert_eq!(st.lock_state_source.as_deref(), Some("adb_dumpsys_window"));
    }

    #[tokio::test]
    async fn adb_status_reports_unavailable_when_dumpsys_fails_and_parses_when_present() {
        struct LockStatusRunner {
            trust: Option<String>,
            window: Option<String>,
        }
        #[async_trait]
        impl SubprocessRunner for LockStatusRunner {
            async fn run(&self, _program: &str, args: &[String]) -> CoreResult<SubprocessOutput> {
                if args.windows(2).any(|w| w == ["wm", "size"]) {
                    return Ok(SubprocessOutput::ok(b"Physical size: 1080x2400\n".to_vec()));
                }
                if args.windows(2).any(|w| w == ["dumpsys", "trust"]) {
                    return match &self.trust {
                        Some(out) => Ok(SubprocessOutput::ok(out.as_bytes().to_vec())),
                        None => Ok(SubprocessOutput {
                            status_code: 1,
                            stdout: Vec::new(),
                            stderr: b"trust unavailable".to_vec(),
                        }),
                    };
                }
                if args.windows(2).any(|w| w == ["dumpsys", "window"]) {
                    return match &self.window {
                        Some(out) => Ok(SubprocessOutput::ok(out.as_bytes().to_vec())),
                        None => Ok(SubprocessOutput {
                            status_code: 1,
                            stdout: Vec::new(),
                            stderr: b"window unavailable".to_vec(),
                        }),
                    };
                }
                Ok(SubprocessOutput::ok(Vec::new()))
            }
        }

        let unavail = AndroidAdbDriver::with_runner(
            Some("ser-1".into()),
            Arc::new(LockStatusRunner {
                trust: None,
                window: None,
            }),
        );
        let st_unavail = PhoneBackend::status(&unavail).await.unwrap();
        assert_eq!(st_unavail.locked, None);
        assert_eq!(st_unavail.lock_state_source.as_deref(), Some("unavailable"));

        let locked_drv = AndroidAdbDriver::with_runner(
            Some("ser-2".into()),
            Arc::new(LockStatusRunner {
                trust: Some(
                    " User \"Owner\" (id=0, flags=0x4c13) (current): deviceLocked=1\n".into(),
                ),
                window: Some("mShowingLockscreen=true\n".into()),
            }),
        );
        let st_locked = PhoneBackend::status(&locked_drv).await.unwrap();
        assert_eq!(st_locked.locked, Some(true));
        assert_eq!(
            st_locked.lock_state_source.as_deref(),
            Some("adb_dumpsys_window")
        );
    }

    #[test]
    fn parse_simctl_compact_logs_attaches_multiline_continuations_to_previous_entry() {
        let raw = "\
Filtering the log data using \"type == 1024\"
Timestamp                       Ty Process[PID:TID]
2026-01-02 12:34:56.789 E  MyApp[1234:5678] Uncaught NSInvalidArgumentException
    0   CoreFoundation  0x000000018040c000 __exceptionPreprocess + 164
    1   libobjc.A.dylib 0x0000000180054120 objc_exception_throw + 60
    Caused by: nil value
    }
2026-01-02 12:34:57.012 Df SpringBoard[55:99] Recovered cleanly
";
        let entries = parse_simctl_compact_logs(raw);
        assert_eq!(
            entries.len(),
            2,
            "continuations must not create new entries"
        );

        assert_eq!(entries[0].seq, 1);
        assert_eq!(entries[0].timestamp, "2026-01-02 12:34:56.789");
        assert_eq!(entries[0].level, "error");
        assert_eq!(entries[0].process, "MyApp");
        assert_eq!(entries[0].pid, 1234);
        assert_eq!(
            entries[0].message,
            "Uncaught NSInvalidArgumentException\n\
             0   CoreFoundation  0x000000018040c000 __exceptionPreprocess + 164\n\
             1   libobjc.A.dylib 0x0000000180054120 objc_exception_throw + 60\n\
             Caused by: nil value\n\
             }"
        );

        assert_eq!(entries[1].seq, 2);
        assert_eq!(entries[1].timestamp, "2026-01-02 12:34:57.012");
        assert_eq!(entries[1].level, "info");
        assert_eq!(entries[1].process, "SpringBoard");
        assert_eq!(entries[1].pid, 55);
        assert_eq!(entries[1].message, "Recovered cleanly");
    }

    #[test]
    fn parse_simctl_compact_logs_rejects_timestamp_only_continuations_and_accepts_timezone_suffixes()
     {
        let raw = "\
2026-01-02 12:34:56.789+0900 E  MyApp[1234:5a6b] Socket error details:
2026-01-02 12:34:56 Connection closed by peer
2026-01-02 12:34:57Z Df SpringBoard[55:99] Reconnected cleanly
2026-01-02 12:34:58.123456-0700 I  Preferences[7788:0x1f] Ready
";
        let entries = parse_simctl_compact_logs(raw);
        assert_eq!(
            entries.len(),
            3,
            "timestamp-prefixed continuation must stay attached to entry 1"
        );

        assert_eq!(entries[0].timestamp, "2026-01-02 12:34:56.789+0900");
        assert_eq!(entries[0].level, "error");
        assert_eq!(entries[0].process, "MyApp");
        assert_eq!(entries[0].pid, 1234);
        assert_eq!(
            entries[0].message,
            "Socket error details:\n2026-01-02 12:34:56 Connection closed by peer"
        );

        assert_eq!(entries[1].timestamp, "2026-01-02 12:34:57Z");
        assert_eq!(entries[1].level, "info");
        assert_eq!(entries[1].process, "SpringBoard");
        assert_eq!(entries[1].pid, 55);
        assert_eq!(entries[1].message, "Reconnected cleanly");

        assert_eq!(entries[2].timestamp, "2026-01-02 12:34:58.123456-0700");
        assert_eq!(entries[2].level, "info");
        assert_eq!(entries[2].process, "Preferences");
        assert_eq!(entries[2].pid, 7788);
        assert_eq!(entries[2].message, "Ready");
    }
}
