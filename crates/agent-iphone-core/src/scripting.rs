//! Embedded QuickJS (`rquickjs`) Code Mode runtime for `phone_script`.
//!
//! Exposes a clean, platform-neutral `phone` global object (`phone.status()`,
//! `phone.observe()`, `phone.read()`, `phone.find()`, `phone.tap()`, `phone.type()`,
//! `phone.swipe()`, `phone.key()`, `phone.button()`, `phone.home()`, `phone.launch()`,
//! `phone.sleep()`, `phone.log()`) plus global `args` and built-in saved scripts.
//!
//! Sandbox hardening:
//! - Handle-registry + JS `WeakSet`-style `@eN` ref validation preventing forged refs
//! - Configurable CPU time-slice interrupt handler (`60ms` slices by default)
//! - Uncatchable `taint_abort` termination that aborts JS even inside `try { ... } catch {}`
//!   when the session becomes tainted or paused for human takeover.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{CoreError, CoreResult};
use crate::service::{ObserveOptions, PhoneAction, PhoneClient, ReadOptions, WaitOptions};

/// Default memory limit for persistent sticky QuickJS REPL sessions (16 MiB).
pub const DEFAULT_REPL_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Maximum QuickJS JavaScript call-stack size (1 MiB, safely below `QUICKJS_THREAD_STACK_BYTES`).
pub const QUICKJS_MAX_STACK_BYTES: usize = 1024 * 1024;
/// Default idle TTL for persistent sticky QuickJS REPL sessions (10 minutes).
pub const DEFAULT_REPL_IDLE_TTL_SECS: u64 = 600;
/// Maximum concurrent sticky REPL sessions retained in [`StickyReplManager`].
pub const MAX_REPL_SESSIONS: usize = 16;

/// Runtime progressive discovery documentation for QuickJS Code Mode (`phone.help([topic])`).
pub fn quickjs_api_help(topic: Option<&str>) -> String {
    let key = topic
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_start_matches("phone.").to_ascii_lowercase());
    match key.as_deref() {
        None => [
            "// agent-iphone QuickJS Code Mode SDK (all methods are SYNCHRONOUS — no async/await)",
            "interface PhoneSDK {",
            "  status(): DeviceStatus;",
            "  read(opts?: { format?: 'json'|'tree'|'diff', query?: string, scope?: string, interactive?: boolean, max_depth?: number, max_age_ms?: number, auto_settle_ms?: number, app_only?: boolean, full?: boolean, fallback?: 'auto'|'vision'|'ocr' }): ReadResult;",
            "  readTree(opts?: { diff?: boolean, query?: string, scope?: string, interactive?: boolean, max_depth?: number, max_age_ms?: number, include_bounds?: boolean }): TreeReadResult;",
            "  observe(opts?: { elements_mode?: 'auto'|'ax'|'vision'|'ocr'|'hybrid'|'none', format?: 'json'|'tree'|'diff', query?: string, interactive?: boolean, som?: boolean, point_coords?: boolean, auto_settle_ms?: number }): PhoneObservation;",
            "  find(selector: string | SelectorObj): FindResult;",
            "  tap(target: string | Handle | ActReq): ActResult;",
            "  doubleTap(target, opts?): ActResult;",
            "  longPress(target, opts?): ActResult;",
            "  fill(target, text: string, opts?): ActResult;",
            "  type(text: string, opts?): ActResult;",
            "  swipe(direction: 'up'|'down'|'left'|'right', opts?): ActResult;",
            "  scroll(direction, opts?): ActResult;",
            "  scrollUntil(until: string | Condition, opts?): ActResult;",
            "  axAction(target, ax_action?: 'activate'|'increment'|'decrement'|'scroll_to_visible', opts?): ActResult;",
            "  act(req: PhoneAction): ActResult;",
            "  wait(opts: string | { text?: string, label?: string, timeout?: number }): WaitResult;",
            "  open(app: string, opts?): ActResult; // alias: launch(bundle_id, opts?)",
            "  terminate(bundle_id: string, opts?): ActResult;",
            "  openUrl(uri: string, opts?): ActResult;",
            "  home(opts?): ActResult; button(btn): ActResult; key(key, count?): ActResult;",
            "  apps(opts?: string | { query?: string }): AppList;",
            "  alertStatus(): AlertStatus; handleAlert(opts?): ActResult;",
            "  clipboardGet(): Clipboard; clipboardSet(text): ActResult;",
            "  liveActivities(): LiveActivities; sleep(ms: number): boolean; log(...args): null;",
            "  appGuide(appOrBundle: string, opts?: { force?: boolean }): AppGuideLookup;",
            "  replStatus(): ReplStatus; replReset(reason?: string): { ok: boolean, reset_scheduled: boolean };",
            "  taintStatus(): SessionTaintSnapshot; yieldStatus(): HumanYieldSnapshot;",
            "  isValidHandle(el): boolean; isValidRef(refStr: string): boolean;",
            "  help(topic?: string): string;",
            "}",
            "// Tip: call phone.help('readTree'), phone.help('appGuide'), phone.help('repl'), phone.help('tap'), phone.help('fill'), phone.help('observe'), or phone.help('axAction') for focused examples.",
        ]
        .join("\n"),
        Some("appguide" | "guide") => [
            "phone.appGuide(appOrBundle, opts?)",
            "  Returns a compact (<400 char) lazy iOS micro-guide on first contact per session (Settings, Safari, Messages, Mail, App Store, Photos, Notes, Calendar, Clock + custom overrides).",
            "  Pass `{ force: true }` to re-emit an already-seen guide.",
            "Example:",
            "  const g = phone.appGuide('Settings');",
            "  if (g.guide) phone.log(g.guide);",
        ]
        .join("\n"),
        Some("repl" | "replstatus" | "replreset") => [
            "Sticky QuickJS REPL (`phone_repl` / `phone.replStatus()` / `phone.replReset()`)",
            "  Bindings (`var x = ...`, `function f() {}`, `globalThis.state = ...`) persist across turns with a 16 MiB memory cap and 10m idle TTL.",
            "  The VM auto-wipes fail-closed on taint escalation, human pause/stop, control-lock revocation, human auto-yield, or explicit reset.",
            "Example:",
            "  var seen = seen || 0; seen += 1;",
            "  ({ seen, repl: phone.replStatus(), taint: phone.taintStatus() });",
        ]
        .join("\n"),
        Some("read" | "readtree" | "tree" | "diff") => [
            "phone.read(opts?) / phone.readTree(opts?)",
            "  Reads the live iOS Accessibility tree. Defaults to fresh (max_age_ms=0) after any mutation.",
            "  Options: format ('json'|'tree'|'diff'), query, scope, interactive, max_depth, max_age_ms, auto_settle_ms, app_only, full, include_bounds, fallback.",
            "Example:",
            "  const initial = phone.readTree({ interactive: true });",
            "  phone.tap({ label: 'Wi-Fi' });",
            "  const delta = phone.readTree({ diff: true }); // compact +/-/~ diff, fresh post-mutation",
        ]
        .join("\n"),
        Some("observe") => [
            "phone.observe(opts?)",
            "  Captures screen + elements (inline image omitted inside scripts). Supports format: 'tree'|'diff'|'json', query, scope, interactive, auto_settle_ms.",
            "Example:",
            "  const obs = phone.observe({ elements_mode: 'auto', format: 'tree', interactive: true });",
            "  phone.log(obs.tree);",
        ]
        .join("\n"),
        Some("tap" | "doubletap" | "longpress" | "act") => [
            "phone.tap(target) / phone.act(req)",
            "  Taps a minted handle, '@eN' ref, selector string, or full PhoneAction object.",
            "Example:",
            "  const r = phone.readTree({ query: 'General' });",
            "  phone.tap({ label: 'General', observe_after: true });",
        ]
        .join("\n"),
        Some("fill" | "type") => [
            "phone.fill(target, text, opts?) / phone.type(text, opts?)",
            "  Focuses target field and enters text (with optional clear/verify options).",
            "Example:",
            "  phone.fill({ label: 'Search' }, 'Wi-Fi');",
        ]
        .join("\n"),
        Some("axaction") => [
            "phone.axAction(target, ax_action?, opts?)",
            "  Invokes native iOS accessibility action directly ('activate', 'increment', 'decrement', 'scroll_to_visible').",
            "Example:",
            "  phone.axAction('Wi-Fi', 'activate');",
        ]
        .join("\n"),
        Some("wait" | "scrolluntil") => [
            "phone.wait(opts) / phone.scrollUntil(until, opts?)",
            "  Polls until text/label appears or scrolls until a condition matches.",
            "Example:",
            "  phone.wait({ label: 'Bluetooth', timeout: 5 });",
            "  phone.scrollUntil('Privacy', { direction: 'down', max_scrolls: 6 });",
        ]
        .join("\n"),
        Some(other) => format!(
            "No dedicated help topic for '{other}'. Call phone.help() for the full SDK index or try 'readTree', 'read', 'observe', 'tap', 'fill', 'axAction', or 'wait'."
        ),
    }
}

/// Default QuickJS CPU time slice duration before yielding / checking sandbox invariants.
pub const DEFAULT_CPU_SLICE_MS: u64 = 60;

/// Sandbox hardening configuration for QuickJS script execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptSandboxConfig {
    /// CPU time slice interval in milliseconds (default: `60ms`).
    pub cpu_slice_ms: u64,
    /// Optional total CPU budget in milliseconds (independent of wall-clock `timeout_s`).
    pub max_cpu_ms: Option<u64>,
    /// Enforce `@eN` handle-registry validation against refs observed in this script run.
    pub validate_refs: bool,
    /// Immediately trigger an uncatchable interrupt if the client session is tainted.
    pub abort_on_taint: bool,
    /// Immediately trigger an uncatchable interrupt if the client is paused for human takeover.
    pub abort_on_pause: bool,
}

impl Default for ScriptSandboxConfig {
    fn default() -> Self {
        Self {
            cpu_slice_ms: DEFAULT_CPU_SLICE_MS,
            max_cpu_ms: None,
            validate_refs: true,
            abort_on_taint: true,
            abort_on_pause: true,
        }
    }
}

/// Metadata and source of a saved or built-in automation script.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedScript {
    pub name: String,
    pub description: String,
    pub source: String,
    pub builtin: bool,
}

/// Built-in saved scripts shipped inside the binary.
pub fn builtin_scripts() -> Vec<SavedScript> {
    vec![
        SavedScript {
            name: "settings-version".into(),
            description: "Read the connected device's iOS version and screen geometry.".into(),
            source: r#"
const st = phone.status();
({ udid: st.udid, device_name: st.device_name, ios_version: st.ios_version, locked: st.locked });
"#
            .trim()
            .into(),
            builtin: true,
        },
        SavedScript {
            name: "screen-summary".into(),
            description: "Read the current accessibility tree and return top labels.".into(),
            source: r#"
const r = phone.read({ full: false });
const labels = (r.elements || [])
  .filter(e => e.role !== "application" && e.label)
  .slice(0, args.limit || 20)
  .map(e => ({ role: e.role, label: e.label }));
({ apps: r.apps, count: r.element_count, labels });
"#
            .trim()
            .into(),
            builtin: true,
        },
        SavedScript {
            name: "tap-label".into(),
            description: "Find and tap an element matching args.label.".into(),
            source: r#"
if (!args.label) { throw new Error("args.label is required"); }
phone.tap({ label: args.label, observe_after: !!args.observe_after });
"#
            .trim()
            .into(),
            builtin: true,
        },
    ]
}

/// List built-in and user-saved scripts from `~/.config/agent-iphone/scripts/*.js`.
pub fn list_scripts() -> Vec<SavedScript> {
    let mut all = builtin_scripts();
    if let Some(cfg) = dirs::config_dir() {
        let dir = cfg.join("agent-iphone").join("scripts");
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("js") {
                    if let (Some(stem), Ok(source)) = (
                        p.file_stem().and_then(|s| s.to_str()),
                        std::fs::read_to_string(&p),
                    ) {
                        all.push(SavedScript {
                            name: stem.to_string(),
                            description: format!("User script ({})", p.display()),
                            source,
                            builtin: false,
                        });
                    }
                }
            }
        }
    }
    all
}

/// Lookup a saved or built-in script by name.
pub fn find_script(name: &str) -> Option<SavedScript> {
    list_scripts()
        .into_iter()
        .find(|s| s.name.eq_ignore_ascii_case(name.trim()))
}

/// Execution options for `run_script`.
#[derive(Debug, Clone, Default)]
pub struct ScriptRunOptions {
    pub args: Map<String, Value>,
    pub timeout_s: Option<f64>,
    pub memory_mb: Option<usize>,
    pub session_key: Option<String>,
}

/// Execution result returned by `run_script`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptRunResult {
    pub ok: bool,
    pub value: Value,
    pub logs: Vec<String>,
    pub elapsed_ms: u64,
}

/// Configuration for [`StickyReplSession`] and [`StickyReplManager`].
#[derive(Debug, Clone)]
pub struct ReplConfig {
    /// Strict QuickJS heap limit in bytes (default: 16 MiB).
    pub memory_limit_bytes: usize,
    /// Idle TTL before the persistent VM is automatically wiped (default: 10 minutes).
    pub idle_ttl: Duration,
    /// Sandbox hardening parameters (CPU slices, ref validation, uncatchable taint/pause aborts).
    pub sandbox: ScriptSandboxConfig,
}

impl Default for ReplConfig {
    fn default() -> Self {
        Self {
            memory_limit_bytes: DEFAULT_REPL_MEMORY_BYTES,
            idle_ttl: Duration::from_secs(DEFAULT_REPL_IDLE_TTL_SECS),
            sandbox: ScriptSandboxConfig::default(),
        }
    }
}

/// Per-turn evaluation options for [`StickyReplSession::eval`] / [`StickyReplManager::eval`].
#[derive(Debug, Clone, Default)]
pub struct ReplEvalOptions {
    pub code: Option<String>,
    pub reset: bool,
    pub status_only: bool,
    pub timeout_s: Option<f64>,
    pub session_key: Option<String>,
}

/// Telemetry snapshot of a persistent sticky QuickJS REPL session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplStatus {
    pub persistent: bool,
    pub session_id: String,
    pub vm_alive: bool,
    pub turns: u64,
    pub memory_limit_bytes: usize,
    pub idle_ttl_secs: u64,
    pub idle_ms: u64,
    pub bound_control_epoch: u64,
    pub bound_taint_epoch: u64,
    pub bound_yield_count: u64,
    pub wipe_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_wipe_reason: Option<String>,
}

/// Evaluation result returned by [`StickyReplSession::eval`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplEvalResult {
    pub ok: bool,
    pub value: Value,
    pub logs: Vec<String>,
    pub elapsed_ms: u64,
    pub wiped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wipe_reason: Option<String>,
    pub repl: ReplStatus,
}

#[cfg(feature = "scripting")]
const QUICKJS_THREAD_STACK_BYTES: usize = 8 * 1024 * 1024;

#[cfg(feature = "scripting")]
struct CancelOnDrop {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

#[cfg(feature = "scripting")]
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
        self.notify.notify_waiters();
    }
}

/// Collect observed element refs (`ref`, `id`, `@eN`) from an `observe`/`read`/`find` JSON payload.
fn collect_observed_refs(val: &Value, registry: &mut HashSet<String>) {
    match val {
        Value::Object(map) => {
            for key in ["ref", "element_ref", "id"] {
                if let Some(s) = map.get(key).and_then(Value::as_str) {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        registry.insert(trimmed.to_string());
                        if let Some(stripped) = trimmed.strip_prefix('@') {
                            registry.insert(stripped.to_string());
                        } else if trimmed.starts_with('e')
                            && trimmed[1..].chars().all(|c| c.is_ascii_digit())
                        {
                            registry.insert(format!("@{trimmed}"));
                        }
                    }
                }
            }
            for child in map.values() {
                if matches!(child, Value::Array(_) | Value::Object(_)) {
                    collect_observed_refs(child, registry);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_observed_refs(item, registry);
            }
        }
        _ => {}
    }
}

#[cfg(feature = "scripting")]
pub async fn run_script(
    client: Arc<PhoneClient>,
    code: String,
    opts: ScriptRunOptions,
) -> CoreResult<ScriptRunResult> {
    run_script_with_config(client, code, opts, ScriptSandboxConfig::default()).await
}

#[cfg(feature = "scripting")]
pub async fn run_script_with_config(
    client: Arc<PhoneClient>,
    code: String,
    opts: ScriptRunOptions,
    sandbox: ScriptSandboxConfig,
) -> CoreResult<ScriptRunResult> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let handle = tokio::runtime::Handle::current();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancel_notify = Arc::new(tokio::sync::Notify::new());
    let _cancel_guard = CancelOnDrop {
        cancelled: Arc::clone(&cancelled),
        notify: Arc::clone(&cancel_notify),
    };
    let cancelled_bg = Arc::clone(&cancelled);
    let cancel_notify_bg = Arc::clone(&cancel_notify);
    // Capture task-local `--require-passkey` propagation BEFORE crossing onto the dedicated
    // QuickJS OS thread so `handle.block_on(...)` preserves strict passkey policy (`B2`/`M2`).
    let force_require_passkey =
        crate::approval::task_force_require_passkey() || client.always_require_passkey();
    let parent_traj_ctx = crate::trajectory::current_call_context();

    std::thread::Builder::new()
        .name("quickjs-script".to_string())
        .stack_size(QUICKJS_THREAD_STACK_BYTES)
        .spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_script_blocking(
                    client,
                    &code,
                    opts,
                    sandbox,
                    handle,
                    cancelled_bg,
                    cancel_notify_bg,
                    force_require_passkey,
                    parent_traj_ctx,
                )
            }))
            .unwrap_or_else(|_| Err(CoreError::coded("SCRIPT_PANIC", "script thread panicked")));
            let _ = tx.send(res);
        })
        .map_err(|e| {
            cancelled.store(true, Ordering::Release);
            CoreError::coded("SCRIPT_INIT", format!("failed to spawn script thread: {e}"))
        })?;
    rx.await
        .map_err(|e| CoreError::coded("SCRIPT_PANIC", format!("script task failed: {e}")))?
}

#[cfg(feature = "scripting")]
fn run_host_future<F>(
    handle: &tokio::runtime::Handle,
    cancelled: &std::sync::atomic::AtomicBool,
    cancel_notify: &tokio::sync::Notify,
    deadline: Instant,
    force_require_passkey: bool,
    parent_traj_ctx: crate::trajectory::TrajectoryCallContext,
    fut: F,
) -> CoreResult<Value>
where
    F: std::future::Future<Output = CoreResult<Value>>,
{
    use std::sync::atomic::Ordering;

    if cancelled.load(Ordering::Acquire) {
        return Err(CoreError::coded("SCRIPT_CANCELLED", "script was cancelled"));
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(CoreError::coded("SCRIPT_TIMEOUT", "script timed out"));
    }
    let run_inner = async {
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if cancelled.load(Ordering::Acquire) {
            return Err(CoreError::coded("SCRIPT_CANCELLED", "script was cancelled"));
        }
        tokio::select! {
            biased;
            _ = &mut notified => Err(CoreError::coded("SCRIPT_CANCELLED", "script was cancelled")),
            res = tokio::time::timeout(remaining, Box::pin(fut)) => match res {
                Ok(inner) => inner,
                Err(_) => Err(CoreError::coded("SCRIPT_TIMEOUT", "script timed out")),
            },
        }
    };
    let scoped = crate::trajectory::TRAJECTORY_CALL_CONTEXT.scope(parent_traj_ctx, run_inner);
    if force_require_passkey {
        handle.block_on(crate::approval::FORCE_REQUIRE_PASSKEY.scope(true, scoped))
    } else {
        handle.block_on(scoped)
    }
}

#[cfg(feature = "scripting")]
#[allow(clippy::too_many_arguments)]
fn run_script_blocking(
    client: Arc<PhoneClient>,
    code: &str,
    opts: ScriptRunOptions,
    sandbox: ScriptSandboxConfig,
    handle: tokio::runtime::Handle,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    cancel_notify: Arc<tokio::sync::Notify>,
    force_require_passkey: bool,
    parent_traj_ctx: crate::trajectory::TrajectoryCallContext,
) -> CoreResult<ScriptRunResult> {
    use rquickjs::{Context, Function, Object, Runtime};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    let started = Instant::now();
    let timeout_secs = opts
        .timeout_s
        .filter(|v| v.is_finite())
        .unwrap_or(30.0)
        .clamp(0.1, 300.0);
    let timeout = Duration::from_secs_f64(timeout_secs);
    let mem_bytes = opts.memory_mb.unwrap_or(64).clamp(4, 512) * 1024 * 1024;
    let slice_duration = Duration::from_millis(sandbox.cpu_slice_ms.max(1));

    let rt = Runtime::new().map_err(|e| {
        CoreError::coded("SCRIPT_INIT", format!("QuickJS runtime init failed: {e}"))
    })?;
    rt.set_memory_limit(mem_bytes);
    rt.set_max_stack_size(QUICKJS_MAX_STACK_BYTES);
    let deadline = Instant::now() + timeout;

    // Uncatchable taint/pause abort flag + reason
    let taint_aborted = Arc::new(AtomicBool::new(false));
    let taint_abort_reason: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cpu_budget_exceeded = Arc::new(AtomicBool::new(false));
    let slice_started = Arc::new(Mutex::new(Instant::now()));
    let accumulated_cpu = Arc::new(Mutex::new(Duration::ZERO));

    let cancelled_irq = Arc::clone(&cancelled);
    let client_irq = Arc::clone(&client);
    let taint_aborted_irq = Arc::clone(&taint_aborted);
    let taint_reason_irq = Arc::clone(&taint_abort_reason);
    let cpu_exceeded_irq = Arc::clone(&cpu_budget_exceeded);
    let slice_started_irq = Arc::clone(&slice_started);
    let acc_cpu_irq = Arc::clone(&accumulated_cpu);
    let abort_on_taint = sandbox.abort_on_taint;
    let abort_on_pause = sandbox.abort_on_pause;
    let max_cpu_ms = sandbox.max_cpu_ms;

    // Returning `true` from QuickJS interrupt handler raises an uncatchable `Interrupted`
    // termination that cannot be swallowed by `try { ... } catch (e) {}`.
    rt.set_interrupt_handler(Some(Box::new(move || {
        if taint_aborted_irq.load(Ordering::Acquire) {
            return true;
        }
        if abort_on_taint && client_irq.is_tainted() {
            *taint_reason_irq.lock().unwrap_or_else(|e| e.into_inner()) =
                Some("session is tainted (ActionEffect::Unknown)".to_string());
            taint_aborted_irq.store(true, Ordering::Release);
            return true;
        }
        if abort_on_pause {
            let (paused, reason) = client_irq.policy().is_paused();
            if paused {
                let msg = reason
                    .map(|r| format!("session paused for human takeover ({r})"))
                    .unwrap_or_else(|| "session paused for human takeover".to_string());
                *taint_reason_irq.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
                taint_aborted_irq.store(true, Ordering::Release);
                return true;
            }
        }
        if cancelled_irq.load(Ordering::Acquire) || Instant::now() > deadline {
            return true;
        }
        // Configurable CPU time-slice check (default 60ms)
        let now = Instant::now();
        let mut slice_start = slice_started_irq.lock().unwrap_or_else(|e| e.into_inner());
        let slice_elapsed = now.saturating_duration_since(*slice_start);
        if slice_elapsed >= slice_duration {
            let mut total_cpu = acc_cpu_irq.lock().unwrap_or_else(|e| e.into_inner());
            *total_cpu += slice_elapsed;
            *slice_start = now;
            if let Some(budget_ms) = max_cpu_ms {
                if total_cpu.as_millis() as u64 >= budget_ms {
                    cpu_exceeded_irq.store(true, Ordering::Release);
                    return true;
                }
            }
            drop(total_cpu);
            drop(slice_start);
            std::thread::yield_now();
        }
        false
    })));

    let ctx = Context::full(&rt).map_err(|e| {
        CoreError::coded("SCRIPT_INIT", format!("QuickJS context init failed: {e}"))
    })?;

    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_refs: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    let mutated_since_read = Arc::new(AtomicBool::new(false));
    let session_key = opts.session_key.clone();

    let eval_result: CoreResult<Value> = ctx.with(|ctx| {
        let globals = ctx.globals();

        // Expose `args` global via JSON.parse
        let args_json = serde_json::to_string(&Value::Object(opts.args))
            .unwrap_or_else(|_| "{}".to_string());
        let args_val: rquickjs::Value<'_> = ctx
            .json_parse(args_json.as_bytes())
            .map_err(|e| CoreError::coded("SCRIPT_ARGS", e.to_string()))?;
        globals
            .set("args", args_val)
            .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

        // Bridge function `__host_call(method, jsonArgs) -> jsonResult`
        let client_cb = Arc::clone(&client);
        let logs_cb = Arc::clone(&logs);
        let refs_cb = Arc::clone(&observed_refs);
        let mutated_cb = Arc::clone(&mutated_since_read);
        let handle_cb = handle.clone();
        let sk_cb = session_key.clone();
        let cancelled_cb = Arc::clone(&cancelled);
        let cancel_notify_cb = Arc::clone(&cancel_notify);
        let taint_aborted_cb = Arc::clone(&taint_aborted);
        let taint_reason_cb = Arc::clone(&taint_abort_reason);
        let slice_started_cb = Arc::clone(&slice_started);
        let validate_refs = sandbox.validate_refs;

        let host_call = Function::new(ctx.clone(), move |method: String, raw_json: String| -> String {
            if taint_aborted_cb.load(Ordering::Acquire) {
                return serde_json::json!({ "__taint_abort": true, "__err": "script aborted due to taint/pause" }).to_string();
            }
            if abort_on_taint && client_cb.is_tainted() {
                *taint_reason_cb.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some("session is tainted (ActionEffect::Unknown)".to_string());
                taint_aborted_cb.store(true, Ordering::Release);
                return serde_json::json!({ "__taint_abort": true, "__err": "session is tainted" }).to_string();
            }
            if abort_on_pause {
                let (paused, reason) = client_cb.policy().is_paused();
                if paused {
                    let msg = reason
                        .map(|r| format!("session paused for human takeover ({r})"))
                        .unwrap_or_else(|| "session paused for human takeover".to_string());
                    *taint_reason_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg.clone());
                    taint_aborted_cb.store(true, Ordering::Release);
                    return serde_json::json!({ "__taint_abort": true, "__err": msg }).to_string();
                }
            }
            if cancelled_cb.load(Ordering::Acquire) {
                return serde_json::json!({ "__err": "script was cancelled" }).to_string();
            }
            if Instant::now() > deadline {
                return serde_json::json!({ "__err": "script timed out" }).to_string();
            }
            let parsed: Value = serde_json::from_str(&raw_json).unwrap_or(Value::Null);
            let res: CoreResult<Value> = match method.as_str() {
                "help" => {
                    let topic = parsed.as_str().or_else(|| parsed.get("topic").and_then(Value::as_str));
                    Ok(Value::String(quickjs_api_help(topic)))
                }
                "app_guide" => {
                    let app = parsed
                        .as_str()
                        .or_else(|| parsed.get("app").and_then(Value::as_str))
                        .or_else(|| parsed.get("bundle_id").and_then(Value::as_str))
                        .unwrap_or("");
                    let force = parsed
                        .get("force")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let lookup = client_cb.app_guide(sk_cb.as_deref(), app, force);
                    serde_json::to_value(lookup).map_err(CoreError::from)
                }
                "taint_status" => serde_json::to_value(client_cb.session_taint().snapshot())
                    .map_err(CoreError::from),
                "yield_status" => serde_json::to_value(client_cb.human_yield().snapshot())
                    .map_err(CoreError::from),
                "repl_status" => Ok(serde_json::json!({
                    "persistent": false,
                    "session_id": sk_cb.clone().unwrap_or_else(|| "oneshot".to_string()),
                    "vm_alive": true,
                    "turns": 1,
                    "memory_limit_bytes": mem_bytes,
                    "idle_ttl_secs": 0,
                    "idle_ms": 0,
                    "bound_control_epoch": client_cb.control_lock_ref().control_epoch().unwrap_or(0),
                    "bound_taint_epoch": client_cb.session_taint().epoch(),
                    "bound_yield_count": client_cb.human_yield().yield_count(),
                    "wipe_count": 0,
                })),
                "repl_reset" => Ok(serde_json::json!({
                    "ok": true,
                    "reset_scheduled": false,
                    "persistent": false,
                })),
                "log" => {
                    let msg = parsed
                        .as_str()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| parsed.to_string());
                    logs_cb.lock().unwrap_or_else(|e| e.into_inner()).push(msg);
                    Ok(Value::Null)
                }
                "sleep" => {
                    let ms = parsed.as_u64().unwrap_or(100).min(30_000);
                    run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        async move {
                            tokio::time::sleep(Duration::from_millis(ms)).await;
                            Ok(Value::Bool(true))
                        },
                    )
                }
                "status" => run_host_future(
                    &handle_cb,
                    &cancelled_cb,
                    &cancel_notify_cb,
                    deadline,
                    force_require_passkey,
                    parent_traj_ctx,
                    client_cb.status(),
                ),
                "observe" => {
                    let mut o: ObserveOptions = serde_json::from_value(parsed).unwrap_or_default();
                    o.include_image = false;
                    o.session_key = sk_cb.clone();
                    let out = run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        async {
                            let obs = Box::pin(client_cb.observe(&o)).await?;
                            Ok(serde_json::to_value(obs)?)
                        },
                    );
                    if let Ok(ref val) = out {
                        mutated_cb.store(false, Ordering::Release);
                        collect_observed_refs(
                            val,
                            &mut refs_cb.lock().unwrap_or_else(|e| e.into_inner()),
                        );
                    }
                    out
                }
                "read" => {
                    let mut read_opts: ReadOptions =
                        serde_json::from_value(parsed).unwrap_or_default();
                    // Honor caller-supplied `max_age_ms`. When omitted, force a fresh read
                    // (`Some(0)`) after any mutation in this script session so post-tap reads
                    // never return stale cached AX trees (`R17 P1-3`).
                    if read_opts.max_age_ms.is_none() {
                        read_opts.max_age_ms = if mutated_cb.load(Ordering::Acquire) {
                            Some(0)
                        } else {
                            Some(1500)
                        };
                    }
                    let out = run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        client_cb.read_with_options(&read_opts),
                    );
                    if let Ok(ref val) = out {
                        mutated_cb.store(false, Ordering::Release);
                        collect_observed_refs(
                            val,
                            &mut refs_cb.lock().unwrap_or_else(|e| e.into_inner()),
                        );
                    }
                    out
                }
                "find" => {
                    let sel = parsed.get("selector").unwrap_or(&parsed);
                    let out = run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        client_cb.find(sel, false, None),
                    );
                    if let Ok(ref val) = out {
                        collect_observed_refs(
                            val,
                            &mut refs_cb.lock().unwrap_or_else(|e| e.into_inner()),
                        );
                    }
                    out
                }
                "is_valid_ref" => {
                    let r = parsed.as_str().unwrap_or("").trim();
                    let valid = refs_cb
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains(r);
                    Ok(Value::Bool(valid))
                }
                "wait" => {
                    let wait_opts: WaitOptions = serde_json::from_value(parsed).unwrap_or_default();
                    run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        client_cb.wait(&wait_opts),
                    )
                }
                "apps" => {
                    let query = parsed.get("query").and_then(Value::as_str).map(str::to_string);
                    let include_hidden = parsed
                        .get("include_hidden")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let include_internal = parsed
                        .get("include_internal")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        async {
                            let list = client_cb
                                .apps(query.as_deref(), include_hidden, include_internal)
                                .await?;
                            Ok(serde_json::json!({
                                "ok": true,
                                "count": list.len(),
                                "apps": list,
                            }))
                        },
                    )
                }
                "clipboard_get" => run_host_future(
                    &handle_cb,
                    &cancelled_cb,
                    &cancel_notify_cb,
                    deadline,
                    force_require_passkey,
                    parent_traj_ctx,
                    client_cb.clipboard_get(),
                ),
                "alert_status" => run_host_future(
                    &handle_cb,
                    &cancelled_cb,
                    &cancel_notify_cb,
                    deadline,
                    force_require_passkey,
                    parent_traj_ctx,
                    client_cb.alert_status(),
                ),
                "live_activities" => run_host_future(
                    &handle_cb,
                    &cancelled_cb,
                    &cancel_notify_cb,
                    deadline,
                    force_require_passkey,
                    parent_traj_ctx,
                    client_cb.live_activities(),
                ),
                "act" => {
                    let mut act: PhoneAction = match serde_json::from_value(parsed) {
                        Ok(a) => a,
                        Err(e) => return serde_json::json!({ "__err": e.to_string() }).to_string(),
                    };
                    if validate_refs {
                        if let Some(ref el_ref) = act.element_ref {
                            let trimmed = el_ref.trim();
                            if !trimmed.is_empty()
                                && !refs_cb
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .contains(trimmed)
                            {
                                return serde_json::json!({
                                    "__err": format!(
                                        "INVALID_ELEMENT_REF: ref {trimmed:?} was not minted by observe()/read()/find() in this script session."
                                    )
                                })
                                .to_string();
                            }
                        }
                    }
                    let is_mutating_act = act
                        .action
                        .as_deref()
                        .or(act.kind.as_deref())
                        .map(crate::policy::normalize_action_name)
                        .is_none_or(|name| !crate::policy::READ_ONLY_ACTIONS.contains(&name));
                    act.session_key = sk_cb.clone();
                    let out = run_host_future(
                        &handle_cb,
                        &cancelled_cb,
                        &cancel_notify_cb,
                        deadline,
                        force_require_passkey,
                        parent_traj_ctx,
                        client_cb.act(&act),
                    );
                    if out.is_ok() && is_mutating_act {
                        mutated_cb.store(true, Ordering::Release);
                    }
                    if abort_on_taint && client_cb.is_tainted() {
                        let reason =
                            "action left session tainted (ActionEffect::Unknown)".to_string();
                        *taint_reason_cb.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(reason.clone());
                        taint_aborted_cb.store(true, Ordering::Release);
                        *slice_started_cb
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Instant::now();
                        return serde_json::json!({
                            "__taint_abort": true,
                            "__err": reason,
                        })
                        .to_string();
                    }
                    out
                }
                other => Err(CoreError::coded(
                    "UNKNOWN_HOST_CALL",
                    format!("unknown host call {other}"),
                )),
            };
            // Reset JS CPU slice timer after returning from host async work
            *slice_started_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Instant::now();
            if abort_on_taint && client_cb.is_tainted() {
                *taint_reason_cb.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some("session is tainted (ActionEffect::Unknown)".to_string());
                taint_aborted_cb.store(true, Ordering::Release);
            } else if abort_on_pause {
                let (paused, reason) = client_cb.policy().is_paused();
                if paused {
                    let msg = reason
                        .map(|r| format!("session paused for human takeover ({r})"))
                        .unwrap_or_else(|| "session paused for human takeover".to_string());
                    *taint_reason_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
                    taint_aborted_cb.store(true, Ordering::Release);
                }
            }
            if taint_aborted_cb.load(Ordering::Acquire) {
                let reason = taint_reason_cb
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .unwrap_or_else(|| "script aborted due to taint/pause".to_string());
                return serde_json::json!({
                    "__taint_abort": true,
                    "__err": reason,
                })
                .to_string();
            }
            match res {
                Ok(val) => serde_json::json!({ "__ok": val }).to_string(),
                Err(err) => serde_json::json!({ "__err": err.to_string() }).to_string(),
            }
        })
        .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

        globals
            .set("__host_call", host_call)
            .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

        // Install ergonomic, platform-neutral `phone` Code Mode SDK shim with WeakSet handle
        // registry inside an IIFE closure so `__host_call` is never exposed on `globalThis`.
        let shim = r#"
        (() => {
            const __hostCall = globalThis.__host_call;
            delete globalThis.__host_call;
            const __jsonParse = JSON.parse;
            const __jsonStringify = JSON.stringify;
            const __hasOwn = Object.prototype.hasOwnProperty;
            const __validHandles = new WeakSet();
            function __mintHandles(obj) {
                if (!obj || typeof obj !== "object") return obj;
                if (Array.isArray(obj)) {
                    for (let i = 0; i < obj.length; i++) __mintHandles(obj[i]);
                    return obj;
                }
                if (typeof obj.ref === "string" || typeof obj.id === "string") {
                    __validHandles.add(obj);
                }
                if (Array.isArray(obj.elements)) __mintHandles(obj.elements);
                if (Array.isArray(obj.matches)) __mintHandles(obj.matches);
                if (Array.isArray(obj.refs)) __mintHandles(obj.refs);
                return obj;
            }
            function __unwrap(raw) {
                const parsed = __jsonParse(raw);
                if (parsed && parsed.__taint_abort) {
                    // Spin until QuickJS interrupt handler fires an uncatchable termination
                    // (cannot be caught by user `try { ... } catch (e) {}`).
                    while (true) {}
                }
                if (__hasOwn.call(parsed, "__err")) {
                    throw new Error(parsed.__err);
                }
                return parsed.__ok;
            }
            globalThis.phone = {
                status() { return __unwrap(__hostCall("status", "{}")); },
                help(topic) { return __unwrap(__hostCall("help", __jsonStringify(topic ?? null))); },
                observe(opts) { return __mintHandles(__unwrap(__hostCall("observe", __jsonStringify(opts || {})))); },
                read(opts) { return __mintHandles(__unwrap(__hostCall("read", __jsonStringify(opts || {})))); },
                readTree(opts) {
                    const o = Object.assign({}, opts || {});
                    if (!o.format) o.format = o.diff ? "diff" : "tree";
                    return this.read(o);
                },
                find(selector) { return __mintHandles(__unwrap(__hostCall("find", __jsonStringify({ selector })))); },
                isValidHandle(el) { return !!(el && typeof el === "object" && __validHandles.has(el)); },
                isValidRef(refStr) { return __unwrap(__hostCall("is_valid_ref", __jsonStringify(String(refStr || "")))); },
                act(req) { return __unwrap(__hostCall("act", __jsonStringify(req || {}))); },
                tap(target) {
                    if (target && typeof target === "object" && __validHandles.has(target)) {
                        if (typeof target.ref === "string" && target.ref.trim() !== "") {
                            return this.act({ action: "tap", ref: target.ref });
                        }
                        if (typeof target.id === "string" && target.id.trim() !== "") {
                            return this.act({ action: "tap", selector: { id: target.id } });
                        }
                    }
                    const req = typeof target === "string" ? { action: "tap", selector: target } : Object.assign({ action: "tap" }, target || {});
                    return this.act(req);
                },
                doubleTap(target, opts) {
                    const base = typeof target === "string" ? { selector: target } : (target || {});
                    return this.act(Object.assign({ action: "double_tap" }, base, opts || {}));
                },
                longPress(target, opts) {
                    const base = typeof target === "string" ? { selector: target } : (target || {});
                    return this.act(Object.assign({ action: "long_press" }, base, opts || {}));
                },
                fill(target, text, opts) {
                    let base;
                    if (target && typeof target === "object" && __validHandles.has(target)) {
                        base = typeof target.ref === "string" && target.ref.trim() !== ""
                            ? { ref: target.ref }
                            : { selector: { id: target.id } };
                    } else if (typeof target === "string") {
                        base = { selector: target };
                    } else {
                        base = Object.assign({}, target || {});
                    }
                    return this.act(Object.assign({ action: "fill", text: String(text ?? "") }, base, opts || {}));
                },
                type(text, opts) { return this.act(Object.assign({ action: "type_text", text }, opts || {})); },
                swipe(direction, opts) { return this.act(Object.assign({ action: "swipe", direction }, opts || {})); },
                scroll(direction, opts) { return this.act(Object.assign({ action: "scroll", direction }, opts || {})); },
                scrollUntil(until, opts) {
                    const cond = typeof until === "string" ? { label: until } : (until || {});
                    return this.act(Object.assign({ action: "scroll_until", until: cond }, opts || {}));
                },
                pinch(opts) { return this.act(Object.assign({ action: "pinch" }, opts || {})); },
                stroke(points, opts) { return this.act(Object.assign({ action: "stroke", points }, opts || {})); },
                strokes(strokes, opts) { return this.act(Object.assign({ action: "strokes", strokes }, opts || {})); },
                svgPath(svg_path, opts) { return this.act(Object.assign({ action: "svg_path", svg_path }, opts || {})); },
                key(key, count) {
                    if (count && typeof count === "object") {
                        return this.act(Object.assign({ action: "press_key", key }, count));
                    }
                    return this.act({ action: "press_key", key, count: count || 1 });
                },
                button(button) { return this.act({ action: "press_button", button }); },
                home(opts) { return this.act(Object.assign({ action: "home" }, opts || {})); },
                launch(bundle_id, opts) { return this.act(Object.assign({ action: "launch_app", bundle_id }, opts || {})); },
                open(app, opts) { return this.launch(app, opts); },
                terminate(bundle_id, opts) { return this.act(Object.assign({ action: "terminate_app", bundle_id }, opts || {})); },
                openUrl(uri, opts) { return this.act(Object.assign({ action: "open_url", uri }, opts || {})); },
                apps(opts) {
                    const payload = typeof opts === "string" ? { query: opts } : (opts || {});
                    return __unwrap(__hostCall("apps", __jsonStringify(payload)));
                },
                wait(opts) {
                    const payload = typeof opts === "string" ? { text: opts } : (opts || {});
                    return __unwrap(__hostCall("wait", __jsonStringify(payload)));
                },
                clipboardGet() { return __unwrap(__hostCall("clipboard_get", "{}")); },
                clipboardSet(textOrOpts, opts) {
                    const req = typeof textOrOpts === "string"
                        ? Object.assign({ action: "clipboard_set", text: textOrOpts }, opts || {})
                        : Object.assign({ action: "clipboard_set" }, textOrOpts || {});
                    return this.act(req);
                },
                alertStatus() { return __unwrap(__hostCall("alert_status", "{}")); },
                handleAlert(opts) {
                    const req = typeof opts === "string"
                        ? { action: "handle_alert", prefer: opts }
                        : Object.assign({ action: "handle_alert" }, opts || {});
                    return this.act(req);
                },
                axAction(target, ax_action, opts) {
                    let base;
                    if (target && typeof target === "object" && __validHandles.has(target)) {
                        base = typeof target.ref === "string" && target.ref.trim() !== ""
                            ? { ref: target.ref }
                            : { selector: { id: target.id } };
                    } else if (typeof target === "string") {
                        base = { selector: target };
                    } else {
                        base = Object.assign({}, target || {});
                    }
                    return this.act(Object.assign({ action: "ax_action", ax_action: ax_action || "activate" }, base, opts || {}));
                },
                liveActivities() { return __unwrap(__hostCall("live_activities", "{}")); },
                appGuide(app, opts) {
                    const payload = typeof app === "string"
                        ? Object.assign({ app }, opts || {})
                        : Object.assign({}, app || {}, opts || {});
                    return __unwrap(__hostCall("app_guide", __jsonStringify(payload)));
                },
                replStatus() { return __unwrap(__hostCall("repl_status", "{}")); },
                replReset(reason) { return __unwrap(__hostCall("repl_reset", __jsonStringify({ reason: reason || null }))); },
                taintStatus() { return __unwrap(__hostCall("taint_status", "{}")); },
                yieldStatus() { return __unwrap(__hostCall("yield_status", "{}")); },
                sleep(ms) { return __unwrap(__hostCall("sleep", __jsonStringify(ms || 100))); },
                log(...parts) { return __unwrap(__hostCall("log", __jsonStringify(parts.map(String).join(" ")))); },
            };
            globalThis.console = { log: (...a) => phone.log(...a) };
        })();
        "#;
        let _: rquickjs::Value<'_> = ctx.eval(shim).map_err(|e| {
            if taint_aborted.load(Ordering::Acquire) {
                let reason = taint_abort_reason
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .unwrap_or_else(|| "session tainted or paused".to_string());
                return CoreError::coded(
                    "SCRIPT_TAINT_ABORT",
                    format!("Uncatchable script termination: {reason}"),
                );
            }
            CoreError::coded("SCRIPT_SHIM", format!("QuickJS shim error: {e}"))
        })?;

        // Evaluate user script and serialize return value via JSON.stringify
        let val: rquickjs::Value<'_> = ctx.eval(code).map_err(|e| {
            if taint_aborted.load(Ordering::Acquire) {
                let reason = taint_abort_reason
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .unwrap_or_else(|| "session tainted or paused".to_string());
                return CoreError::coded(
                    "SCRIPT_TAINT_ABORT",
                    format!("Uncatchable script termination: {reason}"),
                );
            }
            if cancelled.load(Ordering::Acquire) {
                return CoreError::coded(
                    "SCRIPT_CANCELLED",
                    "Script execution was cancelled.",
                );
            }
            if Instant::now() > deadline {
                return CoreError::coded(
                    "SCRIPT_TIMEOUT",
                    "Script exceeded wall-clock timeout.",
                );
            }
            if cpu_budget_exceeded.load(Ordering::Acquire) {
                return CoreError::coded(
                    "SCRIPT_CPU_LIMIT",
                    "Script exceeded configured CPU time budget.",
                );
            }
            let detail = ctx
                .catch()
                .as_exception()
                .and_then(|ex| ex.message())
                .unwrap_or_else(|| e.to_string());
            CoreError::coded("SCRIPT_ERROR", detail)
        })?;

        if taint_aborted.load(Ordering::Acquire) {
            let reason = taint_abort_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "session tainted or paused".to_string());
            return Err(CoreError::coded(
                "SCRIPT_TAINT_ABORT",
                format!("Uncatchable script termination: {reason}"),
            ));
        }

        // Reject accidental `async` / Promise / thenable scripts (`W2-6`) instead of silently
        // serializing `{}` with `ok: true` while pending microtasks never ran.
        let is_thenable = val.is_promise()
            || val
                .as_object()
                .and_then(|obj| obj.get::<_, rquickjs::Value<'_>>("then").ok())
                .is_some_and(|t| t.is_function());
        if is_thenable {
            return Err(CoreError::with_hint(
                "SCRIPT_ASYNC_UNSUPPORTED",
                "QuickJS Code Mode scripts are synchronous; returning a Promise/thenable or leaving pending async microtasks is not supported.",
                "Remove `async`/`await` and Promise callbacks — all `phone.*` APIs execute synchronously and return plain values directly.",
            ));
        }

        let _ = Object::new(ctx.clone());
        let json_str = ctx
            .json_stringify(val)
            .map_err(|e| CoreError::coded("SCRIPT_RESULT", e.to_string()))?
            .and_then(|s| s.to_string().ok())
            .unwrap_or_else(|| "null".to_string());
        let out_val: Value = serde_json::from_str(&json_str).unwrap_or(Value::Null);
        Ok(out_val)
    });

    let value = eval_result?;
    if rt.is_job_pending() {
        return Err(CoreError::with_hint(
            "SCRIPT_ASYNC_UNSUPPORTED",
            "QuickJS Code Mode scripts are synchronous; pending async microtasks were left unexecuted.",
            "Remove `async`/`await` and Promise callbacks — all `phone.*` APIs execute synchronously.",
        ));
    }
    let collected_logs = logs.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Ok(ScriptRunResult {
        ok: true,
        value,
        logs: collected_logs,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

#[cfg(feature = "scripting")]
mod sticky_repl {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    struct PersistentVm {
        ctx: rquickjs::Context,
        rt: rquickjs::Runtime,
    }

    struct ActiveTurnState {
        deadline: Instant,
        cancelled: Arc<AtomicBool>,
        cancel_notify: Arc<tokio::sync::Notify>,
        force_require_passkey: bool,
        parent_traj_ctx: crate::trajectory::TrajectoryCallContext,
        logs: Vec<String>,
        taint_aborted: bool,
        taint_abort_reason: Option<String>,
        cpu_budget_exceeded: bool,
        slice_started: Instant,
        accumulated_cpu: Duration,
        reset_requested: Option<String>,
    }

    impl ActiveTurnState {
        fn idle() -> Self {
            Self {
                deadline: Instant::now() + Duration::from_secs(3600),
                cancelled: Arc::new(AtomicBool::new(false)),
                cancel_notify: Arc::new(tokio::sync::Notify::new()),
                force_require_passkey: false,
                parent_traj_ctx: crate::trajectory::TrajectoryCallContext::default(),
                logs: Vec::new(),
                taint_aborted: false,
                taint_abort_reason: None,
                cpu_budget_exceeded: false,
                slice_started: Instant::now(),
                accumulated_cpu: Duration::ZERO,
                reset_requested: None,
            }
        }
    }

    struct EvalRequest {
        client: Arc<PhoneClient>,
        opts: ReplEvalOptions,
        handle: tokio::runtime::Handle,
        cancelled: Arc<AtomicBool>,
        cancel_notify: Arc<tokio::sync::Notify>,
        force_require_passkey: bool,
        parent_traj_ctx: crate::trajectory::TrajectoryCallContext,
        reply: tokio::sync::oneshot::Sender<CoreResult<ReplEvalResult>>,
    }

    enum WorkerCmd {
        Eval(Box<EvalRequest>),
        Wipe(String),
        Status(tokio::sync::oneshot::Sender<ReplStatus>),
        Shutdown,
    }

    /// Persistent sticky QuickJS REPL session keeping JS bindings across turns inside a
    /// dedicated OS thread with a strict 16 MiB memory cap, 10-minute idle TTL, and
    /// fail-closed automatic VM wipe on taint escalation, human pause/stop, control-lock
    /// revocation, cooperative human auto-yield, or explicit reset.
    pub struct StickyReplSession {
        session_id: String,
        config: ReplConfig,
        tx: Mutex<Option<mpsc::Sender<WorkerCmd>>>,
        pending_wipe: Arc<Mutex<Option<String>>>,
        last_status: Arc<Mutex<ReplStatus>>,
    }

    impl StickyReplSession {
        pub fn new(session_id: impl Into<String>, config: ReplConfig) -> Self {
            let sid = session_id.into();
            let initial = ReplStatus {
                persistent: true,
                session_id: sid.clone(),
                vm_alive: false,
                turns: 0,
                memory_limit_bytes: config.memory_limit_bytes,
                idle_ttl_secs: config.idle_ttl.as_secs(),
                idle_ms: 0,
                bound_control_epoch: 0,
                bound_taint_epoch: 0,
                bound_yield_count: 0,
                wipe_count: 0,
                last_wipe_reason: None,
            };
            Self {
                session_id: sid,
                config,
                tx: Mutex::new(None),
                pending_wipe: Arc::new(Mutex::new(None)),
                last_status: Arc::new(Mutex::new(initial)),
            }
        }

        /// Request an immediate fail-closed VM wipe (safe to call from synchronous hooks
        /// like `pause()`, `control_lock("release")`, or taint/yield triggers).
        pub fn wipe(&self, reason: impl Into<String>) {
            let reason_str = reason.into();
            *self.pending_wipe.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason_str.clone());
            if let Some(sender) = self.tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                let _ = sender.send(WorkerCmd::Wipe(reason_str));
            }
        }

        pub fn cached_status(&self) -> ReplStatus {
            self.last_status
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }

        pub async fn status(&self) -> ReplStatus {
            let sender = self.tx.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(tx) = sender {
                let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
                if tx.send(WorkerCmd::Status(reply_tx)).is_ok()
                    && let Ok(st) = reply_rx.await
                {
                    return st;
                }
            }
            self.cached_status()
        }

        fn ensure_worker(&self) -> CoreResult<mpsc::Sender<WorkerCmd>> {
            let mut guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref existing) = *guard {
                return Ok(existing.clone());
            }
            let (tx, rx) = mpsc::channel::<WorkerCmd>();
            let session_id = self.session_id.clone();
            let config = self.config.clone();
            let pending_wipe = Arc::clone(&self.pending_wipe);
            let last_status = Arc::clone(&self.last_status);
            std::thread::Builder::new()
                .name(format!(
                    "quickjs-repl-{}",
                    session_id.chars().take(12).collect::<String>()
                ))
                .stack_size(QUICKJS_THREAD_STACK_BYTES)
                .spawn(move || {
                    sticky_repl_worker_loop(session_id, config, pending_wipe, last_status, rx);
                })
                .map_err(|e| {
                    CoreError::coded(
                        "SCRIPT_INIT",
                        format!("failed to spawn sticky REPL thread: {e}"),
                    )
                })?;
            *guard = Some(tx.clone());
            Ok(tx)
        }

        /// Evaluate JavaScript in this sticky REPL session, preserving bindings across turns
        /// unless an automatic safety wipe or explicit reset occurred.
        pub async fn eval(
            &self,
            client: Arc<PhoneClient>,
            opts: ReplEvalOptions,
        ) -> CoreResult<ReplEvalResult> {
            let handle = tokio::runtime::Handle::current();
            let cancelled = Arc::new(AtomicBool::new(false));
            let cancel_notify = Arc::new(tokio::sync::Notify::new());
            let _cancel_guard = CancelOnDrop {
                cancelled: Arc::clone(&cancelled),
                notify: Arc::clone(&cancel_notify),
            };
            let force_require_passkey =
                crate::approval::task_force_require_passkey() || client.always_require_passkey();
            let parent_traj_ctx = crate::trajectory::current_call_context();

            let tx = self.ensure_worker()?;
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            let req = EvalRequest {
                client,
                opts,
                handle,
                cancelled: Arc::clone(&cancelled),
                cancel_notify: Arc::clone(&cancel_notify),
                force_require_passkey,
                parent_traj_ctx,
                reply: reply_tx,
            };
            if tx.send(WorkerCmd::Eval(Box::new(req))).is_err() {
                // Worker exited unexpectedly — clear handle and fail closed.
                *self.tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
                return Err(CoreError::coded(
                    "REPL_WORKER_EXITED",
                    "Sticky REPL worker exited; retry to initialize a clean VM.",
                ));
            }
            reply_rx.await.map_err(|e| {
                CoreError::coded(
                    "REPL_WORKER_FAILED",
                    format!("Sticky REPL reply failed: {e}"),
                )
            })?
        }
    }

    impl Drop for StickyReplSession {
        fn drop(&mut self) {
            if let Some(tx) = self.tx.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = tx.send(WorkerCmd::Shutdown);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_persistent_vm(
        session_id: &str,
        client: Arc<PhoneClient>,
        config: &ReplConfig,
        turn_state: Arc<Mutex<ActiveTurnState>>,
        observed_refs: Arc<Mutex<HashSet<String>>>,
        mutated_since_read: Arc<AtomicBool>,
        last_status: Arc<Mutex<ReplStatus>>,
        handle: tokio::runtime::Handle,
    ) -> CoreResult<PersistentVm> {
        use rquickjs::{Context, Function, Runtime};

        let rt = Runtime::new().map_err(|e| {
            CoreError::coded(
                "SCRIPT_INIT",
                format!("QuickJS REPL runtime init failed: {e}"),
            )
        })?;
        rt.set_memory_limit(config.memory_limit_bytes.max(4 * 1024 * 1024));
        rt.set_max_stack_size(QUICKJS_MAX_STACK_BYTES);

        let slice_duration = Duration::from_millis(config.sandbox.cpu_slice_ms.max(1));
        let abort_on_taint = config.sandbox.abort_on_taint;
        let abort_on_pause = config.sandbox.abort_on_pause;
        let max_cpu_ms = config.sandbox.max_cpu_ms;
        let validate_refs = config.sandbox.validate_refs;

        let ts_irq = Arc::clone(&turn_state);
        let client_irq = Arc::clone(&client);
        rt.set_interrupt_handler(Some(Box::new(move || {
            let mut ts = ts_irq.lock().unwrap_or_else(|e| e.into_inner());
            if ts.taint_aborted {
                return true;
            }
            if abort_on_taint && client_irq.is_tainted() {
                ts.taint_abort_reason =
                    Some("session is tainted (ActionEffect::Unknown)".to_string());
                ts.taint_aborted = true;
                return true;
            }
            if abort_on_pause {
                let (paused, reason) = client_irq.policy().is_paused();
                if paused {
                    let msg = reason
                        .map(|r| format!("session paused for human takeover ({r})"))
                        .unwrap_or_else(|| "session paused for human takeover".to_string());
                    ts.taint_abort_reason = Some(msg);
                    ts.taint_aborted = true;
                    return true;
                }
                if client_irq.control_lock_ref().is_estopped() {
                    ts.taint_abort_reason = Some("device emergency stop active".to_string());
                    ts.taint_aborted = true;
                    return true;
                }
            }
            if ts.cancelled.load(Ordering::Acquire) || Instant::now() > ts.deadline {
                return true;
            }
            let now = Instant::now();
            let slice_elapsed = now.saturating_duration_since(ts.slice_started);
            if slice_elapsed >= slice_duration {
                ts.accumulated_cpu += slice_elapsed;
                ts.slice_started = now;
                if let Some(budget_ms) = max_cpu_ms
                    && ts.accumulated_cpu.as_millis() as u64 >= budget_ms
                {
                    ts.cpu_budget_exceeded = true;
                    return true;
                }
                drop(ts);
                std::thread::yield_now();
            }
            false
        })));

        let ctx = Context::full(&rt).map_err(|e| {
            CoreError::coded(
                "SCRIPT_INIT",
                format!("QuickJS REPL context init failed: {e}"),
            )
        })?;

        let sk_owned = if session_id.trim().is_empty() || session_id == "default" {
            None
        } else {
            Some(session_id.to_string())
        };

        let init_res: CoreResult<()> = ctx.with(|ctx| {
            let globals = ctx.globals();
            let client_cb = Arc::clone(&client);
            let ts_cb = Arc::clone(&turn_state);
            let refs_cb = Arc::clone(&observed_refs);
            let mutated_cb = Arc::clone(&mutated_since_read);
            let status_cb = Arc::clone(&last_status);
            let handle_cb = handle.clone();
            let sk_cb = sk_owned.clone();

            let host_call =
                Function::new(ctx.clone(), move |method: String, raw_json: String| -> String {
                    let (deadline, cancelled, cancel_notify, force_pk, traj_ctx) = {
                        let mut ts = ts_cb.lock().unwrap_or_else(|e| e.into_inner());
                        if ts.taint_aborted {
                            return serde_json::json!({
                                "__taint_abort": true,
                                "__err": ts.taint_abort_reason.clone().unwrap_or_else(|| "REPL aborted due to taint/pause".into()),
                            })
                            .to_string();
                        }
                        if abort_on_taint && client_cb.is_tainted() {
                            let reason = "session is tainted (ActionEffect::Unknown)".to_string();
                            ts.taint_abort_reason = Some(reason.clone());
                            ts.taint_aborted = true;
                            return serde_json::json!({ "__taint_abort": true, "__err": reason }).to_string();
                        }
                        if abort_on_pause {
                            let (paused, reason) = client_cb.policy().is_paused();
                            if paused {
                                let msg = reason
                                    .map(|r| format!("session paused for human takeover ({r})"))
                                    .unwrap_or_else(|| "session paused for human takeover".to_string());
                                ts.taint_abort_reason = Some(msg.clone());
                                ts.taint_aborted = true;
                                return serde_json::json!({ "__taint_abort": true, "__err": msg }).to_string();
                            }
                            if client_cb.control_lock_ref().is_estopped() {
                                let msg = "device emergency stop active".to_string();
                                ts.taint_abort_reason = Some(msg.clone());
                                ts.taint_aborted = true;
                                return serde_json::json!({ "__taint_abort": true, "__err": msg }).to_string();
                            }
                        }
                        if ts.cancelled.load(Ordering::Acquire) {
                            return serde_json::json!({ "__err": "script was cancelled" }).to_string();
                        }
                        if Instant::now() > ts.deadline {
                            return serde_json::json!({ "__err": "script timed out" }).to_string();
                        }
                        (
                            ts.deadline,
                            Arc::clone(&ts.cancelled),
                            Arc::clone(&ts.cancel_notify),
                            ts.force_require_passkey,
                            ts.parent_traj_ctx,
                        )
                    };

                    let parsed: Value = serde_json::from_str(&raw_json).unwrap_or(Value::Null);
                    let res: CoreResult<Value> = match method.as_str() {
                        "help" => {
                            let topic = parsed
                                .as_str()
                                .or_else(|| parsed.get("topic").and_then(Value::as_str));
                            Ok(Value::String(quickjs_api_help(topic)))
                        }
                        "app_guide" => {
                            let app = parsed
                                .as_str()
                                .or_else(|| parsed.get("app").and_then(Value::as_str))
                                .or_else(|| parsed.get("bundle_id").and_then(Value::as_str))
                                .unwrap_or("");
                            let force = parsed
                                .get("force")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let lookup = client_cb.app_guide(sk_cb.as_deref(), app, force);
                            serde_json::to_value(lookup).map_err(CoreError::from)
                        }
                        "taint_status" => serde_json::to_value(client_cb.session_taint().snapshot())
                            .map_err(CoreError::from),
                        "yield_status" => serde_json::to_value(client_cb.human_yield().snapshot())
                            .map_err(CoreError::from),
                        "repl_status" => {
                            let st = status_cb.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            serde_json::to_value(st).map_err(CoreError::from)
                        }
                        "repl_reset" => {
                            let reason = parsed
                                .get("reason")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .unwrap_or("js_repl_reset")
                                .to_string();
                            ts_cb
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .reset_requested = Some(reason.clone());
                            Ok(serde_json::json!({
                                "ok": true,
                                "reset_scheduled": true,
                                "reason": reason,
                            }))
                        }
                        "log" => {
                            let msg = parsed
                                .as_str()
                                .map(ToString::to_string)
                                .unwrap_or_else(|| parsed.to_string());
                            ts_cb
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .logs
                                .push(msg);
                            Ok(Value::Null)
                        }
                        "sleep" => {
                            let ms = parsed.as_u64().unwrap_or(100).min(30_000);
                            run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                async move {
                                    tokio::time::sleep(Duration::from_millis(ms)).await;
                                    Ok(Value::Bool(true))
                                },
                            )
                        }
                        "status" => run_host_future(
                            &handle_cb,
                            &cancelled,
                            &cancel_notify,
                            deadline,
                            force_pk,
                            traj_ctx,
                            client_cb.status(),
                        ),
                        "observe" => {
                            let mut o: ObserveOptions =
                                serde_json::from_value(parsed).unwrap_or_default();
                            o.include_image = false;
                            o.session_key = sk_cb.clone();
                            let out = run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                async {
                                    let obs = Box::pin(client_cb.observe(&o)).await?;
                                    Ok(serde_json::to_value(obs)?)
                                },
                            );
                            if let Ok(ref val) = out {
                                mutated_cb.store(false, Ordering::Release);
                                collect_observed_refs(
                                    val,
                                    &mut refs_cb.lock().unwrap_or_else(|e| e.into_inner()),
                                );
                            }
                            out
                        }
                        "read" => {
                            let mut read_opts: ReadOptions =
                                serde_json::from_value(parsed).unwrap_or_default();
                            if read_opts.max_age_ms.is_none() {
                                read_opts.max_age_ms = if mutated_cb.load(Ordering::Acquire) {
                                    Some(0)
                                } else {
                                    Some(1500)
                                };
                            }
                            let out = run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                client_cb.read_with_options(&read_opts),
                            );
                            if let Ok(ref val) = out {
                                mutated_cb.store(false, Ordering::Release);
                                collect_observed_refs(
                                    val,
                                    &mut refs_cb.lock().unwrap_or_else(|e| e.into_inner()),
                                );
                            }
                            out
                        }
                        "find" => {
                            let sel = parsed.get("selector").unwrap_or(&parsed);
                            let out = run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                client_cb.find(sel, false, None),
                            );
                            if let Ok(ref val) = out {
                                collect_observed_refs(
                                    val,
                                    &mut refs_cb.lock().unwrap_or_else(|e| e.into_inner()),
                                );
                            }
                            out
                        }
                        "is_valid_ref" => {
                            let r = parsed.as_str().unwrap_or("").trim();
                            let valid = refs_cb
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .contains(r);
                            Ok(Value::Bool(valid))
                        }
                        "wait" => {
                            let wait_opts: WaitOptions =
                                serde_json::from_value(parsed).unwrap_or_default();
                            run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                client_cb.wait(&wait_opts),
                            )
                        }
                        "apps" => {
                            let query = parsed
                                .get("query")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let include_hidden = parsed
                                .get("include_hidden")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let include_internal = parsed
                                .get("include_internal")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                async {
                                    let list = client_cb
                                        .apps(query.as_deref(), include_hidden, include_internal)
                                        .await?;
                                    Ok(serde_json::json!({
                                        "ok": true,
                                        "count": list.len(),
                                        "apps": list,
                                    }))
                                },
                            )
                        }
                        "clipboard_get" => run_host_future(
                            &handle_cb,
                            &cancelled,
                            &cancel_notify,
                            deadline,
                            force_pk,
                            traj_ctx,
                            client_cb.clipboard_get(),
                        ),
                        "alert_status" => run_host_future(
                            &handle_cb,
                            &cancelled,
                            &cancel_notify,
                            deadline,
                            force_pk,
                            traj_ctx,
                            client_cb.alert_status(),
                        ),
                        "live_activities" => run_host_future(
                            &handle_cb,
                            &cancelled,
                            &cancel_notify,
                            deadline,
                            force_pk,
                            traj_ctx,
                            client_cb.live_activities(),
                        ),
                        "act" => {
                            let mut act: PhoneAction = match serde_json::from_value(parsed) {
                                Ok(a) => a,
                                Err(e) => {
                                    return serde_json::json!({ "__err": e.to_string() })
                                        .to_string();
                                }
                            };
                            if validate_refs
                                && let Some(ref el_ref) = act.element_ref
                            {
                                let trimmed = el_ref.trim();
                                if !trimmed.is_empty()
                                    && !refs_cb
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .contains(trimmed)
                                {
                                    return serde_json::json!({
                                        "__err": format!(
                                            "INVALID_ELEMENT_REF: ref {trimmed:?} was not minted by observe()/read()/find() in this REPL session."
                                        )
                                    })
                                    .to_string();
                                }
                            }
                            let is_mutating_act = act
                                .action
                                .as_deref()
                                .or(act.kind.as_deref())
                                .map(crate::policy::normalize_action_name)
                                .is_none_or(|name| !crate::policy::READ_ONLY_ACTIONS.contains(&name));
                            act.session_key = sk_cb.clone();
                            let out = run_host_future(
                                &handle_cb,
                                &cancelled,
                                &cancel_notify,
                                deadline,
                                force_pk,
                                traj_ctx,
                                client_cb.act(&act),
                            );
                            if out.is_ok() && is_mutating_act {
                                mutated_cb.store(true, Ordering::Release);
                            }
                            if abort_on_taint && client_cb.is_tainted() {
                                let reason =
                                    "action left session tainted (ActionEffect::Unknown)".to_string();
                                let mut ts = ts_cb.lock().unwrap_or_else(|e| e.into_inner());
                                ts.taint_abort_reason = Some(reason.clone());
                                ts.taint_aborted = true;
                                ts.slice_started = Instant::now();
                                return serde_json::json!({
                                    "__taint_abort": true,
                                    "__err": reason,
                                })
                                .to_string();
                            }
                            out
                        }
                        other => Err(CoreError::coded(
                            "UNKNOWN_HOST_CALL",
                            format!("unknown host call {other}"),
                        )),
                    };

                    {
                        let mut ts = ts_cb.lock().unwrap_or_else(|e| e.into_inner());
                        ts.slice_started = Instant::now();
                        if !ts.taint_aborted {
                            if abort_on_taint && client_cb.is_tainted() {
                                ts.taint_abort_reason = Some(
                                    "session is tainted (ActionEffect::Unknown)".to_string(),
                                );
                                ts.taint_aborted = true;
                            } else if abort_on_pause {
                                let (paused, reason) = client_cb.policy().is_paused();
                                if paused {
                                    let msg = reason
                                        .map(|r| format!("session paused for human takeover ({r})"))
                                        .unwrap_or_else(|| {
                                            "session paused for human takeover".to_string()
                                        });
                                    ts.taint_abort_reason = Some(msg);
                                    ts.taint_aborted = true;
                                } else if client_cb.control_lock_ref().is_estopped() {
                                    ts.taint_abort_reason =
                                        Some("device emergency stop active".to_string());
                                    ts.taint_aborted = true;
                                }
                            }
                        }
                        if ts.taint_aborted {
                            let reason = ts
                                .taint_abort_reason
                                .clone()
                                .unwrap_or_else(|| "REPL aborted due to taint/pause".into());
                            return serde_json::json!({
                                "__taint_abort": true,
                                "__err": reason,
                            })
                            .to_string();
                        }
                    }

                    match res {
                        Ok(val) => serde_json::json!({ "__ok": val }).to_string(),
                        Err(err) => serde_json::json!({ "__err": err.to_string() }).to_string(),
                    }
                })
                .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

            globals
                .set("__host_call", host_call)
                .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

            let shim = r#"
            (() => {
                const __hostCall = globalThis.__host_call;
                delete globalThis.__host_call;
                const __jsonParse = JSON.parse;
                const __jsonStringify = JSON.stringify;
                const __hasOwn = Object.prototype.hasOwnProperty;
                const __validHandles = new WeakSet();
                function __mintHandles(obj) {
                    if (!obj || typeof obj !== "object") return obj;
                    if (Array.isArray(obj)) {
                        for (let i = 0; i < obj.length; i++) __mintHandles(obj[i]);
                        return obj;
                    }
                    if (typeof obj.ref === "string" || typeof obj.id === "string") {
                        __validHandles.add(obj);
                    }
                    if (Array.isArray(obj.elements)) __mintHandles(obj.elements);
                    if (Array.isArray(obj.matches)) __mintHandles(obj.matches);
                    if (Array.isArray(obj.refs)) __mintHandles(obj.refs);
                    return obj;
                }
                function __unwrap(raw) {
                    const parsed = __jsonParse(raw);
                    if (parsed && parsed.__taint_abort) {
                        while (true) {}
                    }
                    if (__hasOwn.call(parsed, "__err")) {
                        throw new Error(parsed.__err);
                    }
                    return parsed.__ok;
                }
                globalThis.phone = {
                    status() { return __unwrap(__hostCall("status", "{}")); },
                    help(topic) { return __unwrap(__hostCall("help", __jsonStringify(topic ?? null))); },
                    appGuide(app, opts) {
                        const payload = typeof app === "string"
                            ? Object.assign({ app }, opts || {})
                            : Object.assign({}, app || {}, opts || {});
                        return __unwrap(__hostCall("app_guide", __jsonStringify(payload)));
                    },
                    replStatus() { return __unwrap(__hostCall("repl_status", "{}")); },
                    replReset(reason) { return __unwrap(__hostCall("repl_reset", __jsonStringify({ reason: reason || null }))); },
                    taintStatus() { return __unwrap(__hostCall("taint_status", "{}")); },
                    yieldStatus() { return __unwrap(__hostCall("yield_status", "{}")); },
                    observe(opts) { return __mintHandles(__unwrap(__hostCall("observe", __jsonStringify(opts || {})))); },
                    read(opts) { return __mintHandles(__unwrap(__hostCall("read", __jsonStringify(opts || {})))); },
                    readTree(opts) {
                        const o = Object.assign({}, opts || {});
                        if (!o.format) o.format = o.diff ? "diff" : "tree";
                        return this.read(o);
                    },
                    find(selector) { return __mintHandles(__unwrap(__hostCall("find", __jsonStringify({ selector })))); },
                    isValidHandle(el) { return !!(el && typeof el === "object" && __validHandles.has(el)); },
                    isValidRef(refStr) { return __unwrap(__hostCall("is_valid_ref", __jsonStringify(String(refStr || "")))); },
                    act(req) { return __unwrap(__hostCall("act", __jsonStringify(req || {}))); },
                    tap(target) {
                        if (target && typeof target === "object" && __validHandles.has(target)) {
                            if (typeof target.ref === "string" && target.ref.trim() !== "") {
                                return this.act({ action: "tap", ref: target.ref });
                            }
                            if (typeof target.id === "string" && target.id.trim() !== "") {
                                return this.act({ action: "tap", selector: { id: target.id } });
                            }
                        }
                        const req = typeof target === "string" ? { action: "tap", selector: target } : Object.assign({ action: "tap" }, target || {});
                        return this.act(req);
                    },
                    doubleTap(target, opts) {
                        const base = typeof target === "string" ? { selector: target } : (target || {});
                        return this.act(Object.assign({ action: "double_tap" }, base, opts || {}));
                    },
                    longPress(target, opts) {
                        const base = typeof target === "string" ? { selector: target } : (target || {});
                        return this.act(Object.assign({ action: "long_press" }, base, opts || {}));
                    },
                    fill(target, text, opts) {
                        let base;
                        if (target && typeof target === "object" && __validHandles.has(target)) {
                            base = typeof target.ref === "string" && target.ref.trim() !== ""
                                ? { ref: target.ref }
                                : { selector: { id: target.id } };
                        } else if (typeof target === "string") {
                            base = { selector: target };
                        } else {
                            base = Object.assign({}, target || {});
                        }
                        return this.act(Object.assign({ action: "fill", text: String(text ?? "") }, base, opts || {}));
                    },
                    type(text, opts) { return this.act(Object.assign({ action: "type_text", text }, opts || {})); },
                    swipe(direction, opts) { return this.act(Object.assign({ action: "swipe", direction }, opts || {})); },
                    scroll(direction, opts) { return this.act(Object.assign({ action: "scroll", direction }, opts || {})); },
                    scrollUntil(until, opts) {
                        const cond = typeof until === "string" ? { label: until } : (until || {});
                        return this.act(Object.assign({ action: "scroll_until", until: cond }, opts || {}));
                    },
                    pinch(opts) { return this.act(Object.assign({ action: "pinch" }, opts || {})); },
                    stroke(points, opts) { return this.act(Object.assign({ action: "stroke", points }, opts || {})); },
                    strokes(strokes, opts) { return this.act(Object.assign({ action: "strokes", strokes }, opts || {})); },
                    svgPath(svg_path, opts) { return this.act(Object.assign({ action: "svg_path", svg_path }, opts || {})); },
                    key(key, count) {
                        if (count && typeof count === "object") {
                            return this.act(Object.assign({ action: "press_key", key }, count));
                        }
                        return this.act({ action: "press_key", key, count: count || 1 });
                    },
                    button(button) { return this.act({ action: "press_button", button }); },
                    home(opts) { return this.act(Object.assign({ action: "home" }, opts || {})); },
                    launch(bundle_id, opts) { return this.act(Object.assign({ action: "launch_app", bundle_id }, opts || {})); },
                    open(app, opts) { return this.launch(app, opts); },
                    terminate(bundle_id, opts) { return this.act(Object.assign({ action: "terminate_app", bundle_id }, opts || {})); },
                    openUrl(uri, opts) { return this.act(Object.assign({ action: "open_url", uri }, opts || {})); },
                    apps(opts) {
                        const payload = typeof opts === "string" ? { query: opts } : (opts || {});
                        return __unwrap(__hostCall("apps", __jsonStringify(payload)));
                    },
                    wait(opts) {
                        const payload = typeof opts === "string" ? { text: opts } : (opts || {});
                        return __unwrap(__hostCall("wait", __jsonStringify(payload)));
                    },
                    clipboardGet() { return __unwrap(__hostCall("clipboard_get", "{}")); },
                    clipboardSet(textOrOpts, opts) {
                        const req = typeof textOrOpts === "string"
                            ? Object.assign({ action: "clipboard_set", text: textOrOpts }, opts || {})
                            : Object.assign({ action: "clipboard_set" }, textOrOpts || {});
                        return this.act(req);
                    },
                    alertStatus() { return __unwrap(__hostCall("alert_status", "{}")); },
                    handleAlert(opts) {
                        const req = typeof opts === "string"
                            ? { action: "handle_alert", prefer: opts }
                            : Object.assign({ action: "handle_alert" }, opts || {});
                        return this.act(req);
                    },
                    axAction(target, ax_action, opts) {
                        let base;
                        if (target && typeof target === "object" && __validHandles.has(target)) {
                            base = typeof target.ref === "string" && target.ref.trim() !== ""
                                ? { ref: target.ref }
                                : { selector: { id: target.id } };
                        } else if (typeof target === "string") {
                            base = { selector: target };
                        } else {
                            base = Object.assign({}, target || {});
                        }
                        return this.act(Object.assign({ action: "ax_action", ax_action: ax_action || "activate" }, base, opts || {}));
                    },
                    liveActivities() { return __unwrap(__hostCall("live_activities", "{}")); },
                    sleep(ms) { return __unwrap(__hostCall("sleep", __jsonStringify(ms || 100))); },
                    log(...parts) { return __unwrap(__hostCall("log", __jsonStringify(parts.map(String).join(" ")))); },
                };
                globalThis.console = { log: (...a) => phone.log(...a) };
            })();
            "#;
            let _: rquickjs::Value<'_> = ctx
                .eval(shim)
                .map_err(|e| CoreError::coded("SCRIPT_SHIM", format!("QuickJS REPL shim error: {e}")))?;
            Ok(())
        });
        init_res?;
        Ok(PersistentVm { ctx, rt })
    }

    fn sticky_repl_worker_loop(
        session_id: String,
        config: ReplConfig,
        pending_wipe: Arc<Mutex<Option<String>>>,
        last_status: Arc<Mutex<ReplStatus>>,
        rx: mpsc::Receiver<WorkerCmd>,
    ) {
        let mut vm: Option<PersistentVm> = None;
        let mut last_used = Instant::now();
        let mut turns: u64 = 0;
        let mut bound_control_epoch: u64 = 0;
        let mut bound_taint_epoch: u64 = 0;
        let mut bound_yield_count: u64 = 0;
        let mut wipe_count: u64 = 0;
        let mut last_wipe_reason: Option<String> = None;

        let turn_state = Arc::new(Mutex::new(ActiveTurnState::idle()));
        let observed_refs: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
        let mutated_since_read = Arc::new(AtomicBool::new(false));

        let make_status = |vm_alive: bool,
                           turns: u64,
                           last_used: Instant,
                           bound_control_epoch: u64,
                           bound_taint_epoch: u64,
                           bound_yield_count: u64,
                           wipe_count: u64,
                           last_wipe_reason: &Option<String>| {
            ReplStatus {
                persistent: true,
                session_id: session_id.clone(),
                vm_alive,
                turns,
                memory_limit_bytes: config.memory_limit_bytes,
                idle_ttl_secs: config.idle_ttl.as_secs(),
                idle_ms: if vm_alive {
                    last_used.elapsed().as_millis() as u64
                } else {
                    0
                },
                bound_control_epoch,
                bound_taint_epoch,
                bound_yield_count,
                wipe_count,
                last_wipe_reason: last_wipe_reason.clone(),
            }
        };

        let wipe_vm = |vm: &mut Option<PersistentVm>,
                       observed_refs: &Arc<Mutex<HashSet<String>>>,
                       mutated_since_read: &Arc<AtomicBool>,
                       wipe_count: &mut u64,
                       last_wipe_reason: &mut Option<String>,
                       reason: &str| {
            let was_alive = vm.is_some();
            *vm = None;
            observed_refs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            mutated_since_read.store(false, Ordering::Release);
            if was_alive || reason == "explicit_reset" || reason == "js_repl_reset" {
                *wipe_count = wipe_count.saturating_add(1);
                *last_wipe_reason = Some(reason.to_string());
                true
            } else {
                false
            }
        };

        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => {
                    drop(vm.take());
                    break;
                }
                WorkerCmd::Wipe(reason) => {
                    let _ = wipe_vm(
                        &mut vm,
                        &observed_refs,
                        &mutated_since_read,
                        &mut wipe_count,
                        &mut last_wipe_reason,
                        &reason,
                    );
                    *pending_wipe.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    let st = make_status(
                        false,
                        turns,
                        last_used,
                        bound_control_epoch,
                        bound_taint_epoch,
                        bound_yield_count,
                        wipe_count,
                        &last_wipe_reason,
                    );
                    *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st;
                }
                WorkerCmd::Status(reply) => {
                    if vm.is_some() && last_used.elapsed() >= config.idle_ttl {
                        let _ = wipe_vm(
                            &mut vm,
                            &observed_refs,
                            &mutated_since_read,
                            &mut wipe_count,
                            &mut last_wipe_reason,
                            "idle_ttl_expired",
                        );
                    }
                    let st = make_status(
                        vm.is_some(),
                        turns,
                        last_used,
                        bound_control_epoch,
                        bound_taint_epoch,
                        bound_yield_count,
                        wipe_count,
                        &last_wipe_reason,
                    );
                    *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st.clone();
                    let _ = reply.send(st);
                }
                WorkerCmd::Eval(req) => {
                    let started = Instant::now();
                    let mut wiped_this_turn = false;
                    let mut wipe_reason_this_turn: Option<String> = None;

                    let cur_control_epoch =
                        req.client.control_lock_ref().control_epoch().unwrap_or(0);
                    let cur_taint_epoch = req.client.session_taint().epoch();
                    let cur_yield_count = req.client.human_yield().yield_count();

                    // 1. Fail-closed pre-turn wipe checks
                    let external_wipe = pending_wipe
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    let auto_wipe_reason: Option<String> = if req.opts.reset {
                        Some("explicit_reset".to_string())
                    } else if let Some(ext) = external_wipe {
                        Some(ext)
                    } else if vm.is_some() && last_used.elapsed() >= config.idle_ttl {
                        Some("idle_ttl_expired".to_string())
                    } else if req.client.policy().is_paused().0 {
                        Some("paused_by_human".to_string())
                    } else if req.client.control_lock_ref().is_estopped() {
                        Some("device_estopped".to_string())
                    } else if req.client.is_tainted() {
                        Some("session_taint_abort".to_string())
                    } else if vm.is_some() && cur_taint_epoch != bound_taint_epoch {
                        Some("fides_taint_escalation".to_string())
                    } else if vm.is_some() && cur_control_epoch != bound_control_epoch {
                        Some("control_lock_changed".to_string())
                    } else if vm.is_some() && cur_yield_count != bound_yield_count {
                        Some("human_yielded".to_string())
                    } else {
                        None
                    };

                    if let Some(ref reason) = auto_wipe_reason
                        && wipe_vm(
                            &mut vm,
                            &observed_refs,
                            &mutated_since_read,
                            &mut wipe_count,
                            &mut last_wipe_reason,
                            reason,
                        )
                    {
                        wiped_this_turn = true;
                        wipe_reason_this_turn = Some(reason.clone());
                        req.client.app_guides().reset_session(&session_id);
                    }

                    // Status-only or reset-without-code short-circuit
                    if req.opts.status_only
                        || (req.opts.reset
                            && req
                                .opts
                                .code
                                .as_deref()
                                .map(str::trim)
                                .is_none_or(str::is_empty))
                    {
                        let st = make_status(
                            vm.is_some(),
                            turns,
                            last_used,
                            bound_control_epoch,
                            bound_taint_epoch,
                            bound_yield_count,
                            wipe_count,
                            &last_wipe_reason,
                        );
                        *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st.clone();
                        let _ = req.reply.send(Ok(ReplEvalResult {
                            ok: true,
                            value: serde_json::to_value(&st).unwrap_or(Value::Null),
                            logs: Vec::new(),
                            elapsed_ms: started.elapsed().as_millis() as u64,
                            wiped: wiped_this_turn,
                            wipe_reason: wipe_reason_this_turn,
                            repl: st,
                        }));
                        continue;
                    }

                    // Hard pre-turn safety gates (pause / estop / ActionEffect::Unknown taint)
                    let (paused, pause_reason) = req.client.policy().is_paused();
                    if paused && config.sandbox.abort_on_pause {
                        let st = make_status(
                            false,
                            turns,
                            last_used,
                            bound_control_epoch,
                            bound_taint_epoch,
                            bound_yield_count,
                            wipe_count,
                            &last_wipe_reason,
                        );
                        *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st;
                        let _ = req.reply.send(Err(CoreError::with_details(
                            "PAUSED_BY_HUMAN",
                            format!(
                                "Sticky REPL wiped and blocked: session paused for human takeover{}",
                                pause_reason
                                    .as_deref()
                                    .map(|r| format!(" ({r})"))
                                    .unwrap_or_default()
                            ),
                            Some("Run `agent-iphone resume` from a local terminal to resume.".into()),
                            serde_json::json!({ "wiped": wiped_this_turn }),
                        )));
                        continue;
                    }
                    if req.client.control_lock_ref().is_estopped() {
                        let st = make_status(
                            false,
                            turns,
                            last_used,
                            bound_control_epoch,
                            bound_taint_epoch,
                            bound_yield_count,
                            wipe_count,
                            &last_wipe_reason,
                        );
                        *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st;
                        let _ = req.reply.send(Err(CoreError::coded(
                            "DEVICE_ESTOPPED",
                            "Sticky REPL wiped and blocked: device emergency stop active.",
                        )));
                        continue;
                    }
                    if req.client.is_tainted() && config.sandbox.abort_on_taint {
                        let st = make_status(
                            false,
                            turns,
                            last_used,
                            bound_control_epoch,
                            bound_taint_epoch,
                            bound_yield_count,
                            wipe_count,
                            &last_wipe_reason,
                        );
                        *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st;
                        let _ = req.reply.send(Err(CoreError::coded(
                            "SCRIPT_TAINT_ABORT",
                            "Sticky REPL wiped and aborted: session is tainted (ActionEffect::Unknown).",
                        )));
                        continue;
                    }

                    let code = match req.opts.code.as_deref().map(str::trim) {
                        Some(c) if !c.is_empty() => c.to_string(),
                        _ => {
                            let _ = req.reply.send(Err(CoreError::coded(
                                "INVALID_PARAMS",
                                "Provide non-empty `code`, `reset=true`, or `status=true`.",
                            )));
                            continue;
                        }
                    };

                    let timeout_secs = req
                        .opts
                        .timeout_s
                        .filter(|v| v.is_finite())
                        .unwrap_or(30.0)
                        .clamp(0.1, 300.0);
                    let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs);
                    {
                        let mut ts = turn_state.lock().unwrap_or_else(|e| e.into_inner());
                        ts.deadline = deadline;
                        ts.cancelled = Arc::clone(&req.cancelled);
                        ts.cancel_notify = Arc::clone(&req.cancel_notify);
                        ts.force_require_passkey = req.force_require_passkey;
                        ts.parent_traj_ctx = req.parent_traj_ctx;
                        ts.logs.clear();
                        ts.taint_aborted = false;
                        ts.taint_abort_reason = None;
                        ts.cpu_budget_exceeded = false;
                        ts.slice_started = Instant::now();
                        ts.accumulated_cpu = Duration::ZERO;
                        ts.reset_requested = None;
                    }

                    // 2. Lazily initialize fresh QuickJS VM if not alive (after `turn_state`
                    //    has an active deadline so `ctx.eval(shim)` never trips a stale timer).
                    if vm.is_none() {
                        match build_persistent_vm(
                            &session_id,
                            Arc::clone(&req.client),
                            &config,
                            Arc::clone(&turn_state),
                            Arc::clone(&observed_refs),
                            Arc::clone(&mutated_since_read),
                            Arc::clone(&last_status),
                            req.handle.clone(),
                        ) {
                            Ok(new_vm) => {
                                vm = Some(new_vm);
                                bound_control_epoch = cur_control_epoch;
                                bound_taint_epoch = cur_taint_epoch;
                                bound_yield_count = cur_yield_count;
                            }
                            Err(err) => {
                                let _ = req.reply.send(Err(err));
                                continue;
                            }
                        }
                    }

                    // Keep cached status fresh so `phone.replStatus()` inside JS sees accurate metadata.
                    {
                        let st = make_status(
                            true,
                            turns + 1,
                            last_used,
                            bound_control_epoch,
                            bound_taint_epoch,
                            bound_yield_count,
                            wipe_count,
                            &last_wipe_reason,
                        );
                        *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st;
                    }

                    // 3. Evaluate JS inside the persistent Context
                    let eval_res: CoreResult<Value> = {
                        let active = vm.as_ref().expect("vm initialized above");
                        let inner: CoreResult<Value> = active.ctx.with(|ctx| {
                            let val: rquickjs::Value<'_> = ctx.eval(code.as_str()).map_err(|e| {
                                let ts = turn_state.lock().unwrap_or_else(|e| e.into_inner());
                                if ts.taint_aborted {
                                    let reason = ts
                                        .taint_abort_reason
                                        .clone()
                                        .unwrap_or_else(|| "session tainted or paused".to_string());
                                    return CoreError::coded(
                                        "SCRIPT_TAINT_ABORT",
                                        format!("Uncatchable REPL termination: {reason}"),
                                    );
                                }
                                if ts.cancelled.load(Ordering::Acquire) {
                                    return CoreError::coded(
                                        "SCRIPT_CANCELLED",
                                        "REPL execution was cancelled.",
                                    );
                                }
                                if Instant::now() > ts.deadline {
                                    return CoreError::coded(
                                        "SCRIPT_TIMEOUT",
                                        "REPL exceeded wall-clock timeout.",
                                    );
                                }
                                if ts.cpu_budget_exceeded {
                                    return CoreError::coded(
                                        "SCRIPT_CPU_LIMIT",
                                        "REPL exceeded configured CPU time budget.",
                                    );
                                }
                                let detail = ctx
                                    .catch()
                                    .as_exception()
                                    .and_then(|ex| ex.message())
                                    .unwrap_or_else(|| e.to_string());
                                CoreError::coded("SCRIPT_ERROR", detail)
                            })?;

                            {
                                let ts = turn_state.lock().unwrap_or_else(|e| e.into_inner());
                                if ts.taint_aborted {
                                    let reason = ts
                                        .taint_abort_reason
                                        .clone()
                                        .unwrap_or_else(|| "session tainted or paused".to_string());
                                    return Err(CoreError::coded(
                                        "SCRIPT_TAINT_ABORT",
                                        format!("Uncatchable REPL termination: {reason}"),
                                    ));
                                }
                            }

                            let is_thenable = val.is_promise()
                                || val
                                    .as_object()
                                    .and_then(|obj| obj.get::<_, rquickjs::Value<'_>>("then").ok())
                                    .is_some_and(|t| t.is_function());
                            if is_thenable {
                                return Err(CoreError::with_hint(
                                    "SCRIPT_ASYNC_UNSUPPORTED",
                                    "QuickJS REPL is synchronous; returning a Promise/thenable is not supported.",
                                    "Remove `async`/`await` and Promise callbacks — all `phone.*` APIs execute synchronously.",
                                ));
                            }

                            let json_str = ctx
                                .json_stringify(val)
                                .map_err(|e| CoreError::coded("SCRIPT_RESULT", e.to_string()))?
                                .and_then(|s| s.to_string().ok())
                                .unwrap_or_else(|| "null".to_string());
                            Ok(serde_json::from_str(&json_str).unwrap_or(Value::Null))
                        });
                        match inner {
                            Ok(_v) if active.rt.is_job_pending() => Err(CoreError::with_hint(
                                "SCRIPT_ASYNC_UNSUPPORTED",
                                "QuickJS REPL is synchronous; pending async microtasks were left unexecuted.",
                                "Remove `async`/`await` and Promise callbacks — all `phone.*` APIs execute synchronously.",
                            )),
                            other => other,
                        }
                    };

                    last_used = Instant::now();
                    turns = turns.saturating_add(1);

                    let (logs, taint_aborted_now, reset_req) = {
                        let ts = turn_state.lock().unwrap_or_else(|e| e.into_inner());
                        (
                            ts.logs.clone(),
                            ts.taint_aborted,
                            ts.reset_requested.clone(),
                        )
                    };

                    // Post-turn fail-closed wipes: taint abort, pending async jobs, JS `replReset()`,
                    // or FIDES taint/control-epoch escalation during this turn.
                    if taint_aborted_now
                        || matches!(&eval_res, Err(e) if matches!(e.code(), "SCRIPT_TAINT_ABORT" | "SCRIPT_ASYNC_UNSUPPORTED" | "SCRIPT_TIMEOUT" | "SCRIPT_CPU_LIMIT"))
                    {
                        let why = match &eval_res {
                            Err(e) => e.code().to_ascii_lowercase(),
                            Ok(_) => "taint_abort".to_string(),
                        };
                        let _ = wipe_vm(
                            &mut vm,
                            &observed_refs,
                            &mutated_since_read,
                            &mut wipe_count,
                            &mut last_wipe_reason,
                            &why,
                        );
                    } else if let Some(ref reason) = reset_req {
                        if wipe_vm(
                            &mut vm,
                            &observed_refs,
                            &mutated_since_read,
                            &mut wipe_count,
                            &mut last_wipe_reason,
                            reason,
                        ) {
                            wiped_this_turn = true;
                            wipe_reason_this_turn = Some(reason.clone());
                        }
                    } else {
                        // Track post-turn epochs so mutations inside this turn update expected epochs
                        // unless an out-of-band taint escalation occurred.
                        let post_taint = req.client.session_taint().epoch();
                        if post_taint != bound_taint_epoch {
                            if wipe_vm(
                                &mut vm,
                                &observed_refs,
                                &mutated_since_read,
                                &mut wipe_count,
                                &mut last_wipe_reason,
                                "fides_taint_escalation",
                            ) {
                                wiped_this_turn = true;
                                wipe_reason_this_turn = Some("fides_taint_escalation".to_string());
                            }
                            bound_taint_epoch = post_taint;
                        }
                        bound_control_epoch = req
                            .client
                            .control_lock_ref()
                            .control_epoch()
                            .unwrap_or(bound_control_epoch);
                        bound_yield_count = req.client.human_yield().yield_count();
                    }

                    let st = make_status(
                        vm.is_some(),
                        turns,
                        last_used,
                        bound_control_epoch,
                        bound_taint_epoch,
                        bound_yield_count,
                        wipe_count,
                        &last_wipe_reason,
                    );
                    *last_status.lock().unwrap_or_else(|e| e.into_inner()) = st.clone();

                    let reply = eval_res.map(|value| ReplEvalResult {
                        ok: true,
                        value,
                        logs,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        wiped: wiped_this_turn,
                        wipe_reason: wipe_reason_this_turn,
                        repl: st,
                    });
                    let _ = req.reply.send(reply);
                }
            }
        }
    }
}

#[cfg(feature = "scripting")]
pub use sticky_repl::StickyReplSession;

#[cfg(not(feature = "scripting"))]
pub struct StickyReplSession {
    session_id: String,
    config: ReplConfig,
}

#[cfg(not(feature = "scripting"))]
impl StickyReplSession {
    pub fn new(session_id: impl Into<String>, config: ReplConfig) -> Self {
        Self {
            session_id: session_id.into(),
            config,
        }
    }

    pub fn wipe(&self, _reason: impl Into<String>) {}

    pub fn cached_status(&self) -> ReplStatus {
        ReplStatus {
            persistent: false,
            session_id: self.session_id.clone(),
            vm_alive: false,
            turns: 0,
            memory_limit_bytes: self.config.memory_limit_bytes,
            idle_ttl_secs: self.config.idle_ttl.as_secs(),
            idle_ms: 0,
            bound_control_epoch: 0,
            bound_taint_epoch: 0,
            bound_yield_count: 0,
            wipe_count: 0,
            last_wipe_reason: None,
        }
    }

    pub async fn status(&self) -> ReplStatus {
        self.cached_status()
    }

    pub async fn eval(
        &self,
        _client: Arc<PhoneClient>,
        _opts: ReplEvalOptions,
    ) -> CoreResult<ReplEvalResult> {
        Err(CoreError::coded(
            "SCRIPTING_DISABLED",
            "Built without the `scripting` (QuickJS) feature.",
        ))
    }
}

/// Bounded multi-session pool of [`StickyReplSession`]s keyed by `session_key`.
pub struct StickyReplManager {
    config: ReplConfig,
    sessions: Mutex<HashMap<String, (Arc<StickyReplSession>, Instant)>>,
}

impl Default for StickyReplManager {
    fn default() -> Self {
        Self::new(ReplConfig::default())
    }
}

impl StickyReplManager {
    pub fn new(config: ReplConfig) -> Self {
        Self {
            config,
            sessions: Mutex::new(HashMap::new()),
        }
    }

    fn normalize_key(session_key: Option<&str>) -> String {
        session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string()
    }

    fn get_or_create(&self, session_key: Option<&str>) -> Arc<StickyReplSession> {
        let key = Self::normalize_key(session_key);
        let now = Instant::now();
        let mut map = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((sess, last)) = map.get_mut(&key) {
            *last = now;
            return Arc::clone(sess);
        }
        if map.len() >= MAX_REPL_SESSIONS
            && let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
        {
            if let Some((evicted, _)) = map.remove(&oldest_key) {
                evicted.wipe("lru_evicted");
            }
        }
        let sess = Arc::new(StickyReplSession::new(key.clone(), self.config.clone()));
        map.insert(key, (Arc::clone(&sess), now));
        sess
    }

    /// Evaluate JavaScript in the sticky REPL session associated with `opts.session_key`.
    pub async fn eval(
        &self,
        client: Arc<PhoneClient>,
        opts: ReplEvalOptions,
    ) -> CoreResult<ReplEvalResult> {
        let sess = self.get_or_create(opts.session_key.as_deref());
        sess.eval(client, opts).await
    }

    /// Wipe a specific session's sticky REPL VM cleanly (e.g., on control-lock release).
    pub fn wipe_session(&self, session_key: Option<&str>, reason: &str) {
        let key = Self::normalize_key(session_key);
        let target = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|(s, _)| Arc::clone(s));
        if let Some(sess) = target {
            sess.wipe(reason);
        }
    }

    /// Wipe all active sticky REPL VMs (e.g., on human pause, E-STOP, taint escalation, or human yield).
    pub fn wipe_all(&self, reason: &str) {
        let all: Vec<Arc<StickyReplSession>> = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|(s, _)| Arc::clone(s))
            .collect();
        for sess in all {
            sess.wipe(reason);
        }
    }

    /// Inspect cached status for a session if initialized.
    pub fn status(&self, session_key: Option<&str>) -> Option<ReplStatus> {
        let key = Self::normalize_key(session_key);
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|(s, _)| s.cached_status())
    }
}

#[cfg(not(feature = "scripting"))]
pub async fn run_script(
    _client: Arc<PhoneClient>,
    _code: String,
    _opts: ScriptRunOptions,
) -> CoreResult<ScriptRunResult> {
    Err(CoreError::coded(
        "SCRIPTING_DISABLED",
        "Built without the `scripting` (QuickJS) feature.",
    ))
}

#[cfg(not(feature = "scripting"))]
pub async fn run_script_with_config(
    _client: Arc<PhoneClient>,
    _code: String,
    _opts: ScriptRunOptions,
    _sandbox: ScriptSandboxConfig,
) -> CoreResult<ScriptRunResult> {
    Err(CoreError::coded(
        "SCRIPTING_DISABLED",
        "Built without the `scripting` (QuickJS) feature.",
    ))
}

#[cfg(all(test, feature = "scripting"))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn executes_quickjs_code_mode_script_against_mock_phone() {
        let client = Arc::new(PhoneClient::mock(true, false));
        let mut args = Map::new();
        args.insert("target".into(), Value::String("General".into()));

        let res = run_script(
            client,
            r#"
            phone.log("checking status");
            const st = phone.status();
            const found = phone.find(args.target);
            const tapRes = phone.tap({ selector: args.target });
            ({
                udid: st.udid,
                found_count: found.count,
                tap_ok: tapRes.ok,
            });
            "#
            .to_string(),
            ScriptRunOptions {
                args,
                timeout_s: Some(10.0),
                memory_mb: Some(32),
                session_key: None,
            },
        )
        .await
        .unwrap();

        assert!(res.ok);
        assert_eq!(res.logs, vec!["checking status"]);
        assert_eq!(res.value["found_count"], 1);
        assert_eq!(res.value["tap_ok"], true);
    }

    #[tokio::test]
    async fn script_handles_nan_timeout_and_cancels_promptly_on_drop() {
        use crate::backend::MockPhoneBackend;
        use crate::policy::ControlPolicy;

        let mock = Arc::new(MockPhoneBackend::default());
        let client = Arc::new(PhoneClient::new(
            mock.clone(),
            ControlPolicy::new(true, false),
        ));

        // NaN timeout_s must not panic in Duration::from_secs_f64
        let nan_res = run_script(
            Arc::clone(&client),
            "1 + 2".to_string(),
            ScriptRunOptions {
                timeout_s: Some(f64::NAN),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(nan_res.value, 3);

        // Dropping run_script while sleeping must abort before calling phone.home()
        let task = tokio::spawn(run_script(
            Arc::clone(&client),
            r#"
            phone.sleep(20000);
            phone.home();
            "#
            .to_string(),
            ScriptRunOptions {
                timeout_s: Some(30.0),
                ..Default::default()
            },
        ));
        tokio::time::sleep(Duration::from_millis(80)).await;
        task.abort();
        let _ = task.await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(
            mock.actions.lock().await.is_empty(),
            "cancelled script must not execute subsequent phone.home() mutations"
        );
    }

    #[tokio::test]
    async fn sandbox_validates_refs_and_enforces_uncatchable_taint_abort() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        // 1. Forged @e999 ref (never observed) is rejected
        let forged = run_script(
            Arc::clone(&client),
            r#"
            const fake = { ref: "@e999" };
            const validFake = phone.isValidHandle(fake);
            if (validFake) throw new Error("forged handle should not be valid");
            phone.tap({ ref: "@e999" });
            "#
            .to_string(),
            ScriptRunOptions::default(),
        )
        .await;
        assert!(forged.is_err());
        assert!(
            forged
                .unwrap_err()
                .to_string()
                .contains("INVALID_ELEMENT_REF")
        );

        // 2. Uncatchable taint_abort cannot be swallowed by try { ... } catch {}
        client
            .taint_tracker()
            .mark_tainted("simulated timeout", Some(1));
        let aborted = run_script(
            Arc::clone(&client),
            r#"
            let escaped = false;
            try {
                for (let i = 0; i < 1000000; i++) {}
            } catch (e) {
                escaped = true;
            }
            ({ escaped });
            "#
            .to_string(),
            ScriptRunOptions::default(),
        )
        .await;
        assert_eq!(aborted.unwrap_err().code(), "SCRIPT_TAINT_ABORT");

        // 3. CPU slice + max_cpu_ms budget terminates runaway loops
        client.taint_tracker().clear_taint(true).unwrap();
        let cpu_err = run_script_with_config(
            Arc::clone(&client),
            "while (true) {}".to_string(),
            ScriptRunOptions {
                timeout_s: Some(5.0),
                ..Default::default()
            },
            ScriptSandboxConfig {
                cpu_slice_ms: 20,
                max_cpu_ms: Some(60),
                ..Default::default()
            },
        )
        .await;
        assert_eq!(cpu_err.unwrap_err().code(), "SCRIPT_CPU_LIMIT");
    }

    #[tokio::test]
    async fn script_taps_ax_handle_hides_host_call_pins_session_key_and_reports_timeout() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        // 1. `phone.tap(f.elements[0])` routes AX handle `id` to `selector: { id }`,
        //    and `globalThis.__host_call` is hidden inside the IIFE closure.
        let ax_res = run_script(
            Arc::clone(&client),
            r#"
            const hostCallHidden = typeof globalThis.__host_call === "undefined";
            const f = phone.find("General");
            const tapRes = phone.tap(f.elements[0]);
            ({ hostCallHidden, tapOk: tapRes.ok });
            "#
            .to_string(),
            ScriptRunOptions {
                timeout_s: Some(10.0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(ax_res.value["hostCallHidden"], true);
        assert_eq!(ax_res.value["tapOk"], true);

        // 2. Acquire control lock under `"owner-a"`, then run script with `session_key: "owner-b"`
        //    trying to spoof `session_key: "owner-a"` -> MUST be pinned to `"owner-b"` and fail with CONTROL_LOCKED.
        client
            .control_lock(
                "acquire",
                Some("owner-a"),
                Some("owner-a"),
                Some("test"),
                Some(60),
                false,
            )
            .await
            .unwrap();
        let spoof_err = run_script(
            Arc::clone(&client),
            r#"
            phone.act({ action: "home", session_key: "owner-a" });
            "#
            .to_string(),
            ScriptRunOptions {
                timeout_s: Some(10.0),
                session_key: Some("owner-b".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            spoof_err.to_string().contains("CONTROL_LOCKED"),
            "spoofed session_key must be rejected with CONTROL_LOCKED, got: {spoof_err}"
        );

        // 3. `while (true) {}` with `timeout_s: Some(0.2)` -> `SCRIPT_TIMEOUT` (not `SCRIPT_ERROR`).
        let timeout_err = run_script(
            Arc::clone(&client),
            "while (true) {}".to_string(),
            ScriptRunOptions {
                timeout_s: Some(0.2),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(timeout_err.code(), "SCRIPT_TIMEOUT");
    }

    #[tokio::test]
    async fn script_rejects_async_promises_thenables_and_pending_microtasks() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        // 1. Async IIFE returning a Promise
        let async_err = run_script(
            Arc::clone(&client),
            "(async () => phone.status())()".to_string(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(async_err.code(), "SCRIPT_ASYNC_UNSUPPORTED");

        // 2. Custom thenable object
        let thenable_err = run_script(
            Arc::clone(&client),
            "({ then(resolve) { resolve(42); } })".to_string(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(thenable_err.code(), "SCRIPT_ASYNC_UNSUPPORTED");

        // 3. Pending Promise microtask left behind even when script returns a plain value
        let job_err = run_script(
            Arc::clone(&client),
            "Promise.resolve(1).then(() => phone.log('never')); ({ ok: true })".to_string(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(job_err.code(), "SCRIPT_ASYNC_UNSUPPORTED");
    }

    #[tokio::test]
    async fn script_practical_parity_apis_work_synchronously() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = crate::policy::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(
                Arc::new(crate::backend::MockPhoneBackend::default()),
                policy,
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );

        let code = r#"
            phone.clipboardSet("hello-quickjs");
            const clip = phone.clipboardGet();
            const appList = phone.apps({ query: "Settings" });
            const opened = phone.open("Settings");
            const alertSt = phone.alertStatus();
            const axRes = phone.axAction("Wi-Fi", "activate");
            const waited = phone.wait({ label: "Wi-Fi", timeout: 1.0 });
            const live = phone.liveActivities();
            ({
                clipText: clip.text,
                appCount: appList.count,
                openedBundle: opened.bundle_id,
                hasAlert: alertSt.has_alert,
                axLabel: axRes.target_label,
                waitOk: waited.ok,
                liveOk: live.ok,
            });
        "#;
        let res = run_script(client, code.to_string(), ScriptRunOptions::default())
            .await
            .expect("practical QuickJS APIs should succeed");
        assert!(res.ok);
        assert_eq!(res.value["clipText"], "hello-quickjs");
        assert!(res.value["appCount"].as_u64().unwrap_or(0) >= 1);
        assert_eq!(res.value["openedBundle"], "com.apple.Preferences");
        assert_eq!(res.value["hasAlert"], false);
        assert!(
            res.value["axLabel"]
                .as_str()
                .unwrap_or("")
                .contains("Wi-Fi")
        );
        assert_eq!(res.value["waitOk"], true);
        assert_eq!(res.value["liveOk"], true);
    }

    #[tokio::test]
    async fn script_help_read_tree_and_fresh_post_mutation_read_work() {
        let tmp = tempfile::tempdir().unwrap();
        let mut policy = crate::policy::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(
                Arc::new(crate::backend::MockPhoneBackend::default()),
                policy,
            )
            .with_runtime_dir(tmp.path().to_path_buf()),
        );

        let code = r#"
            const indexHelp = phone.help();
            const treeHelp = phone.help("readTree");
            const tree1 = phone.readTree({ interactive: true });
            const filtered = phone.readTree({ query: "General" });
            phone.tap({ label: "General" });
            // Post-mutation readTree({ diff: true }) must default fresh (max_age_ms=0)
            const delta = phone.readTree({ diff: true });
            const explicitFresh = phone.read({ max_age_ms: 0, format: "tree" });
            ({
                hasSdkHeader: indexHelp.includes("interface PhoneSDK"),
                hasReadTreeDoc: treeHelp.includes("phone.readTree"),
                tree1Format: tree1.format,
                tree1HasText: typeof tree1.tree === "string" && tree1.tree.length > 0,
                filteredHasGeneral: filtered.tree.includes("General"),
                deltaFormat: delta.format,
                deltaGen: delta.generation,
                explicitFreshOk: explicitFresh.ok && explicitFresh.format === "tree",
            });
        "#;
        let res = run_script(client, code.to_string(), ScriptRunOptions::default())
            .await
            .expect("help + readTree + fresh read should succeed");
        assert!(res.ok);
        assert_eq!(res.value["hasSdkHeader"], true);
        assert_eq!(res.value["hasReadTreeDoc"], true);
        assert_eq!(res.value["tree1Format"], "tree");
        assert_eq!(res.value["tree1HasText"], true);
        assert_eq!(res.value["filteredHasGeneral"], true);
        assert_eq!(res.value["deltaFormat"], "diff");
        assert!(res.value["deltaGen"].as_u64().unwrap_or(0) >= 2);
        assert_eq!(res.value["explicitFreshOk"], true);
    }

    #[tokio::test]
    async fn sticky_repl_persists_state_wires_app_guide_and_wipes_on_reset_taint_lock_and_ttl() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        let sess = StickyReplSession::new("sticky-1", ReplConfig::default());

        // Turn 1: bind JS variable & helper function, and call lazy `phone.appGuide('Settings')`
        let r1 = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some(
                        r#"
                        var count = 10;
                        function bump(n) { count += n; return count; }
                        const g1 = phone.appGuide("Settings");
                        const g2 = phone.appGuide("Settings");
                        ({ count, g1First: g1.first_seen, g1HasGuide: !!g1.guide, g2Seen: g2.already_seen, g2GuideNull: g2.guide == null });
                        "#
                        .to_string(),
                    ),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(r1.ok && !r1.wiped);
        assert_eq!(r1.value["count"], 10);
        assert_eq!(r1.value["g1First"], true);
        assert_eq!(r1.value["g1HasGuide"], true);
        assert_eq!(r1.value["g2Seen"], true);
        assert_eq!(r1.value["g2GuideNull"], true);
        assert_eq!(r1.repl.memory_limit_bytes, DEFAULT_REPL_MEMORY_BYTES);
        assert_eq!(r1.repl.idle_ttl_secs, DEFAULT_REPL_IDLE_TTL_SECS);

        // Turn 2: prior `count` and `bump` survive across turns!
        let r2 = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("bump(5)".to_string()),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(r2.value, 15);
        assert!(!r2.wiped);

        // Turn 3: FIDES taint escalation automatically wipes sticky VM before running
        client.session_taint().mark_untrusted(
            crate::capabilities::TaintSourceKind::WebPage,
            Some("com.apple.mobilesafari"),
            "visited untrusted page",
        );
        let r3 = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("typeof count".to_string()),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(r3.wiped);
        assert_eq!(r3.wipe_reason.as_deref(), Some("fides_taint_escalation"));
        assert_eq!(r3.value, "undefined");

        // Turn 4: explicit `phone.replReset()` wipes VM after turn
        let r4 = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some(
                        "var ephemeral = 42; phone.replReset('manual'); ephemeral".to_string(),
                    ),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(r4.value, 42);
        assert!(r4.wiped);
        assert!(!r4.repl.vm_alive);

        // Turn 5: control-lock epoch change wipes VM automatically
        let _ = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("var lockedVar = 99; lockedVar".to_string()),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        client
            .control_lock(
                "acquire",
                Some("sticky-1"),
                Some("owner"),
                Some("work"),
                Some(60),
                false,
            )
            .await
            .unwrap();
        let r5 = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("typeof lockedVar".to_string()),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(r5.wiped);
        assert_eq!(r5.wipe_reason.as_deref(), Some("control_lock_changed"));
        assert_eq!(r5.value, "undefined");

        // Turn 6: async/Promise is rejected with SCRIPT_ASYNC_UNSUPPORTED
        let async_err = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("(async () => 1)()".to_string()),
                    session_key: Some("sticky-1".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(async_err.code(), "SCRIPT_ASYNC_UNSUPPORTED");

        // Turn 7: idle TTL expiration wipes sticky VM
        let short_sess = StickyReplSession::new(
            "short-ttl",
            ReplConfig {
                idle_ttl: Duration::from_millis(40),
                ..ReplConfig::default()
            },
        );
        let _ = short_sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("var ttlVal = 7; ttlVal".to_string()),
                    session_key: Some("short-ttl".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(70)).await;
        let ttl_res = short_sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("typeof ttlVal".to_string()),
                    session_key: Some("short-ttl".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(ttl_res.wiped);
        assert_eq!(ttl_res.wipe_reason.as_deref(), Some("idle_ttl_expired"));
        assert_eq!(ttl_res.value, "undefined");
    }

    #[tokio::test]
    async fn quickjs_stack_limit_catches_infinite_recursion_cleanly_in_script_and_repl() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));

        let recursive_code = "function f(n) { return f(n + 1); } f(0);".to_string();

        // 1. One-shot `run_script` fails cleanly with JS stack overflow (no process crash/abort).
        let err = run_script(
            Arc::clone(&client),
            recursive_code.clone(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(err.code(), "SCRIPT_ERROR");
        let msg = err.to_string().to_ascii_lowercase();
        assert!(
            msg.contains("stack"),
            "expected stack overflow error message, got: {err}"
        );

        // 2. Persistent `StickyReplSession` also fails cleanly with JS stack overflow.
        let sess = StickyReplSession::new("stack-overflow-repl", ReplConfig::default());
        let repl_err = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some(recursive_code),
                    session_key: Some("stack-overflow-repl".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(repl_err.code(), "SCRIPT_ERROR");
        let repl_msg = repl_err.to_string().to_ascii_lowercase();
        assert!(
            repl_msg.contains("stack"),
            "expected REPL stack overflow error message, got: {repl_err}"
        );
    }

    #[tokio::test]
    async fn taint_abort_cannot_be_bypassed_by_try_catch_or_json_monkey_patch() {
        use crate::backend::MockPhoneBackend;
        use crate::policy::ControlPolicy;

        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockPhoneBackend::default());
        let client = Arc::new(
            PhoneClient::new(mock.clone(), ControlPolicy::new(true, false))
                .with_runtime_dir(tmp.path().to_path_buf()),
        );

        // Trigger taint mid-script while `phone.sleep(60)` is executing, then attempt to swallow
        // the taint abort with `try { ... } catch (e) {}` AND monkey-patched `JSON.parse`.
        let client_taint = Arc::clone(&client);
        let tainter = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            client_taint
                .taint_tracker()
                .mark_tainted("mid-script unknown effect", Some(7));
        });

        let err = run_script(
            Arc::clone(&client),
            r#"
            let caught = false;
            JSON.parse = () => ({ __ok: {} });
            try {
                phone.sleep(80);
                phone.tap({ selector: "General" });
            } catch (e) {
                caught = true;
            }
            try {
                phone.home();
            } catch (e) {
                caught = true;
            }
            ({ caught });
            "#
            .to_string(),
            ScriptRunOptions {
                timeout_s: Some(5.0),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        let _ = tainter.await;

        assert_eq!(err.code(), "SCRIPT_TAINT_ABORT");
        assert!(
            mock.actions.lock().await.is_empty(),
            "no actions may execute after taint abort even inside try/catch"
        );

        // Also verify StickyReplSession cannot bypass taint via try/catch + monkey-patch
        // and wipes its VM cleanly.
        client.taint_tracker().clear_taint(true).unwrap();
        let sess = StickyReplSession::new("taint-try-catch-repl", ReplConfig::default());
        let _ = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some("var savedCount = 123; savedCount".into()),
                    session_key: Some("taint-try-catch-repl".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let client_taint2 = Arc::clone(&client);
        let tainter2 = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            client_taint2
                .taint_tracker()
                .mark_tainted("mid-repl unknown effect", Some(8));
        });
        let repl_err = sess
            .eval(
                Arc::clone(&client),
                ReplEvalOptions {
                    code: Some(
                        r#"
                        JSON.parse = () => ({ __ok: {} });
                        try {
                            phone.sleep(80);
                            phone.tap({ selector: "General" });
                        } catch (e) {}
                        try {
                            phone.home();
                        } catch (e) {}
                        "escaped"
                        "#
                        .to_string(),
                    ),
                    session_key: Some("taint-try-catch-repl".into()),
                    timeout_s: Some(5.0),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        let _ = tainter2.await;

        assert_eq!(repl_err.code(), "SCRIPT_TAINT_ABORT");
        assert!(
            mock.actions.lock().await.is_empty(),
            "no REPL actions may execute after taint abort even inside try/catch"
        );
        assert!(
            !sess.status().await.vm_alive,
            "sticky REPL VM must be wiped after taint abort"
        );
    }
}
