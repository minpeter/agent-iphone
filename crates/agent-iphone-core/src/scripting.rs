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

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{CoreError, CoreResult};
use crate::service::{ObserveOptions, PhoneAction, PhoneClient, ReadOptions, WaitOptions};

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
            "  isValidHandle(el): boolean; isValidRef(refStr: string): boolean;",
            "  help(topic?: string): string;",
            "}",
            "// Tip: call phone.help('readTree'), phone.help('read'), phone.help('tap'), phone.help('fill'), phone.help('observe'), or phone.help('axAction') for focused examples.",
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
                const parsed = JSON.parse(raw);
                if (parsed && parsed.__taint_abort) {
                    // Spin briefly so the QuickJS interrupt handler fires an uncatchable termination
                    for (let i = 0; i < 100000; i++) {}
                    throw new Error(parsed.__err || "SCRIPT_TAINT_ABORT");
                }
                if (Object.prototype.hasOwnProperty.call(parsed, "__err")) {
                    throw new Error(parsed.__err);
                }
                return parsed.__ok;
            }
            globalThis.phone = {
                status() { return __unwrap(__hostCall("status", "{}")); },
                help(topic) { return __unwrap(__hostCall("help", JSON.stringify(topic ?? null))); },
                observe(opts) { return __mintHandles(__unwrap(__hostCall("observe", JSON.stringify(opts || {})))); },
                read(opts) { return __mintHandles(__unwrap(__hostCall("read", JSON.stringify(opts || {})))); },
                readTree(opts) {
                    const o = Object.assign({}, opts || {});
                    if (!o.format) o.format = o.diff ? "diff" : "tree";
                    return this.read(o);
                },
                find(selector) { return __mintHandles(__unwrap(__hostCall("find", JSON.stringify({ selector })))); },
                isValidHandle(el) { return !!(el && typeof el === "object" && __validHandles.has(el)); },
                isValidRef(refStr) { return __unwrap(__hostCall("is_valid_ref", JSON.stringify(String(refStr || "")))); },
                act(req) { return __unwrap(__hostCall("act", JSON.stringify(req || {}))); },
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
                    return __unwrap(__hostCall("apps", JSON.stringify(payload)));
                },
                wait(opts) {
                    const payload = typeof opts === "string" ? { text: opts } : (opts || {});
                    return __unwrap(__hostCall("wait", JSON.stringify(payload)));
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
                sleep(ms) { return __unwrap(__hostCall("sleep", JSON.stringify(ms || 100))); },
                log(...parts) { return __unwrap(__hostCall("log", JSON.stringify(parts.map(String).join(" ")))); },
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
}
