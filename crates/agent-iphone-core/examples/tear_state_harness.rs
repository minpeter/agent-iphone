//! Deterministic JSON-lines state-machine harness for `anomalyco/tear` MBT/PBT tests.
//!
//! Exercises the real `agent-iphone-core` production types inside isolated `TempDir` sandboxes:
//! - `ControlLock` (acquire / release / status / estop / monotonic `control_epoch` fencing)
//! - `TaintTracker` + `ExecutionJournal` (Unknown -> taint -> fresh observe -> clear + corrupt disk)
//! - `HIDInputQuarantine` (cross-process persistence, per-device isolation, corrupt marker fail-closed)
//! - `IdempotencyRingCache` + `PhoneClient::act` (`request_id` deduplication without re-dispatch)
//! - `CanvasOrchestrator` + `CanvasRef` + layout projection (multi-device concurrent observe/act)

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io::{self, BufRead, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use agent_iphone_core::{
    ActionEffect, CanvasActRequest, CanvasActionItem, CanvasLayoutMode, CanvasObserveOptions,
    CanvasOrchestrator, CanvasPlatform, CanvasRect, CanvasRef, ControlLock, ControlPolicy,
    CoreResult, DeviceFleetRouter, ExecutionJournal, HIDInputQuarantine, IdempotencyRingCache,
    MockPhoneBackend, PhoneAction, PhoneBackend, PhoneClient, SESSION_TAINT_FILENAME, TaintTracker,
    compute_canvas_layout, device_runtime_dir_for, parse_canvas_device_specs,
    project_bounds_to_canvas,
};
use agent_iphone_protocol::{
    AppInfoEntry, AxScreen, DiscoveredDevice, FileDomain, FileTransport, HardwareButton, IconEntry,
    PhysicalDeviceInfo, RecordingStatus, SyslogEntry, SyslogFilter, SyslogStatus,
};
use async_trait::async_trait;
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use serde_json::{Value, json};
use tempfile::TempDir;

fn fast_mock_png() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let img = RgbaImage::from_pixel(64, 128, Rgba([36, 52, 84, 255]));
            let mut out = Vec::new();
            let mut cur = Cursor::new(&mut out);
            DynamicImage::ImageRgba8(img)
                .write_to(&mut cur, ImageFormat::Png)
                .expect("encode fast mock png");
            out
        })
        .as_slice()
}

/// Thin mock wrapper that serves a tiny pre-encoded PNG so debug-mode `tear`
/// MBT runs exercise the full `CanvasOrchestrator` pipeline without burning
/// seconds per step encoding 1179x2556 PNGs.
#[derive(Default)]
struct FastMockBackend {
    inner: MockPhoneBackend,
}

#[async_trait]
impl PhoneBackend for FastMockBackend {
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
    async fn screenshot(&self, _jpeg: bool) -> CoreResult<Vec<u8>> {
        Ok(fast_mock_png().to_vec())
    }
    async fn list_apps(
        &self,
        include_hidden: bool,
        include_internal: bool,
        query: Option<&str>,
    ) -> CoreResult<Vec<AppInfoEntry>> {
        self.inner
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
        self.inner
            .launch_app(bundle_id, arguments, kill_existing, environment)
            .await
    }
    async fn terminate_app(&self, bundle_id: &str) -> CoreResult<Vec<u32>> {
        self.inner.terminate_app(bundle_id).await
    }
    async fn icons(&self) -> CoreResult<Vec<IconEntry>> {
        self.inner.icons().await
    }
    async fn rotate(&self, direction: &str) -> CoreResult<String> {
        self.inner.rotate(direction).await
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
        duration_secs: f64,
        steps: usize,
    ) -> CoreResult<()> {
        self.inner.drag(x1, y1, x2, y2, duration_secs, steps).await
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
        self.inner
            .pinch(cx, cy, scale, rotate_deg, duration_secs, steps)
            .await
    }
    async fn type_text(
        &self,
        text: &str,
        type_method: &str,
        clear: bool,
        submit: bool,
    ) -> CoreResult<String> {
        self.inner.type_text(text, type_method, clear, submit).await
    }
    async fn press_key(&self, key_spec: &str, count: usize) -> CoreResult<()> {
        self.inner.press_key(key_spec, count).await
    }
    async fn press_button(&self, button: HardwareButton, hold_ms: u64) -> CoreResult<()> {
        self.inner.press_button(button, hold_ms).await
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
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> CoreResult<(u64, AxScreen)> {
        self.inner
            .read_ax(max_age, full, include_offscreen, raw)
            .await
    }
    async fn push_file(
        &self,
        local_path: &Path,
        remote_path: &str,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> CoreResult<u64> {
        self.inner
            .push_file(local_path, remote_path, domain, identifier, transport)
            .await
    }
    async fn pull_file(
        &self,
        remote_path: &str,
        local_path: &Path,
        overwrite: bool,
        domain: FileDomain,
        identifier: Option<&str>,
        transport: FileTransport,
    ) -> CoreResult<u64> {
        self.inner
            .pull_file(
                remote_path,
                local_path,
                overwrite,
                domain,
                identifier,
                transport,
            )
            .await
    }
    async fn syslog_start(&self, pid: Option<u32>) -> CoreResult<SyslogStatus> {
        self.inner.syslog_start(pid).await
    }
    async fn syslog_read(&self, filter: &SyslogFilter) -> CoreResult<Vec<SyslogEntry>> {
        self.inner.syslog_read(filter).await
    }
    async fn syslog_stop(&self) -> CoreResult<SyslogStatus> {
        self.inner.syslog_stop().await
    }
    async fn syslog_status(&self) -> CoreResult<SyslogStatus> {
        self.inner.syslog_status().await
    }
    async fn record_start(
        &self,
        output_path: PathBuf,
        display_id: i64,
        rotation: u16,
        max_seconds: Option<f64>,
    ) -> CoreResult<RecordingStatus> {
        self.inner
            .record_start(output_path, display_id, rotation, max_seconds)
            .await
    }
    async fn record_stop(&self) -> CoreResult<RecordingStatus> {
        self.inner.record_stop().await
    }
    async fn record_status(&self) -> CoreResult<RecordingStatus> {
        self.inner.record_status().await
    }
}

struct HarnessState {
    _tmp: TempDir,
    runtime_dir: PathBuf,
    bug: Option<String>,
    lock: ControlLock,
    journal: ExecutionJournal,
    taint: TaintTracker,
    quarantine: HIDInputQuarantine,
    idemp_ring: IdempotencyRingCache,
    mock_backend: Arc<MockPhoneBackend>,
    client: Arc<PhoneClient>,
    canvas: CanvasOrchestrator,
}

impl HarnessState {
    fn new(bug: Option<String>) -> Self {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let runtime_dir = tmp.path().to_path_buf();
        let lock = ControlLock::for_runtime_dir(true, &runtime_dir);
        let journal = ExecutionJournal::new(8);
        let taint = TaintTracker::new().with_disk_path(runtime_dir.join(SESSION_TAINT_FILENAME));
        let quarantine = HIDInputQuarantine::new(runtime_dir.join("hid-quarantine"));
        let idemp_ring = IdempotencyRingCache::new(4);

        let mock_backend = Arc::new(MockPhoneBackend::default());
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = Arc::new(
            PhoneClient::new(mock_backend.clone(), policy)
                .with_runtime_dir(runtime_dir.join("primary")),
        );

        let base_canvas = runtime_dir.join("canvas-fleet");
        let factory_base = base_canvas.clone();
        let fleet = Arc::new(
            DeviceFleetRouter::new(Arc::clone(&client), Some("00008140-DEV1".into()))
                .with_base_runtime_dir(base_canvas)
                .with_factory(Arc::new(move |udid: &str| {
                    let dev_dir = device_runtime_dir_for(&factory_base, udid)?;
                    let mut p = ControlPolicy::new(true, false);
                    p.min_action_interval_ms = 0.0;
                    Ok(Arc::new(
                        PhoneClient::new(Arc::new(FastMockBackend::default()), p)
                            .with_runtime_dir(dev_dir),
                    ))
                })),
        );
        let canvas = CanvasOrchestrator::new(fleet);

        Self {
            _tmp: tmp,
            runtime_dir,
            bug,
            lock,
            journal,
            taint,
            quarantine,
            idemp_ring,
            mock_backend,
            client,
            canvas,
        }
    }

    fn has_bug(&self, name: &str) -> bool {
        self.bug.as_deref() == Some(name)
    }

    async fn handle(&mut self, req: Value) -> Value {
        let op = req.get("op").and_then(Value::as_str).unwrap_or("");
        match op {
            "reset" => {
                let bug = req
                    .get("bug")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                *self = Self::new(bug);
                json!({ "ok": true })
            }
            "lock_acquire" => {
                let session = req.get("session").and_then(Value::as_str);
                let owner = req.get("owner").and_then(Value::as_str);
                let reason = req.get("reason").and_then(Value::as_str);
                let ttl = req.get("ttl").and_then(Value::as_u64);
                if self.has_bug("lock-double-acquire") {
                    let _ = self.lock.force_release();
                }
                match self.lock.change("acquire", session, owner, reason, ttl) {
                    Ok(resp) => json!({
                        "ok": resp.ok,
                        "control_lock": resp.control_lock,
                        "epoch": self.lock.control_epoch().unwrap_or(0),
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "message": e.to_string(),
                        "epoch": self.lock.control_epoch().unwrap_or(0),
                    }),
                }
            }
            "lock_release" => {
                let session = req.get("session").and_then(Value::as_str);
                match self.lock.change("release", session, None, None, None) {
                    Ok(resp) => json!({
                        "ok": resp.ok,
                        "control_lock": resp.control_lock,
                        "epoch": self.lock.control_epoch().unwrap_or(0),
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "message": e.to_string(),
                        "epoch": self.lock.control_epoch().unwrap_or(0),
                    }),
                }
            }
            "lock_status" => {
                let session = req.get("session").and_then(Value::as_str);
                let lease = self.lock.status(session).ok().flatten();
                json!({
                    "ok": true,
                    "control_lock": lease,
                    "epoch": self.lock.control_epoch().unwrap_or(0),
                    "estopped": self.lock.is_estopped(),
                })
            }
            "lock_check_admitted" => {
                let session = req.get("session").and_then(Value::as_str);
                match self.lock.check_admitted(session) {
                    Ok(()) => json!({ "ok": true }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "lock_check_epoch" => {
                let cmd_epoch = req
                    .get("command_epoch")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                match self.lock.check_epoch(cmd_epoch) {
                    Ok(()) => {
                        json!({ "ok": true, "current_epoch": self.lock.control_epoch().unwrap_or(0) })
                    }
                    Err(e) => {
                        json!({ "ok": false, "error": e.code(), "current_epoch": self.lock.control_epoch().unwrap_or(0) })
                    }
                }
            }
            "estop_trigger" => {
                let reason = req
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("tear estop");
                match self.lock.trigger_estop(reason) {
                    Ok(st) => json!({ "ok": true, "estop": st }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "estop_clear" => match self.lock.clear_estop() {
                Ok(st) => json!({ "ok": true, "estop": st }),
                Err(e) => json!({ "ok": false, "error": e.code() }),
            },
            "taint_mark" => {
                let reason = req
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("transport timeout");
                let entry = self.journal.record(
                    "tap",
                    None,
                    ActionEffect::Unknown,
                    reason,
                    Some("TIMEOUT".into()),
                    None,
                );
                let st = self.taint.mark_tainted(reason, Some(entry.id));
                json!({ "ok": true, "state": st, "journal_len": self.journal.len() })
            }
            "taint_observe" => {
                let obs_id = req.get("obs_id").and_then(Value::as_str).unwrap_or("obs-1");
                self.taint.record_fresh_observe(obs_id);
                json!({ "ok": true, "state": self.taint.state() })
            }
            "taint_clear" => {
                let force = req.get("force").and_then(Value::as_bool).unwrap_or(false)
                    || self.has_bug("taint-skip-observe");
                match self.taint.clear_taint(force) {
                    Ok(st) => json!({ "ok": true, "state": st }),
                    Err(e) => {
                        json!({ "ok": false, "error": e.code(), "state": self.taint.state() })
                    }
                }
            }
            "taint_check_mutate" => match self.taint.check_mutating_allowed("tap") {
                Ok(()) => json!({ "ok": true, "tainted": self.taint.is_tainted() }),
                Err(e) => {
                    json!({ "ok": false, "error": e.code(), "tainted": self.taint.is_tainted() })
                }
            },
            "taint_corrupt_disk" => {
                let path = self.runtime_dir.join(SESSION_TAINT_FILENAME);
                let _ = std::fs::write(&path, b"{corrupt json");
                let reloaded = TaintTracker::new().with_disk_path(path);
                let tainted = reloaded.is_tainted();
                let mutate_blocked = reloaded.check_mutating_allowed("tap").is_err();
                self.taint = reloaded;
                json!({
                    "ok": true,
                    "tainted": tainted,
                    "mutate_blocked": mutate_blocked,
                })
            }
            "quarantine_mark" => {
                let udid = req.get("udid").and_then(Value::as_str).unwrap_or("DEV-1");
                let reason = req
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("stuck touch");
                match self.quarantine.mark_quarantined(udid, reason) {
                    Ok(rec) => json!({ "ok": true, "record": rec }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "quarantine_check" => {
                let udid = req.get("udid").and_then(Value::as_str).unwrap_or("DEV-1");
                // Fresh instance simulates cross-process restart!
                let fresh = HIDInputQuarantine::new(self.quarantine.root_dir().to_path_buf());
                match fresh.check_quarantine(udid) {
                    Ok(()) => json!({ "ok": true, "quarantined": false }),
                    Err(e) => json!({ "ok": false, "quarantined": true, "error": e.code() }),
                }
            }
            "quarantine_clear" => {
                let udid = req.get("udid").and_then(Value::as_str).unwrap_or("DEV-1");
                match self.quarantine.clear_quarantine(udid) {
                    Ok(removed) => json!({ "ok": true, "removed": removed }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "quarantine_corrupt" => {
                let udid = req.get("udid").and_then(Value::as_str).unwrap_or("DEV-1");
                let path = self.quarantine.quarantine_path(udid);
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&path, b"{not valid json");
                let fresh = HIDInputQuarantine::new(self.quarantine.root_dir().to_path_buf());
                match fresh.check_quarantine(udid) {
                    Ok(()) => json!({ "ok": true, "quarantined": false }),
                    Err(e) => json!({ "ok": false, "quarantined": true, "error": e.code() }),
                }
            }
            "idemp_act" => {
                let req_id = req
                    .get("request_id")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let action = req
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("home")
                    .to_string();
                let effective_id = if self.has_bug("idemp-redispatch") {
                    None
                } else {
                    req_id
                };
                let before = self.mock_backend.actions.lock().await.len();
                let res = self
                    .client
                    .act(&PhoneAction {
                        action: Some(action),
                        request_id: effective_id,
                        ..Default::default()
                    })
                    .await;
                let after = self.mock_backend.actions.lock().await.len();
                match res {
                    Ok(val) => json!({
                        "ok": true,
                        "dispatched_delta": after.saturating_sub(before),
                        "total_dispatched": after,
                        "replayed": val.get("idempotent_replay").and_then(Value::as_bool).unwrap_or(false),
                        "response": val,
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "dispatched_delta": after.saturating_sub(before),
                        "total_dispatched": after,
                    }),
                }
            }
            "idemp_ring_insert" => {
                let key = req.get("key").and_then(Value::as_str).unwrap_or("k0");
                let val = req.get("value").cloned().unwrap_or(json!(1));
                self.idemp_ring.insert(key, val);
                json!({ "ok": true, "len": self.idemp_ring.len() })
            }
            "idemp_ring_get" => {
                let key = req.get("key").and_then(Value::as_str).unwrap_or("k0");
                json!({
                    "ok": true,
                    "found": self.idemp_ring.contains(key),
                    "value": self.idemp_ring.get(key).cloned(),
                    "len": self.idemp_ring.len(),
                })
            }
            "canvas_observe" => {
                let raw_devs: Vec<String> = req
                    .get("devices")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        vec![
                            "iphone=ios:00008140-DEV1".into(),
                            "ipad=ios:00008140-DEV2".into(),
                        ]
                    });
                let devices = match parse_canvas_device_specs(&raw_devs, CanvasPlatform::Ios) {
                    Ok(d) => d,
                    Err(e) => return json!({ "ok": false, "error": e.code() }),
                };
                match self
                    .canvas
                    .observe(&CanvasObserveOptions {
                        devices,
                        tile_max_dim: Some(128),
                        include_image: false,
                        include_lucy_vd_events: true,
                        elements_mode: Some("ax".into()),
                        ..Default::default()
                    })
                    .await
                {
                    Ok(obs) => serde_json::to_value(obs).unwrap_or_else(|_| json!({ "ok": false })),
                    Err(e) => json!({ "ok": false, "error": e.code(), "message": e.to_string() }),
                }
            }
            "canvas_act" => {
                let raw_devs: Vec<String> = req
                    .get("devices")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        vec![
                            "iphone=ios:00008140-DEV1".into(),
                            "ipad=ios:00008140-DEV2".into(),
                        ]
                    });
                let devices = match parse_canvas_device_specs(&raw_devs, CanvasPlatform::Ios) {
                    Ok(d) => d,
                    Err(e) => return json!({ "ok": false, "error": e.code() }),
                };
                let actions: Vec<CanvasActionItem> = req
                    .get("actions")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                match self
                    .canvas
                    .act(&CanvasActRequest {
                        devices,
                        actions,
                        ..Default::default()
                    })
                    .await
                {
                    Ok(rep) => serde_json::to_value(rep).unwrap_or_else(|_| json!({ "ok": false })),
                    Err(e) => json!({ "ok": false, "error": e.code(), "message": e.to_string() }),
                }
            }
            "canvas_parse_ref" => {
                let raw = req.get("raw").and_then(Value::as_str).unwrap_or("");
                match CanvasRef::parse(raw) {
                    Ok(parsed) => json!({
                        "ok": true,
                        "element_index": parsed.element_index,
                        "device_ref": parsed.device_ref(),
                        "target": parsed.target,
                    }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "canvas_project_bounds" => {
                let tile_sizes: Vec<(u32, u32)> = req
                    .get("tile_sizes")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| {
                                let pair = p.as_array()?;
                                Some((
                                    pair.first()?.as_u64()? as u32,
                                    pair.get(1)?.as_u64()? as u32,
                                ))
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![(393, 852)]);
                let mode = req
                    .get("mode")
                    .and_then(Value::as_str)
                    .and_then(CanvasLayoutMode::parse)
                    .unwrap_or(CanvasLayoutMode::Auto);
                let max_dim = req.get("max_dim").and_then(Value::as_u64).unwrap_or(720) as u32;
                let (layout, rects) =
                    compute_canvas_layout(&tile_sizes, mode, None, max_dim, 16, 36);
                let b = CanvasRect {
                    x: req.get("x").and_then(Value::as_i64).unwrap_or(0) as i32,
                    y: req.get("y").and_then(Value::as_i64).unwrap_or(0) as i32,
                    width: req.get("w").and_then(Value::as_i64).unwrap_or(10) as i32,
                    height: req.get("h").and_then(Value::as_i64).unwrap_or(10) as i32,
                };
                let (dw, dh) = tile_sizes.first().copied().unwrap_or((393, 852));
                let projected = rects
                    .first()
                    .map(|r| project_bounds_to_canvas(b, dw, dh, r));
                json!({
                    "ok": true,
                    "layout": layout,
                    "rects": rects,
                    "projected": projected,
                })
            }
            "snapshot" => json!({
                "ok": true,
                "epoch": self.lock.control_epoch().unwrap_or(0),
                "estopped": self.lock.is_estopped(),
                "lock": self.lock.status(None).ok().flatten(),
                "tainted": self.taint.is_tainted(),
                "observed_since_taint": self.taint.state().observed_since_taint,
                "journal_len": self.journal.len(),
                "idemp_ring_len": self.idemp_ring.len(),
                "dispatched_actions": self.mock_backend.actions.lock().await.len(),
            }),
            other => json!({ "ok": false, "error": "UNKNOWN_OP", "op": other }),
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut state = HarnessState::new(None);
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => state.handle(req).await,
            Err(e) => json!({ "ok": false, "error": "BAD_JSON", "message": e.to_string() }),
        };
        let encoded = serde_json::to_string(&resp).unwrap_or_else(|_| r#"{"ok":false}"#.into());
        if writeln!(stdout, "{encoded}").is_err() || stdout.flush().is_err() {
            break;
        }
    }
}
