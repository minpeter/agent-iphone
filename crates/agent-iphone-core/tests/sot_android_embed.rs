//! Integration test proving `agent-iphone-core` is a clean, platform-neutral SoT:
//!
//! A non-iOS backend (here a synthetic `android` backend mirroring future `agent-android`)
//! implements `PhoneBackend` and immediately inherits `PhoneClient`, AX `Selector`,
//! `ControlPolicy`, `ControlLock`, `batch` templating, `observe` SoM/inline JPEG,
//! and embedded QuickJS Code Mode (`phone.*`) with 1:1 JSON contract parity.

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use agent_iphone_core::{
    AppInfoEntry, AxAppInfo, AxElement, AxRect, AxScreen, ControlPolicy, DeviceClass,
    DiscoveredDevice, FileDomain, FileTransport, HardwareButton, IconEntry, ObserveOptions,
    Orientation, PhoneAction, PhoneBackend, PhoneClient, PhysicalDeviceInfo, RecordingStatus,
    ScriptRunOptions, SyslogEntry, SyslogFilter, SyslogStatus, TransportKind, run_script,
};
use async_trait::async_trait;
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{Map, Value};
use tokio::sync::Mutex;

struct SyntheticAndroidBackend {
    taps: Arc<Mutex<Vec<(u16, u16)>>>,
    typed: Arc<Mutex<Vec<String>>>,
}

impl SyntheticAndroidBackend {
    fn new() -> Self {
        Self {
            taps: Arc::new(Mutex::new(Vec::new())),
            typed: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl PhoneBackend for SyntheticAndroidBackend {
    fn platform(&self) -> &'static str {
        "android"
    }

    fn is_mock(&self) -> bool {
        true
    }

    async fn list_devices(&self) -> agent_iphone_core::CoreResult<Vec<DiscoveredDevice>> {
        Ok(vec![DiscoveredDevice {
            udid: "emulator-5554".into(),
            connection_type: "ADB".into(),
            transport: TransportKind::Usb,
            name: Some("Pixel 9 Pro".into()),
            product_type: Some("Android".into()),
            ios_version: Some("16".into()),
            address: None,
            port: None,
            paired: true,
        }])
    }

    async fn status(&self) -> agent_iphone_core::CoreResult<PhysicalDeviceInfo> {
        Ok(PhysicalDeviceInfo {
            connected: true,
            udid: "emulator-5554".into(),
            device_name: Some("Pixel 9 Pro".into()),
            product_type: Some("Android".into()),
            device_class: DeviceClass::Unknown,
            ios_version: Some("16".into()),
            build_version: Some("BP1A".into()),
            transport: TransportKind::Usb,
            screen_width: Some(1080),
            screen_height: Some(2400),
            point_width: Some(360),
            point_height: Some(800),
            scale: Some(3.0),
            orientation: Orientation::Portrait,
            locked: Some(false),
            lock_state_source: Some("adb_dumpsys".into()),
            warnings: vec![],
            developer_mode_enabled: Some(true),
            ddi_mounted: None,
            rsd_services: vec![],
        })
    }

    async fn screenshot(&self, _jpeg: bool) -> agent_iphone_core::CoreResult<Vec<u8>> {
        let img = RgbImage::from_pixel(360, 800, Rgb([245, 245, 250]));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        Ok(cur.into_inner())
    }

    async fn list_apps(
        &self,
        _h: bool,
        _i: bool,
        _q: Option<&str>,
    ) -> agent_iphone_core::CoreResult<Vec<AppInfoEntry>> {
        Ok(vec![AppInfoEntry {
            bundle_id: "com.android.settings".into(),
            name: "Settings".into(),
            version: Some("16".into()),
            bundle_version: None,
            is_removable: false,
            is_first_party: true,
            is_developer_app: false,
            is_hidden: false,
            is_internal: false,
        }])
    }

    async fn launch_app(
        &self,
        _b: &str,
        _a: &[String],
        _k: bool,
        _e: Option<&HashMap<String, String>>,
    ) -> agent_iphone_core::CoreResult<u32> {
        Ok(9001)
    }

    async fn terminate_app(&self, _b: &str) -> agent_iphone_core::CoreResult<Vec<u32>> {
        Ok(vec![9001])
    }

    async fn icons(&self) -> agent_iphone_core::CoreResult<Vec<IconEntry>> {
        Ok(vec![])
    }

    async fn rotate(&self, direction: &str) -> agent_iphone_core::CoreResult<String> {
        Ok(direction.to_string())
    }

    async fn tap(&self, hx: u16, hy: u16) -> agent_iphone_core::CoreResult<()> {
        self.taps.lock().await.push((hx, hy));
        Ok(())
    }

    async fn double_tap(&self, hx: u16, hy: u16) -> agent_iphone_core::CoreResult<()> {
        self.taps.lock().await.push((hx, hy));
        Ok(())
    }

    async fn long_press(&self, hx: u16, hy: u16, _h: f64) -> agent_iphone_core::CoreResult<()> {
        self.taps.lock().await.push((hx, hy));
        Ok(())
    }

    async fn drag(
        &self,
        _x1: u16,
        _y1: u16,
        _x2: u16,
        _y2: u16,
        _d: f64,
        _s: usize,
    ) -> agent_iphone_core::CoreResult<()> {
        Ok(())
    }

    async fn pinch(
        &self,
        _cx: u16,
        _cy: u16,
        _sc: f64,
        _rot: f64,
        _d: f64,
        _s: usize,
    ) -> agent_iphone_core::CoreResult<()> {
        Ok(())
    }

    async fn type_text(
        &self,
        text: &str,
        _m: &str,
        _c: bool,
        _s: bool,
    ) -> agent_iphone_core::CoreResult<String> {
        self.typed.lock().await.push(text.to_string());
        Ok("adb-ime".into())
    }

    async fn press_key(&self, _k: &str, _c: usize) -> agent_iphone_core::CoreResult<()> {
        Ok(())
    }

    async fn press_button(
        &self,
        _b: HardwareButton,
        _hold_ms: u64,
    ) -> agent_iphone_core::CoreResult<()> {
        Ok(())
    }

    async fn keep_awake_pulse(&self) -> agent_iphone_core::CoreResult<()> {
        Ok(())
    }

    async fn sleep_hid_and_display(&self) -> agent_iphone_core::CoreResult<()> {
        Ok(())
    }

    async fn display_status(&self) -> agent_iphone_core::CoreResult<Value> {
        Ok(serde_json::json!({ "active": false }))
    }

    async fn read_ax(
        &self,
        _m: Option<Duration>,
        _f: bool,
        _o: bool,
        _r: bool,
    ) -> agent_iphone_core::CoreResult<(u64, AxScreen)> {
        Ok((
            1,
            AxScreen {
                width: 360.0,
                height: 800.0,
                apps: vec![AxAppInfo {
                    name: Some("Settings".into()),
                    pid: 9001,
                    bundle_id: Some("com.android.settings".into()),
                }],
                elements: vec![AxElement {
                    id: "and0001".into(),
                    role: "button".into(),
                    label: Some("Network & internet".into()),
                    value: None,
                    identifier: Some("com.android.settings:id/network".into()),
                    hint: None,
                    frame: Some(AxRect {
                        x: 16.0,
                        y: 120.0,
                        w: 328.0,
                        h: 56.0,
                    }),
                    traits: vec!["button".into()],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 1,
                    pid: 9001,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                }],
                element_count: 1,
            },
        ))
    }

    async fn push_file(
        &self,
        _l: &Path,
        _r: &str,
        _d: FileDomain,
        _i: Option<&str>,
        _t: FileTransport,
    ) -> agent_iphone_core::CoreResult<u64> {
        Ok(0)
    }

    async fn pull_file(
        &self,
        _r: &str,
        _l: &Path,
        _o: bool,
        _d: FileDomain,
        _i: Option<&str>,
        _t: FileTransport,
    ) -> agent_iphone_core::CoreResult<u64> {
        Ok(0)
    }

    async fn syslog_start(&self, _p: Option<u32>) -> agent_iphone_core::CoreResult<SyslogStatus> {
        Ok(SyslogStatus {
            running: false,
            buffered_entries: 0,
            buffered_bytes: 0,
            max_entries: 64,
            max_bytes: 1024,
            latest_seq: 0,
            dropped_entries: 0,
        })
    }

    async fn syslog_read(
        &self,
        _f: &SyslogFilter,
    ) -> agent_iphone_core::CoreResult<Vec<SyslogEntry>> {
        Ok(vec![])
    }

    async fn syslog_stop(&self) -> agent_iphone_core::CoreResult<SyslogStatus> {
        self.syslog_start(None).await
    }

    async fn syslog_status(&self) -> agent_iphone_core::CoreResult<SyslogStatus> {
        self.syslog_start(None).await
    }

    async fn record_start(
        &self,
        output_path: PathBuf,
        _d: i64,
        _r: u16,
        _m: Option<f64>,
    ) -> agent_iphone_core::CoreResult<RecordingStatus> {
        Ok(RecordingStatus {
            recording: true,
            output_path: Some(output_path),
            frames: 0,
            keyframes: 0,
            rtp_packets: 0,
            bytes_written: 0,
            width: Some(1080),
            height: Some(2400),
            error: None,
        })
    }

    async fn record_stop(&self) -> agent_iphone_core::CoreResult<RecordingStatus> {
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

    async fn record_status(&self) -> agent_iphone_core::CoreResult<RecordingStatus> {
        self.record_stop().await
    }
}

#[tokio::test]
async fn platform_neutral_android_backend_works_with_core_and_quickjs() {
    let tmp = tempfile::tempdir().unwrap();
    let backend = Arc::new(SyntheticAndroidBackend::new());
    let taps = Arc::clone(&backend.taps);
    let typed = Arc::clone(&backend.typed);

    let mut policy = ControlPolicy::new(true, false);
    policy.min_action_interval_ms = 0.0;
    let client =
        Arc::new(PhoneClient::new(backend, policy).with_runtime_dir(tmp.path().to_path_buf()));

    assert_eq!(client.platform(), "android");
    assert_eq!(client.capabilities().await["platform"], "android");

    let obs = client
        .observe(&ObserveOptions {
            elements_mode: Some("none".into()),
            include_image: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(obs.ok);
    assert_eq!(obs.inline_image.unwrap().mime_type, "image/jpeg");

    // Batch with {{target}} template expansion and AX selector resolution
    let mut batch_args = Map::new();
    batch_args.insert("target".into(), Value::String("Network & internet".into()));
    batch_args.insert("query".into(), Value::String("Wi-Fi 테스트".into()));
    let batch_res = client
        .batch(
            &[
                serde_json::json!({ "action": "tap", "selector": "{{target}}" }),
                serde_json::json!({ "action": "type_text", "text": "{{query}}" }),
            ],
            Some(&batch_args),
            true,
            false,
            None,
            false,
            false,
            false,
            None,
        )
        .await
        .unwrap();
    assert_eq!(batch_res["ok"], true);
    assert_eq!(taps.lock().await.len(), 1);
    assert_eq!(typed.lock().await.as_slice(), &["Wi-Fi 테스트"]);

    // QuickJS Code Mode runs identically on Android backend
    let script_res = run_script(
        Arc::clone(&client),
        r#"
        const st = phone.status();
        const found = phone.find('label~="Network" role=button');
        const tap = phone.tap('label~="Network" role=button');
        ({ udid: st.udid, found: found.count, tap_ok: tap.ok });
        "#
        .to_string(),
        ScriptRunOptions::default(),
    )
    .await
    .unwrap();
    assert!(script_res.ok);
    assert_eq!(script_res.value["udid"], "emulator-5554");
    assert_eq!(script_res.value["found"], 1);
    assert_eq!(script_res.value["tap_ok"], true);

    // Risky-label safety policy works identically on Android backend
    let blocked = client
        .act(&PhoneAction {
            action: Some("tap".into()),
            label: Some("즉시결제".into()),
            x: Some(0.5),
            y: Some(0.5),
            coord_space: Some("normalized".into()),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(blocked.code(), "APPROVAL_REQUIRED");
}
