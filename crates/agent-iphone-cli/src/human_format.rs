//! Compact human-readable terminal renderer (`--human`, `--lang en|ko`).
//!
//! Keeps JSON as the default output contract for scripts and agents while offering
//! clean, scannable UTF-8 summaries for operators inspecting `observe`, `models`,
//! `doctor`, `canvas`, `status`, `devices`, and errors.

use agent_iphone_core::CoreError;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    En,
    Ko,
}

impl Lang {
    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.starts_with("ko") {
            Ok(Self::Ko)
        } else if trimmed.starts_with("en") || trimmed.is_empty() {
            Ok(Self::En)
        } else {
            Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported --lang {raw:?}; expected 'en' or 'ko'."),
            ))
        }
    }

    fn t<'a>(self, en: &'a str, ko: &'a str) -> &'a str {
        match self {
            Self::En => en,
            Self::Ko => ko,
        }
    }
}

/// Format a CLI JSON payload for human terminals (`--human`).
pub fn format_human_payload(cmd_tag: &str, val: &Value, lang: Lang) -> String {
    match cmd_tag {
        "observe" => format_observe(val, lang),
        "models" => format_models(val, lang),
        "doctor" => format_doctor(val, lang),
        "canvas" => format_canvas(val, lang),
        "status" => format_status(val, lang),
        "devices" => format_devices(val, lang),
        _ => format_generic(cmd_tag, val, lang),
    }
}

/// Format a [`CoreError`] concisely with localized guidance.
pub fn format_human_error(err: &CoreError, lang: Lang) -> String {
    let env = err.to_json_envelope();
    let code = env
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or("INTERNAL");
    let message = env
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("unknown error");
    let hint = env.get("hint").and_then(Value::as_str);

    if code == agent_iphone_core::AGENT_STOP_CONFIRMATION_REQUIRED_CODE && lang == Lang::Ko {
        let cmd = env
            .get("details")
            .and_then(|d| d.get("command"))
            .and_then(Value::as_str)
            .unwrap_or("stop");
        let reason_missing = env
            .get("details")
            .and_then(|d| d.get("reason_missing"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let flag = agent_iphone_core::DANGEROUSLY_ALLOW_AGENT_STOP_FLAG;
        if reason_missing {
            return format!(
                "[오류] {code}: `agent-iphone {cmd} {flag}` 실행에는 비어 있지 않은 `--reason` 사유가 필수입니다.\n  해결 방법: 작업을 마치려는 경우 `{cmd}` 대신 `agent-iphone lock release` 또는 `agent-iphone daemon sleep`을 사용하세요. 영구 잠금이 꼭 필요하다면 `agent-iphone {cmd} {flag} --reason \"<잠금 사유>\"` 형식으로 다시 실행하세요."
            );
        }
        let reason = env
            .get("details")
            .and_then(|d| d.get("detection_reason"))
            .and_then(Value::as_str)
            .unwrap_or("에이전트 또는 비대화형 셸 감지");
        return format!(
            "[오류] {code}: 경고 — 에이전트/비대화형 환경에서 `agent-iphone {cmd}` 실행이 감지되어 차단했습니다 (감지 사유: {reason}). `{cmd}`는 사람이 독립된 로컬 대화형 터미널에서 `agent-iphone resume`을 실행하기 전까지 모든 AI 제어를 영구 잠급니다 (anti-self-approval 및 운영자 TTY 검증 적용).\n  해결 방법: 작업을 마치거나 제어를 반납하려는 경우 `{cmd}`를 실행하지 말고 `agent-iphone lock release` 또는 `agent-iphone daemon sleep`을 사용하세요. 사용자가 명시적으로 영구 잠금을 요청한 경우에만 `agent-iphone {cmd} {flag} --reason \"<잠금 사유>\"`로 다시 실행하세요."
        );
    }

    let mut out = format!("[{}] {}: {}", lang.t("ERROR", "오류"), code, message);
    if code == "CONTROL_DISABLED" && lang == Lang::Ko {
        let gate = env
            .get("details")
            .and_then(|d| d.get("gate"))
            .and_then(Value::as_str);
        let ko_hint = match gate {
            Some("daemon_only") => {
                "제어 권한은 데몬과 CLI 양쪽 경계에서 모두 확인합니다. CLI에는 `--allow-control`을 전달했지만 실행 중인 데몬이 읽기 전용으로 시작되었습니다. `agent-iphone daemon stop && agent-iphone --allow-control daemon start --detach`로 데몬을 재시작하거나, 이번 명령만 `--no-daemon`으로 우회하세요."
            }
            Some("client_only") => {
                "제어 권한은 데몬과 CLI 양쪽 경계에서 모두 확인합니다. 실행 중인 데몬에는 이미 제어 권한이 켜져 있지만 이번 CLI 호출이 읽기 전용입니다. 이 명령에 `--allow-control`을 추가하거나 `AGENT_IPHONE_ALLOW_CONTROL=1`을 설정하세요."
            }
            Some("both") => {
                "제어 권한은 데몬과 CLI 양쪽 경계에서 모두 확인하며 현재 둘 다 읽기 전용입니다. `agent-iphone daemon stop && agent-iphone --allow-control daemon start --detach`로 데몬을 재시작하고, 제어 명령에도 `--allow-control`(또는 `AGENT_IPHONE_ALLOW_CONTROL=1`)을 함께 전달하세요."
            }
            Some("client_no_daemon") | None => {
                "`--allow-control` 플래그를 추가하거나 `AGENT_IPHONE_ALLOW_CONTROL=1`을 설정하세요. 백그라운드 데몬을 사용할 때는 데몬 시작과 제어 CLI 호출 양쪽 모두 `--allow-control`이 필요합니다."
            }
            Some(_) => hint.unwrap_or(
                "`--allow-control` 플래그를 추가하거나 `AGENT_IPHONE_ALLOW_CONTROL=1`을 설정하세요.",
            ),
        };
        out.push_str(&format!("\n  해결 방법: {ko_hint}"));
    } else if let Some(h) = hint {
        out.push_str(&format!("\n  {}: {}", lang.t("Hint", "해결 방법"), h));
    } else if code == "CONTROL_DISABLED" {
        out.push_str(&format!(
            "\n  {}: {}",
            lang.t("Hint", "해결 방법"),
            lang.t(
                "Pass --allow-control or set AGENT_IPHONE_ALLOW_CONTROL=1 (both the daemon and mutating CLI calls require it).",
                "--allow-control 플래그를 추가하거나 AGENT_IPHONE_ALLOW_CONTROL=1을 설정하세요.",
            )
        ));
    }
    out
}

fn format_switch_value(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => "ON".to_string(),
        "0" | "off" | "false" => "OFF".to_string(),
        other => other.to_string(),
    }
}

fn format_observe(val: &Value, lang: Lang) -> String {
    let mut lines = Vec::new();
    let obs_id = val
        .get("observation_id")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let engine = val
        .get("elements_engine")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let count = val
        .get("element_count")
        .and_then(Value::as_u64)
        .or_else(|| {
            val.get("elements")
                .and_then(Value::as_array)
                .map(|a| a.len() as u64)
        })
        .unwrap_or(0);
    let geom_str = val
        .get("geometry")
        .map(|g| {
            let w = g.get("width").and_then(Value::as_u64).unwrap_or(0);
            let h = g.get("height").and_then(Value::as_u64).unwrap_or(0);
            let ori = g
                .get("orientation")
                .and_then(Value::as_str)
                .unwrap_or("portrait");
            format!("{w}x{h} {ori}")
        })
        .unwrap_or_else(|| "-".to_string());

    lines.push(format!(
        "{}: {} ({}, {}: {}, {}: {})",
        lang.t("Observation", "화면 관측"),
        obs_id,
        geom_str,
        lang.t("engine", "엔진"),
        engine,
        lang.t("elements", "요소"),
        count
    ));
    if let Some(path) = val.get("screenshot_path").and_then(Value::as_str) {
        lines.push(format!("  {}: {}", lang.t("Screenshot", "스크린샷"), path));
    }
    if let Some(elements) = val.get("elements").and_then(Value::as_array) {
        for el in elements.iter().take(60) {
            let r = el.get("ref").and_then(Value::as_str).unwrap_or("@e?");
            let role = el.get("role").and_then(Value::as_str).unwrap_or("text");
            let label = el.get("label").and_then(Value::as_str).unwrap_or("");
            let val_str = el
                .get("value")
                .and_then(Value::as_str)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| {
                    if role.eq_ignore_ascii_case("switch") {
                        format!(" value={}", format_switch_value(s))
                    } else {
                        format!(" value={s:?}")
                    }
                })
                .unwrap_or_default();
            let src = el
                .get("source")
                .and_then(Value::as_str)
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            lines.push(format!("  {r:<5} [{role}] {label:?}{val_str}{src}"));
        }
        if elements.len() > 60 {
            lines.push(format!(
                "  ... +{} {}",
                elements.len() - 60,
                lang.t("more elements", "개 추가 요소")
            ));
        }
    }
    if let Some(warns) = val.get("warnings").and_then(Value::as_array) {
        for w in warns.iter().filter_map(Value::as_str) {
            lines.push(format!("  [{}] {w}", lang.t("WARN", "경고")));
        }
    }
    lines.join("\n")
}

fn format_models(val: &Value, lang: Lang) -> String {
    let mut lines = Vec::new();
    let ok = val.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let action = val
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    let dir = val.get("cache_dir").and_then(Value::as_str).unwrap_or("-");
    lines.push(format!(
        "{} [{}] {} ({}: {})",
        lang.t("Vision Models", "비전 모델"),
        action,
        if ok {
            "OK"
        } else {
            lang.t("NEEDS ATTENTION", "점검 필요")
        },
        lang.t("dir", "경로"),
        dir
    ));
    if let Some(summary) = val.get("summary").and_then(Value::as_str) {
        lines.push(format!("  {summary}"));
    }
    if let Some(artifacts) = val.get("artifacts").and_then(Value::as_array) {
        lines.push(format!("  {}:", lang.t("Artifacts", "아티팩트")));
        for a in artifacts {
            let fname = a.get("filename").and_then(Value::as_str).unwrap_or("-");
            let status = a.get("verification").and_then(Value::as_str).unwrap_or(
                if a.get("present").and_then(Value::as_bool).unwrap_or(false) {
                    "present"
                } else {
                    "missing"
                },
            );
            let size = a
                .get("size_bytes")
                .and_then(Value::as_u64)
                .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                .unwrap_or_else(|| "-".to_string());
            let variant = a
                .get("detected_variant")
                .and_then(Value::as_str)
                .map(|v| format!(" [{v}]"))
                .unwrap_or_default();
            lines.push(format!("    - {fname:<28} {status:<10} {size:>8}{variant}"));
        }
    }
    if let Some(auto_ready) = val
        .get("aether_auto_routing_ready")
        .and_then(Value::as_bool)
    {
        lines.push(format!(
            "  {}: {}",
            lang.t("Aether dual-slot routing", "Aether 듀얼 슬롯 자동 라우팅"),
            if auto_ready {
                lang.t("READY", "준비 완료")
            } else {
                lang.t("INCOMPLETE", "미설치/부분 설치")
            }
        ));
    }
    if let Some(next) = val
        .get("next_step")
        .or_else(|| val.get("hint"))
        .and_then(Value::as_str)
    {
        lines.push(format!("  {}: {next}", lang.t("Next", "다음 단계")));
    }
    lines.join("\n")
}

fn format_doctor(val: &Value, lang: Lang) -> String {
    let mut lines = Vec::new();
    let ok = val.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let platform = val.get("platform").and_then(Value::as_str).unwrap_or("ios");
    lines.push(format!(
        "{} ({platform}): {}",
        lang.t("Doctor", "환경 진단"),
        if ok {
            lang.t("ALL CHECKS PASSED", "모든 항목 정상")
        } else {
            lang.t("ISSUES FOUND", "문제 발견")
        }
    ));
    if let Some(checks) = val.get("checks").and_then(Value::as_object) {
        if let Some(ocr) = checks.get("ocr") {
            let eng = ocr
                .get("active_engine")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let onnx_ok = ocr
                .get("onnx_available")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            lines.push(format!(
                "  OCR: {eng} (ONNX: {})",
                if onnx_ok { "ready" } else { "not cached" }
            ));
        }
        if let Some(det) = checks.get("vision_detector") {
            let active = det
                .get("active_detector")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let routing = det
                .get("aether_auto_routing_ready")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            lines.push(format!(
                "  {}: {active} ({}: {})",
                lang.t("UI Detector", "UI 감지기"),
                lang.t("dual-slot", "듀얼 슬롯"),
                if routing {
                    lang.t("ready", "준비됨")
                } else {
                    lang.t("missing", "미설치")
                }
            ));
        }
        if let Some(mux) = checks.get("mux") {
            let mode = mux.get("mode").and_then(Value::as_str).unwrap_or("-");
            let ep = mux.get("endpoint").and_then(Value::as_str).unwrap_or("-");
            lines.push(format!("  USB Mux: {mode} ({ep})"));
        }
        if let Some(devs) = checks.get("discovered_devices").and_then(Value::as_array) {
            lines.push(format!(
                "  {}: {}",
                lang.t("Discovered devices", "감지된 기기"),
                devs.len()
            ));
        }
    }
    if let Some(warns) = val.get("warnings").and_then(Value::as_array) {
        for w in warns.iter().filter_map(Value::as_str) {
            lines.push(format!("  [{}] {w}", lang.t("WARN", "경고")));
        }
    }
    if let Some(failed) = val.get("failed_checks").and_then(Value::as_array) {
        let names: Vec<&str> = failed.iter().filter_map(Value::as_str).collect();
        if !names.is_empty() {
            lines.push(format!(
                "  {}: {}",
                lang.t("Failed checks", "실패 항목"),
                names.join(", ")
            ));
        }
    }
    lines.join("\n")
}

fn format_canvas(val: &Value, lang: Lang) -> String {
    let mut lines = Vec::new();
    let ok = val.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let layout = val.get("layout").and_then(Value::as_str).unwrap_or("auto");
    lines.push(format!(
        "{} ({layout}): {}",
        lang.t("Multi-Device Canvas", "멀티 기기 캔버스"),
        if ok {
            "OK"
        } else {
            lang.t("DEGRADED/ERROR", "오류/부분 실패")
        }
    ));
    if let Some(tiles) = val.get("tiles").and_then(Value::as_array) {
        for tile in tiles {
            let alias = tile
                .get("alias")
                .or_else(|| tile.get("device_id"))
                .and_then(Value::as_str)
                .unwrap_or("device");
            let plat = tile.get("platform").and_then(Value::as_str).unwrap_or("-");
            let status = if tile.get("ok").and_then(Value::as_bool).unwrap_or(true) {
                "OK"
            } else {
                "ERR"
            };
            let latency = tile
                .get("latency_ms")
                .and_then(Value::as_u64)
                .map(|ms| format!(" {ms}ms"))
                .unwrap_or_default();
            let err = tile
                .get("error")
                .and_then(Value::as_str)
                .map(|e| format!(" — {e}"))
                .unwrap_or_default();
            lines.push(format!(
                "  - {alias:<12} [{plat:<8}] {status}{latency}{err}"
            ));
        }
    } else if let Some(results) = val.get("results").and_then(Value::as_array) {
        for item in results {
            let dev = item
                .get("device")
                .or_else(|| item.get("device_id"))
                .and_then(Value::as_str)
                .unwrap_or("device");
            let outcome = item
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            lines.push(format!("  - {dev:<12} outcome={outcome}"));
        }
    }
    lines.join("\n")
}

fn format_status(val: &Value, lang: Lang) -> String {
    let mut lines = Vec::new();
    let product_type = val
        .get("product_type")
        .or_else(|| val.get("device").and_then(|d| d.get("product_type")))
        .and_then(Value::as_str);
    let device_class = val
        .get("device_class")
        .or_else(|| val.get("device").and_then(|d| d.get("device_class")))
        .and_then(Value::as_str);
    let is_ipad = device_class.is_some_and(|c| c.to_ascii_lowercase().contains("pad"))
        || product_type.is_some_and(|p| p.starts_with("iPad"));
    let os_label = if is_ipad { "iPadOS" } else { "iOS" };
    let default_name = match (is_ipad, product_type) {
        (true, Some(pt)) => format!("iPad ({pt})"),
        (true, None) => "iPad".to_string(),
        (false, Some(pt)) => format!("iPhone ({pt})"),
        (false, None) => "iPhone".to_string(),
    };
    let name = val
        .get("device_name")
        .or_else(|| val.get("name"))
        .or_else(|| val.get("device").and_then(|d| d.get("device_name")))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .unwrap_or(default_name);
    let ios = val
        .get("ios_version")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let udid = val.get("udid").and_then(Value::as_str).unwrap_or("-");
    let locked = match val.get("locked").and_then(Value::as_bool) {
        Some(true) => lang.t("LOCKED", "잠김"),
        Some(false) => lang.t("UNLOCKED", "잠금 해제"),
        None => lang.t("UNKNOWN", "확인 불가"),
    };
    lines.push(format!(
        "{}: {} ({} {}, UDID: {}, {}: {})",
        lang.t("Device", "기기"),
        name,
        os_label,
        ios,
        udid,
        lang.t("state", "상태"),
        locked
    ));
    lines.join("\n")
}

fn format_devices(val: &Value, lang: Lang) -> String {
    let mut lines = Vec::new();
    let devs = val
        .get("devices")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    lines.push(format!(
        "{}: {}",
        lang.t("Connected / Saved Devices", "연결 및 저장된 기기"),
        devs.len()
    ));
    for d in &devs {
        let udid = d.get("udid").and_then(Value::as_str).unwrap_or("-");
        let name = d.get("name").and_then(Value::as_str).unwrap_or("iPhone");
        let transport = d.get("transport").and_then(Value::as_str).unwrap_or("-");
        lines.push(format!("  - {name} ({udid}) [{transport}]"));
    }
    lines.join("\n")
}

fn format_generic(cmd_tag: &str, val: &Value, lang: Lang) -> String {
    let ok = val.get("ok").and_then(Value::as_bool).unwrap_or(true);
    let mut out = format!(
        "{} [{}]: {}",
        lang.t("Result", "결과"),
        cmd_tag,
        if ok { "OK" } else { lang.t("FAILED", "실패") }
    );
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if matches!(k.as_str(), "ok" | "image_base64" | "elements" | "tools") {
                continue;
            }
            let summary = match v {
                Value::String(s) => s.clone(),
                Value::Bool(b) => b.to_string(),
                Value::Number(n) => n.to_string(),
                Value::Array(a) => format!("{} item(s)", a.len()),
                Value::Object(m) => format!("{} field(s)", m.len()),
                Value::Null => "null".to_string(),
            };
            out.push_str(&format!("\n  {k}: {summary}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_formatter_renders_models_doctor_observe_switches_and_canvas_in_en_and_ko() {
        let obs = serde_json::json!({
            "ok": true,
            "observation_id": "obs_42",
            "elements_engine": "aether_ui_detect",
            "element_count": 2,
            "screenshot_path": "/tmp/obs.png",
            "geometry": { "width": 1179, "height": 2556, "orientation": "portrait" },
            "elements": [
                { "ref": "@e1", "role": "switch", "label": "Wi-Fi", "value": "1", "source": "aether" },
                { "ref": "@e2", "role": "switch", "label": "Bluetooth", "value": "0", "source": "aether" }
            ]
        });
        let en_obs = format_human_payload("observe", &obs, Lang::En);
        let ko_obs = format_human_payload("observe", &obs, Lang::Ko);
        assert!(en_obs.contains("Observation: obs_42"));
        assert!(en_obs.contains("value=ON"));
        assert!(en_obs.contains("value=OFF"));
        assert!(!en_obs.contains('{'));
        assert!(ko_obs.contains("화면 관측: obs_42"));
        assert!(ko_obs.contains("value=ON"));

        let models = serde_json::json!({
            "ok": true,
            "action": "status",
            "cache_dir": "/tmp/models",
            "aether_auto_routing_ready": true,
            "artifacts": [
                { "filename": "aether_ui_detect.onnx", "present": true, "size_bytes": 12900000, "verification": "verified", "detected_variant": "nano" }
            ]
        });
        let en_m = format_human_payload("models", &models, Lang::En);
        let ko_m = format_human_payload("models", &models, Lang::Ko);
        assert!(en_m.contains("aether_ui_detect.onnx"));
        assert!(en_m.contains("[nano]"));
        assert!(ko_m.contains("준비 완료"));

        let canvas = serde_json::json!({
            "ok": true,
            "layout": "grid",
            "tiles": [
                { "alias": "iphone", "platform": "ios", "ok": true, "latency_ms": 120 },
                { "alias": "pixel", "platform": "android", "ok": false, "error": "offline" }
            ]
        });
        let en_c = format_human_payload("canvas", &canvas, Lang::En);
        let ko_c = format_human_payload("canvas", &canvas, Lang::Ko);
        assert!(en_c.contains("iphone") && en_c.contains("120ms"));
        assert!(ko_c.contains("멀티 기기 캔버스") && ko_c.contains("offline"));

        let doctor = serde_json::json!({
            "ok": true,
            "platform": "ios",
            "checks": {
                "ocr": { "active_engine": "onnx", "onnx_available": true },
                "vision_detector": { "active_detector": "aether-nano-v1", "aether_auto_routing_ready": false }
            },
            "warnings": ["Run `agent-iphone models download-aether`"]
        });
        let en_d = format_human_payload("doctor", &doctor, Lang::En);
        let ko_d = format_human_payload("doctor", &doctor, Lang::Ko);
        assert!(en_d.contains("aether-nano-v1"));
        assert!(ko_d.contains("환경 진단") && ko_d.contains("경고"));

        let ipad_status = serde_json::json!({
            "ok": true,
            "device_name": null,
            "device_class": "ipad",
            "product_type": "iPad13,1",
            "ios_version": "27.2.1",
            "udid": "00008101-TEST",
            "locked": null
        });
        let en_s = format_human_payload("status", &ipad_status, Lang::En);
        assert!(en_s.contains("iPad (iPad13,1)"), "got: {en_s}");
        assert!(en_s.contains("iPadOS 27.2.1"), "got: {en_s}");

        let det = agent_iphone_core::AgentCallerDetection {
            signal: "ancestor_process".into(),
            reason: "AI agent / MCP ancestor process detected: hermes (pid=42, exe=hermes)".into(),
            detail: Some("hermes".into()),
        };
        let stop_err = agent_iphone_core::build_agent_stop_confirmation_error("stop", &det);
        let en_err = format_human_error(&stop_err, Lang::En);
        let ko_err = format_human_error(&stop_err, Lang::Ko);
        assert!(en_err.contains("AGENT_STOP_CONFIRMATION_REQUIRED"));
        assert!(en_err.contains("--dangerously-allow-agent-stop"));
        assert!(en_err.contains("agent-iphone lock release"));
        assert!(ko_err.contains("AGENT_STOP_CONFIRMATION_REQUIRED"));
        assert!(ko_err.contains("--dangerously-allow-agent-stop --reason"));
        assert!(ko_err.contains("agent-iphone resume"));
        assert!(ko_err.contains("agent-iphone lock release"));

        let mr_err = agent_iphone_core::build_agent_stop_reason_required_error("stop");
        let ko_mr = format_human_error(&mr_err, Lang::Ko);
        assert!(ko_mr.contains("AGENT_STOP_CONFIRMATION_REQUIRED"));
        assert!(ko_mr.contains("--reason"));

        for (gate, expected_ko) in [
            ("daemon_only", "실행 중인 데몬이 읽기 전용"),
            ("client_only", "데몬에는 이미 제어 권한이 켜져"),
            ("both", "현재 둘 다 읽기 전용"),
            ("client_no_daemon", "양쪽 모두 `--allow-control`"),
        ] {
            let err = CoreError::with_details(
                "CONTROL_DISABLED",
                "blocked",
                Some("English hint".into()),
                serde_json::json!({ "gate": gate }),
            );
            let ko_out = format_human_error(&err, Lang::Ko);
            assert!(
                ko_out.contains(expected_ko),
                "gate={gate} expected {expected_ko:?}, got: {ko_out}"
            );
            let en_out = format_human_error(&err, Lang::En);
            assert!(en_out.contains("English hint"));
        }
    }
}
