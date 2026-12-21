//! End-to-end integration tests for strictly opt-in, lock-scoped ultimate trajectory collection.

use std::fs;
use std::path::PathBuf;

use agent_iphone_core::{
    MCP_META_PARAM_KEY, PhoneClient, RpcDispatcher, TrajectoryAnnotationUpdate, TrajectoryConfig,
    annotate_trajectory_session, attach_agent_transcript, list_trajectory_sessions,
};
use serde_json::{Value, json};

#[tokio::test]
async fn default_disabled_client_writes_zero_trajectory_files() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false).with_runtime_dir(rt_dir.path().to_path_buf());

    assert!(!client.trajectory().is_enabled());
    assert!(!client.trajectory_status().enabled);

    let acq = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-session-key-1",
                "owner": "test-agent",
                "reason": "disabled smoke test",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    assert_eq!(acq["ok"], json!(true));

    let obs = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-session-key-1"
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs["ok"], json!(true));

    let rel = client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-session-key-1" }),
        )
        .await
        .unwrap();
    assert_eq!(rel["ok"], json!(true));

    assert_eq!(fs::read_dir(traj_root.path()).unwrap().count(), 0);
    assert!(!rt_dir.path().join("trajectories").exists());
}

#[tokio::test]
async fn enabled_lock_scoped_ultimate_capture_records_artifacts_meta_and_stitched_transcript() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    assert!(client.trajectory().is_enabled());

    // 1. Pre-lock calls MUST NOT create any trajectory session folder.
    let pre_obs = client
        .dispatch("observe", json!({ "include_image": true }))
        .await
        .unwrap();
    assert_eq!(pre_obs["ok"], json!(true));
    assert!(
        list_trajectory_sessions(traj_root.path())
            .unwrap()
            .is_empty(),
        "no session folder may be created before control_lock acquire"
    );

    // 2. Acquire control_lock -> starts a new per-lock trajectory session.
    let acq = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-session-placeholder-ios",
                "owner": "claude-code",
                "reason": "e2e-trajectory-test",
                "ttl": 120
            }),
        )
        .await
        .unwrap();
    assert_eq!(acq["ok"], json!(true));

    let status = client.trajectory_status();
    assert!(status.enabled);
    assert!(status.active);
    let session_dir = PathBuf::from(
        status
            .active_session_dir
            .as_deref()
            .expect("active_session_dir must be populated"),
    );
    assert!(session_dir.exists());

    // 3. Observe with passive MCP `_meta` (stripped before tool execution, preserved in trajectory).
    let obs = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-session-placeholder-ios",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-42",
                    "trace_id": "trace-ios-001"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs["ok"], json!(true));

    // 4. Perform a mutating action under lock.
    let act = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 120.0,
                "y": 240.0,
                "session_key": "example-session-placeholder-ios"
            }),
        )
        .await
        .unwrap();
    assert_eq!(act["ok"], json!(true));

    // 5. Release lock -> finalizes session cleanly with status=completed.
    let rel = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-session-placeholder-ios"
            }),
        )
        .await
        .unwrap();
    assert_eq!(rel["ok"], json!(true));
    assert!(!client.trajectory_status().active);

    // 6. Verify manifest.json contents.
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["schema_version"], json!("agent-trajectory/v1"));
    assert_eq!(manifest["tool"], json!("agent-iphone"));
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(manifest["lock"]["end_reason"], json!("released"));
    assert_eq!(manifest["lock"]["owner"], json!("claude-code"));
    assert!(manifest["summary"]["step_count"].as_u64().unwrap_or(0) >= 4);
    assert!(
        manifest["summary"]["screenshot_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert!(
        manifest["summary"]["ax_snapshot_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );

    // 7. Verify trajectory.jsonl redaction, passive `_mcp_meta` capture, and artifact links.
    let jsonl_raw = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
    assert!(
        !jsonl_raw.contains("example-session-placeholder-ios"),
        "raw session_key must be scrubbed from trajectory.jsonl"
    );
    let steps: Vec<Value> = jsonl_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let observe_step = steps
        .iter()
        .find(|s| s["method"] == "observe")
        .expect("observe step recorded");
    assert_eq!(observe_step["mcp_meta"]["trace_id"], json!("trace-ios-001"));
    let artifacts = observe_step["artifacts"]
        .as_array()
        .expect("observe step has artifacts");
    assert!(!artifacts.is_empty());
    for art in artifacts {
        let rel_path = art["path"].as_str().unwrap();
        let full = session_dir.join(rel_path);
        assert!(full.exists(), "artifact must exist on disk: {rel_path}");
        assert!(fs::metadata(&full).unwrap().len() > 0);
    }

    // 8. Verify zero-overhead annotation & native agent transcript stitching.
    let annotated = annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            user_prompt: Some("Open Settings and tap Wi-Fi".into()),
            final_result: Some("Tapped Wi-Fi successfully".into()),
            note: Some("Verified in mock".into()),
            tags: vec!["ios".into(), "e2e".into()],
        },
    )
    .unwrap();
    assert_eq!(
        annotated.annotations.user_prompt.as_deref(),
        Some("Open Settings and tap Wi-Fi")
    );

    let transcript_src = traj_root.path().join("claude_sample.jsonl");
    fs::write(
        &transcript_src,
        concat!(
            r#"{"type":"user","timestamp":"2026-04-01T00:00:01Z","message":{"role":"user","content":"Open Settings and tap Wi-Fi"}}"#,
            "\n",
            r#"{"type":"assistant","timestamp":"2026-04-01T00:00:02Z","message":{"role":"assistant","model":"claude-sonnet-4-6","content":[{"type":"thinking","thinking":"First observe the screen before tapping."},{"type":"tool_use","id":"tu_1","name":"phone_observe","input":{"include_image":true}}]}}"#,
            "\n",
            r#"{"type":"assistant","timestamp":"2026-04-01T00:00:05Z","message":{"role":"assistant","content":[{"type":"text","text":"Wi-Fi settings tapped and verified."}]}}"#,
            "\n"
        ),
    )
    .unwrap();

    let attached =
        attach_agent_transcript(&session_dir, &transcript_src, None, None, None).unwrap();
    assert_eq!(attached.agent, "claude-code");
    assert!(attached.thinking_count >= 1);
    assert!(attached.tool_call_count >= 1);

    let stitched_path = session_dir.join("stitched_trajectory.json");
    assert!(stitched_path.exists());
    let stitched: Value =
        serde_json::from_str(&fs::read_to_string(&stitched_path).unwrap()).unwrap();
    assert_eq!(
        stitched["user_prompt"],
        json!("Open Settings and tap Wi-Fi")
    );
    assert_eq!(
        stitched["final_response"],
        json!("Wi-Fi settings tapped and verified.")
    );
    assert!(!stitched["device_steps"].as_array().unwrap().is_empty());
    assert!(!stitched["agent_turns"].as_array().unwrap().is_empty());
}
