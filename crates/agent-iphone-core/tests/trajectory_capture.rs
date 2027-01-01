//! End-to-end integration tests for strictly opt-in, lock-scoped ultimate trajectory collection.

use std::fs;
use std::path::PathBuf;

use agent_iphone_core::{
    LockPolicy, MCP_META_PARAM_KEY, PhoneClient, RpcDispatcher, TrajectoryAnnotationUpdate,
    TrajectoryConfig, annotate_trajectory_session, attach_agent_transcript,
    list_trajectory_sessions, redact_trajectory_step,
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

    // 4. Perform mutating actions under lock (including typed text, which must be redacted!).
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

    tokio::time::sleep(std::time::Duration::from_millis(60)).await;

    let type_act = client
        .dispatch(
            "act",
            json!({
                "action": "type",
                "text": "example-typed-input-value",
                "session_key": "example-session-placeholder-ios"
            }),
        )
        .await
        .unwrap();
    assert_eq!(type_act["ok"], json!(true));

    // 4b. Verify one-shot `teardown_on_process_exit` does NOT close an active trajectory session
    //     (critical for `--no-daemon` multi-process CLI continuity!).
    client.teardown_on_process_exit().await;
    assert!(
        client.trajectory_status().active,
        "teardown_on_process_exit must not prematurely close an active session"
    );

    // 4c. Run diagnose under lock -> must stage redacted diagnose_report artifact.
    let diag = client.dispatch("diagnose", json!({})).await.unwrap();
    assert_eq!(diag["ok"], json!(true));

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
    assert!(manifest["summary"]["step_count"].as_u64().unwrap_or(0) >= 6);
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

    // 7. Verify trajectory.jsonl redaction, typed-text redaction, passive `_mcp_meta` capture, and artifact links.
    let jsonl_raw = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
    assert!(
        !jsonl_raw.contains("example-session-placeholder-ios"),
        "raw session_key must be scrubbed from trajectory.jsonl"
    );
    assert!(
        !jsonl_raw.contains("example-typed-input-value"),
        "raw typed text must be scrubbed from trajectory.jsonl"
    );
    assert!(
        jsonl_raw.contains("<redacted:text>"),
        "typed text placeholder should be present"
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

    let diag_step = steps
        .iter()
        .find(|s| s["method"] == "diagnose")
        .expect("diagnose step recorded");
    assert!(
        diag_step["artifacts"]
            .as_array()
            .is_some_and(|a| a.iter().any(|x| x["kind"] == "diagnose")),
        "diagnose must stage redacted report artifact"
    );

    // 8. Verify zero-overhead annotation & native agent transcript stitching (preserving manual annotations!).
    let annotated = annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            user_prompt: Some("Open Settings and tap Wi-Fi".into()),
            final_result: Some("Tapped Wi-Fi successfully".into()),
            note: Some("Verified in mock".into()),
            tags: vec!["ios".into(), "e2e".into()],
            ..Default::default()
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
            r#"{"type":"user","isMeta":true,"message":{"role":"user","content":"<local-command-caveat>ignore me</local-command-caveat>"}}"#,
            "\n",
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
    // Manual annotation MUST be preserved over auto-extracted transcript text!
    assert_eq!(
        stitched["final_response"],
        json!("Tapped Wi-Fi successfully")
    );
    assert!(!stitched["device_steps"].as_array().unwrap().is_empty());
    assert!(!stitched["agent_turns"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn round2_mcp_namespaced_and_raw_transcripts_canvas_and_nested_batch_redact_typed_text() {
    use agent_iphone_core::sanitize_request_for_trajectory;

    // 1. MCP-namespaced & nested action sanitization.
    let mcp_act = sanitize_request_for_trajectory(
        "mcp__agent-iphone__phone_act",
        &json!({
            "action": "type",
            "text": "example-mcp-typed-val",
            "clipboard": "example-mcp-clip-val"
        }),
    );
    assert_eq!(mcp_act["text"], json!("<redacted:text>"));
    assert_eq!(mcp_act["clipboard"], json!("<redacted:text>"));
    assert_eq!(mcp_act["text_len"], json!(21));

    let canvas_req = sanitize_request_for_trajectory(
        "phone_canvas",
        &json!({
            "op": "act",
            "actions": [
                { "action": "type", "text": "example-canvas-typed-val" }
            ]
        }),
    );
    assert_eq!(canvas_req["actions"][0]["text"], json!("<redacted:text>"));

    let nested_batch = sanitize_request_for_trajectory(
        "default_api:phone_batch",
        &json!({
            "steps": [
                {
                    "action": "if",
                    "when": {
                        "then": [{ "action": "type", "text": "example-then-typed-val" }],
                        "else": { "action": "type", "text": "example-else-typed-val" }
                    }
                },
                { "action": "fill_secret", "value": "example-inline-fill-val" }
            ]
        }),
    );
    assert_eq!(
        nested_batch["steps"][0]["when"]["then"][0]["text"],
        json!("<redacted:text>")
    );
    assert_eq!(
        nested_batch["steps"][0]["when"]["else"]["text"],
        json!("<redacted:text>")
    );
    assert_eq!(
        nested_batch["steps"][1]["value"],
        json!("<redacted:secret>")
    );

    // 2. Raw stored transcripts/*.jsonl AND stitched_trajectory.json across Claude, Antigravity, and Codex.
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({ "operation": "acquire", "session_key": "example-key-r2-1", "owner": "agent-r2", "reason": "r2-transcript-test", "ttl": 60 }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-key-r2-1" }),
        )
        .await
        .unwrap();

    // Claude Code tool_use with MCP-namespaced name + object `input`
    let claude_src = traj_root.path().join("claude_r2.jsonl");
    fs::write(
        &claude_src,
        concat!(
            r#"{"type":"assistant","timestamp":"2026-04-01T00:00:02Z","message":{"role":"assistant","content":[{"type":"tool_use","id":"tu_1","name":"mcp__agent-iphone__phone_act","input":{"action":"type","text":"example-claude-typed-val"}},{"type":"tool_use","id":"tu_2","name":"mcp__agent-iphone__phone_canvas","input":{"op":"act","actions":[{"action":"type","text":"example-claude-canvas-val"}]}}]}}"#,
            "\n"
        ),
    )
    .unwrap();
    let claude_rep =
        attach_agent_transcript(&session_dir, &claude_src, Some("claude-code"), None, None)
            .unwrap();
    let claude_stored = fs::read_to_string(&claude_rep.stored_transcript_path).unwrap();
    let claude_stitched = fs::read_to_string(&claude_rep.stitched_trajectory_path).unwrap();
    assert!(!claude_stored.contains("example-claude-typed-val"));
    assert!(!claude_stored.contains("example-claude-canvas-val"));
    assert!(!claude_stitched.contains("example-claude-typed-val"));
    assert!(!claude_stitched.contains("example-claude-canvas-val"));

    // Antigravity functionCall with object `args`
    let agy_src = traj_root.path().join("agy_r2.jsonl");
    fs::write(
        &agy_src,
        concat!(
            r#"{"role":"model","parts":[{"functionCall":{"name":"default_api:phone_act","args":{"action":"type","text":"example-agy-typed-val"}}}]}"#,
            "\n"
        ),
    )
    .unwrap();
    let agy_rep =
        attach_agent_transcript(&session_dir, &agy_src, Some("antigravity"), None, None).unwrap();
    let agy_stored = fs::read_to_string(&agy_rep.stored_transcript_path).unwrap();
    let agy_stitched = fs::read_to_string(&agy_rep.stitched_trajectory_path).unwrap();
    assert!(!agy_stored.contains("example-agy-typed-val"));
    assert!(!agy_stitched.contains("example-agy-typed-val"));

    // Codex function_call with JSON-encoded `arguments` string for batch / fill_secret
    let codex_src = traj_root.path().join("codex_r2.jsonl");
    fs::write(
        &codex_src,
        concat!(
            r#"{"type":"response_item","payload":{"type":"function_call","name":"mcp__agent-iphone__phone_batch","call_id":"c1","arguments":"{\"steps\":[{\"action\":\"type\",\"text\":\"example-codex-batch-val\"}]}"}}"#,
            "\n",
            r#"{"type":"response_item","payload":{"type":"function_call","name":"mcp__agent-iphone__phone_fill_secret","call_id":"c2","arguments":"{\"value\":\"example-codex-fill-val\"}"}}"#,
            "\n"
        ),
    )
    .unwrap();
    let codex_rep =
        attach_agent_transcript(&session_dir, &codex_src, Some("codex"), None, None).unwrap();
    let codex_stored = fs::read_to_string(&codex_rep.stored_transcript_path).unwrap();
    let codex_stitched = fs::read_to_string(&codex_rep.stitched_trajectory_path).unwrap();
    assert!(!codex_stored.contains("example-codex-batch-val"));
    assert!(!codex_stored.contains("example-codex-fill-val"));
    assert!(!codex_stitched.contains("example-codex-batch-val"));
    assert!(!codex_stitched.contains("example-codex-fill-val"));
}

#[tokio::test]
async fn round2_same_owner_lock_renewal_keeps_single_session_and_increments_renew_count() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-renew-key",
                "owner": "renew-agent",
                "reason": "initial-lock",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    let session_id_1 = client.trajectory_status().active_session_id.unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());

    client
        .dispatch(
            "observe",
            json!({ "include_image": false, "session_key": "example-renew-key" }),
        )
        .await
        .unwrap();

    // Renew with same session_key (bumps control_epoch from N to N+1).
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-renew-key",
                "owner": "renew-agent",
                "reason": "renewed-lock",
                "ttl": 120
            }),
        )
        .await
        .unwrap();
    let session_id_2 = client.trajectory_status().active_session_id.unwrap();
    assert_eq!(
        session_id_1, session_id_2,
        "same-owner renewal must stay in the same trajectory session"
    );

    client
        .dispatch(
            "observe",
            json!({ "include_image": false, "session_key": "example-renew-key" }),
        )
        .await
        .unwrap();

    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-renew-key" }),
        )
        .await
        .unwrap();

    let sessions = list_trajectory_sessions(traj_root.path()).unwrap();
    assert_eq!(
        sessions.len(),
        1,
        "renewal must not split into a second session"
    );
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(manifest["lock"]["end_reason"], json!("released"));
    assert_eq!(manifest["lock"]["renew_count"], json!(1));
}

#[tokio::test]
async fn round2_wait_ready_alias_records_step_and_post_acquire_never_pollutes_other_session() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    // 1. IPC alias `wait-ready` with `auto_acquire=true` must record step 1.
    let ready = client
        .dispatch(
            "wait-ready",
            json!({
                "auto_acquire": true,
                "session_key": "example-alias-key",
                "owner": "alias-agent",
                "reason": "r2-wait-ready-alias",
                "ttl": 60,
                "timeout": 5.0
            }),
        )
        .await
        .unwrap();
    assert_eq!(ready["acquired"], json!(true));
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());

    // 2. A concurrent/competing acquire failure from another agent MUST NOT inject a post-acquire step.
    let err = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-other-agent-key",
                "owner": "other-agent",
                "reason": "r2-competing-agent",
                "ttl": 60
            }),
        )
        .await;
    assert!(err.is_err());

    // 3. Direct call to `record_post_acquire_step` with a mismatched session_id must be ignored.
    let injected = client.trajectory().record_post_acquire_step(
        "ipc",
        std::time::Instant::now(),
        "stale-session-id-from-agent-a",
        agent_iphone_core::StepRecordInput {
            method: "control_lock".into(),
            peer_pid: None,
            peer_uid: None,
            mcp_meta: None,
            request: json!({ "operation": "release" }),
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(json!({ "ok": true })),
        },
    );
    assert!(
        injected.is_none(),
        "post-acquire step targeting another session must never pollute active session"
    );

    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-alias-key" }),
        )
        .await
        .unwrap();

    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(steps[0]["method"], json!("wait-ready"));
    assert!(
        !steps
            .iter()
            .any(|s| s["method"] == "control_lock" && s["request"]["operation"] == "release"),
        "stale release step must not appear in session"
    );
}

#[tokio::test]
async fn round2_external_estop_finalizes_on_disk_active_session_before_next_step() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();

    // Process 1 acquires lock and exits without releasing (`--no-daemon` style).
    let session_dir = {
        let client1 = PhoneClient::mock(true, false)
            .with_runtime_dir(rt_dir.path().to_path_buf())
            .with_trajectory_config(
                TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
                "cli",
            );
        client1
            .dispatch(
                "control_lock",
                json!({
                    "operation": "acquire",
                    "session_key": "example-estop-key",
                    "owner": "cli-agent",
                    "reason": "r2-estop-test",
                    "ttl": 120
                }),
            )
            .await
            .unwrap();
        PathBuf::from(client1.trajectory_status().active_session_dir.unwrap())
    };

    // External operator triggers estop WITHOUT trajectory enabled (leaving lease file on disk).
    let operator = PhoneClient::mock(true, false).with_runtime_dir(rt_dir.path().to_path_buf());
    operator
        .control_lock_ref()
        .trigger_estop("operator halt test")
        .unwrap();

    // Process 2 starts fresh with `guard.active == None` and dispatches a command.
    let client2 = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "cli",
        );
    let _ = client2
        .dispatch(
            "observe",
            json!({ "include_image": false, "session_key": "example-estop-key" }),
        )
        .await;

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("halted"));
    assert_eq!(manifest["lock"]["end_reason"], json!("estop"));
    assert!(!client2.trajectory_status().active);
    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        !steps.iter().any(|s| s["method"] == "observe"),
        "halted observe must not be recorded into the finalized session"
    );
}

#[tokio::test]
async fn round2_wait_polling_deduplicates_ax_artifacts_and_enforces_live_artifact_cap() {
    use agent_iphone_core::{
        StepRecordInput, TRAJECTORY_CALL_CONTEXT, TrajectoryCallContext, TrajectoryCollector,
        TrajectoryLockSnapshot,
    };

    let traj_root = tempfile::tempdir().unwrap();
    let collector = TrajectoryCollector::new(
        TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
        "agent-iphone",
        "0.0.0-test",
        "ios",
        Some("mock-dev".into()),
        "daemon",
        true,
        false,
        true,
    );
    let lease = TrajectoryLockSnapshot {
        owner: "wait-agent".into(),
        owner_hash: "hash-wait".into(),
        reason: "dedup-test".into(),
        control_epoch: 1,
        expires_at_ms: u64::MAX / 2,
    };
    collector.on_lock_acquired(&lease, "ipc");
    let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

    // 1. Identical AX snapshots under `suppress_unchanged_screenshots = true` must deduplicate.
    let tok1 = collector.begin_step("ipc", None, Some(&lease)).unwrap();
    let ctx1 = TrajectoryCallContext {
        in_outer_step: true,
        source: "ipc",
        parent_seq: None,
        step_id: Some(tok1.step_id()),
        suppress_unchanged_screenshots: true,
    };
    TRAJECTORY_CALL_CONTEXT
        .scope(ctx1, async {
            let ax = json!({ "elements": [{ "id": "btn_1", "label": "Continue" }] });
            collector.stage_json_artifact("ax_tree", "observe_elements", &ax);
            collector.stage_json_artifact("ax_tree", "observe_elements", &ax);
            collector.stage_json_artifact("ax_tree", "observe_elements", &ax);
        })
        .await;
    collector.finish_step(
        Some(tok1),
        StepRecordInput {
            method: "wait".into(),
            peer_pid: None,
            peer_uid: None,
            mcp_meta: None,
            request: json!({ "text": "Continue" }),
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(json!({ "ok": true })),
        },
    );

    let manifest1: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest1["summary"]["artifact_count"], json!(1));
    assert_eq!(manifest1["summary"]["deduplicated_ax_count"], json!(2));

    // 2. Single step staging >2,000 distinct artifacts must hit the live cap at 2,000 BEFORE finish_step.
    let tok2 = collector.begin_step("ipc", None, Some(&lease)).unwrap();
    for i in 0..2005u32 {
        let payload = format!("item-{i}");
        collector.stage_artifact_for_step(
            tok2.step_id(),
            false,
            "ax_tree",
            "poll",
            "txt",
            "text/plain",
            payload.as_bytes(),
            None,
            None,
        );
    }
    collector.finish_step(
        Some(tok2),
        StepRecordInput {
            method: "batch".into(),
            peer_pid: None,
            peer_uid: None,
            mcp_meta: None,
            request: json!({}),
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(json!({ "ok": true })),
        },
    );

    let manifest2: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest2["summary"]["artifact_count"], json!(2000));
    assert_eq!(manifest2["summary"]["budget_exceeded"], json!(true));
}

#[tokio::test]
async fn round2_credential_ui_nodes_raw_xml_and_hook_fallback_precedence() {
    use agent_iphone_core::{attach_agent_transcript_with_fallbacks, redact_trajectory_value};

    let scrubbed = redact_trajectory_value(&json!({
        "raw_xml": "<hierarchy><node password=\"true\" text=\"example-raw-xml-val\"/></hierarchy>",
        "elements": [
            {
                "role": "input",
                "identifier": "otp_field",
                "label": "example-otp-field-val"
            },
            {
                "class_name": "UITextField",
                "labeled_by": "Verification Code",
                "value": "example-verify-field-val"
            },
            {
                "role": "secure_text_field",
                "traits": ["secure_text"],
                "value": "example-secure-ios-val"
            },
            {
                "role": "text_field",
                "class": null,
                "label": "Verification Code",
                "value": "example-label-verify-ios"
            }
        ]
    }));
    assert_eq!(scrubbed["raw_xml"], json!("<redacted:raw_xml>"));
    assert_eq!(
        scrubbed["elements"][0]["label"],
        json!("<redacted:credential_field>")
    );
    assert_eq!(
        scrubbed["elements"][1]["value"],
        json!("<redacted:credential_field>")
    );
    assert_eq!(
        scrubbed["elements"][2]["value"],
        json!("<redacted:credential_field>")
    );
    assert_eq!(
        scrubbed["elements"][3]["value"],
        json!("<redacted:credential_field>")
    );

    // Direct `then`/`else`/`else_steps`, `run_flow` + `spec`, `macro_recording`, `kind: "fill_secret"`
    let batch_sanitized = agent_iphone_core::sanitize_request_for_trajectory(
        "phone_batch",
        &json!({
            "steps": [
                {
                    "action": "when",
                    "label": "Sign In",
                    "then": [{ "action": "type", "text": "example-then-typed-ios" }],
                    "else_steps": [{ "kind": "fill_secret", "value": "example-else-ios-val" }]
                }
            ]
        }),
    );
    let batch_str = serde_json::to_string(&batch_sanitized).unwrap();
    assert!(!batch_str.contains("example-then-typed-ios"));
    assert!(!batch_str.contains("example-else-ios-val"));
    let flow_sanitized = agent_iphone_core::sanitize_request_for_trajectory(
        "run_flow",
        &json!({
            "spec": { "steps": [{ "action": "type", "text": "example-flow-typed-ios" }] },
            "macro_recording": {
                "steps": [{ "action": { "kind": "type", "text": "example-macro-typed-ios" } }]
            }
        }),
    );
    let flow_str = serde_json::to_string(&flow_sanitized).unwrap();
    assert!(!flow_str.contains("example-flow-typed-ios"));
    assert!(!flow_str.contains("example-macro-typed-ios"));

    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-hook-fallback-ios",
                "owner": "hook-agent",
                "reason": "r2-hook-fallback",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-hook-fallback-ios" }),
        )
        .await
        .unwrap();

    let src = traj_root.path().join("hook_transcript.jsonl");
    fs::write(
        &src,
        concat!(
            "{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Check settings\"}}\n",
            "{\"role\":\"assistant\",\"content\":[{\"type\":\"function_call\",\"name\":\"phone_act\",\"arguments\":\"{\\\"action\\\":\\\"type\\\",\\\"text\\\":\\\"example-string-block-arg\\\"}\"}]}\n",
            "{\"role\":\"assistant\",\"tool_name\":\"phone_act\",\"arguments\":\"{\\\"action\\\":\\\"type\\\",\\\"text\\\":\\\"example-string-generic-arg\\\"}\"}\n"
        ),
    )
    .unwrap();

    let rep1 = attach_agent_transcript_with_fallbacks(
        &session_dir,
        &src,
        Some("claude-code"),
        None,
        None,
        Some("Hook fallback summary"),
    )
    .unwrap();
    let stitched1_raw = fs::read_to_string(&rep1.stitched_trajectory_path).unwrap();
    assert!(!stitched1_raw.contains("example-string-block-arg"));
    assert!(!stitched1_raw.contains("example-string-generic-arg"));
    let stitched1: Value = serde_json::from_str(&stitched1_raw).unwrap();
    assert_eq!(stitched1["final_response"], json!("Hook fallback summary"));

    annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            user_prompt: None,
            final_result: Some("Curated manual final result".into()),
            note: None,
            tags: Vec::new(),
            ..Default::default()
        },
    )
    .unwrap();
    let rep2 = attach_agent_transcript_with_fallbacks(
        &session_dir,
        &src,
        Some("claude-code"),
        None,
        None,
        Some("Different hook message that must not clobber"),
    )
    .unwrap();
    let stitched2: Value =
        serde_json::from_str(&fs::read_to_string(&rep2.stitched_trajectory_path).unwrap()).unwrap();
    assert_eq!(
        stitched2["final_response"],
        json!("Curated manual final result")
    );
}

#[tokio::test]
async fn concurrent_multi_collector_writes_preserve_manifest_counters_and_annotations() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let cfg = TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()).unwrap();

    // Process 1 opens lock-scoped trajectory session.
    let c0 = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(Some(cfg.clone()), "cli");
    c0.dispatch(
        "control_lock",
        json!({
            "operation": "acquire",
            "session_key": "example-concurrent-key",
            "owner": "worker-conc",
            "reason": "concurrency regression test",
            "ttl": 60
        }),
    )
    .await
    .unwrap();

    let sessions = list_trajectory_sessions(traj_root.path()).unwrap();
    assert_eq!(sessions.len(), 1);
    let session_dir = traj_root.path().join(&sessions[0].session_id);

    // Spawn 6 independent reattached clients (simulating 6 parallel `--no-daemon` processes)
    // plus an out-of-band `annotate_trajectory_session` call concurrently.
    let mut handles = Vec::new();
    for _ in 0..6 {
        let rt_path = rt_dir.path().to_path_buf();
        let cfg_clone = cfg.clone();
        handles.push(tokio::spawn(async move {
            let c = PhoneClient::mock(true, false)
                .with_runtime_dir(rt_path)
                .with_trajectory_config(Some(cfg_clone), "cli");
            let res = c
                .dispatch(
                    "observe",
                    json!({
                        "include_image": true,
                        "session_key": "example-concurrent-key"
                    }),
                )
                .await
                .unwrap();
            assert_eq!(res["ok"], json!(true));
        }));
    }
    let ann_dir = session_dir.clone();
    let ann_handle = tokio::task::spawn_blocking(move || {
        annotate_trajectory_session(
            &ann_dir,
            TrajectoryAnnotationUpdate {
                user_prompt: Some("Concurrent user task".into()),
                final_result: None,
                note: Some("Concurrent note".into()),
                tags: vec!["concurrent".into()],
                ..Default::default()
            },
        )
        .unwrap();
    });

    for h in handles {
        h.await.unwrap();
    }
    ann_handle.await.unwrap();

    // Reattached release process finalizes the session.
    let c_end = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(Some(cfg), "cli");
    c_end
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-concurrent-key",
                "owner": "worker-conc"
            }),
        )
        .await
        .unwrap();

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    let steps_raw = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
    let steps: Vec<Value> = steps_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let art_files = fs::read_dir(session_dir.join("artifacts"))
        .unwrap()
        .filter_map(Result::ok)
        .count();

    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(steps.len(), 8); // acquire + 6 observe + release
    assert_eq!(manifest["summary"]["step_count"], json!(8));
    assert_eq!(art_files, 12); // 6 screenshots + 6 ax_trees
    assert_eq!(manifest["summary"]["artifact_count"], json!(12));
    assert_eq!(manifest["summary"]["screenshot_count"], json!(6));
    assert_eq!(manifest["summary"]["ax_snapshot_count"], json!(6));
    assert_eq!(
        manifest["annotations"]["user_prompt"],
        json!("Concurrent user task")
    );
    assert_eq!(manifest["annotations"]["tags"], json!(["concurrent"]));
}

#[tokio::test]
async fn v2_diagnostics_auto_lease_renewal_dedup_timing_meta_hoisting_and_step_redaction() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_lock_policy(LockPolicy::Auto)
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    // 1. First observe under LockPolicy::Auto atomically auto-acquires a short read Auto lease (25s)
    //    and records initial static MCP metadata + per-call progressToken.
    let obs1 = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-v2-diag-ios",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-1",
                    "client_host": "workstation-a",
                    "trace_id": "trace-static-1"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs1["ok"], json!(true));
    let obs1_id = obs1["observation_id"].as_str().unwrap().to_string();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    let initial_manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    let initial_expires_at_ms = initial_manifest["lock"]["expires_at_ms"].as_u64().unwrap();

    // 2. Second observe with identical static MCP metadata and new progressToken -> delta-only mcp_meta.
    let obs2 = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-v2-diag-ios",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-2",
                    "client_host": "workstation-a",
                    "trace_id": "trace-static-1"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs2["ok"], json!(true));

    // 3. Mutating tap promotes/slides the Auto lease from 25s -> 60s (`renewed == true`), syncing
    //    `expires_at_ms` & `renew_count` on the trajectory collector while recording telemetry.
    let tap = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 120.0,
                "y": 240.0,
                "observe_after": true,
                "session_key": "example-v2-diag-ios",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-3",
                    "client_host": "workstation-a",
                    "trace_id": "trace-static-1"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(tap["ok"], json!(true));

    // 4. Release lock cleanly.
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-v2-diag-ios"
            }),
        )
        .await
        .unwrap();

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(
        manifest["lock"]["end_reason"],
        json!("released"),
        "sliding Auto renewal must prevent spurious lease_expired"
    );
    assert!(
        manifest["lock"]["renew_count"].as_u64().unwrap_or(0) >= 1,
        "Auto lease renewal must increment renew_count: {manifest}"
    );
    assert!(
        manifest["lock"]["expires_at_ms"].as_u64().unwrap() > initial_expires_at_ms,
        "Auto lease renewal must advance expires_at_ms on manifest: before={initial_expires_at_ms}, after={manifest}"
    );
    assert_eq!(
        manifest["environment"]["session_mcp_meta"]["client_host"],
        json!("workstation-a")
    );
    assert_eq!(
        manifest["environment"]["session_mcp_meta"]["trace_id"],
        json!("trace-static-1")
    );

    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    // First observe keeps first-seen mcp_meta keys AND strips duplicate inline `elements` into `elements_artifact`.
    let obs_steps: Vec<&Value> = steps.iter().filter(|s| s["method"] == "observe").collect();
    assert_eq!(obs_steps.len(), 2);
    assert_eq!(
        obs_steps[0]["mcp_meta"]["client_host"],
        json!("workstation-a")
    );
    assert_eq!(obs_steps[0]["mcp_meta"]["progressToken"], json!("tok-1"));
    // Second observe omits unchanged static keys, keeping only changed `progressToken`.
    assert!(obs_steps[1]["mcp_meta"].get("client_host").is_none());
    assert!(obs_steps[1]["mcp_meta"].get("trace_id").is_none());
    assert_eq!(obs_steps[1]["mcp_meta"]["progressToken"], json!("tok-2"));

    // Duplicate `elements` array was stripped because ax_tree artifact exists.
    assert!(
        obs_steps[0]["response"].get("elements").is_none(),
        "duplicate inline elements should be stripped when ax_tree artifact is staged"
    );
    assert!(
        obs_steps[0]["response"]["elements_artifact"]
            .as_str()
            .is_some_and(|p| p.starts_with("artifacts/")),
        "elements_artifact pointer must be recorded: {}",
        obs_steps[0]["response"]
    );
    assert!(
        obs_steps[0]["timing_ms"].is_object(),
        "observe step should include timing_ms breakdown: {}",
        obs_steps[0]
    );
    assert!(
        obs_steps[1]["screen_changed"].is_boolean(),
        "second observe step should compute dHash screen_changed vs first observe: {}",
        obs_steps[1]
    );

    // Tap step carries pre_observation_id, resolved_target, timing_ms, and dHash screen diff.
    let tap_step = steps
        .iter()
        .find(|s| s["method"] == "act")
        .expect("act step recorded");
    assert!(
        tap_step["pre_observation_id"].as_str().is_some(),
        "tap step must record pre_observation_id (obs1 was {obs1_id}): {tap_step}"
    );
    assert_eq!(tap_step["resolved_target"]["kind"], json!("coordinates"));
    assert_eq!(tap_step["resolved_target"]["x"], json!(120.0));
    assert_eq!(tap_step["resolved_target"]["y"], json!(240.0));
    assert!(tap_step["timing_ms"].get("hid").is_some());
    assert!(tap_step["screen_dhash_distance"].is_u64());
    assert!(tap_step["screen_changed"].is_boolean());

    // 6. Test taint annotation & retroactive step redaction.
    let tainted = annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            tainted: Some(true),
            taint_reason: Some("contains test notice".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tainted.annotations.tainted);
    assert_eq!(
        tainted.annotations.taint_reason.as_deref(),
        Some("contains test notice")
    );

    let obs1_seq = obs_steps[0]["seq"].as_u64().unwrap();
    let obs1_art_paths: Vec<String> = obs_steps[0]["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|a| a["path"].as_str().map(String::from))
        .collect();
    assert!(!obs1_art_paths.is_empty());

    let after_redact =
        redact_trajectory_step(&session_dir, obs1_seq, Some("pii_screen_visible")).unwrap();
    assert!(after_redact.annotations.redacted_steps.contains(&obs1_seq));
    for rel in &obs1_art_paths {
        assert!(
            !session_dir.join(rel).exists(),
            "redacted artifact must be deleted from disk: {rel}"
        );
    }
    let redacted_steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let rstep = redacted_steps
        .iter()
        .find(|s| s["seq"] == json!(obs1_seq))
        .unwrap();
    assert_eq!(rstep["response"]["redacted"], json!(true));
    assert_eq!(
        rstep["response"]["redaction_reason"],
        json!("pii_screen_visible")
    );
    assert!(
        rstep["artifacts"].as_array().is_none_or(Vec::is_empty),
        "redacted step must have no artifacts: {rstep}"
    );
    // Finalized sessions must not leave a stale 0-byte `.trajectory.lock` behind even after
    // post-finalize `annotate_trajectory_session` and `redact_trajectory_step`.
    assert!(
        !session_dir.join(".trajectory.lock").exists(),
        "stale .trajectory.lock remained after finalize/annotate/redact"
    );
}

#[tokio::test]
async fn hook_correlation_rejects_unrelated_post_session_transcripts_and_cleans_tmp_files() {
    use agent_iphone_core::{ClaudeHookPayload, TrajectoryManifest, resolve_session_dir_for_hook};

    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "owner": "claude-audit-test",
                "reason": "correlation regression",
                "session_key": "example-corr-key"
            }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    client
        .dispatch(
            "observe",
            json!({ "include_image": true, "session_key": "example-corr-key" }),
        )
        .await
        .unwrap();
    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-corr-key" }),
        )
        .await
        .unwrap();

    // Finalization must remove `.trajectory.lock`.
    assert!(!session_dir.join(".trajectory.lock").exists());

    let manifest: TrajectoryManifest =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    let acq_ms = manifest.lock.acquired_at_ms;
    let end_ms = manifest.lock.ended_at_ms.unwrap();
    let fmt_ts = |ms: u64| {
        chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms as i64)
            .unwrap()
            .to_rfc3339()
    };

    // 1. Unrelated Hermes/Claude transcript that started 4 minutes AFTER ended_at_ms and merely
    //    mentions `agent-iphone` in prose (0 tool calls) must NOT correlate (#031 / #042).
    let later_transcript = traj_root.path().join("unrelated_later.jsonl");
    let later_start = fmt_ts(end_ms + 4 * 60 * 1000);
    let later_end = fmt_ts(end_ms + 5 * 60 * 1000);
    fs::write(
        &later_transcript,
        format!(
            concat!(
                "{{\"type\":\"user\",\"timestamp\":\"{start}\",\"message\":{{\"role\":\"user\",\"content\":\"Check hermes memory for agent-iphone notes\"}}}}\n",
                "{{\"type\":\"assistant\",\"timestamp\":\"{end}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"hermes_search\",\"input\":{{\"query\":\"agent-iphone\"}}}},{{\"type\":\"text\",\"text\":\"Looked up phone_observe docs\"}}]}}}}\n"
            ),
            start = later_start,
            end = later_end
        ),
    )
    .unwrap();
    let hook = ClaudeHookPayload {
        session_id: Some("unrelated-claude-session".into()),
        transcript_path: Some(later_transcript.display().to_string()),
        last_assistant_message: Some("Looked up docs".into()),
        cwd: None,
    };
    assert!(
        resolve_session_dir_for_hook(traj_root.path(), &hook, Some(&later_transcript))
            .unwrap()
            .is_none(),
        "unrelated post-session transcript with 0 agent-iphone tool calls must be rejected"
    );

    // 2. Concurrent transcript overlapping the window but with 0 agent-iphone tool calls (only
    //    prose/grep mentioning `agent-iphone`) must also be rejected.
    let concurrent_prose = traj_root.path().join("concurrent_prose.jsonl");
    let mid_ts = fmt_ts(acq_ms);
    fs::write(
        &concurrent_prose,
        format!(
            "{{\"type\":\"assistant\",\"timestamp\":\"{ts}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"b1\",\"name\":\"Bash\",\"input\":{{\"command\":\"rg agent-iphone README.md\"}}}},{{\"type\":\"text\",\"text\":\"Reading agent-iphone README\"}}]}}}}\n",
            ts = mid_ts
        ),
    )
    .unwrap();
    assert!(
        resolve_session_dir_for_hook(traj_root.path(), &hook, Some(&concurrent_prose))
            .unwrap()
            .is_none(),
        "grep/prose mention without real agent-iphone tool/CLI call must be rejected"
    );

    // 3. Even a transcript with a real `phone_observe` call that started strictly AFTER ended_at_ms
    //    must be rejected.
    let later_tool = traj_root.path().join("later_tool.jsonl");
    fs::write(
        &later_tool,
        format!(
            "{{\"type\":\"assistant\",\"timestamp\":\"{ts}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"p1\",\"name\":\"mcp__agent-iphone__phone_observe\",\"input\":{{}}}}]}}}}\n",
            ts = later_start
        ),
    )
    .unwrap();
    assert!(
        resolve_session_dir_for_hook(traj_root.path(), &hook, Some(&later_tool))
            .unwrap()
            .is_none(),
        "transcript starting strictly after ended_at_ms must be rejected"
    );

    // 4. Overlapping transcript with a real `phone_observe` MCP tool call OR `agent-iphone` CLI
    //    Bash invocation correlates cleanly.
    let valid_mcp = traj_root.path().join("valid_mcp.jsonl");
    fs::write(
        &valid_mcp,
        format!(
            concat!(
                "{{\"type\":\"user\",\"timestamp\":\"{t0}\",\"message\":{{\"role\":\"user\",\"content\":\"Inspect home screen\"}}}}\n",
                "{{\"type\":\"assistant\",\"timestamp\":\"{t1}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"p1\",\"name\":\"mcp__agent-iphone__phone_observe\",\"input\":{{}}}}]}}}}\n"
            ),
            t0 = fmt_ts(acq_ms.saturating_sub(5_000)),
            t1 = fmt_ts(acq_ms)
        ),
    )
    .unwrap();
    assert_eq!(
        resolve_session_dir_for_hook(traj_root.path(), &hook, Some(&valid_mcp)).unwrap(),
        Some(session_dir.clone())
    );

    let valid_cli = traj_root.path().join("valid_cli.jsonl");
    fs::write(
        &valid_cli,
        format!(
            "{{\"type\":\"assistant\",\"timestamp\":\"{t1}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"b2\",\"name\":\"Bash\",\"input\":{{\"command\":\"~/.local/bin/agent-iphone --allow-control observe\"}}}}]}}}}\n",
            t1 = fmt_ts(acq_ms)
        ),
    )
    .unwrap();
    assert_eq!(
        resolve_session_dir_for_hook(traj_root.path(), &hook, Some(&valid_cli)).unwrap(),
        Some(session_dir.clone())
    );

    // 5. Missing/unreadable AND mid-stream invalid UTF-8 transcript failures leave ZERO
    //    `.transcript.*.tmp` files behind (exercising both pre-stage failure and RAII `TempFileGuard`).
    let missing = traj_root.path().join("does_not_exist.jsonl");
    assert!(attach_agent_transcript(&session_dir, &missing, None, None, None).is_err());
    let invalid_utf8 = traj_root.path().join("invalid_utf8.jsonl");
    fs::write(&invalid_utf8, [0xFFu8, 0xFEu8, b'\n']).unwrap();
    assert!(attach_agent_transcript(&session_dir, &invalid_utf8, None, None, None).is_err());
    if let Ok(entries) = fs::read_dir(session_dir.join("transcripts")) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".transcript.") && !name.ends_with(".tmp"),
                "orphaned temp transcript file found: {name}"
            );
        }
    }

    // 6. Successful attach on a finalized session also leaves zero `.trajectory.lock` and zero `.tmp`.
    attach_agent_transcript(&session_dir, &valid_mcp, Some("claude-code"), None, None).unwrap();
    assert!(!session_dir.join(".trajectory.lock").exists());
    for entry in fs::read_dir(session_dir.join("transcripts"))
        .unwrap()
        .flatten()
    {
        let name = entry.file_name().to_string_lossy().to_string();
        assert!(!name.ends_with(".tmp"), "lingering tmp file: {name}");
    }
}

#[tokio::test]
async fn finalized_lock_cleanup_and_concurrent_annotate_never_lose_updates() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = PhoneClient::mock(true, false)
        .with_runtime_dir(rt_dir.path().to_path_buf())
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "owner": "lock-cleanup-test",
                "reason": "race test",
                "session_key": "example-lock-cleanup"
            }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());

    // Concurrently run multiple annotators while releasing/finalizing the session.
    let mut handles = Vec::new();
    for idx in 0..8 {
        let dir = session_dir.clone();
        handles.push(std::thread::spawn(move || {
            annotate_trajectory_session(
                &dir,
                TrajectoryAnnotationUpdate {
                    note: Some(format!("note-{idx}")),
                    tags: vec![format!("tag-{idx}")],
                    ..Default::default()
                },
            )
            .unwrap();
        }));
    }
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-lock-cleanup"
            }),
        )
        .await
        .unwrap();
    for h in handles {
        h.join().unwrap();
    }

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(
        manifest["annotations"]["notes"].as_array().unwrap().len(),
        8,
        "all concurrent notes must survive finalize + unlink race: {manifest}"
    );
    assert_eq!(
        manifest["annotations"]["tags"].as_array().unwrap().len(),
        8,
        "all concurrent tags must survive finalize + unlink race: {manifest}"
    );
    assert!(
        !session_dir.join(".trajectory.lock").exists(),
        ".trajectory.lock must be absent after finalized session and concurrent annotations"
    );
}

#[tokio::test]
async fn cli_multi_process_act_and_open_url_backfill_post_observation_and_screen_changed() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let make_client = || {
        PhoneClient::mock(true, false)
            .with_runtime_dir(rt_dir.path().to_path_buf())
            .with_trajectory_config(
                TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
                "cli",
            )
    };

    // Process 1: acquire + observe
    let c1 = make_client();
    c1.dispatch(
        "control_lock",
        json!({
            "operation": "acquire",
            "owner": "cli-parity-test",
            "reason": "cli pairing",
            "session_key": "example-cli-parity"
        }),
    )
    .await
    .unwrap();
    let session_dir = PathBuf::from(c1.trajectory_status().active_session_dir.unwrap());
    let obs1 = c1
        .dispatch(
            "observe",
            json!({ "elements": "auto", "include_image": false, "session_key": "example-cli-parity" }),
        )
        .await
        .unwrap();
    let obs1_id = obs1["observation_id"].as_str().unwrap().to_string();
    assert_ne!(obs1["elements_engine"], json!("none"));

    // Process 2 (fresh client reattaching via pointer): CLI `act` WITHOUT `observe_after`
    let c2 = make_client();
    c2.dispatch(
        "act",
        json!({
            "action": "tap",
            "x": 120.0,
            "y": 240.0,
            "observe_after": false,
            "session_key": "example-cli-parity"
        }),
    )
    .await
    .unwrap();

    // Process 3: CLI `observe` -> must backfill `post_observation_id` & `screen_changed` on Process 2's `act`
    let c3 = make_client();
    let obs2 = c3
        .dispatch(
            "observe",
            json!({ "include_image": false, "session_key": "example-cli-parity" }),
        )
        .await
        .unwrap();
    let obs2_id = obs2["observation_id"].as_str().unwrap().to_string();

    // Process 4: `open_url` WITH `observe_after: true`
    let c4 = make_client();
    let open_res = c4
        .dispatch(
            "open_url",
            json!({
                "url": "https://example.com",
                "observe_after": true,
                "session_key": "example-cli-parity"
            }),
        )
        .await
        .unwrap();
    assert_eq!(open_res["ok"], json!(true));
    assert!(open_res.get("observation").is_some());

    // Process 5: release
    let c5 = make_client();
    c5.dispatch(
        "control_lock",
        json!({
            "operation": "release",
            "session_key": "example-cli-parity"
        }),
    )
    .await
    .unwrap();

    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let act_step = steps.iter().find(|s| s["method"] == "act").unwrap();
    assert_eq!(
        act_step["pre_observation_id"],
        json!(obs1_id),
        "cross-process reattach must preserve pre_observation_id: {act_step}"
    );
    assert_eq!(
        act_step["post_observation_id"],
        json!(obs2_id),
        "following observe must backfill post_observation_id on CLI act: {act_step}"
    );
    assert!(
        act_step["screen_changed"].is_boolean(),
        "following observe must backfill screen_changed on CLI act: {act_step}"
    );
    assert_eq!(
        act_step["action_feedback"]["post_observation_id"],
        json!(obs2_id)
    );

    let open_url_step = steps.iter().find(|s| s["method"] == "open_url").unwrap();
    assert_eq!(open_url_step["pre_observation_id"], json!(obs2_id));
    assert!(
        open_url_step["post_observation_id"].is_string(),
        "open_url --observe-after must record post_observation_id: {open_url_step}"
    );
    assert!(
        open_url_step["screen_changed"].is_boolean(),
        "open_url --observe-after must record screen_changed: {open_url_step}"
    );
}

#[test]
fn config_file_trajectory_capture_skips_mock_devices_while_explicit_overrides_stay_enabled() {
    use agent_iphone_core::{TrajectoryCollector, TrajectoryEnableSource};

    let tmp = tempfile::tempdir().unwrap();
    let cfg_from_file = TrajectoryConfig {
        root_dir: tmp.path().to_path_buf(),
        source: TrajectoryEnableSource::ConfigFile,
    };
    let cfg_from_cli = TrajectoryConfig {
        root_dir: tmp.path().to_path_buf(),
        source: TrajectoryEnableSource::CliFlag,
    };
    let cfg_from_env = TrajectoryConfig {
        root_dir: tmp.path().to_path_buf(),
        source: TrajectoryEnableSource::EnvVars,
    };

    // ConfigFile is suppressed on `--mock` or `MOCK-*` UDIDs (#001 MOCK-00008140-00).
    assert!(
        cfg_from_file
            .clone()
            .filter_for_device(true, None)
            .is_none()
    );
    assert!(
        cfg_from_file
            .clone()
            .filter_for_device(false, Some("MOCK-00008140-00"))
            .is_none()
    );
    assert!(
        cfg_from_file
            .clone()
            .filter_for_device(false, Some("00008140-0011223344556677"))
            .is_some()
    );

    // Explicit CliFlag and EnvVars remain enabled on mock devices so tests/CI overrides work.
    assert!(
        cfg_from_cli
            .clone()
            .filter_for_device(true, Some("MOCK-00008140-00"))
            .is_some()
    );
    assert!(
        cfg_from_env
            .clone()
            .filter_for_device(true, Some("MOCK-00008140-00"))
            .is_some()
    );

    // Collector derived for a mock device via fleet routing (`for_device_with_runtime`) or
    // CLI/MCP `filter_for_device` disables implicit ConfigFile capture (zero disk writes).
    let base_collector = TrajectoryCollector::new(
        Some(cfg_from_file),
        "agent-iphone",
        "0.0.0",
        "ios",
        None,
        "daemon",
        true,
        false,
        false,
    );
    assert!(base_collector.is_enabled());
    let mock_routed =
        base_collector.for_device_with_runtime(Some("MOCK-00008140-00".into()), "mock", true);
    assert!(!mock_routed.is_enabled());
    let real_routed = base_collector.for_device_with_runtime(
        Some("00008140-0011223344556677".into()),
        "ios",
        false,
    );
    assert!(real_routed.is_enabled());

    // Redaction parity check on trajectory values: hash fields preserved & handle cleanly redacted.
    let val = agent_iphone_core::redact_trajectory_value(&json!({
        "frame_dhash": "0000000000000000",
        "dhash": "0000000000000000",
        "custom_hash": "0000000000000000",
        "handle": "<secret:env://DEMO_KEY>",
        "asset": "AppIcon60x60@2x.png"
    }));
    assert_eq!(val["frame_dhash"], json!("0000000000000000"));
    assert_eq!(val["dhash"], json!("0000000000000000"));
    assert_eq!(val["custom_hash"], json!("0000000000000000"));
    assert_eq!(val["handle"], json!("<redacted:secret>"));
    assert_eq!(val["asset"], json!("AppIcon60x60@2x.png"));
}
