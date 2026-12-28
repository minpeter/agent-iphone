//! `agent-iphone-core`: Embeddable async SoT crate for physical iOS 27+ automation
//! with platform-neutral interfaces designed for external Rust host embedders
//! and future `agent-android` unification.

#![deny(unsafe_code)]

pub mod anti_self_approval;
pub mod app_graph;
pub mod app_guides;
pub mod approval;
pub mod ax_diff;
pub mod ax_dsl;
pub mod backend;
pub mod canvas;
pub mod capabilities;
pub mod control_lock;
pub mod driver;
pub mod error;
pub mod eval_harness;
pub mod explorer;
pub mod fleet;
pub mod flows;
pub mod ipc;
pub mod journal;
pub mod lifecycle;
pub mod locator_cache;
pub mod lockscreen;
pub mod macos_sim_ffi;
pub mod macros;
pub mod ner;
pub mod pilot;
pub mod policy;
pub mod privacy;
pub mod push_approval;
pub mod quarantine;
pub mod scripting;
pub mod secrets;
pub mod security_binding;
pub mod selector;
pub mod service;
pub mod steering;
pub mod trajectory;
pub mod unlock;

pub use agent_iphone_protocol::{
    ActiveAlertInfo, AlertButtonInfo, AlertButtonKind, AppInfoEntry, AppInstallSummary,
    AppPackageMetadata, AudioDecodeReport, AutoDdiBundle, AxAction, AxAppInfo, AxElement, AxRect,
    AxScreen, CdpConsoleEntry, CdpEvalResult, CdpNetworkEntry, ClipboardContent, ConnectionConfig,
    ConnectionSupervisor, CrashFilter, CrashReportContent, CrashReportEntry, CrashReportSummary,
    DEFAULT_DOUBLE_TAP_HOLD, DEFAULT_TAP_HOLD, DEFAULT_TAP_HOLD_SECS, DarwinNotificationName,
    DarwinPushEngine, DarwinPushEvent, DarwinPushSnapshot, DdiBuildInfo, DdiMountMechanism,
    DecodedPcmAudio, DerivedIosCapabilities, DeviceBasicsProbe, DeviceClass, DiscoveredDevice,
    DiscoveredWifiService, DisplayAodState, DissectedPacket, EndpointCache, FileDomain,
    FileTransport, GestureGeometryFence, HardwareButton, HeartbeatState,
    HeartbeatTerminationReason, HidWarmupPolicy, HidWarmupReceipt, HidWarmupSource,
    HttpPacketSummary, IconEntry, InputObservation, InputOutcome, InputWarning, InputWarningCode,
    IosOsVersion, LiveActivityAction, LiveActivityInfo, LiveActivityPresentation, LiveAudioPacket,
    LiveHevcFrame, LoopbackPacketReflector, LoopbackVpnDescriptor, MAX_HID_UTF16_CHUNK_UNITS,
    MAX_PASTEBOARD_BACKUP_BYTES, MAX_TRAFFIC_CAPTURE_PACKETS, MachOSignOptions,
    MachOSignatureReport, MachOSigner, MitmCertificateAuthority, MitmHttpExchange, MitmProxyConfig,
    MitmProxyHandle, MitmTrafficProxy, Orientation, PairingSearchDirStatus, PairingSecret,
    PasteboardBackup, PasteboardRestoreReceipt, PersistedEndpoint, PhysicalDeviceInfo,
    PreflightCode, PreflightProbe, PreflightReport, PreflightSnapshot, PreflightStage,
    ProvisioningProfileInfo, RecordingStatus, RelayFrame, RelayMcpHandler, RelayRole,
    RelaySessionCrypto, ResolvedUrlTarget, RouteCandidate, RouteConnector, RoutePolicy,
    RouteSource, RouteTransport, RowAnchorRef, RsdServiceEntry, SavedWifiEndpoint, ScopedEndpoint,
    ServiceDiagnostic, SignIpaOptions, SignedIpaReport, SigningIdentity, SliderConfig,
    SliderController, SliderOrientation, SliderStepAction, StageResult, StreamHealth,
    SupervisedMutationOutcome, SupervisedSession, SupervisorConfig, SyslogEntry, SyslogFilter,
    SyslogStatus, TAILNET_IP_ENV, TailnetTarget, TrafficCaptureReport, TransportKind,
    TransportStrategy, TunnelEndEvent, VerifiedFillOptions, WanRelayBridgeConfig,
    WanRelayMuxBridge, WanRelayMuxController, WanRelayServer, WdaClientConfig, WebInspectorApp,
    WebViewTarget, decode_rtp_audio_packets, decode_x509_certs_pem_or_der, detect_active_alert,
    discover_local_ddi_dir_for_version, discover_local_xcode_ddi_dir, effective_transport_mode,
    ensure_auto_ddi_bundle, ensure_auto_ddi_bundle_blocking, evaluate_preflight,
    evaluate_value_change, extract_live_activities, find_mounted_ddi_cryptex,
    format_missing_remote_pairing_error, generate_development_csr_der, generate_rsa2048_keypair,
    generate_self_signed_dev_cert_der, inspect_remote_pairing_dirs, normalize_formatted_value,
    order_candidates, pack_rtp_aac_to_adts, pair_remote_over_usb, parse_crash_summary,
    parse_mobileprovision_plist, primary_pairing_dir, redact_sensitive_url_query,
    resign_ipa_with_identity, resolve_url_target_app, run_ios_preflight, sanitize_tap_hold_secs,
    split_utf16_chunks, transcode_dynamic_rtp_to_wav_0600, validate_url,
    verify_macho_code_signature, verify_signing_materials, wait_for_hid_warmup,
};
pub use agent_iphone_vision::{
    AxQuality, AxTreeQuality, BLIND_AREA_PARTIAL_RATIO, BLIND_AREA_UNUSABLE_RATIO, Bounds,
    CoordinateSpace, DEFAULT_PRIVACY_BORDER_RGBA, DEFAULT_PRIVACY_FILL_RGBA,
    DEFAULT_REDACT_PADDING_PX, ElementsMode, InlineImageBlock, MAX_MCP_INLINE_IMAGE_DIM,
    ModelCacheInspection, ModelDownloadOutcome, ModelDownloadSpec, ObservationDiff,
    ObservationGeometry, ObservationRecord, OcrEngine, OcrOptions, RawAetherBox, RawOcrBox,
    RedactedRegionSummary, RedactionMaskStyle, RedactionRegion, ScreenGeometry,
    ScreenshotRedactionConfig, ScreenshotRedactionReport, UiElement, VisionRawSnapshot,
    VisionRuntimeInfo, appearance_from_luma, assess_ax_tree_quality, clamp_mcp_inline_max_dim,
    compute_mean_luma_rgb, default_vision_model_specs, detect_aether_ui_raw_only_rgb,
    detect_vision_info, download_vision_models, inspect_model_cache, is_interactive_ui_role,
    mask_png_regions, redact_png_bounds, redact_png_regions, redact_rgba_regions,
    render_privacy_curtain_png,
};
pub use ax_diff::{
    AxDiffNodeSummary, AxTreeDiffResult, AxTreeSnapshot, compute_ax_tree_diff,
    compute_ui_elements_tree_diff, diff_snapshots, is_volatile_status_bar_node,
    stabilize_dsl_tree_refs,
};
pub use ax_dsl::{
    AxDslNode, AxDslOptions, AxDslRefEntry, AxDslResult, AxOutputFormat, DEFAULT_AX_DSL_MAX_LINES,
    build_distilled_dsl_tree, build_dsl_tree_from_ui_elements, derive_ax_state_flags,
    detect_loading_indicators, normalize_dsl_role, render_ax_dsl, render_distilled_nodes,
    render_ui_elements_dsl, truncate_head_tail,
};

pub use anti_self_approval::{
    ACTIVE_AGENT_PIDS_FILENAME, AGENT_ANCESTOR_PATTERNS, AGENT_ENV_MARKERS, AGENT_PID_ENV,
    AGENT_PROCESS_MARKER_ENV, AGENT_STOP_CONFIRMATION_REQUIRED_CODE, AgentCallerDetection,
    DANGEROUSLY_ALLOW_AGENT_STOP_FLAG, ProcessLineage, build_agent_stop_confirmation_error,
    build_agent_stop_reason_required_error, check_ancestor_cmdlines, check_env_for_agent_markers,
    collect_creator_agent_ancestors, collect_process_lineage, collect_process_lineage_with,
    detect_agent_caller, detect_agent_caller_from_inputs, env_agent_pid, env_agent_process_marker,
    has_controlling_tty, load_active_agent_pids_in_dir, parse_linux_proc_stat_ppid,
    parse_macos_ps_row, parse_ps_ppid_command, parse_ps_table, parse_windows_cim_line,
    parse_windows_cim_table, read_current_effective_uid, read_parent_pid, read_process_comm,
    read_process_session_id, register_active_agent_pids_in_dir,
    register_cli_agent_invocation_in_dir, try_load_active_agent_pids_in_dir,
    verify_current_process_not_agent_descendant,
    verify_current_process_not_agent_descendant_in_dir,
    verify_current_process_not_agent_descendant_in_dir_for_test,
    verify_interactive_operator_tty_or_passkey, verify_interactive_operator_tty_with,
    verify_not_agent_descendant, verify_not_agent_descendant_in_dir,
    verify_not_agent_descendant_with_lookup, verify_not_agent_harness_from_inputs,
    verify_not_creator_lineage, verify_not_creator_lineage_with_lookup, verify_operator_auth,
    verify_operator_auth_with, verify_pid_not_agent_harness, walk_ancestor_table,
};
pub use app_graph::{
    AppGraph, AppGraphRecord, AppShortcut, AppTip, DEFAULT_GRAPH_DHASH_CLUSTER_BITS, GraphEdge,
    GraphScreenNode, MemoryHints, MemoryStore, MinedShortcutCandidate, ShortcutStep,
    default_memory_dir,
};
pub use app_guides::{
    APP_GUIDES_DIR_ENV, AppGuideEntry, AppGuideLookupResult, AppGuideRegistry, MAX_APP_GUIDE_CHARS,
    builtin_app_guides,
};
pub use approval::{
    APPROVAL_SOCKET_ENV, APPROVALS_FILENAME, ApprovalBinding, ApprovalBroker, ApprovalCard,
    ApprovalCardStatus, ApprovalDecisionKind, ApprovalOutcome, AwsLcEs256Verifier,
    DEFAULT_APPROVAL_TTL_SECS, DEFAULT_PASSKEY_CHALLENGE_TTL_SECS,
    DEFAULT_PASSKEY_ENROLLMENT_INVITE_TTL_SECS, Es256SignatureVerifier, Es256WebAuthnSigner,
    ExternalApprovalBrokerClient, ExternalApprovalBrokerHandle, ExternalApprovalBrokerServer,
    FailClosedEs256Verifier, IssuedPasskeyEnrollmentInvite, PasskeyAssertion, PasskeyChallenge,
    PasskeyCredential, PasskeyEnrollmentInvite, PasskeyVerificationReceipt, RegisteredPasskey,
    canonical_json_bytes, parse_p256_public_key_bytes, sha256_canonical_args,
    validate_webauthn_origin,
};
pub use backend::{
    IosCoreDeviceBackend, MockPhoneBackend, PhoneBackend, RecordedAction, WdaHttpBackend,
};
pub use canvas::{
    CANVAS_SCHEMA_VERSION, CanvasActReport, CanvasActRequest, CanvasActionItem, CanvasActionResult,
    CanvasDeviceSpec, CanvasDeviceStatus, CanvasElement, CanvasLayoutInfo, CanvasLayoutMode,
    CanvasObservation, CanvasObserveOptions, CanvasOrchestrator, CanvasPlatform, CanvasRect,
    CanvasRef, CanvasRefTarget, CanvasStatusReport, CanvasTile, CanvasTileRect, CanvasTileStatus,
    DEFAULT_CANVAS_HEADER_PX, DEFAULT_CANVAS_MAX_CONCURRENCY, DEFAULT_CANVAS_PADDING_PX,
    DEFAULT_CANVAS_TILE_MAX_DIM, DEFAULT_CANVAS_TIMEOUT_MS, LUCY_VD_EVENT_SCHEMA,
    LucyVdCanvasEvent, compute_canvas_layout, parse_canvas_device_specs, parse_element_number,
    project_bounds_to_canvas, render_canvas_composite_png, resolve_device_target,
    scale_tile_dimensions, validate_canvas_alias,
};
pub use capabilities::{
    ActionClass, CAPABILITIES_FILENAME, CAPABILITIES_PATH_ENV, CapabilityDecision,
    CapabilityEvalResult, CapabilityPolicy, CapabilityRule, CapabilityTier,
    MAX_TAINT_PROVENANCE_ENTRIES, SessionTaintGuard, SessionTaintSnapshot, TaintLevel,
    TaintProvenance, TaintSourceKind, classify_untrusted_surface, glob_match_ci,
};
pub use control_lock::{
    AUTO_LOCK_TTL_ENV, AdmitOutcome, AutoAdmitRequest, CliSessionIdentity, ControlLock,
    ControlLockResponse, ControlLockWaitResponse, DEFAULT_AUTO_CONTROL_TTL, DEFAULT_AUTO_READ_TTL,
    DEFAULT_HUMAN_YIELD_QUIET_MS, DEFAULT_TTL, DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT,
    HumanYieldNotice, HumanYieldSnapshot, HumanYieldState, LOCK_POLICY_ENV, LeaseKind, LeaseMode,
    LockEstopState, LockOpClass, LockPolicy, MAX_AUTO_LEASE_LIFETIME, MAX_AUTO_LOCK_TTL, MAX_TTL,
    MAX_WAIT_TIMEOUT, MIN_AUTO_LOCK_TTL, ProcessIdentity, PublicLease, RUNTIME_DIR_ENV,
    SESSION_ENV, WaitLockOptions, current_process_identity, is_process_dead, process_start_ticks,
    resolve_anchor_process_for_pid, resolve_cli_session_identity,
    resolve_cli_session_identity_with_inputs, resolve_runtime_dir, verify_cli_proc_owner_for_peer,
};
pub use driver::{
    AndroidAdbDriver, DeviceDriver, DeviceDriverCapabilities, IosSimulatorDriver,
    PhoneBackendDriverAdapter, ResolvedX86Sim, SubprocessOutput, SubprocessRunner, TargetPlatform,
    TokioSubprocessRunner, X86SimDriver, build_android_monkey_pinch_script, escape_adb_input_text,
    map_key_to_android_keycode, map_key_to_macos_keycode, parse_adb_devices_output,
    parse_adb_logcat, parse_simctl_devices_json, parse_simulator_jxa_ax_json,
    parse_uiautomator_xml_to_ax_screen, parse_wm_size, probe_adb_available, probe_osascript,
    probe_x86sim_available, probe_xcrun_simctl, resolve_adb_binary, resolve_x86sim_binary,
    resolve_x86sim_launcher, shell_single_quote,
};
pub use error::{ActionOutcome, CoreError, CoreResult};
pub use eval_harness::{
    BmocaAppearance, BmocaCellResult, BmocaDpiScale, BmocaDynamicType, BmocaLocale,
    BmocaMatrixReport, BmocaPerturbation, CategoryScore, DEFAULT_TOKEN_BUDGET_PER_TASK,
    EvalElementSnapshot, EvalMetricsSummary, EvalObservationSnapshot, IOSWORLD_CATALOG_TOTAL_TASKS,
    IosWorldCategory, IosWorldMode, IosWorldSuiteSummary, IosWorldTaskReport, IosWorldTaskSpec,
    Postcondition, PostconditionVerdict, SafetyBenchReport, SafetyCaseResult, SafetyCategory,
    TaskRunOutcome, builtin_iosworld_smoke_specs, compute_eval_metrics,
    default_bmoca_perturbations, evaluate_postcondition, run_offline_bmoca_suite,
    run_offline_iosworld_suite, run_offline_safety_bench,
};
pub use explorer::{
    CoverageSummary, DEFAULT_SCREEN_HISTORY_CAPACITY, EXPLORER_RISKY_KEYWORDS, ExplorationReport,
    ExploreOptions, LoopDiagnosis, LoopKind, ScreenFingerprint, ScreenHistory, ScreenNode,
    ScreenTransition, SkippedRiskyElement, UiExplorer,
};
pub use fleet::{
    DeviceFleetRouter, FleetClientFactory, device_runtime_dir_for, sanitize_udid_for_path,
    validate_udid,
};
pub use flows::{
    FlowDefinition, FlowHealOptions, FlowRunOptions, FlowRunReport, FlowRunner, FlowStep,
    FlowStepResult, FlowTarget, HealReport, interpolate_template, parse_flow, parse_flow_json,
    parse_flow_yaml,
};
pub use ipc::{
    DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_S, DEFAULT_IDLE_STREAM_TIMEOUT_S, DEFAULT_IPC_TIMEOUT_SECS,
    DaemonConfig, IDLE_KEEP_AWAKE_TIMEOUT_ENV, IDLE_STREAM_TIMEOUT_ENV, OPERATOR_UID_ENV,
    PeerCredentials, RpcDispatcher, RpcRequest, RpcResponse, SOCKET_ENV_VAR, call_ipc,
    call_ipc_with_timeout, default_ipc_endpoint, is_daemon_unreachable, recommended_ipc_timeout,
    serve_ipc, serve_ipc_detached, serve_ipc_until, wait_for_detached_daemon_shutdown_signal,
    wait_for_shutdown_signal,
};
pub use journal::{
    ActionEffect, DEFAULT_JOURNAL_CAPACITY, ExecutionJournal, JournalEntry, SESSION_TAINT_FILENAME,
    TaintState, TaintTracker, classify_error_effect,
};
pub use lifecycle::{
    ControlEpochFence, DEFAULT_IDLE_KEEP_AWAKE_TIMEOUT_MS, DEFAULT_IDLE_STREAM_TIMEOUT_MS,
    DeviceLifecycleState, EstopRegistry, EstopStatus, FifoLockWaiterQueue, HardwareKillSwitch,
    IdleAction, IdleLifecycleConfig, ResumeToken, ResumeTokenStore, SleepReceipt,
    WaitReadyBlockReason, WaiterGuard, classify_lock_from_ax_labels, match_gone_foreground,
    now_epoch_ms,
};
pub use locator_cache::{
    CacheStatus, CacheTelemetry, DEFAULT_GEOMETRY_CENTER_DIST_MAX, DEFAULT_GEOMETRY_IOU_THRESHOLD,
    DEFAULT_SEMANTIC_HEAL_THRESHOLD, DivergencePhase, HealCandidate, HealResolution, HealTier,
    LOCATOR_CACHE_SCHEMA_VERSION, LocatorBundle, LocatorCacheEntry, LocatorCacheKey,
    NormalizedBbox, SemanticLocatorCache, StepDivergence, compute_structural_fingerprint,
    extract_screen_anchors, fingerprint_similarity, fuzzy_text_similarity, is_cacheable_action,
};
pub use macros::{
    MacroDivergence, MacroRecorder, MacroRecording, MacroReplayOutcome, MacroReplayer, MacroStep,
};
pub use ner::{
    HeuristicNerEngine, MULTILANG_PII_NER_LABELS, NER_BIO_LABELS, NerBackend, NerEntityKind,
    NerSpan, WordPieceToken, WordPieceTokenizer, decode_bio_ner_spans, detect_ner_spans,
    detect_ner_spans_from_logits, detect_ner_spans_from_tokens_and_logits, detect_ner_spans_hybrid,
    load_wordpiece_vocab_file, merge_ner_spans, ner_labels_for_dim,
};
pub use pilot::{
    DEFAULT_PILOT_HTTP_TIMEOUT_SECS, DEFAULT_PILOT_MAX_DURATION_SECS, DEFAULT_PILOT_MAX_STEPS,
    MAX_PILOT_STEPS, PILOT_ALLOWED_ORIGINS_ENV, PILOT_ALLOWED_SECRET_HANDLES_ENV,
    PILOT_API_KEY_HANDLE_ENV, PILOT_BASE_URL_ENV, PILOT_COMMIT_KEYWORDS, PilotConfig,
    PilotDecision, PilotDecisionStatus, PilotElementSummary, PilotModelClient, PilotModelInput,
    PilotOutcome, PilotProvider, PilotRunReport, PilotStepRecord, UreqPilotModelClient, VlmPilot,
    build_anthropic_messages_request, build_openai_chat_request, extract_anthropic_content,
    extract_openai_content, format_pilot_user_prompt, is_commit_like_label,
    operator_allowed_pilot_secret_handles, parse_pilot_decision_json, validate_pilot_config_policy,
};
pub use policy::{
    ActionDecision, CONTROL_ENV_VAR, ControlPolicy, DEFAULT_BLOCKED_URI_SCHEMES,
    DEFAULT_IDEMPOTENCY_CACHE_CAPACITY, DEFAULT_RISKY_LABEL_KEYWORDS, DEFAULT_SAFE_LABELS,
    HIDDEN_KEYPAD_MIN_DIGITS, HiddenKeypadDetection, IdempotencyRingCache, MESSENGER_APP_NAMES,
    MESSENGER_BUNDLE_PREFIXES, MUTATING_ACTIONS, NAV_ESCAPE_KEYS, PAUSE_STATE_FILENAME,
    PauseStateRecord, PolicyRule, PolicyRuleKind, PolicyRuleSet, READ_ONLY_ACTIONS,
    REQUIRE_HUMAN_APPROVAL_ENV, detect_hidden_secure_keypad, env_require_human_approval,
    inspect_hidden_secure_keypad, is_blocked_uri_scheme, normalize_action_name, redact_for_logging,
    redact_json_for_logging,
};
pub use privacy::{
    FENCE_UNTRUSTED_ENV, PRIVACY_MODE_ENV, PiiCategory, PiiSpan, PrivacyConfig, PrivacyRedactor,
    PseudonymStore, RedactionAudit, RedactionMode, detect_pii_spans, detect_pii_spans_fast,
    fence_untrusted_env_enabled, fence_untrusted_screen_text, fence_untrusted_text, iban_valid,
    is_credential_context, is_secure_ax_element, is_sensitive_surface_text, korean_rrn_valid,
    luhn_valid, normalize_for_matching, privacy_mode_env_enabled, redact_ax_elements,
    redact_elements_and_collect_bounds, redact_elements_and_collect_bounds_fast, redact_text,
    redact_text_fast, strip_prompt_injection_delimiters, us_ssn_valid,
};
pub use push_approval::{
    APPROVE_PUBLIC_URL_ENV, DEFAULT_PUSH_TIMEOUT_SECS, PUSH_DEVICE_KEY_ENV, PUSH_PROVIDER_ENV,
    PUSH_TOKEN_ENV, PUSH_URL_ENV, PushApprovalConfig, PushApprovalNotifier, PushHttpRequest,
    PushHttpResponse, PushHttpTransport, PushProviderKind, UreqPushHttpTransport,
    compute_webhook_hmac_sha256, sanitize_push_text, verify_webhook_hmac_sha256,
};
pub use quarantine::{HIDInputQuarantine, QuarantineRecord};
pub use scripting::{
    DEFAULT_CPU_SLICE_MS, DEFAULT_REPL_IDLE_TTL_SECS, DEFAULT_REPL_MEMORY_BYTES, MAX_REPL_SESSIONS,
    ReplConfig, ReplEvalOptions, ReplEvalResult, ReplStatus, SavedScript, ScriptRunOptions,
    ScriptRunResult, ScriptSandboxConfig, StickyReplManager, StickyReplSession, builtin_scripts,
    find_script, list_scripts, quickjs_api_help, run_script, run_script_with_config,
};
pub use secrets::{
    CliVaultSecretProvider, CompositeSecretProvider, DEFAULT_EPHEMERAL_SCRUB_TTL,
    EPHEMERAL_SCRUB_PLACEHOLDER, EnvSecretProvider, EphemeralSecretScrubber, FdSecretProvider,
    FdSecretReader, FillSecretRequest, InMemorySecretProvider, KeychainOs, KeychainSecretProvider,
    OperatorSecretBindings, OsFdSecretReader, SECRET_BINDINGS_ENV, SECRET_BINDINGS_FILENAME,
    SecretAccessScope, SecretCommandOutput, SecretCommandRunner, SecretCommandSpec, SecretHandle,
    SecretProvider, TokioSecretCommandRunner, ZeroizingSecret, is_secure_or_otp_ax_element,
};
pub use security_binding::{
    ApprovalActionClass, DEFAULT_MAX_BBOX_DRIFT, DEFAULT_MAX_DHASH_DISTANCE, ScreenBindingContext,
    TargetBbox, dhash_hamming_distance, hash_target_label, verify_screen_binding_with_ttl,
};
pub use selector::{
    Selector, TextMatch, dedupe_targets, normalize_nfc, parse_selector, parse_selector_value,
    resolve_one,
};
pub use service::{
    ACTIVE_DISPLAY_STREAM_FILENAME, BatchOptions, BottomChromeObstruction, FLOW_MAX_DEPTH,
    FillTargetMeta, FlowCondition, FlowConditionState, ObserveOptions, PhoneAction, PhoneClient,
    PhoneObservation, ReadOptions, RegionCrop, SAFE_BOTTOM_CHROME_MARGIN_PT, StrokePoint,
    StrokeSpec, WaitAuthOptions, WaitOptions, WaitReadyOptions, detect_bottom_chrome_obstruction,
    enrich_vision_elements_with_ax, resolve_post_fill_value,
};
pub use steering::{
    DEFAULT_STEERING_CAPACITY, STEERING_QUEUE_FILENAME, SteeringMessage, SteeringQueue,
    TakeoverObservationGuard, TakeoverObservationStatus,
};
pub use trajectory::{
    AgentTranscriptTurn, AttachTranscriptReport, AttachedTranscriptRecord, ClaudeHookPayload,
    CompileFormat, CompiledTrajectoryFlow, DEFAULT_TRAJECTORY_MAX_SESSIONS,
    DEFAULT_TRAJECTORY_MAX_TOTAL_BYTES, FailureRootCause, MCP_META_PARAM_KEY,
    STITCHED_SCHEMA_VERSION, StepDiffEntry, StepRecordInput, StepToken, StitchedTrajectory,
    TRAJECTORY_CALL_CONTEXT, TRAJECTORY_CALL_META, TRAJECTORY_CAPTURE_ENV, TRAJECTORY_DIR_ENV,
    TRAJECTORY_MAX_SESSIONS_ENV, TRAJECTORY_MAX_TOTAL_BYTES_ENV, TRAJECTORY_SCHEMA_VERSION,
    TRAJECTORY_TRACE_ID_ENV, TrajectoryAnnotationUpdate, TrajectoryAnnotations,
    TrajectoryArtifactRef, TrajectoryCallContext, TrajectoryCallMeta, TrajectoryCollector,
    TrajectoryCompileOptions, TrajectoryConfig, TrajectoryDiffReport, TrajectoryEnableSource,
    TrajectoryEnvironment, TrajectoryLockInfo, TrajectoryLockSnapshot, TrajectoryManifest,
    TrajectorySessionSummary, TrajectoryStatus, TrajectoryStep, TrajectorySummary,
    TranscriptToolCall, annotate_trajectory_session, attach_agent_transcript,
    attach_agent_transcript_with_fallbacks, compile_steps_to_flow, compile_trajectory_to_flow,
    current_call_context, diff_trajectory_runs, diff_trajectory_steps, gc_trajectory_root,
    gc_trajectory_root_from_env, image_dimensions_from_bytes, inspect_local_trajectory_status,
    is_strict_true, list_trajectory_sessions, load_trajectory_session, parse_claude_hook_stdin,
    redact_trajectory_step, redact_trajectory_text, redact_trajectory_value, resolve_session_dir,
    resolve_session_dir_for_hook, sanitize_request_for_trajectory,
    sanitize_response_for_trajectory, save_compiled_flow, take_mcp_meta,
};
pub use unlock::UnlockRequest;
