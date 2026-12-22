//! `agent-iphone-mcp`: Reusable MCP JSON-RPC 2.0 stdio and Streamable HTTP server crate
//! with full (30-tool) and compact (5-tool) profiles, dynamic workflow loading,
//! Codex `ui://` MCP App sidebar resource, OAuth 2.1 + RFC 7591 DCR, bounded sessions,
//! and `phone_audio` system audio perception.

#![forbid(unsafe_code)]

pub mod audio;
pub mod http_server;
pub mod oauth;
pub mod schema_compat;
pub mod schemas;
pub mod server;
pub mod workflows;

pub use audio::{
    AudioError, AudioTranscriber, AudioTranscriberConfig, AudioTranscriptResult,
    DEFAULT_SILENCE_GATE_DBFS, compute_rms_dbfs, compute_rms_dbfs_f32, confine_audio_path,
    discover_whisper_server_binary, discover_whisper_server_url, encode_wav_pcm16,
    is_below_silence_gate, parse_wav_pcm16, server_whisper_bin_from_env,
    server_whisper_model_from_env, shutdown_resident_whisper_servers,
};
pub use http_server::{
    BoundedSessionManager, HttpMcpConfig, HttpSession, serve_http, serve_http_on_listener,
    serve_http_on_listener_with_config, serve_http_on_listener_with_state,
};
pub use oauth::{
    AccessTokenInfo, AuthorizeRequest, DcrRequest, OAuthConfig, OAuthError, OAuthServer,
    RegisteredClient, TokenRequest, TokenResponse, compute_pkce_s256_challenge,
    validate_redirect_uri, verify_pkce_s256,
};
pub use schema_compat::{
    ANTHROPIC_STRICT_MAX_OPTIONAL_PARAMS, ANTHROPIC_STRICT_MAX_TOOLS,
    ANTHROPIC_STRICT_MAX_UNION_PARAMS, ArgumentValidationError, CODEX_COMPACTION_THRESHOLD_BYTES,
    CatalogCompileReport, CompileDiagnostic, CompileOptions, CompileResult,
    DEFAULT_CATALOG_BUDGET_BYTES_COMPACT, DEFAULT_CATALOG_BUDGET_BYTES_FULL, DecoderKind,
    Enforcement, Fidelity, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES, SchemaProfile, SchemaViolation,
    TargetProfileMetadata, canonical_tools_json, canonicalize_json, catalog_fingerprint_sha256,
    compile_catalog_for_profile, compile_schema_for_profile, compile_schema_with_options,
    decode_wire_arguments, normalize_integer_floats, normalize_schema_for_profile,
    sanitize_untrusted_text, strip_wire_null_optionals, validate_arguments_against_source,
    validate_catalog, validate_schema_for_profile,
};
pub use schemas::{
    AudioParams, ManageWorkflowsParams, McpToolDefinition, ToolProfile,
    build_compact_tool_definitions, build_semantic_tool_definitions, build_tool_definitions,
    build_tool_definitions_for_profile, build_tool_definitions_for_profiles, filter_tools,
};
pub use server::{MCP_PROTOCOL_VERSION, McpServer};
pub use workflows::{
    DEFAULT_FRAME_LEASE_SECS, FrameLease, FrameLeaseManager, LIVE_MIRROR_RESOURCE_URI,
    WorkflowGroup, WorkflowRegistry, build_live_mirror_resource_read,
    live_mirror_resource_descriptor, tool_workflow_group, tools_list_changed_notification,
};
