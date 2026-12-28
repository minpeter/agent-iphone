//! `agent-iphone-protocol`: Pure-Rust iOS 27+ CoreDevice, RemotePairing, USB/Wi-Fi
//! userspace tunnel, HID, DisplayService, HEVC MP4 muxer, RemoteAX, and Syslog layer.

#![forbid(unsafe_code)]

pub mod amfi;
pub mod app_package;
pub mod audio_codec;
pub mod ax_archive;
pub mod ax_tree;
pub mod configuration;
pub mod connection_supervisor;
pub mod crashes;
pub mod ddi;
pub mod display_stream;
pub mod dvt_services;
pub mod error;
pub mod hid_keys;
pub mod live_activity;
pub mod lockstate;
pub mod mitm_proxy;
pub mod motion_meter;
pub mod mp4;
pub mod muxd;
pub mod pairing;
pub mod pasteboard_pool;
pub mod preflight;
pub mod push_engine;
pub mod remote_ax;
pub mod session;
pub mod slider;
pub mod svg_path;
pub mod syslog;
pub mod tailnet;
pub mod traffic;
pub mod types;
pub mod verified_input;
pub mod wan_relay;
pub mod wda_fallback;
pub mod wda_signer;
pub mod webview_cdp;
pub mod wifi_discovery;

pub use amfi::{
    AMFI_RSD_SERVICE, AMFI_SERVICE, DeveloperModeActionResult, DeveloperModeStatus,
    accept_developer_mode, enable_developer_mode, get_developer_mode_status,
    get_developer_mode_status_usb, reveal_developer_mode, reveal_developer_mode_usb,
};
pub use app_package::{
    AppInstallSummary, AppPackageMetadata, INSTALLATION_PROXY_RSD_SERVICE,
    INSTALLATION_PROXY_SERVICE, InstallationProxyRsdOrUsb, PUBLIC_STAGING_DIR, ResolvedUrlTarget,
    build_url_scheme_map, extract_info_plist_from_ipa_bytes, extract_url_schemes_from_plist,
    inspect_ipa_bytes, pack_app_dir_to_ipa_bytes, parse_info_plist_metadata, prepare_ipa_package,
    prepare_ipa_package_async, resolve_url_target_app, stage_and_install_ipa, validate_url,
};

pub use audio_codec::{
    AudioDecodeReport, DecodedPcmAudio, RTP_PT_DVI4_8K, RTP_PT_DVI4_11K, RTP_PT_DVI4_16K,
    RTP_PT_DVI4_22K, RTP_PT_L16_MONO, RTP_PT_L16_STEREO, RTP_PT_PCMA, RTP_PT_PCMU,
    adts_sampling_frequency_index, build_adts_header, decode_adts_aac_in_memory,
    decode_alaw_sample, decode_dvi4_packet, decode_opus_rtp_in_memory, decode_rtp_audio_packets,
    decode_ulaw_sample, downmix_stereo_to_mono, encode_pcm16_wav, extract_rtp_aac_access_units,
    pack_rtp_aac_to_adts, resample_pcm16_mono, transcode_dynamic_rtp_to_wav_0600,
};
pub use ax_archive::{
    DEFAULT_BUDGET, DEFAULT_MAX_DECODED_BYTES, DecodeLimits, KaKey, KaObject, KaValue, MAX_DEPTH,
    TruncationReport,
};
pub use ax_tree::{
    ATTR_CHILDREN, ATTR_FRAME, ATTR_HINT, ATTR_IDENTIFIER, ATTR_IS_ELEMENT, ATTR_LABEL,
    ATTR_LABEL_PLAIN, ATTR_ROLE, ATTR_ROLE_DESCRIPTION, ATTR_TRAITS, ATTR_VALUE,
    ATTR_VISIBLE_CHILDREN, AxAction, AxAnswer, AxAppInfo, AxElement, AxPayload, AxRect, AxScreen,
    Dump, DumpKind, MultiChunkAxAssembler, ObjKey, REQUEST_ACTION, REQUEST_SET_ATTRIBUTE,
    RawElement, RowAnchorRef, action_request, attribute_request, build_screen,
    compute_sibling_context_hash, element_handle, parse_dump, parse_payload, resolve_row_anchor,
    role_name, same_screen, set_attribute_request, trait_names,
};
pub use configuration::{
    CONFIGURATION_RSD_SERVICE, DEVICECONTROL_RSD_SERVICE, DeviceAppearance, DeviceColorFilter,
    DeviceConfigurationSnapshot, DeviceOrientationState, DeviceRotationDirection,
    read_device_configuration, rotate_device_orientation, sanitize_coredevice_unit_float,
    set_device_appearance, set_device_increase_contrast, set_device_liquid_glass_opacity,
    set_device_reduce_motion, set_device_reduce_transparency, set_device_show_borders,
    set_device_text_size,
};
pub use connection_supervisor::{
    ConnectionSupervisor, DEFAULT_HEARTBEAT_INTERVAL_SECS, DEFAULT_LOCKDOWN_PORT,
    DEFAULT_RESCAN_THROTTLE, EndpointCache, HeartbeatState, HeartbeatTerminationReason,
    LiveHeartbeatMonitor, PersistedEndpoint, RouteCandidate, RouteConnector, RoutePolicy,
    RouteSource, RouteTransport, ScopedEndpoint, SessionInvalidationConnector,
    SupervisedMutationOutcome, SupervisedSession, SupervisorConfig, TunnelEndEvent,
    default_endpoint_cache_path, order_candidates, shared_endpoint_cache,
};
pub use crashes::{
    AFC_CRASH_REPORTS_DIR, BatteryThermalInfo, BatteryThermalLevel, CrashFilter,
    CrashReportContent, CrashReportEntry, CrashReportSummary, DIAGNOSTICS_RELAY_SERVICE,
    TemperatureSource, classify_battery_thermal_level, fetch_diagnostics_ioregistry,
    fetch_diagnostics_mobilegestalt, fetch_usb_battery_thermal_info, fetch_usb_crash_reports_afc,
    filter_crash_entries, get_battery_thermal_info, infer_process_name, is_crash_report_filename,
    list_crash_reports_afc, normalize_battery_temperature_celsius, parse_battery_thermal_info,
    parse_crash_summary, read_crash_report_afc,
};
pub use ddi::{
    AutoDdiBundle, CRYPTEX_DDI_FILES, CryptexDdiArtifact, CryptexDdiManifest, CryptexDdiStore,
    CryptexMounter, DDI_BASE_URL_ENV, DEFAULT_MAX_DDI_ARTIFACT_BYTES, DdiArtifactFetcher,
    DdiInstallOutcome, DdiInstallPlan, DdiInstallState, DdiVerifyResult, HttpOrLocalDdiFetcher,
    PERSONALIZED_DDI_FILES, RSD_SVC_CRYPTEXD, SVC_MOBILE_IMAGE_MOUNTER, default_ddi_cache_dir,
    default_local_ddi_search_roots, discover_local_ddi_dir_for_version,
    discover_local_xcode_ddi_dir, discover_local_xcode_ddi_dir_in, ensure_auto_ddi_bundle,
    ensure_auto_ddi_bundle_blocking, ensure_ddi_installed, find_mounted_ddi_cryptex,
    install_cryptex_ddi, lookup_mounted_ddi_usb, mount_cryptex1_bundle_rsd,
    mount_personalized_ddi_usb, parse_ddi_manifest_json, query_installed_cryptexes_rsd,
    query_installed_ddi_rsd, select_ddi_for_ios_version, sha256_hex, validate_build_manifest_plist,
    verify_sha256_bytes, verify_sha256_file,
};
pub use display_stream::{
    ActiveRecording, DEFAULT_DISPLAY_STREAM_TIMEOUT, DEFAULT_KEYFRAME_STALL_TIMEOUT,
    DEFAULT_ORPHAN_MARKER_TTL_MS, DEFAULT_RCTL_BWE_KBPS, DISCONTINUITY_FIR_COOLDOWN,
    DISPLAY_SERVICE_HEVC_SLICE_FOOTER, DISPLAY_SERVICE_NAME, DisplayServiceErrorKind,
    DisplayStreamMarker, DisplayStreamMode, HID_VIDEO_GATE_ENV, HidAuthGate, KeyframeStallWatchdog,
    LiveAudioPacket, LiveHevcFrame, MediaTapAction, RCTL_FREEZE_PACKET_THRESHOLD,
    RctlFreezeWatchdog, RecordingStatus, RtcpReceiverStats, RtpPacketLossStats,
    RtpPacketLossTracker, ScreenMediaStream, StreamHealth, StreamStallKind,
    VIDEO_LIVENESS_INTERVAL, VIDEO_RCTL_INTERVAL, VIDEO_STALL_RECOVERY_INTERVAL,
    build_avconference_rctl, build_selective_stop_media_stream_xpc, classify_display_service_error,
    collect_orphan_stream_ssrcs, default_display_stream_markers_path, default_hid_gate_stream_mode,
    display_server_status_is_inactive, extract_remote_ssrc_from_answer_blob,
    extract_remote_ssrc_from_start_response, hid_gate_mode_from_env_value, is_16bit_png,
    is_coredevice_error_9022, normalize_png_16bit_to_8bit, normalize_png_16bit_to_8bit_async,
    plan_media_tap_transition, rctl_clock_1024hz, reap_orphaned_display_streams,
    start_screen_media_stream, start_screen_media_stream_with_mode,
    start_screen_media_stream_with_timeout, stop_media_streams_by_ssrc,
    strip_display_service_hevc_footer,
};
pub use dvt_services::{
    ConditionInducerGroupInfo, ConditionInducerProfileInfo, EnergyMetrics, GraphicsMetrics,
    SysmonMetrics, disable_condition_inducer, enable_condition_inducer, list_condition_inducers,
    sample_energy_metrics, sample_graphics_metrics, sample_sysmon_metrics,
};
pub use error::{ProtocolError, ProtocolResult};
pub use hid_keys::{
    APPLE_VENDOR_KEYBOARD_PAGE, APPLE_VENDOR_TOP_CASE_PAGE, APPLE_VENDOR_USAGE_PAGE,
    HardwareButton, INDIGO_KEEP_AWAKE_USAGE_CODE, INDIGO_KEEP_AWAKE_USAGE_PAGE, KeyChord,
    MOD_LEFT_ALT, MOD_LEFT_CTRL, MOD_LEFT_GUI, MOD_LEFT_SHIFT, TELEPHONY_USAGE_PAGE,
    ascii_char_to_hid, named_key_usage, parse_key_combo, requires_pasteboard_typing,
};
pub use live_activity::{
    LiveActivityAction, LiveActivityInfo, LiveActivityPresentation,
    correlate_bundle_id_from_syslog, extract_live_activities,
};
pub use lockstate::{
    AxProbeSignal, EffectiveLockClassification, EffectiveLockInputs, LockStateResult,
    classify_effective_lock_state, classify_lock_from_ax, evaluate_effective_lock_state,
    fallback_on_lockstate_error, parse_lockstate_response,
};
pub use mitm_proxy::{
    DEFAULT_LEAF_CACHE_CAPACITY, DEFAULT_MAX_MITM_EXCHANGES, DEFAULT_PINNED_PASSTHROUGH_TTL,
    MAX_MITM_BODY_PREVIEW_BYTES, MITM_SETUP_HOST, MitmCertificateAuthority, MitmHttpExchange,
    MitmProxyConfig, MitmProxyHandle, MitmTrafficProxy, is_forbidden_upstream_ip,
    is_forbidden_upstream_ip_with_policy, is_sensitive_bypass_host, redact_http_headers,
    scrub_body_preview,
};
pub use motion_meter::{
    DEFAULT_MOTION_FLOOR_PERCENTILE, DEFAULT_MOTION_MIN_BASELINE_SAMPLES,
    DEFAULT_MOTION_MIN_DELTA_BYTES, DEFAULT_MOTION_RATIO, DEFAULT_MOTION_SETTLE_FRAMES,
    DEFAULT_MOTION_WINDOW_FRAMES, MotionMeter, MotionMeterConfig, MotionReading, MotionState,
};
pub use mp4::{
    DEFAULT_CHUNK_SAMPLES, DEFAULT_TIMESCALE, Mp4Writer, NAL_AUD, NAL_PPS, NAL_SPS, NAL_VPS,
    ParameterSets, SpsInfo, build_hvcc, build_moov, chunk_offset_box, guarded_rtp_timestamp_delta,
    is_keyframe_nal, nal_type, parse_sps, rotation_matrix, sample_from_nals, split_annex_b_nals,
    ticks_from_duration,
};
pub use pairing::{
    DEFAULT_WIFI_PAIRING_PORT, PairingSearchDirStatus, SavedWifiEndpoint,
    discover_cached_remote_pairings, format_missing_remote_pairing_error, inspect_pairing_dir_path,
    inspect_remote_pairing_dirs, list_saved_wifi_endpoints, list_saved_wifi_endpoints_from_paths,
    load_rp_pairing_bytes, load_rp_pairing_file, load_rp_pairing_file_async, primary_pairing_dir,
    remote_pairing_file_path, remote_pairing_search_dirs, remove_wifi_endpoint,
    save_rp_pairing_file, save_rp_pairing_file_async, save_rp_pairing_file_in_dir,
    save_wifi_endpoint, saved_wifi_devices_path, system_hostname_for_pairing,
};
pub use pasteboard_pool::{
    AGENT_PASTEBOARD_SOURCE_NAME, ClipboardContent, DEFAULT_MAX_PASTEBOARD_BYTES,
    DEFAULT_PASTEBOARD_READBACK_TIMEOUT, DEFAULT_PASTEBOARD_RETRY_DELAY,
    DEFAULT_PASTEBOARD_VERIFY_ATTEMPTS, MAX_PASTEBOARD_BACKUP_BYTES, PasteboardBackup,
    PasteboardChannelKind, PasteboardChannelState, PasteboardOpKind, PasteboardPool,
    PasteboardPoolConfig, PasteboardPoolSnapshot, PasteboardReader, PasteboardRestoreReceipt,
    PasteboardSourceMetadata, PasteboardWriteItem, PasteboardWriteReceipt, PasteboardWriter,
    build_set_pasteboard_xpc, is_smart_insert_space_diff, strip_ios_smart_insert_around_paste,
    strip_ios_smart_insert_space,
};
pub use preflight::{
    DEFAULT_CRYPTEX_INSTALL_TIMEOUT, DdiBuildInfo, DdiMountMechanism, DerivedIosCapabilities,
    DeviceBasicsProbe, IosOsVersion, PreflightCode, PreflightProbe, PreflightReport,
    PreflightSnapshot, PreflightStage, RSD_FEAT_LAUNCH_APP, RSD_FEAT_PASTEBOARD,
    RSD_FEAT_START_MEDIA_STREAM, RSD_FEAT_UNIVERSAL_HID, RSD_SVC_APP_SERVICE, RSD_SVC_DISPLAY,
    RSD_SVC_PASTEBOARD, RSD_SVC_REMOTE_AX, RSD_SVC_UNIVERSAL_HID, RsdServiceEntry,
    ServiceDiagnostic, StageResult, evaluate_preflight, run_ios_preflight,
};
pub use push_engine::{
    COREDEVICE_FEATURE_DISPLAY_INFO_UPDATES, COREDEVICE_FEATURE_FETCH_DDI_METADATA,
    COREDEVICE_FEATURE_OBSERVE_DARWIN_NOTIFICATION, COREDEVICE_FEATURE_STREAM_PROCESS_LIST,
    CoreDevicePushCapabilities, DARWIN_NOTIFY_APP_INSTALLED, DARWIN_NOTIFY_FRONTMOST_APP_CHANGED,
    DARWIN_NOTIFY_HAS_BLANKED_SCREEN, DARWIN_NOTIFY_KEYBAG_LOCK_STATUS, DARWIN_NOTIFY_LOCKSTATE,
    DARWIN_NOTIFY_RINGER_STATE, DTMOTIOND_FEATURE_ORIENTATION_CONTROL,
    DTMOTIOND_FEATURE_SIMULATE_SHAKE, DTMOTIOND_SERVICE, DarwinNotificationName, DarwinPushEngine,
    DarwinPushEvent, DarwinPushSnapshot, DisplayAodState,
};
pub use remote_ax::{AxReadOptions, POST_DUMP_QUIESCENCE, REMOTE_AX_SERVICE, RemoteAxConnection};
pub use session::{
    ConnectionConfig, DEFAULT_IO_TIMEOUT_SECS, DEFAULT_STREAM_ITEM_TIMEOUT_SECS,
    DRAG_RELEASE_SETTLE, INDIGO_HID_SERVICE_NAME, INDIGO_POST_RELEASE_SETTLE, MIN_TUNNEL_MSS,
    PINCH_INITIAL_HOLD, PINCH_LIFT_SETTLE_FRAMES, PINCH_LIFT_SETTLE_INTERVAL, ProtocolSession,
    SharedProtocolSession, StrokeSegment, TAILNET_IP_ENV, TAILSCALE_TUNNEL_MSS, TOUCH_PRIMER_COORD,
    TOUCH_TRANSPORT_ENV, TouchTransport, TunnelTransport, USB_TUNNEL_MSS, WIFI_LAN_TUNNEL_MSS,
    compute_wifi_tunnel_mss, darwin_notification_invalidates_ax, default_stroke_samples,
    default_touch_transport, deterministic_rsd_host_uuid, discover_devices,
    discover_devices_with_options, ease_out_cubic, effective_stroke_duration,
    effective_transport_mode, estimate_stroke_batch_frames, extract_coredevice_error_code,
    hid_u16_to_indigo_normalized, is_coredevice_error_10004_message,
    is_coredevice_launch_pid_error, is_getlockstate_unimplemented_error, is_micro_stroke,
    is_pair_verify_failed_error, is_screenshot_format_rejected_error,
    is_transient_screenshot_error, micro_loop_seam_extension, pair_remote_over_usb,
    parse_touch_transport, plan_drag_trajectory, plan_pinch_contacts, resample_stroke_path,
    resample_stroke_path_with_corners, resolve_touch_transport_with_indigo_available, smoothstep,
    split_wifi_host_and_port, stroke_batch_timeout_extra, verify_wifi_endpoint,
};
pub use slider::{
    DEFAULT_SLIDER_DAMPING, DEFAULT_SLIDER_KP, DEFAULT_SLIDER_MAX_ITERATIONS,
    DEFAULT_SLIDER_MAX_STALLS, DEFAULT_SLIDER_MAX_STEP, DEFAULT_SLIDER_MIN_STEP,
    DEFAULT_SLIDER_STALL_EPSILON, DEFAULT_SLIDER_TOLERANCE, SliderConfig, SliderController,
    SliderOrientation, SliderStepAction, parse_ax_slider_ratio,
};
pub use svg_path::{SvgPathTransform, flatten_svg_path};
pub use syslog::{SyslogEntry, SyslogFilter, SyslogHandle, SyslogRingBuffer, SyslogStatus};
pub use tailnet::{
    DEFAULT_LOOPBACK_VIRTUAL_IPV4_CLIENT, DEFAULT_LOOPBACK_VIRTUAL_IPV4_PEER,
    DEFAULT_LOOPBACK_VIRTUAL_IPV6_CLIENT, DEFAULT_LOOPBACK_VIRTUAL_IPV6_PEER,
    DEFAULT_LOOPBACK_VPN_MTU, DEFAULT_TAILNET_RTT_MS, LoopbackPacketReflector,
    LoopbackVpnDescriptor, MAX_LOOPBACK_VPN_MTU, MIN_LOOPBACK_VPN_MTU, TailnetTarget,
    TailnetTimeoutProfile, fold_rfc1071_sum, ipv4_header_checksum, ipv4_transport_checksum,
    ipv6_transport_checksum, is_tailnet_ip, is_tailscale_ipv4, is_tailscale_ipv6,
    probe_remote_pairing_port_concurrent, probe_remote_pairing_tcp_preflight, rfc1071_checksum,
    validate_tailnet_ip,
};
pub use traffic::{
    DissectedPacket, HttpPacketSummary, MAX_TRAFFIC_CAPTURE_PACKETS, PCAPD_RSD_SERVICE,
    PCAPD_SERVICE, TrafficCaptureReport, capture_pcapd_traffic, dissect_device_packet,
    parse_dns_qname, parse_http1_summary, parse_tls_client_hello_sni, redact_sensitive_url_query,
    report_from_mitm_exchanges, write_packets_to_pcap_0600,
};
pub use types::{
    AppInfoEntry, CachedIconLayout, DeviceClass, DiscoveredDevice, FileDomain, FileTransport,
    IconEntry, IconLayoutResult, Orientation, PhysicalDeviceInfo, TransportKind,
    default_icon_cache_dir, icon_cache_path_in_dir, load_icon_cache, load_icon_cache_in_dir,
    parse_springboard_icon_state, plist_to_json, save_icon_cache, save_icon_cache_in_dir,
};
pub use verified_input::{
    ActiveAlertInfo, AlertButtonInfo, AlertButtonKind, DEFAULT_DOUBLE_TAP_HOLD,
    DEFAULT_HID_FIRST_RTP_TIMEOUT, DEFAULT_HID_POST_RTP_SETTLE, DEFAULT_INPUT_READBACK_TIMEOUT,
    DEFAULT_TAP_HOLD, DEFAULT_TAP_HOLD_SECS, EDIT_MENU_PASTE_SF_SYMBOL, EditMenuPasteTarget,
    GestureGeometryFence, HidWarmupPolicy, HidWarmupReceipt, HidWarmupSource, InputObservation,
    InputOutcome, InputWarning, InputWarningCode, KEYBOARD_ATTACH_SETTLE_DELAY,
    MAIN_KEYBOARD_SURFACE_NAME, MAX_HID_UTF16_CHUNK_UNITS, MAX_TAP_HOLD_SECS, MIN_TAP_HOLD_SECS,
    PastePopupDetection, RECOMMENDED_PASTE_SETTLE_DELAY, SLOW_DEVICE_FALLBACK_SETTLE,
    TOUCH_GAP_DELAY, TOUCH_POST_RELEASE_SETTLE, TOUCH_RELEASE_SETTLE_DELAY, VerifiedFillOptions,
    detect_active_alert, detect_allow_paste_popup, evaluate_value_change,
    find_edit_menu_paste_target, normalize_formatted_value, sanitize_tap_hold_secs,
    split_utf16_chunks, verify_main_keyboard_attached, wait_for_hid_warmup,
};
pub use wan_relay::{
    DEFAULT_MAX_RELAY_ROOMS, DEFAULT_RELAY_IDLE_TIMEOUT, LocalPortForwardHandle,
    MAX_RELAY_FRAME_BYTES, PairingSecret, RELAY_PROTOCOL_VERSION, RELAY_ROOM_MAGIC, RelayFrame,
    RelayMcpHandler, RelayRole, RelaySessionCrypto, RelaySessionRx, RelaySessionTx,
    RelayTcpChannel, WanRelayBridgeConfig, WanRelayMuxBridge, WanRelayMuxController,
    WanRelayServer, WanRelayServerConfig, WanRelayServerHandle,
};
pub use wda_fallback::{
    DEFAULT_WDA_CONNECT_TIMEOUT, DEFAULT_WDA_MJPEG_PORT, DEFAULT_WDA_PORT,
    DEFAULT_WDA_REQUEST_TIMEOUT, DEFAULT_WDA_RUNNER_BUNDLE_ID, TransportStrategy, WdaClientConfig,
    WdaHttpMethod, WdaHttpRequest, WdaSourceFormat, build_wda_create_session_request,
    build_wda_delete_session_request, build_wda_screenshot_request, build_wda_source_request,
    build_wda_status_request, build_wda_tap_request,
};
pub use wda_signer::{
    CS_CODEDIRECTORY_VERSION, CS_EXECSEG_MAIN_BINARY, CS_HASH_SIZE_SHA256, CS_HASHTYPE_SHA256,
    CS_PAGE_SHIFT, CS_PAGE_SIZE, CSMAGIC_BLOBWRAPPER, CSMAGIC_CODEDIRECTORY,
    CSMAGIC_EMBEDDED_DER_ENTITLEMENTS, CSMAGIC_EMBEDDED_ENTITLEMENTS, CSMAGIC_EMBEDDED_SIGNATURE,
    CSMAGIC_REQUIREMENTS, CSSLOT_CODEDIRECTORY, CSSLOT_DER_ENTITLEMENTS, CSSLOT_ENTITLEMENTS,
    CSSLOT_INFOSLOT, CSSLOT_REQUIREMENTS, CSSLOT_RESOURCEDIR, CSSLOT_SIGNATURESLOT,
    CmsVerifySummary, FAT_CIGAM, FAT_MAGIC, LC_CODE_SIGNATURE, LC_SEGMENT_64, MH_EXECUTE,
    MH_MAGIC_64, MachOSignOptions, MachOSignatureReport, MachOSigner,
    PACKET_TUNNEL_EXTENSION_POINT, ProvisioningProfileInfo, SignIpaOptions, SignedIpaReport,
    SigningIdentity, build_cms_signed_data, build_cms_signed_data_with_chain,
    build_synthetic_arm64_macho64, csr_der_to_pem, decode_x509_certs_pem_or_der,
    encode_entitlements_der, generate_code_resources_plist, generate_development_csr_der,
    generate_rsa2048_keypair, generate_self_signed_dev_cert_der, parse_mobileprovision_plist,
    resign_ipa_with_identity, resolve_confined_bundle_executable, unpack_ipa_bytes_to_dir,
    verify_cms_signed_data, verify_macho_code_signature, verify_signing_materials,
    verify_x509_cert_signed_by,
};
pub use webview_cdp::{
    CdpConsoleEntry, CdpEvalResult, CdpEvent, CdpNetworkEntry, CdpRequest, CdpResponse,
    MAX_WEBINSPECTOR_FRAME_BYTES, RPC_APPLICATION_SENT_DATA, RPC_APPLICATION_SENT_LISTING,
    RPC_FORWARD_GET_LISTING, RPC_FORWARD_SOCKET_DATA, RPC_FORWARD_SOCKET_SETUP,
    RPC_REPORT_CONNECTED_APPS, RPC_REPORT_IDENTIFIER, WEBINSPECTOR_RSD_SERVICE,
    WEBINSPECTOR_SERVICE, WebInspectorApp, WebInspectorMessage, WebViewTarget,
    build_cdp_console_enable_request, build_cdp_dom_get_document_request,
    build_cdp_dom_get_outer_html_request, build_cdp_dom_query_selector_all_request,
    build_cdp_evaluate_request, build_cdp_network_enable_request, build_cdp_runtime_enable_request,
    build_dom_fallback_js_expression, decode_webinspector_frame,
    encode_webinspector_blank_followup_frame, encode_webinspector_frame, extract_socket_data,
    new_connection_id, parse_application_listing, parse_cdp_console_event, parse_cdp_dom_node_ids,
    parse_cdp_dom_outer_html, parse_cdp_dom_root_node_id, parse_cdp_evaluate_response,
    parse_cdp_network_event, parse_connected_applications, read_webinspector_message,
    run_webinspector_eval_over_stream, run_webinspector_inspect_rich_over_stream,
    run_webinspector_list_over_stream, write_webinspector_message,
    write_webinspector_message_with_followup,
};
pub use wifi_discovery::{
    DEFAULT_LOCKDOWN_HEARTBEAT_INTERVAL, DEFAULT_MAX_MISSED_HEARTBEATS, DiscoveredWifiService,
    LockdownHeartbeatEntry, LockdownHeartbeatTracker, MDNS_MULTICAST_V4, MDNS_MULTICAST_V6,
    MDNS_PORT, MdnsPacket, MdnsRdata, MdnsRecord, SERVICE_APPLE_MOBDEV2, SERVICE_REMOTE_PAIRING,
    WifiServiceKind, build_ios_wifi_discovery_query, build_mdns_ptr_query,
    discover_local_ipv4_interfaces, extract_ios_wifi_services, match_remote_pairing_service,
    mdns_service_matches_pairing, merge_discovered_wifi_service, parse_auth_tag, parse_mdns_packet,
    parse_txt_records, probe_ios_wifi_mdns, probe_ios_wifi_mdns_at,
};
