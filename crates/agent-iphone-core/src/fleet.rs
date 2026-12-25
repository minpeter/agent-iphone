//! Multi-device concurrent [`DeviceFleetRouter`] with isolated per-UDID runtime
//! directories, control locks, and E-STOP state.
//!
//! Routes requests for a default device with zero extra allocation while dynamically
//! constructing and caching isolated [`PhoneClient`] instances under
//! `<base_runtime_dir>/devices/<sanitized_udid>` for additional concurrent devices.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::error::{CoreError, CoreResult};
use crate::service::PhoneClient;

/// Factory callback producing an isolated [`PhoneClient`] for a validated UDID.
pub type FleetClientFactory = Arc<dyn Fn(&str) -> CoreResult<Arc<PhoneClient>> + Send + Sync>;

/// Validate and normalize a device UDID / serial identifier.
///
/// Permits `[A-Za-z0-9._:-]{3,64}` and rejects path traversal (`..`, `/`, `\`),
/// leading dots, and control characters.
pub fn validate_udid(raw: &str) -> CoreResult<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 3 || trimmed.len() > 64 {
        return Err(CoreError::coded(
            "INVALID_UDID",
            format!(
                "Invalid device UDID {raw:?}: expected 3..=64 characters matching [A-Za-z0-9._:-]."
            ),
        ));
    }
    if trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.starts_with('.')
    {
        return Err(CoreError::coded(
            "INVALID_UDID",
            format!("Invalid device UDID {raw:?}: path traversal characters are forbidden."),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-'))
    {
        return Err(CoreError::coded(
            "INVALID_UDID",
            format!(
                "Invalid device UDID {raw:?}: contains disallowed characters (allowed: [A-Za-z0-9._:-])."
            ),
        ));
    }
    Ok(trimmed.to_string())
}

/// Sanitize a validated UDID into a cross-platform-safe directory component
/// (replacing `:` with `_` for Windows / macOS compatibility).
pub fn sanitize_udid_for_path(udid: &str) -> CoreResult<String> {
    let validated = validate_udid(udid)?;
    Ok(validated.replace(':', "_"))
}

/// Compute the isolated per-device runtime directory `<base>/devices/<sanitized_udid>`.
///
/// On case-sensitive filesystems (e.g. Linux), if `<base>/devices` already contains an existing
/// directory matching `sanitized` case-insensitively (`eq_ignore_ascii_case`), returns that
/// existing directory so `--device 00008140-000a...` and `--device 00008140-000A...` ALWAYS
/// converge on the exact same directory and `estop.json` (`N5`).
pub fn device_runtime_dir_for(base_runtime_dir: &Path, udid: &str) -> CoreResult<PathBuf> {
    let validated = validate_udid(udid)?;
    let sanitized = sanitize_udid_for_path(&validated)?;
    let devices_root = base_runtime_dir.join("devices");
    if devices_root.is_dir()
        && let Ok(entries) = std::fs::read_dir(&devices_root)
    {
        let mut ci_matches: Vec<PathBuf> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if let Some(name) = entry.file_name().to_str() {
                if name == sanitized {
                    return Ok(path);
                }
                if name.eq_ignore_ascii_case(&sanitized) {
                    ci_matches.push(path);
                }
            }
        }
        if !ci_matches.is_empty() {
            ci_matches.sort();
            return Ok(ci_matches.remove(0));
        }
    }
    Ok(devices_root.join(sanitized))
}

#[derive(Clone)]
struct RegisteredEntry {
    udid: String,
    client: Arc<PhoneClient>,
}

/// Concurrent multi-device fleet router mapping device UDIDs to isolated [`PhoneClient`]s.
pub struct DeviceFleetRouter {
    default_client: Arc<PhoneClient>,
    default_udid: Option<String>,
    base_runtime_dir: PathBuf,
    clients: RwLock<HashMap<String, RegisteredEntry>>,
    factory: Option<FleetClientFactory>,
}

impl DeviceFleetRouter {
    /// Create a fleet router anchored around a default [`PhoneClient`].
    pub fn new(default_client: Arc<PhoneClient>, default_udid: Option<String>) -> Self {
        let base_runtime_dir = default_client.runtime_dir().to_path_buf();
        let default_udid = default_udid.and_then(|u| {
            let trimmed = u.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        if let Some(ref def) = default_udid {
            default_client.set_primary_udid(Some(def.clone()));
        }
        Self {
            default_client,
            default_udid,
            base_runtime_dir,
            clients: RwLock::new(HashMap::new()),
            factory: None,
        }
    }

    /// Attach a dynamic factory invoked on cache miss when resolving a new UDID.
    pub fn with_factory(mut self, factory: FleetClientFactory) -> Self {
        self.factory = Some(factory);
        self
    }

    /// Override the base runtime directory used for per-device subdirs
    /// (`<base_runtime_dir>/devices/<sanitized_udid>`).
    pub fn with_base_runtime_dir(mut self, base_runtime_dir: PathBuf) -> Self {
        self.base_runtime_dir = base_runtime_dir;
        self
    }

    pub fn default_client(&self) -> &Arc<PhoneClient> {
        &self.default_client
    }

    pub fn default_udid(&self) -> Option<&str> {
        self.default_udid.as_deref()
    }

    pub fn base_runtime_dir(&self) -> &Path {
        &self.base_runtime_dir
    }

    /// Compute the isolated per-device runtime directory under this router's base dir.
    pub fn device_runtime_dir(&self, udid: &str) -> CoreResult<PathBuf> {
        device_runtime_dir_for(&self.base_runtime_dir, udid)
    }

    /// Resolve a target device UDID to its isolated [`PhoneClient`].
    ///
    /// - `None`, empty string, or a case-insensitive match for `default_udid` returns
    ///   `Arc::clone(&self.default_client)` with zero allocation.
    /// - Any other UDID is strictly validated (`[A-Za-z0-9._:-]{3,64}`, rejecting path
    ///   traversal), looked up in the client cache, or created via the configured factory.
    pub fn resolve(&self, requested_udid: Option<&str>) -> CoreResult<Arc<PhoneClient>> {
        let Some(raw) = requested_udid else {
            return Ok(Arc::clone(&self.default_client));
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Arc::clone(&self.default_client));
        }
        if let Some(ref def) = self.default_udid
            && trimmed.eq_ignore_ascii_case(def)
        {
            return Ok(Arc::clone(&self.default_client));
        }
        // Prevent split-brain ControlLock when `default_client` was initialized without an
        // explicit `default_udid` (e.g. daemon started without `--udid` or `McpServer`) and
        // a caller passes that same physical device's explicit UDID.
        if let Some(known) = self.default_client.known_udid()
            && trimmed.eq_ignore_ascii_case(&known)
        {
            return Ok(Arc::clone(&self.default_client));
        }

        let validated = validate_udid(trimmed)?;
        let key = validated.to_ascii_lowercase();

        // Fast-path read lock lookup.
        {
            let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.get(&key) {
                return Ok(Arc::clone(&entry.client));
            }
        }

        // Cache miss: invoke factory under double-checked write lock.
        let factory = self.factory.as_ref().ok_or_else(|| {
            CoreError::with_details(
                "DEVICE_NOT_REGISTERED",
                format!(
                    "No PhoneClient registered for UDID {validated:?} and no fleet factory is configured."
                ),
                Some("Register the device via DeviceFleetRouter::register_client or configure a factory.".into()),
                serde_json::json!({ "udid": validated }),
            )
        })?;

        let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.get(&key) {
            return Ok(Arc::clone(&entry.client));
        }

        // Ensure isolated per-device runtime dir exists for factory-constructed clients.
        let dev_dir = self.device_runtime_dir(&validated)?;
        let _ = std::fs::create_dir_all(&dev_dir);

        let created = factory(&validated)?;
        guard.insert(
            key,
            RegisteredEntry {
                udid: validated,
                client: Arc::clone(&created),
            },
        );
        Ok(created)
    }

    /// Explicitly register (or replace) a [`PhoneClient`] for a given UDID.
    pub fn register_client(&self, udid: impl Into<String>, client: Arc<PhoneClient>) {
        let raw = udid.into();
        if let Ok(validated) = validate_udid(&raw) {
            let key = validated.to_ascii_lowercase();
            let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
            guard.insert(
                key,
                RegisteredEntry {
                    udid: validated,
                    client,
                },
            );
        }
    }

    /// Fallible variant of [`DeviceFleetRouter::register_client`] that returns `INVALID_UDID`
    /// if the supplied UDID fails validation.
    pub fn try_register_client(
        &self,
        udid: impl Into<String>,
        client: Arc<PhoneClient>,
    ) -> CoreResult<()> {
        let raw = udid.into();
        let validated = validate_udid(&raw)?;
        let key = validated.to_ascii_lowercase();
        let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(
            key,
            RegisteredEntry {
                udid: validated,
                client,
            },
        );
        Ok(())
    }

    /// Remove a cached/registered device client by UDID. Returns `true` if one was removed.
    pub fn remove_client(&self, udid: &str) -> bool {
        let key = udid.trim().to_ascii_lowercase();
        let mut guard = self.clients.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(&key).is_some()
    }

    /// Return a sorted list of all active UDIDs managed by this router (including `default_udid`).
    pub fn list_active_udids(&self) -> Vec<String> {
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        let mut udids: Vec<String> = guard.values().map(|e| e.udid.clone()).collect();
        if let Some(ref def) = self.default_udid
            && !udids.iter().any(|u| u.eq_ignore_ascii_case(def))
        {
            udids.push(def.clone());
        }
        udids.sort();
        udids
    }

    /// Return all unique [`PhoneClient`] instances currently managed by this router
    /// (`default_client` plus any registered/cached per-UDID clients).
    pub fn all_clients(&self) -> Vec<Arc<PhoneClient>> {
        let mut out = vec![Arc::clone(&self.default_client)];
        let guard = self.clients.read().unwrap_or_else(|e| e.into_inner());
        for entry in guard.values() {
            if !out
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &entry.client))
            {
                out.push(Arc::clone(&entry.client));
            }
        }
        out
    }

    /// Spawn a fleet-wide idle watchdog that auto-sleeps `DisplayService` / virtual HID after
    /// `idle_stream_timeout_s` (and optionally keep-awake after `idle_keep_awake_timeout_s`) across
    /// `default_client` and all dynamically resolved per-UDID clients, while also healing any
    /// orphaned `DisplayService` stream markers left by crashed processes.
    pub fn spawn_idle_watchdog(
        self: &Arc<Self>,
        idle_stream_timeout_s: f64,
        idle_keep_awake_timeout_s: f64,
    ) -> tokio::task::JoinHandle<()> {
        self.spawn_idle_watchdog_with_interval(
            idle_stream_timeout_s,
            idle_keep_awake_timeout_s,
            std::time::Duration::from_secs(5),
        )
    }

    pub fn spawn_idle_watchdog_with_interval(
        self: &Arc<Self>,
        idle_stream_timeout_s: f64,
        idle_keep_awake_timeout_s: f64,
        poll_interval: std::time::Duration,
    ) -> tokio::task::JoinHandle<()> {
        let fleet = Arc::clone(self);
        let cfg = PhoneClient::build_idle_lifecycle_config(
            idle_stream_timeout_s,
            idle_keep_awake_timeout_s,
        );
        let poll_interval = poll_interval.max(std::time::Duration::from_millis(10));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(poll_interval).await;
                for client in fleet.all_clients() {
                    let _ = client.run_idle_watchdog_tick(cfg).await;
                }
            }
        })
    }

    /// Put `DisplayService` and virtual HID to sleep across every client in the fleet.
    pub async fn sleep_all(&self, end_keep_awake: bool) {
        let mut set = tokio::task::JoinSet::new();
        for client in self.all_clients() {
            set.spawn(async move {
                let _ = client.daemon_sleep(end_keep_awake).await;
            });
        }
        while set.join_next().await.is_some() {}
    }

    /// Best-effort bounded teardown across all clients in the fleet before process exit,
    /// optionally releasing any control locks owned by an ephemeral session key (e.g. MCP stdio).
    pub async fn teardown_all_on_process_exit(&self, release_ephemeral_session_key: Option<&str>) {
        let session_owned = release_ephemeral_session_key.map(ToString::to_string);
        let mut set = tokio::task::JoinSet::new();
        for client in self.all_clients() {
            let sk = session_owned.clone();
            set.spawn(async move {
                if let Some(ref key) = sk {
                    client.release_control_lock_if_owned(key).await;
                }
                client.teardown_on_process_exit().await;
            });
        }
        while set.join_next().await.is_some() {}
    }

    /// Finalize in-memory trajectory sessions owned by this long-lived server process on shutdown.
    pub fn finalize_trajectories_on_shutdown(&self) {
        for client in self.all_clients() {
            client.finalize_trajectory_on_shutdown();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockPhoneBackend;
    use crate::policy::ControlPolicy;
    use crate::service::PhoneAction;

    fn make_mock_client(runtime_dir: PathBuf) -> Arc<PhoneClient> {
        let mut policy = ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        Arc::new(
            PhoneClient::new(Arc::new(MockPhoneBackend::default()), policy)
                .with_runtime_dir(runtime_dir),
        )
    }

    #[test]
    fn rejects_path_traversal_and_malformed_udids() {
        for bad in [
            "../evil",
            "..\\evil",
            "foo/bar",
            "a/b/c",
            "..",
            ".hidden",
            "ab",
            "bad space",
            "semi;colon",
            &"x".repeat(65),
        ] {
            let err = validate_udid(bad).expect_err(&format!("expected rejection for {bad:?}"));
            assert_eq!(err.code(), "INVALID_UDID");
        }

        assert_eq!(validate_udid("00008140-AAAA").unwrap(), "00008140-AAAA");
        assert_eq!(
            validate_udid("192.168.1.10:5555").unwrap(),
            "192.168.1.10:5555"
        );
        assert_eq!(
            sanitize_udid_for_path("192.168.1.10:5555").unwrap(),
            "192.168.1.10_5555"
        );
    }

    #[tokio::test]
    async fn routes_concurrent_devices_with_isolated_locks_and_estop() {
        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().to_path_buf();
        let default_client = make_mock_client(base_dir.join("default"));

        let factory_base = base_dir.clone();
        let router = Arc::new(
            DeviceFleetRouter::new(Arc::clone(&default_client), Some("00008140-DEFAULT".into()))
                .with_base_runtime_dir(base_dir.clone())
                .with_factory(Arc::new(move |udid: &str| {
                    let dev_dir = device_runtime_dir_for(&factory_base, udid)?;
                    Ok(make_mock_client(dev_dir))
                })),
        );

        // Default resolution returns exact default_client without allocation.
        assert!(Arc::ptr_eq(&router.resolve(None).unwrap(), &default_client));
        assert!(Arc::ptr_eq(
            &router.resolve(Some("")).unwrap(),
            &default_client
        ));
        assert!(Arc::ptr_eq(
            &router.resolve(Some("00008140-default")).unwrap(),
            &default_client
        ));

        // Path traversal rejected by resolve().
        let traversal_err = router
            .resolve(Some("../evil"))
            .err()
            .expect("path traversal UDID must fail");
        assert_eq!(traversal_err.code(), "INVALID_UDID");

        // Resolve two distinct concurrent devices via factory.
        let client_a = router.resolve(Some("00008140-AAAA")).unwrap();
        let client_b = router.resolve(Some("00008140-BBBB")).unwrap();
        assert!(!Arc::ptr_eq(&client_a, &client_b));
        assert_eq!(
            client_a.runtime_dir(),
            base_dir.join("devices").join("00008140-AAAA")
        );
        assert_eq!(
            client_b.runtime_dir(),
            base_dir.join("devices").join("00008140-BBBB")
        );

        // Cached lookup returns identical Arc.
        assert!(Arc::ptr_eq(
            &router.resolve(Some("00008140-aaaa")).unwrap(),
            &client_a
        ));

        let active = router.list_active_udids();
        assert_eq!(
            active,
            vec!["00008140-AAAA", "00008140-BBBB", "00008140-DEFAULT"]
        );

        // Acquire independent control locks concurrently on both devices.
        let (lock_a, lock_b) = tokio::join!(
            client_a.control_lock(
                "acquire",
                Some("sess-a"),
                Some("worker-a"),
                Some("task-a"),
                Some(60),
                false
            ),
            client_b.control_lock(
                "acquire",
                Some("sess-b"),
                Some("worker-b"),
                Some("task-b"),
                Some(60),
                false
            ),
        );
        assert!(lock_a.unwrap().ok);
        assert!(lock_b.unwrap().ok);

        // Trigger E-STOP on device A ONLY.
        let estop_a = client_a.trigger_estop("emergency on A").unwrap();
        assert!(estop_a.active);
        assert!(!client_b.estop_status().unwrap().active);

        // Device A is blocked by E-STOP, while Device B continues executing actions cleanly!
        let err_a = client_a
            .act(&PhoneAction {
                action: Some("home".into()),
                session_key: Some("sess-a".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err_a.code(), "DEVICE_ESTOPPED");

        let ok_b = client_b
            .act(&PhoneAction {
                action: Some("home".into()),
                session_key: Some("sess-b".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok_b["ok"], true);

        // Register & remove lifecycle.
        let client_c = make_mock_client(base_dir.join("devices").join("00008140-CCCC"));
        router.register_client("00008140-CCCC", Arc::clone(&client_c));
        assert!(Arc::ptr_eq(
            &router.resolve(Some("00008140-CCCC")).unwrap(),
            &client_c
        ));
        assert!(router.remove_client("00008140-CCCC"));
        assert!(!router.remove_client("00008140-CCCC"));
    }

    #[tokio::test]
    async fn b1_primary_device_per_device_estop_enforced_fail_closed() {
        use crate::control_lock::ControlLock;
        use crate::service::{ObserveOptions, WaitReadyOptions};

        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().to_path_buf();
        let default_client = make_mock_client(base_dir.clone());

        let factory_parent = Arc::clone(&default_client);
        let factory_base = base_dir.clone();
        let router = Arc::new(
            DeviceFleetRouter::new(Arc::clone(&default_client), Some("primary-udid".into()))
                .with_factory(Arc::new(move |udid: &str| {
                    let dev_dir = device_runtime_dir_for(&factory_base, udid)?;
                    Ok(Arc::new(factory_parent.for_fleet_device(
                        Arc::new(MockPhoneBackend::default()),
                        dev_dir,
                    )))
                })),
        );

        let primary_by_udid = router.resolve(Some("primary-udid")).unwrap();
        let primary_default = router.resolve(None).unwrap();
        let secondary = router.resolve(Some("secondary-udid")).unwrap();
        assert!(Arc::ptr_eq(&primary_by_udid, &default_client));
        assert!(Arc::ptr_eq(&primary_default, &default_client));
        assert!(!Arc::ptr_eq(&primary_by_udid, &secondary));

        // Trigger per-device E-stop at `<base>/devices/primary-udid` (exact path written by
        // `agent-iphone estop --device primary-udid`).
        let primary_dev_dir = device_runtime_dir_for(&base_dir, "primary-udid").unwrap();
        let primary_dev_lock = ControlLock::for_runtime_dir(false, &primary_dev_dir);
        let triggered = primary_dev_lock
            .trigger_estop("primary-only emergency stop")
            .unwrap();
        assert!(triggered.active);

        // Primary device MUST report active estop and fail closed on observe, act, and wait_ready.
        assert!(primary_by_udid.estop_status().unwrap().active);
        assert!(primary_default.estop_status().unwrap().active);
        assert!(!secondary.estop_status().unwrap().active);

        let obs_opts = ObserveOptions {
            include_image: false,
            elements_mode: Some("none".into()),
            ..Default::default()
        };
        let home_act = PhoneAction {
            action: Some("home".into()),
            ..Default::default()
        };

        for client in [&primary_by_udid, &primary_default] {
            let obs_err = client.observe(&obs_opts).await.unwrap_err();
            assert_eq!(obs_err.code(), "DEVICE_ESTOPPED");
            let obs_env = obs_err.to_json_envelope();
            assert_eq!(obs_env["details"]["scope"], "device");
            assert_eq!(obs_env["details"]["device"], "primary-udid");

            let act_err = client.act(&home_act).await.unwrap_err();
            assert_eq!(act_err.code(), "DEVICE_ESTOPPED");
            let act_env = act_err.to_json_envelope();
            assert_eq!(act_env["details"]["scope"], "device");
            assert_eq!(act_env["details"]["device"], "primary-udid");
        }

        let wait_res = primary_by_udid
            .wait_ready(&WaitReadyOptions {
                timeout: Some(0.15),
                interval: Some(0.05),
                wait_unpaused: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(wait_res["ready"], false);
        assert!(
            wait_res["blocking_reasons"]
                .as_array()
                .is_some_and(|arr| arr.iter().any(|v| v == "estop_active")),
            "wait_ready must report estop_active blocking reason: {wait_res}"
        );

        // Secondary device MUST remain unaffected by primary-only E-stop!
        assert!(secondary.observe(&obs_opts).await.is_ok());
        assert_eq!(secondary.act(&home_act).await.unwrap()["ok"], true);

        // Clearing primary per-device E-stop restores primary device operation.
        let cleared = primary_dev_lock.clear_estop().unwrap();
        assert!(!cleared.active);
        assert!(!primary_by_udid.estop_status().unwrap().active);
        assert!(primary_by_udid.observe(&obs_opts).await.is_ok());
        assert_eq!(primary_default.act(&home_act).await.unwrap()["ok"], true);

        // Global E-stop on default_client halts BOTH primary and secondary devices.
        let global_est = default_client.trigger_estop("fleet-wide halt").unwrap();
        assert!(global_est.active);
        assert!(primary_by_udid.estop_status().unwrap().active);
        assert!(secondary.estop_status().unwrap().active);
        assert_eq!(
            primary_default.act(&home_act).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        assert_eq!(
            secondary.act(&home_act).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
        assert_eq!(
            secondary.observe(&obs_opts).await.unwrap_err().code(),
            "DEVICE_ESTOPPED"
        );
    }

    #[tokio::test]
    async fn n5_case_insensitive_udid_runtime_dir_and_fleet_estop_convergence() {
        use crate::control_lock::ControlLock;

        let dir = tempfile::tempdir().unwrap();
        let base_dir = dir.path().to_path_buf();

        // Pre-create uppercase device dir with an active E-STOP (mock=true matches MockPhoneBackend).
        let upper_udid = "00008140-000A1234ABCD";
        let lower_udid = "00008140-000a1234abcd";
        let upper_dir = device_runtime_dir_for(&base_dir, upper_udid).unwrap();
        assert_eq!(upper_dir, base_dir.join("devices").join(upper_udid));
        let upper_lock = ControlLock::for_runtime_dir(true, &upper_dir);
        assert!(
            upper_lock
                .trigger_estop("case-insensitive halt")
                .unwrap()
                .active
        );

        // Also test primary per-device E-STOP case-insensitivity (mock=false matches CLI `agent-iphone estop --device`).
        let primary_upper = "00008140-000F9999AAAA";
        let primary_lower = "00008140-000f9999aaaa";
        let primary_lower_dir = device_runtime_dir_for(&base_dir, primary_lower).unwrap();
        let primary_lock = ControlLock::for_runtime_dir(false, &primary_lower_dir);
        assert!(
            primary_lock
                .trigger_estop("primary lowercase halt")
                .unwrap()
                .active
        );
        assert_eq!(
            device_runtime_dir_for(&base_dir, primary_upper).unwrap(),
            primary_lower_dir
        );

        // Resolving lowercase UDID MUST return the existing uppercase directory!
        let resolved_lower = device_runtime_dir_for(&base_dir, lower_udid).unwrap();
        assert_eq!(resolved_lower, upper_dir);

        // DeviceFleetRouter resolves both cases to the exact same PhoneClient and E-STOP!
        let default_client = make_mock_client(base_dir.clone());
        let factory_parent = Arc::clone(&default_client);
        let factory_base = base_dir.clone();
        let router =
            DeviceFleetRouter::new(Arc::clone(&default_client), Some(primary_upper.into()))
                .with_factory(Arc::new(move |udid: &str| {
                    let dev_dir = device_runtime_dir_for(&factory_base, udid)?;
                    Ok(Arc::new(factory_parent.for_fleet_device(
                        Arc::new(MockPhoneBackend::default()),
                        dev_dir,
                    )))
                }));

        // Default UDID matches case-insensitively and sees the lowercase-created per-device E-STOP!
        let primary_resolved = router.resolve(Some(primary_lower)).unwrap();
        assert!(Arc::ptr_eq(&primary_resolved, &default_client));
        assert!(primary_resolved.estop_status().unwrap().active);

        // Secondary device resolved via lowercase UDID inherits the uppercase dir's E-STOP.
        let c_lower = router.resolve(Some(lower_udid)).unwrap();
        let c_upper = router.resolve(Some(upper_udid)).unwrap();
        assert!(Arc::ptr_eq(&c_lower, &c_upper));
        assert_eq!(c_lower.runtime_dir(), upper_dir);
        assert!(c_lower.estop_status().unwrap().active);
        assert_eq!(
            c_lower
                .act(&PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                })
                .await
                .unwrap_err()
                .code(),
            "DEVICE_ESTOPPED"
        );
    }

    #[test]
    fn resolve_matches_default_client_known_udid_preventing_split_brain() {
        let tmp = tempfile::tempdir().unwrap();
        let base_dir = tmp.path().to_path_buf();
        let default_client = make_mock_client(base_dir.clone());
        let known = default_client
            .known_udid()
            .expect("mock backend exposes known_udid");

        let factory_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_clone = Arc::clone(&factory_calls);
        let parent = Arc::clone(&default_client);
        let base_clone = base_dir.clone();
        // Router initialized with default_udid = None (the exact MCP server initialization path).
        let router = DeviceFleetRouter::new(Arc::clone(&default_client), None)
            .with_base_runtime_dir(base_dir)
            .with_factory(Arc::new(move |udid: &str| {
                calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let dev_dir = device_runtime_dir_for(&base_clone, udid)?;
                Ok(Arc::new(parent.for_fleet_device(
                    Arc::new(MockPhoneBackend::default()),
                    dev_dir,
                )))
            }));

        let by_none = router.resolve(None).unwrap();
        let by_exact = router.resolve(Some(&known)).unwrap();
        let by_lower = router.resolve(Some(&known.to_ascii_lowercase())).unwrap();

        assert!(Arc::ptr_eq(&by_none, &default_client));
        assert!(
            Arc::ptr_eq(&by_exact, &default_client),
            "explicit known UDID must resolve to default_client, never a split-brain sibling"
        );
        assert!(Arc::ptr_eq(&by_lower, &default_client));
        assert_eq!(
            factory_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "factory must not spawn a duplicate client for the default device's own UDID"
        );
    }
}
