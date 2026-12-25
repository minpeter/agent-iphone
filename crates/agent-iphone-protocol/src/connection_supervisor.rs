//! Direct Wi-Fi & USB `ConnectionSupervisor`: heartbeat-coupled tunnel generations,
//! IPv6 `scope_id` preservation, UDID identity verification, atomic endpoint caching,
//! event-driven Wi-Fi→USB rescan (without replug), and strict read-vs-mutation retry separation.

use std::collections::BTreeMap;
use std::future::Future;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use idevice::services::heartbeat::HeartbeatClient;
use idevice::{HeartbeatError, IdeviceError};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tracing::debug;
use uuid::Uuid;

use crate::error::{ProtocolError, ProtocolResult};

/// Default minimum throttle interval between automatic rescan cycles.
pub const DEFAULT_RESCAN_THROTTLE: Duration = Duration::from_secs(2);

/// Default CoreDevice lockdown port used for initial direct Wi-Fi handshake.
pub const DEFAULT_LOCKDOWN_PORT: u16 = 62078;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteSource {
    Usbmux,
    Mdns,
    Cached,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteTransport {
    Usb,
    DirectTcp,
    RemotePairing,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutePolicy {
    #[default]
    UsbFirst,
    WifiFirst,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeartbeatState {
    #[default]
    Inactive,
    Running,
    StoppedSleepyTime,
    StoppedEof,
    StoppedTimeout,
}

impl HeartbeatState {
    const fn to_u8(self) -> u8 {
        match self {
            Self::Inactive => 0,
            Self::Running => 1,
            Self::StoppedSleepyTime => 2,
            Self::StoppedEof => 3,
            Self::StoppedTimeout => 4,
        }
    }

    const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::Running,
            2 => Self::StoppedSleepyTime,
            3 => Self::StoppedEof,
            4 => Self::StoppedTimeout,
            _ => Self::Inactive,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeartbeatTerminationReason {
    Eof,
    SleepyTime,
    Timeout,
    Cancelled,
}

impl HeartbeatTerminationReason {
    pub const fn to_state(self) -> HeartbeatState {
        match self {
            Self::Eof | Self::Cancelled => HeartbeatState::StoppedEof,
            Self::SleepyTime => HeartbeatState::StoppedSleepyTime,
            Self::Timeout => HeartbeatState::StoppedTimeout,
        }
    }
}

/// Preserves full `SocketAddrV6` metadata (`scope_id`, `flowinfo`) across secondary tunnel
/// port hops so link-local IPv6 connections never lose their interface scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopedEndpoint {
    addr: SocketAddr,
}

impl ScopedEndpoint {
    pub const fn new(addr: SocketAddr) -> Self {
        Self { addr }
    }

    pub const fn v6(ip: Ipv6Addr, port: u16, scope_id: u32) -> Self {
        Self {
            addr: SocketAddr::V6(SocketAddrV6::new(ip, port, 0, scope_id)),
        }
    }

    pub const fn v4(ip: Ipv4Addr, port: u16) -> Self {
        Self {
            addr: SocketAddr::V4(SocketAddrV4::new(ip, port)),
        }
    }

    pub const fn socket_addr(self) -> SocketAddr {
        self.addr
    }

    pub const fn scope_id(self) -> Option<u32> {
        match self.addr {
            SocketAddr::V4(_) => None,
            SocketAddr::V6(v6) => Some(v6.scope_id()),
        }
    }

    /// Re-targets the endpoint to `new_port` while preserving `SocketAddrV6::scope_id`.
    pub fn with_port(self, new_port: u16) -> SocketAddr {
        match self.addr {
            SocketAddr::V4(mut v4) => {
                v4.set_port(new_port);
                SocketAddr::V4(v4)
            }
            SocketAddr::V6(mut v6) => {
                v6.set_port(new_port);
                SocketAddr::V6(v6)
            }
        }
    }

    pub fn parse(raw: &str, default_port: u16) -> ProtocolResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProtocolError::InvalidArgument(
                "endpoint address must not be empty".to_owned(),
            ));
        }
        if let Ok(addr) = trimmed.parse::<SocketAddr>() {
            return Ok(Self::new(addr));
        }
        if let Ok(ip) = trimmed.parse::<IpAddr>() {
            return Ok(Self::new(SocketAddr::new(ip, default_port)));
        }

        let (host_part, port) = if let Some(rest) = trimmed.strip_prefix('[') {
            let Some((inside, after)) = rest.split_once(']') else {
                return Err(ProtocolError::InvalidArgument(format!(
                    "unclosed IPv6 bracket in endpoint '{trimmed}'"
                )));
            };
            let parsed_port = if after.is_empty() {
                default_port
            } else if let Some(port_str) = after.strip_prefix(':') {
                port_str.parse::<u16>().map_err(|_| {
                    ProtocolError::InvalidArgument(format!(
                        "invalid port '{port_str}' in endpoint '{trimmed}'"
                    ))
                })?
            } else {
                return Err(ProtocolError::InvalidArgument(format!(
                    "unexpected trailing characters '{after}' in endpoint '{trimmed}'"
                )));
            };
            (inside, parsed_port)
        } else {
            (trimmed, default_port)
        };

        let Some((ip_str, scope_str)) = host_part.split_once('%') else {
            // Support bracketed IPv6 without `%scope` (e.g. `"[::1]"` or `"[fe80::1]"`).
            if let Ok(ip) = host_part.parse::<Ipv6Addr>() {
                return Ok(Self::v6(ip, port, 0));
            }
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid endpoint address '{trimmed}'"
            )));
        };
        let ip = ip_str.parse::<Ipv6Addr>().map_err(|_| {
            ProtocolError::InvalidArgument(format!(
                "invalid IPv6 address '{ip_str}' in endpoint '{trimmed}'"
            ))
        })?;
        let scope_id = scope_str.parse::<u32>().map_err(|_| {
            ProtocolError::InvalidArgument(format!(
                "non-numeric IPv6 scope_id '{scope_str}' in endpoint '{trimmed}'"
            ))
        })?;
        Ok(Self::v6(ip, port, scope_id))
    }

    pub fn to_canonical_string(self) -> String {
        match self.addr {
            SocketAddr::V4(v4) => v4.to_string(),
            SocketAddr::V6(v6) => {
                if v6.scope_id() != 0 {
                    format!("[{}%{}]:{}", v6.ip(), v6.scope_id(), v6.port())
                } else {
                    v6.to_string()
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedEndpoint {
    pub ip: String,
    pub port: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_id: Option<u32>,
    pub udid: String,
    pub verified_at_ms: u64,
}

impl PersistedEndpoint {
    pub fn from_scoped(udid: impl Into<String>, endpoint: ScopedEndpoint, now_ms: u64) -> Self {
        let addr = endpoint.socket_addr();
        Self {
            ip: addr.ip().to_string(),
            port: addr.port(),
            scope_id: endpoint.scope_id().filter(|&s| s != 0),
            udid: udid.into(),
            verified_at_ms: now_ms,
        }
    }

    pub fn to_scoped(&self) -> ProtocolResult<ScopedEndpoint> {
        let ip: IpAddr = self.ip.parse().map_err(|_| {
            ProtocolError::InvalidArgument(format!("corrupt cached IP '{}'", self.ip))
        })?;
        match ip {
            IpAddr::V4(v4) => Ok(ScopedEndpoint::v4(v4, self.port)),
            IpAddr::V6(v6) => Ok(ScopedEndpoint::v6(
                v6,
                self.port,
                self.scope_id.unwrap_or(0),
            )),
        }
    }
}

/// Atomic endpoint cache storing only UDID-verified Wi-Fi addresses.
#[derive(Debug, Default)]
pub struct EndpointCache {
    entries: Mutex<BTreeMap<String, PersistedEndpoint>>,
    storage_path: Option<PathBuf>,
}

impl EndpointCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_path(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let loaded = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<BTreeMap<String, PersistedEndpoint>>(&raw).ok())
            .unwrap_or_default();
        Self {
            entries: Mutex::new(loaded),
            storage_path: Some(path),
        }
    }

    pub fn save_verified(
        &self,
        expected_udid: &str,
        verified_udid: &str,
        endpoint: ScopedEndpoint,
    ) -> ProtocolResult<PersistedEndpoint> {
        if !udids_match(expected_udid, verified_udid) {
            return Err(ProtocolError::InvalidArgument(format!(
                "udid_mismatch: refusing to cache endpoint for '{expected_udid}'; paired device reported '{verified_udid}'"
            )));
        }
        let record = PersistedEndpoint::from_scoped(expected_udid, endpoint, now_epoch_ms());
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| ProtocolError::Connection("endpoint cache lock poisoned".to_owned()))?;
        guard.insert(expected_udid.to_owned(), record.clone());
        if let Some(ref path) = self.storage_path {
            write_json_atomic(path, &*guard)?;
        }
        Ok(record)
    }

    pub fn get(&self, device_id: &str) -> Option<PersistedEndpoint> {
        self.entries
            .lock()
            .ok()
            .and_then(|g| g.get(device_id).cloned())
    }

    pub fn remove(&self, device_id: &str) -> ProtocolResult<()> {
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| ProtocolError::Connection("endpoint cache lock poisoned".to_owned()))?;
        guard.remove(device_id);
        if let Some(ref path) = self.storage_path {
            write_json_atomic(path, &*guard)?;
        }
        Ok(())
    }

    /// Look up the most recently verified cached endpoint matching `ip` (and optional `udid_filter`).
    pub fn find_by_ip(&self, ip: &str, udid_filter: Option<&str>) -> Option<PersistedEndpoint> {
        let norm_ip = normalize_ip_lookup_key(ip);
        if norm_ip.is_empty() {
            return None;
        }
        let guard = self.entries.lock().ok()?;
        guard
            .values()
            .filter(|ep| {
                normalize_ip_lookup_key(&ep.ip).eq_ignore_ascii_case(&norm_ip)
                    && udid_filter.is_none_or(|want| udids_match(&ep.udid, want))
            })
            .max_by_key(|ep| ep.verified_at_ms)
            .cloned()
    }

    /// Evict cached endpoints matching `ip` (and optional `udid_filter`), persisting the updated
    /// cache atomically if any entry was removed.
    pub fn invalidate_by_ip_or_udid(
        &self,
        ip: &str,
        udid_filter: Option<&str>,
    ) -> ProtocolResult<usize> {
        let norm_ip = normalize_ip_lookup_key(ip);
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| ProtocolError::Connection("endpoint cache lock poisoned".to_owned()))?;
        let before = guard.len();
        guard.retain(|key, ep| {
            let ip_matches = !norm_ip.is_empty()
                && normalize_ip_lookup_key(&ep.ip).eq_ignore_ascii_case(&norm_ip);
            let udid_matches = udid_filter
                .is_some_and(|want| udids_match(key, want) || udids_match(&ep.udid, want));
            match udid_filter {
                Some(_) => !(ip_matches || udid_matches),
                None => !ip_matches,
            }
        });
        let removed = before.saturating_sub(guard.len());
        if removed > 0
            && let Some(ref path) = self.storage_path
        {
            write_json_atomic(path, &*guard)?;
        }
        Ok(removed)
    }
}

fn normalize_ip_lookup_key(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    trimmed
        .split('%')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_owned()
}

/// Default on-disk path for the atomic UDID-verified Wi-Fi [`EndpointCache`].
pub fn default_endpoint_cache_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("AGENT_IPHONE_ENDPOINT_CACHE_PATH")
        && !override_path.trim().is_empty()
    {
        return PathBuf::from(override_path.trim());
    }
    let base = dirs::config_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".config")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("agent-iphone").join("endpoints.json")
}

/// Process-wide persistent [`EndpointCache`] shared across reconnects and sessions.
pub fn shared_endpoint_cache() -> Arc<EndpointCache> {
    static SHARED_CACHE: OnceLock<Arc<EndpointCache>> = OnceLock::new();
    Arc::clone(
        SHARED_CACHE
            .get_or_init(|| Arc::new(EndpointCache::with_path(default_endpoint_cache_path()))),
    )
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> ProtocolResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("endpoints"),
        std::process::id(),
        Uuid::new_v4().simple()
    );
    let tmp_path = path.with_file_name(tmp_name);
    let write_res: std::io::Result<()> = (|| {
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(ProtocolError::Io(err));
    }
    #[cfg(windows)]
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(ProtocolError::Io(err));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteCandidate {
    pub device_id: String,
    pub source: RouteSource,
    pub transport: RouteTransport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<PersistedEndpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_record_id: Option<String>,
    pub identity_verified: bool,
    pub heartbeat_state: HeartbeatState,
    pub tunnel_generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_good_at_ms: Option<u64>,
}

impl RouteCandidate {
    pub fn usb(device_id: impl Into<String>) -> Self {
        Self {
            device_id: device_id.into(),
            source: RouteSource::Usbmux,
            transport: RouteTransport::Usb,
            endpoint: None,
            pairing_record_id: None,
            identity_verified: false,
            heartbeat_state: HeartbeatState::Inactive,
            tunnel_generation: 0,
            last_good_at_ms: None,
        }
    }

    pub fn direct_wifi(
        device_id: impl Into<String>,
        source: RouteSource,
        endpoint: ScopedEndpoint,
    ) -> Self {
        let id = device_id.into();
        Self {
            device_id: id.clone(),
            source,
            transport: RouteTransport::DirectTcp,
            endpoint: Some(PersistedEndpoint::from_scoped(id, endpoint, 0)),
            pairing_record_id: None,
            identity_verified: false,
            heartbeat_state: HeartbeatState::Inactive,
            tunnel_generation: 0,
            last_good_at_ms: None,
        }
    }

    pub fn scoped_endpoint(&self) -> ProtocolResult<Option<ScopedEndpoint>> {
        self.endpoint
            .as_ref()
            .map(PersistedEndpoint::to_scoped)
            .transpose()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TunnelEndEvent {
    pub device_id: String,
    pub generation: u64,
    pub reason: HeartbeatTerminationReason,
    pub occurred_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SupervisedSession {
    pub device_id: String,
    pub generation: u64,
    pub route: RouteCandidate,
    pub tunnel_port: Option<u16>,
    pub secondary_addr: Option<String>,
    pub connected_at_ms: u64,
}

#[derive(Debug)]
pub enum SupervisedMutationOutcome<T> {
    Done {
        generation: u64,
        value: T,
    },
    NotSent {
        error: ProtocolError,
    },
    Unknown {
        generation: u64,
        error: ProtocolError,
    },
}

#[async_trait]
pub trait RouteConnector: Send + Sync + std::fmt::Debug {
    async fn discover_candidates(&self, device_id: &str) -> ProtocolResult<Vec<RouteCandidate>>;
    async fn verify_and_open_tunnel(
        &self,
        candidate: &RouteCandidate,
    ) -> ProtocolResult<(String, Option<u16>)>;
    async fn connect_secondary_port(
        &self,
        candidate: &RouteCandidate,
        secondary_addr: SocketAddr,
    ) -> ProtocolResult<()>;
    async fn invalidate_session_caches(&self, device_id: &str, expired_generation: u64);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupervisorConfig {
    pub route_policy: RoutePolicy,
    pub rescan_throttle: Duration,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            route_policy: RoutePolicy::UsbFirst,
            rescan_throttle: DEFAULT_RESCAN_THROTTLE,
        }
    }
}

#[derive(Debug, Default)]
struct SupervisorState {
    sessions: BTreeMap<String, SupervisedSession>,
    last_end_events: BTreeMap<String, TunnelEndEvent>,
    last_rescan_at: BTreeMap<String, Instant>,
    rescan_count: BTreeMap<String, u64>,
}

#[derive(Debug)]
pub struct ConnectionSupervisor {
    config: SupervisorConfig,
    connector: Arc<dyn RouteConnector>,
    cache: Arc<EndpointCache>,
    generation_seq: AtomicU64,
    state: tokio::sync::Mutex<SupervisorState>,
    rescan_notify: Arc<Notify>,
}

impl ConnectionSupervisor {
    pub fn new(
        connector: Arc<dyn RouteConnector>,
        cache: Arc<EndpointCache>,
        config: SupervisorConfig,
    ) -> Self {
        Self {
            config,
            connector,
            cache,
            generation_seq: AtomicU64::new(0),
            state: tokio::sync::Mutex::new(SupervisorState::default()),
            rescan_notify: Arc::new(Notify::new()),
        }
    }

    pub fn cache(&self) -> &Arc<EndpointCache> {
        &self.cache
    }

    pub async fn active_session(&self, device_id: &str) -> Option<SupervisedSession> {
        self.state.lock().await.sessions.get(device_id).cloned()
    }

    pub async fn last_tunnel_end_event(&self, device_id: &str) -> Option<TunnelEndEvent> {
        self.state
            .lock()
            .await
            .last_end_events
            .get(device_id)
            .cloned()
    }

    pub async fn rescan_count(&self, device_id: &str) -> u64 {
        self.state
            .lock()
            .await
            .rescan_count
            .get(device_id)
            .copied()
            .unwrap_or(0)
    }

    pub async fn wait_for_rescan_event(&self) {
        self.rescan_notify.notified().await;
    }

    /// Register an already-established USB or Wi-Fi tunnel with the supervisor, allocating a
    /// fresh monotonic `tunnel_generation` so heartbeat termination and cache invalidation stay
    /// coupled to the active tunnel epoch.
    pub async fn register_external_session(
        &self,
        device_id: &str,
        mut route: RouteCandidate,
    ) -> SupervisedSession {
        let generation = self.generation_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let now_ms = now_epoch_ms();
        route.identity_verified = true;
        route.heartbeat_state = HeartbeatState::Running;
        route.tunnel_generation = generation;
        route.last_good_at_ms = Some(now_ms);
        let session = SupervisedSession {
            device_id: device_id.to_owned(),
            generation,
            route,
            tunnel_port: None,
            secondary_addr: None,
            connected_at_ms: now_ms,
        };
        self.state
            .lock()
            .await
            .sessions
            .insert(device_id.to_owned(), session.clone());
        session
    }

    pub async fn connect_or_reuse(&self, device_id: &str) -> ProtocolResult<SupervisedSession> {
        {
            let guard = self.state.lock().await;
            if let Some(existing) = guard.sessions.get(device_id)
                && existing.route.heartbeat_state == HeartbeatState::Running
            {
                return Ok(existing.clone());
            }
        }
        self.establish_new_generation(device_id).await
    }

    pub async fn on_heartbeat_terminated(
        &self,
        device_id: &str,
        generation: u64,
        reason: HeartbeatTerminationReason,
    ) -> TunnelEndEvent {
        let event = TunnelEndEvent {
            device_id: device_id.to_owned(),
            generation,
            reason,
            occurred_at_ms: now_epoch_ms(),
        };
        {
            let mut guard = self.state.lock().await;
            if let Some(active) = guard.sessions.get_mut(device_id)
                && active.generation == generation
            {
                active.route.heartbeat_state = reason.to_state();
            }
            guard
                .last_end_events
                .insert(device_id.to_owned(), event.clone());
            *guard.rescan_count.entry(device_id.to_owned()).or_insert(0) += 1;
        }
        self.connector
            .invalidate_session_caches(device_id, generation)
            .await;
        self.rescan_notify.notify_waiters();
        event
    }

    pub async fn execute_read<T, F, Fut>(
        &self,
        device_id: &str,
        mut op: F,
    ) -> ProtocolResult<(SupervisedSession, T)>
    where
        F: FnMut(SupervisedSession) -> Fut,
        Fut: Future<Output = ProtocolResult<T>>,
    {
        let session = self.connect_or_reuse(device_id).await?;
        match op(session.clone()).await {
            Ok(val) => Ok((session, val)),
            Err(ProtocolError::Connection(_)) => {
                self.on_heartbeat_terminated(
                    device_id,
                    session.generation,
                    HeartbeatTerminationReason::Eof,
                )
                .await;
                let fresh = self.establish_new_generation(device_id).await?;
                let val = op(fresh.clone()).await?;
                Ok((fresh, val))
            }
            Err(err) => Err(err),
        }
    }

    pub async fn execute_mutating<T, F, Fut>(
        &self,
        device_id: &str,
        op: F,
    ) -> SupervisedMutationOutcome<T>
    where
        F: FnOnce(SupervisedSession) -> Fut,
        Fut: Future<Output = Result<T, (bool, ProtocolError)>>,
    {
        let session = match self.connect_or_reuse(device_id).await {
            Ok(s) => s,
            Err(err) => return SupervisedMutationOutcome::NotSent { error: err },
        };

        match op(session.clone()).await {
            Ok(value) => SupervisedMutationOutcome::Done {
                generation: session.generation,
                value,
            },
            Err((false, error)) => SupervisedMutationOutcome::NotSent { error },
            Err((true, error)) => {
                self.on_heartbeat_terminated(
                    device_id,
                    session.generation,
                    HeartbeatTerminationReason::Eof,
                )
                .await;
                SupervisedMutationOutcome::Unknown {
                    generation: session.generation,
                    error,
                }
            }
        }
    }

    async fn establish_new_generation(&self, device_id: &str) -> ProtocolResult<SupervisedSession> {
        let wait_throttle = {
            let mut guard = self.state.lock().await;
            let throttle = self.config.rescan_throttle;
            let now = Instant::now();
            let last_was_teardown = guard
                .sessions
                .get(device_id)
                .is_some_and(|s| s.route.heartbeat_state != HeartbeatState::Running);
            let delay = if !last_was_teardown
                && !throttle.is_zero()
                && let Some(prev) = guard.last_rescan_at.get(device_id)
            {
                throttle.saturating_sub(now.saturating_duration_since(*prev))
            } else {
                Duration::ZERO
            };
            guard.last_rescan_at.insert(device_id.to_owned(), now);
            delay
        };
        if !wait_throttle.is_zero() {
            tokio::time::sleep(wait_throttle).await;
        }

        let mut candidates = match self.connector.discover_candidates(device_id).await {
            Ok(list) => list,
            Err(ProtocolError::DeviceNotFound(_)) => Vec::new(),
            Err(err) => {
                if self.cache.get(device_id).is_none() {
                    return Err(err);
                }
                Vec::new()
            }
        };

        if let Some(cached) = self.cache.get(device_id)
            && let Ok(scoped) = cached.to_scoped()
        {
            let already_listed = candidates.iter().any(|c| {
                c.endpoint
                    .as_ref()
                    .and_then(|e| e.to_scoped().ok())
                    .is_some_and(|ep| ep == scoped)
            });
            if !already_listed {
                candidates.push(RouteCandidate::direct_wifi(
                    device_id,
                    RouteSource::Cached,
                    scoped,
                ));
            }
        }

        order_candidates(&mut candidates, self.config.route_policy);

        if candidates.is_empty() {
            return Err(ProtocolError::DeviceNotFound(format!(
                "no USB or Wi-Fi route candidates available for '{device_id}'"
            )));
        }

        let mut last_error: Option<ProtocolError> = None;
        for mut candidate in candidates {
            let (verified_udid, secondary_port) =
                match self.connector.verify_and_open_tunnel(&candidate).await {
                    Ok(ok) => ok,
                    Err(err) => {
                        last_error = Some(err);
                        continue;
                    }
                };

            if !udids_match(device_id, &verified_udid) {
                let matches_cached = candidate.source == RouteSource::Cached
                    || candidate
                        .scoped_endpoint()
                        .ok()
                        .flatten()
                        .is_some_and(|cand_ep| {
                            self.cache
                                .get(device_id)
                                .and_then(|cached| cached.to_scoped().ok())
                                .is_some_and(|cached_ep| cached_ep == cand_ep)
                        });
                if matches_cached {
                    // DHCP likely reassigned the cached IP to a different device;
                    // evict the poisoned cache entry so subsequent connects don't re-dial it.
                    let _ = self.cache.remove(device_id);
                }
                last_error = Some(ProtocolError::InvalidArgument(format!(
                    "udid_mismatch: expected '{device_id}', route reported '{verified_udid}'"
                )));
                continue;
            }

            let mut secondary_addr_str = None;
            if let Some(scoped) = candidate.scoped_endpoint()? {
                let _ = self.cache.save_verified(device_id, &verified_udid, scoped);
                if let Some(port) = secondary_port {
                    let preserved = scoped.with_port(port);
                    if let Err(err) = self
                        .connector
                        .connect_secondary_port(&candidate, preserved)
                        .await
                    {
                        last_error = Some(err);
                        continue;
                    }
                    secondary_addr_str = Some(ScopedEndpoint::new(preserved).to_canonical_string());
                }
            }

            let generation = self.generation_seq.fetch_add(1, Ordering::SeqCst) + 1;
            let now_ms = now_epoch_ms();
            candidate.identity_verified = true;
            candidate.heartbeat_state = HeartbeatState::Running;
            candidate.tunnel_generation = generation;
            candidate.last_good_at_ms = Some(now_ms);

            let session = SupervisedSession {
                device_id: device_id.to_owned(),
                generation,
                route: candidate,
                tunnel_port: secondary_port,
                secondary_addr: secondary_addr_str,
                connected_at_ms: now_ms,
            };
            self.state
                .lock()
                .await
                .sessions
                .insert(device_id.to_owned(), session.clone());
            return Ok(session);
        }

        Err(last_error.unwrap_or_else(|| {
            ProtocolError::DeviceNotFound(format!("all route candidates failed for '{device_id}'"))
        }))
    }
}

/// Default initial Marco-Polo wait interval in seconds before iOS supplies its own interval.
pub const DEFAULT_HEARTBEAT_INTERVAL_SECS: u64 = 15;

/// Lightweight [`RouteConnector`] used by `ProtocolSession` to wire [`ConnectionSupervisor`]
/// tunnel generations and cache invalidation into live USB/Wi-Fi sessions.
#[derive(Debug)]
pub struct SessionInvalidationConnector {
    invalidated_generation: Arc<AtomicU64>,
}

impl SessionInvalidationConnector {
    pub fn new(invalidated_generation: Arc<AtomicU64>) -> Self {
        Self {
            invalidated_generation,
        }
    }
}

#[async_trait]
impl RouteConnector for SessionInvalidationConnector {
    async fn discover_candidates(&self, _device_id: &str) -> ProtocolResult<Vec<RouteCandidate>> {
        Ok(Vec::new())
    }

    async fn verify_and_open_tunnel(
        &self,
        candidate: &RouteCandidate,
    ) -> ProtocolResult<(String, Option<u16>)> {
        Ok((candidate.device_id.clone(), None))
    }

    async fn connect_secondary_port(
        &self,
        _candidate: &RouteCandidate,
        _secondary_addr: SocketAddr,
    ) -> ProtocolResult<()> {
        Ok(())
    }

    async fn invalidate_session_caches(&self, _device_id: &str, expired_generation: u64) {
        self.invalidated_generation
            .fetch_max(expired_generation, Ordering::AcqRel);
    }
}

/// Live background `com.apple.mobile.heartbeat` Marco-Polo keepalive task coupled to a
/// [`ConnectionSupervisor`] tunnel generation.
pub struct LiveHeartbeatMonitor {
    device_id: String,
    generation: u64,
    state: Arc<AtomicU8>,
    task: tokio::task::JoinHandle<()>,
}

impl LiveHeartbeatMonitor {
    /// Spawn a background `HeartbeatClient` keepalive loop that replies `Polo` to every `Marco`
    /// and notifies `supervisor` immediately on `SleepyTime`, timeout, or EOF.
    pub fn spawn(
        mut client: HeartbeatClient,
        supervisor: Arc<ConnectionSupervisor>,
        device_id: String,
        generation: u64,
    ) -> Self {
        let state = Arc::new(AtomicU8::new(HeartbeatState::Running.to_u8()));
        let state_bg = Arc::clone(&state);
        let device_bg = device_id.clone();
        let task = tokio::spawn(async move {
            let mut interval_secs = DEFAULT_HEARTBEAT_INTERVAL_SECS;
            let termination = loop {
                match client.get_marco(interval_secs.saturating_add(5)).await {
                    Ok(next_interval) => {
                        interval_secs = next_interval.clamp(5, 60);
                        if let Err(err) = client.send_polo().await {
                            debug!(
                                device = %device_bg,
                                generation,
                                "heartbeat send_polo failed: {err}"
                            );
                            break HeartbeatTerminationReason::Eof;
                        }
                    }
                    Err(IdeviceError::Heartbeat(HeartbeatError::SleepyTime)) => {
                        debug!(device = %device_bg, generation, "heartbeat received SleepyTime");
                        break HeartbeatTerminationReason::SleepyTime;
                    }
                    Err(IdeviceError::Heartbeat(HeartbeatError::Timeout)) => {
                        debug!(device = %device_bg, generation, "heartbeat timed out");
                        break HeartbeatTerminationReason::Timeout;
                    }
                    Err(err) => {
                        debug!(device = %device_bg, generation, "heartbeat ended: {err}");
                        break HeartbeatTerminationReason::Eof;
                    }
                }
            };
            state_bg.store(termination.to_state().to_u8(), Ordering::Release);
            let _ = supervisor
                .on_heartbeat_terminated(&device_bg, generation, termination)
                .await;
        });

        Self {
            device_id,
            generation,
            state,
            task,
        }
    }

    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn state(&self) -> HeartbeatState {
        HeartbeatState::from_u8(self.state.load(Ordering::Acquire))
    }

    pub fn is_running(&self) -> bool {
        self.state() == HeartbeatState::Running && !self.task.is_finished()
    }
}

impl Drop for LiveHeartbeatMonitor {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub fn order_candidates(candidates: &mut [RouteCandidate], policy: RoutePolicy) {
    candidates.sort_by_key(|c| {
        let transport_rank = match (policy, c.transport) {
            (RoutePolicy::UsbFirst, RouteTransport::Usb) => 0,
            (RoutePolicy::UsbFirst, RouteTransport::DirectTcp) => 1,
            (RoutePolicy::UsbFirst, RouteTransport::RemotePairing) => 2,
            (RoutePolicy::WifiFirst, RouteTransport::DirectTcp) => 0,
            (RoutePolicy::WifiFirst, RouteTransport::RemotePairing) => 1,
            (RoutePolicy::WifiFirst, RouteTransport::Usb) => 2,
        };
        let source_rank = match c.source {
            RouteSource::Usbmux => 0,
            RouteSource::Mdns => 1,
            RouteSource::Cached => 2,
        };
        (transport_rank, source_rank)
    });
}

fn udids_match(expected: &str, actual: &str) -> bool {
    let a = expected.trim();
    let b = actual.trim();
    !a.is_empty() && a.eq_ignore_ascii_case(b)
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    #[derive(Debug)]
    struct MockConnector {
        usb_up: AtomicBool,
        wifi_up: AtomicBool,
        udid_override: Mutex<Option<String>>,
        ep: ScopedEndpoint,
        secondary_addrs: Mutex<Vec<SocketAddr>>,
        invalidated: Mutex<Vec<u64>>,
    }

    #[async_trait]
    impl RouteConnector for MockConnector {
        async fn discover_candidates(&self, id: &str) -> ProtocolResult<Vec<RouteCandidate>> {
            let mut out = Vec::new();
            if self.usb_up.load(Ordering::SeqCst) {
                out.push(RouteCandidate::usb(id));
            }
            if self.wifi_up.load(Ordering::SeqCst) {
                out.push(RouteCandidate::direct_wifi(id, RouteSource::Mdns, self.ep));
            }
            if out.is_empty() {
                return Err(ProtocolError::DeviceNotFound(id.to_owned()));
            }
            Ok(out)
        }

        async fn verify_and_open_tunnel(
            &self,
            c: &RouteCandidate,
        ) -> ProtocolResult<(String, Option<u16>)> {
            match c.transport {
                RouteTransport::Usb => {
                    if self.usb_up.load(Ordering::SeqCst) {
                        Ok((c.device_id.clone(), None))
                    } else {
                        Err(ProtocolError::Connection("usb down".to_owned()))
                    }
                }
                _ => {
                    if !self.wifi_up.load(Ordering::SeqCst) {
                        return Err(ProtocolError::Connection("wifi down".to_owned()));
                    }
                    let udid = self
                        .udid_override
                        .lock()
                        .unwrap()
                        .clone()
                        .unwrap_or_else(|| c.device_id.clone());
                    Ok((udid, Some(54321)))
                }
            }
        }

        async fn connect_secondary_port(
            &self,
            _c: &RouteCandidate,
            addr: SocketAddr,
        ) -> ProtocolResult<()> {
            self.secondary_addrs.lock().unwrap().push(addr);
            if let SocketAddr::V6(v6) = addr
                && v6.ip().is_unicast_link_local()
                && v6.scope_id() == 0
            {
                return Err(ProtocolError::Connection("EHOSTUNREACH".to_owned()));
            }
            Ok(())
        }

        async fn invalidate_session_caches(&self, _id: &str, generation: u64) {
            self.invalidated.lock().unwrap().push(generation);
        }
    }

    #[tokio::test]
    async fn scope_id_handoff_udid_fence_and_no_post_write_retry() {
        let ep = ScopedEndpoint::v6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1), 62078, 9);
        let conn = Arc::new(MockConnector {
            usb_up: AtomicBool::new(true),
            wifi_up: AtomicBool::new(true),
            udid_override: Mutex::new(None),
            ep,
            secondary_addrs: Mutex::new(Vec::new()),
            invalidated: Mutex::new(Vec::new()),
        });
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cache = Arc::new(EndpointCache::with_path(tmp.path()));
        let sup = ConnectionSupervisor::new(
            conn.clone(),
            cache.clone(),
            SupervisorConfig {
                route_policy: RoutePolicy::WifiFirst,
                rescan_throttle: Duration::ZERO,
            },
        );

        let s1 = sup.connect_or_reuse("UDID-1").await.unwrap();
        assert_eq!(s1.generation, 1);
        assert_eq!(s1.route.transport, RouteTransport::DirectTcp);
        assert_eq!(
            conn.secondary_addrs.lock().unwrap()[0],
            SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1),
                54321,
                0,
                9
            ))
        );

        // Wi-Fi off -> recovers to already-attached USB without replug.
        conn.wifi_up.store(false, Ordering::SeqCst);
        let (s2, _) = sup
            .execute_read("UDID-1", |sess| async move {
                if sess.route.transport == RouteTransport::DirectTcp {
                    Err(ProtocolError::Connection("wifi EOF".to_owned()))
                } else {
                    Ok(())
                }
            })
            .await
            .unwrap();
        assert_eq!(s2.generation, 2);
        assert_eq!(s2.route.transport, RouteTransport::Usb);

        // Post-write mutation disconnect -> Unknown with 0 retries.
        let attempts = Arc::new(AtomicUsize::new(0));
        let a2 = Arc::clone(&attempts);
        let out = sup
            .execute_mutating("UDID-1", |_| async move {
                a2.fetch_add(1, Ordering::SeqCst);
                Err::<(), (bool, ProtocolError)>((
                    true,
                    ProtocolError::Connection("mid-write EOF".to_owned()),
                ))
            })
            .await;
        assert!(matches!(
            out,
            SupervisedMutationOutcome::Unknown { generation: 2, .. }
        ));
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn scoped_endpoint_parses_bracketed_ipv6_without_scope() {
        let loopback = ScopedEndpoint::parse("[::1]", 62078).unwrap();
        assert_eq!(
            loopback.socket_addr(),
            SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 62078, 0, 0))
        );
        let ll = ScopedEndpoint::parse("[fe80::1]", 49152).unwrap();
        assert_eq!(
            ll.socket_addr(),
            SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1),
                49152,
                0,
                0
            ))
        );
    }

    #[tokio::test]
    async fn cached_udid_mismatch_evicts_poisoned_endpoint_and_concurrent_saves_persist() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let cache_path = tmp_dir.path().join("endpoints.json");
        let cache = Arc::new(EndpointCache::with_path(&cache_path));

        // Seed a cached endpoint that now belongs to a different device (DHCP reassignment).
        let stale_ep = ScopedEndpoint::v4(Ipv4Addr::new(192, 168, 1, 99), 62078);
        cache.save_verified("UDID-A", "UDID-A", stale_ep).unwrap();
        assert!(cache.get("UDID-A").is_some());

        let conn = Arc::new(MockConnector {
            usb_up: AtomicBool::new(false),
            wifi_up: AtomicBool::new(true),
            udid_override: Mutex::new(Some("UDID-OTHER".to_owned())),
            ep: stale_ep,
            secondary_addrs: Mutex::new(Vec::new()),
            invalidated: Mutex::new(Vec::new()),
        });
        let sup = ConnectionSupervisor::new(
            conn,
            Arc::clone(&cache),
            SupervisorConfig {
                route_policy: RoutePolicy::WifiFirst,
                rescan_throttle: Duration::ZERO,
            },
        );
        let err = sup.connect_or_reuse("UDID-A").await.unwrap_err();
        assert!(
            err.to_string().contains("udid_mismatch"),
            "expected udid_mismatch error, got: {err}"
        );
        assert!(
            cache.get("UDID-A").is_none(),
            "stale DHCP-reassigned cached endpoint must be evicted on udid_mismatch"
        );

        // Spawn 8 concurrent saves for distinct devices and verify all 8 survive reload.
        let mut handles = Vec::new();
        for idx in 0..8u8 {
            let c = Arc::clone(&cache);
            handles.push(tokio::spawn(async move {
                let id = format!("UDID-CONC-{idx}");
                let ep = ScopedEndpoint::v4(Ipv4Addr::new(10, 0, 0, idx + 1), 62078);
                c.save_verified(&id, &id, ep).unwrap();
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        let reloaded = EndpointCache::with_path(&cache_path);
        for idx in 0..8u8 {
            let id = format!("UDID-CONC-{idx}");
            assert!(
                reloaded.get(&id).is_some(),
                "concurrent save for {id} must survive reload"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&cache_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn endpoint_cache_finds_by_ip_and_invalidates_stale_entries() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let cache_path = tmp_dir.path().join("endpoints.json");
        let cache = EndpointCache::with_path(&cache_path);

        let ep1 = ScopedEndpoint::v4(Ipv4Addr::new(100, 80, 140, 22), 51234);
        cache.save_verified("UDID-1", "UDID-1", ep1).unwrap();
        let found = cache.find_by_ip("100.80.140.22", None).unwrap();
        assert_eq!(found.port, 51234);
        assert_eq!(found.udid, "UDID-1");
        assert!(
            cache
                .find_by_ip("100.80.140.22", Some("UDID-OTHER"))
                .is_none()
        );

        let removed = cache
            .invalidate_by_ip_or_udid("100.80.140.22", Some("UDID-1"))
            .unwrap();
        assert_eq!(removed, 1);
        assert!(cache.find_by_ip("100.80.140.22", None).is_none());

        let reloaded = EndpointCache::with_path(&cache_path);
        assert!(reloaded.find_by_ip("100.80.140.22", None).is_none());
    }
}
