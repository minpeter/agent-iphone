//! Which mux backend this process talks to, and how it gets started.
//!
//! Historically every USB operation went through the operating system's
//! `usbmuxd`: built into macOS, shipped by "Apple Devices" on Windows, and a
//! separately installed and enabled package on Linux. On Linux that dependency
//! is the one thing that turns "install a binary" into "install a binary, a
//! daemon, a udev rule, and work out which of them is stuck".
//!
//! `agent-iphone-mux` removes it. This module decides, once per process, where
//! the mux socket lives and starts the embedded muxer when needed:
//!
//! | `AGENT_IPHONE_MUX` | Linux | macOS / Windows |
//! | --- | --- | --- |
//! | `auto` (default) | embedded muxer | platform `usbmuxd` |
//! | `embedded` | embedded muxer | embedded muxer |
//! | `system` | `/var/run/usbmuxd` | platform `usbmuxd` |
//!
//! The embedded muxer listens on a unix socket where those exist and on a
//! loopback TCP port otherwise (Windows), selectable with
//! `AGENT_IPHONE_MUX_TRANSPORT`. A small endpoint file in the runtime directory
//! is what lets a second process find the first one's muxer on either transport.
//!
//! `AGENT_IPHONE_USBMUXD_SOCKET` overrides everything, accepting `UNIX:/path`
//! (the format `libusbmuxd` uses) or `host:port`.

use std::path::{Path, PathBuf};

use idevice::usbmuxd::{UsbmuxdAddr, UsbmuxdConnection};
use tokio::sync::OnceCell;

/// Environment variable selecting the mux backend.
pub const MUX_MODE_ENV: &str = "AGENT_IPHONE_MUX";
/// Environment variable forcing a specific mux socket.
pub const MUX_SOCKET_ENV: &str = "AGENT_IPHONE_USBMUXD_SOCKET";
/// Environment variable selecting the embedded muxer's transport.
pub const MUX_TRANSPORT_ENV: &str = "AGENT_IPHONE_MUX_TRANSPORT";

/// Requested backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuxMode {
    /// Use the embedded muxer where the platform has no daemon, otherwise the
    /// platform daemon.
    Auto,
    /// Always run the embedded muxer.
    Embedded,
    /// Always use the platform `usbmuxd`.
    System,
}

impl MuxMode {
    /// Reads the mode from the environment, defaulting to [`MuxMode::Auto`].
    #[must_use]
    pub fn from_env() -> Self {
        Self::parse(std::env::var(MUX_MODE_ENV).ok().as_deref())
    }

    /// Parses a raw `AGENT_IPHONE_MUX` value.
    ///
    /// Kept separate from [`Self::from_env`] so it can be tested without
    /// mutating the process environment, which is unsafe in Rust 2024.
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw {
            Some("embedded") => Self::Embedded,
            Some("system") => Self::System,
            _ => Self::Auto,
        }
    }
}

/// Transport the embedded muxer listens on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuxTransport {
    /// Unix domain socket. Preferred where available: filesystem permissions
    /// alone decide who may talk to the muxer.
    Unix,
    /// Loopback TCP. Used on Windows, which has no unix domain sockets, and
    /// selectable elsewhere for testing.
    Tcp,
}

impl MuxTransport {
    /// Reads the transport from the environment, defaulting to the platform's
    /// native choice.
    #[must_use]
    pub fn from_env() -> Self {
        Self::parse(std::env::var(MUX_TRANSPORT_ENV).ok().as_deref())
    }

    /// Parses a raw `AGENT_IPHONE_MUX_TRANSPORT` value.
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw {
            Some("tcp") => Self::Tcp,
            Some("unix") => Self::Unix,
            _ => {
                if cfg!(unix) {
                    Self::Unix
                } else {
                    Self::Tcp
                }
            }
        }
    }
}

/// Which backend ended up being used.
#[derive(Debug, Clone)]
pub enum MuxBackend {
    /// This process started an embedded muxer.
    Embedded {
        /// Socket path or `host:port` the muxer is listening on.
        endpoint: String,
    },
    /// An embedded muxer started by another agent-iphone process.
    Attached {
        /// Socket path or `host:port` the muxer is listening on.
        endpoint: String,
    },
    /// The platform's own daemon.
    Platform,
    /// An address supplied through `AGENT_IPHONE_USBMUXD_SOCKET`.
    Explicit {
        /// Human readable description of the endpoint.
        endpoint: String,
    },
}

impl MuxBackend {
    /// Short label for status output.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Embedded { .. } => "embedded",
            Self::Attached { .. } => "attached",
            Self::Platform => "platform",
            Self::Explicit { .. } => "explicit",
        }
    }

    /// Endpoint description, when there is one.
    #[must_use]
    pub fn endpoint(&self) -> Option<String> {
        match self {
            Self::Embedded { endpoint } | Self::Attached { endpoint } => Some(endpoint.clone()),
            Self::Platform => Some(platform_endpoint()),
            Self::Explicit { endpoint } => Some(endpoint.clone()),
        }
    }
}

/// Side-effect-free description of the mux backend, for `doctor`.
///
/// Unlike [`backend`], this never starts the embedded muxer; it only reports
/// what *would* be used and whether something is already listening.
#[derive(Debug, Clone)]
pub struct MuxStatus {
    /// `AGENT_IPHONE_MUX` value.
    pub mode: &'static str,
    /// `AGENT_IPHONE_MUX_TRANSPORT` value the embedded muxer would use.
    pub transport: &'static str,
    /// Socket or endpoint the process would talk to.
    pub endpoint: String,
    /// True when a muxer is already listening there.
    pub running: bool,
    /// Directory holding USB lockdownd pairing records.
    pub usb_pair_record_dir: String,
}

struct Resolved {
    backend: MuxBackend,
    addr: UsbmuxdAddr,
}

/// What [`ensure_embedded`] decided to do.
enum EmbeddedOutcome {
    /// This process started the muxer.
    Started { addr: UsbmuxdAddr },
    /// Another agent-iphone process is already running the muxer.
    Attached { addr: UsbmuxdAddr },
    /// A system daemon owns the device, so the embedded muxer stepped aside.
    UsePlatform,
}

static RESOLVED: OnceCell<Resolved> = OnceCell::const_new();

/// Returns the address every mux connection in this process should use.
///
/// Resolution happens once; the embedded muxer is started on first use and lives
/// for the rest of the process.
pub async fn addr() -> UsbmuxdAddr {
    RESOLVED
        .get_or_init(|| async {
            resolve().await.unwrap_or_else(|e| {
                tracing::warn!(%e, "mux backend resolution failed; trying the platform default");
                Resolved {
                    backend: MuxBackend::Platform,
                    addr: UsbmuxdAddr::default(),
                }
            })
        })
        .await
        .addr
        .clone()
}

/// Opens a mux socket to the resolved backend.
///
/// # Errors
///
/// Returns the underlying `idevice` error when the socket cannot be reached.
pub async fn connection() -> Result<UsbmuxdConnection, idevice::IdeviceError> {
    let addr = addr().await;
    addr.connect(0).await
}

/// Describes the resolved backend, for status and diagnostics.
///
/// Resolution is triggered if it has not happened yet.
pub async fn backend() -> MuxBackend {
    let _ = addr().await;
    RESOLVED
        .get()
        .map(|resolved| resolved.backend.clone())
        .unwrap_or(MuxBackend::Platform)
}

/// Inspects the mux configuration without starting anything.
pub async fn status() -> MuxStatus {
    let mode = MuxMode::from_env();
    let transport = MuxTransport::from_env();

    let (endpoint, running) = if let Some((_addr, endpoint, _backend)) = explicit_from_env() {
        let target = strip_unix_scheme(&endpoint).unwrap_or(&endpoint);
        let running = probe_endpoint(target).await;
        (endpoint, running)
    } else if uses_embedded(mode) {
        let endpoint = match transport {
            #[cfg(unix)]
            MuxTransport::Unix => embedded_socket_path().display().to_string(),
            _ => embedded_endpoint_hint(),
        };
        let target = strip_unix_scheme(&endpoint).unwrap_or(&endpoint);
        let running = probe_endpoint(target).await;
        (endpoint, running)
    } else {
        let endpoint = platform_endpoint();
        (endpoint.clone(), probe_endpoint(&endpoint).await)
    };

    MuxStatus {
        mode: mode_name(mode),
        transport: transport_name(transport),
        endpoint,
        running,
        usb_pair_record_dir: pair_record_dir().display().to_string(),
    }
}

/// True when this platform and mode combination uses the embedded muxer.
fn uses_embedded(mode: MuxMode) -> bool {
    match mode {
        MuxMode::System => false,
        MuxMode::Embedded => true,
        MuxMode::Auto => cfg!(target_os = "linux"),
    }
}

async fn resolve() -> Result<Resolved, String> {
    if let Some((addr, _endpoint, backend)) = explicit_from_env() {
        return Ok(Resolved { backend, addr });
    }

    if !uses_embedded(MuxMode::from_env()) {
        return Ok(Resolved {
            backend: MuxBackend::Platform,
            addr: UsbmuxdAddr::default(),
        });
    }

    let transport = MuxTransport::from_env();
    match ensure_embedded(transport).await? {
        EmbeddedOutcome::Started { addr } => Ok(Resolved {
            backend: MuxBackend::Embedded {
                endpoint: describe_addr(&addr),
            },
            addr,
        }),
        EmbeddedOutcome::Attached { addr } => {
            tracing::info!(
                endpoint = %describe_addr(&addr),
                "attached to an embedded muxer already running for this user"
            );
            Ok(Resolved {
                backend: MuxBackend::Attached {
                    endpoint: describe_addr(&addr),
                },
                addr,
            })
        }
        EmbeddedOutcome::UsePlatform => {
            tracing::info!(
                endpoint = %platform_endpoint(),
                "usb interface is held by the system daemon; using it instead of the embedded muxer"
            );
            Ok(Resolved {
                backend: MuxBackend::Platform,
                addr: UsbmuxdAddr::default(),
            })
        }
    }
}

/// Human-readable form of a resolved address.
fn describe_addr(addr: &UsbmuxdAddr) -> String {
    match addr {
        #[cfg(unix)]
        UsbmuxdAddr::UnixSocket(path) => path.clone(),
        UsbmuxdAddr::TcpSocket(socket) => socket.to_string(),
    }
}

/// Parses `AGENT_IPHONE_USBMUXD_SOCKET` when it is set.
///
/// Accepts the formats `libusbmuxd` understands: `UNIX:/path` for a unix socket
/// (case-insensitive scheme, since `libusbmuxd` writes `UNIX:`) or a bare
/// `host:port` for TCP.
fn explicit_from_env() -> Option<(UsbmuxdAddr, String, MuxBackend)> {
    parse_explicit(std::env::var(MUX_SOCKET_ENV).ok().as_deref())
}

/// Parses a raw `AGENT_IPHONE_USBMUXD_SOCKET` value.
///
/// Split from [`explicit_from_env`] so it is testable without touching the
/// process environment.
fn parse_explicit(raw: Option<&str>) -> Option<(UsbmuxdAddr, String, MuxBackend)> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let explicit = MuxBackend::Explicit {
        endpoint: trimmed.to_string(),
    };

    if let Some(path) = strip_unix_scheme(trimmed) {
        #[cfg(unix)]
        {
            return Some((
                UsbmuxdAddr::UnixSocket(path.to_string()),
                trimmed.to_string(),
                explicit,
            ));
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            tracing::warn!("UNIX: mux sockets are not supported on this platform");
            return None;
        }
    }

    trimmed
        .parse::<std::net::SocketAddr>()
        .ok()
        .map(|addr| (UsbmuxdAddr::TcpSocket(addr), trimmed.to_string(), explicit))
}

/// Strips a leading `UNIX:` (any case) from an endpoint, if present.
fn strip_unix_scheme(endpoint: &str) -> Option<&str> {
    let (scheme, rest) = endpoint.split_once(':')?;
    if scheme.eq_ignore_ascii_case("unix") {
        Some(rest)
    } else {
        None
    }
}

/// `AGENT_IPHONE_MUX` value as a stable string, for status output.
#[must_use]
pub fn mode_name(mode: MuxMode) -> &'static str {
    match mode {
        MuxMode::Auto => "auto",
        MuxMode::Embedded => "embedded",
        MuxMode::System => "system",
    }
}

/// `AGENT_IPHONE_MUX_TRANSPORT` value as a stable string, for status output.
#[must_use]
pub fn transport_name(transport: MuxTransport) -> &'static str {
    match transport {
        MuxTransport::Unix => "unix",
        MuxTransport::Tcp => "tcp",
    }
}

/// Directory where USB lockdownd pairing records are kept.
#[must_use]
pub fn pair_record_dir() -> PathBuf {
    agent_iphone_mux::PairRecordStore::default()
        .dir()
        .to_path_buf()
}

/// Base directory for per-user runtime files.
fn runtime_base() -> PathBuf {
    dirs::runtime_dir()
        .or_else(dirs::cache_dir)
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-iphone")
}

/// Path of the embedded muxer's unix socket for the current user.
#[must_use]
pub fn embedded_socket_path() -> PathBuf {
    runtime_base().join("usbmuxd.sock")
}

/// File recording the embedded muxer's TCP endpoint, so other processes can
/// attach to the same muxer.
#[must_use]
pub fn embedded_endpoint_file() -> PathBuf {
    runtime_base().join("usbmuxd.endpoint")
}

/// Best-effort endpoint string for the TCP listener before it is bound.
fn embedded_endpoint_hint() -> String {
    match std::fs::read_to_string(embedded_endpoint_file()) {
        Ok(contents) => contents.trim().to_string(),
        Err(_) => format!("127.0.0.1:0 ({})", embedded_endpoint_file().display()),
    }
}

/// Human-readable description of the platform's own mux endpoint.
fn platform_endpoint() -> String {
    if cfg!(windows) {
        "127.0.0.1:27015".to_string()
    } else {
        "/var/run/usbmuxd".to_string()
    }
}

/// Starts the embedded muxer, or attaches to one already running.
///
/// When the device is attached but its interface cannot be claimed — the
/// signature of a running system `usbmuxd` — the freshly bound muxer is torn
/// down again and the caller is told to use the platform daemon. Reporting an
/// empty device list instead would be indistinguishable from "no iPhone
/// plugged in", which is exactly the confusion this whole change exists to
/// remove.
async fn ensure_embedded(transport: MuxTransport) -> Result<EmbeddedOutcome, String> {
    match transport {
        #[cfg(unix)]
        MuxTransport::Unix => ensure_embedded_unix().await,
        MuxTransport::Tcp => ensure_embedded_tcp().await,
        #[cfg(not(unix))]
        MuxTransport::Unix => {
            tracing::warn!("unix mux sockets are unavailable here; falling back to tcp");
            ensure_embedded_tcp().await
        }
    }
}

#[cfg(unix)]
async fn ensure_embedded_unix() -> Result<EmbeddedOutcome, String> {
    let socket = embedded_socket_path();
    if probe_socket(&socket).await {
        return Ok(EmbeddedOutcome::Attached {
            addr: UsbmuxdAddr::UnixSocket(socket.display().to_string()),
        });
    }

    let store = agent_iphone_mux::PairRecordStore::default();
    match agent_iphone_mux::RunningServer::bind_unix(socket.clone(), store).await {
        Ok(server) => {
            if start_server(server, &socket.display().to_string()).await? {
                Ok(EmbeddedOutcome::Started {
                    addr: UsbmuxdAddr::UnixSocket(socket.display().to_string()),
                })
            } else {
                Ok(EmbeddedOutcome::UsePlatform)
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            // Another process won the race; use its muxer.
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            if probe_socket(&socket).await {
                Ok(EmbeddedOutcome::Attached {
                    addr: UsbmuxdAddr::UnixSocket(socket.display().to_string()),
                })
            } else {
                Err(format!(
                    "{} is in use by another process but not answering",
                    socket.display()
                ))
            }
        }
        Err(e) => Err(format!(
            "could not start the embedded muxer on {}: {e}",
            socket.display()
        )),
    }
}

async fn ensure_embedded_tcp() -> Result<EmbeddedOutcome, String> {
    let endpoint_file = embedded_endpoint_file();

    // Attach to a muxer another process already published.
    if let Ok(contents) = std::fs::read_to_string(&endpoint_file) {
        if let Ok(addr) = contents.trim().parse::<std::net::SocketAddr>() {
            if probe_endpoint(&addr.to_string()).await {
                return Ok(EmbeddedOutcome::Attached {
                    addr: UsbmuxdAddr::TcpSocket(addr),
                });
            }
        }
        // Stale: the process that wrote it is gone.
        let _ = std::fs::remove_file(&endpoint_file);
    }

    let store = agent_iphone_mux::PairRecordStore::default();
    let loopback = std::net::SocketAddr::from(([127, 0, 0, 1], 0));
    match agent_iphone_mux::RunningServer::bind_tcp(loopback, store).await {
        Ok(server) => {
            let Ok(addr) = server.endpoint().parse::<std::net::SocketAddr>() else {
                return Err("muxer reported an unparsable TCP endpoint".to_string());
            };
            if let Some(parent) = endpoint_file.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&endpoint_file, addr.to_string());
            if start_server(server, &addr.to_string()).await? {
                Ok(EmbeddedOutcome::Started {
                    addr: UsbmuxdAddr::TcpSocket(addr),
                })
            } else {
                let _ = std::fs::remove_file(&endpoint_file);
                Ok(EmbeddedOutcome::UsePlatform)
            }
        }
        Err(e) => Err(format!("could not start the embedded muxer on tcp: {e}")),
    }
}

/// Claims devices and spawns the accept loop.
///
/// Returns `false` when the caller should use the platform daemon instead.
async fn start_server(
    server: agent_iphone_mux::RunningServer,
    description: &str,
) -> Result<bool, String> {
    let report = match server.refresh().await {
        Ok(report) => report,
        Err(e) => {
            tracing::warn!(%e, "initial device refresh failed");
            agent_iphone_mux::server::ClaimReport::default()
        }
    };

    if report.blocked_by_other_process() {
        if probe_endpoint(&platform_endpoint()).await {
            drop(server);
            if let Some(path) = Path::new(description).to_str() {
                if path.starts_with('/') {
                    let _ = std::fs::remove_file(path);
                }
            }
            return Ok(false);
        }
        tracing::warn!(
            busy = ?report.busy,
            "usb interface is held by another process and no system usbmuxd is reachable; \
             close the other usbmuxd/libusbmuxd tool or set AGENT_IPHONE_MUX=system"
        );
    }

    tokio::spawn(async move {
        if let Err(e) = server.serve().await {
            tracing::warn!(%e, "embedded muxer stopped");
        }
    });
    tracing::info!(endpoint = description, "started embedded muxer");
    Ok(true)
}

/// True when something is listening on `socket`.
#[cfg(unix)]
async fn probe_socket(socket: &Path) -> bool {
    tokio::net::UnixStream::connect(socket).await.is_ok()
}

/// True when something is listening on `endpoint` (`/path`, `host:port`).
async fn probe_endpoint(endpoint: &str) -> bool {
    if endpoint.starts_with('/') {
        #[cfg(unix)]
        {
            return probe_socket(Path::new(endpoint)).await;
        }
        #[cfg(not(unix))]
        {
            return false;
        }
    }
    match endpoint.parse::<std::net::SocketAddr>() {
        Ok(addr) => tokio::net::TcpStream::connect(addr).await.is_ok(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socket_path_is_inside_a_runtime_dir() {
        let path = embedded_socket_path();
        assert!(path.ends_with("agent-iphone/usbmuxd.sock"));
    }

    #[test]
    fn explicit_endpoints_are_parsed() {
        let unix = parse_explicit(Some("UNIX:/tmp/probe.sock"));
        let tcp = parse_explicit(Some("127.0.0.1:27015"));
        let blank = parse_explicit(Some("  "));
        let missing = parse_explicit(None);

        #[cfg(unix)]
        {
            let (_, endpoint, _) = unix.expect("UNIX: endpoint should parse");
            assert_eq!(endpoint, "UNIX:/tmp/probe.sock");
        }
        #[cfg(not(unix))]
        {
            assert!(
                unix.is_none(),
                "UNIX: endpoint should be unsupported on non-Unix platforms"
            );
        }
        assert!(tcp.is_some());
        assert!(blank.is_none());
        assert!(missing.is_none());
    }

    #[test]
    fn mode_and_transport_parse_their_environment_values() {
        assert_eq!(MuxMode::parse(Some("embedded")), MuxMode::Embedded);
        assert_eq!(MuxMode::parse(Some("system")), MuxMode::System);
        assert_eq!(MuxMode::parse(Some("nonsense")), MuxMode::Auto);
        assert_eq!(MuxMode::parse(None), MuxMode::Auto);

        assert_eq!(MuxTransport::parse(Some("tcp")), MuxTransport::Tcp);
        assert_eq!(MuxTransport::parse(Some("unix")), MuxTransport::Unix);
    }

    #[test]
    fn auto_uses_the_embedded_muxer_only_where_there_is_no_daemon() {
        assert_eq!(uses_embedded(MuxMode::Auto), cfg!(target_os = "linux"));
        assert!(uses_embedded(MuxMode::Embedded));
        assert!(!uses_embedded(MuxMode::System));
    }

    #[test]
    fn unix_scheme_is_case_insensitive() {
        assert_eq!(strip_unix_scheme("UNIX:/run/x.sock"), Some("/run/x.sock"));
        assert_eq!(strip_unix_scheme("unix:/run/x.sock"), Some("/run/x.sock"));
        assert_eq!(strip_unix_scheme("127.0.0.1:27015"), None);
    }
}
