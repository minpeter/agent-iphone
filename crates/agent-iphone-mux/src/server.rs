//! A usbmuxd-compatible socket server backed by the embedded muxer.
//!
//! Clients written against `usbmuxd` — including every `idevice` call in
//! `agent-iphone` and stock `libusbmuxd` tools — keep working unchanged: they
//! point at this socket instead of `/var/run/usbmuxd`.
//!
//! Widgets on the real `usbmuxd` socket protocol that are implemented here:
//!
//! | `MessageType` | Behaviour |
//! | --- | --- |
//! | `ListDevices` | one `Attached` dictionary per claimed device |
//! | `Listen` | `Result(0)` then `Attached` events as devices appear |
//! | `ReadBUID` / `ReadSystemBUID` | stable per-host identifiers from the store |
//! | `ReadPairRecord` | raw lockdownd record, or `Result(2)` when absent |
//! | `SavePairRecord` | persists the record, replies `Result(0)` |
//! | `DeletePairRecord` | removes it, replies `Result(0)` |
//! | `Connect` | `Result(0)` then the socket becomes a raw device tunnel |
//!
//! Frames use exactly the layout `idevice::usbmuxd::RawPacket` produces (16-byte
//! little-endian header, XML plist body, version 1, message type 8), so both
//! sides agree byte for byte.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use nusb::hotplug::HotplugEvent;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{Mutex, broadcast};

use crate::engine::MuxEngine;
use crate::error::MuxError;
use crate::frame::VID_APPLE;
use crate::store::PairRecordStore;
use crate::usb::{AppleDeviceInfo, is_mux_capable_product, list_apple_devices};

/// Low-frequency reconcile interval while event-driven `nusb::watch_devices()`
/// hotplug is active, ensuring dead engine slots or previously busy interfaces
/// still self-heal without 1 Hz polling overhead.
const HOTPLUG_RECONCILE_INTERVAL: Duration = Duration::from_secs(15);
/// Short debounce window after an Apple USB attach event so mode-switch bursts
/// and udev rule application settle into a single refresh.
const HOTPLUG_ATTACH_DEBOUNCE: Duration = Duration::from_millis(25);
/// Polling interval used only when `nusb::watch_devices()` is unavailable.
const FALLBACK_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// usbmuxd message type for plist payloads.
const MUXD_PLIST_MESSAGE: u32 = 8;
/// usbmuxd plist protocol version: XML.
const MUXD_XML_VERSION: u32 = 1;
/// Largest plist frame we will read from a client.
const MAX_FRAME: usize = 4 * 1024 * 1024;
/// `usbmuxd` result codes.
mod result {
    /// Success.
    pub const OK: u64 = 0;
    /// Bad or unknown command.
    pub const BAD_COMMAND: u64 = 1;
    /// Unknown device.
    pub const BAD_DEVICE: u64 = 2;
    /// Connection refused by the device.
    pub const CONNECTION_REFUSED: u64 = 3;
}

/// Outcome of claiming the currently attached devices.
///
/// `busy` matters: it means a device is attached but its USB interface is held
/// by another process, which is exactly what happens when a system `usbmuxd`
/// is running. Callers use it to fall back to that daemon instead of reporting
/// an empty device list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimReport {
    /// Devices this muxer now owns.
    pub claimed: usize,
    /// Devices whose interface could not be claimed.
    pub busy: Vec<String>,
}

impl ClaimReport {
    /// True when nothing was claimed but something was in the way.
    #[must_use]
    pub fn blocked_by_other_process(&self) -> bool {
        self.claimed == 0 && !self.busy.is_empty()
    }
}

/// One claimed device as the server knows it.
struct DeviceSlot {
    device_id: u32,
    engine: MuxEngine,
}

/// Live attach/detach notification broadcast to active `Listen` clients.
#[derive(Debug, Clone)]
enum DeviceEvent {
    Attached {
        device_id: u32,
        plist: plist::Dictionary,
    },
    Detached {
        device_id: u32,
    },
}

impl Context {
    fn new(store: PairRecordStore) -> Self {
        let (events, _) = broadcast::channel(64);
        Self {
            store,
            devices: Mutex::new(BTreeMap::new()),
            next_device_id: Mutex::new(1),
            events,
        }
    }
}

/// Shared server state.
struct Context {
    store: PairRecordStore,
    devices: Mutex<BTreeMap<String, DeviceSlot>>,
    next_device_id: Mutex<u32>,
    events: broadcast::Sender<DeviceEvent>,
}

/// Transport the server is listening on.
enum Listener {
    /// A unix domain socket (Linux, macOS).
    #[cfg(unix)]
    Unix(tokio::net::UnixListener),
    /// A loopback TCP socket (Windows, or `AGENT_IPHONE_MUX_TRANSPORT=tcp`).
    Tcp(tokio::net::TcpListener),
}

/// A bound server, ready to accept clients.
pub struct RunningServer {
    listener: Listener,
    ctx: Arc<Context>,
    endpoint: String,
}

impl RunningServer {
    /// Starts a server on a unix socket path.
    ///
    /// A stale socket file from a previous run is removed first.
    ///
    /// # Errors
    ///
    /// Returns I/O errors from creating the parent directory, removing a stale
    /// socket, or binding.
    #[cfg(unix)]
    pub async fn bind_unix(
        path: impl Into<PathBuf>,
        store: PairRecordStore,
    ) -> std::io::Result<Self> {
        use std::os::unix::fs::{FileTypeExt, PermissionsExt};

        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
                let parent_meta = std::fs::symlink_metadata(parent)?;
                if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "socket parent directory {} must be a real directory",
                            parent.display()
                        ),
                    ));
                }
                std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
            }
        }
        match std::fs::symlink_metadata(&path) {
            Ok(meta) => {
                if !meta.file_type().is_socket() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!(
                            "refusing to unlink non-socket path {} before binding usbmuxd socket",
                            path.display()
                        ),
                    ));
                }
                std::fs::remove_file(&path)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let listener = tokio::net::UnixListener::bind(&path)?;
        if let Err(err) = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)) {
            let _ = std::fs::remove_file(&path);
            return Err(err);
        }
        Ok(Self {
            listener: Listener::Unix(listener),
            ctx: Arc::new(Context::new(store)),
            endpoint: path.display().to_string(),
        })
    }

    /// Starts a server on a loopback TCP port.
    ///
    /// Pass port 0 to let the OS choose, then read [`Self::endpoint`] to learn
    /// the assigned port. This is the transport Windows uses, since it has no
    /// unix domain sockets for usbmuxd.
    ///
    /// # Errors
    ///
    /// Returns I/O errors from binding.
    pub async fn bind_tcp(
        addr: std::net::SocketAddr,
        store: PairRecordStore,
    ) -> std::io::Result<Self> {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        let local = listener.local_addr()?;
        Ok(Self {
            listener: Listener::Tcp(listener),
            ctx: Arc::new(Context::new(store)),
            endpoint: local.to_string(),
        })
    }

    /// Endpoint clients should connect to: a socket path or a `host:port`.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Socket path, when listening on a unix socket.
    #[must_use]
    pub fn socket_path(&self) -> Option<&Path> {
        if self.endpoint.starts_with('/') {
            Some(Path::new(&self.endpoint))
        } else {
            None
        }
    }

    /// Claims any newly attached devices and drops detached ones.
    ///
    /// # Errors
    ///
    /// Returns an I/O error only for USB enumeration failures; per-device claim
    /// failures are logged and skipped.
    pub async fn refresh(&self) -> std::io::Result<ClaimReport> {
        refresh(&self.ctx).await
    }

    /// Accepts clients until the task is cancelled.
    ///
    /// # Errors
    ///
    /// Returns I/O errors from the accept loop.
    pub async fn serve(self) -> std::io::Result<()> {
        // Register the OS hotplug watch BEFORE the initial enumeration so any
        // device plugged in during startup is never missed.
        let hotplug_watch = nusb::watch_devices();

        // Claim devices once up front so the first client sees them.
        let _ = refresh(&self.ctx).await?;

        // Keep the device list fresh via event-driven USB hotplug, falling back
        // to 1 Hz polling if the platform/sandbox cannot open a hotplug watch.
        {
            let ctx = Arc::clone(&self.ctx);
            tokio::spawn(async move {
                run_device_watcher(ctx, hotplug_watch).await;
            });
        }

        loop {
            let ctx = Arc::clone(&self.ctx);
            match &self.listener {
                #[cfg(unix)]
                Listener::Unix(listener) => {
                    let (stream, _addr) = match listener.accept().await {
                        Ok(pair) => pair,
                        Err(e) => {
                            tracing::warn!(%e, "accept failed");
                            continue;
                        }
                    };
                    tokio::spawn(async move {
                        if let Err(e) = handle_client(stream, ctx).await {
                            tracing::debug!(%e, "client disconnected");
                        }
                    });
                }
                Listener::Tcp(listener) => {
                    let (stream, _addr) = match listener.accept().await {
                        Ok(pair) => pair,
                        Err(e) => {
                            tracing::warn!(%e, "accept failed");
                            continue;
                        }
                    };
                    tokio::spawn(async move {
                        if let Err(e) = handle_client(stream, ctx).await {
                            tracing::debug!(%e, "client disconnected");
                        }
                    });
                }
            }
        }
    }
}

/// Drives background device hotplug discovery using `nusb::watch_devices()`
/// with a low-frequency safety reconcile and automatic fallback to 1 Hz
/// polling if the OS hotplug watch is unavailable or terminates.
async fn run_device_watcher(
    ctx: Arc<Context>,
    watch_result: Result<nusb::hotplug::HotplugWatch, nusb::Error>,
) {
    match watch_result {
        Ok(mut watch) => {
            tracing::debug!("using event-driven nusb::watch_devices() for USB hotplug");
            let mut reconcile = tokio::time::interval(HOTPLUG_RECONCILE_INTERVAL);
            reconcile.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Consume the immediate first tick (initial `refresh` already ran).
            reconcile.tick().await;

            loop {
                tokio::select! {
                    event = watch.next() => {
                        match event {
                            Some(HotplugEvent::Connected(info)) => {
                                if info.vendor_id() == VID_APPLE
                                    && is_mux_capable_product(info.product_id())
                                {
                                    // Brief debounce to coalesce mode-switch / udev bursts.
                                    let deadline =
                                        tokio::time::Instant::now() + HOTPLUG_ATTACH_DEBOUNCE;
                                    while let Ok(Some(_)) =
                                        tokio::time::timeout_at(deadline, watch.next()).await
                                    {}
                                    let _ = refresh(&ctx).await;
                                }
                            }
                            Some(HotplugEvent::Disconnected(_id)) => {
                                if !ctx.devices.lock().await.is_empty() {
                                    let _ = refresh(&ctx).await;
                                }
                            }
                            None => {
                                tracing::warn!(
                                    "nusb hotplug watch stream ended; falling back to 1 Hz USB polling"
                                );
                                break;
                            }
                        }
                    }
                    _ = reconcile.tick() => {
                        let _ = refresh(&ctx).await;
                    }
                }
            }
        }
        Err(e) => {
            tracing::debug!(
                %e,
                "nusb::watch_devices() unavailable; falling back to 1 Hz USB polling"
            );
        }
    }

    let mut ticker = tokio::time::interval(FALLBACK_POLL_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        let _ = refresh(&ctx).await;
    }
}

/// Claims a device, retrying briefly on a busy interface.
///
/// A previous agent-iphone process may still be releasing the interface when
/// the next one starts, which surfaces as `ClaimFailed` for a few hundred
/// milliseconds. Retrying absorbs that window instead of handing the caller a
/// spurious "no device found"; a genuinely held interface still fails, just
/// later.
async fn spawn_engine(udid: &str) -> Result<MuxEngine, MuxError> {
    const ATTEMPTS: usize = 4;
    const BACKOFF: std::time::Duration = std::time::Duration::from_millis(150);

    let mut last = None;
    for attempt in 0..ATTEMPTS {
        match MuxEngine::spawn(Some(udid)).await {
            Ok(engine) => return Ok(engine),
            Err(e @ MuxError::Usb(crate::usb::UsbError::ClaimFailed { .. })) => {
                if attempt + 1 == ATTEMPTS {
                    return Err(e);
                }
                tracing::debug!(udid, attempt, "usb interface busy; retrying claim");
                last = Some(e);
                tokio::time::sleep(BACKOFF).await;
            }
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| MuxError::Other("claim retries exhausted".into())))
}

/// Claims newly attached devices and forgets detached or dead ones.
async fn refresh(ctx: &Arc<Context>) -> std::io::Result<ClaimReport> {
    let attached = match list_apple_devices().await {
        Ok(devices) => devices,
        Err(e) => {
            tracing::warn!(%e, "usb enumeration failed");
            return Ok(ClaimReport::default());
        }
    };
    Ok(refresh_with_spawner(
        ctx,
        attached,
        |udid| async move { spawn_engine(&udid).await },
    )
    .await)
}

/// Core refresh logic decoupled from live USB enumeration/spawning so dead
/// engine eviction, non-blocking locking, and `Attached`/`Detached` broadcasts
/// can be verified with unit tests.
async fn refresh_with_spawner<F, Fut>(
    ctx: &Arc<Context>,
    attached: Vec<AppleDeviceInfo>,
    mut spawner: F,
) -> ClaimReport
where
    F: FnMut(String) -> Fut,
    Fut: std::future::Future<Output = Result<MuxEngine, MuxError>>,
{
    let visible: HashSet<&str> = attached.iter().map(|d| d.udid.as_str()).collect();

    // Evict detached devices AND slots whose background engine task exited on
    // USB error, then release `ctx.devices` BEFORE spawning any new engine so
    // a wedged USB handshake never blocks `ListDevices`/`Listen`/`Connect`.
    let (detached_ids, missing) = {
        let mut devices = ctx.devices.lock().await;
        let mut detached_ids = Vec::new();
        devices.retain(|udid, slot| {
            let keep = visible.contains(udid.as_str()) && slot.engine.is_alive();
            if !keep {
                if visible.contains(udid.as_str()) && !slot.engine.is_alive() {
                    tracing::warn!(
                        udid = %udid,
                        device_id = slot.device_id,
                        "evicting dead mux engine slot for re-claim"
                    );
                }
                detached_ids.push(slot.device_id);
            }
            keep
        });

        let missing: Vec<AppleDeviceInfo> = attached
            .iter()
            .filter(|candidate| !devices.contains_key(&candidate.udid))
            .cloned()
            .collect();
        (detached_ids, missing)
    };

    for device_id in detached_ids {
        let _ = ctx.events.send(DeviceEvent::Detached { device_id });
    }

    let mut busy = Vec::new();
    for candidate in missing {
        match spawner(candidate.udid.clone()).await {
            Ok(engine) => {
                let attached_event = {
                    let mut devices = ctx.devices.lock().await;
                    if devices.contains_key(&candidate.udid) {
                        None
                    } else {
                        let device_id = {
                            let mut next_id = ctx.next_device_id.lock().await;
                            let id = *next_id;
                            *next_id += 1;
                            id
                        };
                        tracing::info!(udid = %candidate.udid, device_id, "claimed device");
                        let slot = DeviceSlot { device_id, engine };
                        let plist = device_dictionary(&slot);
                        devices.insert(candidate.udid.clone(), slot);
                        Some(DeviceEvent::Attached { device_id, plist })
                    }
                };
                if let Some(event) = attached_event {
                    let _ = ctx.events.send(event);
                }
            }
            Err(MuxError::Usb(crate::usb::UsbError::ClaimFailed { ref udid, .. })) => {
                tracing::info!(
                    udid = %udid,
                    "usb interface is held by another process; leaving it to them"
                );
                busy.push(udid.clone());
            }
            Err(e) => tracing::warn!(udid = %candidate.udid, %e, "could not claim device"),
        }
    }

    let claimed = ctx.devices.lock().await.len();
    ClaimReport { claimed, busy }
}

async fn handle_client<S>(mut stream: S, ctx: Arc<Context>) -> std::io::Result<()>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    loop {
        let Some((tag, request)) = read_request(&mut stream).await? else {
            return Ok(());
        };

        let message_type = request
            .get("MessageType")
            .and_then(|v| v.as_string())
            .unwrap_or_default()
            .to_string();

        match message_type.as_str() {
            "ListDevices" => {
                let devices = ctx.devices.lock().await;
                let list = devices
                    .values()
                    .map(|slot| plist::Value::Dictionary(device_dictionary(slot)))
                    .collect::<Vec<_>>();
                let mut response = plist::Dictionary::new();
                response.insert("DeviceList".into(), plist::Value::Array(list));
                send_plist(&mut stream, tag, response).await?;
            }
            "Listen" => {
                // Subscribe before snapshotting `ctx.devices` so no attach or
                // detach transition between the initial dump and the event loop
                // can be missed.
                let mut events = ctx.events.subscribe();
                let mut seen_attached = HashSet::new();

                send_result(&mut stream, tag, result::OK).await?;
                let initial: Vec<(u32, plist::Dictionary)> = {
                    let devices = ctx.devices.lock().await;
                    devices
                        .values()
                        .map(|slot| (slot.device_id, device_dictionary(slot)))
                        .collect()
                };
                for (device_id, dict) in initial {
                    seen_attached.insert(device_id);
                    send_plist(&mut stream, tag, dict).await?;
                }

                // Stream live Attached/Detached notifications until the client
                // hangs up; usbmuxd never closes a listener on its own.
                let mut sink = [0u8; 64];
                loop {
                    tokio::select! {
                        read = stream.read(&mut sink) => {
                            match read {
                                Ok(0) | Err(_) => return Ok(()),
                                Ok(_) => {}
                            }
                        }
                        event = events.recv() => {
                            match event {
                                Ok(DeviceEvent::Attached { device_id, plist }) => {
                                    if seen_attached.insert(device_id) {
                                        send_plist(&mut stream, tag, plist).await?;
                                    }
                                }
                                Ok(DeviceEvent::Detached { device_id }) => {
                                    seen_attached.remove(&device_id);
                                    send_plist(&mut stream, tag, detached_dictionary(device_id)).await?;
                                }
                                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                    tracing::debug!(skipped, "listen client lagged behind device events");
                                }
                                Err(broadcast::error::RecvError::Closed) => return Ok(()),
                            }
                        }
                    }
                }
            }
            "ReadBUID" => {
                let buid = ctx.store.buid().unwrap_or_default();
                let mut response = plist::Dictionary::new();
                response.insert("BUID".into(), plist::Value::String(buid));
                send_plist(&mut stream, tag, response).await?;
            }
            "ReadSystemBUID" => {
                let buid = ctx.store.buid().unwrap_or_default();
                let host_id = ctx.store.host_id().unwrap_or_default();
                let mut response = plist::Dictionary::new();
                response.insert("BUID".into(), plist::Value::String(buid));
                response.insert("HostID".into(), plist::Value::String(host_id));
                send_plist(&mut stream, tag, response).await?;
            }
            "ReadPairRecord" => {
                let udid = request
                    .get("PairRecordID")
                    .and_then(|v| v.as_string())
                    .unwrap_or_default()
                    .to_string();
                match ctx.store.read(&udid) {
                    Some(data) => {
                        let mut response = plist::Dictionary::new();
                        response.insert("PairRecordData".into(), plist::Value::Data(data));
                        send_plist(&mut stream, tag, response).await?;
                    }
                    None => send_result(&mut stream, tag, result::BAD_DEVICE).await?,
                }
            }
            "SavePairRecord" => {
                let record_id = request
                    .get("PairRecordID")
                    .and_then(|v| v.as_string())
                    .map(ToString::to_string);
                let device_id = request
                    .get("DeviceID")
                    .and_then(|v| v.as_unsigned_integer());
                let udid = match record_id {
                    Some(id) => Some(id),
                    None => match device_id {
                        Some(id) => udid_for_device_id(&ctx, id).await,
                        None => None,
                    },
                };
                let data = request.get("PairRecordData").and_then(|v| v.as_data());

                match (udid, data) {
                    (Some(udid), Some(data)) => match ctx.store.save(&udid, data) {
                        Ok(()) => send_result(&mut stream, tag, result::OK).await?,
                        Err(e) => {
                            tracing::warn!(%e, udid = %udid, "could not persist pairing record");
                            send_result(&mut stream, tag, result::BAD_COMMAND).await?;
                        }
                    },
                    _ => send_result(&mut stream, tag, result::BAD_COMMAND).await?,
                }
            }
            "DeletePairRecord" => {
                let udid = request
                    .get("PairRecordID")
                    .and_then(|v| v.as_string())
                    .unwrap_or_default()
                    .to_string();
                let code = match ctx.store.delete(&udid) {
                    Ok(()) => result::OK,
                    Err(_) => result::BAD_COMMAND,
                };
                send_result(&mut stream, tag, code).await?;
            }
            "Connect" => {
                let device_id = request
                    .get("DeviceID")
                    .and_then(|v| v.as_unsigned_integer());
                // The client stores the port byte-swapped, so undo that.
                let port = request
                    .get("PortNumber")
                    .and_then(|v| v.as_unsigned_integer())
                    .map(|raw| u16::from_be(raw as u16));

                let (Some(device_id), Some(port)) = (device_id, port) else {
                    send_result(&mut stream, tag, result::BAD_COMMAND).await?;
                    continue;
                };

                let engine = {
                    let devices = ctx.devices.lock().await;
                    devices
                        .values()
                        .find(|slot| u64::from(slot.device_id) == device_id)
                        .map(|slot| slot.engine.clone())
                };
                let Some(engine) = engine else {
                    send_result(&mut stream, tag, result::BAD_DEVICE).await?;
                    continue;
                };

                match engine.connect(port).await {
                    Ok(channel) => {
                        send_result(&mut stream, tag, result::OK).await?;
                        tunnel(stream, channel).await;
                        return Ok(());
                    }
                    Err(e) => {
                        tracing::info!(%e, device_id, port, "connect refused");
                        send_result(&mut stream, tag, result::CONNECTION_REFUSED).await?;
                    }
                }
            }
            other => {
                tracing::debug!(message_type = other, "unsupported usbmuxd request");
                send_result(&mut stream, tag, result::BAD_COMMAND).await?;
            }
        }
    }
}

/// Resolves a `DeviceID` to a UDID, for clients that send `SavePairRecord` with
/// a numeric device id instead of a record id.
async fn udid_for_device_id(ctx: &Arc<Context>, device_id: u64) -> Option<String> {
    let devices = ctx.devices.lock().await;
    devices
        .iter()
        .find(|(_, slot)| u64::from(slot.device_id) == device_id)
        .map(|(udid, _)| udid.clone())
}

/// Pumps bytes between the client socket and the device connection, preserving
/// half-closed write streams (`shutdown(SHUT_WR)`) while draining replies and
/// unconditionally tearing down the mux connection on exit.
async fn tunnel<S>(stream: S, channel: crate::engine::MuxChannel)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (mut reader, mut writer) = tokio::io::split(stream);
    let (sender, mut receiver) = channel.into_parts();

    let to_device = async {
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            match reader.read(&mut buffer).await {
                Ok(0) => {
                    // Client half-closed its write side: send FIN|ACK to the
                    // device instead of RST so remaining replies still arrive.
                    sender.half_close().await;
                    return true;
                }
                Err(_) => return false,
                Ok(n) => {
                    tracing::trace!(
                        len = n,
                        head = %buffer[..n.min(48)]
                            .iter()
                            .map(|b| format!("{b:02x}"))
                            .collect::<Vec<_>>()
                            .join(" "),
                        text = %String::from_utf8_lossy(&buffer[..n.min(48)]).escape_debug(),
                        "client -> device"
                    );
                    if sender.send(&buffer[..n]).await.is_err() {
                        return false;
                    }
                }
            }
        }
    };

    let to_client = async {
        while let Some(chunk) = receiver.recv_bytes().await {
            tracing::trace!(len = chunk.len(), "device -> client");
            if writer.write_all(&chunk).await.is_err() {
                break;
            }
        }
        let _ = writer.shutdown().await;
    };

    tokio::pin!(to_device);
    tokio::pin!(to_client);
    tokio::select! {
        () = &mut to_client => {
            // Device closed or client write failed; cancel `to_device` and fall
            // through to unconditional `sender.close()`.
        }
        clean_eof = &mut to_device => {
            if clean_eof {
                // Client cleanly half-closed; drain the device's remaining
                // response bytes before closing the mux connection.
                to_client.await;
            }
        }
    }

    sender.close().await;
}

/// Reads one usbmuxd frame, returning its tag and plist body.
async fn read_request<S>(stream: &mut S) -> std::io::Result<Option<(u32, plist::Dictionary)>>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; 16];
    if stream.read_exact(&mut header).await.is_err() {
        return Ok(None);
    }
    let total = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    if !(16..=MAX_FRAME).contains(&total) {
        return Err(std::io::Error::other(format!(
            "invalid usbmuxd frame length {total}"
        )));
    }
    let mut body = vec![0u8; total - 16];
    stream.read_exact(&mut body).await?;
    let tag = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let plist = plist::from_bytes::<plist::Dictionary>(&body)
        .map_err(|e| std::io::Error::other(format!("invalid usbmuxd plist: {e}")))?;
    Ok(Some((tag, plist)))
}

/// Encodes and writes a plist response.
async fn send_plist<S>(stream: &mut S, tag: u32, body: plist::Dictionary) -> std::io::Result<()>
where
    S: tokio::io::AsyncWrite + Unpin,
{
    let packet: Vec<u8> =
        idevice::usbmuxd::RawPacket::new(body, MUXD_XML_VERSION, MUXD_PLIST_MESSAGE, tag).into();
    stream.write_all(&packet).await
}

/// Sends a `Result` response carrying a usbmuxd status code.
async fn send_result<S>(stream: &mut S, tag: u32, code: u64) -> std::io::Result<()>
where
    S: tokio::io::AsyncWrite + Unpin,
{
    let mut body = plist::Dictionary::new();
    body.insert("MessageType".into(), plist::Value::String("Result".into()));
    body.insert("Number".into(), plist::Value::Integer((code as i64).into()));
    send_plist(stream, tag, body).await
}

/// Builds the `Detached` notification dictionary for one device.
fn detached_dictionary(device_id: u32) -> plist::Dictionary {
    let mut entry = plist::Dictionary::new();
    entry.insert(
        "DeviceID".into(),
        plist::Value::Integer(i64::from(device_id).into()),
    );
    entry.insert(
        "MessageType".into(),
        plist::Value::String("Detached".into()),
    );
    entry
}

/// Builds the `Attached` dictionary for one device.
fn device_dictionary(slot: &DeviceSlot) -> plist::Dictionary {
    let mut properties = plist::Dictionary::new();
    properties.insert("ConnectionType".into(), plist::Value::String("USB".into()));
    properties.insert(
        "DeviceID".into(),
        plist::Value::Integer(i64::from(slot.device_id).into()),
    );
    properties.insert(
        "LocationID".into(),
        plist::Value::Integer(i64::from(slot.engine.location_id()).into()),
    );
    properties.insert(
        "ProductID".into(),
        plist::Value::Integer(i64::from(slot.engine.product_id()).into()),
    );
    properties.insert(
        "SerialNumber".into(),
        plist::Value::String(slot.engine.udid().to_string()),
    );

    let mut entry = plist::Dictionary::new();
    entry.insert(
        "DeviceID".into(),
        plist::Value::Integer(i64::from(slot.device_id).into()),
    );
    entry.insert(
        "MessageType".into(),
        plist::Value::String("Attached".into()),
    );
    entry.insert("Properties".into(), plist::Value::Dictionary(properties));
    entry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_interface_is_reported_as_blocked() {
        // A device we cannot claim, with nothing claimed at all, is the
        // signature of a system daemon holding the bus.
        let report = ClaimReport {
            claimed: 0,
            busy: vec!["00008140-0000000000000001".to_string()],
        };
        assert!(report.blocked_by_other_process());
    }

    #[test]
    fn no_device_attached_is_not_blocked() {
        // Nothing attached must not be mistaken for a conflict, otherwise the
        // embedded muxer would step aside for a daemon that has nothing either.
        let report = ClaimReport::default();
        assert!(!report.blocked_by_other_process());
    }

    #[test]
    fn a_claimed_device_wins_over_a_busy_one() {
        let report = ClaimReport {
            claimed: 1,
            busy: vec!["other".to_string()],
        };
        assert!(!report.blocked_by_other_process());
    }

    fn fake_device(udid: &str) -> AppleDeviceInfo {
        AppleDeviceInfo {
            udid: udid.to_string(),
            serial: udid.replace('-', ""),
            vendor_id: crate::frame::VID_APPLE,
            product_id: 0x12a8,
            bus: 1,
            address: 2,
            location_id: 0x0001_0002,
        }
    }

    #[tokio::test]
    async fn refresh_evicts_dead_engine_and_reclaims_without_holding_lock() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Arc::new(Context::new(PairRecordStore::new(dir.path())));

        let (tx1, rx1) = tokio::sync::mpsc::channel(4);
        let engine1 = MuxEngine::from_test_channel("udid-a".into(), 1, 0x12a8, tx1);
        let report1 = refresh_with_spawner(&ctx, vec![fake_device("udid-a")], move |_| {
            let engine = engine1.clone();
            async move { Ok(engine) }
        })
        .await;
        assert_eq!(report1.claimed, 1);

        // Simulate engine task crash by dropping the command receiver.
        drop(rx1);
        assert!(!ctx.devices.lock().await["udid-a"].engine.is_alive());

        // Re-claiming must evict the dead slot and not hold `ctx.devices` while
        // spawning the replacement engine.
        let (tx2, _rx2) = tokio::sync::mpsc::channel(4);
        let engine2 = MuxEngine::from_test_channel("udid-a".into(), 1, 0x12a8, tx2);
        let ctx_probe = Arc::clone(&ctx);
        let report2 = refresh_with_spawner(&ctx, vec![fake_device("udid-a")], move |_| {
            let engine = engine2.clone();
            let ctx_probe = Arc::clone(&ctx_probe);
            async move {
                // `ctx.devices` MUST be unlocked during spawn so ListDevices/Connect
                // on other devices never stall.
                assert!(
                    ctx_probe.devices.try_lock().is_ok(),
                    "ctx.devices mutex must not be held while spawning engine"
                );
                Ok(engine)
            }
        })
        .await;
        assert_eq!(report2.claimed, 1);
        assert!(ctx.devices.lock().await["udid-a"].engine.is_alive());
    }

    #[tokio::test]
    async fn listen_streams_dynamic_attached_and_detached_events() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Arc::new(Context::new(PairRecordStore::new(dir.path())));

        let (mut client, server_stream) = tokio::io::duplex(16 * 1024);
        let server_ctx = Arc::clone(&ctx);
        let server_task =
            tokio::spawn(async move { handle_client(server_stream, server_ctx).await });

        // Send Listen request.
        let mut req = plist::Dictionary::new();
        req.insert("MessageType".into(), plist::Value::String("Listen".into()));
        send_plist(&mut client, 7, req).await.unwrap();

        // Expect Result(0).
        let (tag, res) = read_request(&mut client).await.unwrap().unwrap();
        assert_eq!(tag, 7);
        assert_eq!(
            res.get("MessageType").and_then(|v| v.as_string()),
            Some("Result")
        );
        assert_eq!(
            res.get("Number").and_then(|v| v.as_unsigned_integer()),
            Some(result::OK)
        );

        // Attach a device dynamically and expect an Attached notification.
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let engine = MuxEngine::from_test_channel("udid-live".into(), 1, 0x12a8, tx);
        let _ = refresh_with_spawner(&ctx, vec![fake_device("udid-live")], move |_| {
            let e = engine.clone();
            async move { Ok(e) }
        })
        .await;

        let (_, attached_msg) =
            tokio::time::timeout(std::time::Duration::from_secs(2), read_request(&mut client))
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(
            attached_msg.get("MessageType").and_then(|v| v.as_string()),
            Some("Attached")
        );
        let attached_id = attached_msg
            .get("DeviceID")
            .and_then(|v| v.as_unsigned_integer())
            .unwrap();

        // Detach the device and expect a Detached notification with the same DeviceID.
        let _ = refresh_with_spawner(&ctx, Vec::new(), |_| async {
            Err(MuxError::Other("unused".into()))
        })
        .await;

        let (_, detached_msg) =
            tokio::time::timeout(std::time::Duration::from_secs(2), read_request(&mut client))
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(
            detached_msg.get("MessageType").and_then(|v| v.as_string()),
            Some("Detached")
        );
        assert_eq!(
            detached_msg
                .get("DeviceID")
                .and_then(|v| v.as_unsigned_integer()),
            Some(attached_id)
        );

        drop(client);
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn tunnel_preserves_half_closed_response_and_triggers_close() {
        let (mut client, server_stream) = tokio::io::duplex(8192);
        let (inbound_tx, inbound_rx) = tokio::sync::mpsc::channel(8);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel(8);
        let channel = crate::engine::MuxChannel::from_test_parts(55, 62078, inbound_rx, cmd_tx);

        let tunnel_task = tokio::spawn(async move {
            tunnel(server_stream, channel).await;
        });

        // Client writes request and immediately half-closes its write side.
        client.write_all(b"ping").await.unwrap();
        client.shutdown().await.unwrap();

        // Engine receives Send("ping"), then HalfClose, replies "pong", and closes inbound.
        let mut saw_half_close = false;
        let mut saw_close = false;
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                crate::engine::Command::Send { data, reply, .. } => {
                    assert_eq!(data, b"ping");
                    if let Some(reply) = reply {
                        let _ = reply.send(Ok(()));
                    }
                }
                crate::engine::Command::HalfClose { source_port } => {
                    assert_eq!(source_port, 55);
                    saw_half_close = true;
                    inbound_tx
                        .send(bytes::Bytes::from_static(b"pong"))
                        .await
                        .unwrap();
                    drop(inbound_tx);
                    break;
                }
                crate::engine::Command::Close { .. } => {
                    saw_close = true;
                    break;
                }
                crate::engine::Command::Connect { .. } => {}
            }
        }
        assert!(
            saw_half_close,
            "half-close should be forwarded before closing"
        );

        // Client MUST receive the full response before EOF.
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).await.unwrap();
        assert_eq!(resp, b"pong");

        tunnel_task.await.unwrap();

        // Engine MUST receive Command::Close cleanup unconditionally.
        if !saw_close {
            while let Some(cmd) = cmd_rx.recv().await {
                if matches!(cmd, crate::engine::Command::Close { source_port: 55 }) {
                    saw_close = true;
                    break;
                }
            }
        }
        assert!(saw_close, "tunnel exit must always emit Command::Close");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bind_unix_refuses_to_unlink_regular_file_and_sets_private_modes() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let store = PairRecordStore::new(dir.path().join("store"));
        let regular = dir.path().join("not-a-socket");
        std::fs::write(&regular, b"keep-me").unwrap();

        let err = RunningServer::bind_unix(&regular, store.clone())
            .await
            .err()
            .expect("bind_unix must refuse to unlink a regular file");
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&regular).unwrap(), b"keep-me");

        let sock_dir = dir.path().join("run");
        let sock_path = sock_dir.join("usbmuxd.sock");
        let _server = RunningServer::bind_unix(&sock_path, store).await.unwrap();

        let dir_mode = std::fs::metadata(&sock_dir).unwrap().permissions().mode() & 0o777;
        let sock_mode = std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(sock_mode, 0o600);
    }
}
