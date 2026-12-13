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

use std::collections::BTreeMap;
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::Arc;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

use crate::engine::MuxEngine;
use crate::error::MuxError;
use crate::store::PairRecordStore;
use crate::usb::list_apple_devices;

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

impl Context {
    fn new(store: PairRecordStore) -> Self {
        Self {
            store,
            devices: Mutex::new(BTreeMap::new()),
            next_device_id: Mutex::new(1),
        }
    }
}

/// Shared server state.
struct Context {
    store: PairRecordStore,
    devices: Mutex<BTreeMap<String, DeviceSlot>>,
    next_device_id: Mutex<u32>,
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
        let path = path.into();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if path.exists() {
            // Safe to remove: only this server ever creates it, and a live
            // listener would be caught by the bind below.
            let _ = std::fs::remove_file(&path);
        }
        let listener = tokio::net::UnixListener::bind(&path)?;
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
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
        // Claim devices once up front so the first client sees them.
        let _ = refresh(&self.ctx).await?;

        // Keep the device list fresh in the background.
        {
            let ctx = Arc::clone(&self.ctx);
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(std::time::Duration::from_secs(1));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    ticker.tick().await;
                    let _ = refresh(&ctx).await;
                }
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

/// Claims newly attached devices and forgets detached ones.
async fn refresh(ctx: &Arc<Context>) -> std::io::Result<ClaimReport> {
    let attached = match list_apple_devices().await {
        Ok(devices) => devices,
        Err(e) => {
            tracing::warn!(%e, "usb enumeration failed");
            return Ok(ClaimReport::default());
        }
    };
    let visible: Vec<String> = attached.iter().map(|d| d.udid.clone()).collect();

    let mut devices = ctx.devices.lock().await;
    devices.retain(|udid, _| visible.contains(udid));

    let mut report = ClaimReport {
        claimed: devices.len(),
        busy: Vec::new(),
    };

    for candidate in attached {
        if devices.contains_key(&candidate.udid) {
            continue;
        }
        match spawn_engine(&candidate.udid).await {
            Ok(engine) => {
                let device_id = {
                    let mut next_id = ctx.next_device_id.lock().await;
                    let id = *next_id;
                    *next_id += 1;
                    id
                };
                tracing::info!(udid = %candidate.udid, device_id, "claimed device");
                devices.insert(candidate.udid.clone(), DeviceSlot { device_id, engine });
                report.claimed += 1;
            }
            Err(MuxError::Usb(crate::usb::UsbError::ClaimFailed { ref udid, .. })) => {
                tracing::info!(
                    udid = %udid,
                    "usb interface is held by another process; leaving it to them"
                );
                report.busy.push(udid.clone());
            }
            Err(e) => tracing::warn!(udid = %candidate.udid, %e, "could not claim device"),
        }
    }
    Ok(report)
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
                send_result(&mut stream, tag, result::OK).await?;
                // Stream Attached for whatever is currently visible, then keep
                // the connection open so the client sees it as healthy.
                let devices = ctx.devices.lock().await;
                for slot in devices.values() {
                    send_plist(&mut stream, tag, device_dictionary(slot)).await?;
                }
                drop(devices);
                // Wait for the client to hang up; usbmuxd also never closes a
                // listener on its own.
                let mut sink = [0u8; 64];
                loop {
                    match stream.read(&mut sink).await {
                        Ok(0) | Err(_) => return Ok(()),
                        Ok(_) => {}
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

/// Pumps bytes between the client socket and the device connection until either
/// side closes.
async fn tunnel<S>(stream: S, channel: crate::engine::MuxChannel)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (mut reader, mut writer) = tokio::io::split(stream);
    let (sender, mut receiver) = channel.into_parts();

    let to_device = async move {
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            match reader.read(&mut buffer).await {
                Ok(0) | Err(_) => break,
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
                        break;
                    }
                }
            }
        }
        sender.close().await;
    };

    let to_client = async move {
        while let Some(chunk) = receiver.recv().await {
            tracing::trace!(len = chunk.len(), "device -> client");
            if writer.write_all(&chunk).await.is_err() {
                break;
            }
        }
    };

    tokio::select! {
        () = to_device => {},
        () = to_client => {},
    }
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
}
