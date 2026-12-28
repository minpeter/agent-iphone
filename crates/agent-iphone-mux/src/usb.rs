//! Raw USB access to an attached Apple device: enumeration, configuration
//! selection, interface claiming and bulk endpoints.
//!
//! Implements the Apple USB multiplex transport requirements so that any
//! attached iOS device enumerates and communicates reliably over bulk USB.
//! Three protocol details are load-bearing and easy to miss:
//!
//! 1. Apple multiplex-capable devices expose the interface with class `255`,
//!    subclass `254`, protocol `2`, carrying exactly two bulk endpoints.
//! 2. The interface only exists in the *right* USB configuration; on a phone
//!    that is normally configuration 1, but a device left in a screen-capture
//!    ("Valeria") or NCM mode advertises other configurations first. The
//!    highest-value configuration that contains the mux interface wins.
//! 3. Every write whose length is an exact non-zero multiple of
//!    `wMaxPacketSize` is split by 1 byte (`len - 1`, `1`) so both USB bulk
//!    transfers terminate with a short packet instead of relying on a
//!    standalone zero-length packet (which WSL2/`usbipd-win` VHCI frequently
//!    drops, stalling iOS 27).

use std::path::PathBuf;
use std::time::Duration;

use nusb::transfer::{Buffer, Bulk, In, Out, TransferError};
use nusb::{Device, Endpoint};

use crate::frame::{
    INTERFACE_CLASS, INTERFACE_PROTOCOL, INTERFACE_SUBCLASS, PID_APPLE_SILICON_RESTORE_HIGH,
    PID_APPLE_SILICON_RESTORE_LOW, PID_APPLE_SILICON_RESTORE_MAX, PID_APPLE_T2_COPROCESSOR,
    PID_RANGE_HIGH, PID_RANGE_LOW, VID_APPLE,
};

/// Preferred Apple USB device mode ("initial" mode: four configurations, one
/// of which carries the multiplexing interface).
pub const MODE_INITIAL: u8 = 1;

/// Upper bound for completing a single bulk-OUT write (1–2 URBs).
///
/// Prevents an iOS 27 USB idle engine wedge from blocking the single-threaded
/// mux engine indefinitely.
const BULK_OUT_TIMEOUT: Duration = Duration::from_secs(5);

/// Short safety bound when draining cancelled URBs after a timeout or error so
/// a wedged host controller cannot block cleanup forever.
const CANCEL_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Errors from the USB transport.
#[derive(Debug, thiserror::Error)]
pub enum UsbError {
    /// nusb-level failure (enumeration, open, configuration).
    #[error("usb: {0}")]
    Nusb(#[from] nusb::Error),
    /// A bulk transfer failed or was cancelled.
    #[error("usb transfer: {0}")]
    Transfer(#[from] TransferError),
    /// A bulk-OUT transfer did not complete within the bounded timeout.
    #[error("usb bulk-out transfer timed out after {0:?}")]
    WriteTimeout(Duration),
    /// No Apple device is attached over USB.
    #[error("no Apple device attached over USB")]
    NotFound,
    /// The requested UDID is not attached.
    #[error("device {0} is not attached over USB")]
    DeviceNotFound(String),
    /// No configuration on this device exposes the multiplex interface.
    #[error("device exposes no Apple multiplexing interface (class 255/254/2)")]
    NoMuxInterface,
    /// The multiplex interface exists but its endpoints are not bulk in/out.
    #[error("multiplexing interface on this device has no usable bulk endpoints")]
    NoMuxEndpoints,
    /// The process cannot open the raw USB device node.
    #[error(
        "no permission to open {path} for {udid}: this user cannot write to the \
         USB device node. Install contrib/90-agent-iphone.rules into \
         /usr/lib/udev/rules.d/ and run `udevadm control --reload-rules && udevadm trigger \
         --subsystem-match=usb`, or run once with sudo."
    )]
    PermissionDenied {
        /// Device node that could not be opened.
        path: PathBuf,
        /// Device UDID.
        udid: String,
    },
    /// Claiming failed, almost always because another process holds it.
    #[error(
        "cannot claim interface {interface} on {udid}: {source} \
         (another usbmuxd or libimobiledevice tool is using this device)"
    )]
    ClaimFailed {
        /// Interface number that could not be claimed.
        interface: u8,
        /// Device UDID.
        udid: String,
        /// Underlying error.
        source: nusb::Error,
    },
}

/// Identity of an attached Apple device exposed by the USB multiplex layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppleDeviceInfo {
    /// Device UDID: the USB serial with a hyphen inserted after 8 characters
    /// (`00008140-0000000000000001`), following Apple's modern UDID format.
    pub udid: String,
    /// Raw USB serial number as reported by the descriptor.
    pub serial: String,
    /// `idVendor`, always [`VID_APPLE`] for entries produced here.
    pub vendor_id: u16,
    /// `idProduct`.
    pub product_id: u16,
    /// USB bus number.
    pub bus: u8,
    /// USB device address on the bus.
    pub address: u8,
    /// `(bus << 16) | address`, matching the socket protocol's `LocationID`.
    pub location_id: u32,
}

impl AppleDeviceInfo {
    fn from_nusb(info: &nusb::DeviceInfo) -> Option<Self> {
        let vendor_id = info.vendor_id();
        let product_id = info.product_id();
        if vendor_id != VID_APPLE
            || is_protected_apple_bridge(vendor_id, product_id)
            || !is_mux_capable_product(product_id)
        {
            return None;
        }
        let serial = info.serial_number().unwrap_or_default().trim().to_string();
        let bus = bus_number(info);
        let address = info.device_address();
        let udid = format_udid_or_fallback(&serial, bus, address);
        Some(Self {
            udid,
            serial,
            vendor_id,
            product_id,
            bus,
            address,
            location_id: (u32::from(bus) << 16) | u32::from(address),
        })
    }
}

/// USB bus number of `info`. Linux reports it directly; elsewhere it is parsed
/// from `bus_id` (two hex digits on macOS, or an instance path on Windows).
fn bus_number(info: &nusb::DeviceInfo) -> u8 {
    #[cfg(target_os = "linux")]
    {
        info.busnum()
    }
    #[cfg(not(target_os = "linux"))]
    {
        parse_bus_number_from_id(info.bus_id())
    }
}

/// Parses a platform `bus_id` string into a `u8` bus identifier.
///
/// Pure hex strings (such as macOS `"14"`) parse directly. Non-hex strings
/// (such as Windows `PCIROOT(0)#PCI(1400)#USBROOT(0)`) are deterministically
/// hashed into `1..=255` so distinct root hubs do not all collapse to bus `0`.
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn parse_bus_number_from_id(bus_id: &str) -> u8 {
    let trimmed = bus_id.trim();
    if trimmed.is_empty() {
        return 0;
    }
    if let Ok(parsed) = u8::from_str_radix(trimmed, 16) {
        return parsed;
    }
    let mut hash: u32 = 0x811c_9dc5;
    for byte in trimmed.as_bytes() {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let folded = ((hash >> 24) ^ (hash >> 16) ^ (hash >> 8) ^ hash) as u8;
    if folded == 0 { 1 } else { folded }
}

/// Formats a USB serial into an Apple UDID, or falls back to a deterministic
/// non-empty bus/address key when the descriptor serial is unavailable so
/// devices never collide on an empty `""` map key.
fn format_udid_or_fallback(serial: &str, bus: u8, address: u8) -> String {
    let trimmed = serial.trim();
    if trimmed.is_empty() {
        format!("usb-{bus:02x}-{address:02x}")
    } else {
        format_udid(trimmed)
    }
}

/// True when `(vendor_id, product_id)` identifies a protected Apple host/bridge
/// device — specifically the Intel Mac T1/T2 bridge (`05ac:8600`) or Apple
/// Silicon Mac (`05ac:1905`) — that must never be probed, mode-switched,
/// config-switched, or have kernel drivers detached by the embedded iOS muxer.
#[must_use]
pub const fn is_protected_apple_bridge(vendor_id: u16, product_id: u16) -> bool {
    vendor_id == VID_APPLE
        && matches!(
            product_id,
            PID_APPLE_T2_COPROCESSOR | PID_APPLE_SILICON_RESTORE_MAX
        )
}

/// True when `product_id` is an Apple iOS device that speaks the multiplex
/// protocol (iPhone/iPad range `0x1290..=0x12bf`, or Apple silicon restore
/// modes `0x1901..=0x1904`), excluding protected host/bridge devices
/// (`0x8600` T1/T2 bridge and `0x1905` Apple Silicon Mac).
#[must_use]
pub fn is_mux_capable_product(product_id: u16) -> bool {
    if is_protected_apple_bridge(VID_APPLE, product_id) {
        return false;
    }
    (PID_RANGE_LOW..=PID_RANGE_HIGH).contains(&product_id)
        || (PID_APPLE_SILICON_RESTORE_LOW..=PID_APPLE_SILICON_RESTORE_HIGH).contains(&product_id)
}

/// Whether this process may open a device's USB node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsbAccess {
    /// The node opened for read/write.
    Ok,
    /// The node exists but this user lacks write access.
    Denied,
    /// Linux exposes no device node for this entry (or this is not Linux).
    NotApplicable,
}

/// Device node path for a bus/address pair, when the platform has one.
#[must_use]
pub fn device_node_path(bus: u8, address: u8) -> Option<PathBuf> {
    if cfg!(target_os = "linux") {
        Some(PathBuf::from(format!("/dev/bus/usb/{bus:03}/{address:03}")))
    } else {
        None
    }
}

/// Checks whether this process can open the raw USB node of `info`.
#[must_use]
pub fn check_usb_access(info: &AppleDeviceInfo) -> UsbAccess {
    let Some(path) = device_node_path(info.bus, info.address) else {
        return UsbAccess::NotApplicable;
    };
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
    {
        Ok(_) => UsbAccess::Ok,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => UsbAccess::Denied,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => UsbAccess::NotApplicable,
        Err(_) => UsbAccess::Denied,
    }
}

/// Inserts the standard Apple hyphen into 24-character modern UDIDs.
#[must_use]
pub fn format_udid(serial: &str) -> String {
    if serial.len() == 24 && serial.is_char_boundary(8) {
        format!("{}-{}", &serial[..8], &serial[8..])
    } else {
        serial.to_string()
    }
}

/// Lists attached Apple devices that speak the multiplex protocol.
///
/// # Errors
///
/// Returns [`UsbError::Nusb`] if USB enumeration fails.
pub async fn list_apple_devices() -> Result<Vec<AppleDeviceInfo>, UsbError> {
    let devices = nusb::list_devices().await?;
    Ok(devices
        .filter_map(|d| AppleDeviceInfo::from_nusb(&d))
        .collect())
}

/// An opened device with the multiplex interface claimed and its bulk endpoints
/// resolved.
pub struct UsbMuxDevice {
    /// Identity of the device.
    pub info: AppleDeviceInfo,
    /// nusb device handle, kept alive for control transfers and re-reads.
    pub device: Device,
    /// The claimed multiplex interface.
    pub interface: nusb::Interface,
    /// Inbound (device -> host) bulk endpoint. Boxed in an `Option` so the
    /// engine can move it into a dedicated reader task via [`Self::take_in`].
    pub ep_in: Option<Endpoint<Bulk, In>>,
    /// Outbound (host -> device) bulk endpoint.
    pub ep_out: Endpoint<Bulk, Out>,
    /// `wMaxPacketSize` of the outbound endpoint; writes that are an exact
    /// multiple of this need a trailing zero-length packet.
    pub max_packet_size: usize,
}

impl std::fmt::Debug for UsbMuxDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UsbMuxDevice")
            .field("info", &self.info)
            .field("max_packet_size", &self.max_packet_size)
            .finish_non_exhaustive()
    }
}

impl UsbMuxDevice {
    /// Opens the first attached Apple device, or the one matching `udid`.
    ///
    /// # Errors
    ///
    /// Returns [`UsbError::NotFound`] / [`UsbError::DeviceNotFound`] when no
    /// suitable device is attached, [`UsbError::NoMuxInterface`] when the
    /// multiplex interface cannot be located, and [`UsbError::ClaimFailed`]
    /// when another process already owns it.
    pub async fn open(udid: Option<&str>) -> Result<Self, UsbError> {
        let candidates: Vec<(AppleDeviceInfo, nusb::DeviceInfo)> = nusb::list_devices()
            .await?
            .filter_map(|raw| AppleDeviceInfo::from_nusb(&raw).map(|info| (info, raw)))
            .collect();
        if candidates.is_empty() {
            return Err(UsbError::NotFound);
        }
        let (info, nusb_info) = match udid {
            None => candidates.into_iter().next().expect("checked non-empty"),
            Some(wanted) => {
                let normalized = format_udid(wanted);
                candidates
                    .into_iter()
                    .find(|(d, _)| {
                        d.udid == normalized || (!d.serial.is_empty() && d.serial == wanted)
                    })
                    .ok_or_else(|| UsbError::DeviceNotFound(wanted.to_string()))?
            }
        };

        // Fail early with an actionable message instead of surfacing a bare
        // EACCES from deep inside the USB stack.
        if check_usb_access(&info) == UsbAccess::Denied {
            return Err(UsbError::PermissionDenied {
                path: device_node_path(info.bus, info.address).unwrap_or_default(),
                udid: info.udid.clone(),
            });
        }

        let device = match nusb_info.open().await {
            Ok(device) => device,
            Err(e) if e.kind() == nusb::ErrorKind::PermissionDenied => {
                return Err(UsbError::PermissionDenied {
                    path: device_node_path(info.bus, info.address).unwrap_or_default(),
                    udid: info.udid.clone(),
                });
            }
            Err(e) => return Err(UsbError::Nusb(e)),
        };

        if !is_protected_apple_bridge(info.vendor_id, info.product_id) {
            Self::prepare_mode(&device, &info).await;
        }

        let (configuration_value, interface_number) = find_mux_interface(&device)?;

        if !is_protected_apple_bridge(info.vendor_id, info.product_id) {
            ensure_configuration(&device, configuration_value).await;
        }

        // Re-resolve the interface after a possible configuration switch: the
        // descriptors may now describe a different set of interfaces.
        let (_, interface_number) = if configuration_value == 0 {
            (configuration_value, interface_number)
        } else {
            find_mux_interface(&device).unwrap_or((configuration_value, interface_number))
        };

        let interface = match device.claim_interface(interface_number).await {
            Ok(i) => i,
            Err(source) => {
                return Err(UsbError::ClaimFailed {
                    interface: interface_number,
                    udid: info.udid.clone(),
                    source,
                });
            }
        };

        let (in_addr, out_addr, max_packet_size) = find_bulk_endpoints(&interface)?;
        let ep_in = interface
            .endpoint::<Bulk, In>(in_addr)
            .map_err(|_| UsbError::NoMuxEndpoints)?;
        let ep_out = interface
            .endpoint::<Bulk, Out>(out_addr)
            .map_err(|_| UsbError::NoMuxEndpoints)?;

        tracing::debug!(
            udid = %info.udid,
            config = configuration_value,
            interface = interface_number,
            ep_in = format_args!("0x{in_addr:02x}"),
            ep_out = format_args!("0x{out_addr:02x}"),
            max_packet_size,
            "opened Apple mux interface"
        );

        Ok(Self {
            info,
            device,
            interface,
            ep_in: Some(ep_in),
            ep_out,
            max_packet_size,
        })
    }

    /// Reads one bulk chunk from the device, automatically issuing a USB
    /// `CLEAR_FEATURE(ENDPOINT_HALT)` (`clear_halt`) and retrying once on
    /// [`TransferError::Stall`].
    ///
    /// # Errors
    ///
    /// Propagates transfer failures.
    pub async fn read_chunk(&mut self, len: usize) -> Result<Vec<u8>, UsbError> {
        let ep_in = self.ep_in.as_mut().ok_or(UsbError::NoMuxEndpoints)?;
        read_in_chunk_with_stall_recovery(ep_in, 1, len).await
    }

    /// Writes `data` to the device, splitting exact `wMaxPacketSize`-multiple
    /// transfers by 1 byte (`len - 1`, `1`) so every transfer terminates with a
    /// short packet without depending on standalone ZLPs (which WSL2 /
    /// `usbipd-win` VHCI can drop), bounding completion with
    /// [`BULK_OUT_TIMEOUT`], and recovering once via `clear_halt()` on
    /// [`TransferError::Stall`].
    ///
    /// # Errors
    ///
    /// Propagates transfer failures or [`UsbError::WriteTimeout`] when the
    /// outbound bulk pipe wedges.
    pub async fn write_all(&mut self, data: &[u8]) -> Result<(), UsbError> {
        let mut ops = RealBulkOut {
            ep: &mut self.ep_out,
            max_packet_size: self.max_packet_size,
        };
        write_all_with_stall_recovery(&mut ops, data).await
    }

    /// Detaches the inbound endpoint so it can be moved into a reader task.
    ///
    /// # Panics
    ///
    /// Panics if called twice; the engine calls it exactly once at startup.
    pub fn take_in(&mut self) -> Endpoint<Bulk, In> {
        self.ep_in
            .take()
            .expect("inbound endpoint may only be taken once")
    }

    /// Asks the device which "mode" it is currently in and asks it to switch to
    /// the initial mode when it reports one of the special modes.
    ///
    /// Devices that predate the vendor request simply fail it; that is not an
    /// error and the current mode is kept.
    #[cfg(not(windows))]
    async fn prepare_mode(device: &Device, info: &AppleDeviceInfo) {
        use nusb::transfer::{ControlIn, ControlOut, ControlType, Recipient};

        if is_protected_apple_bridge(info.vendor_id, info.product_id) {
            tracing::debug!(
                udid = %info.udid,
                vid = format_args!("0x{:04x}", info.vendor_id),
                pid = format_args!("0x{:04x}", info.product_id),
                "skipping vendor mode probe on protected Apple bridge device"
            );
            return;
        }

        let current = device
            .control_in(
                ControlIn {
                    control_type: ControlType::Vendor,
                    recipient: Recipient::Device,
                    request: crate::frame::APPLE_VEND_SPECIFIC_GET_MODE,
                    value: 0,
                    index: 0,
                    length: 4,
                },
                Duration::from_millis(1000),
            )
            .await;

        let Ok(reply) = current else {
            tracing::debug!(
                udid = %info.udid,
                "device does not answer the vendor mode request; keeping current mode"
            );
            return;
        };
        if reply.len() < 4 {
            return;
        }
        tracing::debug!(
            udid = %info.udid,
            mode = ?reply,
            "device reported its usb mode"
        );

        let guessed = guess_mode(device);
        if guessed != 0 && guessed != MODE_INITIAL {
            tracing::info!(
                udid = %info.udid,
                from = guessed,
                to = MODE_INITIAL,
                "switching device usb mode to initial"
            );
            let _ = device
                .control_out(
                    ControlOut {
                        control_type: ControlType::Vendor,
                        recipient: Recipient::Device,
                        request: crate::frame::APPLE_VEND_SPECIFIC_SET_MODE,
                        value: 0,
                        index: u16::from(MODE_INITIAL),
                        data: &[MODE_INITIAL],
                    },
                    Duration::from_millis(1000),
                )
                .await;
        }
    }

    /// Windows exposes no vendor control request before an interface is
    /// claimed, so the mode request is skipped there and the device is used in
    /// whatever configuration it booted into.
    #[cfg(windows)]
    async fn prepare_mode(_device: &Device, _info: &AppleDeviceInfo) {}
}

/// Infers the Apple USB device mode from its USB configuration count.
///
/// Returns `0` when the mode cannot be determined, in which case no mode switch
/// should be attempted.
#[must_use]
pub fn guess_mode(device: &Device) -> u8 {
    let count = device.device_descriptor().num_configurations();
    match count {
        1 => 5,     // CDC-NCM direct
        2..=4 => 1, // initial mode
        6 => 4,     // USB Ethernet + CDC-NCM
        5 => 0,     // ambiguous: Valeria, NCM, both, or neither
        _ => 0,
    }
}

/// Finds the multiplexing interface and the configuration that carries it.
///
/// Returns `(configuration_value, interface_number)`. Configurations are
/// searched from the highest value down, so a device advertising both a
/// generic and a mux-capable configuration picks the mux one.
fn find_mux_interface(device: &Device) -> Result<(u8, u8), UsbError> {
    let mut configurations: Vec<_> = device.configurations().collect();
    configurations.sort_by_key(|c| std::cmp::Reverse(c.configuration_value()));

    for config in &configurations {
        for intf in config.interface_alt_settings() {
            if intf.class() == INTERFACE_CLASS
                && intf.subclass() == INTERFACE_SUBCLASS
                && intf.protocol() == INTERFACE_PROTOCOL
                && intf.num_endpoints() == 2
            {
                return Ok((config.configuration_value(), intf.interface_number()));
            }
        }
    }
    Err(UsbError::NoMuxInterface)
}

/// Splits an outbound USB bulk write so no transfer is an exact non-zero
/// multiple of `max_packet_size`.
///
/// Splitting an exact-multiple payload (e.g. `49_152 = 96 * 512`) into
/// `(len - 1, 1)` guarantees every URB ends with a short packet without ever
/// sending a standalone zero-length packet (ZLP), preventing WSL2/`usbipd-win`
/// ZLP drops from stalling iOS 27.
#[must_use]
pub(crate) fn split_zlp_avoiding_chunks(
    data: &[u8],
    max_packet_size: usize,
) -> (&[u8], Option<&[u8]>) {
    if data.is_empty() {
        return (&[], None);
    }
    if max_packet_size > 1 && data.len() > 1 && data.len().is_multiple_of(max_packet_size) {
        let split_at = data.len() - 1;
        (&data[..split_at], Some(&data[split_at..]))
    } else {
        (data, None)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum DrainError<E> {
    Transfer(E),
    Timeout,
}

trait OutTransferQueue {
    type Error;
    fn pending_count(&self) -> usize;
    fn cancel_remaining(&mut self);
    async fn next_status(&mut self) -> Result<(), Self::Error>;
}

impl OutTransferQueue for Endpoint<Bulk, Out> {
    type Error = TransferError;

    fn pending_count(&self) -> usize {
        self.pending()
    }

    fn cancel_remaining(&mut self) {
        self.cancel_all();
    }

    async fn next_status(&mut self) -> Result<(), Self::Error> {
        self.next_complete().await.status
    }
}

/// Drains all pending outbound transfers within `timeout`, cancelling and
/// draining any trailing queued transfers on error or timeout so the next write
/// never observes a stale completion.
async fn drain_out_transfers_with_timeout<Q: OutTransferQueue>(
    queue: &mut Q,
    timeout: Duration,
) -> Result<(), DrainError<Q::Error>> {
    let deadline = tokio::time::Instant::now() + timeout;
    let mut first_err: Option<DrainError<Q::Error>> = None;

    while queue.pending_count() > 0 {
        let wait_for = if first_err.is_some() {
            CANCEL_DRAIN_TIMEOUT
        } else {
            deadline.saturating_duration_since(tokio::time::Instant::now())
        };

        if wait_for.is_zero() {
            if first_err.is_none() {
                first_err = Some(DrainError::Timeout);
                queue.cancel_remaining();
                continue;
            }
            break;
        }

        match tokio::time::timeout(wait_for, queue.next_status()).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                if first_err.is_none() {
                    first_err = Some(DrainError::Transfer(err));
                    queue.cancel_remaining();
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some(DrainError::Timeout);
                    queue.cancel_remaining();
                } else {
                    break;
                }
            }
        }
    }

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

trait BulkOutOps {
    async fn write_once(&mut self, data: &[u8]) -> Result<(), UsbError>;
    async fn clear_halt_ep(&mut self) -> Result<(), String>;
}

struct RealBulkOut<'a> {
    ep: &'a mut Endpoint<Bulk, Out>,
    max_packet_size: usize,
}

impl BulkOutOps for RealBulkOut<'_> {
    async fn write_once(&mut self, data: &[u8]) -> Result<(), UsbError> {
        let (first, second) = split_zlp_avoiding_chunks(data, self.max_packet_size);
        if !first.is_empty() {
            self.ep.submit(Buffer::from(first));
        }
        if let Some(tail) = second {
            self.ep.submit(Buffer::from(tail));
        }
        drain_out_transfers_with_timeout(self.ep, BULK_OUT_TIMEOUT)
            .await
            .map_err(|err| match err {
                DrainError::Transfer(t) => UsbError::Transfer(t),
                DrainError::Timeout => UsbError::WriteTimeout(BULK_OUT_TIMEOUT),
            })
    }

    async fn clear_halt_ep(&mut self) -> Result<(), String> {
        self.ep.clear_halt().await.map_err(|e| e.to_string())
    }
}

/// Writes `data` over a bulk-OUT endpoint, recovering once via `clear_halt()`
/// if the endpoint reports [`TransferError::Stall`].
async fn write_all_with_stall_recovery<E: BulkOutOps>(
    ep: &mut E,
    data: &[u8],
) -> Result<(), UsbError> {
    match ep.write_once(data).await {
        Err(UsbError::Transfer(TransferError::Stall)) => {
            tracing::warn!("USB bulk-OUT endpoint stalled; issuing clear_halt() and retrying once");
            if let Err(clear_err) = ep.clear_halt_ep().await {
                tracing::warn!(%clear_err, "USB bulk-OUT clear_halt() failed");
                return Err(UsbError::Transfer(TransferError::Stall));
            }
            ep.write_once(data).await
        }
        other => other,
    }
}

trait BulkInOps {
    async fn read_once(&mut self) -> Result<Vec<u8>, TransferError>;
    async fn cancel_and_drain(&mut self);
    async fn clear_halt_ep(&mut self) -> Result<(), String>;
}

struct RealBulkIn<'a> {
    ep: &'a mut Endpoint<Bulk, In>,
    min_pending: usize,
    buf_len: usize,
}

impl BulkInOps for RealBulkIn<'_> {
    async fn read_once(&mut self) -> Result<Vec<u8>, TransferError> {
        while self.ep.pending() < self.min_pending {
            self.ep.submit(Buffer::new(self.buf_len));
        }
        let completion = self.ep.next_complete().await;
        completion.status?;
        let mut out = completion.buffer.into_vec();
        out.truncate(completion.actual_len);
        Ok(out)
    }

    async fn cancel_and_drain(&mut self) {
        if self.ep.pending() > 0 {
            self.ep.cancel_all();
            while self.ep.pending() > 0 {
                if tokio::time::timeout(CANCEL_DRAIN_TIMEOUT, self.ep.next_complete())
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }
    }

    async fn clear_halt_ep(&mut self) -> Result<(), String> {
        self.ep.clear_halt().await.map_err(|e| e.to_string())
    }
}

/// Reads one bulk-IN chunk, cancelling pending URBs, calling `clear_halt()`,
/// and retrying once if the endpoint reports [`TransferError::Stall`].
async fn read_chunk_with_stall_recovery<E: BulkInOps>(ep: &mut E) -> Result<Vec<u8>, UsbError> {
    match ep.read_once().await {
        Ok(bytes) => Ok(bytes),
        Err(TransferError::Stall) => {
            tracing::warn!(
                "USB bulk-IN endpoint stalled; draining pending transfers, issuing clear_halt(), and retrying once"
            );
            ep.cancel_and_drain().await;
            if let Err(clear_err) = ep.clear_halt_ep().await {
                tracing::warn!(%clear_err, "USB bulk-IN clear_halt() failed");
                return Err(UsbError::Transfer(TransferError::Stall));
            }
            ep.read_once().await.map_err(UsbError::Transfer)
        }
        Err(err) => Err(UsbError::Transfer(err)),
    }
}

/// Shared bulk-IN read helper (used by both [`UsbMuxDevice::read_chunk`] and
/// the mux engine reader loop) with automatic `clear_halt()` stall recovery.
pub(crate) async fn read_in_chunk_with_stall_recovery(
    ep: &mut Endpoint<Bulk, In>,
    min_pending: usize,
    buf_len: usize,
) -> Result<Vec<u8>, UsbError> {
    let mut ops = RealBulkIn {
        ep,
        min_pending: min_pending.max(1),
        buf_len,
    };
    read_chunk_with_stall_recovery(&mut ops).await
}

/// Makes `configuration_value` the active configuration, detaching kernel
/// drivers from both the currently active configuration (required on Linux
/// before `USBDEVFS_SETCONFIGURATION` when `ipheth`/`cdc_ncm` is bound) and
/// the target configuration.
async fn ensure_configuration(device: &Device, configuration_value: u8) {
    let desc = device.device_descriptor();
    if is_protected_apple_bridge(desc.vendor_id(), desc.product_id()) {
        tracing::debug!(
            vid = format_args!("0x{:04x}", desc.vendor_id()),
            pid = format_args!("0x{:04x}", desc.product_id()),
            "skipping kernel driver detach and configuration switch on protected Apple bridge"
        );
        return;
    }

    let active_cfg = device.active_configuration().ok();
    if active_cfg
        .as_ref()
        .map(nusb::descriptors::ConfigurationDescriptor::configuration_value)
        == Some(configuration_value)
    {
        return;
    }

    let mut detached = std::collections::BTreeSet::new();
    if let Some(active) = active_cfg {
        for intf in active.interface_alt_settings() {
            let num = intf.interface_number();
            if detached.insert(num) {
                let _ = device.detach_kernel_driver(num);
            }
        }
    }
    if let Some(config) = device
        .configurations()
        .find(|c| c.configuration_value() == configuration_value)
    {
        for intf in config.interface_alt_settings() {
            let num = intf.interface_number();
            if detached.insert(num) {
                let _ = device.detach_kernel_driver(num);
            }
        }
    }

    match device.set_configuration(configuration_value).await {
        Ok(()) => tracing::debug!(configuration_value, "switched usb configuration"),
        Err(e) => {
            // Not fatal: the interface may already be reachable in the current
            // configuration, and Windows does not support this call at all.
            tracing::warn!(%e, configuration_value, "could not set usb configuration");
        }
    }
}

/// Locates the bulk in/out endpoints and the outbound max packet size.
fn find_bulk_endpoints(interface: &nusb::Interface) -> Result<(u8, u8, usize), UsbError> {
    use nusb::descriptors::TransferType;

    let mut ep_in = None;
    let mut ep_out = None;
    let mut max_packet_size = 0;

    for intf in interface.descriptors() {
        for ep in intf.endpoints() {
            if ep.transfer_type() != TransferType::Bulk {
                continue;
            }
            // Bit 7 of an endpoint address selects the direction: set means IN.
            if ep.address() & 0x80 != 0 {
                ep_in = Some(ep.address());
            } else {
                ep_out = Some(ep.address());
                max_packet_size = ep.max_packet_size();
            }
        }
    }

    match (ep_in, ep_out) {
        (Some(i), Some(o)) => Ok((i, o, max_packet_size.max(64))),
        _ => Err(UsbError::NoMuxEndpoints),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    struct MockOutQueue {
        items: VecDeque<Result<(), &'static str>>,
        cancelled: bool,
    }

    impl OutTransferQueue for MockOutQueue {
        type Error = &'static str;

        fn pending_count(&self) -> usize {
            self.items.len()
        }

        fn cancel_remaining(&mut self) {
            self.cancelled = true;
            for item in &mut self.items {
                *item = Err("cancelled");
            }
        }

        async fn next_status(&mut self) -> Result<(), Self::Error> {
            self.items.pop_front().expect("queue checked non-empty")
        }
    }

    #[test]
    fn bus_number_disambiguates_windows_root_hub_ids_and_parses_hex() {
        assert_eq!(parse_bus_number_from_id("14"), 0x14);
        assert_eq!(parse_bus_number_from_id("0a"), 0x0a);
        assert_eq!(parse_bus_number_from_id(""), 0);

        let hub0 = parse_bus_number_from_id("PCIROOT(0)#PCI(1400)#USBROOT(0)");
        let hub1 = parse_bus_number_from_id("PCIROOT(0)#PCI(1400)#USBROOT(1)");
        assert_ne!(hub0, 0);
        assert_ne!(hub1, 0);
        assert_ne!(hub0, hub1);
        // Deterministic across repeated calls.
        assert_eq!(
            hub0,
            parse_bus_number_from_id("PCIROOT(0)#PCI(1400)#USBROOT(0)")
        );
    }

    #[test]
    fn empty_serial_produces_unique_non_empty_fallback_udid() {
        assert_eq!(
            format_udid_or_fallback("000081400000000000000001", 1, 2),
            "00008140-0000000000000001"
        );
        let dev_a = format_udid_or_fallback("", 1, 2);
        let dev_b = format_udid_or_fallback("   ", 1, 3);
        assert!(!dev_a.is_empty());
        assert_ne!(dev_a, dev_b);
        assert_eq!(dev_a, "usb-01-02");
        assert_eq!(dev_b, "usb-01-03");
    }

    #[tokio::test]
    async fn write_error_cancels_and_drains_queued_tail() {
        let mut queue = MockOutQueue {
            items: VecDeque::from([
                Err("data-transfer-stalled"),
                Ok(()), // queued tail chunk
            ]),
            cancelled: false,
        };

        let result = drain_out_transfers_with_timeout(&mut queue, Duration::from_secs(1)).await;

        assert_eq!(result, Err(DrainError::Transfer("data-transfer-stalled")));
        assert!(
            queue.cancelled,
            "trailing transfer must be cancelled on first transfer error"
        );
        assert_eq!(
            queue.items.len(),
            0,
            "all pending completions must be drained before returning"
        );
    }

    #[tokio::test]
    async fn bulk_out_timeout_cancels_and_drains_wedged_transfer() {
        struct WedgedOutQueue {
            pending: usize,
            cancelled: bool,
        }

        impl OutTransferQueue for WedgedOutQueue {
            type Error = &'static str;

            fn pending_count(&self) -> usize {
                self.pending
            }

            fn cancel_remaining(&mut self) {
                self.cancelled = true;
            }

            async fn next_status(&mut self) -> Result<(), Self::Error> {
                if self.cancelled {
                    self.pending = self.pending.saturating_sub(1);
                    return Err("cancelled");
                }
                std::future::pending::<()>().await;
                unreachable!()
            }
        }

        let mut queue = WedgedOutQueue {
            pending: 2,
            cancelled: false,
        };

        let result = drain_out_transfers_with_timeout(&mut queue, Duration::from_millis(25)).await;
        assert_eq!(result, Err(DrainError::Timeout));
        assert!(queue.cancelled, "timeout must cancel pending URBs");
        assert_eq!(
            queue.pending, 0,
            "cancelled URBs must be drained before returning"
        );
    }

    #[test]
    fn zlp_avoiding_split_breaks_exact_max_packet_multiples_by_one_byte() {
        // 49,152 B = 96 * 512 (USB 2.0 HS) and 48 * 1024 (USB 3.0 SS).
        let exact_mtu: Vec<u8> = (0..49_152).map(|i| (i & 0xff) as u8).collect();
        for w_max_packet in [64usize, 512, 1024] {
            let (first, second) = split_zlp_avoiding_chunks(&exact_mtu, w_max_packet);
            let tail = second.expect("exact multiple must be split to avoid ZLP");
            assert_eq!(first.len(), 49_151);
            assert_eq!(tail.len(), 1);
            assert!(!first.len().is_multiple_of(w_max_packet));
            assert!(!tail.len().is_multiple_of(w_max_packet));
            // Recombined bytes match original payload identically.
            let mut recombined = Vec::with_capacity(exact_mtu.len());
            recombined.extend_from_slice(first);
            recombined.extend_from_slice(tail);
            assert_eq!(recombined, exact_mtu);
        }

        // Exact single-packet multiple (512 B) splits into (511, 1).
        let exact_512 = vec![0x42u8; 512];
        let (f, s) = split_zlp_avoiding_chunks(&exact_512, 512);
        assert_eq!(f.len(), 511);
        assert_eq!(s.unwrap().len(), 1);

        // Non-multiple (513 B) stays a single transfer.
        let non_multiple = vec![0x42u8; 513];
        let (f, s) = split_zlp_avoiding_chunks(&non_multiple, 512);
        assert_eq!(f.len(), 513);
        assert!(s.is_none());

        // Empty slice produces no chunks.
        let (f, s) = split_zlp_avoiding_chunks(&[], 512);
        assert!(f.is_empty());
        assert!(s.is_none());
    }

    #[test]
    fn t1_t2_and_apple_silicon_mac_bridges_are_guarded_from_probing() {
        // Apple T1/T2 bridge (05ac:8600) and Apple Silicon Mac (05ac:1905)
        // must be flagged as protected and excluded from mux enumeration.
        assert!(is_protected_apple_bridge(VID_APPLE, 0x8600));
        assert!(is_protected_apple_bridge(VID_APPLE, 0x1905));
        assert!(!is_mux_capable_product(0x8600));
        assert!(!is_mux_capable_product(0x1905));

        // Non-Apple vendor with same PID is not an Apple bridge.
        assert!(!is_protected_apple_bridge(0x1234, 0x8600));
        assert!(!is_protected_apple_bridge(0x1234, 0x1905));

        // Real iPhone/iPad PIDs remain mux-capable and unguarded.
        assert!(!is_protected_apple_bridge(VID_APPLE, 0x12a8));
        assert!(is_mux_capable_product(0x12a8));
        assert!(is_mux_capable_product(0x1290));
        assert!(is_mux_capable_product(0x12bf));
        // Apple Silicon restore range 0x1901..=0x1904 remains allowed.
        assert!(is_mux_capable_product(0x1901));
        assert!(is_mux_capable_product(0x1904));
    }

    struct MockBulkOut {
        outcomes: VecDeque<Result<(), UsbError>>,
        clear_halt_result: Result<(), String>,
        clear_halt_calls: usize,
        write_calls: usize,
    }

    impl BulkOutOps for MockBulkOut {
        async fn write_once(&mut self, _data: &[u8]) -> Result<(), UsbError> {
            self.write_calls += 1;
            self.outcomes
                .pop_front()
                .expect("unexpected write_once call")
        }

        async fn clear_halt_ep(&mut self) -> Result<(), String> {
            self.clear_halt_calls += 1;
            self.clear_halt_result.clone()
        }
    }

    struct MockBulkIn {
        outcomes: VecDeque<Result<Vec<u8>, TransferError>>,
        clear_halt_result: Result<(), String>,
        drain_calls: usize,
        clear_halt_calls: usize,
        read_calls: usize,
    }

    impl BulkInOps for MockBulkIn {
        async fn read_once(&mut self) -> Result<Vec<u8>, TransferError> {
            self.read_calls += 1;
            self.outcomes
                .pop_front()
                .expect("unexpected read_once call")
        }

        async fn cancel_and_drain(&mut self) {
            self.drain_calls += 1;
        }

        async fn clear_halt_ep(&mut self) -> Result<(), String> {
            self.clear_halt_calls += 1;
            self.clear_halt_result.clone()
        }
    }

    #[tokio::test]
    async fn bulk_out_stall_clears_halt_and_retries_once() {
        // 1. Stall -> clear_halt succeeds -> retry succeeds.
        let mut ep = MockBulkOut {
            outcomes: VecDeque::from([Err(UsbError::Transfer(TransferError::Stall)), Ok(())]),
            clear_halt_result: Ok(()),
            clear_halt_calls: 0,
            write_calls: 0,
        };
        write_all_with_stall_recovery(&mut ep, b"hello")
            .await
            .expect("retry after clear_halt should succeed");
        assert_eq!(ep.clear_halt_calls, 1);
        assert_eq!(ep.write_calls, 2);

        // 2. Repeated stall -> bounded single retry returns TransferError::Stall.
        let mut ep2 = MockBulkOut {
            outcomes: VecDeque::from([
                Err(UsbError::Transfer(TransferError::Stall)),
                Err(UsbError::Transfer(TransferError::Stall)),
            ]),
            clear_halt_result: Ok(()),
            clear_halt_calls: 0,
            write_calls: 0,
        };
        let err = write_all_with_stall_recovery(&mut ep2, b"hello")
            .await
            .unwrap_err();
        assert!(matches!(err, UsbError::Transfer(TransferError::Stall)));
        assert_eq!(ep2.clear_halt_calls, 1);
        assert_eq!(ep2.write_calls, 2);

        // 3. clear_halt failure -> returns TransferError::Stall without retrying.
        let mut ep3 = MockBulkOut {
            outcomes: VecDeque::from([Err(UsbError::Transfer(TransferError::Stall))]),
            clear_halt_result: Err("control transfer failed".into()),
            clear_halt_calls: 0,
            write_calls: 0,
        };
        let err3 = write_all_with_stall_recovery(&mut ep3, b"hello")
            .await
            .unwrap_err();
        assert!(matches!(err3, UsbError::Transfer(TransferError::Stall)));
        assert_eq!(ep3.clear_halt_calls, 1);
        assert_eq!(ep3.write_calls, 1);

        // 4. Non-stall error (e.g. Disconnected) does NOT invoke clear_halt or retry.
        let mut ep4 = MockBulkOut {
            outcomes: VecDeque::from([Err(UsbError::Transfer(TransferError::Disconnected))]),
            clear_halt_result: Ok(()),
            clear_halt_calls: 0,
            write_calls: 0,
        };
        let err4 = write_all_with_stall_recovery(&mut ep4, b"hello")
            .await
            .unwrap_err();
        assert!(matches!(
            err4,
            UsbError::Transfer(TransferError::Disconnected)
        ));
        assert_eq!(ep4.clear_halt_calls, 0);
        assert_eq!(ep4.write_calls, 1);
    }

    #[tokio::test]
    async fn bulk_in_stall_drains_clears_halt_and_retries_once() {
        // 1. Stall -> cancel/drain -> clear_halt -> retry succeeds.
        let mut ep = MockBulkIn {
            outcomes: VecDeque::from([Err(TransferError::Stall), Ok(b"payload".to_vec())]),
            clear_halt_result: Ok(()),
            drain_calls: 0,
            clear_halt_calls: 0,
            read_calls: 0,
        };
        let data = read_chunk_with_stall_recovery(&mut ep)
            .await
            .expect("retry after clear_halt should succeed");
        assert_eq!(data, b"payload");
        assert_eq!(ep.drain_calls, 1);
        assert_eq!(ep.clear_halt_calls, 1);
        assert_eq!(ep.read_calls, 2);

        // 2. Repeated stall -> bounded single retry returns TransferError::Stall.
        let mut ep2 = MockBulkIn {
            outcomes: VecDeque::from([Err(TransferError::Stall), Err(TransferError::Stall)]),
            clear_halt_result: Ok(()),
            drain_calls: 0,
            clear_halt_calls: 0,
            read_calls: 0,
        };
        let err = read_chunk_with_stall_recovery(&mut ep2).await.unwrap_err();
        assert!(matches!(err, UsbError::Transfer(TransferError::Stall)));
        assert_eq!(ep2.drain_calls, 1);
        assert_eq!(ep2.clear_halt_calls, 1);
        assert_eq!(ep2.read_calls, 2);

        // 3. Non-stall error does NOT drain or call clear_halt.
        let mut ep3 = MockBulkIn {
            outcomes: VecDeque::from([Err(TransferError::Disconnected)]),
            clear_halt_result: Ok(()),
            drain_calls: 0,
            clear_halt_calls: 0,
            read_calls: 0,
        };
        let err3 = read_chunk_with_stall_recovery(&mut ep3).await.unwrap_err();
        assert!(matches!(
            err3,
            UsbError::Transfer(TransferError::Disconnected)
        ));
        assert_eq!(ep3.drain_calls, 0);
        assert_eq!(ep3.clear_halt_calls, 0);
        assert_eq!(ep3.read_calls, 1);
    }
}
