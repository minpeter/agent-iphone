//! Pure-Rust, in-process Apple `usbmux` over USB.
//!
//! `agent-iphone` normally borrows the operating system's `usbmuxd` daemon to
//! reach an iPhone: on macOS Apple ships one, on Windows "Apple Devices"
//! provides one on port 27015, and on Linux the user has to install, enable and
//! permission it. This crate removes that dependency by speaking the mux
//! protocol to the device directly.
//!
//! Layering, bottom to top:
//!
//! * [`usb`] — enumerate Apple devices, pick the multiplexing configuration,
//!   claim the interface, own the bulk endpoints.
//! * [`frame`] — the mux wire format: 8- or 16-byte header, version payload,
//!   and the fake-`tcphdr` that carries every byte of real traffic.
//! * [`session`] — one device's version handshake plus fake-TCP connections.
//!
//! The socket layer that makes this a drop-in replacement (a usbmuxd-compatible
//! unix socket, so unchanged `idevice` clients just point
//! `UsbmuxdAddr::UnixSocket` at us) is built on top of [`session`].

#![forbid(unsafe_code)]

pub mod engine;
pub mod error;
pub mod frame;
pub mod server;
pub mod session;
pub mod store;
pub mod usb;

pub use engine::{MuxChannel, MuxEngine, MuxReceiver, MuxSender};
pub use error::MuxError;
pub use frame::{
    FrameDecoder, FrameError, MuxHeader, MuxPacket, MuxVersion, TcpHeader, VersionHeader, tcp_flags,
};
pub use server::RunningServer;
pub use session::{Handshake, MuxSession, TcpConnection};
pub use store::PairRecordStore;
pub use usb::{
    AppleDeviceInfo, UsbAccess, UsbError, UsbMuxDevice, check_usb_access, device_node_path,
    format_udid, list_apple_devices,
};
