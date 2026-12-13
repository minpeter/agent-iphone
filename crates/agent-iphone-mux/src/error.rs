//! Errors raised by the embedded muxer.

use crate::frame::FrameError;
use crate::usb::UsbError;

/// Anything that can go wrong while multiplexing a device over USB.
#[derive(Debug, thiserror::Error)]
pub enum MuxError {
    /// USB transport failure.
    #[error(transparent)]
    Usb(#[from] UsbError),
    /// A USB bulk transfer failed outside the transport wrapper.
    #[error("usb transfer: {0}")]
    Transfer(#[from] nusb::transfer::TransferError),
    /// Malformed mux framing.
    #[error(transparent)]
    Frame(#[from] FrameError),
    /// The device did not answer within the allotted time.
    #[error("device did not answer in time")]
    Timeout,
    /// The version exchange did not look like the mux protocol.
    #[error("unexpected handshake: {0}")]
    BadHandshake(String),
    /// The device reset the connection instead of acknowledging it.
    #[error("device refused connection to port {dest_port} (host port {source_port})")]
    ConnectionRefused {
        /// Host-side port allocated for the attempt.
        source_port: u16,
        /// Device-side port that was targeted.
        dest_port: u16,
    },
    /// The device reset an established connection.
    #[error("connection on host port {0} was reset by the device")]
    ConnectionReset(u16),
    /// A port was used that was never established.
    #[error("no connection on host port {0}")]
    UnknownConnection(u16),
    /// Local I/O failure (socket, file, store).
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// Anything else.
    #[error("{0}")]
    Other(String),
}
