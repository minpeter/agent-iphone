//! Error types for `agent-iphone-protocol`.

use thiserror::Error;

pub type ProtocolResult<T> = Result<T, ProtocolError>;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("no iOS device found: {0}")]
    DeviceNotFound(String),

    #[error("connection failed: {0}")]
    Connection(String),

    #[error("operation timed out: {0}")]
    Timeout(String),

    #[error(
        "device is locked: {operation} needs an unlocked, awake iPhone -- iOS does not answer \
         app services while it is on the lock screen or the display is off. Unlock it (Face ID or \
         passcode) and retry, or run `agent-iphone wait-auth` to wait for the human"
    )]
    DeviceLocked {
        /// Operation that was refused.
        operation: String,
    },

    #[error("CoreDevice service error ({service}): {message}")]
    Service { service: String, message: String },

    #[error("application launch failed for {bundle_id:?}: {message}")]
    AppLaunchFailed {
        bundle_id: String,
        code: Option<i64>,
        message: String,
    },

    #[error("accessibility service unavailable: {0}")]
    AxUnavailable(String),

    #[error("accessibility parse error: {0}")]
    AxParse(String),

    #[error("accessibility timeout: {0}")]
    AxTimeout(String),

    #[error("MP4 muxer error: {0}")]
    Mp4(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("unsupported operation: {0}")]
    Unsupported(String),

    #[error("pairing error: {0}")]
    Pairing(String),

    #[error("iOS protocol error: {0}")]
    Idevice(#[from] idevice::IdeviceError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("plist error: {0}")]
    Plist(#[from] plist::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
