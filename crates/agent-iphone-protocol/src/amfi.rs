//! Apple Mobile File Integrity (`com.apple.amfi.lockdown` / `com.apple.amfi.lockdown.shim.remote`)
//! wrappers for inspecting and revealing iOS Developer Mode.

use idevice::IdeviceService;
use idevice::services::amfi::AmfiClient;
use idevice::usbmuxd::Connection as UsbmuxConnection;
use serde::{Deserialize, Serialize};

use crate::error::{ProtocolError, ProtocolResult};

/// Canonical lockdown service name for AMFI.
pub const AMFI_SERVICE: &str = "com.apple.amfi.lockdown";
/// Canonical RSD shim service name for AMFI on iOS 17+.
pub const AMFI_RSD_SERVICE: &str = "com.apple.amfi.lockdown.shim.remote";

/// Developer Mode readiness snapshot reported by AMFI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeveloperModeStatus {
    pub enabled: bool,
    pub transport: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
}

/// Result of invoking an AMFI Developer Mode action (`reveal`, `enable`, `accept`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeveloperModeActionResult {
    pub ok: bool,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub developer_mode_enabled: Option<bool>,
    pub instructions: String,
}

/// Query Developer Mode status via an established [`AmfiClient`].
pub async fn get_developer_mode_status(client: &mut AmfiClient) -> ProtocolResult<bool> {
    client
        .get_developer_mode_status()
        .await
        .map_err(ProtocolError::Idevice)
}

/// Reveal the Developer Mode toggle in iOS Settings (`Settings -> Privacy & Security -> Developer Mode`)
/// via an established [`AmfiClient`].
pub async fn reveal_developer_mode(client: &mut AmfiClient) -> ProtocolResult<()> {
    client
        .reveal_developer_mode_option_in_ui()
        .await
        .map_err(ProtocolError::Idevice)
}

/// Enable Developer Mode (triggers a reboot prompt on iOS 18+) via an established [`AmfiClient`].
pub async fn enable_developer_mode(client: &mut AmfiClient) -> ProtocolResult<()> {
    client
        .enable_developer_mode()
        .await
        .map_err(ProtocolError::Idevice)
}

/// Show the post-reboot Developer Mode confirmation dialog via an established [`AmfiClient`].
pub async fn accept_developer_mode(client: &mut AmfiClient) -> ProtocolResult<()> {
    client
        .accept_developer_mode()
        .await
        .map_err(ProtocolError::Idevice)
}

/// Connect to a USB-attached iOS device via `usbmuxd` and query AMFI Developer Mode status.
pub async fn get_developer_mode_status_usb(
    udid_filter: Option<&str>,
) -> ProtocolResult<DeveloperModeStatus> {
    let (udid, mut client) = connect_usb_amfi(udid_filter).await?;
    let enabled = get_developer_mode_status(&mut client).await?;
    Ok(DeveloperModeStatus {
        enabled,
        transport: "usb".to_string(),
        udid: Some(udid),
    })
}

/// Connect to a USB-attached iOS device via `usbmuxd` and reveal the Developer Mode toggle in iOS Settings.
pub async fn reveal_developer_mode_usb(
    udid_filter: Option<&str>,
) -> ProtocolResult<DeveloperModeActionResult> {
    let (udid, mut client) = connect_usb_amfi(udid_filter).await?;
    let already_enabled = get_developer_mode_status(&mut client).await.ok();
    if already_enabled == Some(true) {
        return Ok(DeveloperModeActionResult {
            ok: true,
            action: "reveal_developer_mode".to_string(),
            udid: Some(udid),
            developer_mode_enabled: Some(true),
            instructions: "Developer Mode is already enabled on this iOS device.".to_string(),
        });
    }
    reveal_developer_mode(&mut client).await?;
    Ok(DeveloperModeActionResult {
        ok: true,
        action: "reveal_developer_mode".to_string(),
        udid: Some(udid),
        developer_mode_enabled: already_enabled,
        instructions: "Developer Mode option is now revealed on the iPhone: open Settings -> Privacy & Security -> Developer Mode, toggle it ON, and reboot when prompted.".to_string(),
    })
}

async fn connect_usb_amfi(udid_filter: Option<&str>) -> ProtocolResult<(String, AmfiClient)> {
    let mut mux = crate::muxd::connection().await?;
    let devs = mux.get_devices().await?;
    let dev = devs
        .into_iter()
        .find(|d| {
            d.connection_type == UsbmuxConnection::Usb
                && udid_filter.is_none_or(|want| d.udid.eq_ignore_ascii_case(want))
        })
        .ok_or_else(|| {
            ProtocolError::DeviceNotFound(
                udid_filter
                    .map(|u| format!("no USB device matching UDID {u}"))
                    .unwrap_or_else(|| "no USB iOS device connected".to_owned()),
            )
        })?;
    let udid = dev.udid.clone();
    let provider = dev.to_provider(crate::muxd::addr().await, "agent-iphone-amfi");
    let client = AmfiClient::connect(&provider).await?;
    Ok((udid, client))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amfi_service_constants_match_apple_lockdown_and_rsd_names() {
        assert_eq!(AMFI_SERVICE, "com.apple.amfi.lockdown");
        assert_eq!(AMFI_RSD_SERVICE, "com.apple.amfi.lockdown.shim.remote");
    }

    #[test]
    fn developer_mode_action_result_serializes_clean_camel_case_json() {
        let res = DeveloperModeActionResult {
            ok: true,
            action: "reveal_developer_mode".to_string(),
            udid: Some("00008140-TEST".to_string()),
            developer_mode_enabled: Some(false),
            instructions: "Open Settings -> Privacy & Security -> Developer Mode".to_string(),
        };
        let json = serde_json::to_value(&res).unwrap();
        assert_eq!(json["ok"], true);
        assert_eq!(json["developerModeEnabled"], false);
        assert_eq!(json["udid"], "00008140-TEST");
    }
}
