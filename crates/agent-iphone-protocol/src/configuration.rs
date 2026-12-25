//! CoreDevice `com.apple.coredevice.configuration` and `com.apple.coredevice.devicecontrol`
//! (orientation) wrappers built directly on vendored `idevice 0.1.68` clients.

use idevice::ReadWrite;
use idevice::services::core_device::{
    ColorFilter, ConfigurationServiceClient, Orientation, OrientationServiceClient,
    OrientationState, RotationDirection, UserInterfaceStyle,
};
use serde::{Deserialize, Serialize};

use crate::error::{ProtocolError, ProtocolResult};

/// Canonical RSD service name for CoreDevice configuration.
pub const CONFIGURATION_RSD_SERVICE: &str = "com.apple.coredevice.configuration";
/// Canonical RSD service name for CoreDevice orientation / devicecontrol.
pub const DEVICECONTROL_RSD_SERVICE: &str = "com.apple.coredevice.devicecontrol";

/// System light/dark appearance mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceAppearance {
    Light,
    Dark,
}

impl From<UserInterfaceStyle> for DeviceAppearance {
    fn from(style: UserInterfaceStyle) -> Self {
        match style {
            UserInterfaceStyle::Light => Self::Light,
            UserInterfaceStyle::Dark => Self::Dark,
        }
    }
}

impl From<DeviceAppearance> for UserInterfaceStyle {
    fn from(appearance: DeviceAppearance) -> Self {
        match appearance {
            DeviceAppearance::Light => Self::Light,
            DeviceAppearance::Dark => Self::Dark,
        }
    }
}

/// Serializable accessibility color filter state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceColorFilter {
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
}

impl From<ColorFilter> for DeviceColorFilter {
    fn from(cf: ColorFilter) -> Self {
        Self {
            enabled: cf.enabled,
            filter_type: cf.filter_type,
            intensity: cf.intensity,
        }
    }
}

/// Read-only snapshot of CoreDevice configuration & accessibility settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceConfigurationSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<DeviceAppearance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduce_motion: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduce_transparency: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_borders: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_filter: Option<DeviceColorFilter>,
}

/// Direction for 90-degree programmatic device rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceRotationDirection {
    Left,
    Right,
}

impl From<DeviceRotationDirection> for RotationDirection {
    fn from(dir: DeviceRotationDirection) -> Self {
        match dir {
            DeviceRotationDirection::Left => Self::Left,
            DeviceRotationDirection::Right => Self::Right,
        }
    }
}

/// Serializable device orientation state returned by `com.apple.coredevice.devicecontrol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceOrientationState {
    pub orientation: String,
    pub non_flat_orientation: String,
    pub locked: bool,
}

fn orientation_to_str(o: &Orientation) -> String {
    match o {
        Orientation::Portrait => "portrait".to_string(),
        Orientation::PortraitUpsideDown => "portraitUpsideDown".to_string(),
        Orientation::LandscapeLeft => "landscapeLeft".to_string(),
        Orientation::LandscapeRight => "landscapeRight".to_string(),
        Orientation::FaceUp => "faceUp".to_string(),
        Orientation::FaceDown => "faceDown".to_string(),
        Orientation::Unknown(other) => other.clone(),
    }
}

impl From<OrientationState> for DeviceOrientationState {
    fn from(state: OrientationState) -> Self {
        Self {
            orientation: orientation_to_str(&state.orientation),
            non_flat_orientation: orientation_to_str(&state.non_flat_orientation),
            locked: state.locked,
        }
    }
}

/// Validate and narrow a `[0.0, 1.0]` floating-point knob (e.g., liquid-glass opacity or color
/// filter intensity) to `f32` to satisfy Swift CoreDevice's strict `Float` wire decoder.
pub fn sanitize_coredevice_unit_float(value: f64, field: &str) -> ProtocolResult<f32> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(ProtocolError::InvalidArgument(format!(
            "{field} must be a finite number in [0.0, 1.0], got {value}"
        )));
    }
    Ok(value as f32)
}

/// Read all supported readable configuration knobs in a best-effort snapshot.
pub async fn read_device_configuration<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
) -> DeviceConfigurationSnapshot {
    DeviceConfigurationSnapshot {
        appearance: client.get_user_interface_style().await.ok().map(Into::into),
        reduce_motion: client.get_reduce_motion().await.ok(),
        reduce_transparency: client.get_reduce_transparency().await.ok(),
        show_borders: client.get_show_borders().await.ok(),
        text_size: client.get_device_text_size().await.ok(),
        color_filter: client.get_color_filter().await.ok().map(Into::into),
    }
}

/// Set Reduce Motion (`com.apple.coredevice.action.setreducemotion`).
pub async fn set_device_reduce_motion<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    enabled: bool,
) -> ProtocolResult<()> {
    client
        .set_reduce_motion(enabled)
        .await
        .map_err(ProtocolError::Idevice)
}

/// Set system appearance (`light` or `dark`).
pub async fn set_device_appearance<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    appearance: DeviceAppearance,
) -> ProtocolResult<()> {
    client
        .set_user_interface_style(appearance.into())
        .await
        .map_err(ProtocolError::Idevice)
}

/// Set Dynamic Type text size (e.g. `"medium"`, `"large"`, `"extraLarge"`).
pub async fn set_device_text_size<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    size: &str,
) -> ProtocolResult<()> {
    let trimmed = size.trim();
    if trimmed.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "text_size must not be empty".to_string(),
        ));
    }
    client
        .set_device_text_size(trimmed)
        .await
        .map_err(ProtocolError::Idevice)
}

/// Set Reduce Transparency.
pub async fn set_device_reduce_transparency<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    enabled: bool,
) -> ProtocolResult<()> {
    client
        .set_reduce_transparency(enabled)
        .await
        .map_err(ProtocolError::Idevice)
}

/// Set Increase Contrast.
pub async fn set_device_increase_contrast<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    enabled: bool,
) -> ProtocolResult<()> {
    client
        .set_increase_contrast(enabled)
        .await
        .map_err(ProtocolError::Idevice)
}

/// Toggle the layout-debug borders overlay.
pub async fn set_device_show_borders<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    enabled: bool,
) -> ProtocolResult<()> {
    client
        .set_show_borders(enabled)
        .await
        .map_err(ProtocolError::Idevice)
}

/// Set Liquid Glass opacity (`0.0..=1.0`).
pub async fn set_device_liquid_glass_opacity<R: ReadWrite>(
    client: &mut ConfigurationServiceClient<R>,
    opacity: f64,
) -> ProtocolResult<()> {
    let f32_val = sanitize_coredevice_unit_float(opacity, "opacity")?;
    client
        .set_liquid_glass_opacity(f32_val)
        .await
        .map_err(ProtocolError::Idevice)
}

/// Rotate the device 90 degrees left (CCW) or right (CW) via `OrientationServiceClient`.
pub async fn rotate_device_orientation<R: ReadWrite>(
    client: &mut OrientationServiceClient<R>,
    direction: DeviceRotationDirection,
) -> ProtocolResult<DeviceOrientationState> {
    let state = client.rotate(direction.into()).await?;
    Ok(state.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_unit_floats_and_rejects_out_of_range() {
        assert!((sanitize_coredevice_unit_float(0.55, "opacity").unwrap() - 0.55f32).abs() < 1e-6);
        assert_eq!(sanitize_coredevice_unit_float(0.0, "opacity").unwrap(), 0.0);
        assert_eq!(sanitize_coredevice_unit_float(1.0, "opacity").unwrap(), 1.0);
        assert!(sanitize_coredevice_unit_float(-0.01, "opacity").is_err());
        assert!(sanitize_coredevice_unit_float(1.01, "opacity").is_err());
        assert!(sanitize_coredevice_unit_float(f64::NAN, "opacity").is_err());
        assert!(sanitize_coredevice_unit_float(f64::INFINITY, "opacity").is_err());
    }

    #[test]
    fn converts_orientation_state_cleanly() {
        let converted: DeviceOrientationState = OrientationState {
            orientation: Orientation::LandscapeLeft,
            non_flat_orientation: Orientation::LandscapeLeft,
            locked: true,
        }
        .into();
        assert_eq!(converted.orientation, "landscapeLeft");
        assert_eq!(converted.non_flat_orientation, "landscapeLeft");
        assert!(converted.locked);
    }
}
