//! Zero-dependency DVT service wrappers (`ConditionInducer`, `Graphics`, `EnergyMonitor`,
//! `Sysmontap`) built directly on vendored `idevice 0.1.68` DVT clients.

use std::time::Duration;

use idevice::ReadWrite;
use idevice::services::dvt::condition_inducer::{ConditionInducerClient, ConditionInducerGroup};
use idevice::services::dvt::energy_monitor::{EnergyMonitorClient, EnergySample};
use idevice::services::dvt::graphics::{GraphicsClient, GraphicsSample};
use idevice::services::dvt::remote_server::RemoteServerClient;
use idevice::services::dvt::sysmontap::{SysmontapClient, SysmontapConfig, SysmontapSample};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ProtocolError, ProtocolResult};
use crate::types::plist_to_json;

/// A single profile inside a DVT `ConditionInducer` group (e.g., Network Link Conditioner 3G).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConditionInducerProfileInfo {
    pub identifier: String,
    pub description: String,
}

/// A category of DVT `ConditionInducer` profiles available on the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConditionInducerGroupInfo {
    pub identifier: String,
    pub profiles: Vec<ConditionInducerProfileInfo>,
}

impl From<ConditionInducerGroup> for ConditionInducerGroupInfo {
    fn from(group: ConditionInducerGroup) -> Self {
        Self {
            identifier: group.identifier,
            profiles: group
                .profiles
                .into_iter()
                .map(|p| ConditionInducerProfileInfo {
                    identifier: p.identifier,
                    description: p.description,
                })
                .collect(),
        }
    }
}

/// Core Animation & GPU memory sample from DVT `graphics.opengl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraphicsMetrics {
    pub timestamp_us: u64,
    pub fps: f64,
    pub alloc_system_memory_bytes: u64,
    pub in_use_system_memory_bytes: u64,
    pub in_use_system_memory_driver_bytes: u64,
    pub gpu_bundle_name: String,
    pub recovery_count: u64,
}

impl From<GraphicsSample> for GraphicsMetrics {
    fn from(sample: GraphicsSample) -> Self {
        Self {
            timestamp_us: sample.timestamp,
            fps: sample.fps,
            alloc_system_memory_bytes: sample.alloc_system_memory,
            in_use_system_memory_bytes: sample.in_use_system_memory,
            in_use_system_memory_driver_bytes: sample.in_use_system_memory_driver,
            gpu_bundle_name: sample.gpu_bundle_name,
            recovery_count: sample.recovery_count,
        }
    }
}

/// Per-PID energy telemetry from DVT `EnergyMonitor`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnergyMetrics {
    pub pid: u32,
    pub timestamp: i64,
    pub total_energy: f64,
    pub cpu_energy: f64,
    pub gpu_energy: f64,
    pub networking_energy: f64,
    pub display_energy: f64,
    pub location_energy: f64,
    pub appstate_energy: f64,
}

impl From<EnergySample> for EnergyMetrics {
    fn from(sample: EnergySample) -> Self {
        Self {
            pid: sample.pid,
            timestamp: sample.timestamp,
            total_energy: sample.total_energy,
            cpu_energy: sample.cpu_energy,
            gpu_energy: sample.gpu_energy,
            networking_energy: sample.networking_energy,
            display_energy: sample.display_energy,
            location_energy: sample.location_energy,
            appstate_energy: sample.appstate_energy,
        }
    }
}

/// System/process monitoring snapshot from DVT `sysmontap`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SysmonMetrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processes: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_cpu_usage: Option<Value>,
}

impl From<SysmontapSample> for SysmonMetrics {
    fn from(sample: SysmontapSample) -> Self {
        Self {
            processes: sample
                .processes
                .map(|d| plist_to_json(&plist::Value::Dictionary(d))),
            system: sample
                .system
                .map(|arr| arr.iter().map(plist_to_json).collect()),
            system_cpu_usage: sample
                .system_cpu_usage
                .map(|d| plist_to_json(&plist::Value::Dictionary(d))),
        }
    }
}

/// List all available DVT `ConditionInducer` groups and profiles on the device.
pub async fn list_condition_inducers<R: ReadWrite>(
    remote: &mut RemoteServerClient<R>,
) -> ProtocolResult<Vec<ConditionInducerGroupInfo>> {
    let mut client = ConditionInducerClient::new(remote).await?;
    let groups = client.available_conditions().await?;
    Ok(groups.into_iter().map(Into::into).collect())
}

/// Enable a specific DVT `ConditionInducer` profile (e.g. network throttling or thermal state).
pub async fn enable_condition_inducer<R: ReadWrite>(
    remote: &mut RemoteServerClient<R>,
    condition_identifier: &str,
    profile_identifier: &str,
) -> ProtocolResult<()> {
    let cond = condition_identifier.trim();
    let prof = profile_identifier.trim();
    if cond.is_empty() || prof.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "condition_identifier and profile_identifier must be non-empty".to_string(),
        ));
    }
    let mut client = ConditionInducerClient::new(remote).await?;
    client.enable_condition(cond, prof).await?;
    Ok(())
}

/// Clear/disable any currently active DVT `ConditionInducer` profile.
pub async fn disable_condition_inducer<R: ReadWrite>(
    remote: &mut RemoteServerClient<R>,
) -> ProtocolResult<()> {
    let mut client = ConditionInducerClient::new(remote).await?;
    client.disable_condition().await?;
    Ok(())
}

/// Collect a single Core Animation FPS & GPU memory sample via DVT `GraphicsClient`.
pub async fn sample_graphics_metrics<R: ReadWrite>(
    remote: &mut RemoteServerClient<R>,
    interval_secs: f64,
    timeout: Duration,
) -> ProtocolResult<GraphicsMetrics> {
    let clamped_interval = if interval_secs.is_finite() {
        interval_secs.clamp(0.05, 5.0)
    } else {
        0.5
    };
    let mut client = GraphicsClient::new(remote).await?;
    client.start_sampling(clamped_interval).await?;
    let sample_res = tokio::time::timeout(timeout, client.sample()).await;
    let _ = client.stop_sampling().await;
    let sample = sample_res.map_err(|_| {
        ProtocolError::Timeout(format!(
            "DVT graphics sample timed out after {:.1}s",
            timeout.as_secs_f64()
        ))
    })??;
    Ok(sample.into())
}

/// Collect a single DVT `EnergyMonitor` sample for the requested PIDs.
pub async fn sample_energy_metrics<R: ReadWrite>(
    remote: &mut RemoteServerClient<R>,
    pids: &[u32],
    sample_delay: Duration,
) -> ProtocolResult<Vec<EnergyMetrics>> {
    if pids.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "at least one PID is required for EnergyMonitor sampling".to_string(),
        ));
    }
    let mut client = EnergyMonitorClient::new(remote).await?;
    client.start_sampling(pids).await?;
    if !sample_delay.is_zero() {
        tokio::time::sleep(sample_delay.min(Duration::from_secs(5))).await;
    }
    let raw_res = client.sample_attributes(pids).await;
    let _ = client.stop_sampling(pids).await;
    let raw = raw_res?;
    let parsed = EnergySample::from_bytes(&raw)?;
    Ok(parsed.into_iter().map(Into::into).collect())
}

/// Collect a single DVT `Sysmontap` sample with configurable polling interval and attribute lists.
pub async fn sample_sysmon_metrics<R: ReadWrite>(
    remote: &mut RemoteServerClient<R>,
    interval_ms: u32,
    process_attributes: Vec<String>,
    system_attributes: Vec<String>,
    timeout: Duration,
) -> ProtocolResult<SysmonMetrics> {
    let mut client = SysmontapClient::new(remote).await?;
    let cfg = SysmontapConfig {
        interval_ms: interval_ms.clamp(100, 10_000),
        process_attributes,
        system_attributes,
    };
    client.set_config(&cfg).await?;
    client.start().await?;
    let sample_res = tokio::time::timeout(timeout, client.next_sample()).await;
    let _ = client.stop().await;
    let sample = sample_res.map_err(|_| {
        ProtocolError::Timeout(format!(
            "DVT sysmontap sample timed out after {:.1}s",
            timeout.as_secs_f64()
        ))
    })??;
    Ok(sample.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_graphics_and_condition_inducer_types_to_json() {
        let gm: GraphicsMetrics = GraphicsSample {
            timestamp: 123_456,
            fps: 60.0,
            alloc_system_memory: 1_048_576,
            in_use_system_memory: 524_288,
            in_use_system_memory_driver: 65_536,
            gpu_bundle_name: "Built-In".to_string(),
            recovery_count: 0,
        }
        .into();
        let val = serde_json::to_value(&gm).unwrap();
        assert_eq!(val["fps"], 60.0);
        assert_eq!(val["gpuBundleName"], "Built-In");

        let group: ConditionInducerGroupInfo = ConditionInducerGroup {
            identifier: "SlowNetworkCondition".to_string(),
            profiles: vec![
                idevice::services::dvt::condition_inducer::ConditionProfile {
                    identifier: "SlowNetwork3G".to_string(),
                    description: "3G".to_string(),
                },
            ],
        }
        .into();
        assert_eq!(group.profiles.len(), 1);
        assert_eq!(group.profiles[0].identifier, "SlowNetwork3G");
    }
}
