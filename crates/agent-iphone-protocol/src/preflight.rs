//! 4-stage iOS preflight & DDI-aware doctor diagnostics (`PUB-UX-01`).
//!
//! Treats mounted Developer Disk Image (DDI) build as a first-class capability axis rather
//! than blaming pairing for missing RSD services:
//! - Stage 1: Pairing / trust & transport reachability
//! - Stage 2: Developer Mode enabled (iOS 16+)
//! - Stage 3: DDI mount mechanism (`LegacyDeveloperDiskImage` for iOS < 17.0,
//!   `PersonalizedDmg` for iOS 17.0–26.3, `Cryptex` / Cryptex1 for iOS 26.4+), build
//!   compatibility (`DDI_TOO_OLD`), 60s silent `cryptexd` timeout, and pre/post remount
//!   race detection
//! - Stage 4: Live RSD service map verification and honest capability derivation.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::ProtocolResult;

/// Bounded timeout for silent `cryptexd` DDI installation on iOS 27+.
pub const DEFAULT_CRYPTEX_INSTALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Canonical CoreDevice / RemoteAX RSD service identifiers checked during Stage 4.
pub const RSD_SVC_PASTEBOARD: &str = "com.apple.coredevice.pasteboardservice";
pub const RSD_SVC_UNIVERSAL_HID: &str = "com.apple.coredevice.hid.universalhidservice";
pub const RSD_SVC_DISPLAY: &str = "com.apple.coredevice.displayservice";
pub const RSD_SVC_REMOTE_AX: &str = "com.apple.accessibility.axAuditDaemon.remoteAXService";
pub const RSD_SVC_APP_SERVICE: &str = "com.apple.coredevice.appservice";

/// Feature identifiers corresponding to the canonical CoreDevice RSD services.
pub const RSD_FEAT_PASTEBOARD: &str = "com.apple.coredevice.feature.pasteboard";
pub const RSD_FEAT_UNIVERSAL_HID: &str = "com.apple.coredevice.feature.remote.universalhidservice";
pub const RSD_FEAT_START_MEDIA_STREAM: &str = "com.apple.coredevice.feature.startmediastream";
pub const RSD_FEAT_LAUNCH_APP: &str = "com.apple.coredevice.feature.launchapplication";

/// First-party descriptor for an advertised Remote Service Discovery (RSD) entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RsdServiceEntry {
    pub service_name: String,
    pub port: u16,
    pub uses_remote_xpc: bool,
    #[serde(default)]
    pub features: Vec<String>,
}

/// Semantic iOS version (`major.minor.patch`) parsed from `ProductVersion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IosOsVersion {
    pub major: u16,
    pub minor: u16,
    pub patch: u16,
}

impl IosOsVersion {
    pub const fn new(major: u16, minor: u16, patch: u16) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let cleaned = raw
            .trim()
            .trim_start_matches("iOS")
            .trim_start_matches("iPadOS")
            .trim();
        let token = cleaned.split_whitespace().next()?;
        let mut parts = token.split('.');
        let major = parts.next()?.parse::<u16>().ok()?;
        let minor = parts
            .next()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let patch = parts
            .next()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        Some(Self {
            major,
            minor,
            patch,
        })
    }

    /// Expected Apple DDI mount mechanism: `< 17.0` Legacy, `17.0..=26.3` PersonalizedDMG,
    /// `>= 26.4` Cryptex (Cryptex1).
    pub const fn expected_ddi_mount_mechanism(self) -> DdiMountMechanism {
        if self.major > 26 || (self.major == 26 && self.minor >= 4) {
            DdiMountMechanism::Cryptex
        } else if self.major >= 17 {
            DdiMountMechanism::PersonalizedDmg
        } else {
            DdiMountMechanism::LegacyDeveloperDiskImage
        }
    }
}

/// DDI mounting protocol selected by iOS major version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DdiMountMechanism {
    LegacyDeveloperDiskImage,
    PersonalizedDmg,
    Cryptex,
}

impl DdiMountMechanism {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LegacyDeveloperDiskImage => "legacy_developer_disk_image",
            Self::PersonalizedDmg => "personalized_dmg",
            Self::Cryptex => "cryptex",
        }
    }
}

/// Parsed DDI build metadata (`"27B52"`, `"26A340"`, `"17.4"`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DdiBuildInfo {
    pub raw: String,
    pub train_major: Option<u16>,
    pub train_letter: Option<char>,
    pub train_number: Option<u32>,
}

impl DdiBuildInfo {
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        let digits_prefix: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
        let train_major = digits_prefix.parse::<u16>().ok();
        let rest = &trimmed[digits_prefix.len()..];
        let mut rest_chars = rest.chars();
        let (train_letter, train_number) = match rest_chars.next() {
            Some(ch) if ch.is_ascii_alphabetic() => {
                let num_str: String = rest_chars.take_while(|c| c.is_ascii_digit()).collect();
                (Some(ch.to_ascii_uppercase()), num_str.parse::<u32>().ok())
            }
            _ => (None, None),
        };
        Self {
            raw: trimmed.to_owned(),
            train_major,
            train_letter,
            train_number,
        }
    }

    pub fn is_older_than_os(&self, device_os: IosOsVersion) -> bool {
        let Some(ddi_major) = self.train_major else {
            return false;
        };
        if device_os.major >= 26 {
            ddi_major < device_os.major
        } else if device_os.major >= 17 {
            let expected_train = device_os.major.saturating_add(4);
            if self.train_letter.is_some() {
                ddi_major < expected_train
            } else {
                ddi_major < device_os.major
            }
        } else {
            ddi_major < device_os.major
        }
    }
}

/// Ordered 4 stages of physical iOS preflight verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreflightStage {
    PairingAndTrust,
    DeveloperMode,
    DdiMountAndBuild,
    RsdServiceInventory,
}

/// Machine-readable diagnostic classification for preflight & DDI failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PreflightCode {
    Ok,
    DeviceUnreachable,
    PairingRequired,
    DeveloperModeDisabled,
    DdiNotMounted,
    DdiTooOld,
    DdiDaemonNotRunning,
    OsServiceUnavailable,
    DdiRemountRaceDetected,
    DdiCryptexInstallTimeout,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StageResult {
    pub stage: PreflightStage,
    pub passed: bool,
    pub code: PreflightCode,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actionable_hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceDiagnostic {
    pub required_service: String,
    pub present: bool,
    pub expected_daemon: String,
    pub service_available_since_ddi: String,
    pub code: PreflightCode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actionable_hint: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DerivedIosCapabilities {
    pub supports_ax_tree: bool,
    pub supports_hevc_stream: bool,
    pub supports_hid_input: bool,
    pub supports_pasteboard: bool,
    pub supports_app_service: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreflightSnapshot {
    pub device_id: String,
    pub reachable: bool,
    pub paired_and_trusted: bool,
    pub os_version: Option<String>,
    pub developer_mode_enabled: Option<bool>,
    pub ddi_mounted: bool,
    pub mounted_ddi_build_before: Option<String>,
    pub mounted_ddi_build_after: Option<String>,
    pub remount_owner: Option<String>,
    pub cryptex_install_timed_out: bool,
    pub rsd_services: BTreeMap<String, RsdServiceEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreflightReport {
    pub device_id: String,
    pub ready: bool,
    pub primary_code: PreflightCode,
    pub expected_mount_mechanism: Option<DdiMountMechanism>,
    pub mounted_ddi_build: Option<String>,
    pub remount_race_detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remount_owner: Option<String>,
    pub rsd_service_count: usize,
    pub stages: Vec<StageResult>,
    pub service_diagnostics: Vec<ServiceDiagnostic>,
    pub capabilities: DerivedIosCapabilities,
}

impl PreflightReport {
    /// True when preflight failed specifically because the Developer Disk Image is missing
    /// or older than the device's iOS build.
    pub const fn needs_ddi_install(&self) -> bool {
        matches!(
            self.primary_code,
            PreflightCode::DdiNotMounted | PreflightCode::DdiTooOld
        )
    }

    /// Build a [`crate::ddi::DdiInstallPlan`] when preflight indicates a DDI install/update is required.
    pub fn recommended_ddi_plan(
        &self,
        ios_version: &str,
        catalog: &[crate::ddi::CryptexDdiManifest],
    ) -> Option<crate::ddi::DdiInstallPlan> {
        if !self.needs_ddi_install() {
            return None;
        }
        let parsed = IosOsVersion::parse(ios_version)?;
        let mechanism = self
            .expected_mount_mechanism
            .unwrap_or_else(|| parsed.expected_ddi_mount_mechanism());
        let manifest = crate::ddi::select_ddi_for_ios_version(catalog, parsed).cloned();
        Some(crate::ddi::DdiInstallPlan {
            ios_version: ios_version.to_owned(),
            mechanism,
            cache_dir: crate::ddi::default_ddi_cache_dir(),
            timeout_secs: DEFAULT_CRYPTEX_INSTALL_TIMEOUT.as_secs(),
            manifest,
        })
    }
}

struct RequiredServiceSpec {
    service_name: &'static str,
    feature_id: Option<&'static str>,
    daemon_name: &'static str,
    min_os_major: u16,
    available_since_ddi: &'static str,
}

const REQUIRED_SERVICES: &[RequiredServiceSpec] = &[
    RequiredServiceSpec {
        service_name: RSD_SVC_REMOTE_AX,
        feature_id: None,
        daemon_name: "axauditd",
        min_os_major: 17,
        available_since_ddi: "iOS 17.0 / Xcode 15 DDI",
    },
    RequiredServiceSpec {
        service_name: RSD_SVC_DISPLAY,
        feature_id: Some(RSD_FEAT_START_MEDIA_STREAM),
        daemon_name: "dtscreencaptured",
        min_os_major: 17,
        available_since_ddi: "iOS 17.0 (iOS 27 requires Xcode 27 / 27* DDI)",
    },
    RequiredServiceSpec {
        service_name: RSD_SVC_UNIVERSAL_HID,
        feature_id: Some(RSD_FEAT_UNIVERSAL_HID),
        daemon_name: "dtuhidd",
        min_os_major: 17,
        available_since_ddi: "iOS 17.0 (iOS 27 requires Xcode 27 / 27* DDI)",
    },
    RequiredServiceSpec {
        service_name: RSD_SVC_PASTEBOARD,
        feature_id: Some(RSD_FEAT_PASTEBOARD),
        daemon_name: "coredevice-pasteboard",
        min_os_major: 17,
        available_since_ddi: "iOS 17.0 / Xcode 15 DDI",
    },
    RequiredServiceSpec {
        service_name: RSD_SVC_APP_SERVICE,
        feature_id: Some(RSD_FEAT_LAUNCH_APP),
        daemon_name: "coredevice-appservice",
        min_os_major: 17,
        available_since_ddi: "iOS 17.0 / Xcode 15 DDI",
    },
];

fn record_primary(primary: &mut PreflightCode, code: PreflightCode) {
    if *primary == PreflightCode::Ok && code != PreflightCode::Ok {
        *primary = code;
    }
}

fn has_rsd_service(
    services: &BTreeMap<String, RsdServiceEntry>,
    spec: &RequiredServiceSpec,
) -> bool {
    if services.contains_key(spec.service_name) {
        return true;
    }
    if let Some(feat) = spec.feature_id {
        return services
            .values()
            .any(|entry| entry.features.iter().any(|f| f == feat));
    }
    false
}

/// Evaluates all 4 preflight stages deterministically from a [`PreflightSnapshot`].
pub fn evaluate_preflight(snap: &PreflightSnapshot) -> PreflightReport {
    let parsed_os = snap.os_version.as_deref().and_then(IosOsVersion::parse);
    let expected_mount_mechanism = parsed_os.map(IosOsVersion::expected_ddi_mount_mechanism);

    let mounted_ddi_build = snap
        .mounted_ddi_build_after
        .clone()
        .or_else(|| snap.mounted_ddi_build_before.clone());

    let remount_race_detected = match (
        snap.mounted_ddi_build_before.as_deref(),
        snap.mounted_ddi_build_after.as_deref(),
    ) {
        (Some(before), Some(after)) => {
            !before.trim().is_empty()
                && !after.trim().is_empty()
                && !before.trim().eq_ignore_ascii_case(after.trim())
        }
        _ => false,
    };

    let mut stages = Vec::with_capacity(4);
    let mut primary_code = PreflightCode::Ok;

    // Stage 1: Pairing / trust & reachability.
    if !snap.reachable {
        record_primary(&mut primary_code, PreflightCode::DeviceUnreachable);
        stages.push(StageResult {
            stage: PreflightStage::PairingAndTrust,
            passed: false,
            code: PreflightCode::DeviceUnreachable,
            summary: "device is not reachable over USB or Direct Wi-Fi".to_owned(),
            actionable_hint: Some(
                "verify USB cable or Wi-Fi subnet reachability and re-run discovery".to_owned(),
            ),
        });
    } else if !snap.paired_and_trusted {
        record_primary(&mut primary_code, PreflightCode::PairingRequired);
        stages.push(StageResult {
            stage: PreflightStage::PairingAndTrust,
            passed: false,
            code: PreflightCode::PairingRequired,
            summary: "device is reachable but not paired/trusted with this host".to_owned(),
            actionable_hint: Some(
                "unlock the iPhone, tap 'Trust This Computer', and pair over USB first".to_owned(),
            ),
        });
    } else {
        stages.push(StageResult {
            stage: PreflightStage::PairingAndTrust,
            passed: true,
            code: PreflightCode::Ok,
            summary: "device is reachable, paired, and trusted".to_owned(),
            actionable_hint: None,
        });
    }

    // Stage 2: Developer Mode.
    let dev_mode_ok = match snap.developer_mode_enabled {
        Some(true) => {
            stages.push(StageResult {
                stage: PreflightStage::DeveloperMode,
                passed: true,
                code: PreflightCode::Ok,
                summary: "Developer Mode is enabled".to_owned(),
                actionable_hint: None,
            });
            true
        }
        Some(false) => {
            record_primary(&mut primary_code, PreflightCode::DeveloperModeDisabled);
            stages.push(StageResult {
                stage: PreflightStage::DeveloperMode,
                passed: false,
                code: PreflightCode::DeveloperModeDisabled,
                summary: "Developer Mode is disabled on the device".to_owned(),
                actionable_hint: Some(
                    "enable Settings -> Privacy & Security -> Developer Mode and reboot the iPhone"
                        .to_owned(),
                ),
            });
            false
        }
        None => {
            let passed = snap.reachable && snap.paired_and_trusted;
            stages.push(StageResult {
                stage: PreflightStage::DeveloperMode,
                passed,
                code: if passed {
                    PreflightCode::Ok
                } else {
                    primary_code
                },
                summary: if passed {
                    "Developer Mode flag not reported by OS; continuing to DDI check".to_owned()
                } else {
                    "skipped Developer Mode check until pairing/reachability succeeds".to_owned()
                },
                actionable_hint: None,
            });
            passed
        }
    };

    // Stage 3: DDI mount, build compatibility, cryptex timeout, & external remount race.
    let parsed_ddi = mounted_ddi_build.as_deref().map(DdiBuildInfo::parse);
    let ddi_too_old = match (parsed_ddi.as_ref(), parsed_os) {
        (Some(ddi), Some(os)) => ddi.is_older_than_os(os),
        _ => false,
    };

    if snap.cryptex_install_timed_out {
        record_primary(&mut primary_code, PreflightCode::DdiCryptexInstallTimeout);
        stages.push(StageResult {
            stage: PreflightStage::DdiMountAndBuild,
            passed: false,
            code: PreflightCode::DdiCryptexInstallTimeout,
            summary: format!(
                "cryptexd DDI install timed out after {}s",
                DEFAULT_CRYPTEX_INSTALL_TIMEOUT.as_secs()
            ),
            actionable_hint: Some(
                "inspect device syslog for cryptexd errors, ensure device is unlocked, and retry DDI mount"
                    .to_owned(),
            ),
        });
    } else if remount_race_detected {
        record_primary(&mut primary_code, PreflightCode::DdiRemountRaceDetected);
        let owner = snap
            .remount_owner
            .as_deref()
            .unwrap_or("another host tool (e.g. Xcode)");
        stages.push(StageResult {
            stage: PreflightStage::DdiMountAndBuild,
            passed: false,
            code: PreflightCode::DdiRemountRaceDetected,
            summary: format!(
                "mounted DDI build changed mid-verification ({:?} -> {:?}) due to {owner}",
                snap.mounted_ddi_build_before, snap.mounted_ddi_build_after
            ),
            actionable_hint: Some(format!(
                "pause {owner} auto-mount and remount the matching DDI image for {:?}",
                snap.os_version
            )),
        });
    } else if !snap.ddi_mounted {
        record_primary(&mut primary_code, PreflightCode::DdiNotMounted);
        stages.push(StageResult {
            stage: PreflightStage::DdiMountAndBuild,
            passed: false,
            code: PreflightCode::DdiNotMounted,
            summary: format!(
                "Developer Disk Image is not mounted (expected {})",
                expected_mount_mechanism
                    .map(DdiMountMechanism::as_str)
                    .unwrap_or("unknown")
            ),
            actionable_hint: Some(match expected_mount_mechanism {
                Some(DdiMountMechanism::Cryptex) => {
                    "mount the iOS 26.4+ cryptex (Cryptex1) Developer Disk Image matching this OS build"
                        .to_owned()
                }
                Some(DdiMountMechanism::PersonalizedDmg) => {
                    "mount the iOS 17.0–26.3 PersonalizedDMG Developer Disk Image (do not use cryptexd on iOS <= 26.3)"
                        .to_owned()
                }
                _ => "mount the Developer Disk Image matching this device OS version".to_owned(),
            }),
        });
    } else if ddi_too_old {
        record_primary(&mut primary_code, PreflightCode::DdiTooOld);
        stages.push(StageResult {
            stage: PreflightStage::DdiMountAndBuild,
            passed: false,
            code: PreflightCode::DdiTooOld,
            summary: format!(
                "mounted DDI build '{}' is too old for iOS '{}' (stale DDI omits newer CoreDevice daemons)",
                mounted_ddi_build.as_deref().unwrap_or("<unknown>"),
                snap.os_version.as_deref().unwrap_or("<unknown>")
            ),
            actionable_hint: Some(
                "unmount the stale DDI (pause older Xcode auto-mount if running) and mount the matching Xcode DDI build"
                    .to_owned(),
            ),
        });
    } else {
        stages.push(StageResult {
            stage: PreflightStage::DdiMountAndBuild,
            passed: true,
            code: PreflightCode::Ok,
            summary: format!(
                "DDI mounted (build={}, mechanism={})",
                mounted_ddi_build.as_deref().unwrap_or("unspecified"),
                expected_mount_mechanism
                    .map(DdiMountMechanism::as_str)
                    .unwrap_or("unknown")
            ),
            actionable_hint: None,
        });
    }

    // Stage 4: Live RSD service inventory & honest derived capabilities.
    let mut service_diagnostics = Vec::with_capacity(REQUIRED_SERVICES.len());
    let mut present_set = BTreeSet::new();
    let mut missing_codes = Vec::new();

    for spec in REQUIRED_SERVICES {
        let present = has_rsd_service(&snap.rsd_services, spec);
        if present {
            present_set.insert(spec.service_name);
            service_diagnostics.push(ServiceDiagnostic {
                required_service: spec.service_name.to_owned(),
                present: true,
                expected_daemon: spec.daemon_name.to_owned(),
                service_available_since_ddi: spec.available_since_ddi.to_owned(),
                code: PreflightCode::Ok,
                actionable_hint: None,
            });
            continue;
        }

        let (code, hint) = if parsed_os.is_some_and(|os| os.major < spec.min_os_major) {
            (
                PreflightCode::OsServiceUnavailable,
                format!(
                    "'{}' requires iOS {}.0+ (device is {:?})",
                    spec.service_name, spec.min_os_major, snap.os_version
                ),
            )
        } else if !snap.ddi_mounted {
            (
                PreflightCode::DdiNotMounted,
                format!(
                    "mount the matching DDI so '{}' starts '{}'",
                    spec.daemon_name, spec.service_name
                ),
            )
        } else if ddi_too_old {
            (
                PreflightCode::DdiTooOld,
                format!(
                    "upgrade mounted DDI '{}' to {} so '{}' is advertised (this is a stale DDI, not a pairing error)",
                    mounted_ddi_build.as_deref().unwrap_or("<unknown>"),
                    spec.available_since_ddi,
                    spec.service_name
                ),
            )
        } else {
            (
                PreflightCode::DdiDaemonNotRunning,
                format!(
                    "DDI is mounted but launch daemon '{}' is not advertising '{}' in RSD; remount DDI or reconnect tunnel",
                    spec.daemon_name, spec.service_name
                ),
            )
        };
        missing_codes.push(code);
        service_diagnostics.push(ServiceDiagnostic {
            required_service: spec.service_name.to_owned(),
            present: false,
            expected_daemon: spec.daemon_name.to_owned(),
            service_available_since_ddi: spec.available_since_ddi.to_owned(),
            code,
            actionable_hint: Some(hint),
        });
    }

    let all_services_present = missing_codes.is_empty();
    let stage4_code = missing_codes.first().copied().unwrap_or(PreflightCode::Ok);
    if !all_services_present {
        record_primary(&mut primary_code, stage4_code);
    }
    stages.push(StageResult {
        stage: PreflightStage::RsdServiceInventory,
        passed: all_services_present,
        code: stage4_code,
        summary: if all_services_present {
            format!(
                "all {} required CoreDevice/AX services verified in live RSD map ({} total advertised)",
                REQUIRED_SERVICES.len(),
                snap.rsd_services.len()
            )
        } else {
            format!(
                "{} of {} required services missing from live RSD map ({} total advertised)",
                missing_codes.len(),
                REQUIRED_SERVICES.len(),
                snap.rsd_services.len()
            )
        },
        actionable_hint: service_diagnostics
            .iter()
            .find(|d| !d.present)
            .and_then(|d| d.actionable_hint.clone()),
    });

    let capabilities = DerivedIosCapabilities {
        supports_ax_tree: present_set.contains(RSD_SVC_REMOTE_AX),
        supports_hevc_stream: present_set.contains(RSD_SVC_DISPLAY),
        supports_hid_input: present_set.contains(RSD_SVC_UNIVERSAL_HID),
        supports_pasteboard: present_set.contains(RSD_SVC_PASTEBOARD),
        supports_app_service: present_set.contains(RSD_SVC_APP_SERVICE),
    };

    let ready = snap.reachable
        && snap.paired_and_trusted
        && dev_mode_ok
        && snap.ddi_mounted
        && !ddi_too_old
        && !remount_race_detected
        && !snap.cryptex_install_timed_out
        && all_services_present;

    PreflightReport {
        device_id: snap.device_id.clone(),
        ready,
        primary_code,
        expected_mount_mechanism,
        mounted_ddi_build,
        remount_race_detected,
        remount_owner: snap.remount_owner.clone(),
        rsd_service_count: snap.rsd_services.len(),
        stages,
        service_diagnostics,
        capabilities,
    }
}

#[async_trait]
pub trait PreflightProbe: Send + Sync + std::fmt::Debug {
    async fn probe_device_basics(&self, device_id: &str) -> ProtocolResult<DeviceBasicsProbe>;
    async fn read_mounted_ddi_build(&self, device_id: &str) -> ProtocolResult<Option<String>>;
    async fn read_rsd_service_inventory(
        &self,
        device_id: &str,
    ) -> ProtocolResult<BTreeMap<String, RsdServiceEntry>>;
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceBasicsProbe {
    pub reachable: bool,
    pub paired_and_trusted: bool,
    pub os_version: Option<String>,
    pub developer_mode_enabled: Option<bool>,
    pub remount_owner: Option<String>,
    pub cryptex_install_timed_out: bool,
}

/// Runs the 4-stage preflight check against `probe`, reading `mounted_ddi_build` both before
/// and after live RSD inspection to catch external Xcode remount races.
pub async fn run_ios_preflight(
    probe: &dyn PreflightProbe,
    device_id: &str,
) -> ProtocolResult<PreflightReport> {
    let basics = probe.probe_device_basics(device_id).await?;
    let ddi_before = probe.read_mounted_ddi_build(device_id).await?;
    let rsd_services = probe
        .read_rsd_service_inventory(device_id)
        .await
        .unwrap_or_default();
    let ddi_after = probe.read_mounted_ddi_build(device_id).await?;
    let ddi_mounted = ddi_after.is_some() || ddi_before.is_some();

    let snap = PreflightSnapshot {
        device_id: device_id.to_owned(),
        reachable: basics.reachable,
        paired_and_trusted: basics.paired_and_trusted,
        os_version: basics.os_version,
        developer_mode_enabled: basics.developer_mode_enabled,
        ddi_mounted,
        mounted_ddi_build_before: ddi_before,
        mounted_ddi_build_after: ddi_after,
        remount_owner: basics.remount_owner,
        cryptex_install_timed_out: basics.cryptex_install_timed_out,
        rsd_services,
    };
    Ok(evaluate_preflight(&snap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn full_rsd() -> BTreeMap<String, RsdServiceEntry> {
        [
            (RSD_SVC_REMOTE_AX, 50001, vec![]),
            (
                RSD_SVC_DISPLAY,
                50002,
                vec![RSD_FEAT_START_MEDIA_STREAM.to_owned()],
            ),
            (
                RSD_SVC_UNIVERSAL_HID,
                50003,
                vec![RSD_FEAT_UNIVERSAL_HID.to_owned()],
            ),
            (
                RSD_SVC_PASTEBOARD,
                50004,
                vec![RSD_FEAT_PASTEBOARD.to_owned()],
            ),
            (
                RSD_SVC_APP_SERVICE,
                50005,
                vec![RSD_FEAT_LAUNCH_APP.to_owned()],
            ),
        ]
        .into_iter()
        .map(|(name, port, features)| {
            (
                name.to_owned(),
                RsdServiceEntry {
                    service_name: name.to_owned(),
                    port,
                    uses_remote_xpc: true,
                    features,
                },
            )
        })
        .collect()
    }

    #[test]
    fn os_version_mount_cutoff_matches_ios26_personalized_dmg_and_ios27_cryptex() {
        assert_eq!(
            IosOsVersion::parse("16.7.8")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::LegacyDeveloperDiskImage
        );
        assert_eq!(
            IosOsVersion::parse("17.0")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::PersonalizedDmg
        );
        assert_eq!(
            IosOsVersion::parse("26.1")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::PersonalizedDmg
        );
        assert_eq!(
            IosOsVersion::parse("26.3.9")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::PersonalizedDmg
        );
        assert_eq!(
            IosOsVersion::parse("26.4")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::Cryptex
        );
        assert_eq!(
            IosOsVersion::parse("26.5")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::Cryptex
        );
        assert_eq!(
            IosOsVersion::parse("27.2.1")
                .unwrap()
                .expected_ddi_mount_mechanism(),
            DdiMountMechanism::Cryptex
        );
    }

    #[test]
    fn stale_xcode26_ddi_on_ios27_reports_ddi_too_old_never_pairing() {
        let mut rsd = full_rsd();
        rsd.remove(RSD_SVC_DISPLAY);
        rsd.remove(RSD_SVC_UNIVERSAL_HID);

        let report = evaluate_preflight(&PreflightSnapshot {
            device_id: "ios27-stale".to_owned(),
            reachable: true,
            paired_and_trusted: true,
            os_version: Some("27.2.1".to_owned()),
            developer_mode_enabled: Some(true),
            ddi_mounted: true,
            mounted_ddi_build_before: Some("26A340".to_owned()),
            mounted_ddi_build_after: Some("26A340".to_owned()),
            rsd_services: rsd,
            ..PreflightSnapshot::default()
        });
        assert!(!report.ready);
        assert_eq!(report.primary_code, PreflightCode::DdiTooOld);
        assert!(report.capabilities.supports_ax_tree);
        assert!(!report.capabilities.supports_hevc_stream);
        assert!(!report.capabilities.supports_hid_input);
    }

    #[derive(Debug)]
    struct RaceProbe(Mutex<Vec<Option<String>>>);

    #[async_trait]
    impl PreflightProbe for RaceProbe {
        async fn probe_device_basics(&self, _id: &str) -> ProtocolResult<DeviceBasicsProbe> {
            Ok(DeviceBasicsProbe {
                reachable: true,
                paired_and_trusted: true,
                os_version: Some("27.2.1".to_owned()),
                developer_mode_enabled: Some(true),
                remount_owner: Some("Xcode 26".to_owned()),
                cryptex_install_timed_out: false,
            })
        }

        async fn read_mounted_ddi_build(&self, _id: &str) -> ProtocolResult<Option<String>> {
            let mut q = self.0.lock().unwrap();
            Ok(if q.is_empty() { None } else { q.remove(0) })
        }

        async fn read_rsd_service_inventory(
            &self,
            _id: &str,
        ) -> ProtocolResult<BTreeMap<String, RsdServiceEntry>> {
            Ok(full_rsd())
        }
    }

    #[tokio::test]
    async fn run_ios_preflight_catches_external_remount_race() {
        let probe = RaceProbe(Mutex::new(vec![
            Some("27B52".to_owned()),
            Some("26A340".to_owned()),
        ]));
        let report = run_ios_preflight(&probe, "ios27-race").await.unwrap();
        assert!(!report.ready);
        assert!(report.remount_race_detected);
        assert_eq!(report.primary_code, PreflightCode::DdiRemountRaceDetected);
    }
}
