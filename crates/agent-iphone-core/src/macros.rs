//! Deterministic macro recording, JSON persistence, replay, and LLM divergence handoff.
//!
//! Macros capture a sequence of [`PhoneAction`] steps alongside optional expected
//! screen fingerprints (foreground bundle / expected labels). During replay, if a
//! step fails or the UI diverges from expectations, [`MacroReplayOutcome::Diverged`]
//! returns structured context and the remaining steps for seamless LLM handoff.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;
use crate::service::{ObserveOptions, PhoneAction, PhoneClient};

/// A single recorded macro step with optional postcondition expectations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroStep {
    pub action: PhoneAction,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional delay in milliseconds before executing this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_ms: Option<u64>,
    /// Optional label expected to be visible after this step completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect_label: Option<String>,
    /// Optional foreground bundle expected after this step completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect_bundle_id: Option<String>,
}

/// Persisted deterministic macro recording.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroRecording {
    pub version: u32,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub created_at_ms: u64,
    pub steps: Vec<MacroStep>,
}

impl MacroRecording {
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            version: 1,
            name: name.into(),
            description: description.into(),
            created_at_ms: now_epoch_ms(),
            steps: Vec::new(),
        }
    }

    pub fn save_json(&self, path: &Path) -> CoreResult<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let data = serde_json::to_string_pretty(self)?;
        std::fs::write(path, data)?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> CoreResult<Self> {
        let raw = std::fs::read_to_string(path)?;
        let rec: Self = serde_json::from_str(&raw)?;
        Ok(rec)
    }
}

/// Interactive recorder accumulating [`MacroStep`] items.
#[derive(Debug, Clone)]
pub struct MacroRecorder {
    recording: MacroRecording,
    active: bool,
}

impl MacroRecorder {
    pub fn start(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            recording: MacroRecording::new(name, description),
            active: true,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn record_step(&mut self, step: MacroStep) -> CoreResult<()> {
        if !self.active {
            return Err(CoreError::coded(
                "MACRO_NOT_RECORDING",
                "Cannot record step: macro recorder is stopped.",
            ));
        }
        self.recording.steps.push(step);
        Ok(())
    }

    pub fn record_action(&mut self, action: PhoneAction) -> CoreResult<()> {
        self.record_step(MacroStep {
            action,
            description: None,
            delay_ms: None,
            expect_label: None,
            expect_bundle_id: None,
        })
    }

    pub fn stop(mut self) -> MacroRecording {
        self.active = false;
        self.recording
    }

    pub fn len(&self) -> usize {
        self.recording.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.recording.steps.is_empty()
    }
}

/// Structured divergence report enabling immediate LLM takeover when deterministic
/// macro replay encounters unexpected UI state or an action error.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroDivergence {
    pub step_index: usize,
    pub total_steps: usize,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_bundle_id: Option<String>,
    pub observed_labels: Vec<String>,
    pub handoff_prompt: String,
    pub remaining_steps: Vec<MacroStep>,
}

/// Result of replaying a [`MacroRecording`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MacroReplayOutcome {
    Completed {
        macro_name: String,
        steps_executed: usize,
        results: Vec<Value>,
    },
    Diverged {
        macro_name: String,
        steps_executed: usize,
        results: Vec<Value>,
        divergence: MacroDivergence,
    },
}

impl MacroReplayOutcome {
    pub fn is_completed(&self) -> bool {
        matches!(self, Self::Completed { .. })
    }

    pub fn is_diverged(&self) -> bool {
        matches!(self, Self::Diverged { .. })
    }
}

/// Deterministic macro replayer with automatic postcondition verification and LLM handoff.
pub struct MacroReplayer<'a> {
    client: &'a PhoneClient,
}

impl<'a> MacroReplayer<'a> {
    pub fn new(client: &'a PhoneClient) -> Self {
        Self { client }
    }

    pub async fn replay(&self, recording: &MacroRecording) -> CoreResult<MacroReplayOutcome> {
        let mut results = Vec::with_capacity(recording.steps.len());
        let total = recording.steps.len();

        for (idx, step) in recording.steps.iter().enumerate() {
            if let Some(delay_ms) = step.delay_ms.filter(|&d| d > 0) {
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms.min(30_000))).await;
            }

            match self.client.act(&step.action).await {
                Ok(val) => {
                    results.push(val);
                }
                Err(err) => {
                    let observed_labels = self.capture_labels().await;
                    let remaining = recording.steps[idx..].to_vec();
                    let reason = format!("Step {idx} failed with {}: {}", err.code(), err);
                    let handoff_prompt = format!(
                        "Macro {:?} diverged at step {}/{} ({reason}). Current screen labels: {:?}. Complete the remaining {} step(s).",
                        recording.name,
                        idx + 1,
                        total,
                        observed_labels,
                        remaining.len()
                    );
                    return Ok(MacroReplayOutcome::Diverged {
                        macro_name: recording.name.clone(),
                        steps_executed: idx,
                        results,
                        divergence: MacroDivergence {
                            step_index: idx,
                            total_steps: total,
                            reason,
                            error_code: Some(err.code().to_string()),
                            expected_label: step.expect_label.clone(),
                            expected_bundle_id: step.expect_bundle_id.clone(),
                            observed_labels,
                            handoff_prompt,
                            remaining_steps: remaining,
                        },
                    });
                }
            }

            // Optional postcondition verification
            if step.expect_label.is_some() || step.expect_bundle_id.is_some() {
                let (observed_labels, observed_bundle_id) = self.capture_screen_context().await;

                if let Some(ref expected_bundle) = step.expect_bundle_id {
                    let bundle_matches = observed_bundle_id
                        .as_deref()
                        .is_some_and(|obs| obs.eq_ignore_ascii_case(expected_bundle));
                    if !bundle_matches {
                        let remaining = recording.steps[(idx + 1)..].to_vec();
                        let reason = format!(
                            "Postcondition failed at step {idx}: expected bundle_id {expected_bundle:?}, observed {observed_bundle_id:?}."
                        );
                        let handoff_prompt = format!(
                            "Macro {:?} diverged after step {}/{} ({reason}). Visible labels: {:?}. Recover and finish {} remaining step(s).",
                            recording.name,
                            idx + 1,
                            total,
                            observed_labels,
                            remaining.len()
                        );
                        return Ok(MacroReplayOutcome::Diverged {
                            macro_name: recording.name.clone(),
                            steps_executed: idx + 1,
                            results,
                            divergence: MacroDivergence {
                                step_index: idx,
                                total_steps: total,
                                reason,
                                error_code: Some("MACRO_BUNDLE_MISMATCH".into()),
                                expected_label: step.expect_label.clone(),
                                expected_bundle_id: step.expect_bundle_id.clone(),
                                observed_labels,
                                handoff_prompt,
                                remaining_steps: remaining,
                            },
                        });
                    }
                }

                if let Some(ref expected) = step.expect_label {
                    let needle = expected.to_lowercase();
                    let found = observed_labels
                        .iter()
                        .any(|l| l.to_lowercase().contains(&needle));
                    if !found {
                        let remaining = recording.steps[(idx + 1)..].to_vec();
                        let reason = format!(
                            "Postcondition failed at step {idx}: expected label {expected:?} not visible."
                        );
                        let handoff_prompt = format!(
                            "Macro {:?} diverged after step {}/{} ({reason}). Visible labels: {:?}. Recover and finish {} remaining step(s).",
                            recording.name,
                            idx + 1,
                            total,
                            observed_labels,
                            remaining.len()
                        );
                        return Ok(MacroReplayOutcome::Diverged {
                            macro_name: recording.name.clone(),
                            steps_executed: idx + 1,
                            results,
                            divergence: MacroDivergence {
                                step_index: idx,
                                total_steps: total,
                                reason,
                                error_code: Some("MACRO_DIVERGENCE".into()),
                                expected_label: step.expect_label.clone(),
                                expected_bundle_id: step.expect_bundle_id.clone(),
                                observed_labels,
                                handoff_prompt,
                                remaining_steps: remaining,
                            },
                        });
                    }
                }
            }
        }

        Ok(MacroReplayOutcome::Completed {
            macro_name: recording.name.clone(),
            steps_executed: results.len(),
            results,
        })
    }

    async fn capture_screen_context(&self) -> (Vec<String>, Option<String>) {
        let mut observed_bundle: Option<String> = None;
        let mut labels: Vec<String> = Vec::new();

        if let Ok(read_val) = self.client.read(false, false, false, false, Some(1500)).await {
            observed_bundle = extract_bundle_id_from_read(&read_val);
            if let Some(arr) = read_val.get("elements").and_then(Value::as_array) {
                labels = arr
                    .iter()
                    .filter_map(|el| el.get("label").and_then(Value::as_str))
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .take(25)
                    .collect();
            }
        }

        if observed_bundle.is_none()
            && let Ok(status_val) = self.client.status().await
        {
            observed_bundle = status_val
                .get("foreground_bundle")
                .or_else(|| status_val.get("bundle_id"))
                .or_else(|| status_val.get("app"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from);
        }

        if labels.is_empty() {
            let obs = self
                .client
                .observe(&ObserveOptions {
                    include_image: false,
                    ..Default::default()
                })
                .await;
            if let Ok(o) = obs {
                labels = o
                    .elements
                    .into_iter()
                    .map(|e| e.label)
                    .filter(|s| !s.trim().is_empty())
                    .take(25)
                    .collect();
            }
        }

        (labels, observed_bundle)
    }

    async fn capture_labels(&self) -> Vec<String> {
        self.capture_screen_context().await.0
    }
}

fn extract_bundle_id_from_read(read_val: &Value) -> Option<String> {
    if let Some(apps) = read_val.get("apps").and_then(Value::as_array) {
        for app in apps {
            if let Some(bid) = app
                .get("bundle_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(bid.to_string());
            }
        }
    }
    if let Some(bid) = read_val
        .get("bundle_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(bid.to_string());
    }
    if let Some(app_val) = read_val.get("app") {
        if let Some(bid) = app_val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(bid.to_string());
        }
        if let Some(bid) = app_val
            .get("bundle_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(bid.to_string());
        }
    }
    if let Some(arr) = read_val.get("elements").and_then(Value::as_array) {
        for el in arr {
            if el.get("role").and_then(Value::as_str) == Some("application")
                && let Some(ident) = el
                    .get("identifier")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                return Some(ident.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn records_persists_replays_and_hands_off_on_divergence() {
        let dir = tempfile::tempdir().unwrap();
        let mut policy = crate::policy::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(
            std::sync::Arc::new(crate::backend::MockPhoneBackend::default()),
            policy,
        )
        .with_runtime_dir(dir.path().to_path_buf());
        let path = dir.path().join("demo_macro.json");

        let mut rec = MacroRecorder::start("open-general", "Tap General in Settings");
        rec.record_step(MacroStep {
            action: PhoneAction {
                action: Some("tap".into()),
                label: Some("General".into()),
                ..Default::default()
            },
            description: Some("Tap General".into()),
            delay_ms: None,
            expect_label: Some("General".into()),
            expect_bundle_id: None,
        })
        .unwrap();
        let saved = rec.stop();
        saved.save_json(&path).unwrap();

        let loaded = MacroRecording::load_json(&path).unwrap();
        assert_eq!(loaded.name, "open-general");
        assert_eq!(loaded.steps.len(), 1);

        let outcome = MacroReplayer::new(&client).replay(&loaded).await.unwrap();
        assert!(outcome.is_completed());

        // Now test divergence handoff when expected label is missing.
        let mut div_rec = MacroRecorder::start("diverge-demo", "Expects missing label");
        div_rec
            .record_step(MacroStep {
                action: PhoneAction {
                    action: Some("home".into()),
                    ..Default::default()
                },
                description: None,
                delay_ms: None,
                expect_label: Some("NonExistentScreenXYZ".into()),
                expect_bundle_id: None,
            })
            .unwrap();
        let div_outcome = MacroReplayer::new(&client)
            .replay(&div_rec.stop())
            .await
            .unwrap();
        assert!(div_outcome.is_diverged());
        if let MacroReplayOutcome::Diverged { divergence, .. } = div_outcome {
            assert_eq!(divergence.step_index, 0);
            assert!(divergence.handoff_prompt.contains("diverge-demo"));
        }
    }

    #[tokio::test]
    async fn validates_expect_bundle_id_postcondition() {
        let dir = tempfile::tempdir().unwrap();
        let mut policy = crate::policy::ControlPolicy::new(true, false);
        policy.min_action_interval_ms = 0.0;
        let client = PhoneClient::new(
            std::sync::Arc::new(crate::backend::MockPhoneBackend::default()),
            policy,
        )
        .with_runtime_dir(dir.path().to_path_buf());

        // Matching expect_bundle_id (case-insensitive) succeeds.
        let mut ok_rec = MacroRecorder::start("bundle-ok", "Expects Settings bundle");
        ok_rec
            .record_step(MacroStep {
                action: PhoneAction {
                    action: Some("tap".into()),
                    label: Some("General".into()),
                    ..Default::default()
                },
                description: None,
                delay_ms: None,
                expect_label: None,
                expect_bundle_id: Some("COM.APPLE.PREFERENCES".into()),
            })
            .unwrap();
        let ok_outcome = MacroReplayer::new(&client)
            .replay(&ok_rec.stop())
            .await
            .unwrap();
        assert!(ok_outcome.is_completed());

        // Mismatched expect_bundle_id triggers MacroReplayOutcome::Diverged with MACRO_BUNDLE_MISMATCH.
        let mut mismatch_rec = MacroRecorder::start("bundle-mismatch", "Expects Safari bundle");
        mismatch_rec
            .record_step(MacroStep {
                action: PhoneAction {
                    action: Some("tap".into()),
                    label: Some("General".into()),
                    ..Default::default()
                },
                description: None,
                delay_ms: None,
                expect_label: None,
                expect_bundle_id: Some("com.apple.mobilesafari".into()),
            })
            .unwrap();
        let mismatch_outcome = MacroReplayer::new(&client)
            .replay(&mismatch_rec.stop())
            .await
            .unwrap();
        assert!(mismatch_outcome.is_diverged());
        match mismatch_outcome {
            MacroReplayOutcome::Diverged { divergence, .. } => {
                assert_eq!(
                    divergence.error_code.as_deref(),
                    Some("MACRO_BUNDLE_MISMATCH")
                );
                assert_eq!(
                    divergence.expected_bundle_id.as_deref(),
                    Some("com.apple.mobilesafari")
                );
                assert!(divergence.reason.contains("com.apple.Preferences"));
            }
            MacroReplayOutcome::Completed { .. } => panic!("expected Diverged outcome"),
        }
    }
}
