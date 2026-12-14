//! Closed-loop `slider` drag controller with AX value readback (`#8a`).
//!
//! Drives continuous finger-down HID slider drags to a target normalized ratio (`0.0..=1.0`)
//! with `0.5%` (`0.005`) default convergence tolerance, proportional stepping with overshoot
//! damping, and stall detection so non-linear iOS sliders (e.g. brightness, volume, scrubbers)
//! converge accurately without oscillating.

use serde::{Deserialize, Serialize};

use crate::ax_tree::AxRect;
use crate::error::{ProtocolError, ProtocolResult};

/// Default convergence tolerance (`0.5%` = `0.005` normalized ratio).
pub const DEFAULT_SLIDER_TOLERANCE: f64 = 0.005;

/// Default maximum closed-loop iterations before stopping.
pub const DEFAULT_SLIDER_MAX_ITERATIONS: usize = 12;

/// Default proportional gain (`0.85`).
pub const DEFAULT_SLIDER_KP: f64 = 0.85;

/// Default damping multiplier applied to gain whenever an overshoot/sign reversal occurs.
pub const DEFAULT_SLIDER_DAMPING: f64 = 0.5;

/// Default minimum step size in normalized ratio so tiny errors still overcome touch deadzones.
pub const DEFAULT_SLIDER_MIN_STEP: f64 = 0.002;

/// Default maximum single-step drag delta in normalized ratio.
pub const DEFAULT_SLIDER_MAX_STEP: f64 = 0.35;

/// Default minimum observed ratio change required to count as forward progress.
pub const DEFAULT_SLIDER_STALL_EPSILON: f64 = 0.001;

/// Default consecutive stalled iterations before aborting as [`SliderStepAction::Stalled`].
pub const DEFAULT_SLIDER_MAX_STALLS: usize = 3;

/// Slider track orientation for mapping normalized ratios to screen coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SliderOrientation {
    #[default]
    Horizontal,
    /// Vertical slider where `0.0` is the bottom and `1.0` is the top (iOS Control Center style).
    VerticalBottomToTop,
    /// Vertical slider where `0.0` is the top and `1.0` is the bottom.
    VerticalTopToBottom,
}

/// Tuning parameters for [`SliderController`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SliderConfig {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub kp: f64,
    pub damping: f64,
    pub min_step_ratio: f64,
    pub max_step_ratio: f64,
    pub stall_epsilon: f64,
    pub max_stalls: usize,
    pub orientation: SliderOrientation,
}

impl Default for SliderConfig {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_SLIDER_TOLERANCE,
            max_iterations: DEFAULT_SLIDER_MAX_ITERATIONS,
            kp: DEFAULT_SLIDER_KP,
            damping: DEFAULT_SLIDER_DAMPING,
            min_step_ratio: DEFAULT_SLIDER_MIN_STEP,
            max_step_ratio: DEFAULT_SLIDER_MAX_STEP,
            stall_epsilon: DEFAULT_SLIDER_STALL_EPSILON,
            max_stalls: DEFAULT_SLIDER_MAX_STALLS,
            orientation: SliderOrientation::Horizontal,
        }
    }
}

impl SliderConfig {
    pub fn validate(&self) -> ProtocolResult<()> {
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 || self.tolerance >= 0.5 {
            return Err(ProtocolError::InvalidArgument(format!(
                "slider tolerance must be in (0.0, 0.5), got {}",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(ProtocolError::InvalidArgument(
                "slider max_iterations must be >= 1".to_string(),
            ));
        }
        if !self.kp.is_finite() || self.kp <= 0.0 || self.kp > 2.0 {
            return Err(ProtocolError::InvalidArgument(format!(
                "slider kp must be in (0.0, 2.0], got {}",
                self.kp
            )));
        }
        if !self.damping.is_finite() || self.damping <= 0.0 || self.damping >= 1.0 {
            return Err(ProtocolError::InvalidArgument(format!(
                "slider damping must be in (0.0, 1.0), got {}",
                self.damping
            )));
        }
        if !self.min_step_ratio.is_finite()
            || !self.max_step_ratio.is_finite()
            || self.min_step_ratio < 0.0
            || self.max_step_ratio <= 0.0
            || self.min_step_ratio > self.max_step_ratio
        {
            return Err(ProtocolError::InvalidArgument(
                "invalid slider min_step_ratio / max_step_ratio".to_string(),
            ));
        }
        if !self.stall_epsilon.is_finite() || self.stall_epsilon < 0.0 || self.max_stalls == 0 {
            return Err(ProtocolError::InvalidArgument(
                "invalid slider stall_epsilon / max_stalls".to_string(),
            ));
        }
        Ok(())
    }
}

/// Next control action emitted by [`SliderController::step`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum SliderStepAction {
    /// Continue dragging the held finger to `commanded_ratio` (and `screen_point` if track frame set).
    DragTo {
        commanded_ratio: f64,
        delta_ratio: f64,
        screen_point: Option<(f64, f64)>,
        iteration: usize,
        overshoot_damped: bool,
    },
    /// Observed AX ratio is within `tolerance` (`<= 0.5%` by default).
    Converged {
        final_ratio: f64,
        error: f64,
        iterations: usize,
    },
    /// Observed AX ratio stopped moving for `max_stalls` consecutive steps.
    Stalled {
        last_ratio: f64,
        error: f64,
        consecutive_stalls: usize,
        iterations: usize,
    },
    /// Reached `max_iterations` without converging within `tolerance`.
    MaxIterationsReached {
        last_ratio: f64,
        error: f64,
        iterations: usize,
    },
}

/// Closed-loop proportional-damped slider controller for continuous finger-down HID drags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SliderController {
    pub target_ratio: f64,
    pub current_ratio: f64,
    pub commanded_ratio: f64,
    pub iteration: usize,
    pub consecutive_stalls: usize,
    pub overshoot_count: usize,
    pub effective_gain: f64,
    pub last_error: Option<f64>,
    pub config: SliderConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_frame: Option<AxRect>,
}

impl SliderController {
    /// Create a new closed-loop slider controller targeting `target_ratio` in `0.0..=1.0`.
    pub fn new(
        target_ratio: f64,
        initial_ratio: f64,
        config: SliderConfig,
    ) -> ProtocolResult<Self> {
        config.validate()?;
        if !target_ratio.is_finite() || !(0.0..=1.0).contains(&target_ratio) {
            return Err(ProtocolError::InvalidArgument(format!(
                "target_ratio must be in 0.0..=1.0, got {target_ratio}"
            )));
        }
        if !initial_ratio.is_finite() || !(0.0..=1.0).contains(&initial_ratio) {
            return Err(ProtocolError::InvalidArgument(format!(
                "initial_ratio must be in 0.0..=1.0, got {initial_ratio}"
            )));
        }
        Ok(Self {
            target_ratio,
            current_ratio: initial_ratio,
            commanded_ratio: initial_ratio,
            iteration: 0,
            consecutive_stalls: 0,
            overshoot_count: 0,
            effective_gain: config.kp,
            last_error: None,
            config,
            track_frame: None,
        })
    }

    /// Attach the slider's AX frame so [`Self::step`] also emits logical screen coordinates.
    pub const fn with_track_frame(mut self, frame: AxRect) -> Self {
        self.track_frame = Some(frame);
        self
    }

    /// Map a normalized ratio (`0.0..=1.0`) to a logical screen point on `track_frame`.
    pub fn ratio_to_point(&self, ratio: f64) -> Option<(f64, f64)> {
        let frame = self.track_frame?;
        if !ratio.is_finite()
            || !frame.x.is_finite()
            || !frame.y.is_finite()
            || !frame.w.is_finite()
            || !frame.h.is_finite()
            || frame.w <= 0.0
            || frame.h <= 0.0
        {
            return None;
        }
        let r = ratio.clamp(0.0, 1.0);
        let point = match self.config.orientation {
            SliderOrientation::Horizontal => (frame.x + frame.w * r, frame.y + frame.h / 2.0),
            SliderOrientation::VerticalBottomToTop => {
                (frame.x + frame.w / 2.0, frame.y + frame.h * (1.0 - r))
            }
            SliderOrientation::VerticalTopToBottom => {
                (frame.x + frame.w / 2.0, frame.y + frame.h * r)
            }
        };
        Some(point)
    }

    /// Feed the latest AX readback `observed_ratio` and compute the next drag action.
    pub fn step(&mut self, observed_ratio: f64) -> ProtocolResult<SliderStepAction> {
        if !observed_ratio.is_finite() || !(0.0..=1.0).contains(&observed_ratio) {
            return Err(ProtocolError::InvalidArgument(format!(
                "observed_ratio must be in 0.0..=1.0, got {observed_ratio}"
            )));
        }

        let prev_observed = self.current_ratio;
        self.current_ratio = observed_ratio;

        let error = self.target_ratio - observed_ratio;
        if error.abs() <= self.config.tolerance {
            self.last_error = Some(error);
            return Ok(SliderStepAction::Converged {
                final_ratio: observed_ratio,
                error,
                iterations: self.iteration,
            });
        }

        // Stall detection (only after at least one drag step has been issued).
        if self.iteration > 0 {
            if (observed_ratio - prev_observed).abs() < self.config.stall_epsilon {
                self.consecutive_stalls += 1;
                if self.consecutive_stalls >= self.config.max_stalls {
                    self.last_error = Some(error);
                    return Ok(SliderStepAction::Stalled {
                        last_ratio: observed_ratio,
                        error,
                        consecutive_stalls: self.consecutive_stalls,
                        iterations: self.iteration,
                    });
                }
            } else {
                self.consecutive_stalls = 0;
            }
        }

        if self.iteration >= self.config.max_iterations {
            self.last_error = Some(error);
            return Ok(SliderStepAction::MaxIterationsReached {
                last_ratio: observed_ratio,
                error,
                iterations: self.iteration,
            });
        }

        // Overshoot guard: if the sign of the error flipped since the last step, damp gain.
        let mut overshoot_damped = false;
        if let Some(prev_err) = self.last_error {
            if (prev_err > 0.0 && error < 0.0) || (prev_err < 0.0 && error > 0.0) {
                self.overshoot_count += 1;
                self.effective_gain = (self.effective_gain * self.config.damping).max(0.1);
                overshoot_damped = true;
            }
        }

        let raw_delta = error * self.effective_gain;
        let mut delta = raw_delta.clamp(-self.config.max_step_ratio, self.config.max_step_ratio);
        if delta.abs() < self.config.min_step_ratio {
            let nudge = self.config.min_step_ratio.min(error.abs());
            delta = nudge.copysign(error);
        }

        self.iteration += 1;
        self.last_error = Some(error);
        // When the slider stalled on the previous drag (e.g. inside a touch
        // deadzone or thumb hysteresis), advance from `self.commanded_ratio`
        // rather than repeating the exact same `observed_ratio + delta` point.
        let anchor = if self.consecutive_stalls > 0 {
            self.commanded_ratio
        } else {
            observed_ratio
        };
        let commanded_ratio = (anchor + delta).clamp(0.0, 1.0);
        self.commanded_ratio = commanded_ratio;

        Ok(SliderStepAction::DragTo {
            commanded_ratio,
            delta_ratio: commanded_ratio - observed_ratio,
            screen_point: self.ratio_to_point(commanded_ratio),
            iteration: self.iteration,
            overshoot_damped,
        })
    }
}

fn parse_localized_f64(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = trimmed.parse::<f64>() {
        return Some(val);
    }
    if !trimmed.contains('.') && trimmed.matches(',').count() == 1 {
        return trimmed.replace(',', ".").parse::<f64>().ok();
    }
    None
}

/// Parse an iOS AX slider value string (e.g. `"50%"`, `"72.5 %"`, `"72,5%"`, `"50％"`, `"0.42"`)
/// into a normalized ratio in `0.0..=1.0`.
pub fn parse_ax_slider_ratio(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(pct_str) = trimmed
        .strip_suffix('%')
        .or_else(|| trimmed.strip_suffix('％'))
    {
        let pct = parse_localized_f64(pct_str)?;
        if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
            return None;
        }
        return Some(pct / 100.0);
    }
    let val = parse_localized_f64(trimmed)?;
    if !val.is_finite() {
        return None;
    }
    if (0.0..=1.0).contains(&val) {
        Some(val)
    } else if val > 1.0 && val <= 100.0 {
        Some(val / 100.0)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converges_within_half_percent_tolerance_with_nonlinear_plant() {
        let frame = AxRect {
            x: 40.0,
            y: 300.0,
            w: 300.0,
            h: 32.0,
        };
        let mut ctrl = SliderController::new(0.75, 0.10, SliderConfig::default())
            .unwrap()
            .with_track_frame(frame);

        let mut plant_ratio = 0.10f64;
        let mut converged = false;
        for _ in 0..15 {
            match ctrl.step(plant_ratio).unwrap() {
                SliderStepAction::DragTo {
                    commanded_ratio,
                    screen_point,
                    ..
                } => {
                    assert!(screen_point.is_some());
                    // Simulate slight under-response (80% of commanded move).
                    plant_ratio =
                        (plant_ratio + (commanded_ratio - plant_ratio) * 0.8).clamp(0.0, 1.0);
                }
                SliderStepAction::Converged {
                    final_ratio, error, ..
                } => {
                    assert!((final_ratio - 0.75).abs() <= DEFAULT_SLIDER_TOLERANCE);
                    assert!(error.abs() <= DEFAULT_SLIDER_TOLERANCE);
                    converged = true;
                    break;
                }
                other => panic!("unexpected slider outcome: {other:?}"),
            }
        }
        assert!(converged, "slider should converge within 0.5% tolerance");
    }

    #[test]
    fn damps_gain_on_overshoot_and_recovers() {
        let mut ctrl = SliderController::new(0.50, 0.20, SliderConfig::default()).unwrap();
        let first = ctrl.step(0.20).unwrap();
        assert!(matches!(
            first,
            SliderStepAction::DragTo {
                overshoot_damped: false,
                ..
            }
        ));
        let initial_gain = ctrl.effective_gain;

        // Simulate plant overshooting target to 0.60
        let second = ctrl.step(0.60).unwrap();
        match second {
            SliderStepAction::DragTo {
                delta_ratio,
                overshoot_damped,
                ..
            } => {
                assert!(overshoot_damped);
                assert!(delta_ratio < 0.0);
                assert!(ctrl.effective_gain < initial_gain);
                assert_eq!(ctrl.overshoot_count, 1);
            }
            other => panic!("expected damped DragTo, got {other:?}"),
        }
    }

    #[test]
    fn detects_stall_after_consecutive_unresponsive_steps() {
        let mut ctrl = SliderController::new(0.80, 0.20, SliderConfig::default()).unwrap();
        assert!(matches!(
            ctrl.step(0.20).unwrap(),
            SliderStepAction::DragTo { .. }
        ));
        assert!(matches!(
            ctrl.step(0.20).unwrap(),
            SliderStepAction::DragTo { .. }
        ));
        assert!(matches!(
            ctrl.step(0.20).unwrap(),
            SliderStepAction::DragTo { .. }
        ));
        let stalled = ctrl.step(0.20).unwrap();
        assert!(matches!(
            stalled,
            SliderStepAction::Stalled {
                consecutive_stalls: 3,
                ..
            }
        ));
    }

    #[test]
    fn parses_ios_ax_slider_value_formats() {
        assert_eq!(parse_ax_slider_ratio("50%"), Some(0.5));
        assert_eq!(parse_ax_slider_ratio("72.5 %"), Some(0.725));
        assert_eq!(parse_ax_slider_ratio("0.25"), Some(0.25));
        assert_eq!(parse_ax_slider_ratio("100%"), Some(1.0));
        assert_eq!(parse_ax_slider_ratio("0%"), Some(0.0));
        assert_eq!(parse_ax_slider_ratio("bad"), None);
        assert_eq!(parse_ax_slider_ratio("150%"), None);
        assert_eq!(parse_ax_slider_ratio("72,5%"), Some(0.725));
        assert_eq!(parse_ax_slider_ratio("50,5%"), Some(0.505));
        assert_eq!(parse_ax_slider_ratio("50％"), Some(0.5));
        assert_eq!(parse_ax_slider_ratio("72,5 ％"), Some(0.725));
        assert_eq!(parse_ax_slider_ratio("0,25"), Some(0.25));
    }

    #[test]
    fn deadzone_stall_advances_commanded_ratio_and_rejects_degenerate_frames() {
        // Degenerate or non-finite track frames must yield None instead of bogus points.
        for bad_frame in [
            AxRect {
                x: 10.0,
                y: 20.0,
                w: 0.0,
                h: 32.0,
            },
            AxRect {
                x: 10.0,
                y: 20.0,
                w: 300.0,
                h: -1.0,
            },
            AxRect {
                x: f64::NAN,
                y: 20.0,
                w: 300.0,
                h: 32.0,
            },
        ] {
            let ctrl = SliderController::new(0.5, 0.2, SliderConfig::default())
                .unwrap()
                .with_track_frame(bad_frame);
            assert_eq!(ctrl.ratio_to_point(0.5), None);
        }

        // Simulate a slider with a deadzone where the first drag doesn't move AX value:
        // the next step must push further instead of repeating identical coordinates.
        let mut ctrl = SliderController::new(0.28, 0.20, SliderConfig::default()).unwrap();
        let first_cmd = match ctrl.step(0.20).unwrap() {
            SliderStepAction::DragTo {
                commanded_ratio, ..
            } => commanded_ratio,
            other => panic!("expected first DragTo, got {other:?}"),
        };
        let second_cmd = match ctrl.step(0.20).unwrap() {
            SliderStepAction::DragTo {
                commanded_ratio, ..
            } => commanded_ratio,
            other => panic!("expected second DragTo, got {other:?}"),
        };
        assert!(
            second_cmd > first_cmd + 1e-6,
            "stalled step must nudge past deadzone: first={first_cmd}, second={second_cmd}"
        );
    }
}
