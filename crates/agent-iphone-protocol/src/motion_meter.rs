//! Zero-decode HEVC byte-size [`MotionMeter`] for millisecond animation-settle detection.
//!
//! On HEVC P/B frames, static screens compress down to a tiny, stable byte-size floor
//! while UI animations (scroll momentum, sheet transitions, SpringBoard zooms) cause
//! multi-fold byte-size spikes. By tracking a rolling 10th-percentile byte-size floor
//! with a configurable spike ratio (default `2.5x`) and minimum delta (default `+400 B`),
//! we can detect animation settling in milliseconds with zero frame decoding.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

/// Default rolling window size (in HEVC frames) for computing the 10th-percentile floor.
pub const DEFAULT_MOTION_WINDOW_FRAMES: usize = 30;
/// Default percentile for the static-frame byte-size floor (`0.10` = 10th percentile).
pub const DEFAULT_MOTION_FLOOR_PERCENTILE: f64 = 0.10;
/// Default multiplier above the 10th-percentile floor required to classify a frame as moving.
pub const DEFAULT_MOTION_RATIO: f64 = 2.5;
/// Default minimum byte delta above the floor required to classify a frame as moving (`+400 B`).
pub const DEFAULT_MOTION_MIN_DELTA_BYTES: usize = 400;
/// Default number of consecutive quiet frames required before reporting `Settled`.
pub const DEFAULT_MOTION_SETTLE_FRAMES: usize = 3;
/// Default minimum samples required before leaving `WarmingUp`.
pub const DEFAULT_MOTION_MIN_BASELINE_SAMPLES: usize = 4;

/// Configuration for [`MotionMeter`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionMeterConfig {
    /// Rolling window capacity in frames (default: `30`).
    pub window_size: usize,
    /// Percentile in `[0.0, 1.0]` used as the static byte-size floor (default: `0.10`).
    pub floor_percentile: f64,
    /// Ratio threshold relative to the floor (default: `2.5`).
    pub motion_ratio: f64,
    /// Minimum byte delta above the floor (default: `400`).
    pub min_delta_bytes: usize,
    /// Consecutive quiet frames needed to transition from `Moving` to `Settled` (default: `3`).
    pub settle_frames: usize,
    /// Minimum non-keyframe samples before classifying motion (default: `4`).
    pub min_baseline_samples: usize,
}

impl Default for MotionMeterConfig {
    fn default() -> Self {
        Self {
            window_size: DEFAULT_MOTION_WINDOW_FRAMES,
            floor_percentile: DEFAULT_MOTION_FLOOR_PERCENTILE,
            motion_ratio: DEFAULT_MOTION_RATIO,
            min_delta_bytes: DEFAULT_MOTION_MIN_DELTA_BYTES,
            settle_frames: DEFAULT_MOTION_SETTLE_FRAMES,
            min_baseline_samples: DEFAULT_MOTION_MIN_BASELINE_SAMPLES,
        }
    }
}

/// High-level animation motion state derived from HEVC frame sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionState {
    /// Not enough frames collected yet to establish a baseline floor.
    #[default]
    WarmingUp,
    /// UI animation or transition is currently in progress.
    Moving,
    /// Screen has settled for at least `settle_frames` consecutive quiet frames.
    Settled,
}

/// Point-in-time reading emitted by [`MotionMeter::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionReading {
    pub state: MotionState,
    pub frame_bytes: usize,
    pub floor_bytes: usize,
    pub threshold_bytes: usize,
    pub is_keyframe: bool,
    pub frame_is_moving: bool,
    pub consecutive_quiet_frames: usize,
    pub total_frames: u64,
}

/// Zero-decode HEVC byte-size motion & animation-settle detector.
#[derive(Debug, Clone)]
pub struct MotionMeter {
    config: MotionMeterConfig,
    window: VecDeque<usize>,
    state: MotionState,
    consecutive_quiet_frames: usize,
    total_frames: u64,
    last_reading: Option<MotionReading>,
}

impl Default for MotionMeter {
    fn default() -> Self {
        Self::new(MotionMeterConfig::default())
    }
}

impl MotionMeter {
    pub fn new(config: MotionMeterConfig) -> Self {
        let window_cap = config.window_size.max(1);
        Self {
            config: MotionMeterConfig {
                window_size: window_cap,
                floor_percentile: config.floor_percentile.clamp(0.0, 1.0),
                motion_ratio: if config.motion_ratio.is_finite() && config.motion_ratio >= 1.0 {
                    config.motion_ratio
                } else {
                    DEFAULT_MOTION_RATIO
                },
                min_delta_bytes: config.min_delta_bytes,
                settle_frames: config.settle_frames.max(1),
                min_baseline_samples: config.min_baseline_samples.max(1),
            },
            window: VecDeque::with_capacity(window_cap),
            state: MotionState::WarmingUp,
            consecutive_quiet_frames: 0,
            total_frames: 0,
            last_reading: None,
        }
    }

    pub const fn config(&self) -> MotionMeterConfig {
        self.config
    }

    pub const fn state(&self) -> MotionState {
        self.state
    }

    pub const fn is_settled(&self) -> bool {
        matches!(self.state, MotionState::Settled)
    }

    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    pub const fn last_reading(&self) -> Option<MotionReading> {
        self.last_reading
    }

    /// Compute the current rolling 10th-percentile byte-size floor.
    pub fn floor_bytes(&self) -> usize {
        if self.window.is_empty() {
            return 0;
        }
        let mut sorted: Vec<usize> = self.window.iter().copied().collect();
        sorted.sort_unstable();
        let idx = ((sorted.len() - 1) as f64 * self.config.floor_percentile).floor() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    /// Compute the active motion threshold: `max(floor * ratio, floor + min_delta_bytes)`.
    pub fn threshold_bytes(&self) -> usize {
        let floor = self.floor_bytes();
        let by_ratio = (floor as f64 * self.config.motion_ratio).ceil() as usize;
        let by_delta = floor.saturating_add(self.config.min_delta_bytes);
        by_ratio.max(by_delta)
    }

    /// Observe one encoded HEVC frame's byte size (zero decode).
    ///
    /// IDR/keyframes naturally carry full intra-frame data and are excluded from the
    /// P/B rolling floor window so periodic keyframes never poison the static floor or
    /// falsely trigger motion.
    pub fn observe(&mut self, frame_bytes: usize, is_keyframe: bool) -> MotionReading {
        self.total_frames = self.total_frames.saturating_add(1);

        if !is_keyframe {
            if self.window.len() >= self.config.window_size {
                self.window.pop_front();
            }
            self.window.push_back(frame_bytes);
        }

        let floor_bytes = self.floor_bytes();
        let threshold_bytes = self.threshold_bytes();

        if self.window.len() < self.config.min_baseline_samples {
            self.state = MotionState::WarmingUp;
            self.consecutive_quiet_frames = 0;
            let reading = MotionReading {
                state: self.state,
                frame_bytes,
                floor_bytes,
                threshold_bytes,
                is_keyframe,
                frame_is_moving: false,
                consecutive_quiet_frames: 0,
                total_frames: self.total_frames,
            };
            self.last_reading = Some(reading);
            return reading;
        }

        let frame_is_moving = if is_keyframe {
            false
        } else {
            frame_bytes >= threshold_bytes
        };

        if frame_is_moving {
            self.consecutive_quiet_frames = 0;
            self.state = MotionState::Moving;
        } else if !is_keyframe {
            self.consecutive_quiet_frames = self.consecutive_quiet_frames.saturating_add(1);
            if self.consecutive_quiet_frames >= self.config.settle_frames {
                self.state = MotionState::Settled;
            }
        }

        let reading = MotionReading {
            state: self.state,
            frame_bytes,
            floor_bytes,
            threshold_bytes,
            is_keyframe,
            frame_is_moving,
            consecutive_quiet_frames: self.consecutive_quiet_frames,
            total_frames: self.total_frames,
        };
        self.last_reading = Some(reading);
        reading
    }

    /// Reset all rolling history and state.
    pub fn reset(&mut self) {
        self.window.clear();
        self.state = MotionState::WarmingUp;
        self.consecutive_quiet_frames = 0;
        self.total_frames = 0;
        self.last_reading = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_motion_spike_and_settles_with_p10_floor() {
        let mut meter = MotionMeter::default();

        // Warm up with static ~180B P-frames.
        for _ in 0..5 {
            meter.observe(180, false);
        }
        assert_eq!(meter.floor_bytes(), 180);
        // max(180 * 2.5 = 450, 180 + 400 = 580) = 580
        assert_eq!(meter.threshold_bytes(), 580);
        // After 5 quiet frames (4th & 5th after warmup? 4th enters baseline -> 1 quiet, 5th -> 2 quiet)
        let r = meter.observe(185, false);
        assert_eq!(r.state, MotionState::Settled);
        assert!(meter.is_settled());

        // Animation burst: 2,400B frames trigger Moving immediately.
        let r_move = meter.observe(2400, false);
        assert!(r_move.frame_is_moving);
        assert_eq!(r_move.state, MotionState::Moving);
        assert!(!meter.is_settled());

        // Periodic IDR keyframe of 45,000B must NOT poison the P-frame floor.
        let r_idr = meter.observe(45_000, true);
        assert!(!r_idr.frame_is_moving);
        assert_eq!(meter.floor_bytes(), 180);

        // 3 quiet frames settle the screen again.
        assert_eq!(meter.observe(190, false).state, MotionState::Moving);
        assert_eq!(meter.observe(185, false).state, MotionState::Moving);
        assert_eq!(meter.observe(180, false).state, MotionState::Settled);
        assert!(meter.is_settled());
    }

    #[test]
    fn min_delta_prevents_false_positives_on_tiny_floor() {
        let mut meter = MotionMeter::default();
        // Very small 50B static frames -> 50 * 2.5 = 125B, but +400B min delta raises threshold to 450B.
        for _ in 0..8 {
            meter.observe(50, false);
        }
        assert_eq!(meter.threshold_bytes(), 450);
        // A 200B jitter frame (4x floor, but only +150B) must NOT trigger motion.
        let jitter = meter.observe(200, false);
        assert!(!jitter.frame_is_moving);
        assert_eq!(jitter.state, MotionState::Settled);
    }
}
