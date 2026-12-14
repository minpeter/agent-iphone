//! Accessibility (AX) + OCR IoU fusion engine.
//!
//! Deduplicates overlapping AX and OCR bounding boxes using Intersection-over-Union (IoU),
//! preserves rich AX semantics/identifiers when matched (backfilling empty AX labels from OCR),
//! appends OCR-only detections for games, WebViews, canvases, and unlabeled controls, and
//! assigns unified `@e1..@eN` Set-of-Mark numbering with explicit provenance tracking.

use serde::{Deserialize, Serialize};

use crate::ocr::{Bounds, UiElement};

/// Default IoU threshold for matching an OCR detection onto an AX element.
pub const DEFAULT_FUSION_IOU_THRESHOLD: f64 = 0.35;

/// Default vertical row-band quantization (in pixels) for reading-order sorting.
pub const DEFAULT_FUSION_ROW_BAND_PX: i32 = 16;

/// Provenance of a fused UI element after combining Accessibility and OCR passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementProvenance {
    /// Element came solely from the Accessibility tree (no overlapping OCR match).
    AxOnly,
    /// Element came solely from OCR (e.g. game UI, WebView canvas, unlabeled control).
    OcrOnly,
    /// AX element matched with one or more overlapping OCR detections.
    Fused,
}

/// Default maximum `ax_area / ocr_area` ratio allowed for directional containment matching.
pub const DEFAULT_MAX_CONTAINMENT_AREA_RATIO: f64 = 12.0;

fn default_max_containment_area_ratio() -> f64 {
    DEFAULT_MAX_CONTAINMENT_AREA_RATIO
}

/// Configuration for [`fuse_ax_and_ocr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionOptions {
    /// Minimum Intersection-over-Union to treat an OCR box as matching an AX element.
    /// Defaults to [`DEFAULT_FUSION_IOU_THRESHOLD`] (`0.35`).
    pub iou_threshold: f64,
    /// Optional directional containment threshold (`inter_area / ocr_area`).
    /// When `Some(t)`, an OCR box heavily contained inside a non-container AX element
    /// (e.g. a small text label inside a wide button) is also matched if its directional
    /// containment `>= t` and `ax_area / ocr_area <= max_containment_area_ratio`.
    pub containment_threshold: Option<f64>,
    /// Maximum `ax_area / ocr_area` ratio permitted for containment matching (default `12.0`).
    #[serde(default = "default_max_containment_area_ratio")]
    pub max_containment_area_ratio: f64,
    /// Backfill empty or whitespace-only AX labels from matched OCR labels (default `true`).
    pub backfill_empty_ax_label: bool,
    /// Vertical row-band tolerance in pixels for reading-order sorting (default `16`).
    pub row_band_px: i32,
}

impl Default for FusionOptions {
    fn default() -> Self {
        Self {
            iou_threshold: DEFAULT_FUSION_IOU_THRESHOLD,
            containment_threshold: None,
            max_containment_area_ratio: DEFAULT_MAX_CONTAINMENT_AREA_RATIO,
            backfill_empty_ax_label: true,
            row_band_px: DEFAULT_FUSION_ROW_BAND_PX,
        }
    }
}

/// A single unified element emitted by [`fuse_ax_and_ocr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedElement {
    /// Unified [`UiElement`] with renumbered `@e1..@eN` `ref_id`.
    pub element: UiElement,
    /// Source provenance (`AxOnly`, `OcrOnly`, or `Fused`).
    pub provenance: ElementProvenance,
    /// Highest IoU achieved with a matched OCR detection (only `Some` for `Fused`).
    pub matched_iou: Option<f64>,
    /// OCR label text when present (`Fused` or `OcrOnly`).
    pub ocr_label: Option<String>,
}

/// Complete output of [`fuse_ax_and_ocr`], with provenance counts and helpers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionResult {
    pub elements: Vec<FusedElement>,
    pub ax_only_count: usize,
    pub ocr_only_count: usize,
    pub fused_count: usize,
}

impl FusionResult {
    /// Extract the unified `Vec<UiElement>` (with `@e1..@eN` refs) for SoM rendering or observations.
    pub fn into_ui_elements(self) -> Vec<UiElement> {
        self.elements.into_iter().map(|fe| fe.element).collect()
    }

    /// Borrow-clone the unified `Vec<UiElement>` (with `@e1..@eN` refs).
    pub fn ui_elements(&self) -> Vec<UiElement> {
        self.elements.iter().map(|fe| fe.element.clone()).collect()
    }
}

fn is_structural_container_role(role: &str) -> bool {
    let r = role.trim().to_ascii_lowercase();
    let stripped = r.strip_prefix("xcuielementtype").unwrap_or(&r);
    matches!(
        stripped,
        "group"
            | "window"
            | "application"
            | "scrollview"
            | "scroll_area"
            | "scrollarea"
            | "webarea"
            | "web_area"
            | "webview"
            | "collectionview"
            | "table"
            | "layoutarea"
            | "splitgroup"
    )
}

fn is_generic_ax_role(role: &str) -> bool {
    let r = role.trim().to_ascii_lowercase();
    let stripped = r.strip_prefix("xcuielementtype").unwrap_or(&r);
    stripped.is_empty() || matches!(stripped, "other" | "unknown" | "element" | "any")
}

/// Directional containment of `ocr` inside `ax` (`inter_area / ocr_area`), returning `0.0`
/// if `ax` is a structural container, degenerate, smaller than `ocr` beyond IoU, or exceeds
/// `max_area_ratio`.
fn directional_ocr_in_ax_containment(ax: &UiElement, ocr: &Bounds, max_area_ratio: f64) -> f64 {
    if ax.bounds.width <= 0
        || ax.bounds.height <= 0
        || ocr.width <= 0
        || ocr.height <= 0
        || is_structural_container_role(&ax.role)
    {
        return 0.0;
    }
    let ax2 = ax.bounds.x.saturating_add(ax.bounds.width);
    let ay2 = ax.bounds.y.saturating_add(ax.bounds.height);
    let ox2 = ocr.x.saturating_add(ocr.width);
    let oy2 = ocr.y.saturating_add(ocr.height);
    let ix1 = ax.bounds.x.max(ocr.x);
    let iy1 = ax.bounds.y.max(ocr.y);
    let ix2 = ax2.min(ox2);
    let iy2 = ay2.min(oy2);
    let iw = (ix2 - ix1).max(0) as f64;
    let ih = (iy2 - iy1).max(0) as f64;
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let ax_area = f64::from(ax.bounds.width) * f64::from(ax.bounds.height);
    let ocr_area = f64::from(ocr.width) * f64::from(ocr.height);
    // Do not let a tiny AX badge swallow a much wider/larger OCR label.
    if ax_area < ocr_area * 0.75 {
        return 0.0;
    }
    if max_area_ratio.is_finite() && max_area_ratio > 0.0 && (ax_area / ocr_area) > max_area_ratio {
        return 0.0;
    }
    inter / ocr_area
}

struct MatchedOcrSpan<'a> {
    iou: f64,
    ocr: &'a UiElement,
}

/// Fuse Accessibility (`ax_elements`) and OCR (`ocr_elements`) detections into a single
/// deduplicated, reading-order-sorted `@e1..@eN` list with provenance metadata.
pub fn fuse_ax_and_ocr(
    ax_elements: &[UiElement],
    ocr_elements: &[UiElement],
    options: &FusionOptions,
) -> FusionResult {
    let iou_thresh = options.iou_threshold.clamp(0.0, 1.0);
    let max_ratio = if options.max_containment_area_ratio.is_finite()
        && options.max_containment_area_ratio > 0.0
    {
        options.max_containment_area_ratio
    } else {
        DEFAULT_MAX_CONTAINMENT_AREA_RATIO
    };

    // Collect all matched OCR items per AX element so multi-line cards backfill completely
    // and switch values/roles propagate cleanly.
    let mut ax_matches: Vec<Vec<MatchedOcrSpan<'_>>> =
        (0..ax_elements.len()).map(|_| Vec::new()).collect();
    let mut unmatched_ocr: Vec<FusedElement> = Vec::new();

    for ocr in ocr_elements {
        let mut best_ax: Option<(usize, f64, f64)> = None;
        for (ax_idx, ax) in ax_elements.iter().enumerate() {
            if ax.bounds.width <= 0 || ax.bounds.height <= 0 {
                continue;
            }
            let iou = ax.bounds.iou(&ocr.bounds);
            let contain = if options.containment_threshold.is_some() || iou >= iou_thresh {
                directional_ocr_in_ax_containment(ax, &ocr.bounds, max_ratio)
            } else {
                0.0
            };
            let matched_by_iou = iou >= iou_thresh;
            let matched_by_contain = options
                .containment_threshold
                .is_some_and(|ct| contain >= ct);

            if !matched_by_iou && !matched_by_contain {
                continue;
            }
            let is_better = best_ax.is_none_or(|(_, best_iou, best_contain)| {
                iou > best_iou || ((iou - best_iou).abs() < 1e-9 && contain > best_contain)
            });
            if is_better {
                best_ax = Some((ax_idx, iou, contain));
            }
        }

        if let Some((ax_idx, iou, _)) = best_ax {
            ax_matches[ax_idx].push(MatchedOcrSpan { iou, ocr });
        } else {
            let mut el = ocr.clone();
            if el.source.trim().is_empty() {
                el.source = "ocr".to_string();
            }
            let ocr_label = Some(el.label.clone());
            unmatched_ocr.push(FusedElement {
                element: el,
                provenance: ElementProvenance::OcrOnly,
                matched_iou: None,
                ocr_label,
            });
        }
    }

    let mut combined: Vec<FusedElement> =
        Vec::with_capacity(ax_elements.len() + unmatched_ocr.len());

    for (ax, mut spans) in ax_elements.iter().zip(ax_matches) {
        let mut el = ax.clone();
        if !spans.is_empty() {
            // Find best-IoU span for confidence, value, and specific role backfill.
            let best_idx = spans
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.iou.total_cmp(&b.iou).then_with(|| {
                        a.ocr
                            .confidence
                            .unwrap_or(0.0)
                            .total_cmp(&b.ocr.confidence.unwrap_or(0.0))
                    })
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let best_iou = spans[best_idx].iou;
            let best_conf = spans[best_idx].ocr.confidence;
            let best_value = spans[best_idx].ocr.value.clone().or_else(|| {
                spans
                    .iter()
                    .find_map(|s| s.ocr.value.clone().filter(|v| !v.trim().is_empty()))
            });
            let best_role = spans[best_idx].ocr.role.clone();

            // Build reading-order multi-line OCR text across all matched spans.
            let row_band = options.row_band_px.max(1);
            spans.sort_by_key(|s| {
                (
                    s.ocr.bounds.y.div_euclid(row_band),
                    s.ocr.bounds.x,
                    s.ocr.bounds.y,
                )
            });
            let mut joined_parts: Vec<(i32, String)> = Vec::new();
            for s in &spans {
                let lbl = s.ocr.label.trim();
                if lbl.is_empty() {
                    continue;
                }
                if !joined_parts
                    .iter()
                    .any(|(_, prev)| prev.eq_ignore_ascii_case(lbl))
                {
                    joined_parts.push((s.ocr.bounds.y.div_euclid(row_band), lbl.to_string()));
                }
            }
            let combined_ocr_lbl = if joined_parts.len() <= 1 {
                joined_parts
                    .into_iter()
                    .next()
                    .map(|(_, s)| s)
                    .unwrap_or_default()
            } else {
                let mut acc = String::new();
                let mut prev_band: Option<i32> = None;
                for (band, part) in joined_parts {
                    if let Some(pb) = prev_band {
                        if band != pb {
                            acc.push_str(" — ");
                        } else {
                            acc.push(' ');
                        }
                    }
                    acc.push_str(&part);
                    prev_band = Some(band);
                }
                acc
            };

            if options.backfill_empty_ax_label
                && el.label.trim().is_empty()
                && !combined_ocr_lbl.trim().is_empty()
            {
                el.label = combined_ocr_lbl.clone();
            }
            if el.value.as_deref().map(str::trim).unwrap_or("").is_empty()
                && let Some(val) = best_value
            {
                el.value = Some(val);
            }
            if is_generic_ax_role(&el.role) {
                let cand_role = best_role.trim();
                if !cand_role.is_empty()
                    && !cand_role.eq_ignore_ascii_case("text")
                    && !is_generic_ax_role(cand_role)
                {
                    el.role = cand_role.to_string();
                }
            }
            if el.confidence.is_none() {
                el.confidence = best_conf;
            }
            el.source = "ax+ocr".to_string();
            combined.push(FusedElement {
                element: el,
                provenance: ElementProvenance::Fused,
                matched_iou: Some((best_iou * 10_000.0).round() / 10_000.0),
                ocr_label: Some(combined_ocr_lbl),
            });
        } else {
            if el.source.trim().is_empty() {
                el.source = "ax".to_string();
            }
            combined.push(FusedElement {
                element: el,
                provenance: ElementProvenance::AxOnly,
                matched_iou: None,
                ocr_label: None,
            });
        }
    }

    combined.extend(unmatched_ocr);

    let row_band = options.row_band_px.max(1);
    combined.sort_by(|a, b| {
        let ra = a.element.bounds.y.div_euclid(row_band);
        let rb = b.element.bounds.y.div_euclid(row_band);
        (ra, a.element.bounds.x, a.element.bounds.y).cmp(&(
            rb,
            b.element.bounds.x,
            b.element.bounds.y,
        ))
    });

    let mut ax_only_count = 0usize;
    let mut ocr_only_count = 0usize;
    let mut fused_count = 0usize;

    for (idx, item) in combined.iter_mut().enumerate() {
        item.element.ref_id = format!("@e{}", idx + 1);
        match item.provenance {
            ElementProvenance::AxOnly => ax_only_count += 1,
            ElementProvenance::OcrOnly => ocr_only_count += 1,
            ElementProvenance::Fused => fused_count += 1,
        }
    }

    FusionResult {
        elements: combined,
        ax_only_count,
        ocr_only_count,
        fused_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ax(label: &str, id: Option<&str>, role: &str, bounds: Bounds) -> UiElement {
        let mut el = UiElement::new("@ax", label, bounds, role, None, "ax");
        el.identifier = id.map(str::to_string);
        el
    }

    fn make_ocr(label: &str, bounds: Bounds, conf: f64) -> UiElement {
        UiElement::new("@ocr", label, bounds, "text", Some(conf), "ocr")
    }

    #[test]
    fn fuses_overlapping_ax_and_ocr_preserving_ax_semantics_and_appending_ocr_only() {
        let ax = vec![
            make_ax(
                "Wi-Fi",
                Some("wifi.cell"),
                "button",
                Bounds {
                    x: 20,
                    y: 100,
                    width: 200,
                    height: 44,
                },
            ),
            make_ax(
                "Bluetooth",
                Some("bt.cell"),
                "button",
                Bounds {
                    x: 20,
                    y: 160,
                    width: 200,
                    height: 44,
                },
            ),
        ];
        let ocr = vec![
            // Overlaps Wi-Fi with high IoU (> 0.35)
            make_ocr(
                "Wi-Fi",
                Bounds {
                    x: 24,
                    y: 104,
                    width: 180,
                    height: 36,
                },
                94.0,
            ),
            // Non-overlapping WebView/game button (OCR-only)
            make_ocr(
                "Play Now",
                Bounds {
                    x: 80,
                    y: 420,
                    width: 140,
                    height: 48,
                },
                91.5,
            ),
        ];

        let res = fuse_ax_and_ocr(&ax, &ocr, &FusionOptions::default());
        assert_eq!(res.elements.len(), 3);
        assert_eq!(res.fused_count, 1);
        assert_eq!(res.ax_only_count, 1);
        assert_eq!(res.ocr_only_count, 1);

        // @e1: Fused Wi-Fi preserves AX role, identifier, bounds, and gets OCR confidence
        assert_eq!(res.elements[0].element.ref_id, "@e1");
        assert_eq!(res.elements[0].provenance, ElementProvenance::Fused);
        assert_eq!(res.elements[0].element.role, "button");
        assert_eq!(
            res.elements[0].element.identifier.as_deref(),
            Some("wifi.cell")
        );
        assert_eq!(res.elements[0].element.source, "ax+ocr");
        assert!(res.elements[0].matched_iou.unwrap() >= DEFAULT_FUSION_IOU_THRESHOLD);

        // @e2: AxOnly Bluetooth
        assert_eq!(res.elements[1].element.ref_id, "@e2");
        assert_eq!(res.elements[1].provenance, ElementProvenance::AxOnly);
        assert_eq!(
            res.elements[1].element.identifier.as_deref(),
            Some("bt.cell")
        );

        // @e3: OcrOnly Play Now
        assert_eq!(res.elements[2].element.ref_id, "@e3");
        assert_eq!(res.elements[2].provenance, ElementProvenance::OcrOnly);
        assert_eq!(res.elements[2].element.label, "Play Now");
        assert_eq!(res.elements[2].ocr_label.as_deref(), Some("Play Now"));
    }

    #[test]
    fn backfills_empty_ax_label_from_matched_ocr() {
        let ax = vec![make_ax(
            "   ",
            Some("custom.unlabeled.btn"),
            "button",
            Bounds {
                x: 40,
                y: 200,
                width: 120,
                height: 40,
            },
        )];
        let ocr = vec![make_ocr(
            "Submit",
            Bounds {
                x: 45,
                y: 204,
                width: 110,
                height: 32,
            },
            97.0,
        )];

        let res = fuse_ax_and_ocr(&ax, &ocr, &FusionOptions::default());
        assert_eq!(res.fused_count, 1);
        assert_eq!(res.elements[0].element.label, "Submit");
        assert_eq!(
            res.elements[0].element.identifier.as_deref(),
            Some("custom.unlabeled.btn")
        );
        assert_eq!(res.elements[0].element.role, "button");
    }

    #[test]
    fn respects_configurable_iou_threshold() {
        let ax = vec![make_ax(
            "Card",
            None,
            "button",
            Bounds {
                x: 0,
                y: 0,
                width: 100,
                height: 100,
            },
        )];
        // Overlap is 50x100 = 5000; union is 10000 + 10000 - 5000 = 15000 -> IoU = 0.3333
        let ocr = vec![make_ocr(
            "Half",
            Bounds {
                x: 50,
                y: 0,
                width: 100,
                height: 100,
            },
            90.0,
        )];

        // Default threshold 0.35 -> NOT fused (two separate elements)
        let strict = fuse_ax_and_ocr(&ax, &ocr, &FusionOptions::default());
        assert_eq!(strict.fused_count, 0);
        assert_eq!(strict.elements.len(), 2);

        // Lower threshold 0.30 -> fused
        let loose = fuse_ax_and_ocr(
            &ax,
            &ocr,
            &FusionOptions {
                iou_threshold: 0.30,
                ..Default::default()
            },
        );
        assert_eq!(loose.fused_count, 1);
        assert_eq!(loose.elements.len(), 1);
        assert_eq!(loose.elements[0].provenance, ElementProvenance::Fused);
    }

    #[test]
    fn optional_containment_matches_small_label_inside_wide_ax_button() {
        let ax = vec![make_ax(
            "Continue",
            Some("cta.btn"),
            "button",
            Bounds {
                x: 20,
                y: 500,
                width: 350,
                height: 56,
            },
        )];
        // Small centered text box inside wide button (IoU ~ 0.12, containment = 1.0)
        let ocr = vec![make_ocr(
            "Continue",
            Bounds {
                x: 150,
                y: 516,
                width: 90,
                height: 24,
            },
            95.0,
        )];

        let without_contain = fuse_ax_and_ocr(&ax, &ocr, &FusionOptions::default());
        assert_eq!(without_contain.elements.len(), 2);

        let with_contain = fuse_ax_and_ocr(
            &ax,
            &ocr,
            &FusionOptions {
                containment_threshold: Some(0.80),
                ..Default::default()
            },
        );
        assert_eq!(with_contain.elements.len(), 1);
        assert_eq!(with_contain.fused_count, 1);
        assert_eq!(
            with_contain.elements[0].element.identifier.as_deref(),
            Some("cta.btn")
        );
    }

    #[test]
    fn directional_containment_protects_inner_ocr_from_containers_and_tiny_ax_badges() {
        // 1. Large AX group container must NOT swallow distinct inner OCR buttons.
        let group = make_ax(
            "Container",
            None,
            "XCUIElementTypeGroup",
            Bounds {
                x: 0,
                y: 0,
                width: 1000,
                height: 800,
            },
        );
        let ocrs = vec![
            make_ocr(
                "Save",
                Bounds {
                    x: 40,
                    y: 100,
                    width: 120,
                    height: 40,
                },
                95.0,
            ),
            make_ocr(
                "Cancel",
                Bounds {
                    x: 200,
                    y: 100,
                    width: 120,
                    height: 40,
                },
                95.0,
            ),
            make_ocr(
                "Delete",
                Bounds {
                    x: 360,
                    y: 100,
                    width: 120,
                    height: 40,
                },
                95.0,
            ),
        ];
        let res = fuse_ax_and_ocr(
            &[group],
            &ocrs,
            &FusionOptions {
                containment_threshold: Some(0.75),
                ..Default::default()
            },
        );
        assert_eq!(res.ocr_only_count, 3);
        assert_eq!(res.fused_count, 0);

        // 2. Tiny 24x24 AX icon inside 400x40 OCR line must NOT swallow the OCR label.
        let tiny_ax = make_ax(
            "",
            None,
            "button",
            Bounds {
                x: 20,
                y: 108,
                width: 24,
                height: 24,
            },
        );
        let wide_ocr = make_ocr(
            "Appearance & Search",
            Bounds {
                x: 10,
                y: 100,
                width: 400,
                height: 40,
            },
            96.0,
        );
        let res2 = fuse_ax_and_ocr(
            &[tiny_ax],
            &[wide_ocr],
            &FusionOptions {
                containment_threshold: Some(0.75),
                ..Default::default()
            },
        );
        assert_eq!(res2.ocr_only_count, 1);
        assert_eq!(res2.elements.len(), 2);
    }

    #[test]
    fn backfills_multiline_ocr_switch_value_and_specific_role() {
        let card = make_ax(
            "",
            Some("wifi.row"),
            "other",
            Bounds {
                x: 20,
                y: 100,
                width: 320,
                height: 90,
            },
        );
        let line1 = make_ocr(
            "Wi-Fi",
            Bounds {
                x: 30,
                y: 106,
                width: 120,
                height: 32,
            },
            96.0,
        );
        let line2 = make_ocr(
            "Office-5G",
            Bounds {
                x: 30,
                y: 146,
                width: 160,
                height: 32,
            },
            94.0,
        );
        let res = fuse_ax_and_ocr(
            &[card],
            &[line1, line2],
            &FusionOptions {
                containment_threshold: Some(0.75),
                ..Default::default()
            },
        );
        assert_eq!(res.fused_count, 1);
        assert!(res.elements[0].element.label.contains("Wi-Fi"));
        assert!(res.elements[0].element.label.contains("Office-5G"));

        let sw_ax = make_ax(
            "VPN",
            Some("vpn.sw"),
            "other",
            Bounds {
                x: 300,
                y: 200,
                width: 60,
                height: 34,
            },
        );
        let mut sw_ocr = UiElement::new(
            "@o",
            "VPN (ON)",
            Bounds {
                x: 300,
                y: 200,
                width: 60,
                height: 34,
            },
            "switch",
            Some(93.0),
            "aether-ui",
        );
        sw_ocr.value = Some("on".to_string());
        let res2 = fuse_ax_and_ocr(&[sw_ax], &[sw_ocr], &FusionOptions::default());
        assert_eq!(res2.elements[0].element.value.as_deref(), Some("on"));
        assert_eq!(res2.elements[0].element.role, "switch");
    }
}
