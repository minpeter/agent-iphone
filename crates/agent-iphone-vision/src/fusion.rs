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

/// Configuration for [`fuse_ax_and_ocr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionOptions {
    /// Minimum Intersection-over-Union to treat an OCR box as matching an AX element.
    /// Defaults to [`DEFAULT_FUSION_IOU_THRESHOLD`] (`0.35`).
    pub iou_threshold: f64,
    /// Optional containment threshold (`inter_area / min(ax_area, ocr_area)`).
    /// When `Some(t)`, an OCR box heavily contained inside an AX element (e.g. a small
    /// text label inside a wide button) is also matched if its containment ratio `>= t`.
    pub containment_threshold: Option<f64>,
    /// Backfill empty or whitespace-only AX labels from the matched OCR label (default `true`).
    pub backfill_empty_ax_label: bool,
    /// Vertical row-band tolerance in pixels for reading-order sorting (default `16`).
    pub row_band_px: i32,
}

impl Default for FusionOptions {
    fn default() -> Self {
        Self {
            iou_threshold: DEFAULT_FUSION_IOU_THRESHOLD,
            containment_threshold: None,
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

fn containment_ratio(a: &Bounds, b: &Bounds) -> f64 {
    let ax2 = a.x + a.width;
    let ay2 = a.y + a.height;
    let bx2 = b.x + b.width;
    let by2 = b.y + b.height;
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0) as f64;
    let ih = (iy2 - iy1).max(0) as f64;
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.width.max(0) as f64) * (a.height.max(0) as f64);
    let area_b = (b.width.max(0) as f64) * (b.height.max(0) as f64);
    let min_area = area_a.min(area_b);
    if min_area > 0.0 {
        inter / min_area
    } else {
        0.0
    }
}

/// Fuse Accessibility (`ax_elements`) and OCR (`ocr_elements`) detections into a single
/// deduplicated, reading-order-sorted `@e1..@eN` list with provenance metadata.
///
/// Matching rules:
/// - Each OCR element is compared against all AX elements by IoU (and optional containment).
/// - If the best AX match meets `options.iou_threshold` (or `containment_threshold`), the OCR
///   box is deduplicated into that AX element:
///   - AX `role`, `identifier`, `value`, `bounds`, and `center` are preserved.
///   - AX `label` is preserved when non-empty; if empty and `backfill_empty_ax_label` is true,
///     the OCR label is adopted.
///   - Provenance becomes [`ElementProvenance::Fused`] and `source` becomes `"ax+ocr"`.
/// - Unmatched AX elements keep [`ElementProvenance::AxOnly`].
/// - Unmatched OCR elements are appended with [`ElementProvenance::OcrOnly`].
/// - All elements are sorted in reading order and renumbered `@e1..@eN`.
pub fn fuse_ax_and_ocr(
    ax_elements: &[UiElement],
    ocr_elements: &[UiElement],
    options: &FusionOptions,
) -> FusionResult {
    let iou_thresh = options.iou_threshold.clamp(0.0, 1.0);

    // Track per-AX best matched OCR info: (best_iou, ocr_label, ocr_confidence).
    let mut ax_matches: Vec<Option<(f64, String, Option<f64>)>> = vec![None; ax_elements.len()];
    let mut unmatched_ocr: Vec<FusedElement> = Vec::new();

    for ocr in ocr_elements {
        let mut best_ax: Option<(usize, f64, f64)> = None;
        for (ax_idx, ax) in ax_elements.iter().enumerate() {
            let iou = ax.bounds.iou(&ocr.bounds);
            let matched_by_iou = iou >= iou_thresh;
            let matched_by_contain = options
                .containment_threshold
                .is_some_and(|ct| containment_ratio(&ax.bounds, &ocr.bounds) >= ct);

            if !matched_by_iou && !matched_by_contain {
                continue;
            }
            let contain = containment_ratio(&ax.bounds, &ocr.bounds);
            let is_better = best_ax.is_none_or(|(_, best_iou, best_contain)| {
                iou > best_iou || ((iou - best_iou).abs() < 1e-9 && contain > best_contain)
            });
            if is_better {
                best_ax = Some((ax_idx, iou, contain));
            }
        }

        if let Some((ax_idx, iou, _)) = best_ax {
            let replace = ax_matches[ax_idx]
                .as_ref()
                .is_none_or(|(prev_iou, prev_lbl, _)| {
                    iou > *prev_iou || (prev_lbl.trim().is_empty() && !ocr.label.trim().is_empty())
                });
            if replace {
                ax_matches[ax_idx] = Some((iou, ocr.label.clone(), ocr.confidence));
            }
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

    let mut combined: Vec<FusedElement> = Vec::with_capacity(ax_elements.len() + unmatched_ocr.len());

    for (ax, matched) in ax_elements.iter().zip(ax_matches) {
        let mut el = ax.clone();
        if let Some((iou, ocr_lbl, ocr_conf)) = matched {
            if options.backfill_empty_ax_label
                && el.label.trim().is_empty()
                && !ocr_lbl.trim().is_empty()
            {
                el.label = ocr_lbl.clone();
            }
            if el.confidence.is_none() {
                el.confidence = ocr_conf;
            }
            el.source = "ax+ocr".to_string();
            combined.push(FusedElement {
                element: el,
                provenance: ElementProvenance::Fused,
                matched_iou: Some((iou * 10_000.0).round() / 10_000.0),
                ocr_label: Some(ocr_lbl),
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
                Bounds { x: 20, y: 100, width: 200, height: 44 },
            ),
            make_ax(
                "Bluetooth",
                Some("bt.cell"),
                "button",
                Bounds { x: 20, y: 160, width: 200, height: 44 },
            ),
        ];
        let ocr = vec![
            // Overlaps Wi-Fi with high IoU (> 0.35)
            make_ocr("Wi-Fi", Bounds { x: 24, y: 104, width: 180, height: 36 }, 94.0),
            // Non-overlapping WebView/game button (OCR-only)
            make_ocr("Play Now", Bounds { x: 80, y: 420, width: 140, height: 48 }, 91.5),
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
        assert_eq!(res.elements[0].element.identifier.as_deref(), Some("wifi.cell"));
        assert_eq!(res.elements[0].element.source, "ax+ocr");
        assert!(res.elements[0].matched_iou.unwrap() >= DEFAULT_FUSION_IOU_THRESHOLD);

        // @e2: AxOnly Bluetooth
        assert_eq!(res.elements[1].element.ref_id, "@e2");
        assert_eq!(res.elements[1].provenance, ElementProvenance::AxOnly);
        assert_eq!(res.elements[1].element.identifier.as_deref(), Some("bt.cell"));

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
            Bounds { x: 40, y: 200, width: 120, height: 40 },
        )];
        let ocr = vec![make_ocr(
            "Submit",
            Bounds { x: 45, y: 204, width: 110, height: 32 },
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
            Bounds { x: 0, y: 0, width: 100, height: 100 },
        )];
        // Overlap is 50x100 = 5000; union is 10000 + 10000 - 5000 = 15000 -> IoU = 0.3333
        let ocr = vec![make_ocr(
            "Half",
            Bounds { x: 50, y: 0, width: 100, height: 100 },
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
            Bounds { x: 20, y: 500, width: 350, height: 56 },
        )];
        // Small centered text box inside wide button (IoU ~ 0.12, containment = 1.0)
        let ocr = vec![make_ocr(
            "Continue",
            Bounds { x: 150, y: 516, width: 90, height: 24 },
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
        assert_eq!(with_contain.elements[0].element.identifier.as_deref(), Some("cta.btn"));
    }
}
