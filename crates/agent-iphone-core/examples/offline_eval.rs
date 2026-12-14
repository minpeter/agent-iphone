//! Offline Vision + AX Fusion evaluation harness.
//!
//! Runs the production Rust `agent-iphone-vision` (`OnnxVisionEngine` when compiled with
//! `--features agent-iphone-vision/onnx`) + `enrich_vision_elements_with_ax` pipeline over
//! a collected dataset directory (`<dataset_dir>/samples/*/`) with zero live device needed.
//!
//! Usage:
//!   cargo +stable run --release --features agent-iphone-vision/onnx \
//!     -p agent-iphone-core --example offline_eval -- \
//!     ~/.local/share/agent-iphone/datasets/ios-ui-v1

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use agent_iphone_core::{
    AxScreen, ElementsMode, OcrOptions, UiElement, enrich_vision_elements_with_ax,
};
use agent_iphone_vision::extract_elements;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct GtClean {
    image_width: u32,
    image_height: u32,
    mean_luma: f64,
    elements: Vec<GtElement>,
}

#[derive(Debug, Deserialize)]
struct GtElement {
    #[allow(dead_code)]
    role: String,
    #[allow(dead_code)]
    label: String,
    box_: [f64; 4],
}

#[derive(Debug, Deserialize)]
struct SampleMeta {
    sample_id: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    form_factor: String,
    #[serde(default)]
    theme: String,
    #[serde(default)]
    app_bundle: String,
}

#[derive(Debug, Serialize)]
struct ModeMetrics {
    gt_count: usize,
    pred_total: usize,
    pred_interactive: usize,
    unlabeled_icon_count: usize,
    matched_iou30: usize,
    matched_iou50: usize,
    recall_iou30: f64,
    recall_iou50: f64,
    precision_iou30: f64,
    f1_iou30: f64,
}

#[derive(Debug, Serialize)]
struct SampleEval {
    sample_id: String,
    source: String,
    form_factor: String,
    theme: String,
    app_bundle: String,
    engine: String,
    mean_luma: f64,
    vision_ms: f64,
    vision_only: ModeMetrics,
    vision_plus_ax: ModeMetrics,
}

#[derive(Debug, Default, Serialize)]
struct GroupSummary {
    samples: usize,
    gt_total: usize,
    vision_recall_iou30: f64,
    vision_recall_iou50: f64,
    vision_precision_iou30: f64,
    vision_unlabeled_icons: usize,
    fused_recall_iou30: f64,
    fused_recall_iou50: f64,
    fused_precision_iou30: f64,
    fused_unlabeled_icons: usize,
    latency_p50_ms: f64,
    latency_p95_ms: f64,
}

#[derive(Debug, Serialize)]
struct EvalReport {
    dataset_dir: String,
    total_samples: usize,
    overall: GroupSummary,
    by_form_factor: BTreeMap<String, GroupSummary>,
    by_theme: BTreeMap<String, GroupSummary>,
    samples: Vec<SampleEval>,
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = ((a[2] - a[0]) * (a[3] - a[1])).max(1.0);
    let ba = ((b[2] - b[0]) * (b[3] - b[1])).max(1.0);
    inter / (aa + ba - inter).max(1.0)
}

fn is_unlabeled_icon(el: &UiElement) -> bool {
    let t = el.label.trim();
    t.is_empty() || t.eq_ignore_ascii_case("ICON")
}

fn is_interactive_pred(el: &UiElement) -> bool {
    matches!(
        el.role.as_str(),
        "button"
            | "link"
            | "tab"
            | "switch"
            | "toggle"
            | "checkbox"
            | "textfield"
            | "slider"
            | "icon"
    )
}

fn eval_predictions(gt: &[GtElement], preds: &[UiElement]) -> ModeMetrics {
    let pred_boxes: Vec<[f64; 4]> = preds
        .iter()
        .map(|p| {
            let x1 = f64::from(p.bounds.x);
            let y1 = f64::from(p.bounds.y);
            [
                x1,
                y1,
                x1 + f64::from(p.bounds.width),
                y1 + f64::from(p.bounds.height),
            ]
        })
        .collect();

    // Greedy 1-to-1 matching at IoU 0.30 and 0.50 (considering any predicted box that hits GT)
    let match_at = |thresh: f64| -> usize {
        let mut used = vec![false; pred_boxes.len()];
        let mut matched = 0usize;
        for g in gt {
            let mut best_j: Option<usize> = None;
            let mut best_score = thresh;
            for (j, &pb) in pred_boxes.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let iou = box_iou(g.box_, pb);
                // Also count when a predicted box's center is cleanly inside GT and covers >= 20%
                let pcx = (pb[0] + pb[2]) * 0.5;
                let pcy = (pb[1] + pb[3]) * 0.5;
                let center_hit =
                    pcx >= g.box_[0] && pcx <= g.box_[2] && pcy >= g.box_[1] && pcy <= g.box_[3];
                let score = if center_hit && thresh <= 0.30 {
                    iou.max(0.30)
                } else {
                    iou
                };
                if score >= best_score {
                    best_score = score;
                    best_j = Some(j);
                }
            }
            if let Some(j) = best_j {
                used[j] = true;
                matched += 1;
            }
        }
        matched
    };

    let matched30 = match_at(0.30);
    let matched50 = match_at(0.50);
    let gt_count = gt.len();
    let pred_total = preds.len();
    let pred_interactive = preds.iter().filter(|p| is_interactive_pred(p)).count();
    let unlabeled_icon_count = preds.iter().filter(|p| is_unlabeled_icon(p)).count();

    let recall30 = if gt_count > 0 {
        matched30 as f64 / gt_count as f64
    } else {
        1.0
    };
    let recall50 = if gt_count > 0 {
        matched50 as f64 / gt_count as f64
    } else {
        1.0
    };
    let precision30 = if pred_total > 0 {
        matched30 as f64 / pred_total as f64
    } else {
        0.0
    };
    let f1_30 = if recall30 + precision30 > 0.0 {
        2.0 * recall30 * precision30 / (recall30 + precision30)
    } else {
        0.0
    };

    ModeMetrics {
        gt_count,
        pred_total,
        pred_interactive,
        unlabeled_icon_count,
        matched_iou30: matched30,
        matched_iou50: matched50,
        recall_iou30: (recall30 * 1000.0).round() / 10.0,
        recall_iou50: (recall50 * 1000.0).round() / 10.0,
        precision_iou30: (precision30 * 1000.0).round() / 10.0,
        f1_iou30: (f1_30 * 1000.0).round() / 10.0,
    }
}

fn summarize(rows: &[&SampleEval]) -> GroupSummary {
    if rows.is_empty() {
        return GroupSummary::default();
    }
    let gt_total: usize = rows.iter().map(|r| r.vision_only.gt_count).sum();
    let v_m30: usize = rows.iter().map(|r| r.vision_only.matched_iou30).sum();
    let v_m50: usize = rows.iter().map(|r| r.vision_only.matched_iou50).sum();
    let v_pred: usize = rows.iter().map(|r| r.vision_only.pred_total).sum();
    let v_unlab: usize = rows
        .iter()
        .map(|r| r.vision_only.unlabeled_icon_count)
        .sum();

    let f_m30: usize = rows.iter().map(|r| r.vision_plus_ax.matched_iou30).sum();
    let f_m50: usize = rows.iter().map(|r| r.vision_plus_ax.matched_iou50).sum();
    let f_pred: usize = rows.iter().map(|r| r.vision_plus_ax.pred_total).sum();
    let f_unlab: usize = rows
        .iter()
        .map(|r| r.vision_plus_ax.unlabeled_icon_count)
        .sum();

    let mut lats: Vec<f64> = rows.iter().map(|r| r.vision_ms).collect();
    lats.sort_by(|a, b| a.total_cmp(b));
    let p50 = lats[lats.len() / 2];
    let p95 = lats[((lats.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(lats.len() - 1)];

    let pct = |num: usize, den: usize| -> f64 {
        if den == 0 {
            0.0
        } else {
            ((num as f64 / den as f64) * 1000.0).round() / 10.0
        }
    };

    GroupSummary {
        samples: rows.len(),
        gt_total,
        vision_recall_iou30: pct(v_m30, gt_total),
        vision_recall_iou50: pct(v_m50, gt_total),
        vision_precision_iou30: pct(v_m30, v_pred),
        vision_unlabeled_icons: v_unlab,
        fused_recall_iou30: pct(f_m30, gt_total),
        fused_recall_iou50: pct(f_m50, gt_total),
        fused_precision_iou30: pct(f_m30, f_pred),
        fused_unlabeled_icons: f_unlab,
        latency_p50_ms: (p50 * 10.0).round() / 10.0,
        latency_p95_ms: (p95 * 10.0).round() / 10.0,
    }
}

fn load_gt(path: &Path) -> Result<GtClean, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let image_width = val["image_width"].as_u64().unwrap_or(0) as u32;
    let image_height = val["image_height"].as_u64().unwrap_or(0) as u32;
    let mean_luma = val["mean_luma"].as_f64().unwrap_or(0.0);
    let mut elements = Vec::new();
    if let Some(arr) = val["elements"].as_array() {
        for item in arr {
            let b = item["box"].as_array();
            if let Some(b) = b
                && b.len() == 4
            {
                elements.push(GtElement {
                    role: item["role"].as_str().unwrap_or("button").to_string(),
                    label: item["label"].as_str().unwrap_or("").to_string(),
                    box_: [
                        b[0].as_f64().unwrap_or(0.0),
                        b[1].as_f64().unwrap_or(0.0),
                        b[2].as_f64().unwrap_or(0.0),
                        b[3].as_f64().unwrap_or(0.0),
                    ],
                });
            }
        }
    }
    Ok(GtClean {
        image_width,
        image_height,
        mean_luma,
        elements,
    })
}

fn main() {
    let dataset_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string()))
                .join(".local/share/agent-iphone/datasets/ios-ui-v1")
        });

    let samples_root = dataset_dir.join("samples");
    let mut sample_dirs: Vec<PathBuf> = std::fs::read_dir(&samples_root)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", samples_root.display()))
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| p.is_dir() && p.join("raw.png").exists() && p.join("gt_clean.json").exists())
        .collect();
    sample_dirs.sort();

    if sample_dirs.is_empty() {
        eprintln!("No valid samples found in {}", samples_root.display());
        std::process::exit(1);
    }

    let ocr_opts = OcrOptions::default();
    let mut results: Vec<SampleEval> = Vec::with_capacity(sample_dirs.len());

    for dir in &sample_dirs {
        let meta: SampleMeta = std::fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| SampleMeta {
                sample_id: dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string(),
                source: "unknown".to_string(),
                form_factor: "unknown".to_string(),
                theme: "unknown".to_string(),
                app_bundle: "unknown".to_string(),
            });

        let gt = match load_gt(&dir.join("gt_clean.json")) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[skip] {}: {e}", meta.sample_id);
                continue;
            }
        };
        let png_bytes = match std::fs::read(dir.join("raw.png")) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[skip] {}: {e}", meta.sample_id);
                continue;
            }
        };
        let ax_screen: Option<AxScreen> = std::fs::read_to_string(dir.join("ax_normalized.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());

        let t0 = Instant::now();
        let (vision_els, engine) =
            match extract_elements(&png_bytes, ElementsMode::Vision, &ocr_opts) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("[error] {}: {e}", meta.sample_id);
                    continue;
                }
            };
        let vision_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let vision_only = eval_predictions(&gt.elements, &vision_els);

        let mut fused_els = vision_els;
        if let Some(ref ax) = ax_screen {
            enrich_vision_elements_with_ax(
                &mut fused_els,
                ax,
                gt.image_width,
                gt.image_height,
                None,
            );
        }
        let vision_plus_ax = eval_predictions(&gt.elements, &fused_els);

        println!(
            "[eval] {:<32} ({:<6}/{:<5}) gt={:<3} | vision R@30={:>5.1}% R@50={:>5.1}% unlab={:<2} | +AX R@30={:>5.1}% R@50={:>5.1}% | {:>6.0}ms",
            meta.sample_id,
            meta.form_factor,
            meta.theme,
            gt.elements.len(),
            vision_only.recall_iou30,
            vision_only.recall_iou50,
            vision_only.unlabeled_icon_count,
            vision_plus_ax.recall_iou30,
            vision_plus_ax.recall_iou50,
            vision_ms,
        );

        results.push(SampleEval {
            sample_id: meta.sample_id,
            source: meta.source,
            form_factor: meta.form_factor,
            theme: meta.theme,
            app_bundle: meta.app_bundle,
            engine: engine.to_string(),
            mean_luma: gt.mean_luma,
            vision_ms: (vision_ms * 10.0).round() / 10.0,
            vision_only,
            vision_plus_ax,
        });
    }

    let refs: Vec<&SampleEval> = results.iter().collect();
    let overall = summarize(&refs);

    let mut by_form_factor: BTreeMap<String, GroupSummary> = BTreeMap::new();
    let mut ff_groups: BTreeMap<String, Vec<&SampleEval>> = BTreeMap::new();
    for r in &results {
        ff_groups.entry(r.form_factor.clone()).or_default().push(r);
    }
    for (k, v) in ff_groups {
        by_form_factor.insert(k, summarize(&v));
    }

    let mut by_theme: BTreeMap<String, GroupSummary> = BTreeMap::new();
    let mut th_groups: BTreeMap<String, Vec<&SampleEval>> = BTreeMap::new();
    for r in &results {
        th_groups.entry(r.theme.clone()).or_default().push(r);
    }
    for (k, v) in th_groups {
        by_theme.insert(k, summarize(&v));
    }

    let report = EvalReport {
        dataset_dir: dataset_dir.display().to_string(),
        total_samples: results.len(),
        overall,
        by_form_factor,
        by_theme,
        samples: results,
    };

    let out_path = dataset_dir.join("eval_baseline.json");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
        .expect("failed to write eval_baseline.json");

    println!(
        "\n=== OFFLINE EVAL SUMMARY ({} samples) ===",
        report.total_samples
    );
    println!(
        "OVERALL | gt={} | Vision-only R@30={:.1}% R@50={:.1}% (unlab={}) | +AX R@30={:.1}% R@50={:.1}% (unlab={}) | p50={:.0}ms p95={:.0}ms",
        report.overall.gt_total,
        report.overall.vision_recall_iou30,
        report.overall.vision_recall_iou50,
        report.overall.vision_unlabeled_icons,
        report.overall.fused_recall_iou30,
        report.overall.fused_recall_iou50,
        report.overall.fused_unlabeled_icons,
        report.overall.latency_p50_ms,
        report.overall.latency_p95_ms,
    );
    for (k, g) in &report.by_form_factor {
        println!(
            "  form={:<6} (n={:<2}) | Vision R@30={:.1}% R@50={:.1}% | +AX R@30={:.1}% R@50={:.1}% | p50={:.0}ms",
            k,
            g.samples,
            g.vision_recall_iou30,
            g.vision_recall_iou50,
            g.fused_recall_iou30,
            g.fused_recall_iou50,
            g.latency_p50_ms
        );
    }
    for (k, g) in &report.by_theme {
        println!(
            "  theme={:<5} (n={:<2}) | Vision R@30={:.1}% R@50={:.1}% | +AX R@30={:.1}% R@50={:.1}% | p50={:.0}ms",
            k,
            g.samples,
            g.vision_recall_iou30,
            g.vision_recall_iou50,
            g.fused_recall_iou30,
            g.fused_recall_iou50,
            g.latency_p50_ms
        );
    }
    println!("Saved report: {}", out_path.display());
}
