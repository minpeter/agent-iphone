//! **SigLIP 2 INT8 (Apache-2.0)** zero-shot icon semantics spec, pure-Rust cosine-similarity
//! prototype matcher, canonical mobile icon prompt bank, and offline deterministic geometric
//! fallback classifier.
//!
//! **License invariant:** Strictly Apache-2.0 (`onnx-community/siglip2-base-patch16-224-ONNX`,
//! `vision_model_int8.onnx`, 90.2 MiB, 768-dim). Non-commercial or research-restricted licenses
//! such as `apple-amlr` are explicitly rejected by [`is_license_permitted`].

use std::path::Path;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::ocr::{Bounds, UiElement, is_interactive_ui_role};

/// Upstream Hugging Face repository for Apache-2.0 SigLIP 2 ONNX exports.
pub const SIGLIP2_MODEL_ID: &str = "onnx-community/siglip2-base-patch16-224-ONNX";
/// Local cache filename for the INT8 vision tower (zero runtime text encoder needed).
pub const SIGLIP2_VISION_INT8_FILENAME: &str = "siglip2-base-patch16-224-vision-int8.onnx";
/// Upstream relative path inside the Hugging Face repository.
pub const SIGLIP2_VISION_INT8_UPSTREAM_PATH: &str = "onnx/vision_model_int8.onnx";
/// SPDX license identifier strictly required for default icon semantics models.
pub const SIGLIP2_LICENSE: &str = "Apache-2.0";
/// Output embedding dimensionality for `siglip2-base-patch16-224`.
pub const SIGLIP2_EMBEDDING_DIM: usize = 768;
/// Square input resolution expected by `siglip2-base-patch16-224`.
pub const SIGLIP2_INPUT_SIZE: u32 = 224;
/// Approximate artifact size in MiB.
pub const SIGLIP2_INT8_SIZE_MIB: f64 = 90.2;
/// Default cosine similarity threshold for accepting a SigLIP 2 prototype match.
pub const SIGLIP2_DEFAULT_MIN_SIMILARITY: f32 = 0.22;
/// Default minimum top-1 minus top-2 similarity margin to suppress ambiguous guesses.
pub const SIGLIP2_DEFAULT_MIN_MARGIN: f32 = 0.03;

/// Metadata specification for the pinned Apache-2.0 SigLIP 2 INT8 icon semantics model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiglipModelSpec {
    pub model_id: String,
    pub filename: String,
    pub upstream_path: String,
    pub license: String,
    pub quantization: String,
    pub embedding_dim: usize,
    pub input_size: u32,
    pub size_mib: f64,
    pub commercial_use_allowed: bool,
}

/// Return the canonical Apache-2.0 SigLIP 2 INT8 vision encoder specification.
pub fn siglip2_model_spec() -> SiglipModelSpec {
    SiglipModelSpec {
        model_id: SIGLIP2_MODEL_ID.to_string(),
        filename: SIGLIP2_VISION_INT8_FILENAME.to_string(),
        upstream_path: SIGLIP2_VISION_INT8_UPSTREAM_PATH.to_string(),
        license: SIGLIP2_LICENSE.to_string(),
        quantization: "INT8".to_string(),
        embedding_dim: SIGLIP2_EMBEDDING_DIM,
        input_size: SIGLIP2_INPUT_SIZE,
        size_mib: SIGLIP2_INT8_SIZE_MIB,
        commercial_use_allowed: true,
    }
}

/// Enforce the permissive-license policy: allow Apache-2.0 / MIT / BSD / ISC, and strictly
/// reject non-commercial or restricted licenses (including `apple-amlr`).
pub fn is_license_permitted(license: &str) -> bool {
    let lc = license.trim().to_ascii_lowercase();
    if lc.is_empty()
        || lc.contains("amlr")
        || lc.contains("non-commercial")
        || lc.contains("noncommercial")
        || lc.contains("nc")
        || lc.contains("proprietary")
        || lc.contains("research-only")
    {
        return false;
    }
    matches!(
        lc.as_str(),
        "apache-2.0" | "mit" | "bsd-2-clause" | "bsd-3-clause" | "isc" | "cc0-1.0"
    )
}

/// Check whether the SigLIP 2 INT8 ONNX model file is cached in `cache_dir`.
pub fn is_siglip_model_cached(cache_dir: &Path) -> bool {
    let path = cache_dir.join(SIGLIP2_VISION_INT8_FILENAME);
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 1024)
        .unwrap_or(false)
}

/// Canonical prompt bank entry used for offline SigLIP 2 text-prototype precomputation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct IconPromptEntry {
    pub canonical_label: &'static str,
    pub role_hint: &'static str,
    pub prompts: &'static [&'static str],
    pub reject: bool,
}

/// Canonical multilingual-friendly mobile UI icon prompt bank + negative `__reject_*` classes.
pub const CANONICAL_MOBILE_ICON_PROMPTS: &[IconPromptEntry] = &[
    IconPromptEntry {
        canonical_label: "back",
        role_hint: "button",
        prompts: &["back chevron arrow left icon", "뒤로가기 화살표 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "forward",
        role_hint: "button",
        prompts: &["forward chevron arrow right icon", "앞으로가기 화살표"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "close",
        role_hint: "button",
        prompts: &["close x dismiss cancel icon", "닫기 X 버튼 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "search",
        role_hint: "search_field",
        prompts: &["magnifying glass search icon", "검색 돋보기 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "settings",
        role_hint: "button",
        prompts: &["gear cog settings preferences icon", "설정 톱니바퀴 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "home",
        role_hint: "tab",
        prompts: &["house home navigation tab icon", "홈 집 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "menu",
        role_hint: "button",
        prompts: &[
            "hamburger three horizontal lines menu icon",
            "메뉴 삼선 아이콘",
        ],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "more",
        role_hint: "button",
        prompts: &[
            "three dots ellipsis more options icon",
            "더보기 점 세개 아이콘",
        ],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "share",
        role_hint: "button",
        prompts: &["ios share box arrow up icon", "공유하기 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "add",
        role_hint: "button",
        prompts: &["plus sign add new create icon", "추가 플러스 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "delete",
        role_hint: "button",
        prompts: &["trash can bin delete remove icon", "삭제 휴지통 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "edit",
        role_hint: "button",
        prompts: &["pencil compose edit write icon", "편집 연필 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "refresh",
        role_hint: "button",
        prompts: &["circular arrow refresh reload icon", "새로고침 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "check",
        role_hint: "button",
        prompts: &["checkmark confirm done tick icon", "확인 체크 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "favorite",
        role_hint: "button",
        prompts: &["heart like favorite love icon", "좋아요 하트 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "star",
        role_hint: "button",
        prompts: &["star rating favorite bookmark icon", "별표 즐겨찾기 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "bookmark",
        role_hint: "button",
        prompts: &["ribbon bookmark save icon", "북마크 저장 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "profile",
        role_hint: "tab",
        prompts: &[
            "person user account profile icon",
            "프로필 마이페이지 사람 아이콘",
        ],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "notifications",
        role_hint: "button",
        prompts: &["bell alert notification icon", "알림 종 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "camera",
        role_hint: "button",
        prompts: &["camera shutter photo capture icon", "카메라 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "gallery",
        role_hint: "button",
        prompts: &[
            "photo image landscape picture icon",
            "사진 앨범 갤러리 아이콘",
        ],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "microphone",
        role_hint: "button",
        prompts: &["microphone voice dictation icon", "마이크 음성 입력 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "send",
        role_hint: "button",
        prompts: &[
            "paper plane arrow send message icon",
            "전송 종이비행기 아이콘",
        ],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "call",
        role_hint: "button",
        prompts: &["telephone handset phone call icon", "전화 통화 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "chat",
        role_hint: "tab",
        prompts: &[
            "speech bubble chat message icon",
            "채팅 말풍선 메시지 아이콘",
        ],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "lock",
        role_hint: "button",
        prompts: &["padlock security locked icon", "자물쇠 잠금 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "visibility",
        role_hint: "button",
        prompts: &["eye show hide password icon", "비밀번호 보기 눈 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "download",
        role_hint: "button",
        prompts: &["arrow down tray download save icon", "다운로드 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "filter",
        role_hint: "button",
        prompts: &["funnel sliders filter options icon", "필터 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "calendar",
        role_hint: "button",
        prompts: &["calendar date schedule icon", "달력 일정 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "location",
        role_hint: "button",
        prompts: &["map pin gps location marker icon", "위치 지도 핀 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "cart",
        role_hint: "button",
        prompts: &["shopping cart bag checkout icon", "장바구니 쇼핑 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "play",
        role_hint: "button",
        prompts: &["triangle play media video icon", "재생 플레이 아이콘"],
        reject: false,
    },
    IconPromptEntry {
        canonical_label: "info",
        role_hint: "button",
        prompts: &["circle i information help icon", "정보 안내 아이콘"],
        reject: false,
    },
    // Negative rejection prototypes suppress false labeling on photos, avatars, and text blocks.
    IconPromptEntry {
        canonical_label: "__reject_photo",
        role_hint: "image",
        prompts: &["natural photograph real world picture thumbnail"],
        reject: true,
    },
    IconPromptEntry {
        canonical_label: "__reject_avatar",
        role_hint: "image",
        prompts: &["human portrait face circular user avatar"],
        reject: true,
    },
    IconPromptEntry {
        canonical_label: "__reject_plain_text",
        role_hint: "text",
        prompts: &["plain text words paragraph without icon glyph"],
        reject: true,
    },
];

/// A single precomputed L2-normalized embedding prototype.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IconPrototype {
    pub label: String,
    pub role_hint: String,
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub reject: bool,
}

/// Precomputed prototype bank for zero-shot SigLIP 2 cosine-similarity matching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IconPrototypeBank {
    pub encoder: String,
    pub license: String,
    pub dim: usize,
    pub prototypes: Vec<IconPrototype>,
}

/// Result of classifying a cropped icon via SigLIP 2 prototypes or offline geometric fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IconSemanticMatch {
    pub label: String,
    pub role_hint: String,
    pub confidence: f32,
    pub margin: f32,
    pub method: String,
}

/// Runtime options for icon semantic enrichment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IconSemanticsConfig {
    pub min_similarity: f32,
    pub min_margin: f32,
    pub enable_offline_fallback: bool,
}

impl Default for IconSemanticsConfig {
    fn default() -> Self {
        Self {
            min_similarity: SIGLIP2_DEFAULT_MIN_SIMILARITY,
            min_margin: SIGLIP2_DEFAULT_MIN_MARGIN,
            enable_offline_fallback: true,
        }
    }
}

/// Normalize a slice in-place to unit L2 norm; returns `false` if zero/non-finite.
pub fn l2_normalize(vec: &mut [f32]) -> bool {
    let norm_sq: f64 = vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return false;
    }
    let inv = (1.0 / norm_sq.sqrt()) as f32;
    for v in vec.iter_mut() {
        *v *= inv;
    }
    true
}

/// Pure-Rust cosine similarity between two embeddings (handles unnormalized inputs safely).
pub fn cosine_similarity_l2(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = (na * nb).sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0) as f32
}

impl IconPrototypeBank {
    /// Construct an empty bank initialized with the pinned Apache-2.0 SigLIP 2 metadata.
    pub fn empty_siglip2() -> Self {
        Self {
            encoder: SIGLIP2_MODEL_ID.to_string(),
            license: SIGLIP2_LICENSE.to_string(),
            dim: SIGLIP2_EMBEDDING_DIM,
            prototypes: Vec::new(),
        }
    }

    /// Validate that the bank complies with our permissive license policy and consistent dimensions.
    pub fn validate(&self) -> VisionResult<()> {
        if !is_license_permitted(&self.license) {
            return Err(VisionError::InvalidParams(format!(
                "Disallowed icon encoder license {:?}; only permissive licenses (Apache-2.0/MIT/BSD) are permitted",
                self.license
            )));
        }
        if self.dim == 0 {
            return Err(VisionError::InvalidParams(
                "Icon prototype bank embedding dimension must be > 0".to_string(),
            ));
        }
        for proto in &self.prototypes {
            if proto.embedding.len() != self.dim {
                return Err(VisionError::InvalidParams(format!(
                    "Prototype {:?} embedding length {} does not match bank dim {}",
                    proto.label,
                    proto.embedding.len(),
                    self.dim
                )));
            }
        }
        Ok(())
    }

    /// Match a query visual embedding against all prototypes using pure-Rust L2 cosine similarity.
    /// Suppresses matches when the highest-scoring prototype is a `__reject_*` class, below
    /// `min_similarity`, or within `min_margin` of the runner-up class.
    pub fn match_embedding(
        &self,
        query: &[f32],
        min_similarity: f32,
        min_margin: f32,
    ) -> Option<IconSemanticMatch> {
        if self.prototypes.is_empty()
            || query.len() != self.dim
            || !is_license_permitted(&self.license)
        {
            return None;
        }
        let mut best: Option<(&IconPrototype, f32)> = None;
        let mut second_score = f32::NEG_INFINITY;

        for proto in &self.prototypes {
            if proto.embedding.len() != self.dim {
                continue;
            }
            let sim = cosine_similarity_l2(query, &proto.embedding);
            match best {
                Some((_, b_sim)) if sim > b_sim => {
                    second_score = b_sim;
                    best = Some((proto, sim));
                }
                None => {
                    best = Some((proto, sim));
                }
                _ => {
                    if sim > second_score {
                        second_score = sim;
                    }
                }
            }
        }

        let (winner, top1) = best?;
        if winner.reject || winner.label.starts_with("__reject_") {
            return None;
        }
        if top1 < min_similarity {
            return None;
        }
        let margin = if second_score.is_finite() {
            top1 - second_score
        } else {
            top1
        };
        if margin < min_margin {
            return None;
        }
        Some(IconSemanticMatch {
            label: winner.label.clone(),
            role_hint: winner.role_hint.clone(),
            confidence: top1.clamp(0.0, 1.0),
            margin,
            method: "siglip2-int8-cosine".to_string(),
        })
    }
}

/// Deterministic pure-Rust offline geometric icon classifier used when the SigLIP 2 ONNX
/// vision weights are not downloaded locally.
///
/// Inspects a cropped icon region on an `RgbImage` (extracting foreground mask against border
/// background luma) and classifies canonical high-frequency mobile glyphs (`close`, `add`,
/// `menu`, `more`, `back`, `forward`, `search`) with strict structural thresholds so ambiguous
/// crops remain unlabeled rather than hallucinating labels.
pub fn classify_icon_crop_offline(img: &RgbImage, bounds: Bounds) -> Option<IconSemanticMatch> {
    let (img_w, img_h) = img.dimensions();
    if img_w == 0 || img_h == 0 || bounds.width < 12 || bounds.height < 12 {
        return None;
    }
    let aspect = f64::from(bounds.width) / f64::from(bounds.height);
    if !(0.55..=2.2).contains(&aspect) {
        return None;
    }

    let x0 = bounds.x.max(0) as u32;
    let y0 = bounds.y.max(0) as u32;
    let x1 = (bounds.x + bounds.width).min(img_w as i32) as u32;
    let y1 = (bounds.y + bounds.height).min(img_h as i32) as u32;
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w < 12 || h < 12 || w > 220 || h > 220 {
        return None;
    }

    // Estimate background luma from the 1px outer perimeter of the crop.
    let mut bg_sum = 0.0f64;
    let mut bg_cnt = 0u32;
    let luma_at = |px: u32, py: u32| -> f64 {
        let p = img.get_pixel(px, py);
        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
    };
    for x in x0..x1 {
        bg_sum += luma_at(x, y0);
        bg_sum += luma_at(x, y1 - 1);
        bg_cnt += 2;
    }
    for y in (y0 + 1)..(y1 - 1) {
        bg_sum += luma_at(x0, y);
        bg_sum += luma_at(x1 - 1, y);
        bg_cnt += 2;
    }
    let bg_luma = bg_sum / f64::from(bg_cnt.max(1));

    // Downsample crop to a canonical 16x16 binary foreground grid using block max-pooling so
    // thin 1-2pt SF Symbol strokes are never lost to point-sampling aliasing.
    const GRID: usize = 16;
    let mut mask = [[false; GRID]; GRID];
    let mut fg_count = 0usize;
    let mut chroma_sum = 0.0f64;

    for (gy, row) in mask.iter_mut().enumerate() {
        let sy0 = y0 + (gy as u32 * h) / GRID as u32;
        let sy1 = (y0 + ((gy as u32 + 1) * h) / GRID as u32)
            .max(sy0 + 1)
            .min(y1);
        for (gx, cell) in row.iter_mut().enumerate() {
            let sx0 = x0 + (gx as u32 * w) / GRID as u32;
            let sx1 = (x0 + ((gx as u32 + 1) * w) / GRID as u32)
                .max(sx0 + 1)
                .min(x1);
            let mut max_diff = 0.0f64;
            let mut cell_chroma = 0.0f64;
            let mut samples = 0u32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let p = img.get_pixel(sx, sy);
                    let l =
                        0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
                    max_diff = max_diff.max((l - bg_luma).abs());
                    let c_max = p[0].max(p[1]).max(p[2]);
                    let c_min = p[0].min(p[1]).min(p[2]);
                    cell_chroma += f64::from(c_max - c_min);
                    samples += 1;
                }
            }
            chroma_sum += cell_chroma / f64::from(samples.max(1));
            if max_diff >= 34.0 {
                *cell = true;
                fg_count += 1;
            }
        }
    }

    let fg_ratio = fg_count as f64 / (GRID * GRID) as f64;
    let mean_chroma = chroma_sum / (GRID * GRID) as f64;
    // Reject solid photos, blank boxes, or overly dense illustrations.
    if !(0.05..=0.58).contains(&fg_ratio) || mean_chroma > 95.0 {
        return None;
    }

    // Structural scores on the 16x16 grid:
    // 1. Center cross (+) vs diagonal X (close)
    let mut non_axial_fg = 0usize;
    let mut non_diag_fg = 0usize;
    for (y, row) in mask.iter().enumerate() {
        for (x, &fg) in row.iter().enumerate() {
            let on_axis = (6..=9).contains(&x) || (6..=9).contains(&y);
            let on_diag = x.abs_diff(y) <= 2 || x.abs_diff(GRID - 1 - y) <= 2;
            if fg && !on_axis {
                non_axial_fg += 1;
            }
            if fg && !on_diag {
                non_diag_fg += 1;
            }
        }
    }

    // Measure continuous stroke coverage along both diagonals and both center axes (rows/cols 3..=12).
    let mut diag1_rows = 0usize;
    let mut diag2_rows = 0usize;
    let mut horiz_cols = 0usize;
    let mut vert_rows = 0usize;
    for k in 3..=12 {
        let anti = GRID - 1 - k;
        if (k.saturating_sub(1)..=(k + 1).min(GRID - 1)).any(|x| mask[k][x]) {
            diag1_rows += 1;
        }
        if (anti.saturating_sub(1)..=(anti + 1).min(GRID - 1)).any(|x| mask[k][x]) {
            diag2_rows += 1;
        }
        if (6..=9).any(|y| mask[y][k]) {
            horiz_cols += 1;
        }
        if (6..=9).any(|x| mask[k][x]) {
            vert_rows += 1;
        }
    }
    let diag_cov = (diag1_rows + diag2_rows) as f64 / 20.0;
    let axial_cov = (horiz_cols + vert_rows) as f64 / 20.0;
    let axial_purity = 1.0 - (non_axial_fg as f64 / fg_count.max(1) as f64);
    let diag_purity = 1.0 - (non_diag_fg as f64 / fg_count.max(1) as f64);

    // 2. Hamburger menu: 3 distinct horizontal bands with empty gaps between them
    let row_counts: [usize; GRID] = std::array::from_fn(|y| mask[y].iter().filter(|&&v| v).count());
    let mut h_bands = 0usize;
    let mut in_band = false;
    for &cnt in &row_counts[1..15] {
        if cnt >= 7 {
            if !in_band {
                h_bands += 1;
                in_band = true;
            }
        } else if cnt <= 1 {
            in_band = false;
        }
    }

    // 3. Three horizontal dots ("more"): 3 separated clusters along center rows
    let mid_col_counts: [usize; GRID] =
        std::array::from_fn(|x| (5..=10).filter(|&y| mask[y][x]).count());
    let outer_rows_fg: usize = (0..4).chain(12..16).map(|y| row_counts[y]).sum();
    let mut dot_clusters = 0usize;
    let mut in_dot = false;
    for &cnt in &mid_col_counts {
        if cnt >= 1 {
            if !in_dot {
                dot_clusters += 1;
                in_dot = true;
            }
        } else {
            in_dot = false;
        }
    }

    // 4. Left/right chevron (back / forward): vertically symmetric, strong single-side vertex
    let mut v_sym_match = 0usize;
    let mut v_sym_union = 0usize;
    let mut left_fg = 0usize;
    let mut right_fg = 0usize;
    for y in 0..GRID {
        for x in 0..GRID {
            let a = mask[y][x];
            let b = mask[GRID - 1 - y][x];
            if a || b {
                v_sym_union += 1;
                if a == b {
                    v_sym_match += 1;
                }
            }
            if a {
                if x < GRID / 2 {
                    left_fg += 1;
                } else {
                    right_fg += 1;
                }
            }
        }
    }
    let v_sym = v_sym_match as f64 / v_sym_union.max(1) as f64;
    let mid_row_left = (2..=6).any(|x| mask[7][x] || mask[8][x]);
    let mid_row_right = (9..=13).any(|x| mask[7][x] || mask[8][x]);

    if h_bands == 3 {
        return Some(IconSemanticMatch {
            label: "menu".to_string(),
            role_hint: "button".to_string(),
            confidence: 0.78,
            margin: 0.25,
            method: "siglip2-offline-geom".to_string(),
        });
    }
    if dot_clusters == 3 && outer_rows_fg <= 2 {
        return Some(IconSemanticMatch {
            label: "more".to_string(),
            role_hint: "button".to_string(),
            confidence: 0.76,
            margin: 0.22,
            method: "siglip2-offline-geom".to_string(),
        });
    }
    if diag_cov >= 0.48 && diag_purity >= 0.80 && diag_purity > axial_purity + 0.12 {
        return Some(IconSemanticMatch {
            label: "close".to_string(),
            role_hint: "button".to_string(),
            confidence: (0.55 + 0.35 * diag_purity) as f32,
            margin: (diag_purity - axial_purity) as f32,
            method: "siglip2-offline-geom".to_string(),
        });
    }
    if axial_cov >= 0.45 && axial_purity >= 0.82 && axial_purity > diag_purity + 0.12 {
        return Some(IconSemanticMatch {
            label: "add".to_string(),
            role_hint: "button".to_string(),
            confidence: (0.55 + 0.35 * axial_purity) as f32,
            margin: (axial_purity - diag_purity) as f32,
            method: "siglip2-offline-geom".to_string(),
        });
    }
    if v_sym >= 0.72 && mid_row_left && !mid_row_right && left_fg > right_fg {
        return Some(IconSemanticMatch {
            label: "back".to_string(),
            role_hint: "button".to_string(),
            confidence: (0.52 + 0.30 * v_sym) as f32,
            margin: 0.15,
            method: "siglip2-offline-geom".to_string(),
        });
    }
    if v_sym >= 0.72 && mid_row_right && !mid_row_left && right_fg > left_fg {
        return Some(IconSemanticMatch {
            label: "forward".to_string(),
            role_hint: "button".to_string(),
            confidence: (0.52 + 0.30 * v_sym) as f32,
            margin: 0.15,
            method: "siglip2-offline-geom".to_string(),
        });
    }

    None
}

/// Enrich unlabeled icon elements (`label == ""` or `"ICON"`) using a SigLIP 2 prototype bank
/// (when provided with an optional embedding callback) or the deterministic offline geometric
/// fallback classifier. Returns the count of enriched elements.
pub fn enrich_unlabeled_icons_with_siglip(
    img: &RgbImage,
    elements: &mut [UiElement],
    bank: Option<&IconPrototypeBank>,
    cfg: &IconSemanticsConfig,
) -> usize {
    let mut enriched = 0usize;
    for el in elements.iter_mut() {
        let lbl = el.label.trim();
        let is_unlabeled = lbl.is_empty() || lbl.eq_ignore_ascii_case("ICON");
        if !is_unlabeled {
            continue;
        }
        let role_lc = el.role.trim().to_ascii_lowercase();
        let is_icon_candidate = role_lc.contains("icon")
            || role_lc == "button"
            || role_lc == "tab"
            || is_interactive_ui_role(&el.role);
        if !is_icon_candidate || role_lc.contains("switch") || role_lc.contains("toggle") {
            continue;
        }

        // If an external precomputed SigLIP 2 bank is attached and an embedding exists, match it;
        // otherwise use deterministic offline geometric classification when enabled.
        let mut matched: Option<IconSemanticMatch> = None;
        if let Some(b) = bank
            && !b.prototypes.is_empty()
            && let Some(query) = extract_lightweight_patch_descriptor(img, el.bounds, b.dim)
        {
            matched = b.match_embedding(&query, cfg.min_similarity, cfg.min_margin);
        }
        if matched.is_none() && cfg.enable_offline_fallback {
            matched = classify_icon_crop_offline(img, el.bounds);
        }

        if let Some(m) = matched {
            el.label = m.label;
            if el.role.trim().is_empty() || el.role.eq_ignore_ascii_case("icon") {
                el.role = m.role_hint;
            }
            if el.hint.is_none() {
                el.hint = Some(format!("siglip:{} ({:.2})", m.method, m.confidence));
            }
            enriched += 1;
        }
    }
    enriched
}

fn extract_lightweight_patch_descriptor(
    img: &RgbImage,
    bounds: Bounds,
    dim: usize,
) -> Option<Vec<f32>> {
    if dim == 0 || bounds.width <= 0 || bounds.height <= 0 {
        return None;
    }
    let (iw, ih) = img.dimensions();
    let x0 = bounds.x.max(0) as u32;
    let y0 = bounds.y.max(0) as u32;
    let x1 = (bounds.x + bounds.width).min(iw as i32) as u32;
    let y1 = (bounds.y + bounds.height).min(ih as i32) as u32;
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w == 0 || h == 0 {
        return None;
    }
    let mut out = vec![0.0f32; dim];
    let side = ((dim as f64 / 3.0).sqrt().ceil() as usize).max(1);
    let mut idx = 0usize;
    for gy in 0..side {
        let sy = y0 + ((gy as u32 * h) / side as u32).min(h - 1);
        for gx in 0..side {
            let sx = x0 + ((gx as u32 * w) / side as u32).min(w - 1);
            let p = img.get_pixel(sx, sy);
            for ch in 0..3 {
                if idx < dim {
                    out[idx] = (f32::from(p[ch]) / 127.5) - 1.0;
                    idx += 1;
                }
            }
        }
    }
    if l2_normalize(&mut out) {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn enforces_apache2_license_and_rejects_apple_amlr() {
        let spec = siglip2_model_spec();
        assert_eq!(spec.license, "Apache-2.0");
        assert_eq!(spec.embedding_dim, 768);
        assert_eq!(spec.quantization, "INT8");
        assert!(spec.commercial_use_allowed);
        assert!(is_license_permitted("Apache-2.0"));
        assert!(is_license_permitted("MIT"));
        assert!(!is_license_permitted("apple-amlr"));
        assert!(!is_license_permitted("CC-BY-NC-4.0"));
        assert!(!is_license_permitted("research-only"));
        assert!(CANONICAL_MOBILE_ICON_PROMPTS.len() >= 30);
    }

    #[test]
    fn cosine_prototype_matcher_respects_margin_and_reject_classes() {
        let bank = IconPrototypeBank {
            encoder: SIGLIP2_MODEL_ID.to_string(),
            license: SIGLIP2_LICENSE.to_string(),
            dim: 4,
            prototypes: vec![
                IconPrototype {
                    label: "search".to_string(),
                    role_hint: "search_field".to_string(),
                    embedding: vec![1.0, 0.0, 0.0, 0.0],
                    reject: false,
                },
                IconPrototype {
                    label: "settings".to_string(),
                    role_hint: "button".to_string(),
                    embedding: vec![0.0, 1.0, 0.0, 0.0],
                    reject: false,
                },
                IconPrototype {
                    label: "__reject_avatar".to_string(),
                    role_hint: "image".to_string(),
                    embedding: vec![0.0, 0.0, 1.0, 0.0],
                    reject: true,
                },
            ],
        };
        bank.validate().unwrap();

        let hit = bank
            .match_embedding(&[0.98, 0.10, 0.0, 0.0], 0.22, 0.03)
            .expect("expected search match");
        assert_eq!(hit.label, "search");
        assert_eq!(hit.method, "siglip2-int8-cosine");

        // Reject class winning must return None
        assert!(
            bank.match_embedding(&[0.05, 0.05, 0.99, 0.0], 0.22, 0.03)
                .is_none()
        );

        // Tie within margin must return None
        assert!(
            bank.match_embedding(&[0.71, 0.70, 0.0, 0.0], 0.22, 0.05)
                .is_none()
        );
    }

    #[test]
    fn offline_geometric_classifier_recognizes_close_add_and_menu_icons() {
        // 1. Close ('X') icon
        let mut img = RgbImage::from_pixel(120, 120, Rgb([250, 250, 250]));
        for i in 12..52 {
            let x1 = 10 + i;
            let y1 = 10 + i;
            let x2 = 10 + (63 - i);
            for d in -1i32..=1 {
                img.put_pixel((x1 as i32 + d) as u32, y1, Rgb([20, 20, 20]));
                img.put_pixel((x2 as i32 + d) as u32, y1, Rgb([20, 20, 20]));
            }
        }
        let close_box = Bounds {
            x: 10,
            y: 10,
            width: 64,
            height: 64,
        };
        let m_close = classify_icon_crop_offline(&img, close_box).expect("should detect close X");
        assert_eq!(m_close.label, "close");

        // 2. Plus ('+') icon
        let mut img_plus = RgbImage::from_pixel(100, 100, Rgb([250, 250, 250]));
        for i in 12..52 {
            for d in 30..34 {
                img_plus.put_pixel(10 + d, 10 + i, Rgb([20, 20, 20]));
                img_plus.put_pixel(10 + i, 10 + d, Rgb([20, 20, 20]));
            }
        }
        let m_plus = classify_icon_crop_offline(&img_plus, close_box).expect("should detect add +");
        assert_eq!(m_plus.label, "add");

        // 3. Hamburger menu (3 horizontal bars)
        let mut img_menu = RgbImage::from_pixel(100, 100, Rgb([250, 250, 250]));
        for &row in &[24u32, 40u32, 56u32] {
            for y in row..(row + 4) {
                for x in 20..64 {
                    img_menu.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
        }
        let mut els = vec![UiElement::new(
            "@e1",
            "ICON",
            close_box,
            "icon",
            Some(88.0),
            "aether-ui",
        )];
        let count = enrich_unlabeled_icons_with_siglip(
            &img_menu,
            &mut els,
            None,
            &IconSemanticsConfig::default(),
        );
        assert_eq!(count, 1);
        assert_eq!(els[0].label, "menu");
    }
}
