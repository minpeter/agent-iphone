//! Lock-screen recognition from the screen itself.
//!
//! The machine-readable channels cannot answer "is this phone locked?" on every
//! build. iOS 27.2.1 answers `getlockstate` with "not implemented", the
//! accessibility tree keeps reporting the last foreground app while the lock
//! screen is up, and `getdisplayinfo` exposes nothing but `backlightState`, which
//! is `activeOn` whenever the display is lit. A phone sitting on its lock screen
//! with the display awake therefore looks exactly like an unlocked one.
//!
//! The pixels are not ambiguous: a lock screen shows a small, fixed vocabulary
//! that the rest of iOS does not. So the last resort is to read it.
//!
//! This is only ever consulted *after* an app-service call has already failed,
//! so a wrong answer costs a better error message and can never block work that
//! would have succeeded.

use std::future::Future;
use std::time::Duration;

use agent_iphone_vision::{ElementsMode, OcrOptions, extract_elements};

use crate::error::CoreResult;

/// Phrases that appear on an iPhone lock screen and essentially nowhere else.
///
/// Matched with whitespace and case removed, because OCR splits, joins and
/// spaces these strings unpredictably between engines and languages.
const LOCK_SCREEN_MARKERS: &[&str] = &[
    // English
    "swipeuptoopen",
    "swipeuptounlock",
    "slidetounlock",
    "enterpasscode",
    "isdisabled",
    // Korean
    "위로쓸어올려",
    "쓸어올려서",
    "암호입력",
    "암호를입력",
    "사용할수없음",
    // Japanese
    "上にスワイプ",
    "スワイプしてロック解除",
    "パスコードを入力",
    // Simplified Chinese
    "向上滑动",
    "输入密码",
];

/// Phrases that also occur in unlocked apps, so one is not enough on its own.
const WEAK_MARKERS: &[&str] = &["faceid", "touchid", "터치id", "지문인식"];

/// How much of the screen the vocabulary must cover before it counts.
const STRONG_MARKERS_FOR_LOCK: usize = 1;
const WEAK_MARKERS_FOR_LOCK: usize = 2;

/// Lowercase and strip every kind of space so OCR spacing cannot break a match.
fn normalize(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Does this text (OCR output from one frame) look like a lock screen?
pub fn text_looks_locked(text: &str) -> bool {
    let haystack = normalize(text);
    if haystack.is_empty() {
        return false;
    }
    let strong = LOCK_SCREEN_MARKERS
        .iter()
        .filter(|marker| haystack.contains(*marker))
        .count();
    if strong >= STRONG_MARKERS_FOR_LOCK {
        return true;
    }
    let weak = WEAK_MARKERS
        .iter()
        .filter(|marker| haystack.contains(*marker))
        .count();
    weak >= WEAK_MARKERS_FOR_LOCK
}

/// Run OCR over one screenshot and decide whether it is a lock screen.
///
/// Returns `false` when OCR is unavailable or fails: "unknown" must never be
/// reported as "locked".
pub fn screenshot_looks_locked(png: &[u8]) -> bool {
    match extract_elements(png, ElementsMode::Ocr, &OcrOptions::default()) {
        Ok((elements, engine)) => {
            if engine == "none" {
                return false;
            }
            let text = elements
                .iter()
                .map(|element| element.label.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            text_looks_locked(&text)
        }
        Err(err) => {
            tracing::debug!("lock-screen OCR probe failed: {err}");
            false
        }
    }
}

/// Ask the device for one frame and classify it, giving up after `budget`.
///
/// `None` means no frame could be obtained: the tunnel itself is down, which is
/// a different failure from "the app services are not answering". Callers use
/// that difference to tell a dead device from a held one.
pub async fn probe_lock_screen<F, Fut>(screenshot: F, budget: Duration) -> Option<bool>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = CoreResult<Vec<u8>>>,
{
    let png = tokio::time::timeout(budget, screenshot())
        .await
        .ok()?
        .ok()?;
    tokio::task::spawn_blocking(move || screenshot_looks_locked(&png))
        .await
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_korean_lock_screen_is_recognised() {
        let text = "20:16\n10월 8일 수요일\n위로 쓸어올려서 Face ID 사용 또는 암호 입력";
        assert!(text_looks_locked(text));
    }

    #[test]
    fn spaced_or_broken_ocr_still_matches() {
        // Tesseract happily inserts spaces inside Korean and drops them in English.
        assert!(text_looks_locked("위로 쓸어 올려서\n암호  입력"));
        assert!(text_looks_locked("Swipe Up\nTo Open"));
        assert!(text_looks_locked("ENTER\nPASSCODE"));
    }

    #[test]
    fn a_home_screen_is_not_a_lock_screen() {
        let text = "20:16\nPool\nMOODA\n메시지\n텔레그램\n카카오톡\nDiscord\n검색";
        assert!(!text_looks_locked(text));
    }

    #[test]
    fn face_id_alone_is_not_enough() {
        // "Face ID 및 암호" is a Settings row; one weak marker must not lock us out.
        assert!(!text_looks_locked("Face ID 및 암호\n암호\n화면 잠금"));
        assert!(text_looks_locked("Face ID\nTouch ID"));
    }

    #[test]
    fn an_empty_frame_is_not_a_lock_screen() {
        assert!(!text_looks_locked(""));
        assert!(!text_looks_locked("   \n\t "));
    }

    #[test]
    fn a_disabled_phone_is_recognised() {
        assert!(text_looks_locked(
            "iPhone을(를) 사용할 수 없음\n5분 후에 다시 시도하십시오"
        ));
        assert!(text_looks_locked(
            "iPhone is Disabled\nTry Again in 5 Minutes"
        ));
    }
}
