//! Unlocking with an operator-held passcode, for Home button (Touch ID) models.
//!
//! On a Touch ID lock screen the virtual Home button does not ask for authentication
//! the way a finger on the sensor does. A long press (about 300 ms) only lights the
//! display; a click (about 150 ms) on the lit lock screen raises the system
//! authentication sheet ("Touch ID" / "Use Passcode"), and its passcode button opens
//! the keypad. The keypad is typed by tapping digit centres read once: a tree read
//! between taps can come back partial while the entry dots animate.

use std::time::Duration;

use agent_iphone_protocol::{AxElement, AxScreen, classify_lock_from_ax};

use crate::error::{CoreError, CoreResult};
use crate::secrets::SecretHandle;

pub(crate) const WAKE_PRESS_MS: u64 = 300;
pub(crate) const WAKE_SETTLE: Duration = Duration::from_millis(1200);
pub(crate) const PROMPT_TIMEOUT: Duration = Duration::from_secs(4);
pub(crate) const CONFIRM_TIMEOUT: Duration = Duration::from_secs(10);
pub(crate) const DIGIT_INTERVAL: Duration = Duration::from_millis(250);
pub(crate) const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Request payload for [`crate::PhoneClient::unlock_with_passcode`].
#[derive(Debug, Clone)]
pub struct UnlockRequest {
    /// Opaque handle of the numeric passcode (e.g. `env://IPHONE_PASSCODE`).
    pub passcode: SecretHandle,
    pub session_key: Option<String>,
}

/// Lock screen hints of Home button models, normalized by [`normalize_label`].
const HOME_BUTTON_HINTS: &[&str] = &[
    "홈 버튼 눌러서 잠금 해제",
    "press home to unlock",
    "press home to open",
];

/// The authentication sheet's button that switches from Touch ID to the keypad.
const USE_PASSCODE_LABELS: &[&str] = &["암호 사용", "암호 입력", "use passcode", "enter passcode"];

/// Drop the invisible joiners iOS puts inside lock screen labels, collapse every kind
/// of space to one, and lowercase.
pub fn normalize_label(label: &str) -> String {
    let visible: String = label
        .chars()
        .filter(|c| !matches!(c, '\u{200B}'..='\u{200D}' | '\u{2060}' | '\u{FEFF}'))
        .map(|c| if c.is_whitespace() { ' ' } else { c })
        .collect();
    visible
        .split(' ')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn element_labelled<'a>(screen: &'a AxScreen, candidates: &[&str]) -> Option<&'a AxElement> {
    screen.elements.iter().find(|el| {
        el.label
            .as_deref()
            .map(normalize_label)
            .is_some_and(|label| candidates.contains(&label.as_str()))
    })
}

/// True when the lock screen asks for the Home button, i.e. a Touch ID model.
pub fn shows_home_button_hint(screen: &AxScreen) -> bool {
    element_labelled(screen, HOME_BUTTON_HINTS).is_some()
}

/// The authentication sheet's passcode button, while the sheet is showing.
pub fn use_passcode_button(screen: &AxScreen) -> Option<&AxElement> {
    element_labelled(screen, USE_PASSCODE_LABELS).filter(|el| el.frame.is_some())
}

pub fn frame_centre(el: &AxElement) -> Option<(f64, f64)> {
    el.frame
        .as_ref()
        .map(|f| (f.x + f.w / 2.0, f.y + f.h / 2.0))
}

fn is_keypad_role(role: &str) -> bool {
    let r = role.trim().to_ascii_lowercase();
    let s = r.strip_prefix("xcuielementtype").unwrap_or(&r);
    matches!(s, "button" | "key" | "keyboardkey" | "keyboard_key")
}

/// Centres (in points) of the keypad digits, indexed by digit, when all ten are on screen.
///
/// Requires `on_screen && enabled` and positive dimensions, preferring interactive `button`/`key`
/// roles over static text badges so lock-screen notifications cannot steal keypad coordinates.
pub fn passcode_keypad(screen: &AxScreen) -> Option<[(f64, f64); 10]> {
    // Store `(centre, is_interactive_role, y)` per digit; prefer interactive roles & lower keypad y.
    let mut best: [Option<((f64, f64), bool)>; 10] = [None; 10];
    for el in &screen.elements {
        if !el.on_screen || !el.enabled {
            continue;
        }
        let Some(frame) = el.frame.as_ref() else {
            continue;
        };
        if !frame.w.is_finite() || !frame.h.is_finite() || frame.w <= 0.0 || frame.h <= 0.0 {
            continue;
        }
        let Some(label) = el.label.as_deref() else {
            continue;
        };
        let mut chars = label.trim().chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            continue;
        };
        let Some(digit) = c.to_digit(10) else {
            continue;
        };
        let Some(centre) = frame_centre(el) else {
            continue;
        };
        let interactive = is_keypad_role(&el.role);
        let slot = &mut best[digit as usize];
        let replace = match *slot {
            None => true,
            Some((prev_c, prev_int)) => {
                (interactive && !prev_int) || (interactive == prev_int && centre.1 > prev_c.1)
            }
        };
        if replace {
            *slot = Some((centre, interactive));
        }
    }
    let mut keypad = [(0.0, 0.0); 10];
    for (slot, entry) in keypad.iter_mut().zip(best) {
        *slot = entry?.0;
    }
    // Sanity check: the `0` key sits below `1`/`2`/`3` on every iOS numeric keypad.
    if keypad[0].1 <= keypad[1].1 && keypad[0].1 <= keypad[2].1 && keypad[0].1 <= keypad[3].1 {
        return None;
    }
    Some(keypad)
}

/// True while any part of the lock UI is on screen: the lock screen, the authentication
/// sheet or the keypad.
pub fn shows_lock_ui(screen: &AxScreen) -> bool {
    classify_lock_from_ax(screen) == Some(true)
        || shows_home_button_hint(screen)
        || use_passcode_button(screen).is_some()
        || passcode_keypad(screen).is_some()
}

/// Digits of a numeric passcode. Alphanumeric passcodes need the keyboard and are refused.
pub fn passcode_digits(passcode: &str) -> CoreResult<Vec<usize>> {
    let digits: Option<Vec<usize>> = passcode
        .chars()
        .map(|c| c.to_digit(10).map(|d| d as usize))
        .collect();
    match digits {
        Some(digits) if digits.len() >= 4 => Ok(digits),
        _ => Err(CoreError::coded(
            "UNSUPPORTED_PASSCODE",
            "unlock types numeric passcodes of at least 4 digits only",
        )),
    }
}

#[cfg(test)]
mod tests {
    use agent_iphone_protocol::AxRect;

    use super::*;

    fn el(label: &str, frame: Option<(f64, f64, f64, f64)>) -> AxElement {
        AxElement {
            id: label.to_string(),
            role: "button".to_string(),
            label: Some(label.to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: frame.map(|(x, y, w, h)| AxRect { x, y, w, h }),
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 199,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    fn screen(elements: Vec<AxElement>) -> AxScreen {
        AxScreen {
            width: 375.0,
            height: 667.0,
            apps: Vec::new(),
            element_count: elements.len(),
            elements,
        }
    }

    // What an iPhone SE (2nd gen) on iOS 27.2.1 reported on its lock screen.
    fn touch_id_lock_screen() -> AxScreen {
        screen(vec![
            el("12월 11일 (금)", Some((26.0, 48.0, 323.0, 36.0))),
            el("오전 4:21", Some((67.5, 64.5, 245.0, 115.0))),
            el(
                "홈 버튼 눌러서 잠\u{2060}금\u{a0}해\u{2060}제",
                Some((106.0, 615.0, 163.5, 20.5)),
            ),
            el("알림 보기", Some((0.0, 642.0, 50.0, 50.0))),
        ])
    }

    // Its passcode keypad, read once after "암호 사용".
    fn keypad_screen() -> AxScreen {
        let mut elements = vec![
            el("Touch ID 또는 암호 입력", Some((90.0, 97.0, 195.5, 24.0))),
            el("암호 필드", Some((0.0, 140.0, 375.0, 12.5))),
        ];
        let columns = [33.0, 136.0, 239.0];
        let rows = [199.5, 287.5, 375.5];
        for (i, digit) in ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
            .iter()
            .enumerate()
        {
            elements.push(el(digit, Some((columns[i % 3], rows[i / 3], 103.0, 88.0))));
        }
        elements.push(el("0", Some((136.0, 463.5, 103.0, 88.0))));
        elements.push(el("긴급 상황", Some((33.0, 574.0, 103.0, 88.0))));
        elements.push(el("취소", Some((239.0, 574.0, 103.0, 88.0))));
        screen(elements)
    }

    #[test]
    fn the_touch_id_hint_is_found_through_its_invisible_joiners() {
        assert_eq!(
            normalize_label("홈 버튼 눌러서 잠\u{2060}금\u{a0}해\u{2060}제"),
            "홈 버튼 눌러서 잠금 해제"
        );
        assert!(shows_home_button_hint(&touch_id_lock_screen()));
        assert!(shows_home_button_hint(&screen(vec![el(
            "Press home to unlock",
            None
        )])));
        assert!(!shows_home_button_hint(&screen(vec![
            el("홈", None),
            el("설정", None)
        ])));
    }

    #[test]
    fn the_authentication_sheet_offers_its_passcode_button() {
        let sheet = screen(vec![
            el("Touch ID", Some((150.0, 300.0, 75.0, 20.0))),
            el("암호 사용", Some((150.0, 340.0, 75.0, 30.0))),
            el("긴급 상황", Some((33.0, 574.0, 103.0, 88.0))),
            el("취소", Some((239.0, 574.0, 103.0, 88.0))),
        ]);
        let button = use_passcode_button(&sheet).expect("passcode button");
        assert_eq!(frame_centre(button), Some((187.5, 355.0)));
        assert!(use_passcode_button(&touch_id_lock_screen()).is_none());
    }

    #[test]
    fn keypad_centres_come_from_one_complete_reading() {
        let keypad = passcode_keypad(&keypad_screen()).expect("keypad");
        assert_eq!(keypad[5], (187.5, 331.5));
        assert_eq!(keypad[0], (187.5, 507.5));
        assert_eq!(keypad[1], (84.5, 243.5));

        // A reading taken while the entry dots animate can hold a single digit.
        assert!(
            passcode_keypad(&screen(vec![el("8", Some((136.0, 375.5, 103.0, 88.0)))])).is_none()
        );
        assert!(passcode_keypad(&touch_id_lock_screen()).is_none());
    }

    #[test]
    fn the_home_screen_is_not_lock_ui() {
        assert!(shows_lock_ui(&touch_id_lock_screen()));
        assert!(shows_lock_ui(&keypad_screen()));
        // A notification on the lock screen hides the Home button hint.
        let with_notification = screen(vec![
            el("12월 11일 (금)", None),
            el("오후 12:22", None),
            el("팁, 지금, iOS 27의 새로운 기능 알아보기", None),
            el("알림 보기", None),
        ]);
        assert!(!shows_home_button_hint(&with_notification));
        assert!(shows_lock_ui(&with_notification));
        let home = screen(vec![
            el("FaceTime", None),
            el("캘린더", None),
            el("설정", None),
            el("전화", None),
        ]);
        assert!(!shows_lock_ui(&home));
    }

    #[test]
    fn only_numeric_passcodes_are_typed() {
        assert_eq!(passcode_digits("2468").unwrap(), vec![2, 4, 6, 8]);
        assert_eq!(passcode_digits("123456").unwrap().len(), 6);
        for refused in ["", "12", "12a4", "12 34"] {
            assert_eq!(
                passcode_digits(refused).unwrap_err().code(),
                "UNSUPPORTED_PASSCODE"
            );
        }
    }

    #[test]
    fn passcode_keypad_ignores_top_notification_digit_and_selects_keypad_button() {
        let mut elements = keypad_screen().elements;
        let mut fake_badge = el("1", Some((20.0, 40.0, 24.0, 24.0)));
        fake_badge.role = "staticText".to_string();
        elements.insert(0, fake_badge);
        let mut hidden_two = el("2", Some((10.0, 10.0, 24.0, 24.0)));
        hidden_two.on_screen = false;
        elements.insert(0, hidden_two);

        let keypad = passcode_keypad(&screen(elements)).expect("valid keypad");
        assert!(
            (keypad[1].0 - 84.5).abs() < 0.01 && (keypad[1].1 - 243.5).abs() < 0.01,
            "digit 1 must resolve to keypad button center, got {:?}",
            keypad[1]
        );
        assert!(
            (keypad[2].0 - 187.5).abs() < 0.01 && (keypad[2].1 - 243.5).abs() < 0.01,
            "digit 2 must ignore off-screen element, got {:?}",
            keypad[2]
        );
    }
}
