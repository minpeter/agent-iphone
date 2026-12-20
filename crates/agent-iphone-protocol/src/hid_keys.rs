//! USB HID keyboard usage codes, modifier combos, ASCII mapping,
//! hardware buttons, and IndigoHID non-intrusive keep-awake constants.

use crate::error::{ProtocolError, ProtocolResult};

/// IndigoHID keep-awake consumer usage (`page=0x0C, code=0x00`), matching
/// `backend.py` (`_INDIGO_KEEP_AWAKE_USAGE_PAGE` / `_INDIGO_KEEP_AWAKE_USAGE_CODE`).
///
/// Resets the iOS idle timer cleanly every 12 seconds without registering a
/// virtual keyboard or affecting the on-screen software keyboard / Camera.
pub const INDIGO_KEEP_AWAKE_USAGE_PAGE: u64 = 0x0C;
pub const INDIGO_KEEP_AWAKE_USAGE_CODE: u64 = 0x00;

/// USB HID Telephony Device usage page (`0x0B`, used for iOS Ring/Mute & Action hardware buttons).
pub const TELEPHONY_USAGE_PAGE: u16 = 0x0B;
/// Apple Vendor-Defined HID usage page (`0xFF00`, used for iPhone 16+ Camera Control).
pub const APPLE_VENDOR_USAGE_PAGE: u16 = 0xFF00;
/// Apple Vendor-Defined Keyboard HID usage page (`0xFF01`, used for Fn / Globe / Action chords).
pub const APPLE_VENDOR_KEYBOARD_PAGE: u16 = 0xFF01;
/// Apple Vendor-Defined Top Case HID usage page (`0x00FF`).
pub const APPLE_VENDOR_TOP_CASE_PAGE: u16 = 0x00FF;

/// Modifier HID usage codes (USB HID Keyboard/Keypad Page `0x07`).
pub const MOD_LEFT_CTRL: u16 = 0xE0;
pub const MOD_LEFT_SHIFT: u16 = 0xE1;
pub const MOD_LEFT_ALT: u16 = 0xE2;
pub const MOD_LEFT_GUI: u16 = 0xE3; // Command (⌘)

/// Hardware button `(usage_page, usage_code)` pairs for IndigoHID `send_button`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareButton {
    Home,
    Lock,
    VolumeUp,
    VolumeDown,
    Mute,
    Siri,
    /// iPhone 15 Pro+ / 16+ / 17+ Action Button (Telephony `0x0B:0x2D`).
    Action,
    /// iPhone 16+ / 17+ Camera Control button (Apple Vendor `0xFF00:0x66`).
    CameraControl,
    /// Arbitrary raw `(usage_page, usage)` HID button (e.g. `"0xFF01:0x0001"` or `"raw:0x0C:0x40"`).
    Custom {
        usage_page: u16,
        usage: u16,
    },
}

fn parse_u16_hex_or_dec(raw: &str) -> Option<u16> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u16>().ok()
    }
}

impl HardwareButton {
    pub fn parse(raw: &str) -> ProtocolResult<Self> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "home" | "menu" => Ok(Self::Home),
            "lock" | "power" | "sleep" => Ok(Self::Lock),
            "volume_up" | "volumeup" | "vol_up" => Ok(Self::VolumeUp),
            "volume_down" | "volumedown" | "vol_down" => Ok(Self::VolumeDown),
            "mute" | "ringer" => Ok(Self::Mute),
            "siri" | "voice" => Ok(Self::Siri),
            "action" | "action_button" | "ring_silent_action" => Ok(Self::Action),
            "camera" | "camera_control" | "shutter" => Ok(Self::CameraControl),
            _ => {
                let spec = lower.strip_prefix("raw:").unwrap_or(&lower);
                if let Some((page_str, usage_str)) = spec.split_once(':') {
                    if !usage_str.contains(':') {
                        if let (Some(usage_page), Some(usage)) = (
                            parse_u16_hex_or_dec(page_str),
                            parse_u16_hex_or_dec(usage_str),
                        ) {
                            return Ok(Self::Custom { usage_page, usage });
                        }
                    }
                }
                Err(ProtocolError::InvalidArgument(format!(
                    "unsupported hardware button {lower:?}; expected home, lock, volume_up, volume_down, mute, siri, action, camera_control, or <usage_page>:<usage> (e.g. 0xFF01:0x0001)"
                )))
            }
        }
    }

    /// Minimum hold that the device actually registers.
    ///
    /// The side button is not a tap target: under about 300 ms iOS drops the
    /// press entirely, in both directions, so `lock` silently did nothing at the
    /// 60 ms the other buttons use. The volume keys register at 60 ms.
    ///
    /// Home is a click of about 150 ms: a Touch ID model (iPhone SE 2nd gen,
    /// iOS 27.2.1) ignores Home presses of 120 ms or less, unlocked or locked,
    /// and treats one of 300 ms as a wake only, never as the click that opens
    /// the authentication sheet on a lit lock screen.
    pub fn default_press_ms(self) -> u64 {
        match self {
            Self::Lock => 400,
            Self::Home => 150,
            Self::Action => 120,
            Self::CameraControl => 100,
            _ => 60,
        }
    }

    /// Primary `(usage_page, usage_code)` pair for IndigoHID `send_button`.
    pub fn usage_page_and_code(self) -> (u64, u64) {
        match self {
            Self::Home => (0x0C, 0x40),            // Consumer Menu
            Self::Lock => (0x0C, 0x30),            // Consumer Power
            Self::VolumeUp => (0x0C, 0xE9),        // Consumer Volume Increment
            Self::VolumeDown => (0x0C, 0xEA),      // Consumer Volume Decrement
            Self::Mute => (0x0B, 0x2E),            // Telephony Ring/Mute Switch
            Self::Siri => (0x0C, 0xCF),            // Consumer Voice Command
            Self::Action => (0x0B, 0x2D),          // Telephony Action Button
            Self::CameraControl => (0xFF00, 0x66), // Apple Vendor Camera Control
            Self::Custom { usage_page, usage } => (u64::from(usage_page), u64::from(usage)),
        }
    }

    /// Full multi-descriptor `(usage_page, usage)` sequence dispatched for this button.
    pub fn hid_usage_sequence(self) -> Vec<(u16, u16)> {
        match self {
            Self::Home => vec![(0x0C, 0x0040)],
            Self::Lock => vec![(0x0C, 0x0030)],
            Self::VolumeUp => vec![(0x0C, 0x00E9)],
            Self::VolumeDown => vec![(0x0C, 0x00EA)],
            Self::Mute => vec![(TELEPHONY_USAGE_PAGE, 0x002E)],
            Self::Siri => vec![(0x0C, 0x00CF)],
            Self::Action => vec![(TELEPHONY_USAGE_PAGE, 0x002D)],
            Self::CameraControl => vec![(APPLE_VENDOR_USAGE_PAGE, 0x0066)],
            Self::Custom { usage_page, usage } => vec![(usage_page, usage)],
        }
    }
}

/// Parsed keyboard chord: zero or more modifier usages + primary key usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyChord {
    pub modifiers: Vec<u16>,
    pub usage: u16,
}

/// Parse a named key or modifier combo (e.g. `"enter"`, `"cmd+a"`, `"cmd+v"`, `"cmd++"`, `"ctrl+space"`).
pub fn parse_key_combo(spec: &str) -> ProtocolResult<KeyChord> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "key specification must not be empty".to_string(),
        ));
    }

    let (mod_parts, key_part): (Vec<&str>, &str) = if trimmed == "+" {
        (Vec::new(), "+")
    } else if let Some(prefix) = trimmed.strip_suffix('+') {
        let before_key = prefix.trim_end();
        let Some(mods_raw) = before_key.strip_suffix('+') else {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid trailing '+' in key specification: {spec:?}"
            )));
        };
        if mods_raw.trim().is_empty() {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid key specification: {spec:?}"
            )));
        }
        let mods: Vec<&str> = mods_raw.split('+').map(str::trim).collect();
        if mods.iter().any(|p| p.is_empty()) {
            return Err(ProtocolError::InvalidArgument(format!(
                "empty token in key specification: {spec:?}"
            )));
        }
        (mods, "+")
    } else {
        let parts: Vec<&str> = trimmed.split('+').map(str::trim).collect();
        if parts.is_empty() || parts.iter().any(|p| p.is_empty()) {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid key specification: {spec:?}"
            )));
        }
        let (&last, rest) = parts.split_last().expect("checked non-empty");
        (rest.to_vec(), last)
    };

    let mut modifiers = Vec::new();
    for part in mod_parts {
        let code = match part.to_ascii_lowercase().as_str() {
            "cmd" | "command" | "meta" | "gui" | "super" => MOD_LEFT_GUI,
            "ctrl" | "control" => MOD_LEFT_CTRL,
            "shift" => MOD_LEFT_SHIFT,
            "alt" | "opt" | "option" => MOD_LEFT_ALT,
            other => {
                return Err(ProtocolError::InvalidArgument(format!(
                    "unknown key modifier {other:?} in {spec:?}"
                )));
            }
        };
        if !modifiers.contains(&code) {
            modifiers.push(code);
        }
    }

    let key_lower = key_part.to_ascii_lowercase();
    let usage = if key_lower == "plus" || key_lower == "+" {
        if !modifiers.contains(&MOD_LEFT_SHIFT) {
            modifiers.push(MOD_LEFT_SHIFT);
        }
        0x2E
    } else {
        named_key_usage(key_part).ok_or_else(|| {
            ProtocolError::InvalidArgument(format!("unsupported key {key_part:?} in {spec:?}"))
        })?
    };

    Ok(KeyChord { modifiers, usage })
}

/// Resolve a named key or single ASCII letter/digit to a USB HID usage code.
pub fn named_key_usage(key: &str) -> Option<u16> {
    let lower = key.trim().to_ascii_lowercase();
    match lower.as_str() {
        "enter" | "return" => Some(0x28),
        "esc" | "escape" => Some(0x29),
        "backspace" | "delete" | "del" => Some(0x2A),
        "tab" => Some(0x2B),
        "space" => Some(0x2C),
        "minus" | "-" => Some(0x2D),
        "equal" | "equals" | "=" | "plus" | "+" => Some(0x2E),
        "leftbracket" | "[" => Some(0x2F),
        "rightbracket" | "]" => Some(0x30),
        "backslash" | "\\" => Some(0x31),
        "semicolon" | ";" => Some(0x33),
        "quote" | "'" => Some(0x34),
        "grave" | "`" => Some(0x35),
        "comma" | "," => Some(0x36),
        "period" | "dot" | "." => Some(0x37),
        "slash" | "/" => Some(0x38),
        "capslock" => Some(0x39),
        "f1" => Some(0x3A),
        "f2" => Some(0x3B),
        "f3" => Some(0x3C),
        "f4" => Some(0x3D),
        "f5" => Some(0x3E),
        "f6" => Some(0x3F),
        "f7" => Some(0x40),
        "f8" => Some(0x41),
        "f9" => Some(0x42),
        "f10" => Some(0x43),
        "f11" => Some(0x44),
        "f12" => Some(0x45),
        "home" => Some(0x4A),
        "pageup" => Some(0x4B),
        "forwarddelete" => Some(0x4C),
        "end" => Some(0x4D),
        "pagedown" => Some(0x4E),
        "right" | "arrow_right" => Some(0x4F),
        "left" | "arrow_left" => Some(0x50),
        "down" | "arrow_down" => Some(0x51),
        "up" | "arrow_up" => Some(0x52),
        _ => {
            let mut chars = lower.chars();
            let ch = chars.next()?;
            if chars.next().is_some() {
                return None;
            }
            match ch {
                'a'..='z' => Some(0x04 + (ch as u16 - 'a' as u16)),
                '1'..='9' => Some(0x1E + (ch as u16 - '1' as u16)),
                '0' => Some(0x27),
                _ => None,
            }
        }
    }
}

/// Map a printable ASCII character to `(needs_shift, usage_code)` for direct HID typing.
pub fn ascii_char_to_hid(ch: char) -> Option<(bool, u16)> {
    match ch {
        'a'..='z' => Some((false, 0x04 + (ch as u16 - 'a' as u16))),
        'A'..='Z' => Some((true, 0x04 + (ch as u16 - 'A' as u16))),
        '1'..='9' => Some((false, 0x1E + (ch as u16 - '1' as u16))),
        '0' => Some((false, 0x27)),
        '\n' | '\r' => Some((false, 0x28)),
        '\t' => Some((false, 0x2B)),
        ' ' => Some((false, 0x2C)),
        '-' => Some((false, 0x2D)),
        '_' => Some((true, 0x2D)),
        '=' => Some((false, 0x2E)),
        '+' => Some((true, 0x2E)),
        '[' => Some((false, 0x2F)),
        '{' => Some((true, 0x2F)),
        ']' => Some((false, 0x30)),
        '}' => Some((true, 0x30)),
        '\\' => Some((false, 0x31)),
        '|' => Some((true, 0x31)),
        ';' => Some((false, 0x33)),
        ':' => Some((true, 0x33)),
        '\'' => Some((false, 0x34)),
        '"' => Some((true, 0x34)),
        '`' => Some((false, 0x35)),
        '~' => Some((true, 0x35)),
        ',' => Some((false, 0x36)),
        '<' => Some((true, 0x36)),
        '.' => Some((false, 0x37)),
        '>' => Some((true, 0x37)),
        '/' => Some((false, 0x38)),
        '?' => Some((true, 0x38)),
        '!' => Some((true, 0x1E)),
        '@' => Some((true, 0x1F)),
        '#' => Some((true, 0x20)),
        '$' => Some((true, 0x21)),
        '%' => Some((true, 0x22)),
        '^' => Some((true, 0x23)),
        '&' => Some((true, 0x24)),
        '*' => Some((true, 0x25)),
        '(' => Some((true, 0x26)),
        ')' => Some((true, 0x27)),
        _ => None,
    }
}

/// True when `text` contains non-ASCII characters (such as Korean Hangul or emoji)
/// that require Pasteboard + `Cmd+V` rather than raw US-ASCII HID keycodes.
pub fn requires_pasteboard_typing(text: &str) -> bool {
    text.chars().any(|c| ascii_char_to_hid(c).is_none())
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_side_button_needs_a_longer_press_than_the_others() {
        // Measured on an iPhone 16 / iOS 27.2.1: 60 ms and 100 ms are dropped by the
        // device, 300 ms locks and wakes. The default must sit above that edge.
        assert!(HardwareButton::Lock.default_press_ms() >= 300);
        assert_eq!(HardwareButton::Home.default_press_ms(), 150);
        assert_eq!(HardwareButton::VolumeUp.default_press_ms(), 60);
        assert_eq!(HardwareButton::VolumeDown.default_press_ms(), 60);
    }

    use super::*;

    #[test]
    fn parses_key_combos_and_ascii_chars() {
        let cmd_v = parse_key_combo("cmd+v").unwrap();
        assert_eq!(cmd_v.modifiers, vec![MOD_LEFT_GUI]);
        assert_eq!(cmd_v.usage, 0x19);

        let enter = parse_key_combo("enter").unwrap();
        assert!(enter.modifiers.is_empty());
        assert_eq!(enter.usage, 0x28);

        assert_eq!(ascii_char_to_hid('A'), Some((true, 0x04)));
        assert_eq!(ascii_char_to_hid('!'), Some((true, 0x1E)));
        assert!(requires_pasteboard_typing("안녕하세요"));
        assert!(!requires_pasteboard_typing("hello-world_123!"));
    }

    #[test]
    fn resolves_hardware_buttons() {
        assert_eq!(
            HardwareButton::parse("home").unwrap().usage_page_and_code(),
            (0x0C, 0x40)
        );
        assert_eq!(
            HardwareButton::parse("lock").unwrap().usage_page_and_code(),
            (0x0C, 0x30)
        );
        assert_eq!(HardwareButton::Mute.usage_page_and_code(), (0x0B, 0x2E));
        assert_eq!(
            HardwareButton::Mute.hid_usage_sequence(),
            vec![(TELEPHONY_USAGE_PAGE, 0x002E)]
        );
        assert_eq!(
            HardwareButton::parse("action").unwrap(),
            HardwareButton::Action
        );
        assert_eq!(
            HardwareButton::parse("action_button").unwrap(),
            HardwareButton::Action
        );
        assert_eq!(
            HardwareButton::parse("ring_silent_action").unwrap(),
            HardwareButton::Action
        );
        assert_eq!(HardwareButton::Action.default_press_ms(), 120);
        assert_eq!(HardwareButton::Action.usage_page_and_code(), (0x0B, 0x2D));
        assert_eq!(
            HardwareButton::Action.hid_usage_sequence(),
            vec![(TELEPHONY_USAGE_PAGE, 0x002D)]
        );

        assert_eq!(
            HardwareButton::parse("camera").unwrap(),
            HardwareButton::CameraControl
        );
        assert_eq!(
            HardwareButton::parse("camera_control").unwrap(),
            HardwareButton::CameraControl
        );
        assert_eq!(
            HardwareButton::parse("shutter").unwrap(),
            HardwareButton::CameraControl
        );
        assert_eq!(HardwareButton::CameraControl.default_press_ms(), 100);
        assert_eq!(
            HardwareButton::CameraControl.usage_page_and_code(),
            (0xFF00, 0x66)
        );
        assert_eq!(
            HardwareButton::CameraControl.hid_usage_sequence(),
            vec![(APPLE_VENDOR_USAGE_PAGE, 0x0066)]
        );

        // Custom page:usage parsing (hex, decimal, and raw: prefix)
        assert_eq!(
            HardwareButton::parse("0xFF01:0x0001").unwrap(),
            HardwareButton::Custom {
                usage_page: APPLE_VENDOR_KEYBOARD_PAGE,
                usage: 0x0001,
            }
        );
        assert_eq!(
            HardwareButton::parse("raw:0x0C:0x40").unwrap(),
            HardwareButton::Custom {
                usage_page: 0x0C,
                usage: 0x40,
            }
        );
        let top_case = HardwareButton::parse("255:3").unwrap();
        assert_eq!(
            top_case,
            HardwareButton::Custom {
                usage_page: APPLE_VENDOR_TOP_CASE_PAGE,
                usage: 3,
            }
        );
        assert_eq!(top_case.usage_page_and_code(), (0x00FF, 3));
        assert_eq!(top_case.hid_usage_sequence(), vec![(0x00FF, 3)]);

        assert!(HardwareButton::parse("invalid").is_err());
        assert!(HardwareButton::parse("0xFF01:").is_err());
        assert!(HardwareButton::parse("raw:0x0C:0x40:0x01").is_err());
    }

    #[test]
    fn parse_key_combo_handles_plus_and_rejects_malformed_separators() {
        let plus_only = super::parse_key_combo("+").unwrap();
        assert_eq!(plus_only.modifiers, vec![super::MOD_LEFT_SHIFT]);
        assert_eq!(plus_only.usage, 0x2E);

        let cmd_plus = super::parse_key_combo("cmd++").unwrap();
        assert_eq!(
            cmd_plus.modifiers,
            vec![super::MOD_LEFT_GUI, super::MOD_LEFT_SHIFT]
        );
        assert_eq!(cmd_plus.usage, 0x2E);

        let cmd_named_plus = super::parse_key_combo("cmd+plus").unwrap();
        assert_eq!(cmd_named_plus, cmd_plus);

        // Deduplicate explicit shift with implicit plus shift.
        let cmd_shift_plus = super::parse_key_combo("cmd+shift++").unwrap();
        assert_eq!(cmd_shift_plus, cmd_plus);

        // Malformed empty tokens / trailing separators must fail closed.
        for bad in ["cmd++v", "cmd+v+", "cmd+", "+v", "++", ""] {
            assert!(
                super::parse_key_combo(bad).is_err(),
                "malformed combo {bad:?} must be rejected"
            );
        }
    }
}
