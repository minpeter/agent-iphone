//! Native macOS `AXUIElement` + `CGEvent` FFI fast path for Xcode Simulator.app.
//!
//! Eliminates `/usr/bin/osascript -l JavaScript` (~150–300 ms per gesture or AX dump)
//! on macOS by calling `ApplicationServices` (`AXUIElement`) and `CoreGraphics` (`CGEvent`)
//! directly in-process. Falls back cleanly to JXA in [`crate::driver::IosSimulatorDriver`]
//! whenever Accessibility permissions are missing or the native FFI call fails.
//!
//! All geometry, coordinate-mapping, pinch-trajectory, key-event, and AX-screen conversion
//! helpers are pure Rust and compiled across all platforms (Linux, macOS, Windows) so they
//! are fully unit-tested offline.

use agent_iphone_protocol::{AxAppInfo, AxElement, AxRect, AxScreen};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Global macOS screen bounds of the Simulator `iOSContentGroup` viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimContentBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl SimContentBounds {
    /// Fallback bounds derived from the outer Simulator.app window minus the 28pt titlebar.
    pub fn fallback_from_window(wx: f64, wy: f64, ww: f64, wh: f64) -> Self {
        Self {
            x: wx,
            y: wy + 28.0,
            width: ww.max(1.0),
            height: (wh - 28.0).max(1.0),
        }
    }

    /// Map normalized 16-bit HID coordinates `(0..=65535)` into global macOS screen points.
    pub fn hid_to_global(&self, hx: u16, hy: u16) -> (f64, f64) {
        let gx = self.x + (f64::from(hx) / 65535.0) * self.width;
        let gy = self.y + (f64::from(hy) / 65535.0) * self.height;
        (gx, gy)
    }
}

/// Cross-platform keyboard event specification shared by native macOS `CGEvent` FFI and JXA fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimKeyEvent {
    pub keycode: u16,
    #[serde(default)]
    pub cmd: bool,
    #[serde(default)]
    pub shift: bool,
    #[serde(default)]
    pub alt: bool,
    #[serde(default)]
    pub ctrl: bool,
}

impl SimKeyEvent {
    pub const fn key(keycode: u16) -> Self {
        Self {
            keycode,
            cmd: false,
            shift: false,
            alt: false,
            ctrl: false,
        }
    }

    /// Compute the macOS `CGEventFlags` bitmask for this key event.
    pub const fn cg_event_flags(&self) -> u64 {
        const MASK_SHIFT: u64 = 0x0002_0000;
        const MASK_CONTROL: u64 = 0x0004_0000;
        const MASK_ALTERNATE: u64 = 0x0008_0000;
        const MASK_COMMAND: u64 = 0x0010_0000;

        let mut flags = 0u64;
        if self.cmd {
            flags |= MASK_COMMAND;
        }
        if self.shift {
            flags |= MASK_SHIFT;
        }
        if self.alt {
            flags |= MASK_ALTERNATE;
        }
        if self.ctrl {
            flags |= MASK_CONTROL;
        }
        flags
    }

    /// Serialize to the JSON format consumed by `SIM_JXA_KEY_SCRIPT`.
    pub fn to_jxa_json_value(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("keycode".to_string(), Value::from(self.keycode));
        if self.cmd {
            obj.insert("cmd".to_string(), Value::Bool(true));
        }
        if self.shift {
            obj.insert("shift".to_string(), Value::Bool(true));
        }
        if self.alt {
            obj.insert("alt".to_string(), Value::Bool(true));
        }
        if self.ctrl {
            obj.insert("ctrl".to_string(), Value::Bool(true));
        }
        Value::Object(obj)
    }
}

/// Pointer/touch gesture action performed against Simulator.app.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimPointerAction {
    Tap {
        hx: u16,
        hy: u16,
    },
    DoubleTap {
        hx: u16,
        hy: u16,
    },
    LongPress {
        hx: u16,
        hy: u16,
        hold_secs: f64,
    },
    Drag {
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
        duration_secs: f64,
        steps: usize,
    },
    Pinch {
        cx: u16,
        cy: u16,
        scale: f64,
        rotate_deg: f64,
        duration_secs: f64,
        steps: usize,
    },
}

/// Computed global-coordinate trajectory for a Simulator Option-drag pinch/rotate gesture.
#[derive(Debug, Clone, PartialEq)]
pub struct PinchTrajectory {
    pub start: (f64, f64),
    pub steps: Vec<(f64, f64)>,
    pub end: (f64, f64),
}

/// Compute the start, intermediate points, and end trajectory for Simulator Option-drag pinch/rotate.
pub fn compute_pinch_trajectory(
    bounds: SimContentBounds,
    cx: u16,
    cy: u16,
    scale: f64,
    rotate_deg: f64,
    steps: usize,
) -> PinchTrajectory {
    let (center_x, center_y) = bounds.hid_to_global(cx, cy);
    let clamped_scale = scale.clamp(0.15, 4.0);
    let rot_rad = rotate_deg * std::f64::consts::PI / 180.0;
    let clamped_steps = steps.clamp(4, 40);

    let min_dim = bounds.width.min(bounds.height);
    let base_r = min_dim * 0.18;
    let r_start = if clamped_scale >= 1.0 {
        (base_r / clamped_scale).max(16.0)
    } else {
        base_r
    };
    let r_end = if clamped_scale >= 1.0 {
        (base_r * clamped_scale.min(2.0)).min(min_dim * 0.42)
    } else {
        (base_r * clamped_scale).max(14.0)
    };

    let start = (center_x + r_start, center_y);
    let mut mid = Vec::with_capacity(clamped_steps);
    for i in 1..=clamped_steps {
        let t = i as f64 / clamped_steps as f64;
        let r = r_start + (r_end - r_start) * t;
        let ang = rot_rad * t;
        mid.push((center_x + r * ang.cos(), center_y + r * ang.sin()));
    }
    let end = (
        center_x + r_end * rot_rad.cos(),
        center_y + r_end * rot_rad.sin(),
    );
    PinchTrajectory {
        start,
        steps: mid,
        end,
    }
}

/// Raw accessibility node extracted via native macOS `AXUIElement` FFI.
#[derive(Debug, Clone, PartialEq)]
pub struct SimAxRawNode {
    pub role: String,
    pub label: String,
    pub value: String,
    pub identifier: String,
    pub enabled: bool,
    pub focused: bool,
    pub frame: Option<AxRect>,
    pub depth: usize,
}

/// Raw accessibility tree snapshot extracted via native macOS `AXUIElement` FFI.
#[derive(Debug, Clone, PartialEq)]
pub struct SimAxRawDump {
    pub width: f64,
    pub height: f64,
    pub window_title: String,
    pub elements: Vec<SimAxRawNode>,
}

/// Map a macOS `AX*` role string to the canonical normalized `agent-iphone` role name.
pub fn map_macos_ax_role_name(raw_role: &str) -> String {
    match raw_role.trim() {
        "AXApplication" => "application",
        "AXWindow" => "window",
        "AXButton" => "button",
        "AXStaticText" => "text",
        "AXTextField" => "text_field",
        "AXSecureTextField" => "secure_text_field",
        "AXTextArea" => "text_area",
        "AXCheckBox" | "AXSwitch" => "switch",
        "AXRadioButton" | "AXTabGroup" => "tab",
        "AXSlider" => "slider",
        "AXLink" => "link",
        "AXImage" => "image",
        "AXScrollArea" => "scroll_view",
        "AXHeading" => "heading",
        "AXCell" | "AXRow" => "cell",
        "AXGroup" => "group",
        other => {
            let stripped = other.strip_prefix("AX").unwrap_or(other);
            if stripped.is_empty() {
                "other"
            } else {
                return stripped.to_ascii_lowercase();
            }
        }
    }
    .to_string()
}

impl SimAxRawDump {
    /// Convert a native macOS `AXUIElement` tree dump into a normalized [`AxScreen`].
    ///
    /// Strictly redacts `AXSecureTextField` values to `None` matching JXA parity.
    pub fn into_ax_screen(
        self,
        default_width: f64,
        default_height: f64,
        include_offscreen: bool,
    ) -> AxScreen {
        let width = if self.width.is_finite() && self.width > 0.0 {
            self.width
        } else {
            default_width
        };
        let height = if self.height.is_finite() && self.height > 0.0 {
            self.height
        } else {
            default_height
        };

        let mut apps = Vec::new();
        let title = self.window_title.trim();
        if !title.is_empty() {
            apps.push(AxAppInfo {
                name: Some(title.to_string()),
                pid: 0,
                bundle_id: None,
            });
        }

        let mut elements = Vec::new();
        for (idx, item) in self.elements.into_iter().enumerate() {
            let role = map_macos_ax_role_name(&item.role);
            let label = {
                let t = item.label.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            };
            let value = if item.role == "AXSecureTextField" || role == "secure_text_field" {
                None
            } else {
                let t = item.value.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            };
            let identifier = {
                let t = item.identifier.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            };
            let frame = item.frame.map(|f| AxRect {
                x: f.x,
                y: f.y,
                w: f.w.max(0.0),
                h: f.h.max(0.0),
            });
            let on_screen = frame.is_some_and(|f| {
                f.w > 0.0
                    && f.h > 0.0
                    && f.x < width
                    && f.y < height
                    && (f.x + f.w) > 0.0
                    && (f.y + f.h) > 0.0
            });
            if !include_offscreen && !on_screen {
                continue;
            }
            elements.push(AxElement {
                id: format!("sim_{:04x}", idx + 1),
                role,
                label,
                value,
                identifier,
                hint: None,
                frame,
                traits: Vec::new(),
                enabled: item.enabled,
                selected: false,
                focused: item.focused,
                parent: None,
                depth: item.depth,
                pid: 0,
                app_pid: None,
                on_screen,
                raw: None,
                key: None,
            });
        }

        let element_count = elements.len();
        AxScreen {
            width,
            height,
            apps,
            elements,
            element_count,
        }
    }
}

/// Returns `true` when `AGENT_IPHONE_SIM_FORCE_JXA` forces the legacy `osascript` JXA path.
pub fn sim_force_jxa_from_env() -> bool {
    std::env::var("AGENT_IPHONE_SIM_FORCE_JXA")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Returns `true` on macOS where native `AXUIElement`/`CGEvent` FFI is compiled in.
pub const fn native_macos_ffi_compiled() -> bool {
    cfg!(target_os = "macos")
}

/// Perform a pointer gesture via native macOS `AXUIElement` + `CGEvent` FFI.
/// Returns `Err` on non-macOS hosts or if macOS Accessibility/Simulator lookup fails.
pub fn native_perform_pointer_action(hint: &str, action: SimPointerAction) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        macos_native::perform_pointer_action(hint, action)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (hint, action);
        Err("native macOS AXUIElement/CGEvent FFI is only available on macOS".to_string())
    }
}

/// Inject keyboard events into Simulator.app via native macOS `CGEvent` FFI.
pub fn native_send_key_events(events: &[SimKeyEvent]) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        macos_native::send_key_events(events)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = events;
        Err("native macOS AXUIElement/CGEvent FFI is only available on macOS".to_string())
    }
}

/// Dump the Simulator.app Accessibility Tree via native macOS `AXUIElement` FFI.
pub fn native_dump_simulator_ax(hint: &str) -> Result<SimAxRawDump, String> {
    #[cfg(target_os = "macos")]
    {
        macos_native::dump_simulator_ax(hint)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = hint;
        Err("native macOS AXUIElement/CGEvent FFI is only available on macOS".to_string())
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod macos_native {
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr;
    use std::thread;
    use std::time::Duration;

    use agent_iphone_protocol::AxRect;

    use super::{
        SimAxRawDump, SimAxRawNode, SimContentBounds, SimKeyEvent, SimPointerAction,
        compute_pinch_trajectory,
    };

    type CFTypeRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFNumberRef = *const c_void;
    type CFBooleanRef = *const c_void;
    type CFIndex = isize;
    type CFTypeID = usize;
    type AXUIElementRef = *const c_void;
    type AXValueRef = *const c_void;
    type AXError = i32;
    type CGEventRef = *mut c_void;
    type CGEventSourceRef = *const c_void;
    type CGEventFlags = u64;
    type CGWindowListOption = u32;
    type CGWindowID = u32;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: i32 = 3;
    const K_AX_ERROR_SUCCESS: AXError = 0;
    const K_AX_VALUE_CGPOINT_TYPE: u32 = 1;
    const K_AX_VALUE_CGSIZE_TYPE: u32 = 2;

    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: CGWindowListOption = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: CGWindowListOption = 1 << 4;
    const K_CG_NULL_WINDOW_ID: CGWindowID = 0;

    const K_CG_HID_EVENT_TAP: u32 = 0;
    const K_CG_MOUSE_BUTTON_LEFT: u32 = 0;
    const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
    const K_CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
    const K_CG_EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
    const K_CG_MOUSE_EVENT_CLICK_STATE: u32 = 1;
    const K_CG_EVENT_FLAG_MASK_ALTERNATE: CGEventFlags = 0x0008_0000;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFAllocatorDefault: CFAllocatorRef;
        static kCFBooleanTrue: CFBooleanRef;

        fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;

        fn CFStringGetTypeID() -> CFTypeID;
        fn CFStringCreateWithBytes(
            alloc: CFAllocatorRef,
            bytes: *const u8,
            num_bytes: CFIndex,
            encoding: u32,
            is_external_representation: u8,
        ) -> CFStringRef;
        fn CFStringGetLength(the_string: CFStringRef) -> CFIndex;
        fn CFStringGetMaximumSizeForEncoding(length: CFIndex, encoding: u32) -> CFIndex;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: u32,
        ) -> u8;

        fn CFArrayGetTypeID() -> CFTypeID;
        fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> CFTypeRef;

        fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;

        fn CFNumberGetTypeID() -> CFTypeID;
        fn CFNumberGetValue(number: CFNumberRef, the_type: i32, value_ptr: *mut c_void) -> u8;

        fn CFBooleanGetTypeID() -> CFTypeID;
        fn CFBooleanGetValue(boolean: CFBooleanRef) -> u8;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGWindowListCopyWindowInfo(
            option: CGWindowListOption,
            relative_to_window: CGWindowID,
        ) -> CFArrayRef;

        fn CGEventCreateMouseEvent(
            source: CGEventSourceRef,
            mouse_type: u32,
            mouse_cursor_position: CGPoint,
            mouse_button: u32,
        ) -> CGEventRef;
        fn CGEventCreateKeyboardEvent(
            source: CGEventSourceRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CGEventRef;
        fn CGEventSetFlags(event: CGEventRef, flags: CGEventFlags);
        fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
        fn CGEventPost(tap: u32, event: CGEventRef);
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementSetAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> AXError;
        fn AXValueGetValue(value: AXValueRef, the_type: u32, value_ptr: *mut c_void) -> bool;
    }

    /// RAII wrapper ensuring every owned CoreFoundation / AX object is released cleanly.
    struct OwnedCf(CFTypeRef);

    impl OwnedCf {
        fn from_owned(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() { None } else { Some(Self(ptr)) }
        }

        fn retain(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                // SAFETY: `ptr` is a valid non-null CFTypeRef borrowed from a CF container.
                Some(Self(unsafe { CFRetain(ptr) }))
            }
        }

        fn as_ptr(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for OwnedCf {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created or retained and is released once on drop.
                unsafe { CFRelease(self.0) };
            }
        }
    }

    fn cf_string(s: &str) -> Option<OwnedCf> {
        // SAFETY: `s.as_ptr()` is valid UTF-8 for `s.len()` bytes.
        let ptr = unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                s.as_ptr(),
                s.len() as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
                0,
            )
        };
        OwnedCf::from_owned(ptr)
    }

    fn cf_to_string(cf: CFTypeRef) -> Option<String> {
        if cf.is_null() {
            return None;
        }
        // SAFETY: Type-checked against `CFStringGetTypeID()` before calling CFString APIs.
        unsafe {
            if CFGetTypeID(cf) != CFStringGetTypeID() {
                return None;
            }
            let len = CFStringGetLength(cf);
            let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
            let mut buf = vec![0u8; (max_size.max(1)) as usize];
            if CFStringGetCString(
                cf,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
            ) == 0
            {
                return None;
            }
            CStr::from_ptr(buf.as_ptr() as *const c_char)
                .to_str()
                .ok()
                .map(ToOwned::to_owned)
        }
    }

    fn cf_to_i32(cf: CFTypeRef) -> Option<i32> {
        if cf.is_null() {
            return None;
        }
        // SAFETY: Type-checked against `CFNumberGetTypeID()`.
        unsafe {
            if CFGetTypeID(cf) != CFNumberGetTypeID() {
                return None;
            }
            let mut out: i32 = 0;
            if CFNumberGetValue(
                cf,
                K_CF_NUMBER_SINT32_TYPE,
                (&mut out as *mut i32).cast::<c_void>(),
            ) != 0
            {
                Some(out)
            } else {
                None
            }
        }
    }

    fn cf_to_bool(cf: CFTypeRef) -> Option<bool> {
        if cf.is_null() {
            return None;
        }
        // SAFETY: Type-checked against `CFBooleanGetTypeID()`.
        unsafe {
            if CFGetTypeID(cf) != CFBooleanGetTypeID() {
                return None;
            }
            Some(CFBooleanGetValue(cf) != 0)
        }
    }

    fn ax_copy_attr(el: AXUIElementRef, attr: &str) -> Option<OwnedCf> {
        let key = cf_string(attr)?;
        let mut out: CFTypeRef = ptr::null();
        // SAFETY: `el` and `key` are valid non-null CF references; `out` receives a +1 ref on success.
        let err = unsafe { AXUIElementCopyAttributeValue(el, key.as_ptr(), &mut out) };
        if err == K_AX_ERROR_SUCCESS {
            OwnedCf::from_owned(out)
        } else {
            None
        }
    }

    fn ax_string_attr(el: AXUIElementRef, attr: &str) -> Option<String> {
        let val = ax_copy_attr(el, attr)?;
        cf_to_string(val.as_ptr())
    }

    fn ax_bool_attr(el: AXUIElementRef, attr: &str) -> Option<bool> {
        let val = ax_copy_attr(el, attr)?;
        cf_to_bool(val.as_ptr())
    }

    fn ax_point_attr(el: AXUIElementRef, attr: &str) -> Option<CGPoint> {
        let val = ax_copy_attr(el, attr)?;
        let mut pt = CGPoint::default();
        // SAFETY: `AXValueGetValue` validates the wrapped AXValue type before writing `pt`.
        let ok = unsafe {
            AXValueGetValue(
                val.as_ptr(),
                K_AX_VALUE_CGPOINT_TYPE,
                (&mut pt as *mut CGPoint).cast::<c_void>(),
            )
        };
        ok.then_some(pt)
    }

    fn ax_size_attr(el: AXUIElementRef, attr: &str) -> Option<CGSize> {
        let val = ax_copy_attr(el, attr)?;
        let mut sz = CGSize::default();
        // SAFETY: `AXValueGetValue` validates the wrapped AXValue type before writing `sz`.
        let ok = unsafe {
            AXValueGetValue(
                val.as_ptr(),
                K_AX_VALUE_CGSIZE_TYPE,
                (&mut sz as *mut CGSize).cast::<c_void>(),
            )
        };
        ok.then_some(sz)
    }

    fn ax_children(el: AXUIElementRef) -> Vec<OwnedCf> {
        let Some(arr) = ax_copy_attr(el, "AXChildren") else {
            return Vec::new();
        };
        // SAFETY: Type-checked against `CFArrayGetTypeID()` before indexing.
        unsafe {
            if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
                return Vec::new();
            }
            let count = CFArrayGetCount(arr.as_ptr());
            let mut out = Vec::with_capacity(count.max(0) as usize);
            for i in 0..count {
                let item = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if let Some(retained) = OwnedCf::retain(item) {
                    out.push(retained);
                }
            }
            out
        }
    }

    /// Locate Simulator.app PID via `CGWindowListCopyWindowInfo`.
    fn find_simulator_pid() -> Result<i32, String> {
        let list_ptr = unsafe {
            CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                K_CG_NULL_WINDOW_ID,
            )
        };
        let list = OwnedCf::from_owned(list_ptr)
            .ok_or_else(|| "CGWindowListCopyWindowInfo returned null".to_string())?;
        let owner_key = cf_string("kCGWindowOwnerName").ok_or("CFString allocation failed")?;
        let pid_key = cf_string("kCGWindowOwnerPID").ok_or("CFString allocation failed")?;

        // SAFETY: `list` is a valid CFArray of CFDictionary window entries.
        unsafe {
            let count = CFArrayGetCount(list.as_ptr());
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(list.as_ptr(), i);
                if dict.is_null() {
                    continue;
                }
                let owner_val = CFDictionaryGetValue(dict, owner_key.as_ptr());
                if cf_to_string(owner_val).as_deref() == Some("Simulator") {
                    let pid_val = CFDictionaryGetValue(dict, pid_key.as_ptr());
                    if let Some(pid) = cf_to_i32(pid_val) {
                        return Ok(pid);
                    }
                }
            }
        }
        Err("No on-screen Simulator.app window found".to_string())
    }

    fn find_ios_content_group(el: AXUIElementRef, depth: usize) -> Option<OwnedCf> {
        if depth > 6 {
            return None;
        }
        let desc = ax_string_attr(el, "AXDescription").unwrap_or_default();
        let sub = ax_string_attr(el, "AXSubrole").unwrap_or_default();
        if desc == "iOSContentGroup" || sub == "iOSContentGroup" {
            return OwnedCf::retain(el);
        }
        for child in ax_children(el) {
            if let Some(found) = find_ios_content_group(child.as_ptr(), depth + 1) {
                return Some(found);
            }
        }
        None
    }

    fn foreground_simulator_app(app_el: AXUIElementRef) {
        if let Some(key) = cf_string("AXFrontmost") {
            // SAFETY: `app_el`, `key`, and `kCFBooleanTrue` are valid non-null CF references.
            unsafe {
                let _ = AXUIElementSetAttributeValue(app_el, key.as_ptr(), kCFBooleanTrue);
            }
        }
    }

    struct ResolvedSimulatorWindow {
        app_el: OwnedCf,
        root_el: OwnedCf,
        window_title: String,
        bounds: SimContentBounds,
    }

    fn resolve_simulator_window(hint: &str) -> Result<ResolvedSimulatorWindow, String> {
        // SAFETY: `AXIsProcessTrusted` has no preconditions.
        if !unsafe { AXIsProcessTrusted() } {
            return Err(
                "macOS Accessibility permission (AXIsProcessTrusted) is not granted".into(),
            );
        }
        let pid = find_simulator_pid()?;
        let app_el = OwnedCf::from_owned(unsafe { AXUIElementCreateApplication(pid) })
            .ok_or_else(|| format!("AXUIElementCreateApplication({pid}) returned null"))?;

        let wins_cf = ax_copy_attr(app_el.as_ptr(), "AXWindows")
            .ok_or_else(|| "Failed to query AXWindows from Simulator.app".to_string())?;
        let mut windows = Vec::new();
        // SAFETY: Type-checked as CFArray before indexing.
        unsafe {
            if CFGetTypeID(wins_cf.as_ptr()) == CFArrayGetTypeID() {
                let count = CFArrayGetCount(wins_cf.as_ptr());
                for i in 0..count {
                    let w = CFArrayGetValueAtIndex(wins_cf.as_ptr(), i);
                    if let Some(r) = OwnedCf::retain(w) {
                        windows.push(r);
                    }
                }
            }
        }
        if windows.is_empty() {
            return Err("No open Simulator.app AXWindow found".to_string());
        }

        let hint_lower = hint.trim().to_ascii_lowercase();
        let mut selected_idx = 0usize;
        if !hint_lower.is_empty() && hint_lower != "booted" {
            for (idx, w) in windows.iter().enumerate() {
                let title = ax_string_attr(w.as_ptr(), "AXTitle")
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if title.contains(&hint_lower) {
                    selected_idx = idx;
                    break;
                }
            }
        }
        let win = windows.swap_remove(selected_idx);
        let window_title = ax_string_attr(win.as_ptr(), "AXTitle").unwrap_or_default();

        let w_pos = ax_point_attr(win.as_ptr(), "AXPosition").unwrap_or_default();
        let w_size = ax_size_attr(win.as_ptr(), "AXSize").unwrap_or(CGSize {
            width: 393.0,
            height: 880.0,
        });
        let mut bounds =
            SimContentBounds::fallback_from_window(w_pos.x, w_pos.y, w_size.width, w_size.height);
        let mut root_el = win;

        if let Some(cg) = find_ios_content_group(root_el.as_ptr(), 0) {
            if let (Some(cp), Some(cs)) = (
                ax_point_attr(cg.as_ptr(), "AXPosition"),
                ax_size_attr(cg.as_ptr(), "AXSize"),
            ) {
                bounds = SimContentBounds {
                    x: cp.x,
                    y: cp.y,
                    width: cs.width.max(1.0),
                    height: cs.height.max(1.0),
                };
                root_el = cg;
            }
        }

        Ok(ResolvedSimulatorWindow {
            app_el,
            root_el,
            window_title,
            bounds,
        })
    }

    fn post_mouse(ev_type: u32, x: f64, y: f64, flags: CGEventFlags, click_state: i64) {
        // SAFETY: CoreGraphics `CGEventCreateMouseEvent`/`CGEventPost`/`CFRelease` with valid args.
        unsafe {
            let ev = CGEventCreateMouseEvent(
                ptr::null(),
                ev_type,
                CGPoint { x, y },
                K_CG_MOUSE_BUTTON_LEFT,
            );
            if ev.is_null() {
                return;
            }
            if flags != 0 {
                CGEventSetFlags(ev, flags);
            }
            if click_state != 0 {
                CGEventSetIntegerValueField(ev, K_CG_MOUSE_EVENT_CLICK_STATE, click_state);
            }
            CGEventPost(K_CG_HID_EVENT_TAP, ev);
            CFRelease(ev.cast::<c_void>());
        }
    }

    pub fn perform_pointer_action(hint: &str, action: SimPointerAction) -> Result<(), String> {
        let resolved = resolve_simulator_window(hint)?;
        foreground_simulator_app(resolved.app_el.as_ptr());
        let b = resolved.bounds;

        match action {
            SimPointerAction::Tap { hx, hy } => {
                let (x, y) = b.hid_to_global(hx, hy);
                post_mouse(K_CG_EVENT_LEFT_MOUSE_DOWN, x, y, 0, 1);
                thread::sleep(Duration::from_millis(30));
                post_mouse(K_CG_EVENT_LEFT_MOUSE_UP, x, y, 0, 1);
            }
            SimPointerAction::DoubleTap { hx, hy } => {
                let (x, y) = b.hid_to_global(hx, hy);
                post_mouse(K_CG_EVENT_LEFT_MOUSE_DOWN, x, y, 0, 1);
                thread::sleep(Duration::from_millis(20));
                post_mouse(K_CG_EVENT_LEFT_MOUSE_UP, x, y, 0, 1);
                thread::sleep(Duration::from_millis(60));
                post_mouse(K_CG_EVENT_LEFT_MOUSE_DOWN, x, y, 0, 2);
                thread::sleep(Duration::from_millis(20));
                post_mouse(K_CG_EVENT_LEFT_MOUSE_UP, x, y, 0, 2);
            }
            SimPointerAction::LongPress { hx, hy, hold_secs } => {
                let (x, y) = b.hid_to_global(hx, hy);
                let hold = hold_secs.clamp(0.1, 15.0);
                post_mouse(K_CG_EVENT_LEFT_MOUSE_DOWN, x, y, 0, 1);
                thread::sleep(Duration::from_secs_f64(hold));
                post_mouse(K_CG_EVENT_LEFT_MOUSE_UP, x, y, 0, 1);
            }
            SimPointerAction::Drag {
                x1,
                y1,
                x2,
                y2,
                duration_secs,
                steps,
            } => {
                let (sx, sy) = b.hid_to_global(x1, y1);
                let (ex, ey) = b.hid_to_global(x2, y2);
                let dur = duration_secs.clamp(0.05, 10.0);
                let clamped_steps = steps.clamp(2, 60);
                let dt = Duration::from_secs_f64(dur / clamped_steps as f64);
                post_mouse(K_CG_EVENT_LEFT_MOUSE_DOWN, sx, sy, 0, 1);
                for i in 1..=clamped_steps {
                    let t = i as f64 / clamped_steps as f64;
                    thread::sleep(dt);
                    post_mouse(
                        K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                        sx + (ex - sx) * t,
                        sy + (ey - sy) * t,
                        0,
                        1,
                    );
                }
                post_mouse(K_CG_EVENT_LEFT_MOUSE_UP, ex, ey, 0, 1);
            }
            SimPointerAction::Pinch {
                cx,
                cy,
                scale,
                rotate_deg,
                duration_secs,
                steps,
            } => {
                let dur = duration_secs.clamp(0.05, 10.0);
                let traj = compute_pinch_trajectory(b, cx, cy, scale, rotate_deg, steps);
                let dt = Duration::from_secs_f64(dur / (traj.steps.len().max(1) as f64));
                post_mouse(
                    K_CG_EVENT_LEFT_MOUSE_DOWN,
                    traj.start.0,
                    traj.start.1,
                    K_CG_EVENT_FLAG_MASK_ALTERNATE,
                    1,
                );
                for (mx, my) in traj.steps {
                    thread::sleep(dt);
                    post_mouse(
                        K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                        mx,
                        my,
                        K_CG_EVENT_FLAG_MASK_ALTERNATE,
                        1,
                    );
                }
                post_mouse(
                    K_CG_EVENT_LEFT_MOUSE_UP,
                    traj.end.0,
                    traj.end.1,
                    K_CG_EVENT_FLAG_MASK_ALTERNATE,
                    1,
                );
            }
        }
        Ok(())
    }

    pub fn send_key_events(events: &[SimKeyEvent]) -> Result<(), String> {
        if events.is_empty() {
            return Ok(());
        }
        // SAFETY: `AXIsProcessTrusted` has no preconditions.
        if !unsafe { AXIsProcessTrusted() } {
            return Err(
                "macOS Accessibility permission (AXIsProcessTrusted) is not granted".into(),
            );
        }
        if let Ok(pid) = find_simulator_pid() {
            if let Some(app_el) = OwnedCf::from_owned(unsafe { AXUIElementCreateApplication(pid) })
            {
                foreground_simulator_app(app_el.as_ptr());
            }
        }
        for spec in events {
            let flags = spec.cg_event_flags();
            // SAFETY: CoreGraphics keyboard event creation/posting/release with valid args.
            unsafe {
                let down = CGEventCreateKeyboardEvent(ptr::null(), spec.keycode, true);
                if !down.is_null() {
                    if flags != 0 {
                        CGEventSetFlags(down, flags);
                    }
                    CGEventPost(K_CG_HID_EVENT_TAP, down);
                    CFRelease(down.cast::<c_void>());
                }
            }
            thread::sleep(Duration::from_millis(15));
            unsafe {
                let up = CGEventCreateKeyboardEvent(ptr::null(), spec.keycode, false);
                if !up.is_null() {
                    if flags != 0 {
                        CGEventSetFlags(up, flags);
                    }
                    CGEventPost(K_CG_HID_EVENT_TAP, up);
                    CFRelease(up.cast::<c_void>());
                }
            }
            thread::sleep(Duration::from_millis(20));
        }
        Ok(())
    }

    fn walk_ax_tree(
        el: AXUIElementRef,
        origin_x: f64,
        origin_y: f64,
        depth: usize,
        max_nodes: usize,
        out: &mut Vec<SimAxRawNode>,
    ) {
        if depth > 24 || out.len() >= max_nodes {
            return;
        }
        let role = ax_string_attr(el, "AXRole").unwrap_or_else(|| "AXUnknown".to_string());
        let label = ax_string_attr(el, "AXTitle")
            .filter(|s| !s.is_empty())
            .or_else(|| ax_string_attr(el, "AXDescription"))
            .unwrap_or_default();
        let value = if role == "AXSecureTextField" {
            String::new()
        } else {
            ax_string_attr(el, "AXValue").unwrap_or_default()
        };
        let identifier = ax_string_attr(el, "AXIdentifier").unwrap_or_default();
        let enabled = ax_bool_attr(el, "AXEnabled").unwrap_or(true);
        let focused = ax_bool_attr(el, "AXFocused").unwrap_or(false);
        let frame = match (ax_point_attr(el, "AXPosition"), ax_size_attr(el, "AXSize")) {
            (Some(p), Some(s)) => Some(AxRect {
                x: p.x - origin_x,
                y: p.y - origin_y,
                w: s.width.max(0.0),
                h: s.height.max(0.0),
            }),
            _ => None,
        };
        out.push(SimAxRawNode {
            role,
            label,
            value,
            identifier,
            enabled,
            focused,
            frame,
            depth,
        });
        for child in ax_children(el) {
            walk_ax_tree(
                child.as_ptr(),
                origin_x,
                origin_y,
                depth + 1,
                max_nodes,
                out,
            );
        }
    }

    pub fn dump_simulator_ax(hint: &str) -> Result<SimAxRawDump, String> {
        let resolved = resolve_simulator_window(hint)?;
        let mut elements = Vec::new();
        walk_ax_tree(
            resolved.root_el.as_ptr(),
            resolved.bounds.x,
            resolved.bounds.y,
            0,
            400,
            &mut elements,
        );
        Ok(SimAxRawDump {
            width: resolved.bounds.width,
            height: resolved.bounds.height,
            window_title: resolved.window_title,
            elements,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_bounds_and_hid_mapping_match_jxa_geometry() {
        let b = SimContentBounds::fallback_from_window(100.0, 50.0, 393.0, 880.0);
        assert_eq!(b.x, 100.0);
        assert_eq!(b.y, 78.0);
        assert_eq!(b.width, 393.0);
        assert_eq!(b.height, 852.0);

        let (lx, ly) = b.hid_to_global(0, 0);
        assert!((lx - 100.0).abs() < 1e-6);
        assert!((ly - 78.0).abs() < 1e-6);

        let (rx, ry) = b.hid_to_global(65535, 65535);
        assert!((rx - 493.0).abs() < 1e-6);
        assert!((ry - 930.0).abs() < 1e-6);
    }

    #[test]
    fn key_event_flags_and_jxa_serialization_match() {
        let ev = SimKeyEvent {
            keycode: 4,
            cmd: true,
            shift: true,
            alt: false,
            ctrl: false,
        };
        assert_eq!(ev.cg_event_flags(), 0x0010_0000 | 0x0002_0000);
        let json = ev.to_jxa_json_value();
        assert_eq!(json["keycode"], 4);
        assert_eq!(json["cmd"], true);
        assert_eq!(json["shift"], true);
        assert!(json.get("alt").is_none());
    }

    #[test]
    fn pinch_trajectory_expands_on_zoom_in_and_contracts_on_zoom_out() {
        let b = SimContentBounds {
            x: 0.0,
            y: 0.0,
            width: 400.0,
            height: 800.0,
        };
        let traj_in = compute_pinch_trajectory(b, 32768, 32768, 2.0, 0.0, 8);
        assert_eq!(traj_in.steps.len(), 8);
        assert!(
            traj_in.end.0 > traj_in.start.0,
            "zoom-in should move outward from center"
        );

        let traj_out = compute_pinch_trajectory(b, 32768, 32768, 0.5, 0.0, 8);
        assert_eq!(traj_out.steps.len(), 8);
        assert!(
            traj_out.end.0 < traj_out.start.0,
            "zoom-out should move inward toward center"
        );
    }

    #[test]
    fn native_ax_dump_converts_to_ax_screen_and_redacts_secure_fields() {
        let dump = SimAxRawDump {
            width: 393.0,
            height: 852.0,
            window_title: "iPhone 16 Pro — iOS 27.0".to_string(),
            elements: vec![
                SimAxRawNode {
                    role: "AXButton".to_string(),
                    label: "Sign In".to_string(),
                    value: String::new(),
                    identifier: "login_btn".to_string(),
                    enabled: true,
                    focused: false,
                    frame: Some(AxRect {
                        x: 20.0,
                        y: 300.0,
                        w: 353.0,
                        h: 48.0,
                    }),
                    depth: 1,
                },
                SimAxRawNode {
                    role: "AXSecureTextField".to_string(),
                    label: "Password".to_string(),
                    value: "super-secret-password".to_string(),
                    identifier: "pw_field".to_string(),
                    enabled: true,
                    focused: true,
                    frame: Some(AxRect {
                        x: 20.0,
                        y: 220.0,
                        w: 353.0,
                        h: 44.0,
                    }),
                    depth: 1,
                },
                SimAxRawNode {
                    role: "AXStaticText".to_string(),
                    label: "Offscreen".to_string(),
                    value: String::new(),
                    identifier: String::new(),
                    enabled: true,
                    focused: false,
                    frame: Some(AxRect {
                        x: 20.0,
                        y: 1200.0,
                        w: 100.0,
                        h: 20.0,
                    }),
                    depth: 2,
                },
            ],
        };

        let screen = dump.into_ax_screen(393.0, 852.0, false);
        assert_eq!(screen.element_count, 2);
        assert_eq!(screen.apps.len(), 1);
        assert_eq!(screen.elements[0].role, "button");
        assert_eq!(screen.elements[0].label.as_deref(), Some("Sign In"));
        assert_eq!(screen.elements[1].role, "secure_text_field");
        assert_eq!(
            screen.elements[1].value, None,
            "AXSecureTextField values must always be redacted"
        );
    }
}
