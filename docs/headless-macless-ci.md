# Mac-Less iOS / Android Headless CI Architecture & Clean-Room Matrix

> **Audit Date:** 2026-12-13 (Primary-source verified against upstream repositories, licenses, `NOTICE.md`, and architecture docs.)

## 1. Executive Comparison Matrix

| Project | Stars / Lang | License (Source) | Host OS / Arch | Execution Mechanism | Automation Protocol Fit (`agent-iphone` / `agent-android`) | Performance / Footprint | Clean-Room & Legal Boundary |
|---|---|---|---|---|---|---|---|
| **`anshpay/simbox`** (`x86sim` + `reims-vgpu` + `xtool`) | ★3,023 / Python | **MIT** (orchestrator code only; zero Apple binaries bundled) | Linux `x86_64` (zero-VM sims & KVM) / `aarch64` (KVM only) | Rootless Darling + `x86sim` for ARM64 iOS/iPadOS/watchOS/tvOS 27.2 sims; QEMU/KVM + `reims-vgpu` Metal→Vulkan (`lavapipe` CPU fallback) for macOS 26/27 | **Partial**: provides its own CLI (`simbox native screenshot` 0.28s, `simbox turbo snapshot` 0.46s AX tree) & WDA/sim bridge; does **not** expose physical USB CoreDevice RSD/usbmuxd without a macOS VM | Warm sim boot ~10–30s; 3× screenshot 0.28s; AX snapshot 0.46s; KVM wake 316ms; slim 9-SDK 3.1 GiB | **HIGH RISK for OSS/Commercial CI**: `simbox/NOTICE.md` explicitly notes Apple Xcode/SDK SLA (§§2.1, 2.5, 2.7) and macOS SLA (§§2–3) prohibit running Xcode/Simulator runtimes/macOS on non-Apple hardware, even for local/CI tests (risk of cert revocation / ADP termination). **Never bundle in public OSS CI.** |
| **`mxhm11cr/WSM`** (Windows Subsystem for macOS) | ★7,264 / C++ | **Apache-2.0** (installer downloads macOS runtime at setup) | Windows 10/11 `x64` & `ARM64` (experimental v0.2.7) | Virtualized macOS Tahoe (exp. macOS 27) + `reims-vgpu` Metal→Vulkan + individual window streaming + USB device forwarding | **Indirect (Windows desktop)**: runs Xcode + iOS Simulator + USB passthrough inside a Windows-hosted macOS guest; not headless Linux CI | ~60fps streaming, ~30ms input latency; requires ≥16 GB RAM (≥8 GB + ≥6 vCPU guest) + Vulkan GPU | **HIGH RISK for OSS/Commercial CI**: Same Apple macOS SLA restriction on non-Apple hardware; Windows-only desktop focus. |
| **`tiann/iDroid`** (`ikernel`) | ★10,911 / C++ | **GPL-3.0** (**copyleft!**) | Android `arm64` (no root) or Linux `arm64` Docker (`--security-opt seccomp=unconfined`) | Direct `arm64` native userland execution of iPhone 14 IPSW via `seccomp` syscall interception (`ikernel`) + Metal→Vulkan | **Poor for CoreDevice**: boots real iOS SpringBoard (`SBDontLockEver`) with web panel at `127.0.0.1:8080`, **no** Apple `usbmuxd`/`lockdownd`/`CoreDevice` RSD stack | ~11 GB IPSW download, ~28 GB unpacked, ≥8 GB RAM, ~40 GB disk; `arm64` host mandatory (no `x86_64`) | **DOUBLE BLOCKER for OSS CI**: (1) **GPL-3.0** cannot be linked/embedded into MIT/Apache-2.0 crates; (2) requires downloading proprietary Apple IPSW under Apple's license; (3) `arm64` + `seccomp=unconfined` required. |
| **Android Cuttlefish** (`google/android-cuttlefish` + Meta `facebookincubator/cuttlefish-wearables`) | ★765 / C++ (`wearables` ★19) | **Apache-2.0** (AOSP / clean-room OSS) | Linux `x86_64` / `arm64` with `/dev/kvm` (+ macOS Apple Silicon via `cuttlefish-wearables`) | Native KVM/crosvm virtual Android device (`launch_cvd --gpu_mode=guest_swiftshader`) with full ADB over TCP (`127.0.0.1:6520`) & multi-instance support (`--num_instances=N`) | **100% Native Fit**: connects directly to `agent-android --serial 127.0.0.1:6520` (ADB, embedded MIT Helper DEX AX tree, scrcpy/screencap, `--canvas` multi-instance) | Boots in ~25–45s on Linux KVM; headless software GPU works with zero physical display/GPU | **100% CLEAN-ROOM CI SAFE**: Zero Apple SLA risk, zero copyleft contamination, official AOSP Apache-2.0 stack. |

---

## 2. Clean-Room 3-Tier CI Architecture

To maximize test depth while keeping public OSS CI **100% MIT/Apache-2.0 clean-room and Apple-SLA compliant**:

```text
Tier 0 (Every PR — GitHub standard `ubuntu-latest`, zero Apple/GPL binaries)
  ├── Architecture & license gate: `scripts/check-layers.py`
  ├── Rust strict quality gate: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace`
  ├── Headless multi-device `--canvas` smoke (`agent-iphone --mock canvas observe/act/status`)
  ├── MCP JSON-RPC 2.0 stdio contract smoke (`initialize` -> `tools/list` -> `phone_canvas`)
  └── `anomalyco/tear` deterministic MBT + PBT suite (`--runs 200 --concurrency 2 --schedule pct`)

Tier 1 (Opt-in / Nightly — Linux KVM runner, Clean-Room Apache-2.0)
  └── Android Cuttlefish (`launch_cvd --num_instances=2 --gpu_mode=guest_swiftshader`)
      └── Live ADB + AX + multi-device `agent-android canvas observe/act` E2E

Tier 2 (Opt-in / Release — Licensed Apple Silicon `macos-latest`, Apple-SLA Compliant)
  └── Official Xcode `xcrun simctl` (2 booted iOS Simulators)
      └── Live `agent-iphone --platform simulator canvas observe/act` E2E
```

### Clean-Room Rules Enforced
1. **Zero Apple copyrighted binaries, IPSWs, Xcode `.xip`, or DDI mirrors** are ever checked into the repo or cached in public CI artifacts.
2. **Zero GPL/AGPL runtime dependencies** (e.g. `tiann/iDroid`) are linked into Rust crates (`agent-android` enforces this via `deny.toml` + `scripts/check-layers.py`; `agent-iphone` enforces crate DAG & clean-room boundaries).
3. `simbox` / `WSM` / `iDroid` remain strictly **out-of-band research references**, never invoked by default CI jobs.

---

## 3. Running Local Headless CI Smoke on Linux

```bash
./scripts/ci-headless-smoke.sh
```

This script verifies the entire Tier 0 pipeline locally on any Linux workstation in minutes without touching a physical phone.
