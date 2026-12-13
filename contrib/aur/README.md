# AUR packaging

Two things this package exists to prove:

1. **No `usbmuxd`.** The USB muxing that `usbmuxd` normally provides is done
   in-process by `agent-iphone-mux`, so the package has no daemon to enable and
   no system dependency on `usbmuxd` or `libusbmuxd`. `depends` is just
   `glibc` and `gcc-libs`.
2. **One install, then it works.** The udev rule that grants USB access ships in
   the package and is reloaded from `post_install`, so there is no manual rule to
   copy into `/etc/udev/rules.d` and no group to join.

## Files

| File | Purpose |
| --- | --- |
| `PKGBUILD` | `agent-iphone-bin`, built from the GitHub release tarballs |
| `agent-iphone-bin.install` | udev reload on install/upgrade + first-run hints |

`PKGBUILD` fetches the `contrib/` udev rule and systemd units from the release
tag, because the release archives only contain binaries, `LICENSE`, `LICENSE-MIT`,
`THIRD_PARTY_NOTICES`, `README.md`, and `SKILL.md`.

## Before publishing

The package points at `v${pkgver}` release assets, which do not exist until a
tag is pushed. To cut one:

```sh
git tag v0.3.0 && git push origin v0.3.0
```

`.github/workflows/release.yml` then builds `linux-x86_64` and `linux-arm64`
tarballs. Once the assets are up:

```sh
cd contrib/aur
updpkgsums                       # replaces the SKIP checksums
makepkg --printsrcinfo > .SRCINFO
makepkg -si                      # build and install locally to sanity check
namcap PKGBUILD PKGBUILD.pkg.tar.zst
```

## Publishing to the AUR

```sh
git clone ssh://aur@aur.archlinux.org/agent-iphone-bin.git
cp PKGBUILD agent-iphone-bin.install .SRCINFO agent-iphone-bin/
cd agent-iphone-bin && git add . && git commit -m "initial upload: v0.3.0" && git push
```

`namcap` will complain about the `SKIP` checksums until `updpkgsums` has run;
that is the only expected finding.

## Why not build from source?

`agent-iphone` pulls the ONNX Runtime and a vision model stack, so a
source package is a multi-gigabyte build. The `-bin` package is the practical
option; a source package would need `makedepends` for a C++ toolchain and
`options=('!lto')` to keep build times sane.
