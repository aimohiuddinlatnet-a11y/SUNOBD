# Third-party notices

L23 Music Studio is built on, and downloads, third-party software. Each component keeps its own licence. The
L23 project's own licence is in `LICENSE` (MIT).

## Remiqora (upstream of this desktop app)

L23 Music Studio's desktop shell and installer started from Remiqora.

- Copyright (c) 2026 Nikolay Cherkashin (inikolax)
- Licence: MIT. The full text is in `LICENSE` in this folder.
- https://github.com/inikolax/remiqora

## ACE-Step 1.5 (source in `external/ACE-Step-1.5`)

- Copyright (c) 2026 ACEStep
- Licence: MIT. The full text is in `external/ACE-Step-1.5/LICENSE`.

Model weights for ACE-Step and other engines are NOT covered by these MIT licences. Each model has its own licence and
gating (for example, a Hugging Face licence page you must accept). See the table below.

## Components downloaded at first run

Not inside the installer. Listed from `DISTRIBUTION_MANIFEST.md`. Entries marked TODO are not yet filled in.

| Component | Version / pin | Licence | Source and offer | Status |
|---|---|---|---|---|
| FFmpeg (Windows x64) | TODO: version from DISTRIBUTION_MANIFEST.md | LGPL v3 | TODO: source offer and mirror decision | TODO: counsel review |
| FFmpeg (macOS arm64) | TODO | TODO | TODO | NOT VERIFIED |
| uv | TODO: 0.12.17 | MIT / Apache-2.0 | astral-sh/uv | TODO: ship notices |
| Audio engine (audio.cpp) | TODO: v0.9.6 | TODO | TODO | not reviewed |
| stable-diffusion.cpp | TODO: master-1106-532d2c1 | TODO (MIT upstream) | TODO | not reviewed |
| ACE Music V1 Flash, Demucs, Stable Audio 3, Z-Image Turbo, Qwen, YuE and other model weights | TODO: see `desktop/manifest.json` | TODO: per-model licence | Hugging Face | not reviewed |

### FFmpeg statement (LGPLv3)

This software uses libraries from the FFmpeg project (https://ffmpeg.org) licensed under the LGPLv3. FFmpeg is
downloaded at first run as an unmodified third-party build and runs as a separate program. Source:
https://github.com/FFmpeg/FFmpeg (commit c00b149001). You can replace it by installing another FFmpeg shared build and
setting `FFMPEG_BIN_DIR`.

TODO: add the FFmpeg LICENSE.txt and the LGPL-3.0 text once FFmpeg is mirrored or shipped.
