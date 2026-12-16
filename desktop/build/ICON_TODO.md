# TODO: L23 Music Studio icon

**Status: not done.** `build/icon.png` is still the icon from the previous app. No new artwork was made here.

Needed before the installer is built:

- `icon.png`: 512 x 512 px, PNG with transparency. Used by `electron-builder.yml` for Windows, macOS and Linux.
- `icon.ico`: multi-size Windows icon with at least 16, 24, 32, 48, 64, 128 and 256 px. Preferred for NSIS.
- `icon.icns` (only if the macOS target is kept): 16 to 1024 px.
- Optional: a 256 px PNG for the about page and docs.

Once the files exist, point `win.icon` at `build/icon.ico` in `electron-builder.yml` and update this file.
