; Extra NSIS steps (electron-builder nsis.include).
; The installer leaves its updater cache (%LOCALAPPDATA%\l23-music-studio-desktop-updater\installer.exe) behind.
; It is removed on a real uninstall only: not during an update (isUpdated), which still needs that folder.
; User data (models, projects, voice profiles) is never touched here: it lives in the data root the user chose.
; D-R8-3: the installer and Apps & Features name the build "<version> Beta". DisplayVersion is text only: the uninstall key
; (appId) is unchanged. "Beta" must match desktop/package.json releaseStage (tests/release.test.js checks it).
!macro customHeader
  BrandingText "${PRODUCT_NAME} v${VERSION} Beta"
!macroend
!macro customInstall
  WriteRegStr SHELL_CONTEXT "${UNINSTALL_REGISTRY_KEY}" "DisplayVersion" "${VERSION} Beta"
!macroend
!macro customUnInstall
  ${ifNot} ${isUpdated}
    RMDir /r "$LOCALAPPDATA\l23-music-studio-desktop-updater"
  ${endIf}
!macroend
