; Extra NSIS steps (electron-builder nsis.include).
; The installer leaves its updater cache (%LOCALAPPDATA%\l23-music-studio-desktop-updater\installer.exe) behind.
; It is removed on a real uninstall only: not during an update (isUpdated), which still needs that folder.
; User data (models, projects, voice profiles) is never touched here: it lives in the data root the user chose.
!macro customUnInstall
  ${ifNot} ${isUpdated}
    RMDir /r "$LOCALAPPDATA\l23-music-studio-desktop-updater"
  ${endIf}
!macroend
