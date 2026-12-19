'use strict';
// Who may trigger a privileged action from the page (D-R7-2 / MCP setup button). Exact-origin check against the backend
// the app itself started, on the app's main window and its top frame only: not the About window, not the setup page
// (file:), not a sub-frame, not a navigated-away or injected page. The caller still shows its own consent dialog.

const LOOPBACK = new Set(['127.0.0.1', 'localhost', '[::1]', '::1']);

/** event: an ipcMain event ({ sender, senderFrame }); ctx: { win, serverUrl }. */
function isOwnAppSender(event, { win, serverUrl } = {}) {
  try {
    if (!event || !serverUrl || !win || (typeof win.isDestroyed === 'function' && win.isDestroyed())) return false;
    const frame = event.senderFrame;
    if (!frame || typeof frame.url !== 'string' || !frame.url) return false;
    if (!event.sender || event.sender !== win.webContents) return false; // the main window's own contents only
    if (frame.parent != null) return false; // the top frame only
    const got = new URL(frame.url);
    const own = new URL(serverUrl);
    if (got.protocol !== 'http:' || own.protocol !== 'http:' || !LOOPBACK.has(own.hostname)) return false;
    return got.origin === own.origin;
  } catch {
    return false;
  }
}

module.exports = { isOwnAppSender };
