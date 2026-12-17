'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');

/** True when `dir` exists (or can be created) and a file can be written and removed in it. */
function isWritableDir(dir) {
  if (!dir) return false;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const probe = path.join(dir, `.l23-write-test-${process.pid}`);
    fs.writeFileSync(probe, 'x');
    fs.rmSync(probe, { force: true });
    return true;
  } catch {
    return false;
  }
}

/**
 * The folder for the app's own settings (Electron's userData, normally %APPDATA%\\<name>). A redirected, roaming or
 * half-made profile can leave APPDATA missing or read-only; then another per-user place is tried, so the app still
 * starts instead of crashing in Electron's early start-up. REMIQORA_USER_DATA (a folder, used as is) wins over all
 * of this: it is the switch tests and unusual setups use.
 * Returns { dir, usedFallback }, or { dir: null, tried } when nothing is writable.
 */
function resolveUserDataDir(current, { env = process.env, homedir = os.homedir(), appName = 'L23 Music Studio', writable = isWritableDir } = {}) {
  const tried = [];
  const candidates = [
    current,
    env.LOCALAPPDATA && path.join(env.LOCALAPPDATA, appName),
    homedir && path.join(homedir, '.l23-music-studio'),
  ].filter(Boolean);
  for (const [i, dir] of candidates.entries()) {
    tried.push(dir);
    if (writable(dir)) return { dir, usedFallback: i > 0, tried };
  }
  return { dir: null, usedFallback: false, tried };
}

/** A plain-language message for a folder the app cannot write to. */
function unusablePathMessage(what, dirs) {
  return `L23 Music Studio cannot write to the folder for ${what}:\n\n${dirs.join('\n')}\n\n`
    + 'This can happen with a redirected or roaming Windows profile, a missing profile folder, a read-only or '
    + 'disconnected drive, or a protected location. Fix the folder, or point the app elsewhere: set the '
    + 'REMIQORA_USER_DATA environment variable to a writable folder for the app settings, and L23_HOME for the data '
    + '(models, projects), then start the app again.';
}

module.exports = { isWritableDir, resolveUserDataDir, unusablePathMessage };
