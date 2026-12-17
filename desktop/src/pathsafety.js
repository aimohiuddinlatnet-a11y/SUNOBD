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
    + 'What to do: make sure the drive is connected and not read-only, that you are signed in to a normal Windows '
    + 'account that can write to its own folders, and that antivirus or a company policy is not blocking the folder. '
    + 'Then start the app again. If it still fails, open the log folder or report the problem from the app.\n\n'
    + 'Advanced: the settings folder can be moved with the REMIQORA_USER_DATA environment variable and the data '
    + 'folder (models, projects) with L23_HOME.';
}

module.exports = { isWritableDir, resolveUserDataDir, unusablePathMessage };
