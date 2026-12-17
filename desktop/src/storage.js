'use strict';
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { readJsonSync, readJson } = require('./jsonfile');

/**
 * Per-role storage locations (the same eight roles and the same settings file as backend/app/storage.py).
 *
 * The first-run storage step writes the user's choices into <userData>/storage.json in the backend's own format; the
 * backend reads that file (L23_STORAGE_FILE) and Settings changes it later through /api/settings/storage. The desktop
 * only seeds it and uses the two roles the installer itself needs (model_cache, ai_models) when it lays out folders.
 * Nothing is moved or deleted here.
 */
const ROLES = ['ai_models', 'music_projects', 'voice_profiles', 'generated_music', 'video_score_projects', 'temp', 'model_cache', 'app_backups'];

/** Where each role lives when nothing is chosen (the desktop layout: everything hangs off the data root). */
function defaultLocations(root) {
  const data = path.join(root, 'data');
  return {
    ai_models: path.join(root, 'models'),
    music_projects: data,
    voice_profiles: path.join(data, 'l23_voice'),
    generated_music: path.join(data, 'files'),
    video_score_projects: path.join(data, 'video_score'),
    temp: path.join(data, 'tmp'),
    model_cache: path.join(root, 'cache'),
    app_backups: path.join(root, 'backups'),
  };
}

const settingsFile = (userData) => path.join(userData, 'storage.json');

function readLocations(file) {
  try {
    const parsed = readJsonSync(file);
    const loc = parsed && typeof parsed.locations === 'object' && parsed.locations ? parsed.locations : {};
    const out = {};
    for (const role of ROLES) if (typeof loc[role] === 'string' && loc[role].trim()) out[role] = loc[role];
    return out;
  } catch {
    return {};
  }
}

const norm = (p) => path.resolve(p).toLowerCase().replace(/[\\/]+$/, '');
const inside = (child, parent) => { const c = norm(child); const p = norm(parent); return c === p || c.startsWith(p + path.sep); };

/**
 * Same refusals as the backend (absolute, no "..", no UNC, no drive root, not a system folder, not inside the install
 * folder). Returns null when the folder is acceptable, else a short code. Creates nothing.
 */
function refusal(dir, { installDirs = [], env = process.env, platform = process.platform, homedir = os.homedir() } = {}) {
  if (typeof dir !== 'string' || !dir.trim()) return 'empty';
  if (dir.includes('\0')) return 'invalid';
  if (dir.split(/[\\/]+/).includes('..')) return 'traversal';
  const win = platform === 'win32';
  if (/^[\\/]{2}/.test(dir)) return 'network';
  if (win ? !/^[A-Za-z]:[\\/]/.test(dir) : !dir.startsWith('/')) return 'not_absolute';
  const abs = path.resolve(dir);
  if (norm(abs) === norm(path.parse(abs).root)) return 'drive_root';
  const system = win
    ? [env.SystemRoot, env.windir, env.ProgramFiles, env['ProgramFiles(x86)'], env.ProgramW6432].filter(Boolean)
    : ['/bin', '/boot', '/dev', '/etc', '/lib', '/lib64', '/proc', '/sbin', '/sys', '/usr'];
  if (system.some((s) => inside(abs, s))) return 'system_dir';
  if (norm(abs) === norm(homedir)) return 'system_dir';
  if (installDirs.filter(Boolean).some((d) => inside(abs, d))) return 'install_dir';
  return null;
}

/** Is the folder usable now (creatable and writable)? Creates it, as the setup is about to write there. */
async function ensureUsable(dir) {
  await fsp.mkdir(dir, { recursive: true });
  const probe = path.join(dir, '.l23-write-test');
  await fsp.writeFile(probe, 'ok');
  await fsp.rm(probe, { force: true });
}

/**
 * Saves the picked locations (a role mapped to null/'' goes back to its default). Validates every one first and writes
 * nothing when any is refused. Keeps what other roles and the backend's `previous` hints already hold.
 */
async function saveLocations(file, picked, opts = {}) {
  const errors = {};
  const next = {};
  for (const [role, dir] of Object.entries(picked || {})) {
    if (!ROLES.includes(role)) { errors[role] = 'unknown_role'; continue; }
    if (dir === null || dir === '') { next[role] = null; continue; }
    const code = refusal(dir, opts);
    if (code) { errors[role] = code; continue; }
    next[role] = path.resolve(dir);
  }
  // two roles may not share one folder (same refusal code as the backend); roles left alone count with what they hold now
  if (!Object.keys(errors).length) {
    const defaults = defaultLocations(opts.root || path.join(path.dirname(file), 'L23'));
    const held = { ...defaults, ...readLocations(file) };
    const seen = new Map();
    for (const role of ROLES) {
      const picked = role in next;
      const dir = picked ? (next[role] || defaults[role]) : held[role];
      const key = norm(dir);
      const other = seen.get(key);
      if (other) { if (picked) errors[role] = 'duplicate'; else if (other.picked) errors[other.role] = 'duplicate'; }
      else seen.set(key, { role, picked });
    }
  }
  // nothing is created until every choice has passed the refusals
  if (Object.keys(errors).length) return { ok: false, errors };
  for (const [role, dir] of Object.entries(next)) {
    if (dir === null) continue;
    try { await ensureUsable(dir); } catch { errors[role] = 'not_writable'; }
  }
  if (Object.keys(errors).length) return { ok: false, errors };
  let current = { version: 1, locations: {}, previous: {} };
  try { current = { ...current, ...(await readJson(file)) }; } catch { /* a new file */ }
  current.locations = { ...(current.locations || {}) };
  for (const [role, dir] of Object.entries(next)) {
    if (dir === null) delete current.locations[role]; else current.locations[role] = dir;
  }
  await fsp.mkdir(path.dirname(file), { recursive: true });
  await fsp.writeFile(file, JSON.stringify(current, null, 2));
  return { ok: true, locations: readLocations(file) };
}

/** Environment the backend needs to read the same file and to refuse the install folder as a data folder. */
function backendStorageEnv({ file, installDir }) {
  return { L23_STORAGE_FILE: file, ...(installDir ? { L23_INSTALL_DIR: installDir } : {}) };
}

module.exports = { ROLES, defaultLocations, settingsFile, readLocations, refusal, ensureUsable, saveLocations, backendStorageEnv };
