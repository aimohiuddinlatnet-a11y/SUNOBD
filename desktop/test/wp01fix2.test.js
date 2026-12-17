'use strict';
// WP01FIX2: installer-qualification findings F10 (storage step), F11 (offline gate), F12 (BOM), F13 (version), F14 (about/publisher),
// F15 (no __pycache__ in the install folder), F16 (connectivity check wording / blocking).
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');
const manifest = require('../manifest.json');
const storage = require('../src/storage');
const { layout } = require('../src/paths');
const { backendEnv } = require('../src/server');
const { coreContext, unfinishedOptional, isSetupComplete } = require('../src/bootstrap/run');
const { resolveSelection, detectInstalled } = require('../src/bootstrap/features');
const { runChecks } = require('../src/bootstrap/checks');
const { loadConfig } = require('../src/config');
const { loadState } = require('../src/bootstrap/state');
const { parseJson } = require('../src/jsonfile');

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'l23-wp01fix2-'));
const BOM = '\uFEFF';
const read = (...p) => fs.readFileSync(path.join(__dirname, '..', ...p), 'utf8');

// ---------- F10: the setup screen's storage step ----------
test('F10 defaults: eight roles, all distinct, all under the data root', () => {
  const root = path.join(tmp(), 'L23');
  const d = storage.defaultLocations(root);
  assert.deepEqual(Object.keys(d), storage.ROLES);
  assert.equal(new Set(Object.values(d).map((p) => p.toLowerCase())).size, 8);
  for (const p of Object.values(d)) assert.ok(p.startsWith(root));
  // the same defaults the installer layout uses
  const L = layout(root, 'win32-x64', manifest);
  assert.equal(d.ai_models, L.models);
  assert.equal(d.model_cache, path.dirname(L.hfHome));
});

test('F10 accept defaults: nothing written, backend env still points at the settings file', async () => {
  const dir = tmp();
  const file = storage.settingsFile(dir);
  assert.deepEqual(storage.readLocations(file), {});
  assert.equal(fs.existsSync(file), false);
  const L = layout(path.join(dir, 'L23'), 'win32-x64', manifest, storage.readLocations(file));
  const env = backendEnv({ L, manifest, platform: 'win32-x64', storageFile: file, installDir: 'C:\\app' });
  assert.equal(env.L23_STORAGE_FILE, file);
});

test('F10 a choice is persisted to storage.json and picked up by the layout and the backend launch', async () => {
  const dir = tmp();
  const file = storage.settingsFile(dir);
  const models = path.join(dir, 'big', 'models');
  const res = await storage.saveLocations(file, { ai_models: models }, { root: path.join(dir, 'L23') });
  assert.equal(res.ok, true);
  assert.ok(fs.existsSync(models), 'the chosen folder was made');
  const locs = storage.readLocations(file);
  const L = layout(path.join(dir, 'L23'), 'win32-x64', manifest, locs);
  assert.equal(L.models, path.resolve(models));
  assert.equal(L.aceMusicModels, path.join(path.resolve(models), 'ACEMusic'));
  const env = backendEnv({ L, manifest, platform: 'win32-x64', storageFile: file });
  assert.equal(env.L23_STORAGE_FILE, file);
  // back to default
  assert.equal((await storage.saveLocations(file, { ai_models: null }, { root: path.join(dir, 'L23') })).ok, true);
  assert.deepEqual(storage.readLocations(file), {});
});

test('F10 refusal codes are the backend ones, including duplicate, and nothing is written on refusal', async () => {
  const dir = tmp();
  const file = storage.settingsFile(dir);
  const root = path.join(dir, 'L23');
  const same = path.join(dir, 'same');
  const dup = await storage.saveLocations(file, { ai_models: same, temp: same }, { root });
  assert.equal(dup.ok, false);
  assert.ok(Object.values(dup.errors).includes('duplicate'));
  assert.equal(fs.existsSync(same), false);
  assert.equal(fs.existsSync(file), false);
  // a second role onto a folder another role already holds
  await storage.saveLocations(file, { ai_models: same }, { root });
  const dup2 = await storage.saveLocations(file, { temp: same }, { root });
  assert.deepEqual(dup2.errors, { temp: 'duplicate' });
  // onto another role's default
  const dflt = storage.defaultLocations(root);
  assert.deepEqual((await storage.saveLocations(file, { voice_profiles: dflt.generated_music }, { root })).errors, { voice_profiles: 'duplicate' });
  assert.deepEqual((await storage.saveLocations(file, { temp: 'relative\\x' }, { root })).errors, { temp: 'not_absolute' });
});

// The renderer's storage step, run against a minimal DOM-less check: every refusal code has plain-language English text.
test('F10 every refusal code has plain-language text in the setup screen', () => {
  const w = { STRINGS: {} };
  vm.runInNewContext(read('renderer', 'i18n.js'), { window: w });
  for (const code of ['empty', 'invalid', 'traversal', 'not_absolute', 'network', 'drive_root', 'system_dir', 'install_dir', 'duplicate', 'not_writable', 'busy']) {
    const text = w.STRINGS.en['st.err.' + code];
    assert.ok(text && text.length > 15, code);
    assert.doesNotMatch(text, /REMIQORA_|L23_STORAGE|errno|EPERM/);
  }
  for (const role of storage.ROLES) assert.ok(w.STRINGS.en['st.role.' + role], role);
});

test('F10 the setup screen renders the storage step (and is wired to preload)', () => {
  const app = read('renderer', 'app.js');
  assert.match(app, /api\.storage\.choose\(\)/);
  assert.match(app, /api\.storage\.set\(/);
  assert.match(app, /storageBlock\(\)/);
  assert.match(read('src', 'preload.js'), /storage:set/);
});

// ---------- F11: the offline gate equals the launch gate ----------
function fakeCtx({ coreDone = true, optionalDone = false } = {}) {
  const make = (sel) => {
    const all = [{ id: 'uv', weight: 1, version: 1 }, { id: 'ace-step', weight: 1, version: 1 }];
    if (sel.demucs) all.push({ id: 'demucs', weight: 1, version: 1 });
    return all.map((c) => ({ ...c, verify: async () => (c.id === 'demucs' ? optionalDone : coreDone) }));
  };
  const L = { state: path.join(tmp(), 'state.json') };
  fs.writeFileSync(L.state, JSON.stringify({ schema: 1, components: { uv: { version: 1 }, 'ace-step': { version: 1 }, demucs: { version: 1 } } }));
  const installed = { yue2Precisions: [], sa3Models: [], aceMusicLms: [] };
  const sel = resolveSelection({ demucs: true }, installed);
  return { L, installed, selection: sel, components: (c) => make(c.selection) };
}

test('F11 an unfinished optional part does not hold the offline gate: core complete -> setupComplete', async () => {
  const ctx = fakeCtx({ coreDone: true, optionalDone: false });
  assert.equal(await isSetupComplete(ctx, { ignoreSkipped: true }), false, 'the full plan is incomplete');
  assert.equal(await isSetupComplete(coreContext(ctx), { ignoreSkipped: true }), true, 'the core launch gate is complete');
  assert.deepEqual(await unfinishedOptional(ctx), ['demucs']);
});

test('F17 an optional venv that exists but has no finished record does not count for the core launch gate', async () => {
  const ctx = fakeCtx({ coreDone: true, optionalDone: true }); // demucs verify() true = the .venv directory is there
  fs.writeFileSync(ctx.L.state, JSON.stringify({ schema: 1, components: { uv: { version: 1 }, 'ace-step': { version: 1 } } })); // no demucs record
  ctx.installed = { yue2Precisions: [], sa3Models: [], aceMusicLms: [], demucs: true };
  ctx.selection = resolveSelection({ demucs: true }, ctx.installed);
  assert.equal(await isSetupComplete(coreContext(ctx), { ignoreSkipped: true }), true, 'the app still starts');
  assert.deepEqual(await unfinishedOptional(ctx), ['demucs'], 'listed as unfinished');
});

test('F11 core incomplete stays online; complete core with everything done lists nothing', async () => {
  assert.equal(await isSetupComplete(coreContext(fakeCtx({ coreDone: false })), { ignoreSkipped: true }), false);
  assert.deepEqual(await unfinishedOptional(fakeCtx({ coreDone: true, optionalDone: true })), []);
});

test('F11 the backend start uses the core gate (server.js source) and offline env follows it', () => {
  assert.match(read('src', 'server.js'), /isSetupComplete\(coreContext\(this\.ctx\)/);
  const L = layout(tmp(), 'win32-x64', manifest);
  const prev = process.env.REMIQORA_ALLOW_ONLINE_UV; delete process.env.REMIQORA_ALLOW_ONLINE_UV;
  try { assert.equal(backendEnv({ L, manifest, platform: 'win32-x64', setupComplete: true }).UV_OFFLINE, '1'); } finally { if (prev !== undefined) process.env.REMIQORA_ALLOW_ONLINE_UV = prev; }
});

// ---------- F12: UTF-8 BOM ----------
test('F12 config.json, storage.json and state.json with a BOM are read', async () => {
  const dir = tmp();
  fs.writeFileSync(path.join(dir, 'config.json'), BOM + JSON.stringify({ dataRoot: 'D:\\L23', port: 4321 }));
  assert.deepEqual(await loadConfig(dir), { dataRoot: 'D:\\L23', port: 4321 });
  const sfile = storage.settingsFile(dir);
  fs.writeFileSync(sfile, BOM + JSON.stringify({ version: 1, locations: { temp: 'D:\\t' } }));
  assert.deepEqual(storage.readLocations(sfile), { temp: 'D:\\t' });
  const stateFile = path.join(dir, 'state.json');
  fs.writeFileSync(stateFile, BOM + JSON.stringify({ schema: 1, components: { uv: { version: 1 } } }));
  assert.deepEqual(Object.keys((await loadState(stateFile)).components), ['uv']);
  assert.deepEqual(parseJson(BOM + '{"a":1}'), { a: 1 });
});

test('F12 saveLocations keeps the other keys of a BOM-prefixed storage.json', async () => {
  const dir = tmp();
  const file = storage.settingsFile(dir);
  fs.writeFileSync(file, BOM + JSON.stringify({ version: 1, locations: {}, previous: { temp: 'X' } }));
  assert.equal((await storage.saveLocations(file, { temp: path.join(dir, 't') }, { root: path.join(dir, 'L23') })).ok, true);
  assert.deepEqual(JSON.parse(fs.readFileSync(file, 'utf8')).previous, { temp: 'X' });
});

// ---------- F13: the in-app version ----------
test('F13 the frontend (About dialog) reports the same version as the desktop package, not 0.0.0', () => {
  const desktop = JSON.parse(read('package.json')).version;
  const front = JSON.parse(fs.readFileSync(path.join(__dirname, '..', '..', 'frontend', 'package.json'), 'utf8')).version;
  assert.equal(front, desktop);
  assert.notEqual(front, '0.0.0');
});

// ---------- F14: About window and publisher ----------
test('F14 the About window shows the GPU verdict line and the data comes from the CUDA probe', () => {
  const about = read('renderer', 'about.js');
  assert.match(about, /gpu-line/);
  assert.match(about, /data\.gpu/);
  assert.match(read('src', 'main.js'), /loadProbe\(ctx\.L\)/);
});

test('F14 publisher/company/copyright are Latitude-23 and the upstream MIT attribution is kept', () => {
  const yml = read('electron-builder.yml');
  assert.match(yml, /^copyright: .*Latitude-23.*Nikolay Cherkashin.*Remiqora.*MIT/m);
  assert.equal(JSON.parse(read('package.json')).author.name, 'Latitude-23');
  assert.match(read('renderer', 'about.js'), /Remiqora \(https:\/\/github\.com\/inikolax\/remiqora\).*MIT/);
  assert.doesNotMatch(yml, /signtoolOptions|certificateFile|publisherName/, 'nothing claims a signing identity');
});

// ---------- F15: no __pycache__ in the install folder ----------
test('F15 the packaged backend never writes bytecode', () => {
  const L = layout(tmp(), 'win32-x64', manifest);
  assert.equal(backendEnv({ L, manifest, platform: 'win32-x64' }).PYTHONDONTWRITEBYTECODE, '1');
});

// ---------- F16: the connectivity check ----------
test('F16 offline blocks only when something has to be downloaded; the row is labelled a connectivity test', async () => {
  const down = async () => { throw new Error('down'); };
  const roomy = { ...manifest, requirements: { ...manifest.requirements, minFreeBytes: 1 } };
  const need = await runChecks({ platform: 'darwin-arm64', dataRoot: tmp(), manifest: roomy, requiredBytes: 1, fetchImpl: down });
  assert.equal(need.blocking && need.blocking.code, 'offline');
  const none = await runChecks({ platform: 'darwin-arm64', dataRoot: tmp(), manifest: roomy, requiredBytes: 0, fetchImpl: down });
  assert.equal(none.blocking, null);
  const row = none.items.find((i) => i.id === 'network');
  assert.equal(row.ok, false);
  assert.equal(row.connectivityOnly, true);
  const w = { STRINGS: {} };
  vm.runInNewContext(read('renderer', 'i18n.js'), { window: w });
  assert.match(w.STRINGS.en['row.network.note'], /github\.com only/);
});

test('F16 the startup folder error does not need REMIQORA_* knowledge to act on', () => {
  const { unusablePathMessage } = require('../src/pathsafety');
  const m = unusablePathMessage('the data', ['C:\\x']);
  assert.ok(m.indexOf('What to do') >= 0 && m.indexOf('What to do') < m.indexOf('REMIQORA_USER_DATA'));
});
