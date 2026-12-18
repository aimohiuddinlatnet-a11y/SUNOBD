'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const storage = require('../src/storage');
const { layout } = require('../src/paths');
const { backendEnv } = require('../src/server');
const manifest = require('../manifest.json');

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'l23-storage-'));
const WIN = process.platform === 'win32';

test('the eight roles match the backend', () => {
  assert.deepEqual(storage.ROLES, ['ai_models', 'music_projects', 'voice_profiles', 'generated_music', 'video_score_projects', 'temp', 'model_cache', 'app_backups']);
});

test('refusals: relative, traversal, UNC, drive root, install folder, system folder', () => {
  const install = path.join(tmp(), 'app');
  const opts = { installDirs: [install] };
  assert.equal(storage.refusal('', opts), 'empty');
  assert.equal(storage.refusal('models', opts), 'not_absolute');
  assert.equal(storage.refusal('\\\\server\\share\\x', opts), 'network');
  assert.equal(storage.refusal(os.tmpdir() + path.sep + 'a' + path.sep + '..' + path.sep + 'b', opts), 'traversal');
  assert.equal(storage.refusal(path.join(install, 'data'), opts), 'install_dir');
  assert.equal(storage.refusal(path.parse(os.tmpdir()).root, opts), 'drive_root');
  assert.equal(storage.refusal(os.homedir(), opts), 'system_dir');
  if (WIN) assert.equal(storage.refusal(path.join(process.env.SystemRoot || 'C:\\Windows', 'x'), opts), 'system_dir');
  assert.equal(storage.refusal(path.join(os.tmpdir(), 'ok-folder'), opts), null);
});

test('saveLocations writes the backend format, keeps other keys, and is all-or-nothing', async () => {
  const dir = tmp();
  const file = path.join(dir, 'cfg', 'storage.json');
  const good = path.join(dir, 'bigdrive', 'models');
  const res = await storage.saveLocations(file, { ai_models: good, model_cache: path.join(dir, 'cache') });
  assert.equal(res.ok, true);
  const saved = JSON.parse(fs.readFileSync(file, 'utf8'));
  assert.equal(saved.locations.ai_models, path.resolve(good));
  assert.ok(fs.statSync(good).isDirectory());
  // a refused role means nothing is written, not even the valid one
  const before = fs.readFileSync(file, 'utf8');
  const bad = await storage.saveLocations(file, { temp: path.join(dir, 'tmp2'), voice_profiles: 'relative' });
  assert.equal(bad.ok, false);
  assert.equal(bad.errors.voice_profiles, 'not_absolute');
  assert.equal(fs.readFileSync(file, 'utf8'), before);
  assert.ok(!fs.existsSync(path.join(dir, 'tmp2')));
  // a backend-written "previous" hint survives, and null resets a role
  fs.writeFileSync(file, JSON.stringify({ ...saved, previous: { temp: 'X' } }));
  const reset = await storage.saveLocations(file, { ai_models: null });
  assert.equal(reset.ok, true);
  const after = JSON.parse(fs.readFileSync(file, 'utf8'));
  assert.equal(after.locations.ai_models, undefined);
  assert.deepEqual(after.previous, { temp: 'X' });
  assert.deepEqual(storage.readLocations(file), { model_cache: path.resolve(path.join(dir, 'cache')) });
});

test('saving never deletes what is already in a folder', async () => {
  const dir = tmp();
  const target = path.join(dir, 'existing');
  fs.mkdirSync(target);
  fs.writeFileSync(path.join(target, 'keep.bin'), 'data');
  await storage.saveLocations(path.join(dir, 's.json'), { ai_models: target });
  assert.equal(fs.readFileSync(path.join(target, 'keep.bin'), 'utf8'), 'data');
  assert.ok(!fs.existsSync(path.join(target, '.l23-write-test')));
});

test('layout: model cache and AI-models choices move the caches and weights; the rest stays under the root', () => {
  const root = path.join(tmp(), 'L23');
  const def = layout(root, 'win32-x64', manifest);
  assert.equal(def.hfHome, path.join(root, 'cache', 'huggingface'));
  assert.equal(def.aceMusicModels, path.join(root, 'engines', 'ACEMusic', 'models'));
  const cache = path.join(tmp(), 'cache');
  const models = path.join(tmp(), 'models');
  const L = layout(root, 'win32-x64', manifest, { model_cache: cache, ai_models: models });
  assert.equal(L.hfHome, path.join(path.resolve(cache), 'huggingface'));
  assert.equal(L.torchHome, path.join(path.resolve(cache), 'torch'));
  assert.equal(L.uvCache, path.join(path.resolve(cache), 'uv'));
  assert.equal(L.downloads, path.join(path.resolve(cache), 'downloads'));
  assert.equal(L.aceMusicModels, path.join(path.resolve(models), 'ACEMusic'));
  assert.equal(L.videoScoreVlm, path.join(path.resolve(models), 'video-score', 'Qwen3-VL-4B-Instruct'));
  assert.equal(L.data, path.join(root, 'data'));
  assert.equal(L.aceStep, path.join(root, 'engines', 'ACE-Step-1.5'));
});

test('the backend environment carries the chosen caches, the settings file and the install folder', () => {
  const root = path.join(tmp(), 'L23');
  const cache = path.join(tmp(), 'cache');
  const L = layout(root, 'win32-x64', manifest, { model_cache: cache });
  const file = path.join(tmp(), 'storage.json');
  const env = backendEnv({ L, manifest, platform: 'win32-x64', storageFile: file, installDir: 'C:\\Apps\\L23' });
  assert.equal(env.HF_HOME, path.join(path.resolve(cache), 'huggingface'));
  assert.equal(env.TORCH_HOME, path.join(path.resolve(cache), 'torch'));
  assert.equal(env.UV_CACHE_DIR, path.join(path.resolve(cache), 'uv'));
  assert.equal(env.L23_STORAGE_FILE, file);
  assert.equal(env.L23_INSTALL_DIR, 'C:\\Apps\\L23');
  assert.equal(env.VS_VLM_MODEL_DIR, L.videoScoreVlm);
  if (!process.env.L23_VOICE_MODELS_DIR) assert.equal(env.L23_VOICE_MODELS_DIR, path.join(L.models, 'voice'));
  assert.equal(env.REMIQORA_DATA_DIR, L.data);
});

test('no E: drive or dev-tree path is baked into the shipped desktop sources', () => {
  const dirs = [path.join(__dirname, '..', 'src'), path.join(__dirname, '..', 'renderer')];
  const hits = [];
  const walk = (d) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) walk(p);
      else if (/\.(js|html|json|css)$/.test(e.name) && /[Ee]:[\\/]+(AI|ai|SUNOMUSIC)\b/.test(fs.readFileSync(p, 'utf8'))) hits.push(p);
    }
  };
  dirs.forEach(walk);
  assert.deepEqual(hits, []);
});
