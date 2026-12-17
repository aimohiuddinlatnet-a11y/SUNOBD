'use strict';
// The DRAFT "videoScore" group of manifest.json (video-scoring module): it is optional, off by default,
// pins its versions and files, and is not part of any install the app builds by default.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const manifest = require('../manifest.json');
const { DEFAULT_SELECTION } = require('../src/bootstrap/features');
const { buildComponents } = require('../src/bootstrap/components');
const { layout } = require('../src/paths');

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'remiqora-videoscore-'));
const nothing = { yue2: false, yue2Precisions: [], demucs: false, aceBase: false, aceXl: false, stableAudio: false, sa3Models: [], assistant: false, cover: false, aceMusic: false, aceMusicLms: [] };
const video = manifest.videoScore;

test('the video group is a separate, draft, optional entry that is off by default', () => {
  assert.ok(video, 'videoScore entry exists');
  assert.equal(video.status, 'DRAFT');
  assert.equal(video.optional, true);
  assert.equal(video.default, false);
  assert.equal(video.python.version, '3.12');
  assert.equal(video.vlm.defaultOff, true);
  assert.equal(video.vlm.optional, true);
});

test('the video group is not selected by default and nothing builds it on the default selection', () => {
  for (const [k, v] of Object.entries(DEFAULT_SELECTION)) if (/video/i.test(k)) assert.equal(v, false, `${k} is off by default`);
  const ids = buildComponents({ L: layout(tmp(), 'win32-x64', manifest), manifest, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x' }, selection: nothing }).map((c) => c.id);
  assert.equal(ids.some((id) => /video|vlm|qwen/i.test(id)), false, `ids: ${ids.join(',')}`);
});

test('every Python package of the video group is pinned to an exact version', () => {
  const pins = [...video.python.noDeps, ...video.python.packages];
  assert.ok(pins.length > 0);
  for (const pin of pins) assert.match(pin, /^[A-Za-z0-9._-]+==[0-9][A-Za-z0-9.+!_-]*$/, pin);
  assert.ok(video.python.noDeps.includes('scenedetect==0.7.4'));
  assert.ok(video.python.packages.includes('librosa==1.0.1'), 'librosa is pinned to 1.0.1 (1.1.0 needs Python 3.13)');
  assert.ok(video.python.packages.includes('opencv-python-headless==5.1.0.95'));
  // opencv-python clashes with the headless build (same cv2 module), and GPL time-stretch is excluded.
  assert.ok(!pins.some((p) => /^opencv-python==/.test(p)));
  assert.ok(video.python.excluded.includes('opencv-python'));
  assert.ok(video.python.excluded.includes('pyrubberband'));
});

test('the VLM part is pinned to a Hugging Face revision and its files add up to the recorded size', () => {
  assert.equal(video.vlm.repo, 'Qwen/Qwen3-VL-4B-Instruct');
  assert.match(video.vlm.revision, /^[0-9a-f]{40}$/, 'revision is a full commit sha');
  assert.equal(video.vlm.license, 'Apache-2.0');
  assert.ok(video.vlm.files.length > 0);
  for (const f of video.vlm.files) {
    assert.equal(typeof f.name, 'string');
    assert.ok(Number.isInteger(f.bytes) && f.bytes >= 0, f.name);
    if (/\.safetensors$/.test(f.name)) assert.match(f.sha256, /^[0-9a-f]{64}$/, f.name);
  }
  assert.equal(video.vlm.files.reduce((a, f) => a + f.bytes, 0), video.vlm.bytes);
  assert.ok(!/fp8|gguf|awq/i.test(video.vlm.repo), 'no FP8, GGUF or AWQ checkpoint');
});

test('the existing manifest entries are still present and keep their shape', () => {
  for (const key of ['schema', 'requirements', 'uv', 'ffmpeg', 'engine', 'aceStep', 'demucs', 'promptAssistant', 'stableAudio', 'cover', 'weights', 'aceModels', 'aceBaseModel', 'aceXlModel', 'aceMusic']) {
    assert.ok(key in manifest, key);
  }
  assert.equal(manifest.ffmpeg.version, 'n9.1-53-gc00b149001-lgpl-shared');
});
