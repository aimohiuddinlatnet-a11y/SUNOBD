'use strict';
// B035 release-readiness: hash pins and the hash gate, the sm_120 first-run probe (with a fake probe), the optional
// consent-gated video-score group, the licence lines and the About screen strings. No network, no GPU, no models.
const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');

const proc = require('../src/proc');
// components.js takes runCommand when it is loaded: the stand-in has to be there first (see uvretry.test.js)
let stub = async () => {};
const realRun = proc.runCommand;
proc.runCommand = (...args) => stub(...args);
const manifest = require('../manifest.json');
const { verifyFiles, assertVerified, HashVerificationError, pinnedFiles } = require('../src/bootstrap/verify');
const { judgeProbe, runProbe, saveProbe, loadProbe, GpuBlockedError, PROBE_SCRIPT } = require('../src/bootstrap/probe');
const { downloadFile, HashMismatchError } = require('../src/bootstrap/download');
const { buildComponents } = require('../src/bootstrap/components');
const { resolveSelection, DEFAULT_SELECTION, detectInstalled } = require('../src/bootstrap/features');
const { layout } = require('../src/paths');

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'l23-integrity-'));
const sha = (buf) => crypto.createHash('sha256').update(buf).digest('hex');
const LOCKS = path.join(__dirname, '..', 'locks');
const none = { yue2: false, yue2Precisions: [], demucs: false, aceBase: false, aceXl: false, stableAudio: false, sa3Models: [], assistant: false, cover: false, aceMusic: false, aceMusicLms: [], videoScore: false };
const plan = (selection, extra = {}) => buildComponents({ L: layout(tmp(), 'win32-x64', manifest), manifest, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x', locks: LOCKS, ...extra }, selection });

// ---------- pins ----------

test('every downloaded URL artifact in the manifest has a sha256 (the ACE-Step archive included)', () => {
  const missing = [];
  (function walk(node, trail) {
    if (Array.isArray(node)) return node.forEach((n, i) => walk(n, `${trail}[${i}]`));
    if (!node || typeof node !== 'object') return;
    if (typeof node.url === 'string' && !node.sha256) missing.push(trail);
    for (const [k, v] of Object.entries(node)) if (k !== 'hfPins') walk(v, `${trail}.${k}`);
  })(manifest, 'manifest');
  assert.deepEqual(missing, []);
  assert.match(manifest.aceStep.sha256, /^[0-9a-f]{64}$/);
});

test('hfPins: every repo has a 40-hex revision and sha256 for its weight files', () => {
  const repos = manifest.hfPins.repos;
  for (const id of ['ace-main', 'ace-base', 'ace-xl-base', 'sa3-medium', 'sa3-small-music', 'sa3-small-sfx', 'yue2-gguf', 'sheetsage2-gguf', 'muscriptor-gguf', 'ace-music-flash']) {
    const pin = repos[id];
    assert.ok(pin, id);
    assert.match(pin.revision, /^[0-9a-f]{40}$/, id);
    const weights = pinnedFiles(pin);
    assert.ok(weights.length > 0, `${id} has pinned weights`);
    for (const [name, f] of weights) {
      assert.ok(f.bytes > 0);
      // the gated Stable Audio 3 repositories hide their hashes without an authorised token: sizes only, and it says so
      if (id.startsWith('sa3-')) { assert.ok(f.sha256Masked, `${id}/${name} is size-only`); assert.ok(pin.sha256Masked); } else assert.match(f.sha256, /^[0-9a-f]{64}$/, `${id}/${name}`);
    }
  }
  assert.equal(repos['ace-music-flash'].revision, manifest.aceMusic.hf.revision, 'ACE Music pin equals the revision the installer downloads');
  assert.ok(repos['ace-main'].files['acestep-v15-turbo/model.safetensors'].sha256);
});

test('every Python environment has a hash lock, and the backend lock hashes every package', () => {
  for (const f of ['backend-requirements.lock.txt', 'sa3-server/uv.lock', 'prompt-assistant/uv.lock', 'demucs-cuda/uv.lock', 'demucs-mac/uv.lock', 'video-score-requirements.lock.txt', 'video-score-nodeps.lock.txt']) {
    assert.ok(fs.existsSync(path.join(LOCKS, f)), f);
  }
  const lines = fs.readFileSync(path.join(LOCKS, 'backend-requirements.lock.txt'), 'utf8').split(/\r?\n/);
  const packages = lines.filter((l) => /^[A-Za-z0-9_.-]+==/.test(l));
  assert.ok(packages.length >= 6);
  let withHash = 0;
  lines.forEach((l, i) => { if (/^[A-Za-z0-9_.-]+==/.test(l) && /--hash=sha256:[0-9a-f]{64}/.test(lines[i + 1] || '')) withHash += 1; });
  assert.equal(withHash, packages.length, 'each pinned package is followed by sha256 hashes');
  for (const lock of ['sa3-server', 'prompt-assistant', 'demucs-cuda']) {
    const text = fs.readFileSync(path.join(LOCKS, lock, 'uv.lock'), 'utf8');
    assert.ok((text.match(/hash = "sha256:[0-9a-f]{64}"/g) || []).length > 20, `${lock} carries wheel hashes`);
  }
});

test('the lock of each bundled uv project still matches the project (names and pins in pyproject)', () => {
  const root = path.join(__dirname, '..', '..', 'external');
  for (const [dir, lock] of [['sa3-server', 'sa3-server'], ['prompt-assistant', 'prompt-assistant']]) {
    const py = fs.readFileSync(path.join(root, dir, 'pyproject.toml'), 'utf8');
    const text = fs.readFileSync(path.join(LOCKS, lock, 'uv.lock'), 'utf8');
    const deps = py.slice(py.indexOf('dependencies = ['), py.indexOf(']\n', py.indexOf('dependencies = [')));
    for (const m of deps.matchAll(/^\s*"([A-Za-z0-9_.-]+)[^"]*"/gm)) assert.ok(text.includes(`name = "${m[1]}"`), `${dir}: ${m[1]} is in the lock`);
    for (const m of deps.matchAll(/"((?:torch|torchaudio|transformers)==[0-9.]+)"/g)) {
      const [n, v] = m[1].split('==');
      assert.ok(new RegExp(`name = "${n}"\\nversion = "${v.replace(/\./g, '\\.')}`).test(text), `${dir}: ${m[1]} is what the lock resolved`);
    }
  }
});

test('pending-approval list names size and licence for what could not be pinned without a big download', () => {
  const items = manifest.pendingOwnerDownloadApproval.items;
  assert.ok(items.length >= 3);
  for (const i of items) { assert.ok(i.id && i.licence && i.today && i.needs, i.id); assert.equal(typeof i.approxBytes, 'number'); }
  assert.ok(items.some((i) => i.id === 'demucs-htdemucs-weights'));
});

// ---------- the hash gate ----------

test('verifyFiles accepts matching files and moves a differing file aside', async () => {
  const dir = tmp();
  const good = Buffer.from('good weights');
  fs.writeFileSync(path.join(dir, 'a.bin'), good);
  fs.writeFileSync(path.join(dir, 'b.bin'), Buffer.from('tampered!!!!'));
  fs.writeFileSync(path.join(dir, 'c.bin'), Buffer.from('short'));
  const pins = [
    ['a.bin', { sha256: sha(good), bytes: good.length }],
    ['b.bin', { sha256: sha(Buffer.from('original!!!')), bytes: 12 }],
    ['c.bin', { sha256: sha(Buffer.from('longer file')), bytes: 99 }],
    ['d.bin', { sha256: sha(good), bytes: 1 }],
  ];
  const problems = await verifyFiles(dir, pins);
  assert.deepEqual(problems.map((p) => [p.file, p.reason.split(' ')[0]]), [['b.bin', 'sha256'], ['c.bin', 'size'], ['d.bin', 'missing']]);
  assert.ok(fs.existsSync(path.join(dir, 'a.bin')), 'the good file stays');
  assert.ok(!fs.existsSync(path.join(dir, 'b.bin')) && fs.existsSync(path.join(dir, 'b.bin.rejected-sha256')), 'the bad file is not left under its name');
  await assert.rejects(() => assertVerified(dir, pins, { quarantine: false }), (e) => e instanceof HashVerificationError && e.code === 'hash-mismatch');
});

test('a download whose sha256 differs is refused and nothing is left under the final name', async () => {
  const dir = tmp();
  const body = Buffer.from('not what was pinned');
  const fetchImpl = async () => new Response(body, { status: 200, headers: { 'content-length': String(body.length) } });
  const dest = path.join(dir, 'artifact.zip');
  await assert.rejects(() => downloadFile({ url: 'https://example.invalid/a.zip', dest, sha256: sha(Buffer.from('pinned content')), fetchImpl, retries: 0 }), HashMismatchError);
  assert.ok(!fs.existsSync(dest));
  assert.ok(!fs.existsSync(`${dest}.part`));
});

test('ACE-Step models: a downloaded weight that differs from the pin fails the component, and a matching one passes', async () => {
  const goodBytes = Buffer.from('pretend ace weights');
  const m = JSON.parse(JSON.stringify(manifest));
  m.hfPins.repos['ace-main'].files = { 'acestep-v15-turbo/model.safetensors': { sha256: sha(goodBytes), bytes: goodBytes.length } };
  const L = layout(tmp(), 'win32-x64', m);
  const step = buildComponents({ L, manifest: m, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x', locks: LOCKS }, selection: none }).find((c) => c.id === 'ace-models');
    try {
    for (const [content, ok] of [[goodBytes, true], [Buffer.from('pretend ace wEights'), false]]) {
      stub = async () => {
        const f = path.join(L.aceStep, 'checkpoints', 'acestep-v15-turbo', 'model.safetensors');
        fs.mkdirSync(path.dirname(f), { recursive: true });
        fs.writeFileSync(f, content);
      };
      const run = () => step.install({ signal: new AbortController().signal }, () => {});
      if (ok) await run();
      else await assert.rejects(run, (e) => e.code === 'hash-mismatch' && /acestep-v15-turbo\/model\.safetensors/.test(e.message));
    }
    assert.ok(fs.existsSync(path.join(L.aceStep, 'checkpoints', 'acestep-v15-turbo', 'model.safetensors.rejected-sha256')));
  } finally { stub = async () => {}; }
});

test('the backend environment installs with --require-hashes from the lock, and ACE-Step and Demucs from frozen locks', async () => {
  const calls = [];
    stub = async (cmd, args) => { calls.push(args); };
  try {
    const L = layout(tmp(), 'win32-x64', manifest);
    const byId = Object.fromEntries(buildComponents({ L, manifest, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x', locks: LOCKS, sa3Server: path.join(__dirname, '..', '..', 'external', 'sa3-server') } }).map((c) => [c.id, c]));
    await byId['backend-env'].install({ signal: new AbortController().signal }, () => {});
    const pip = calls.find((a) => a[0] === 'pip');
    assert.ok(pip.includes('--require-hashes'));
    assert.ok(pip.some((a) => a.endsWith('backend-requirements.lock.txt')));
    assert.ok(!pip.some((a) => a.endsWith('requirements.txt') && !a.endsWith('lock.txt')), 'the loose requirements.txt is no longer installed');
    calls.length = 0;
    await byId.demucs.install({ signal: new AbortController().signal }, () => {});
    assert.ok(calls.some((a) => a.join(' ') === 'sync --locked'));
  } finally { stub = async () => {}; }
});

test('without a lock the installer stops instead of installing unpinned packages', async () => {
  const step = buildComponents({ L: layout(tmp(), 'win32-x64', manifest), manifest, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x', locks: path.join(tmp(), 'nolocks') }, selection: none }).find((c) => c.id === 'backend-env');
    stub = async () => {};
  try { await assert.rejects(() => step.install({ signal: new AbortController().signal }, () => {}), /hash lock/); } finally { stub = async () => {}; }
});

// ---------- sm_120 / RTX 5090 probe ----------

const probeOk = { torch: '2.7.1+cu128', torch_cuda: '12.8', cuda_available: true, arch_list: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120', 'compute_120'], device: 'NVIDIA GeForce RTX 5090', capability: [12, 0], vram_mib: 32607, kernel_ran: true };

test('probe verdicts: ok on sm_120 code, blocked without it, blocked on CPU-only torch, no-cuda, kernel failure', () => {
  const ok = judgeProbe(probeOk);
  assert.equal(ok.status, 'ok');
  assert.equal(ok.arch, 'sm_120');
  const old = judgeProbe({ ...probeOk, arch_list: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'compute_90'] });
  assert.equal(old.status, 'blocked');
  assert.equal(old.code, 'arch-missing');
  assert.match(old.message, /sm_120/);
  assert.match(old.message, /not run through a fallback/);
  assert.equal(judgeProbe({ ...probeOk, arch_list: ['compute_120', 'sm_90'] }).status, 'blocked', 'PTX alone (JIT) is not accepted');
  assert.equal(judgeProbe({ torch: '2.7.1+cpu', torch_cuda: null, cuda_available: false, arch_list: [] }).code, 'torch-cpu-only');
  assert.equal(judgeProbe({ ...probeOk, cuda_available: false }).status, 'no-cuda');
  assert.equal(judgeProbe({ ...probeOk, kernel_ran: false }).code, 'kernel-failed');
  assert.equal(judgeProbe({ error: 'ImportError: no torch' }).status, 'error');
});

test('runProbe uses the environment python with an isolated one-liner and records the answer; a broken run is an error, not ok', async () => {
  let seen;
  const good = await runProbe('C:/env/python.exe', { runner: async (file, args) => { seen = { file, args }; return { stdout: `noise\n${JSON.stringify(probeOk)}\n` }; } });
  assert.equal(good.status, 'ok');
  assert.equal(seen.file, 'C:/env/python.exe');
  assert.deepEqual(seen.args.slice(0, 2), ['-I', '-c']);
  assert.equal(seen.args[2], PROBE_SCRIPT);
  assert.match(PROBE_SCRIPT, /get_arch_list/);
  const bad = await runProbe('p', { runner: async () => { throw new Error('spawn failed'); } });
  assert.equal(bad.status, 'error');
});

test('the cuda-probe component runs after ACE-Step and before the model downloads, blocks without sm_120 and passes with it', async () => {
  const ids = plan(undefined).map((c) => c.id);
  assert.ok(ids.indexOf('cuda-probe') > ids.indexOf('ace-step') && ids.indexOf('cuda-probe') < ids.indexOf('ace-models'));
  assert.ok(!buildComponents({ L: layout(tmp(), 'darwin-arm64', manifest), manifest, platform: 'darwin-arm64', resources: { acePatch: 'x', backend: 'x', locks: LOCKS }, selection: none }).some((c) => c.id === 'cuda-probe'), 'no CUDA probe on a Mac');
  const root = tmp();
  const L = layout(root, 'win32-x64', manifest);
  const step = buildComponents({ L, manifest, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x', locks: LOCKS }, selection: none }).find((c) => c.id === 'cuda-probe');
  const notes = [];
  assert.equal(await step.verify(), false, 'never probed yet');
  await assert.rejects(
    () => step.install({ probeImpl: async () => ({ ...judgeProbe({ ...probeOk, arch_list: ['sm_90'] }), raw: {} }) }, (r) => notes.push(r.note)),
    (e) => e instanceof GpuBlockedError && e.code === 'arch-missing' && /sm_120/.test(e.message),
  );
  assert.equal(await step.verify(), false, 'a blocked probe is tried again at the next start');
  assert.equal((await loadProbe(L)).status, 'blocked', 'the verdict is kept in the logs folder');
  await step.install({ probeImpl: async () => ({ ...judgeProbe(probeOk), raw: probeOk }) }, () => {});
  assert.equal(await step.verify(), true);
  const saved = await loadProbe(L);
  assert.equal(saved.status, 'ok');
  assert.ok(notes.length > 0);
  await saveProbe(L, { status: 'ok' });
});

// ---------- the optional, consent-gated video-score group ----------

test('video-score models are wired as an optional part: off by default, never without the consent flag', () => {
  assert.equal(DEFAULT_SELECTION.videoScore, false);
  assert.equal(DEFAULT_SELECTION.videoScoreConsent, false);
  const inst = { ...none, videoScore: false };
  assert.equal(resolveSelection({ videoScore: true }, inst).videoScore, false, 'ticked without consent stays off');
  assert.equal(resolveSelection({ videoScore: true, videoScoreConsent: true }, inst).videoScore, true);
  assert.equal(resolveSelection({ videoScore: false, videoScoreConsent: true }, inst).videoScore, false);
  assert.deepEqual(plan(none).map((c) => c.id).filter((i) => i.startsWith('video-score')), []);
  assert.deepEqual(plan({ ...none, videoScore: true }).map((c) => c.id).filter((i) => i.startsWith('video-score')), ['video-score-env', 'video-score-vlm']);
  assert.ok(manifest.licences.videoScore.consent);
  assert.match(manifest.videoScore.consent.text, /Off by default/);
});

test('video-score: the environment installs from two hash locks; the VLM is the pinned revision and hash-gated', async () => {
  const calls = [];
    stub = async (cmd, args) => { calls.push({ cmd, args }); };
  try {
    const L = layout(tmp(), 'win32-x64', manifest);
    const comps = Object.fromEntries(buildComponents({ L, manifest, platform: 'win32-x64', resources: { acePatch: 'x', backend: 'x', locks: LOCKS }, selection: { ...none, videoScore: true } }).map((c) => [c.id, c]));
    await comps['video-score-env'].install({ signal: new AbortController().signal }, () => {});
    const installs = calls.filter((c) => c.args[0] === 'pip').map((c) => c.args);
    assert.equal(installs.length, 2);
    assert.ok(installs.every((a) => a.includes('--require-hashes')));
    assert.ok(installs[1].includes('--no-deps'));
    // the VLM: no python of the ACE-Step environment yet -> refuses, nothing is downloaded
    await assert.rejects(() => comps['video-score-vlm'].install({ signal: new AbortController().signal }, () => {}), /ACE-Step environment/);
    // with a python present and weights of the wrong content: the hash gate refuses
    const py = path.join(L.aceStep, '.venv', 'Scripts', 'python.exe');
    fs.mkdirSync(path.dirname(py), { recursive: true });
    fs.writeFileSync(py, '');
    calls.length = 0;
    stub = async (cmd, args) => {
      calls.push({ cmd, args });
      for (const f of manifest.videoScore.vlm.files) { fs.mkdirSync(L.videoScoreVlm, { recursive: true }); fs.writeFileSync(path.join(L.videoScoreVlm, f.name), 'x'); }
    };
    await assert.rejects(() => comps['video-score-vlm'].install({ signal: new AbortController().signal }, () => {}), (e) => e.code === 'hash-mismatch' || /size/.test(e.message));
    const dl = calls[0].args;
    assert.ok(dl.includes(manifest.videoScore.vlm.revision) && dl.includes('Qwen/Qwen3-VL-4B-Instruct'));
  } finally { stub = async () => {}; }
  assert.equal(manifest.videoScore.vlm.revision, 'ebb281ec70b05090aa6165b016eac8ec08e71b17');
});

test('video-score is not detected as installed on an empty data folder', () => {
  assert.equal(detectInstalled(layout(tmp(), 'win32-x64', manifest), manifest, 'win32-x64').videoScore, false);
});

// ---------- licences: picker lines and the About screen ----------

function loadStrings(file) {
  const w = { STRINGS: {} };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'renderer', file), 'utf8'), { window: w });
  return w.STRINGS;
}

test('YuE2 shows "company use blocked" and Demucs the weights-licence caveat, before any download, in en/ru/bn', () => {
  assert.equal(manifest.licences.yue2.restriction, 'companyUseBlocked');
  assert.equal(manifest.licences.demucs.restriction, 'weightsLicenceCaveat');
  assert.match(manifest.licences.demucs.note, /B016/);
  const w = { STRINGS: {} };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'renderer', 'i18n.js'), 'utf8'), { window: w });
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'renderer', 'locales', 'bn.js'), 'utf8'), { window: w });
  for (const lang of ['en', 'ru', 'bn']) {
    for (const key of ['lic.label', 'lic.consent', 'lic.companyUseBlocked', 'lic.weightsLicenceCaveat', 'pick.videoScore', 'vs.consent', 'about.link']) assert.ok(w.STRINGS[lang][key], `${lang} ${key}`);
  }
  assert.match(w.STRINGS.en['lic.companyUseBlocked'], /blocked until written permission/);
  // every part with a consent or a restriction is also a part of the picker
  const app = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'app.js'), 'utf8');
  assert.match(app, /licenceLine\(id\)/);
  assert.match(app, /data-consent="videoScore"/);
});

test('About screen: English and Bangla have the same keys, Bangla is real Bengali script, and FFmpeg, Remiqora and model licences are covered', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'about.js'), 'utf8');
  const objText = src.slice(src.indexOf('const S = {'), src.indexOf('let lang'));
  const S = vm.runInNewContext(`(${objText.slice('const S = '.length).replace(/;\s*$/, '')})`);
  assert.deepEqual(Object.keys(S.bn).sort(), Object.keys(S.en).sort());
  for (const k of Object.keys(S.bn)) if (!['version', 'platform'].includes(k) || true) assert.ok(S.bn[k].length > 0, k);
  const bengali = /[\u0980-\u09FF]/;
  for (const k of ['title', 'own', 'upstream', 'ffmpeg', 'modelsH', 'companyUseBlocked', 'disclaimer']) assert.match(S.bn[k], bengali, `bn ${k} is Bengali script`);
  assert.match(S.en.upstream, /Remiqora/);
  assert.match(S.en.upstream, /MIT/);
  assert.match(S.en.ffmpeg, /LGPLv3/);
  assert.match(S.bn.ffmpeg, /LGPLv3/);
  assert.match(S.en.companyUseBlocked, /written permission/);
  const html = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'about.html'), 'utf8');
  assert.match(html, /data-lang="bn"/);
  assert.match(html, /default-src 'none'/, 'same strict CSP as the setup page');
  const css = fs.readFileSync(path.join(__dirname, '..', 'renderer', 'about.css'), 'utf8');
  assert.match(css, /Nirmala UI/);
  // the data the screen shows is in the manifest and the licence files are packaged
  assert.ok(Object.keys(manifest.licences).length > 8);
  const builder = fs.readFileSync(path.join(__dirname, '..', 'electron-builder.yml'), 'utf8');
  assert.match(builder, /to: legal/);
  assert.match(builder, /to: locks/);
  assert.match(fs.readFileSync(path.join(__dirname, '..', 'src', 'main.js'), 'utf8'), /about:data/);
});
