'use strict';
// DESIGN ONLY. Writes offline-bundle.manifest.json: the list of everything a first run downloads on win32-x64, with
// the pinned sha256 where one exists. A future "offline bundle" is a folder with these files laid out as listed plus
// this manifest; the installer would look for it through L23_OFFLINE_BUNDLE and verify each file with the same hash
// gate before use. NOTHING reads this file yet and no offline install is claimed (docs/INSTALLER.md section 6).
const fs = require('node:fs');
const path = require('node:path');
const manifest = require('../manifest.json');

const platform = 'win32-x64';
const items = [];
const add = (id, kind, url, sha256, bytes) => items.push({ id, kind, url, sha256: sha256 || null, bytes: bytes || null });
const uv = manifest.uv.assets[platform]; add('uv', 'archive', uv.url, uv.sha256, uv.bytes);
const ff = manifest.ffmpeg.assets[platform]; add('ffmpeg', 'archive', ff.url, ff.sha256, ff.bytes);
for (const f of manifest.engine.assets[platform].files) add('engine', 'archive', f.url, f.sha256, f.bytes);
add('ace-step-source', 'archive', manifest.aceStep.url, manifest.aceStep.sha256, manifest.aceStep.bytes);
for (const f of manifest.cover.assets[platform].files) add('cover-server', 'archive', f.url, f.sha256, f.bytes);
for (const m of manifest.cover.models) add('cover-models', 'model', m.url, m.sha256, m.bytes);
add('ace-music-source', 'archive', manifest.aceMusic.source.url, manifest.aceMusic.source.sha256, manifest.aceMusic.source.bytes);
const am = manifest.aceMusic.assets[platform]; add('ace-music-bin', 'archive', am.url, am.sha256, am.bytes);
for (const [id, pin] of Object.entries(manifest.hfPins.repos)) {
  for (const [name, f] of Object.entries(pin.files)) {
    if (f.sha256 || f.sha256Masked) add(`hf:${id}`, 'model', `https://huggingface.co/${pin.repo}/resolve/${pin.revision}/${name}`, f.sha256, f.bytes);
  }
}
const out = {
  schema: 1,
  status: 'DESIGN, not read by the installer',
  platform,
  generatedFrom: 'manifest.json (hfPins, locks)',
  python: 'uv downloads python-build-standalone 3.12/3.13 itself (uv verifies its own hashes); a bundle would carry uv\'s python-install-dir and wheel cache populated from the lock files in locks/',
  locks: manifest.locks.files,
  items,
};
fs.writeFileSync(path.join(__dirname, '..', 'offline-bundle.manifest.json'), `${JSON.stringify(out, null, 2)}\n`);
const total = items.reduce((a, i) => a + (i.bytes || 0), 0);
console.log(`${items.length} items, ${(total / 1e9).toFixed(1)} GB listed (all ACE Music and YuE2 files included: a real bundle would pick a subset)`);
