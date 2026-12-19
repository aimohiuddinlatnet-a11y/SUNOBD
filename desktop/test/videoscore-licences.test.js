'use strict';
// VID-109: every pinned package of the optional video group is listed (name, pin, licence) in the shipped third-party
// notices and in docs/VID_LICENCES.md; no GPL package is pinned; the licence review is shipped with the legal files.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const manifest = require('../manifest.json');
const video = manifest.videoScore;
const root = path.join(__dirname, '..', '..');
const notices = fs.readFileSync(path.join(root, 'THIRD_PARTY_NOTICES.md'), 'utf8');
const review = fs.readFileSync(path.join(root, '..', 'docs', 'VID_LICENCES.md'), 'utf8');
const norm = (s) => s.toLowerCase().replace(/_/g, '-');
const pins = [...video.python.noDeps, ...video.python.packages].map((p) => { const [name, version] = p.split('=='); return { name, version }; });

test('every pinned package and the VLM revision appear in the shipped third-party notices with their version', () => {
  const n = norm(notices);
  for (const { name, version } of pins) {
    const line = n.split('\n').find((l) => l.startsWith('|') && l.includes(norm(name)));
    assert.ok(line, `${name} has a row in THIRD_PARTY_NOTICES.md`);
    assert.ok(line.includes(version.toLowerCase()), `${name} row names pin ${version}`);
    assert.match(line, /licen|bsd|mit|apache|isc|mpl|lgpl/i);
  }
  assert.ok(notices.includes(video.vlm.revision), 'VLM revision is named');
  assert.ok(notices.includes('Apache-2.0'));
});

test('the licence review lists every pinned package with its pin', () => {
  const r = norm(review);
  for (const { name, version } of pins) assert.ok(r.includes(norm(name)) && r.includes(version.toLowerCase()), `${name} ${version} in docs/VID_LICENCES.md`);
});

test('no pinned package is a GPL package and the exclusions are stated in the notices', () => {
  for (const { name } of pins) assert.ok(!/rubberband|gpl|x264|x265/i.test(name), name);
  assert.ok(video.python.excluded.some((x) => /pyrubberband/.test(x)));
  assert.match(notices, /No GPL component is bundled/);
});

test('the build ships the licence review with the legal files', () => {
  const prep = fs.readFileSync(path.join(__dirname, '..', 'scripts', 'prepare-resources.js'), 'utf8');
  assert.match(prep, /VID_LICENCES\.md/);
});
