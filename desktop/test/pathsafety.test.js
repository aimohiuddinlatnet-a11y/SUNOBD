'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { isWritableDir, resolveUserDataDir, unusablePathMessage } = require('../src/pathsafety');

test('a writable folder passes, a path under a file does not', () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'l23-ps-'));
  assert.equal(isWritableDir(path.join(d, 'new', 'sub')), true);
  const f = path.join(d, 'file'); fs.writeFileSync(f, 'x');
  assert.equal(isWritableDir(path.join(f, 'sub')), false);
  assert.equal(isWritableDir(''), false);
});

test('userData falls back to LOCALAPPDATA, then the home folder, then reports failure', () => {
  const ok = (set) => (d) => set.has(d);
  const env = { LOCALAPPDATA: 'L' };
  const r1 = resolveUserDataDir('A', { env, homedir: 'H', writable: ok(new Set(['A'])) });
  assert.deepEqual([r1.dir, r1.usedFallback], ['A', false]);
  const r2 = resolveUserDataDir('A', { env, homedir: 'H', writable: ok(new Set([path.join('L', 'L23 Music Studio')])) });
  assert.equal(r2.usedFallback, true);
  const r3 = resolveUserDataDir('A', { env, homedir: 'H', writable: ok(new Set([path.join('H', '.l23-music-studio')])) });
  assert.equal(r3.usedFallback, true);
  const r4 = resolveUserDataDir('A', { env, homedir: 'H', writable: () => false });
  assert.equal(r4.dir, null);
  const msg = unusablePathMessage('x', r4.tried);
  assert.match(msg, /What to do/);
  assert.ok(msg.indexOf('What to do') < msg.indexOf('REMIQORA_USER_DATA'), 'plain advice comes before the env names');
  assert.match(msg, /Advanced: .*REMIQORA_USER_DATA/s);
});

test('NSIS include removes the updater cache only on a real uninstall', () => {
  const nsh = fs.readFileSync(path.join(__dirname, '..', 'build', 'installer.nsh'), 'utf8');
  assert.match(nsh, /customUnInstall/);
  assert.match(nsh, /ifNot\} \$\{isUpdated\}/);
  assert.match(nsh, /l23-music-studio-desktop-updater/);
  const yml = fs.readFileSync(path.join(__dirname, '..', 'electron-builder.yml'), 'utf8');
  assert.match(yml, /include:\s*build\/installer\.nsh/);
  const pkg = require('../package.json');
  assert.equal(`${pkg.name}-updater`, 'l23-music-studio-desktop-updater');
});
