'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { defaultDataRoot, legacyDataRoot, resolveDataRoot, dataRootOverride } = require('../src/paths');

// Fake home and LOCALAPPDATA; `present` is the set of folders that exist on disk.
const WIN = { env: { LOCALAPPDATA: 'C:\\Users\\me\\AppData\\Local' }, platform: 'win32', homedir: 'C:\\Users\\me' };
const winLocal = (name) => path.join('C:\\Users\\me\\AppData\\Local', name);
const existsIn = (present) => (p) => present.includes(p);

test('the default data folder is L23 under the per-user app data folder', () => {
  assert.equal(defaultDataRoot({ ...WIN.env }, 'win32', WIN.homedir), winLocal('L23'));
  assert.equal(defaultDataRoot({}, 'darwin', '/Users/me'), path.join('/Users/me', 'Library', 'Application Support', 'L23'));
  assert.equal(defaultDataRoot({ XDG_DATA_HOME: '/data' }, 'linux', '/home/me'), path.join('/data', 'L23'));
});

test('the legacy Remiqora folder is where the old app kept its data on each OS', () => {
  assert.equal(legacyDataRoot({ ...WIN.env }, 'win32', WIN.homedir), winLocal('Remiqora'));
  assert.equal(legacyDataRoot({}, 'darwin', '/Users/me'), path.join('/Users/me', 'Library', 'Application Support', 'Remiqora'));
  assert.equal(legacyDataRoot({}, 'linux', '/home/me'), path.join('/home/me', '.local', 'share', 'Remiqora'));
});

test('L23_HOME and the older REMIQORA_HOME both override the default; L23_HOME wins', () => {
  assert.equal(dataRootOverride({ L23_HOME: 'D:\\models' }), path.resolve('D:\\models'));
  assert.equal(dataRootOverride({ REMIQORA_HOME: 'D:\\old' }), path.resolve('D:\\old'));
  assert.equal(dataRootOverride({ L23_HOME: 'D:\\new', REMIQORA_HOME: 'D:\\old' }), path.resolve('D:\\new'));
  assert.equal(dataRootOverride({}), null);
  assert.equal(defaultDataRoot({ REMIQORA_HOME: 'D:\\old' }, 'win32', WIN.homedir), path.resolve('D:\\old'));
});

test('a first start with no L23 folder and no Remiqora folder uses the new L23 folder', () => {
  const r = resolveDataRoot({ ...WIN, exists: existsIn([]) });
  assert.equal(r.source, 'new');
  assert.equal(r.root, winLocal('L23'));
  assert.equal(r.legacyFound, false);
});

test('an existing Remiqora folder is detected and used in place, never ignored', () => {
  const r = resolveDataRoot({ ...WIN, exists: existsIn([winLocal('Remiqora')]) });
  assert.equal(r.source, 'legacy');
  assert.equal(r.root, winLocal('Remiqora'));
  assert.equal(r.legacyFound, true);
});

test('when both folders exist the L23 folder wins, and the legacy one is still reported', () => {
  const r = resolveDataRoot({ ...WIN, exists: existsIn([winLocal('L23'), winLocal('Remiqora')]) });
  assert.equal(r.source, 'l23');
  assert.equal(r.root, winLocal('L23'));
  assert.equal(r.legacyFound, true);
});

test('an explicit override beats any folder found on disk', () => {
  const r = resolveDataRoot({
    env: { L23_HOME: 'D:\\pick', LOCALAPPDATA: WIN.env.LOCALAPPDATA },
    platform: 'win32',
    homedir: WIN.homedir,
    exists: existsIn([winLocal('Remiqora')]),
  });
  assert.equal(r.source, 'override');
  assert.equal(r.root, path.resolve('D:\\pick'));
  assert.equal(r.legacyFound, true);
});

test('detection only reads folders: it never creates, moves or deletes anything', () => {
  const seen = [];
  resolveDataRoot({ ...WIN, exists: (p) => { seen.push(p); return false; } });
  assert.deepEqual(seen.sort(), [winLocal('L23'), winLocal('Remiqora')].sort());
});
