'use strict';
// SYS-010: Unicode (Bangla, Cyrillic, CJK) folder names work in the desktop's path handling and storage settings file.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const storage = require('../src/storage');
const { isWritableDir } = require('../src/pathsafety');

const NAMES = ['বাংলা গান', 'Музыка данные', '音楽データ', 'mixed গান Песня 歌'];

test('Unicode folders are writable, saved to storage.json and read back byte-exact', async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'l23-uni-'));
  for (const n of NAMES) {
    const dir = path.join(base, n, 'models');
    assert.equal(isWritableDir(dir), true, n);
    const file = path.join(base, n + '.json');
    const res = await storage.saveLocations(file, { ai_models: dir, temp: path.join(base, n, 'tmp') });
    assert.ok(res.ok !== false, JSON.stringify(res));
    const back = storage.readLocations(file);
    assert.equal(back.ai_models, dir);
    assert.equal(back.temp, path.join(base, n, 'tmp'));
    assert.equal(fs.readFileSync(file, 'utf8').includes(n) || fs.readFileSync(file, 'utf8').includes(JSON.stringify(n).slice(1, -1)), true);
  }
  const env = storage.backendStorageEnv({ file: path.join(base, NAMES[0] + '.json'), installDir: base });
  assert.ok(Object.values(env).some((v) => String(v).includes(NAMES[0])), 'env passes the Unicode path to the backend');
});
