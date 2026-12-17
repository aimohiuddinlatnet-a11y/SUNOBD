'use strict';
// The packaged app's backend runs with REMIQORA_STRICT_ORIGIN on unless the developer turns it off (D-C6).
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const manifest = require('../manifest.json');
const { backendEnv } = require('../src/server');
const { layout } = require('../src/paths');

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'remiqora-origin-'));

function withEnv(name, value, fn) {
  const before = process.env[name];
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
  try {
    return fn();
  } finally {
    if (before === undefined) delete process.env[name];
    else process.env[name] = before;
  }
}

test('the packaged backend defaults to the strict Origin check', () => {
  withEnv('REMIQORA_STRICT_ORIGIN', undefined, () => {
    const L = layout(tmp(), 'win32-x64', manifest);
    const env = backendEnv({ L, manifest, platform: 'win32-x64' });
    assert.equal(env.REMIQORA_STRICT_ORIGIN, '1');
  });
});

test('a developer can still choose the lenient check explicitly', () => {
  withEnv('REMIQORA_STRICT_ORIGIN', '0', () => {
    const L = layout(tmp(), 'win32-x64', manifest);
    assert.equal(backendEnv({ L, manifest, platform: 'win32-x64' }).REMIQORA_STRICT_ORIGIN, '0');
  });
});
