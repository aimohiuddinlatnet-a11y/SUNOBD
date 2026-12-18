'use strict';
// SYS-007: the packaged backend gets a per-launch UI secret and bootstrap token that never appear in the window URL.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const manifest = require('../manifest.json');
const { backendEnv, BackendServer } = require('../src/server');
const { layout } = require('../src/paths');

test('backendEnv passes the per-launch secret and token only when given', () => {
  const L = layout(fs.mkdtempSync(path.join(os.tmpdir(), 'sys007-')), 'win32-x64', manifest);
  const none = backendEnv({ L, manifest, platform: 'win32-x64' });
  assert.equal(none.L23_UI_BOOTSTRAP_TOKEN, undefined);
  const env = backendEnv({ L, manifest, platform: 'win32-x64', uiSession: { secret: 's'.repeat(43), bootstrap: 'b'.repeat(43) } });
  assert.equal(env.L23_UI_SESSION_SECRET, 's'.repeat(43));
  assert.equal(env.L23_UI_BOOTSTRAP_TOKEN, 'b'.repeat(43));
});

test('every BackendServer gets fresh, distinct random secrets', () => {
  const a = new BackendServer({}); const b = new BackendServer({});
  assert.notEqual(a.uiSession.secret, a.uiSession.bootstrap);
  assert.notEqual(a.uiSession.secret, b.uiSession.secret);
  assert.ok(a.uiSession.bootstrap.length >= 40);
});

test('preload exposes the token only through IPC and main answers only our own backend frame', () => {
  const pre = fs.readFileSync(path.join(__dirname, '../src/preload.js'), 'utf8');
  const main = fs.readFileSync(path.join(__dirname, '../src/main.js'), 'utf8');
  assert.match(pre, /l23Bootstrap: \(\) => ipcRenderer\.sendSync\('l23:bootstrap-token'\)/);
  assert.match(main, /ipcMain\.on\('l23:bootstrap-token'[\s\S]*url\.startsWith\(server\.url\)/);
});
