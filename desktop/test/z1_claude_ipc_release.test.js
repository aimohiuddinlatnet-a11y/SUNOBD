'use strict';
// D-R7-2: the visible "Set up Claude connection" button reaches main over exactly one parameterless, sender-checked channel.
// D-R8-3: one release label for About, the window title, the backend env and the installer strings.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { isOwnAppSender } = require('../src/senderGuard');
const release = require('../src/release');
const pkg = require('../package.json');

const read = (p) => fs.readFileSync(path.join(__dirname, '..', p), 'utf8');
const pre = read('src/preload.js');
const main = read('src/main.js');

// the channels the preload and main exposed BEFORE this change (HEAD 9130fff) plus the one new channel: nothing else may appear
const EXPECTED_PRELOAD = ['setup:context', 'setup:checks', 'setup:choose-folder', 'setup:set-root', 'setup:start', 'setup:pause', 'setup:launch',
  'setup:open-external', 'setup:open-logs', 'setup:show-data', 'setup:set-features', 'setup:hf-check', 'setup:hf-signin', 'about:open', 'about:data',
  'app:features', 'app:add-features', 'storage:get', 'storage:choose', 'storage:set', 'l23:bootstrap-token', 'setup:event', 'claude:setup'].sort();

test('the preload exposes exactly one new function, setupClaude, with no parameters', () => {
  assert.match(pre, /setupClaude: \(\) => ipcRenderer\.invoke\('claude:setup'\),/);
  const channels = [...pre.matchAll(/ipcRenderer\.(?:invoke|sendSync|on)\('([^']+)'/g)].map((m) => m[1]);
  assert.deepEqual([...new Set(channels)].sort(), EXPECTED_PRELOAD);
  assert.equal(channels.filter((c) => c === 'claude:setup').length, 1);
  // nothing generic: no spread of arguments, no send(channel) pass-through, no ipcRenderer handed out
  assert.doesNotMatch(pre, /\.\.\.args|ipcRenderer\.send\(|exposeInMainWorld\([^)]*ipcRenderer\b[^.]/);
});

test('main registers exactly the expected handle/on channels and claude:setup is the only new one', () => {
  const handled = [...main.matchAll(/ipcMain\.(?:handle|on)\('([^']+)'/g)].map((m) => m[1]);
  assert.equal(handled.filter((c) => c === 'claude:setup').length, 1);
  // every channel main handles is one the preload may call (setup:event is main -> renderer only)
  for (const c of handled) assert.ok(EXPECTED_PRELOAD.includes(c), `unexpected channel handled in main: ${c}`);
});

test('the claude:setup handler validates the sender, reads no argument and still goes through setupClaude (consent dialog)', () => {
  const m = main.match(/ipcMain\.handle\('claude:setup', async \(event\) => \{([\s\S]*?)\n  \}\);/);
  assert.ok(m, 'handler not found');
  const body = m[1];
  assert.match(body, /isOwnAppSender\(event, \{ win, serverUrl: server && server\.url \}\)/);
  assert.ok(body.indexOf('isOwnAppSender') < body.indexOf('setupClaude()'), 'sender is checked before anything runs');
  assert.match(body, /await setupClaude\(\)/);
  assert.doesNotMatch(body, /\(event, [a-z]/i, 'no renderer argument is accepted');
  assert.doesNotMatch(body, /exec|spawn|runCommand|shell\./);
  // setupClaude keeps its own consent + offline gate
  const fn = main.slice(main.indexOf('async function setupClaude()'));
  assert.match(fn, /isOffline[\s\S]*Offline mode is on[\s\S]*Set up the Claude connection\?[\s\S]*if \(go\.response !== 0\) return outcome;[\s\S]*setupClaudeConnection/);
});

const frame = (url, parent = null) => ({ url, parent });
const win = (wc) => ({ isDestroyed: () => false, webContents: wc });
const URL_OWN = 'http://127.0.0.1:54321/';

test('isOwnAppSender: accepts only the main window top frame on the exact loopback origin', () => {
  const wc = {}; const w = win(wc);
  assert.equal(isOwnAppSender({ sender: wc, senderFrame: frame('http://127.0.0.1:54321/#/models') }, { win: w, serverUrl: URL_OWN }), true);
  const no = (event, ctx = { win: w, serverUrl: URL_OWN }) => assert.equal(isOwnAppSender(event, ctx), false);
  no({ sender: wc, senderFrame: frame('http://127.0.0.1:54322/') });          // another port
  no({ sender: wc, senderFrame: frame('http://127.0.0.1:543210/') });         // prefix trick that startsWith would accept
  no({ sender: wc, senderFrame: frame('http://localhost:54321/') });          // other host name
  no({ sender: wc, senderFrame: frame('https://127.0.0.1:54321/') });         // other scheme
  no({ sender: wc, senderFrame: frame('http://127.0.0.1.evil.test:54321/') });
  no({ sender: wc, senderFrame: frame('file:///C:/app/renderer/index.html') }); // the setup page
  no({ sender: wc, senderFrame: frame('https://example.com/') });
  no({ sender: {}, senderFrame: frame('http://127.0.0.1:54321/') });          // another window (About)
  no({ sender: wc, senderFrame: frame('http://127.0.0.1:54321/', {}) });      // a sub-frame
  no({ sender: wc, senderFrame: null });
  no({ sender: wc, senderFrame: frame('not a url') });
  no(null);
  no({ sender: wc, senderFrame: frame('http://127.0.0.1:54321/') }, { win: w, serverUrl: null }); // no backend yet
  no({ sender: wc, senderFrame: frame('http://127.0.0.1:54321/') }, { win: { isDestroyed: () => true, webContents: wc }, serverUrl: URL_OWN });
  no({ sender: wc, senderFrame: frame('http://127.0.0.1:54321/') }, { win: w, serverUrl: 'http://example.com:54321/' }); // never a non-loopback server
});

test('the menu item and its Ctrl+Shift+M accelerator are unchanged', () => {
  assert.match(main, /label: 'Set up Claude connection \(MCP\)\.\.\.', accelerator: 'CommandOrControl\+Shift\+M', click: \(\) => setupClaude\(\)/);
});

test('release label: one source (package.json version + releaseStage), version itself stays semver', () => {
  assert.equal(pkg.version, '0.9.0');
  assert.equal(pkg.releaseStage, 'Beta');
  assert.equal(release.releaseLabel(), 'v0.9.0 Beta');
  assert.equal(release.windowTitle(), 'L23 Music Studio v0.9.0 Beta');
});

test('identity strings are untouched: productName, appId, data folder, uninstall key inputs', () => {
  const yml = read('electron-builder.yml');
  assert.equal(pkg.productName, 'L23 Music Studio');
  assert.equal(pkg.name, 'l23-music-studio-desktop');
  assert.match(yml, /^appId: net\.latitude23\.musicstudio$/m);
  assert.match(yml, /^productName: L23 Music Studio$/m);
  assert.match(yml, /artifactName: L23-Music-Studio-Setup\.\$\{ext\}/);
  assert.match(yml, /shortcutName: L23 Music Studio$/m);
  assert.doesNotMatch(yml, /guid|uninstallDisplayName/i);
});

test('the window title, About and the backend env carry the label; the installer strings say Beta from the same version', () => {
  assert.match(main, /title: release\.windowTitle\(\)/);
  assert.match(main, /page-title-updated[\s\S]*event\.preventDefault\(\)[\s\S]*win\.setTitle\(release\.windowTitle\(\)\)/);
  assert.match(main, /releaseLabel: release\.releaseLabel\(\)/);
  assert.match(read('renderer/about.js'), /data\.releaseLabel \|\| data\.version/);
  const env = require('../src/server').backendEnv({
    L: require('../src/paths').layout(fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'z1-')), 'win32-x64', require('../manifest.json')),
    manifest: require('../manifest.json'), platform: 'win32-x64',
  });
  assert.equal(env.L23_RELEASE_LABEL, 'v0.9.0 Beta');
  assert.equal(env.L23_APP_VERSION, '0.9.0');
  const nsh = read('build/installer.nsh');
  assert.match(nsh, /!macro customHeader\s+BrandingText "\$\{PRODUCT_NAME\} v\$\{VERSION\} Beta"/);
  assert.match(nsh, /!macro customInstall\s+WriteRegStr SHELL_CONTEXT "\$\{UNINSTALL_REGISTRY_KEY\}" "DisplayVersion" "\$\{VERSION\} Beta"/);
  assert.ok(pkg.description.includes('v0.9.0 Beta'));
});

test('D-R9-6: setupClaude reports an outcome (done/offline/cancelled/failed) through the same parameterless channel', () => {
  const fn = main.slice(main.indexOf('async function setupClaude()'), main.indexOf('function registerIpc()'));
  for (const o of ['offline', 'cancelled', 'failed', 'done']) assert.match(fn, new RegExp(`outcome = '${o}'`));
  assert.match(fn, /return outcome;/);
  // D-R10-1: every early exit must return the outcome (a bare `return;` reported undefined -> generic UI text)
  assert.doesNotMatch(fn, /return;/);
  assert.ok((fn.match(/return outcome;/g) || []).length >= 4);
  assert.match(main, /const outcome = await setupClaude\(\);\s*return \{ ok: true, outcome \};/);
});
