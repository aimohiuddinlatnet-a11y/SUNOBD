'use strict';
// Help > Testing dashboard: the menu item, the fixed page locations, graceful fallback, packaging size/no-media bound.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const acc = require('../src/acceptance');
const { resourcePaths } = require('../src/paths');

const read = (p) => fs.readFileSync(path.join(__dirname, '..', p), 'utf8');
const main = read('src/main.js');

function tmp() { return fs.mkdtempSync(path.join(os.tmpdir(), 'l23-acc-')); }
function page(dir, text = '<!doctype html><title>x</title>') { fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(path.join(dir, 'index.html'), text); }

test('the Help menu has a labelled Testing dashboard item that goes through openTestingDashboard', () => {
  assert.match(main, /label: 'Testing dashboard \(listening, checklists, bug report\)\.\.\.', accelerator: 'CommandOrControl\+Shift\+T', click: \(\) => openTestingDashboard\(\)/);
  const fn = main.slice(main.indexOf('async function openTestingDashboard()'), main.indexOf('let claudeSetupRunning'));
  assert.match(fn, /acceptance\.openDashboard\(/);
  assert.match(fn, /openPath: \(f\) => shell\.openPath\(f\)/);
  // no renderer input, no shell, no network
  assert.doesNotMatch(fn, /ipcMain|event|exec|spawn|runCommand|openExternal|fetch\(/);
});

test('no new IPC channel was added for the dashboard', () => {
  assert.doesNotMatch(read('src/preload.js'), /acceptance|dashboard/i);
  assert.doesNotMatch(main, /ipcMain\.(?:handle|on)\('[^']*(?:accept|dashboard)/i);
});

test('the data-folder copy wins over the bundled page and reports whether media sits next to it', () => {
  const data = tmp(); const bundled = tmp();
  page(bundled); page(path.join(data, 'acceptance'));
  let r = acc.resolveDashboard({ dataRoot: data, bundledDir: bundled });
  assert.equal(r.source, 'data-folder'); assert.equal(r.mediaPresent, false);
  fs.mkdirSync(path.join(data, 'acceptance', 'media'));
  r = acc.resolveDashboard({ dataRoot: data, bundledDir: bundled });
  assert.equal(r.mediaPresent, true);
});

test('falls back to the bundled page, and to nothing, without throwing', () => {
  const data = tmp(); const bundled = tmp();
  assert.equal(acc.resolveDashboard({ dataRoot: data, bundledDir: bundled }), null);
  page(bundled);
  const r = acc.resolveDashboard({ dataRoot: data, bundledDir: bundled });
  assert.equal(r.source, 'bundled'); assert.equal(r.file, path.join(bundled, 'index.html')); assert.equal(r.mediaPresent, false);
  assert.equal(acc.resolveDashboard({ dataRoot: null, bundledDir: null }), null);
  fs.writeFileSync(path.join(bundled, 'index.html'), ''); // empty file is not a page
  assert.equal(acc.resolveDashboard({ dataRoot: data, bundledDir: bundled }), null);
});

test('an oversized bundled page is not opened', () => {
  const bundled = tmp(); page(bundled);
  const big = { isFile: () => true, size: acc.MAX_BUNDLE_BYTES + 1 };
  assert.equal(acc.resolveDashboard({ dataRoot: null, bundledDir: bundled, stat: () => big }), null);
});

test('openDashboard opens exactly the resolved file and reports failures', async () => {
  const bundled = tmp(); page(bundled);
  const opened = [];
  let r = await acc.openDashboard({ dataRoot: null, bundledDir: bundled, openPath: async (f) => { opened.push(f); return ''; } });
  assert.equal(r.ok, true); assert.deepEqual(opened, [path.join(bundled, 'index.html')]);
  r = await acc.openDashboard({ dataRoot: null, bundledDir: bundled, openPath: async () => 'no handler' });
  assert.equal(r.ok, false); assert.equal(r.error, 'no handler');
  r = await acc.openDashboard({ dataRoot: null, bundledDir: path.join(bundled, 'missing'), openPath: async () => { throw new Error('must not be called'); } });
  assert.equal(r.ok, false); assert.match(r.error, /not part of this build/);
});

test('the installer ships the page (extraResources) and the paths agree', () => {
  const yml = read('electron-builder.yml');
  assert.match(yml, /from: resources\/acceptance\n\s+to: acceptance/);
  assert.match(read('scripts/prepare-resources.js'), /desktop', 'acceptance'/);
  assert.match(read('scripts/prepare-resources.js'), /media does not belong in resources\/acceptance/);
  const saved = process.resourcesPath;
  process.resourcesPath = path.join(path.sep, 'res');
  try { assert.equal(resourcePaths(true).acceptance, path.join(path.sep, 'res', 'acceptance')); } finally { process.resourcesPath = saved; }
  assert.equal(resourcePaths(false).acceptance, path.join(__dirname, '..', 'acceptance'));
});

test('the committed dashboard page is small, has no media beside it and is the real dashboard', () => {
  const dir = path.join(__dirname, '..', 'acceptance');
  const files = fs.readdirSync(dir);
  assert.deepEqual(files, ['index.html']);
  const size = fs.statSync(path.join(dir, 'index.html')).size;
  assert.ok(size > 10000 && size < acc.MAX_BUNDLE_BYTES, `size ${size}`);
  const html = read('acceptance/index.html');
  assert.match(html, /Test guide/); assert.match(html, /l23\.bug_report\/1/);
  // offline: no remote script, stylesheet, font or fetch
  assert.doesNotMatch(html, /<script[^>]+src=["']https?:|<link[^>]+href=["']https?:|\bfetch\(|XMLHttpRequest|sendBeacon/);
});
