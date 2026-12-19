'use strict';
// Help > Set up Claude connection: command construction, Offline refusal, config text, no shell injection.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const m = require('../src/mcpSetup');
const { layout, resourcePaths, PLATFORM } = require('../src/paths');
const manifest = require('../manifest.json');

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'l23-mcpsetup-'));
function fixture() {
  const root = tmp();
  const L = layout(root, PLATFORM, manifest);
  const res = path.join(root, 'res');
  fs.mkdirSync(path.dirname(L.uvBin), { recursive: true });
  fs.writeFileSync(L.uvBin, 'x');
  fs.mkdirSync(path.join(res, 'mcp', 'src', 'l23_mcp'), { recursive: true });
  fs.writeFileSync(path.join(res, 'mcp', 'src', 'l23_mcp', 'server.py'), '#');
  fs.mkdirSync(path.join(res, 'locks', 'mcp'), { recursive: true });
  fs.writeFileSync(path.join(res, 'locks', 'mcp', 'requirements.lock.txt'), 'x==1 --hash=sha256:00\n');
  return { root, L, resources: { mcp: path.join(res, 'mcp'), locks: path.join(res, 'locks') } };
}
const recorder = () => { const calls = []; return { calls, run: async (cmd, args, opts) => { calls.push({ cmd, args, opts }); } }; };

test('uv is run with argument arrays, hash-checked, into a venv under the data root', async () => {
  const f = fixture();
  const r = recorder();
  const out = await m.setupClaudeConnection({ ...f, port: 9123, env: {}, run: r.run, uvEnv: { UV_X: '1' } });
  assert.equal(out.ok, true);
  assert.equal(r.calls.length, 2);
  for (const c of r.calls) { assert.equal(c.cmd, f.L.uvBin); assert.ok(Array.isArray(c.args)); assert.deepEqual(c.opts.env, { UV_X: '1' }); assert.equal(c.opts.shell, undefined); }
  const venv = path.join(f.root, 'mcp-venv');
  assert.deepEqual(r.calls[0].args, ['venv', '--python', '3.12', '--allow-existing', venv]);
  assert.deepEqual(r.calls[1].args.slice(0, 4), ['pip', 'install', '--require-hashes', '--python']);
  assert.ok(r.calls[1].args[4].startsWith(venv));
  assert.equal(r.calls[1].args[5], '-r');
  assert.equal(r.calls[1].args[6], path.join(f.resources.locks, 'mcp', 'requirements.lock.txt'));
  assert.ok(!r.calls.some((c) => c.args.includes('-e') || c.args.includes('--no-hashes')));
});

test('Offline mode on (env, persisted switch or live backend): nothing runs and nothing is written', async () => {
  for (const mode of ['env', 'file', 'backend']) {
    const f = fixture();
    const r = recorder();
    const env = mode === 'env' ? { L23_OFFLINE: '1' } : {};
    if (mode === 'file') { fs.mkdirSync(f.L.data, { recursive: true }); fs.writeFileSync(path.join(f.L.data, 'offline_mode.json'), JSON.stringify({ offline: true })); }
    const out = await m.setupClaudeConnection({ ...f, port: 9000, env, run: r.run, uvEnv: {}, fetchOffline: mode === 'backend' ? async () => true : null });
    assert.equal(out.ok, false, mode);
    assert.equal(out.reason, 'offline', mode);
    assert.equal(r.calls.length, 0, mode);
    assert.ok(!fs.existsSync(path.join(f.root, 'mcp')), mode);
  }
});

test('Offline is false when the file says so and the backend is unreachable', async () => {
  const f = fixture();
  assert.equal(await m.isOffline({ L: f.L, env: {}, fetchOffline: async () => { throw new Error('down'); } }), false);
  fs.mkdirSync(f.L.data, { recursive: true });
  fs.writeFileSync(path.join(f.L.data, 'offline_mode.json'), '{not json');
  assert.equal(await m.isOffline({ L: f.L, env: { L23_OFFLINE: '0' } }), false);
});

test('config text: current port, venv python, PYTHONPATH to resources/mcp/src, no secrets', async () => {
  const f = fixture();
  const out = await m.setupClaudeConnection({ ...f, port: 9377, env: {}, run: recorder().run, uvEnv: {} });
  const cfg = JSON.parse(out.config).mcpServers['l23-music-studio'];
  assert.equal(cfg.command, m.mcpLayout(f.L).python);
  assert.deepEqual(cfg.args, ['-m', 'l23_mcp.server']);
  assert.equal(cfg.env.L23_API_URL, 'http://127.0.0.1:9377');
  assert.equal(cfg.env.PYTHONPATH, path.join(f.resources.mcp, 'src'));
  assert.deepEqual(Object.keys(cfg.env).sort(), ['L23_API_URL', 'PYTHONDONTWRITEBYTECODE', 'PYTHONPATH']);
  assert.ok(!/SECRET|TOKEN|BOOTSTRAP/i.test(out.config + out.command));
  assert.equal(fs.readFileSync(m.mcpLayout(f.L).configFile, 'utf8'), out.config);
  assert.match(out.command, /^claude mcp add l23-music-studio --scope user -e L23_API_URL=http:\/\/127\.0\.0\.1:9377 /);
  assert.ok(out.command.endsWith('-m l23_mcp.server'));
});

test('paths with spaces are quoted; paths that could break out of the quotes are refused', () => {
  const base = { python: 'C:\\Users\\A B\\mcp-venv\\Scripts\\python.exe', srcDir: 'C:\\Program Files\\L23\\resources\\mcp\\src', port: 9000 };
  const c = m.addCommand(base);
  assert.ok(c.includes('-e PYTHONPATH="C:\\Program Files\\L23\\resources\\mcp\\src"'));
  assert.ok(c.includes('-- "C:\\Users\\A B\\mcp-venv\\Scripts\\python.exe" -m l23_mcp.server'));
  for (const bad of ['C:\\x" & calc & "', 'C:\\x`whoami`', 'C:\\$(evil)', 'a\nb', 'C:\\%PATH%']) {
    assert.throws(() => m.addCommand({ ...base, srcDir: bad }), /unsafe/);
  }
});

test('a port outside 1-65535 or not an integer is refused (no URL injection)', async () => {
  for (const p of [0, 70000, 9000.5, '9000', '9000/../x', null, undefined]) {
    assert.throws(() => m.claudeServerEntry({ python: 'p', srcDir: 's', port: p }), /port/);
    const f = fixture();
    const r = recorder();
    const out = await m.setupClaudeConnection({ ...f, port: p, env: {}, run: r.run, uvEnv: {} });
    assert.equal(out.reason, 'no-port');
    assert.equal(r.calls.length, 0);
  }
});

test('missing uv or missing bundled sources: a clear refusal, nothing runs', async () => {
  const a = fixture(); fs.rmSync(a.L.uvBin);
  const ra = recorder();
  assert.equal((await m.setupClaudeConnection({ ...a, port: 9000, env: {}, run: ra.run, uvEnv: {} })).reason, 'no-uv');
  const b = fixture(); fs.rmSync(path.join(b.resources.locks, 'mcp'), { recursive: true });
  const rb = recorder();
  assert.equal((await m.setupClaudeConnection({ ...b, port: 9000, env: {}, run: rb.run, uvEnv: {} })).reason, 'no-sources');
  assert.equal(ra.calls.length + rb.calls.length, 0);
});

test('a failing uv step is reported with the log path, no config is written', async () => {
  const f = fixture();
  const out = await m.setupClaudeConnection({ ...f, port: 9000, env: {}, run: async () => { throw new Error('uv pip exited with code 2'); }, uvEnv: {} });
  assert.equal(out.reason, 'failed');
  assert.match(out.message, /code 2[\s\S]*mcp-setup\.log/);
  assert.ok(!fs.existsSync(m.mcpLayout(f.L).configFile));
});

test('the real bundled lock is hash-pinned and the packaging picks the mcp folder up', () => {
  const lock = fs.readFileSync(path.join(__dirname, '..', 'locks', 'mcp', 'requirements.lock.txt'), 'utf8');
  const reqs = lock.split(/\r?\n(?=\S)/).filter((b) => /^[A-Za-z0-9_.-]+==/.test(b));
  assert.ok(reqs.length >= 10);
  for (const b of reqs) assert.match(b, /--hash=sha256:[0-9a-f]{64}/, b.split('\n')[0]);
  assert.match(lock, /^mcp==2\.3\.0/m);
  assert.equal(manifest.locks.files['mcp-env'], 'locks/mcp/requirements.lock.txt');
  const yml = fs.readFileSync(path.join(__dirname, '..', 'electron-builder.yml'), 'utf8');
  assert.match(yml, /from: resources\/mcp\s+to: mcp/);
  assert.ok(resourcePaths(false).mcp.endsWith(path.join('mcp')));
  const prep = fs.readFileSync(path.join(__dirname, '..', 'scripts', 'prepare-resources.js'), 'utf8');
  assert.ok(!/MCP_SOURCES = new Set\([^)]*tests/.test(prep));
});

test('D-R7-3: the confirmation names the exact hosts, and GitHub only when the managed Python is missing', async () => {
  const f = fixture();
  assert.equal(await m.hasManagedPython(f.L), false);
  fs.mkdirSync(path.join(f.L.pythonDir, 'cpython-3.12.11-windows-x86_64-none'), { recursive: true });
  assert.equal(await m.hasManagedPython(f.L), true);
  const other = fixture();
  fs.mkdirSync(path.join(other.L.pythonDir, 'cpython-3.13.5-windows-x86_64-none'), { recursive: true });
  assert.equal(await m.hasManagedPython(other.L), false, 'only the wanted 3.12 counts');
  const have = m.networkNotice(true);
  const miss = m.networkNotice(false);
  assert.match(have, /pypi\.org/); assert.match(have, /files\.pythonhosted\.org/); assert.doesNotMatch(have, /github/i);
  assert.match(miss, /pypi\.org/); assert.match(miss, /github\.com/); assert.match(miss, /Python 3\.12/);
});

test('D-R7-1: a config pointing into a deleted install is detected as stale and rewritten by the next setup', async () => {
  const f = fixture();
  assert.equal(await m.staleConfig(f.L), null, 'no config yet');
  const lay = m.mcpLayout(f.L);
  fs.mkdirSync(lay.dir, { recursive: true });
  const gone = path.join(f.root, 'deleted-install', 'resources', 'mcp', 'src');
  fs.writeFileSync(lay.configFile, m.configText({ python: lay.python, srcDir: gone, port: 8000 }));
  const s = await m.staleConfig(f.L);
  assert.equal(s.stale, true);
  assert.equal(s.pythonPath, gone);
  const r = recorder();
  const out = await m.setupClaudeConnection({ ...f, port: 8001, env: {}, run: r.run, uvEnv: {} });
  assert.equal(out.ok, true);
  const after = await m.staleConfig(f.L);
  assert.equal(after.stale, false);
  assert.equal(after.pythonPath, path.join(f.resources.mcp, 'src'));
  assert.ok(fs.readFileSync(lay.configFile, 'utf8').includes(':8001'));
});

test('D-R7-2: the Claude connection menu item has a keyboard accelerator; the only renderer trigger is the one parameterless claude:setup (see z1_claude_ipc_release.test.js)', () => {
  const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'main.js'), 'utf8');
  assert.match(src, /Set up Claude connection \(MCP\)\.\.\.', accelerator: 'CommandOrControl\+Shift\+M'/);
  const pre = fs.readFileSync(path.join(__dirname, '..', 'src', 'preload.js'), 'utf8');
  // the preload mentions Claude only in the single parameterless bridge function and its comment: no mcp/command/path surface
  assert.equal([...pre.matchAll(/ipcRenderer\.\w+\('claude:[^']+'/g)].length, 1);
  assert.doesNotMatch(pre, /mcp|'claude:(?!setup')|setupClaude: \([^)]/i);
});
