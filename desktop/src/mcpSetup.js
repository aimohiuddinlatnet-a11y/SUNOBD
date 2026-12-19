'use strict';
// "Set up Claude connection": a user-initiated step that makes the bundled MCP server (resources/mcp, package l23_mcp)
// usable from Claude on an installed-only machine. It creates a venv under the data root from a hash lock
// (`uv pip install --require-hashes`) with the app's own uv, then produces a ready-to-copy `claude mcp add` command and
// config JSON. No shell, no user-supplied path: every argument comes from the app's own layout. The MCP gets only the
// loopback backend URL, never the UI-session secret or bootstrap token.
const fsp = require('node:fs/promises');
const path = require('node:path');
const { IS_WINDOWS } = require('./paths');

const SERVER_NAME = 'l23-music-studio';
const PYTHON_VERSION = '3.12';

function mcpLayout(L) {
  const venv = path.join(L.root, 'mcp-venv');
  return {
    venv,
    python: path.join(venv, IS_WINDOWS ? 'Scripts' : 'bin', IS_WINDOWS ? 'python.exe' : 'python'),
    dir: path.join(L.root, 'mcp'),
    configFile: path.join(L.root, 'mcp', 'claude_config.json'),
    logFile: path.join(L.logs, 'mcp-setup.log'),
  };
}

/** The two uv invocations (argument arrays, run without a shell). */
function uvCommands(L, resources) {
  const m = mcpLayout(L);
  const lock = path.join(resources.locks, 'mcp', 'requirements.lock.txt');
  return {
    lock,
    venv: ['venv', '--python', PYTHON_VERSION, '--allow-existing', m.venv],
    install: ['pip', 'install', '--require-hashes', '--python', m.python, '-r', lock],
  };
}

const validPort = (port) => Number.isInteger(port) && port >= 1 && port <= 65535;

/** The MCP server entry (Claude's mcpServers format). Only the loopback URL; no tokens or secrets. */
function claudeServerEntry({ python, srcDir, port }) {
  if (!validPort(port)) throw new Error('invalid backend port');
  return {
    command: python,
    args: ['-m', 'l23_mcp.server'],
    env: { L23_API_URL: `http://127.0.0.1:${port}`, PYTHONPATH: srcDir, PYTHONDONTWRITEBYTECODE: '1' },
  };
}

function configText(args) {
  return JSON.stringify({ mcpServers: { [SERVER_NAME]: claudeServerEntry(args) } }, null, 2) + '\n';
}

/** Double-quote an argument for cmd.exe / PowerShell / POSIX display; refuses characters that could break out of the quotes. */
function quoteArg(value) {
  const s = String(value);
  if (/["\r\n\0`$%]/.test(s)) throw new Error(`unsafe character in a path: ${JSON.stringify(s)}`);
  return /[\s&|<>^();]/.test(s) ? `"${s}"` : s;
}

/** The `claude mcp add` line: user scope so it works from any folder. */
function addCommand({ python, srcDir, port }) {
  const e = claudeServerEntry({ python, srcDir, port }).env;
  return ['claude mcp add', SERVER_NAME, '--scope user',
    ...Object.entries(e).map(([k, v]) => `-e ${k}=${quoteArg(v)}`),
    '--', quoteArg(python), '-m', 'l23_mcp.server'].join(' ');
}

/** True when uv's managed Python `PYTHON_VERSION` is already in tools\python, so `uv venv` will not fetch it. */
async function hasManagedPython(L, readdir = (d) => fsp.readdir(d)) {
  try {
    const prefix = `cpython-${PYTHON_VERSION}.`;
    return (await readdir(L.pythonDir)).some((n) => n.startsWith(prefix));
  } catch { return false; }
}

/** The exact internet hosts the step may contact (D-R7-3): PyPI always; GitHub only when the managed Python is missing. */
function networkNotice(managedPythonPresent) {
  const pypi = 'pypi.org and files.pythonhosted.org (the MCP server\'s Python packages, about 50 MB, each checked against a fixed hash)';
  if (managedPythonPresent) return `This uses the internet once. Hosts contacted: ${pypi}. The private Python 3.12 is already installed, so nothing is fetched from anywhere else.`;
  return `This uses the internet once. Hosts contacted: ${pypi}; and, because the private Python 3.12 is not installed yet, github.com and its release-asset hosts (objects.githubusercontent.com / release-assets.githubusercontent.com) to download it (about 30 MB, uv's pinned python-build-standalone build).`;
}

/** D-R7-1: an earlier config whose PYTHONPATH folder no longer exists (the app was uninstalled/moved). Returns {stale, file} or null. */
async function staleConfig(L, { readFile = (f) => fsp.readFile(f, 'utf8'), exists = (p) => fsp.access(p).then(() => true, () => false) } = {}) {
  const m = mcpLayout(L);
  let cfg;
  try { cfg = JSON.parse(await readFile(m.configFile)); } catch { return null; }
  const entry = cfg && cfg.mcpServers && cfg.mcpServers[SERVER_NAME];
  const target = entry && entry.env && entry.env.PYTHONPATH;
  if (!target) return null;
  return { stale: !(await exists(target)), file: m.configFile, pythonPath: target };
}

const TRUTHY = /^(1|true|yes|on)$/i;

/** Offline mode is on if the env flag, the persisted switch, or (when it is running) the backend says so. Any source is enough. */
async function isOffline({ L, env = process.env, fetchOffline = null, readFile = (f) => fsp.readFile(f, 'utf8') }) {
  if (TRUTHY.test(String(env.L23_OFFLINE || '').trim())) return true;
  try {
    if (JSON.parse(await readFile(path.join(L.data, 'offline_mode.json'))).offline) return true;
  } catch { /* no file or unreadable: same as the backend, not offline */ }
  if (fetchOffline) {
    try { if ((await fetchOffline()) === true) return true; } catch { /* backend not reachable: the file/env answer stands */ }
  }
  return false;
}

/**
 * Runs the whole step. `run` is proc.runCommand, `uvEnv` the environment of the installer's own uv calls.
 * Returns {ok:true, python, srcDir, port, config, command, configFile} or {ok:false, reason, message}.
 */
async function setupClaudeConnection({ L, resources, port, env = process.env, run, uvEnv, fetchOffline = null, exists = (p) => fsp.access(p).then(() => true, () => false), onLine = () => {}, signal }) {
  const fail = (reason, message) => ({ ok: false, reason, message });
  if (await isOffline({ L, env, fetchOffline })) {
    return fail('offline', 'Offline mode is on, so nothing was downloaded or changed. Turn Offline mode off in Settings, run this again, and turn it back on afterwards.');
  }
  if (!validPort(port)) return fail('no-port', 'The studio is not running. Start it first so the connection can use its address.');
  if (!(await exists(L.uvBin))) return fail('no-uv', 'The installer tools are missing (uv). Finish the first-run setup first.');
  const srcDir = path.join(resources.mcp, 'src');
  const cmds = uvCommands(L, resources);
  if (!(await exists(path.join(srcDir, 'l23_mcp', 'server.py'))) || !(await exists(cmds.lock))) {
    return fail('no-sources', 'The MCP server files are missing from this build. Reinstall the app.');
  }
  const m = mcpLayout(L);
  try {
    await fsp.mkdir(L.logs, { recursive: true });
    const opts = { env: uvEnv, onLine, signal, logFile: m.logFile };
    await run(L.uvBin, cmds.venv, opts);
    await run(L.uvBin, cmds.install, opts);
    const entry = { python: m.python, srcDir, port };
    const config = configText(entry); // always rewritten, so a config left by an uninstalled build is replaced (D-R7-1)
    await fsp.mkdir(m.dir, { recursive: true });
    await fsp.writeFile(m.configFile, config);
    return { ok: true, python: m.python, srcDir, port, config, command: addCommand(entry), configFile: m.configFile };
  } catch (err) {
    return fail('failed', `${err && err.message ? err.message : err}\n\nSee ${m.logFile}`);
  }
}

module.exports = { SERVER_NAME, PYTHON_VERSION, mcpLayout, uvCommands, claudeServerEntry, configText, addCommand, quoteArg, isOffline, setupClaudeConnection, validPort, hasManagedPython, networkNotice, staleConfig };
