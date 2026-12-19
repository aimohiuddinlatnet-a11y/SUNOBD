'use strict';
const crypto = require('node:crypto');
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const net = require('node:net');
const path = require('node:path');
const { EventEmitter } = require('node:events');
const { spawnTree, killTree, cleanEnv } = require('./proc');
const { IS_WINDOWS } = require('./paths');
const { ffmpegExecutable } = require('./bootstrap/components');
const { backendStorageEnv } = require('./storage');
const { isSetupComplete, coreContext, unfinishedOptional } = require('./bootstrap/run');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function listenOnce(port) {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(port, '127.0.0.1', () => {
      const bound = srv.address().port;
      srv.close(() => resolve(bound));
    });
  });
}

/**
 * A free local port. The UI runs at http://127.0.0.1:<port>, and the browser keeps localStorage (language,
 * saved presets, LoRA list) per origin, so the port has to be the same on every start: `preferred` is tried first.
 */
async function freePort(preferred) {
  if (preferred) {
    try { return await listenOnce(preferred); } catch { /* taken by something else: pick another */ }
  }
  return listenOnce(0);
}

/**
 * Once setup is complete every engine environment already exists, so the `uv run ...` the backend uses to start the
 * engines (acestep-api, acestep-download, demucs) must not try to resolve, re-lock or download anything: with no
 * network that fails (or hangs) at launch. UV_OFFLINE stops network access and UV_FROZEN makes `uv run` use the lock
 * as it is (the CLI's --frozen). During setup these are NOT set (uvEnv in bootstrap/components.js): setup needs the
 * network. REMIQORA_ALLOW_ONLINE_UV=1 lets a developer opt out.
 */
function offlineUvEnv(setupComplete) {
  if (!setupComplete || process.env.REMIQORA_ALLOW_ONLINE_UV === '1') return {};
  return { UV_OFFLINE: '1', UV_FROZEN: '1' };
}

/** Environment of the backend and, through it, of the model servers it starts. */
function backendEnv({ L, manifest, platform, storageFile, installDir, setupComplete, uiSession }) {
  const release = require('./release');
  const sep = path.delimiter;
  const ffmpegBin = path.dirname(ffmpegExecutable(L, manifest, platform));
  const pathParts = [L.uvDir, ffmpegBin, L.yue2Bin, process.env.PATH || ''];
  return cleanEnv({
    PATH: pathParts.filter(Boolean).join(sep),
    UV_CACHE_DIR: L.uvCache,
    UV_PYTHON_INSTALL_DIR: L.pythonDir,
    UV_PYTHON_PREFERENCE: 'only-managed',
    HF_HOME: L.hfHome,
    TORCH_HOME: L.torchHome,
    UV_NO_PROGRESS: '1',
    // uv's own 30 s is too short for a slow line (issue #80); the Models page runs uv through the backend.
    UV_HTTP_TIMEOUT: process.env.UV_HTTP_TIMEOUT || '300',
    PYTHONUTF8: '1',
    // never write __pycache__ into the install folder (it would make the installed tree differ from the installer, F15)
    PYTHONDONTWRITEBYTECODE: '1',
    ...offlineUvEnv(setupComplete),
    // The packaged app serves its own window from this origin, so the strict Origin check (only the app's own origin
    // and the dev-server ports) is on by default here. A developer who needs the old check sets REMIQORA_STRICT_ORIGIN=0.
    // Dev runs of the backend (run.bat, dev.sh, uvicorn by hand) do not go through this and keep the lenient default.
    REMIQORA_STRICT_ORIGIN: process.env.REMIQORA_STRICT_ORIGIN || '1',
    // SYS-007: per-launch rights secret + bootstrap token, generated here and delivered to the window only over Electron IPC
    // (preload). The backend then refuses POST /api/l23/ui-session without the token, so a local process that merely forges
    // an Origin header cannot obtain the secret.
    ...(uiSession ? { L23_UI_SESSION_SECRET: uiSession.secret, L23_UI_BOOTSTRAP_TOKEN: uiSession.bootstrap } : {}),
    // D-R8-3: the build's own name, reported by GET /api/system/about
    L23_APP_VERSION: release.appVersion,
    L23_RELEASE_LABEL: release.releaseLabel(),
    ACE_STEP_DIR: L.aceStep,
    YUE2_DIR: L.yue2,
    DEMUCS_DIR: L.demucs,
    STABLE_AUDIO_DIR: L.stableAudio,
    PROMPT_ASSISTANT_DIR: L.promptAssistant,
    SDCPP_DIR: L.sdcpp,
    ACE_MUSIC_DIR: L.aceMusic,
    FFMPEG_BIN_DIR: ffmpegBin,
    // The prebuilt engine keeps its CUDA runtime DLLs next to the executable.
    CUDA_BIN_DIR: L.yue2Bin,
    REMIQORA_DATA_DIR: L.data,
    REMIQORA_LOG_DIR: L.logs,
    // the per-role storage choices (first-run step / Settings): the backend reads the same file the app seeded
    ...(storageFile ? backendStorageEnv({ file: storageFile, installDir }) : {}),
    // the video-scoring VLM where the installer put it (the AI-models location when one was chosen)
    VS_VLM_MODEL_DIR: L.videoScoreVlm,
    // RVC / voice-conversion weights and the optional aux packs live under the AI-models location, never the install folder
    L23_VOICE_MODELS_DIR: process.env.L23_VOICE_MODELS_DIR || path.join(L.models, 'voice'),
  });
}

/** Owns the FastAPI backend process: start, wait until it answers, stop cleanly. */
class BackendServer extends EventEmitter {
  constructor(ctx) {
    super();
    this.ctx = ctx;
    this.child = null;
    this.url = null;
    this.port = null;
    this.pendingOptional = [];
    this.uiSession = { secret: crypto.randomBytes(32).toString('base64url'), bootstrap: crypto.randomBytes(32).toString('base64url') };
  }

  async start({ timeoutMs = 90000, preferredPort } = {}) {
    const { L, resources } = this.ctx;
    await fsp.mkdir(L.logs, { recursive: true });
    await fsp.mkdir(L.data, { recursive: true });
    const port = await freePort(preferredPort);
    this.port = port;
    // The same gate as the launch: the core stack the app needs to run. An optional part that was ticked but is not
    // finished does not keep uv online (F11); it is listed in `pendingOptional` and the log for the app to surface.
    let setupComplete = false;
    this.pendingOptional = [];
    try {
      setupComplete = await isSetupComplete(coreContext(this.ctx), { ignoreSkipped: true });
      if (setupComplete) this.pendingOptional = await unfinishedOptional(this.ctx);
    } catch { /* unknown: leave uv online */ }
    const logStream = fs.createWriteStream(path.join(L.logs, 'backend-server.log'), { flags: 'a' });
    logStream.write(`\n--- start ${new Date().toISOString()} port ${port} offline-uv ${setupComplete}${this.pendingOptional.length ? ` unfinished optional parts: ${this.pendingOptional.join(', ')}` : ''}\n`);

    const child = spawnTree(L.backendPython, ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(port)], {
      cwd: resources.backend,
      env: backendEnv({ ...this.ctx, setupComplete, uiSession: this.uiSession }),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    this.child = child;
    child.stdout.pipe(logStream, { end: false });
    child.stderr.pipe(logStream, { end: false });
    let exitCode = null;
    child.on('exit', (code) => { exitCode = code ?? -1; logStream.end(); this.emit('exit', exitCode); });

    const base = `http://127.0.0.1:${port}/`;
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (exitCode !== null) throw new Error(`the backend exited with code ${exitCode} (see ${path.join(L.logs, 'backend-server.log')})`);
      try {
        const res = await fetch(`${base}api/orchestrator/status`, { signal: AbortSignal.timeout(2000) });
        if (res.ok) { this.url = base; return base; }
      } catch { /* not up yet */ }
      await sleep(400);
    }
    await this.stop();
    throw new Error('the backend did not answer in time');
  }

  /**
   * Stops the model servers through the backend first (otherwise a GPU process can outlive the app),
   * then ends the backend and everything left under it.
   */
  async stop() {
    const child = this.child;
    if (!child) return;
    if (this.url && child.exitCode === null) {
      try {
        await fetch(`${this.url}api/orchestrator/stop`, { method: 'POST', signal: AbortSignal.timeout(30000) });
      } catch { /* the backend may already be gone */ }
    }
    await killTree(child);
    for (let i = 0; i < 25 && child.exitCode === null; i++) await sleep(200);
    this.child = null;
    this.url = null;
  }
}

module.exports = { BackendServer, backendEnv, offlineUvEnv, freePort };
