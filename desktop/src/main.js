'use strict';
const { app, BrowserWindow, ipcMain, dialog, shell, Menu, clipboard } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const acceptance = require('./acceptance');
const { PLATFORM, resourcePaths, resolveDataRoot, layout, DATA_FOLDER } = require('./paths');
const manifest = require('../manifest.json');
const { runChecks } = require('./bootstrap/checks');
const { describePlan, runSetup, isSetupComplete, coreContext: coreContextOf } = require('./bootstrap/run');
const { loadProbe } = require('./bootstrap/probe');
const { BackendServer } = require('./server');
const { resolveUserDataDir, unusablePathMessage, isWritableDir } = require('./pathsafety');
const { loadConfig, updateConfig, ensureWritableDir } = require('./config');
const { FEATURE_IDS, PRECISIONS, ACE_MUSIC_LMS, ACE_MUSIC_DEFAULT_LMS, detectInstalled, resolveSelection, featureSizes, sa3Offered, sa3Defaults, coverOffered, aceMusicOffered, aceMusicMlx, aceMusicNoVllmMarker, settledAceMusicLms } = require('./bootstrap/features');
const { signInWithHuggingFace } = require('./hfLogin');
const storage = require('./storage');
const mcpSetup = require('./mcpSetup');
const { uvEnv } = require('./bootstrap/components');
const { runCommand } = require('./proc');
const release = require('./release');
const { isOwnAppSender } = require('./senderGuard');

// Only these links can be opened from the first-run screen.
const EXTERNAL = {
  'nvidia-drivers': 'https://www.nvidia.com/drivers',
  issues: 'https://github.com/inikolax/remiqora/issues/new', // the upstream repo until L23 has its own tracker
  'hf-token': 'https://huggingface.co/settings/tokens/new?tokenType=read',
  // each Stable Audio 3 page, where the licence is accepted
  ...Object.fromEntries(Object.entries(manifest.stableAudio.models).map(([id, m]) => [`hf-${id}`, `https://huggingface.co/${m.repo}`])),
  // ACE Music: its site (the licence asks for the link) and the licence of its weights at the pinned revision
  acemusic: 'https://acemusic.ai',
  'acemusic-license': `https://huggingface.co/${manifest.aceMusic.hf.repo}/blob/${manifest.aceMusic.hf.revision}/LICENSE`,
};
const SETUP_PAGE = path.join(__dirname, '..', 'renderer', 'index.html');
const ABOUT_PAGE = path.join(__dirname, '..', 'renderer', 'about.html');

// Tests point the app at throwaway folders.
if (process.env.REMIQORA_USER_DATA) app.setPath('userData', process.env.REMIQORA_USER_DATA);
// A profile whose AppData is missing or read-only (redirected / roaming / half-made profiles): fall back to another
// per-user folder, or stop with a clear message, instead of dying in Electron's start-up.
let userDataProblem = null;
if (!process.env.REMIQORA_USER_DATA) {
  try {
    const resolved = resolveUserDataDir(app.getPath('userData'));
    if (!resolved.dir) userDataProblem = unusablePathMessage('the app settings', resolved.tried);
    else if (resolved.usedFallback) { app.setPath('userData', resolved.dir); console.warn(`L23: the default settings folder is not writable, using ${resolved.dir}`); }
  } catch (err) {
    userDataProblem = unusablePathMessage('the app settings', [String((err && err.message) || err)]);
  }
}

let win = null;
let ctx = null;
let server = null;
let setupAbort = null;
let quitting = false;
let savedPort = null;
let savedFeatures = null;
// A Hugging Face token the first-run screen checked; written into the chosen folder when the setup starts.
let pendingHfToken = null;
// A token from the browser sign-in: it expires in hours, so it is handed to this session's downloads, not saved.
let sessionHfToken = null;
let hfSignIn = null; // the browser sign-in waiting for its redirect

/** The context every setup call works with; `selection` is what the user picked, widened by what is installed. */
const storageFile = () => storage.settingsFile(app.getPath('userData'));
const storageRefusalOpts = () => ({ root: ctx && ctx.L.root, installDirs: [process.resourcesPath, path.dirname(app.getPath('exe')), __dirname].filter(Boolean) });

function buildContext(dataRoot) {
  // the per-role storage choices (first-run step / Settings) move the model cache and the AI-models folder
  const L = layout(dataRoot, PLATFORM, manifest, storage.readLocations(storageFile()));
  const installed = detectInstalled(L);
  return {
    L,
    manifest,
    platform: PLATFORM,
    resources: resourcePaths(app.isPackaged),
    storageFile: storageFile(),
    // the app's own folder, which the backend refuses as a data location (only when installed: a source run lives in the repo)
    installDir: app.isPackaged ? path.dirname(process.resourcesPath) : null,
    installed,
    // An install from before the choice existed has a state.json and got everything: it keeps everything.
    selection: resolveSelection(savedFeatures, installed, { legacyInstall: fs.existsSync(L.state) }),
    // Test switch: skip the multi-gigabyte components, e.g. REMIQORA_SKIP_COMPONENTS=ace-step,demucs,weights
    skip: (process.env.REMIQORA_SKIP_COMPONENTS || '').split(',').map((s) => s.trim()).filter(Boolean),
  };
}

/** The optional video-scoring models are offered on Windows x64 only (the platform the release is qualified on). */
const videoScoreOffered = () => !!manifest.videoScore && PLATFORM === 'win32-x64';

/** Keeps the picked parts (only ids and precisions we know) and rebuilds the context from them. */
async function saveFeatures(picked) {
  const clean = {
    yue2: !!picked.yue2,
    yue2Precisions: PRECISIONS.filter((p) => Array.isArray(picked.yue2Precisions) && picked.yue2Precisions.includes(p)),
    demucs: !!picked.demucs,
    aceBase: !!picked.aceBase,
    aceXl: !!picked.aceXl,
    stableAudio: !!picked.stableAudio,
    sa3Models: sa3Offered(manifest, PLATFORM).filter((m) => Array.isArray(picked.sa3Models) && picked.sa3Models.includes(m)),
    assistant: !!picked.assistant,
    cover: !!picked.cover && coverOffered(manifest, PLATFORM),
    aceMusic: !!picked.aceMusic && aceMusicOffered(manifest, PLATFORM),
    aceMusicLms: ACE_MUSIC_LMS.filter((m) => Array.isArray(picked.aceMusicLms) && picked.aceMusicLms.includes(m)),
    // the optional video-scoring models need the consent flag that the consent box sets: one without the other is off
    videoScore: !!picked.videoScore && !!picked.videoScoreConsent && videoScoreOffered(),
    videoScoreConsent: !!picked.videoScore && !!picked.videoScoreConsent && videoScoreOffered(),
  };
  savedFeatures = clean;
  await updateConfig(app.getPath('userData'), { features: clean });
  ctx = buildContext(ctx.L.root);
}

/**
 * The same context with only what is installed picked: the app can start once that is complete. An optional part that
 * was picked but not finished (an "add" left half way) does not hold the app back; its Install button resumes it.
 */
const coreContext = () => coreContextOf(ctx);

const hfTokenFile = () => path.join(ctx.L.hfHome, 'token');
const savedHfToken = () => { try { return fs.readFileSync(hfTokenFile(), 'utf8').trim(); } catch { return ''; } };

/**
 * Checks a Hugging Face token (or the one saved in the chosen folder) against the Stable Audio 3 checkpoints picked:
 * whose token it is, and which gated repos it may not download yet (the licence not accepted on the model page).
 * Hugging Face answers a file request on a gated repo with 403 until then. The token never leaves this process
 * except to huggingface.co. A pasted token is kept to be saved into the folder at the start (it lasts); one from the
 * browser sign-in (`session`) expires after 8 hours, so it only serves this run's downloads and is never saved.
 */
async function checkHfToken(token, models, { session = false } = {}) {
  const use = String(token || '').trim() || pendingHfToken || sessionHfToken || savedHfToken();
  if (!use) return { ok: false, code: 'empty' };
  const get = (url, method = 'GET') => fetch(url, { method, headers: { Authorization: `Bearer ${use}` }, redirect: 'manual', signal: AbortSignal.timeout(20000) });
  let user = '';
  try {
    const who = await get('https://huggingface.co/api/whoami-v2');
    if (who.status === 401) return { ok: false, code: 'login' };
    if (!who.ok) return { ok: false, code: 'network', detail: `whoami: HTTP ${who.status}` };
    user = (await who.json()).name || '';
    const denied = [];
    for (const m of models) {
      const repo = manifest.stableAudio.models[m] && manifest.stableAudio.models[m].repo;
      if (!repo) continue;
      const res = await get(`https://huggingface.co/${repo}/resolve/main/${manifest.stableAudio.requiredFiles[0]}`, 'HEAD');
      if (res.status === 401 || res.status === 403) denied.push(m);
      else if (res.status >= 400) return { ok: false, code: 'network', detail: `${repo}: HTTP ${res.status}` };
    }
    if (String(token || '').trim()) {
      if (session) sessionHfToken = use;
      else pendingHfToken = use;
    }
    return { ok: denied.length === 0, user, denied, checked: models };
  } catch (err) {
    return { ok: false, code: 'network', detail: err.message };
  }
}

/** One line in setup.log about the browser sign-in; never a token, only what went wrong. */
async function logHf(line) {
  try {
    await fs.promises.mkdir(ctx.L.logs, { recursive: true });
    await fs.promises.appendFile(path.join(ctx.L.logs, 'setup.log'), `\n[${new Date().toISOString()}] Hugging Face sign-in: ${line}\n`);
  } catch { /* the log is a help, not a requirement */ }
}

/** Free space the pending part of the plan needs: downloads plus unpacking and caches, about a third more. */
const neededBytes = (plan) => Math.ceil(plan.filter((c) => !c.done).reduce((a, c) => a + c.weight, 0) * 1.3);

const send = (payload) => { if (win && !win.isDestroyed()) win.webContents.send('setup:event', payload); };

function createWindow() {
  win = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: 900,
    minHeight: 620,
    show: false,
    title: release.windowTitle(),
    autoHideMenuBar: true, // the Help menu (About and licences, F1) shows with Alt
    backgroundColor: '#0f0f14',
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  win.once('ready-to-show', () => win.show());
  // D-R8-3: the served page sets its own <title>; the window keeps naming the build (title is the one place the label shows)
  win.webContents.on('page-title-updated', (event) => { event.preventDefault(); if (win && !win.isDestroyed()) win.setTitle(release.windowTitle()); });
  win.on('closed', () => { win = null; });

  // External links open in the system browser; the window only ever shows the setup page or our own backend.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (event, url) => {
    const own = url.startsWith('file:') || (server && server.url && url.startsWith(server.url));
    if (!own) {
      event.preventDefault();
      if (/^https?:\/\//.test(url)) shell.openExternal(url);
    }
  });
  if (!app.isPackaged && process.env.REMIQORA_DEVTOOLS) win.webContents.openDevTools({ mode: 'detach' });
}

let aboutWin = null;
/** The About and licences window: our own static page, same sandboxed preload, closes independently of the main window. */
function openAbout() {
  if (aboutWin && !aboutWin.isDestroyed()) { aboutWin.focus(); return; }
  aboutWin = new BrowserWindow({
    width: 920, height: 780, minWidth: 360, minHeight: 480, parent: win || undefined, title: `L23 Music Studio ${release.releaseLabel()} - About`, backgroundColor: '#16161d', autoHideMenuBar: true,
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  aboutWin.setMenuBarVisibility(false);
  aboutWin.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:\/\//.test(url)) shell.openExternal(url); return { action: 'deny' }; });
  aboutWin.webContents.on('will-navigate', (event) => event.preventDefault());
  aboutWin.on('closed', () => { aboutWin = null; });
  aboutWin.loadFile(ABOUT_PAGE);
}

/** What the About window shows: versions, the licence files shipped in resources/legal (size-capped), licences from the manifest. */
async function aboutData() {
  const dir = resourcePaths(app.isPackaged).legal;
  const read = async (name) => { try { return (await fs.promises.readFile(path.join(dir, name), 'utf8')).slice(0, 400000); } catch { return ''; } };
  return {
    version: app.getVersion(),
    releaseLabel: release.releaseLabel(),
    platform: PLATFORM,
    electron: process.versions.electron,
    ffmpegVersion: manifest.ffmpeg.version,
    // the installer's own GPU verdict (logs/cuda-probe.json): arch and message, or null when it never ran
    gpu: await loadProbe(ctx.L).then((p) => (p ? { status: p.status, arch: p.arch || '', message: p.message || '' } : null)).catch(() => null),
    legal: { LICENSE: await read('LICENSE'), THIRD_PARTY_NOTICES: await read('THIRD_PARTY_NOTICES.md'), FFMPEG_LICENSING: await read('FFMPEG_LICENSING.md') },
    licences: Object.fromEntries(Object.entries(manifest.licences || {}).filter(([k]) => !k.startsWith('_'))),
  };
}

function showSetup(query = {}) {
  return win.loadFile(SETUP_PAGE, { query });
}

/** Starts the backend, then swaps the window over to the real app. */
async function launch() {
  // Back from adding parts while the app ran: the backend is still up, just show it again. What was picked but not
  // installed is dropped, so a later start does not stop at the setup screen for it.
  if (server && server.url) {
    ctx = buildContext(ctx.L.root);
    // (ACE Music's vLLM-only models left out for a missing vLLM stay picked: see settledAceMusicLms)
    await saveFeatures({ ...ctx.installed, aceMusicLms: settledAceMusicLms(ctx.selection.aceMusicLms, ctx.installed, ctx.L) });
    await win.loadURL(server.url);
    return;
  }
  send({ type: 'starting' });
  server = new BackendServer(ctx);
  server.on('exit', (code) => {
    if (quitting) return;
    showSetup({ state: 'crashed', message: `The backend stopped (exit code ${code}).` });
  });
  try {
    const url = await server.start({ preferredPort: savedPort });
    if (server.port !== savedPort) {
      savedPort = server.port;
      await updateConfig(app.getPath('userData'), { port: savedPort });
    }
    await win.loadURL(url);
    notifyUnfinished(server.pendingOptional);
  } catch (err) {
    showSetup({ state: 'crashed', message: err.message });
  }
}

/** Tells the user (once per start, without blocking) that a part they ticked was not finished; its Install button is on the Models page. */
function notifyUnfinished(ids) {
  if (!ids || !ids.length || !win || win.isDestroyed()) return;
  dialog.showMessageBox(win, {
    type: 'info', title: 'L23 Music Studio', buttons: ['OK'],
    message: 'Some parts you chose were not finished installing.',
    detail: `Not installed yet: ${ids.join(', ')}.\n\nThe studio works without them. Open Models in the app and press Install on the part to finish it (internet needed).`,
  }).catch(() => {});
}

async function startSetup() {
  if (setupAbort) return;
  setupAbort = new AbortController();
  // the browser sign-in's token reaches the Stable Audio downloads through the environment (HF_TOKEN), never a file
  const run = { ...ctx, signal: setupAbort.signal, hfToken: sessionHfToken };
  let aceMusicEnvRan = false;
  try {
    await runSetup(run, (ev) => { if (ev.id === 'ace-music-env' && ev.status === 'running') aceMusicEnvRan = true; send(ev); });
    // ACE Music's environment was made without vLLM this time: the done screen says so (it is tried again after an update)
    send({ type: 'finished', complete: await isSetupComplete(ctx), aceMusicNoVllm: aceMusicEnvRan && fs.existsSync(aceMusicNoVllmMarker(ctx.L)) });
  } catch (err) {
    if (setupAbort.signal.aborted) send({ type: 'paused' });
    else send({ type: 'failed', componentId: err.componentId || null, message: err.message });
  } finally {
    setupAbort = null;
  }
}

/** Help > Testing dashboard: opens the local acceptance page in the default browser (see acceptance.js). Menu only, no IPC. */
async function openTestingDashboard() {
  const parent = win && !win.isDestroyed() ? win : undefined;
  const r = await acceptance.openDashboard({ dataRoot: ctx && ctx.L && ctx.L.root, bundledDir: resourcePaths(app.isPackaged).acceptance, openPath: (f) => shell.openPath(f) });
  if (!r.ok) dialog.showMessageBox(parent, { type: 'warning', title: 'L23 Music Studio', noLink: true, message: 'The testing dashboard could not be opened.', detail: r.error });
  return r;
}

let claudeSetupRunning = false;
/**
 * Help > Set up Claude connection: user-initiated only. Makes the bundled MCP server's venv (internet needed, said in the
 * first dialog; refused while Offline mode is on), then shows the `claude mcp add` command and the config JSON.
 * Two triggers, both user-initiated: the menu item (Ctrl+Shift+M) and the visible "Set up Claude connection" button in the
 * app (Settings > Offline, GPU and model packs), which reaches it over one parameterless IPC channel, 'claude:setup',
 * answered only for the app's own main window showing our own backend's exact origin (senderGuard.isOwnAppSender). Nothing
 * a page sends is used; the consent dialog below always shows and the Offline refusal still applies.
 */
async function setupClaude() {
  if (claudeSetupRunning || !ctx) return 'busy';
  claudeSetupRunning = true;
  // D-R9-6: what the user is told afterwards; 'cancelled' unless a later step sets another outcome
  let outcome = 'cancelled';
  const parent = win && !win.isDestroyed() ? win : undefined;
  const box = (opts) => dialog.showMessageBox(parent, { type: 'info', title: 'L23 Music Studio', noLink: true, ...opts });
  try {
    const port = (server && server.port) || savedPort;
    const baseUrl = server && server.url;
    const fetchOffline = baseUrl ? async () => (await (await fetch(`${baseUrl}api/system/offline`, { signal: AbortSignal.timeout(3000) })).json()).offline : null;
    if (await mcpSetup.isOffline({ L: ctx.L, fetchOffline })) {
      outcome = 'offline';
      await box({ message: 'Offline mode is on.', detail: 'Setting up the Claude connection downloads a few small Python packages, so nothing was done. Turn Offline mode off in Settings, run this again, then turn it back on.' });
      return outcome;
    }
    const stale = await mcpSetup.staleConfig(ctx.L);
    const staleNote = stale && stale.stale ? `\n\nA Claude connection from an earlier install was found, but the folder it points to (${stale.pythonPath}) no longer exists. It will be rewritten; if you added it to Claude with "claude mcp add", run the new command to replace that entry.` : '';
    const go = await box({ type: 'question', buttons: ['Set up', 'Cancel'], defaultId: 1, cancelId: 1, message: 'Set up the Claude connection?',
      detail: `${mcpSetup.networkNotice(await mcpSetup.hasManagedPython(ctx.L))} Everything goes into a private folder in your data folder. Nothing else is installed or changed, and no private data is sent. Afterwards you get a command to give to Claude.${staleNote}` });
    if (go.response !== 0) return outcome;
    parent && parent.setProgressBar(2);
    const result = await mcpSetup.setupClaudeConnection({ L: ctx.L, resources: ctx.resources, port, run: runCommand, uvEnv: uvEnv(ctx.L), fetchOffline });
    parent && parent.setProgressBar(-1);
    if (!result.ok) { outcome = 'failed'; await box({ type: 'warning', message: 'The Claude connection was not set up.', detail: result.message }); return outcome; }
    outcome = 'done';
    const shown = await box({ buttons: ['Copy command', 'Copy config JSON', 'Open folder', 'Close'], defaultId: 0, cancelId: 3, message: 'Claude connection ready.',
      detail: `Run this once in a terminal, or paste the config JSON into Claude's MCP settings:\n\n${result.command}\n\nIt points at the studio on port ${result.port}; if the studio later starts on another port, run this menu item again. Config file: ${result.configFile}` });
    if (shown.response === 0) clipboard.writeText(result.command);
    else if (shown.response === 1) clipboard.writeText(result.config);
    else if (shown.response === 2) shell.showItemInFolder(result.configFile);
  } catch (err) {
    parent && parent.setProgressBar(-1);
    outcome = 'failed';
    dialog.showErrorBox('L23 Music Studio', String((err && err.message) || err));
  } finally {
    claudeSetupRunning = false;
  }
  return outcome;
}

function registerIpc() {
  // D-R7-2: the one renderer entry to the Claude connection setup. No arguments are read; the answer says only whether the
  // dialog flow ran. A frame that is not our own app page (About, setup page, an injected or navigated page) is refused.
  ipcMain.handle('claude:setup', async (event) => {
    if (!isOwnAppSender(event, { win, serverUrl: server && server.url })) return { ok: false, reason: 'refused' };
    if (claudeSetupRunning) return { ok: false, reason: 'busy' };
    const outcome = await setupClaude();
    return { ok: true, outcome };
  });
  ipcMain.on('l23:bootstrap-token', (event) => {
    const url = event.senderFrame && event.senderFrame.url ? event.senderFrame.url : '';
    event.returnValue = server && server.url && server.uiSession && url.startsWith(server.url) ? server.uiSession.bootstrap : '';
  });
  ipcMain.handle('setup:context', async () => {
    const plan = await describePlan(ctx);
    const always = plan.filter((c) => ['uv', 'ffmpeg', 'backend-env', 'ace-step', 'ace-models'].includes(c.id));
    return {
      // The parts to choose from: what is picked, what is already on disk (shown as installed, not removable),
      // and how much each weighs.
      features: {
        ids: FEATURE_IDS,
        precisions: PRECISIONS,
        selection: ctx.selection,
        installed: ctx.installed,
        sizes: featureSizes(manifest, PLATFORM, ctx.selection),
        baseBytes: always.reduce((a, c) => a + c.weight, 0),
        // the XL model's video memory hint, compared on screen with the card found by the checks
        xlVramMiB: manifest.aceXlModel.recommendedVramMiB,
        // the Stable Audio 3 checkpoints this system can run, the ones ticked with it, and whether a token is saved
        sa3Models: sa3Offered(manifest, PLATFORM),
        sa3Defaults: sa3Defaults(manifest, PLATFORM),
        hfTokenSaved: !!pendingHfToken || !!sessionHfToken || !!savedHfToken(),
        // album covers: offered where an sd.cpp build is pinned; ticked by default from this much video memory
        coverOffered: coverOffered(manifest, PLATFORM),
        coverVramMiB: manifest.cover.recommendedVramMiB,
        // ACE Music: offered on this system (Windows, Apple silicon), its language models, and the video memory it wants;
        // on Apple silicon it runs on MLX with a fixed language model, and the memory note is the one measured upstream
        aceMusicOffered: aceMusicOffered(manifest, PLATFORM),
        aceMusicMlx: aceMusicMlx(manifest, PLATFORM),
        aceMusicMemoryGB: manifest.aceMusic.mlx ? manifest.aceMusic.mlx.memoryGB : null,
        aceMusicLms: ACE_MUSIC_LMS,
        aceMusicDefaultLms: ACE_MUSIC_DEFAULT_LMS,
        aceMusicVramMiB: manifest.aceMusic.recommendedVramMiB,
        aceMusicVramGB: manifest.aceMusic.vramGB,
        // Cinematic Score Studio's optional models: offered, the consent text to show, and each part's licence line
        videoScoreOffered: videoScoreOffered(),
        videoScoreConsentText: manifest.videoScore ? manifest.videoScore.consent.text : '',
        licences: Object.fromEntries(Object.entries(manifest.licences || {}).filter(([k]) => !k.startsWith('_'))),
        // nothing picked yet: the screen may still adjust the defaults to the card (q4_0 on a small one)
        untouched: savedFeatures === null,
        // no state.json either: a first run, not an install from before the choice (those never get covers by default)
        fresh: savedFeatures === null && !fs.existsSync(ctx.L.state),
      },
      neededBytes: neededBytes(plan),
      // Opened from the app to add parts: the server is running, setup is not a first run.
      adding: !!(server && server.url),
      version: app.getVersion(),
      platform: PLATFORM,
      // Every preferred language, like the app itself: Russian anywhere in the list selects Russian.
      // REMIQORA_LANG=en|ru forces the language (screenshots, trying another language on this machine).
      languages: process.env.REMIQORA_LANG ? [process.env.REMIQORA_LANG] : [app.getLocale(), ...app.getPreferredSystemLanguages()],
      dataRoot: ctx.L.root,
      plan,
      totalBytes: plan.reduce((sum, c) => sum + c.weight, 0),
    };
  });
  ipcMain.handle('setup:checks', async (_e, dataRoot) =>
    runChecks({ platform: PLATFORM, dataRoot: dataRoot || ctx.L.root, manifest, requiredBytes: neededBytes(await describePlan(ctx)) }));
  ipcMain.handle('setup:set-features', async (_e, picked) => { await saveFeatures(picked || {}); });
  ipcMain.handle('setup:hf-check', (_e, token, models) => checkHfToken(token, Array.isArray(models) ? models : []));
  // the other way to the same token: sign in in the browser; a second click starts over
  ipcMain.handle('setup:hf-signin', async (_e, models) => {
    if (hfSignIn) hfSignIn.abort();
    const mine = (hfSignIn = new AbortController());
    try {
      const token = await signInWithHuggingFace({ openUrl: (url) => shell.openExternal(url), signal: mine.signal });
      if (win && !win.isDestroyed()) win.focus();
      const result = await checkHfToken(token, Array.isArray(models) ? models : [], { session: true });
      await logHf(result.user ? `signed in as ${result.user}${result.denied && result.denied.length ? `, no access yet to ${result.denied.join(', ')}` : ''}` : `token check failed: ${result.code}${result.detail ? ` (${result.detail})` : ''}`);
      return result;
    } catch (err) {
      if (err.code !== 'aborted') await logHf(`failed: ${err.code || 'error'}: ${err.message}`);
      const code = err.code === 'aborted' ? 'aborted' : err.code === 'denied' ? 'denied-login' : err.code === 'timeout' ? 'timeout' : 'network';
      return { ok: false, code, detail: err.code === 'aborted' ? undefined : err.message };
    } finally {
      if (hfSignIn === mine) hfSignIn = null;
    }
  });
  // From the app: a "not installed" screen asks to add a part. Pick it and show the setup screen to download it.
  ipcMain.handle('app:add-features', async (_e, ids) => {
    if (setupAbort) return;
    // ACE Music's language models as they are on disk now: one removed on the Models page is not downloaded again
    const next = { ...ctx.selection, aceMusicLms: settledAceMusicLms(ctx.selection.aceMusicLms, detectInstalled(ctx.L), ctx.L) };
    for (const id of Array.isArray(ids) ? ids : []) {
      if (FEATURE_IDS.includes(id)) next[id] = true;
      if (PRECISIONS.includes(id)) { next.yue2 = true; next.yue2Precisions = [...new Set([...next.yue2Precisions, id])]; }
    }
    // Stable Audio 3 comes with its usual checkpoints ticked, as on the first run; the screen can untick them
    if (next.stableAudio && !ctx.installed.stableAudio && !(next.sa3Models || []).length) next.sa3Models = sa3Defaults(manifest, PLATFORM);
    // ACE Music with its INT4 language model ticked, as on the first run
    if (next.aceMusic && !(next.aceMusicLms || []).length) next.aceMusicLms = [...ACE_MUSIC_DEFAULT_LMS];
    await saveFeatures(next);
    await showSetup({ state: 'add' });
  });
  // aceMusicOffered: false where the installer has no ACE Music (Linux for now), so the app does not offer Install
  ipcMain.handle('app:features', () => ({ installed: detectInstalled(ctx.L), selection: ctx.selection, aceMusicOffered: aceMusicOffered(manifest, PLATFORM) }));
  ipcMain.handle('setup:choose-folder', async () => {
    const r = await dialog.showOpenDialog(win, { properties: ['openDirectory', 'createDirectory'] });
    if (r.canceled || !r.filePaths[0]) return null;
    const picked = r.filePaths[0];
    return path.basename(picked).toLowerCase() === DATA_FOLDER.toLowerCase() ? picked : path.join(picked, DATA_FOLDER);
  });
  // First-run storage step: where each kind of data goes (backend/app/storage.py roles). Only before the app is running;
  // afterwards the same choices are changed in Settings (/api/settings/storage), which writes the same file.
  ipcMain.handle('storage:get', () => ({ roles: storage.ROLES, locations: storage.readLocations(storageFile()), defaults: storage.defaultLocations(ctx.L.root), file: storageFile(), editable: !(server && server.url) && !setupAbort }));
  // Test switch (like REMIQORA_SKIP_COMPONENTS): REMIQORA_TEST_PICK_FOLDERS="a|b|c" answers the folder dialog with the next entry, so
  // an automated run can drive the setup screen without a native dialog. The pick still goes through every refusal.
  const testPicks = (process.env.REMIQORA_TEST_PICK_FOLDERS || '').split('|').filter((s) => s !== '');
  ipcMain.handle('storage:choose', async () => {
    if (testPicks.length) return testPicks.shift();
    const r = await dialog.showOpenDialog(win, { properties: ['openDirectory', 'createDirectory'] });
    return r.canceled || !r.filePaths[0] ? null : r.filePaths[0];
  });
  ipcMain.handle('storage:set', async (_e, picked) => {
    if ((server && server.url) || setupAbort) return { ok: false, errors: { _: 'busy' } };
    const res = await storage.saveLocations(storageFile(), picked, storageRefusalOpts());
    if (res.ok) ctx = buildContext(ctx.L.root);
    return res.ok ? { ok: true, locations: res.locations, hfHome: ctx.L.hfHome, models: ctx.L.models } : res;
  });
  ipcMain.handle('setup:set-root', async (_e, dir) => {
    try {
      await ensureWritableDir(dir);
    } catch (err) {
      return { ok: false, message: err.message };
    }
    ctx = buildContext(dir);
    await updateConfig(app.getPath('userData'), { dataRoot: dir });
    return { ok: true };
  });
  ipcMain.handle('setup:start', async () => {
    // Remember the chosen folder right away: an interrupted setup resumes there on the next start.
    await ensureWritableDir(ctx.L.root);
    await updateConfig(app.getPath('userData'), { dataRoot: ctx.L.root });
    // and the parts as they stand, defaults included: without a saved pick the next start would take this for an
    // install from before the choice existed and pick everything
    await saveFeatures(ctx.selection);
    // where huggingface_hub (the Stable Audio downloader, the app's Models page) looks for it
    if (pendingHfToken) {
      await fs.promises.mkdir(ctx.L.hfHome, { recursive: true });
      await fs.promises.writeFile(hfTokenFile(), pendingHfToken);
      pendingHfToken = null;
    }
    startSetup();
  });
  ipcMain.handle('setup:pause', () => { if (setupAbort) setupAbort.abort(new Error('paused')); });
  ipcMain.handle('setup:launch', () => launch());
  ipcMain.handle('setup:open-external', (_e, key) => { if (EXTERNAL[key]) shell.openExternal(EXTERNAL[key]); });
  ipcMain.handle('about:open', () => openAbout());
  ipcMain.handle('about:data', () => aboutData());
  ipcMain.handle('setup:open-logs', () => shell.openPath(ctx.L.logs));
  ipcMain.handle('setup:show-data', () => shell.openPath(ctx.L.root));
}

async function boot() {
  if (userDataProblem) { dialog.showErrorBox('L23 Music Studio', userDataProblem); app.exit(1); return; }
  const config = await loadConfig(app.getPath('userData'));
  savedPort = config.port || null;
  savedFeatures = config.features || null;
  // No saved folder (first start of the renamed app): an existing Remiqora folder is used in place, never moved.
  const found = config.dataRoot ? null : resolveDataRoot();
  if (found && found.source === 'legacy') console.warn(`L23: using the existing Remiqora data folder ${found.root} (nothing was moved)`);
  const chosenRoot = config.dataRoot || found.root;
  if (!isWritableDir(chosenRoot)) { dialog.showErrorBox('L23 Music Studio', unusablePathMessage('the data (models, projects)', [chosenRoot])); app.exit(1); return; }
  ctx = buildContext(chosenRoot);
  // ACE Music installed: its language models are the ones on disk (see settledAceMusicLms), not the first run's pick
  if (savedFeatures) {
    savedFeatures = { ...savedFeatures, aceMusicLms: settledAceMusicLms(savedFeatures.aceMusicLms, ctx.installed, ctx.L) };
    ctx = buildContext(ctx.L.root);
  }
  registerIpc();
  const helpMenu = { label: 'Help', submenu: [{ label: 'About L23 Music Studio and licences', accelerator: 'F1', click: () => openAbout() }, { label: 'Set up Claude connection (MCP)...', accelerator: 'CommandOrControl+Shift+M', click: () => setupClaude() }, { label: 'Testing dashboard (listening, checklists, bug report)...', accelerator: 'CommandOrControl+Shift+T', click: () => openTestingDashboard() }] };
  Menu.setApplicationMenu(Menu.buildFromTemplate(process.platform === 'darwin'
    ? [{ role: 'appMenu' }, { role: 'editMenu' }, { role: 'viewMenu' }, { role: 'windowMenu' }, helpMenu]
    : [helpMenu]));
  createWindow();
  // A saved data root means the user already went through the first run; go straight in when nothing is missing.
  if (config.dataRoot && (await isSetupComplete(coreContext(), { ignoreSkipped: true }))) await launch();
  else await showSetup();
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (!win) return;
    if (win.isMinimized()) win.restore();
    win.focus();
  });
  app.whenReady().then(boot).catch((err) => { dialog.showErrorBox('L23 Music Studio', err.stack || String(err)); app.exit(1); });

  app.on('window-all-closed', () => app.quit());

  // Stop the model servers through the backend before the process goes away, otherwise a GPU process can be left behind.
  app.on('before-quit', (event) => {
    if (quitting) return;
    quitting = true;
    if (setupAbort) setupAbort.abort(new Error('quit'));
    if (server) {
      event.preventDefault();
      server.stop().finally(() => app.quit());
    }
  });
}
