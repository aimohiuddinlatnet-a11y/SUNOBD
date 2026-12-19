'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');

/** "win32-x64", "darwin-arm64", ... : the key used in manifest.json assets. */
const PLATFORM = `${process.platform}-${process.arch}`;

const IS_WINDOWS = process.platform === 'win32';

function repoRoot() {
  return path.resolve(__dirname, '..', '..');
}

/**
 * Where the backend sources, the built frontend, the ACE-Step patch and the Stable Audio 3 server sources live:
 * next to the app when installed, inside the repository when running from source.
 * The backend finds the frontend as ../frontend/dist relative to itself, so both
 * layouts keep that shape.
 */
function resourcePaths(isPackaged) {
  if (isPackaged) {
    const base = process.resourcesPath;
    return {
      backend: path.join(base, 'backend'),
      frontendDist: path.join(base, 'frontend', 'dist'),
      acePatch: path.join(base, 'patches', 'ace-step.patch'),
      aceMusicPatch: path.join(base, 'patches', 'ace-music.patch'),
      sa3Server: path.join(base, 'sa3-server'),
      promptAssistant: path.join(base, 'prompt-assistant'),
      mcp: path.join(base, 'mcp'),
      locks: path.join(base, 'locks'),
      legal: path.join(base, 'legal'),
      acceptance: path.join(base, 'acceptance'),
    };
  }
  const root = repoRoot();
  return {
    backend: path.join(root, 'backend'),
    frontendDist: path.join(root, 'frontend', 'dist'),
    acePatch: path.join(root, 'external', 'patches', 'ace-step.patch'),
    aceMusicPatch: path.join(root, 'external', 'patches', 'ace-music.patch'),
    sa3Server: path.join(root, 'external', 'sa3-server'),
    promptAssistant: path.join(root, 'external', 'prompt-assistant'),
    mcp: path.join(root, 'mcp'),
    locks: path.join(root, 'desktop', 'locks'),
    legal: path.join(root, 'desktop', 'resources', 'legal'),
    acceptance: path.join(root, 'desktop', 'acceptance'),
  };
}

/** Data folder names: the current one, and the one used before the rename to L23 Music Studio. */
const DATA_FOLDER = 'L23';
const LEGACY_DATA_FOLDER = 'Remiqora';

/** The per-user parent folder that holds the data folder on this OS. */
function dataParent(env = process.env, platform = process.platform, homedir = os.homedir()) {
  switch (platform) {
    case 'win32':
      return env.LOCALAPPDATA || path.join(homedir, 'AppData', 'Local');
    case 'darwin':
      return path.join(homedir, 'Library', 'Application Support');
    default:
      return env.XDG_DATA_HOME || path.join(homedir, '.local', 'share');
  }
}

/** An explicit data root from the environment: L23_HOME, or the older REMIQORA_HOME. Null when neither is set. */
function dataRootOverride(env = process.env) {
  const value = env.L23_HOME || env.REMIQORA_HOME;
  return value ? path.resolve(value) : null;
}

function legacyDataRoot(env = process.env, platform = process.platform, homedir = os.homedir()) {
  return path.join(dataParent(env, platform, homedir), LEGACY_DATA_FOLDER);
}

/** Default data root. Models and generated audio are large, so it is per-user and never inside the install dir. */
function defaultDataRoot(env = process.env, platform = process.platform, homedir = os.homedir()) {
  return dataRootOverride(env) || path.join(dataParent(env, platform, homedir), DATA_FOLDER);
}

function isDirectory(p) {
  try {
    return fs.statSync(p).isDirectory();
  } catch {
    return false;
  }
}

/**
 * Picks the data root when the saved config names none (a first start of this app, or an install left by Remiqora).
 * Nothing is moved, copied or deleted. Order: an explicit override; the L23 folder when it exists; an existing
 * Remiqora folder, used in place (source 'legacy') so its models and projects are not silently ignored; else the
 * new L23 folder (source 'new'). `legacyFound` tells the caller that old data exists, whichever root is used.
 */
function resolveDataRoot({
  env = process.env,
  platform = process.platform,
  homedir = os.homedir(),
  exists = isDirectory,
} = {}) {
  const legacyRoot = legacyDataRoot(env, platform, homedir);
  const legacyFound = exists(legacyRoot);
  const override = dataRootOverride(env);
  if (override) return { root: override, source: 'override', legacyRoot, legacyFound };
  const root = defaultDataRoot(env, platform, homedir);
  if (exists(root)) return { root, source: 'l23', legacyRoot, legacyFound };
  if (legacyFound) return { root: legacyRoot, source: 'legacy', legacyRoot, legacyFound };
  return { root, source: 'new', legacyRoot, legacyFound };
}

/**
 * Every path the installer and the server use, all under one root the user can pick. `locations` is the per-role
 * choice saved by the first-run storage step or Settings (src/storage.js, the same file the backend reads): the model
 * cache role moves the Hugging Face / torch / uv caches and the download staging folder, the AI-models role moves the
 * weights that are not part of an engine's own checkout (ACE Music, the video-scoring VLM). Roles left out keep
 * their place under `root`.
 */
function layout(root, platform = PLATFORM, manifest = null, locations = {}) {
  const engineAsset = manifest && manifest.engine.assets[platform];
  const preset = engineAsset ? engineAsset.preset : IS_WINDOWS ? 'windows-cuda-release' : 'macos-metal-release';
  const yue2 = path.join(root, 'engines', 'YuE2');
  const uvDir = path.join(root, 'tools', 'uv');
  const backendVenv = path.join(root, 'backend-venv');
  const cache = locations.model_cache ? path.resolve(locations.model_cache) : path.join(root, 'cache');
  const models = locations.ai_models ? path.resolve(locations.ai_models) : path.join(root, 'models');
  const chosenModels = !!locations.ai_models;
  const aceMusic = path.join(root, 'engines', 'ACEMusic');
  return {
    root,
    uvDir,
    uvBin: path.join(uvDir, IS_WINDOWS ? 'uv.exe' : 'uv'),
    ffmpegDir: path.join(root, 'tools', 'ffmpeg'),
    pythonDir: path.join(root, 'tools', 'python'),
    uvCache: path.join(cache, 'uv'),
    hfHome: path.join(cache, 'huggingface'),
    torchHome: path.join(cache, 'torch'),
    downloads: path.join(cache, 'downloads'),
    models,
    // ACE Music weights: inside the engine folder as before, or under the chosen AI-models folder (the backend reads
    // the same name, config.ACE_MUSIC_MODELS_DIR). YuE2's downloader fixes its own place, so those stay in the engine folder.
    aceMusicModels: chosenModels ? path.join(models, 'ACEMusic') : path.join(aceMusic, 'models'),
    aceStep: path.join(root, 'engines', 'ACE-Step-1.5'),
    yue2,
    yue2Bin: path.join(yue2, 'build', preset, 'bin'),
    demucs: path.join(root, 'engines', 'Demucs'),
    stableAudio: path.join(root, 'engines', 'StableAudio'),
    promptAssistant: path.join(root, 'engines', 'PromptAssistant'),
    // the cover engine (stable-diffusion.cpp): bin/ with sd-server and its libraries, models/ with the weights
    sdcpp: path.join(root, 'engines', 'sdcpp'),
    // ACE Music V1 Flash: bin/ (the acemusic service), src/ (its source and .venv), models/, and the service's own
    // library/ and config/ (backend/app/config.py, ACE_MUSIC_DIR)
    aceMusic,
    // Cinematic Score Studio (optional): its Python environment and the Qwen3-VL model folder (read by the video_score backend)
    videoScoreEnv: path.join(root, 'engines', 'video_score_env'),
    videoScoreVlm: path.join(models, 'video-score', 'Qwen3-VL-4B-Instruct'),
    backendVenv,
    backendPython: path.join(backendVenv, IS_WINDOWS ? 'Scripts' : 'bin', IS_WINDOWS ? 'python.exe' : 'python'),
    data: path.join(root, 'data'),
    logs: path.join(root, 'logs'),
    state: path.join(root, 'state.json'),
  };
}

module.exports = {
  PLATFORM, IS_WINDOWS, repoRoot, resourcePaths, defaultDataRoot, layout,
  resolveDataRoot, legacyDataRoot, dataRootOverride, DATA_FOLDER, LEGACY_DATA_FOLDER,
};
