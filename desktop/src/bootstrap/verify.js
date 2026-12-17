'use strict';
// Hash gate for downloaded model files. The upstream downloaders (acestep-download, audio.cpp's model_manager_v2,
// huggingface_hub) fetch what the repository head holds and cannot be told a checksum, so after they finish the
// installer compares every pinned file with manifest.json "hfPins" (sha256 = the Hugging Face LFS oid). A file that
// differs is moved aside (`<name>.rejected-sha256`) so that nothing loads it, and the component fails with a
// HashVerificationError. Nothing here downloads anything.
const fsp = require('node:fs/promises');
const path = require('node:path');
const { sha256File } = require('./download');

class HashVerificationError extends Error {
  constructor(problems) {
    const lines = problems.map((p) => `${p.file}: ${p.reason}${p.expected ? ` (expected ${p.expected.slice(0, 16)}..., got ${String(p.actual || '').slice(0, 16)}...)` : ''}`);
    super(`Model file verification failed, the file was not used:\n${lines.join('\n')}`);
    this.name = 'HashVerificationError';
    this.code = 'hash-mismatch';
    this.problems = problems;
  }
}

/** The pinned entries (those with a sha256, or a size only where the hub hides the hash of a gated repository) of a repo whose path passes `wanted`, as [relativePath, entry]. */
function pinnedFiles(pin, wanted = () => true) {
  return Object.entries(pin.files).filter(([name, e]) => (e.sha256 || e.sha256Masked) && wanted(name));
}

/**
 * Verifies `entries` ([[relPath, {sha256, bytes}]]) under `root`. `toLocal` maps a repo path to the path on disk
 * (audio.cpp strips a prefix). A missing file is a problem; size is compared first so a truncated file is not hashed.
 * `onProgress(name)` is called before each file. Rejected files are renamed unless `quarantine` is false.
 */
async function verifyFiles(root, entries, { toLocal = (n) => n, quarantine = true, onProgress = () => {}, hash = sha256File } = {}) {
  const problems = [];
  for (const [name, entry] of entries) {
    const file = path.join(root, toLocal(name));
    onProgress(name);
    let stat;
    try { stat = await fsp.stat(file); } catch { problems.push({ file: name, reason: 'missing' }); continue; }
    if (entry.bytes !== undefined && stat.size !== entry.bytes) {
      problems.push({ file: name, reason: `size ${stat.size} differs from the pinned ${entry.bytes}`, local: file });
      continue;
    }
    if (!entry.sha256) continue; // size-only pin (hash hidden by the hub for a gated repository)
    const actual = await hash(file);
    if (actual !== entry.sha256) problems.push({ file: name, reason: 'sha256 differs from the pin', expected: entry.sha256, actual, local: file });
  }
  if (quarantine) {
    for (const p of problems) {
      if (p.local) await fsp.rename(p.local, `${p.local}.rejected-sha256`).catch(() => {});
    }
  }
  return problems;
}

/** verifyFiles, but throws a HashVerificationError when anything differs. */
async function assertVerified(root, entries, options) {
  const problems = await verifyFiles(root, entries, options);
  if (problems.length) throw new HashVerificationError(problems);
  return entries.length;
}

/** Install-time sanity: every pinned weight is there with its pinned size (cheap, no hashing). */
async function sizesMatch(root, entries, toLocal = (n) => n) {
  for (const [name, entry] of entries) {
    try { if ((await fsp.stat(path.join(root, toLocal(name)))).size !== entry.bytes) return false; } catch { return false; }
  }
  return true;
}

module.exports = { HashVerificationError, pinnedFiles, verifyFiles, assertVerified, sizesMatch };
