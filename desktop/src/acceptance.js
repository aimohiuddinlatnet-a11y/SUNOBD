'use strict';
// Help > Testing dashboard: opens the owner's acceptance / testing page (listening checks, Bengali review, checklists, local bug
// report form) in the default browser as a local file. No network, no renderer-supplied path, no IPC: the menu item picks one of
// three fixed locations. A full copy with its media folder is preferred when the tester put one in the data folder; otherwise the
// small page bundled with the app (resources/acceptance, page only, no audio) is used and says itself when the media is absent.
const fs = require('node:fs');
const path = require('node:path');

const PAGE = 'index.html';
const MAX_BUNDLE_BYTES = 5 * 1024 * 1024;

/** The candidate pages in order: tester-supplied full copy in <data root>/acceptance, then the bundled page. */
function candidates({ dataRoot, bundledDir }) {
  const list = [];
  if (dataRoot) list.push({ source: 'data-folder', file: path.join(dataRoot, 'acceptance', PAGE) });
  if (bundledDir) list.push({ source: 'bundled', file: path.join(bundledDir, PAGE) });
  return list;
}

/** First existing regular file within the size bound; `mediaPresent` tells whether a media folder sits next to it. */
function resolveDashboard({ dataRoot, bundledDir, exists = fs.existsSync, stat = fs.statSync }) {
  for (const c of candidates({ dataRoot, bundledDir })) {
    try {
      if (!exists(c.file)) continue;
      const st = stat(c.file);
      if (!st.isFile() || st.size === 0) continue;
      if (c.source === 'bundled' && st.size > MAX_BUNDLE_BYTES) continue;
      return { ...c, mediaPresent: exists(path.join(path.dirname(c.file), 'media')) };
    } catch { /* try the next one */ }
  }
  return null;
}

/** Opens the page; returns { ok, source, file, error }. `openPath` is shell.openPath (resolves to '' or an error text). */
async function openDashboard({ dataRoot, bundledDir, openPath, exists, stat }) {
  const found = resolveDashboard({ dataRoot, bundledDir, exists, stat });
  if (!found) return { ok: false, error: 'The testing dashboard is not part of this build.' };
  const err = await openPath(found.file);
  return err ? { ok: false, ...found, error: err } : { ok: true, ...found };
}

module.exports = { PAGE, MAX_BUNDLE_BYTES, candidates, resolveDashboard, openDashboard };
