// Every static t('scoreStudio....') key used by the Score Studio files exists in en.ts, and the API file keeps its ROUTES table.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'

const root = new URL('../src/', import.meta.url)
const en = await readFile(new URL('locales/en.ts', root), 'utf8')
const files = [
  'views/ScoreStudioPage.vue',
  ...(await readdir(new URL('components/score/studio/', root))).map((f) => `components/score/studio/${f}`),
]

/** Walk en.ts text for the scoreStudio block and collect dotted leaf paths with a tiny brace-aware token scan (handles one-line objects). */
function leafPaths(): Set<string> {
  const start = en.indexOf('\n  scoreStudio: {')
  const end = en.indexOf('\n  footer: {')
  const block = en.slice(start, end)
  const out = new Set<string>()
  const stack: string[] = []
  for (const m of block.matchAll(/([A-Za-z_]+): \{|([A-Za-z_]+): '(?:[^'\\\\]|\\\\.)*'|\}/g)) {
    if (m[1]) stack.push(m[1])
    else if (m[2]) out.add([...stack, m[2]].join('.'))
    else stack.pop()
  }
  return out
}

test('static scoreStudio keys used in the UI exist in en.ts', async () => {
  const have = leafPaths()
  assert.ok(have.size > 150, `parsed ${have.size} keys`)
  const missing: string[] = []
  for (const f of files) {
    const src = await readFile(new URL(f, root), 'utf8')
    for (const m of src.matchAll(/t\('(scoreStudio\.[A-Za-z_.]+)'/g)) if (!have.has(m[1])) missing.push(`${f}: ${m[1]}`)
  }
  assert.deepEqual(missing, [])
})

test('dynamic scoreStudio key families are complete', () => {
  const have = leafPaths()
  const families: Record<string, string[]> = {
    'mode': ['emotional', 'scene_sync', 'precision', 'emotionalHint', 'scene_syncHint', 'precisionHint'],
    'role': ['intro', 'build', 'hit', 'climax', 'release', 'outro', 'ambient'],
    'gen': ['none', 'queued', 'done', 'stale', 'failed'],
    'hitKind': ['cut', 'accent', 'impact', 'climax', 'ending'],
    'snap': ['beat', 'onset', 'downbeat', 'free'],
    'ending': ['hard_stop', 'ring_out', 'fade'],
    'attest.why': ['upload', 'generate', 'export'],
    'import.busy': ['upload', 'ingest', 'analyze'],
    'cap': ['vlmMissing', 'aceMissing', 'ffmpegMissing', 'gpuBusy'],
  }
  for (const [fam, keys] of Object.entries(families)) for (const k of keys) assert.ok(have.has(`scoreStudio.${fam}.${k}`), `${fam}.${k}`)
  for (const e of ['rights', 'unsupported', 'gpuBusy', 'syncUnreachable', 'analysis', 'invalid', 'unavailable', 'badResponse', 'generic']) {
    assert.ok(have.has(`scoreStudio.err.${e}.title`) && have.has(`scoreStudio.err.${e}.body`), `err.${e}`)
  }
})

test('the API client documents every route in a verified ROUTES table with no GUESS left', async () => {
  const api = await readFile(new URL('api/videoScore.ts', root), 'utf8')
  assert.match(api, /ROUTES \(path under BASE\)/)
  // every row was verified against the real router by backend/tests/video_score/test_wp11_ui_contract.py
  assert.match(api, /ROUTE_TABLE_BEGIN[\s\S]*ROUTE_TABLE_END/)
  assert.doesNotMatch(api, /GUESS/)
  // all HTTP lives in this file
  for (const f of files) {
    const src = await readFile(new URL(f, root), 'utf8')
    assert.ok(!/\bfetch\(|\/api\/video-score/.test(src), `${f} must not call the backend directly`)
  }
})
