// Score Studio store against a stubbed fetch (a test double of the HTTP layer, not of results: nothing here is counted as
// a generated or analysed output). Covers: unavailable backend, rights gating, op posting, stale revision, errors.
import { test, beforeEach } from 'node:test'
import assert from 'node:assert/strict'
import { createPinia, setActivePinia } from 'pinia'
import { useVideoScoreStore } from '../src/stores/videoScore.ts'

type Call = { url: string; method: string; body: unknown }
let calls: Call[] = []
let handler: (c: Call) => { status: number; body?: unknown } = () => ({ status: 200, body: {} })

const settings = { genre: '', mood: '', instruments: [], tempo_bpm: null, intensity: 0.5, opening: '', development: '', climax_us: null, climax_scene_id: null, ending: 'fade', vocal: false, reference_traits: [], sync_strength: 0.5, ducking: { depth_db: 9, attack_ms: 80, release_ms: 400 } }
const cueA = { id: 'c1', idx: 0, start_us: 0, end_us: 10_000_000, scene_ids: [], title: 'A', role: 'intro', prompt: '', tempo_bpm: null, key: null, instruments: [], intensity_start: 0.5, intensity_end: 0.5, vocal: false, lyrics: '', seed: null, locked: false, gen_status: 'none', take_id: null, take_ids: [] }
const sheet = (cues: unknown[]) => ({ video_id: 'v1', duration_us: 60_000_000, fps: '25/1', cues, hit_points: [], target_curve_ref: null, global: {} })
const proj = (rev: string) => ({ id: 'p1', video_id: 'v1', name: 'P', mode: 'emotional', current_revision_id: rev, settings })
// Shapes as the real backend sends them (checked by backend/tests/video_score/test_wp11_ui_contract.py):
// GET /projects/{id} -> {project: {...row, revision_id, cuesheet, can_undo, can_redo, target_curve}}
const getBody = (rev: string, cues: unknown[] = [cueA]) => ({ project: { ...proj(rev), revision_id: rev, seq: 1, cuesheet: sheet(cues), can_undo: false, can_redo: false, target_curve: null } })
// PUT/undo/redo/draft/select -> {revision_id, cuesheet, seq, can_undo, can_redo, target_curve}
const revBody = (rev: string, cues: unknown[] = [cueA], f: { can_undo?: boolean; can_redo?: boolean } = {}) => ({ revision_id: rev, seq: 2, cuesheet: sheet(cues), can_undo: f.can_undo ?? true, can_redo: f.can_redo ?? false, target_curve: null })
const state = (rev: string, cues: unknown[] = [cueA]) => ({ project: proj(rev), cuesheet: sheet(cues), revisionId: rev, targetCurve: null, canUndo: false, canRedo: false })

beforeEach(() => {
  setActivePinia(createPinia())
  calls = []
  handler = () => ({ status: 200, body: {} })
  ;(globalThis as any).fetch = async (url: string, init?: RequestInit) => {
    const call: Call = { url, method: init?.method ?? 'GET', body: typeof init?.body === 'string' ? JSON.parse(init.body) : init?.body }
    calls.push(call)
    const r = handler(call)
    return new Response(r.body === undefined ? '' : JSON.stringify(r.body), { status: r.status, headers: { 'Content-Type': 'application/json' } })
  }
})

test('a backend that does not answer leaves an explicit unavailable state and no data', async () => {
  ;(globalThis as any).fetch = async () => { throw new TypeError('network') }
  const s = useVideoScoreStore()
  await s.init()
  assert.equal(s.backend, 'unavailable')
  assert.equal(s.error?.key, 'unavailable')
  assert.equal(s.project, null)
  assert.equal(s.cuesheet, null)
  assert.deepEqual(s.takes, [])
})

test('a missing router (404, no envelope) is reported as unavailable, not as a user error', async () => {
  handler = () => ({ status: 404, body: { detail: 'Not Found' } })
  const s = useVideoScoreStore()
  await s.init()
  assert.equal(s.backend, 'unavailable')
})

test('init reads capabilities and marks the backend ok; unreported encoders are "unknown", never "yes"', async () => {
  handler = () => ({ status: 200, body: { schema_version: 1, gpu_gate: { held: false, holder: '' }, vlm: { stub: true, model_configured: false }, generation: { adapter: 'x', real: true }, ffmpeg: { ffmpeg: '7.1', formats: { wav: { available: true }, mp3: { available: false } } } } })
  const s = useVideoScoreStore()
  await s.init()
  assert.equal(s.backend, 'ok')
  assert.equal(s.encoderState('wav'), 'yes')
  assert.equal(s.encoderState('mp3'), 'no')
  assert.equal(s.encoderState('flac'), 'unknown')
  assert.equal(s.capabilities?.vlm_available, false)
  assert.equal(s.capabilities?.gpu_busy, false)
  assert.equal(s.capabilities?.ace_available, true)
})

test('generate and export are held at the rights prompt until the user attests; nothing is sent before', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  handler = (c) => (c.url.endsWith('/generate') ? { status: 202, body: { job_ids: ['j1'] } } : c.url.includes('/jobs/') ? { status: 200, body: { job: { id: 'j1', status: 'done', error: null, result: {} } } } : c.url.endsWith('/takes') ? { status: 200, body: { items: [] } } : { status: 200, body: getBody('r1') })
  const ran = await s.generate('all')
  assert.equal(ran, false)
  assert.equal(s.attestFor, 'generate')
  assert.equal(calls.length, 0)
  await s.confirmAttestation({ thirdPartyMusicPresent: false, allowReferenceAudio: false, thirdPartyMusicLicensed: false })
  assert.equal(s.attestFor, null)
  assert.ok(calls.some((c) => c.url.endsWith('/projects/p1/generate') && c.method === 'POST'))
  assert.equal(s.attestation?.owns_or_licensed, true)
  s.stopPolling()

  const s2 = useVideoScoreStore()
  s2.attestation = null
  s2.project = s.project
  calls = []
  assert.equal(await s2.exportAll({ formats: ['wav'], stems: false, video: null, interchange: [] }), false)
  assert.equal(s2.attestFor, 'export')
  assert.equal(calls.length, 0)
  s2.cancelAttestation()
  assert.equal(s2.attestFor, null)
  assert.equal(calls.length, 0)
})

test('upload is gated too, and cancelling the prompt drops it', async () => {
  const s = useVideoScoreStore()
  const file = new File([new Uint8Array([1, 2, 3])], 'clip.mp4', { type: 'video/mp4' })
  assert.equal(await s.importVideo(file), false)
  assert.equal(s.attestFor, 'upload')
  s.cancelAttestation()
  assert.equal(calls.length, 0)
  assert.equal(s.pending, null)
})

test('an edit posts ops against the held revision and the answer replaces the local cue sheet', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  handler = () => ({ status: 200, body: revBody('r2', [{ ...cueA, title: 'Renamed' }]) })
  assert.equal(await s.updateCue('c1', { title: 'Renamed' }), true)
  const put = calls.find((c) => c.method === 'PUT')!
  assert.deepEqual(put.body, { base_revision_id: 'r1', ops: [{ op: 'cue.update', cue_id: 'c1', fields: { title: 'Renamed' } }] })
  assert.equal(s.revisionId, 'r2')
  assert.equal(s.cuesheet?.cues[0].title, 'Renamed')
  assert.equal(s.redoAvailable, false)
})

test('split, merge, delete and hit ops map to the documented op names', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  handler = () => ({ status: 200, body: revBody('r1') })
  await s.splitCue('c1', 5_000_000)
  await s.mergeCue('c1', 'c2')
  await s.addHit('c1', 2_000_000)
  await s.removeHit('h1')
  await s.setTargetCurve([0, 1], 10)
  await s.addCue(0, 1)
  await s.deleteCue('c1')
  await s.updateSettings({ intensity: 0.7 })
  const puts = calls.filter((c) => c.method === 'PUT').map((c) => (c.body as any).ops[0])
  assert.deepEqual(puts.map((o: any) => o.op), ['cue.split', 'cue.merge', 'hit.add', 'hit.remove', 'curve.update', 'cue.add', 'cue.delete', 'settings.update'])
  assert.deepEqual(puts[2].hit, { cue_id: 'c1', target_us: 2_000_000, kind: 'accent', weight: 0.5 })
  assert.deepEqual(puts[7].fields, { intensity: 0.7 })
})

test('a 409 reloads the project and sets the stale notice instead of overwriting', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  handler = (c) => (c.method === 'PUT' ? { status: 409, body: { error: { code: 'INVALID_INPUT', message: 'stale base' } } } : { status: 200, body: getBody('r9') })
  assert.equal(await s.updateCue('c1', { title: 'x' }), false)
  assert.equal(s.notice, 'stale')
  assert.equal(s.revisionId, 'r9')
  assert.equal(s.error, null)
})

test('a backend error envelope becomes a specific UI error with its code', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  s.attestation = { schema_version: 1, owns_or_licensed: true, third_party_music_present: false, allow_reference_audio: false, third_party_music_licensed: false }
  handler = () => ({ status: 409, body: { schema_version: 1, error: { code: 'GPU_BUSY', message: 'busy', hint: 'wait' } } })
  await s.generate('all')
  assert.equal(s.error?.code, 'GPU_BUSY')
  assert.equal(s.error?.key, 'gpuBusy')
  assert.equal(s.error?.hint, 'wait')
  assert.equal(s.busy, '')
})

test('a project answer without a cue sheet is rejected, not guessed', async () => {
  handler = () => ({ status: 200, body: { project: { id: 'p1' } } })
  const s = useVideoScoreStore()
  await s.loadProject('p1')
  assert.equal(s.error?.code, 'BAD_RESPONSE')
  assert.equal(s.cuesheet, null)
})

test('undo makes redo available; a later edit clears it', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r2') as any)
  handler = () => ({ status: 200, body: revBody('r1', [cueA], { can_undo: false, can_redo: true }) })
  await s.undo()
  assert.equal(s.redoAvailable, true)
  assert.equal(s.canUndo, false)
  assert.equal(s.revisionId, 'r1')
  handler = () => ({ status: 200, body: revBody('r3') })
  await s.updateCue('c1', { title: 'y' })
  assert.equal(s.redoAvailable, false)
})

test('export state reads the job (GET /jobs/{id}) and the artifact ids from job.result.artifacts', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  s.attestation = { schema_version: 1, owns_or_licensed: true, third_party_music_present: false, allow_reference_audio: false, third_party_music_licensed: false }
  handler = (c) => (c.method === 'POST' ? { status: 202, body: { job_id: 'j9', job_ids: ['j9'] } } : { status: 200, body: { job: { id: 'j9', status: 'done', error: null, result: { artifacts: [{ artifact_id: 'a1' }, { artifact_id: 'a2' }] } } } })
  await s.exportAll({ formats: ['wav'], stems: false, video: null, interchange: [] })
  assert.ok(calls.some((c) => c.method === 'GET' && c.url === '/api/video-score/jobs/j9'))
  assert.equal(s.exportState.status, 'done')
  assert.deepEqual(s.exportState.artifactIds, ['a1', 'a2'])
})

test('a mode change patches the project and drafts on the same project (no new project)', async () => {
  const s = useVideoScoreStore()
  s.applyState(state('r1') as any)
  handler = (c) => (c.method === 'PATCH' ? { status: 200, body: { project: { ...proj('r1'), mode: 'precision' } } } : { status: 200, body: revBody('r2') })
  await s.switchMode('precision')
  assert.ok(calls.some((c) => c.method === 'PATCH' && c.url === '/api/video-score/projects/p1' && (c.body as any).mode === 'precision'))
  assert.ok(!calls.some((c) => c.method === 'POST' && c.url === '/api/video-score/projects'))
  assert.equal(s.mode, 'precision')
  assert.equal(s.project?.id, 'p1')
  assert.equal(s.revisionId, 'r2')
})

test('an empty file is refused at once with the unsupported-video message: no rights prompt, no request', async () => {
  const s = useVideoScoreStore()
  const ok = await s.importVideo(new File([], 'empty.mp4', { type: 'video/mp4' }))
  assert.equal(ok, false)
  assert.equal(s.error?.key, 'unsupported')
  assert.equal(s.attestFor, null)
  assert.equal(calls.length, 0)
})
