// Cinematic Score Studio client: EVERY HTTP call to /api/video-score lives in this file (WP-10).
// Payload shapes mirror backend/app/video_score/models.py (all times are integer microseconds, `*_us`).
//
// ROUTES (path under BASE). Every row below was checked against backend/app/video_score/router.py by
// backend/tests/video_score/test_wp11_ui_contract.py, which drives each one through the real FastAPI app (TestClient).
// That test reads the ROUTE_TABLE between the markers below, so keep this block in the same format.
//   BASE = /api/video-score
// ROUTE_TABLE_BEGIN
//   GET    /status
//   POST   /assets (multipart file+attestation)   -> {asset_id, job_id}
//   GET    /assets/{id}                            -> {asset}
//   DELETE /assets/{id}
//   GET    /assets/{id}/proxy                      video bytes, range
//   GET    /assets/{id}/thumbs/{scene_id}          image bytes
//   POST   /assets/{id}/analyze                    {vlm, vlm_frames_per_scene} -> {job_ids}
//   GET    /assets/{id}/scenes                     -> {scenes[], visual_curve, dialogue_regions[]}
//   POST   /projects                               {asset_id, name, mode, settings} -> {project}
//   GET    /projects                               -> {items}
//   GET    /projects/{id}                          -> {project: {..., revision_id, cuesheet, can_undo, can_redo, target_curve}}
//   PATCH  /projects/{id}                          {mode} -> {project}
//   POST   /projects/{id}/cuesheet/draft           {prompt, use_llm} -> revision answer
//   PUT    /projects/{id}/cuesheet                 {base_revision_id, ops[]} -> revision answer
//   POST   /projects/{id}/undo                     -> revision answer
//   POST   /projects/{id}/redo                     -> revision answer
//   POST   /projects/{id}/generate                 {cue_ids?, scope, variants} -> {job_ids}
//   POST   /projects/{id}/cues/{cue}/regenerate    {prompt_override?, seed?, task?} -> {job_id}
//   GET    /projects/{id}/takes                    -> {items}
//   GET    /projects/{id}/takes/{take}/audio       WAV bytes of an app-owned take, range
//   POST   /projects/{id}/takes/{take}/select      {cue_id} -> revision answer
//   POST   /projects/{id}/render                   {preview, quality} -> {job_id}
//   GET    /projects/{id}/sync-report              -> {artifact_id, report}
//   GET    /projects/{id}/preview                  mix audio, range
//   POST   /projects/{id}/export                   {formats[], stems, video, interchange[]} -> {job_id}
//   GET    /exports/{artifact}/download
//   GET    /jobs/{job}                             -> {job: {status, result, error}}
// ROUTE_TABLE_END
// "revision answer" = {revision_id, cuesheet, seq, can_undo, can_redo, target_curve}. The project settings and the
// mode change are not cue-sheet fields of that answer: settings.update is an op; the mode is PATCH /projects/{id}.
// Errors use the envelope {schema_version, error:{code,message,hint}}.

export const BASE = '/api/video-score'

export type Mode = 'emotional' | 'scene_sync' | 'precision'
export type CueRole = 'intro' | 'build' | 'hit' | 'climax' | 'release' | 'outro' | 'ambient'
export type GenStatus = 'none' | 'queued' | 'done' | 'stale' | 'failed'
export type HitKind = 'cut' | 'accent' | 'impact' | 'climax' | 'ending'
export type SnapMode = 'beat' | 'onset' | 'downbeat' | 'free'
export type AssetStatus = 'pending' | 'ingesting' | 'ready' | 'failed' | 'deleted'

export interface Attestation {
  schema_version: 1
  owns_or_licensed: boolean
  third_party_music_present: boolean
  allow_reference_audio: boolean
  third_party_music_licensed: boolean
}

export interface VideoAsset {
  id: string
  created_at?: string
  sha256?: string
  container: string
  video_codec: string
  width: number
  height: number
  fps_num: number
  fps_den: number
  frame_count: number
  duration_us: number
  vfr: boolean
  audio_present: boolean
  audio_codec: string
  sample_rate: number
  channels: number
  rotation: number
  status: AssetStatus
}

export interface SceneSegment {
  id: string
  video_id: string
  idx: number
  start_frame: number
  end_frame: number
  start_us: number
  end_us: number
  boundary_type: 'cut' | 'fade' | 'dissolve' | 'start' | 'end'
  boundary_conf: number
  motion_mean?: number | null
  vlm_emotion?: string | null
  vlm_intensity?: number | null
  vlm_summary?: string | null
  /** "none" when only OpenCV heuristics ran: the UI then says the emotion is heuristic. */
  vlm_model?: string | null
  user_edited: boolean
  has_thumb?: boolean
}

export interface IntensityCurve {
  /** Absent on the scene analysis curve (GET /scenes sends only sample_hz and values). */
  id?: string
  kind?: 'visual' | 'target' | 'music'
  sample_hz: number
  values: number[]
}

export interface DialogueRegion { start_us: number; end_us: number; conf: number }

export interface ScenesResponse {
  scenes: SceneSegment[]
  visual_curve: IntensityCurve | null
  dialogue_regions: DialogueRegion[]
}

export interface Cue {
  id: string
  idx: number
  start_us: number
  end_us: number
  scene_ids: string[]
  title: string
  role: CueRole
  prompt: string
  tempo_bpm: number | null
  key: string | null
  instruments: string[]
  intensity_start: number
  intensity_end: number
  vocal: boolean
  lyrics: string
  seed: number | null
  locked: boolean
  gen_status: GenStatus
  take_id: string | null
  take_ids: string[]
}

export interface HitPoint {
  id: string
  cue_id: string
  target_us: number
  kind: HitKind
  weight: number
  tolerance_ms: number
  snap: SnapMode
  achieved_us: number | null
  error_ms: number | null
}

export interface CueSheet {
  video_id: string
  duration_us: number
  fps: string
  cues: Cue[]
  hit_points: HitPoint[]
  target_curve_ref: string | null
  global: Record<string, unknown>
}

export interface ProjectSettings {
  genre: string
  mood: string
  instruments: string[]
  tempo_bpm: number | null
  intensity: number
  opening: string
  development: string
  climax_us: number | null
  climax_scene_id: string | null
  ending: 'hard_stop' | 'ring_out' | 'fade'
  vocal: boolean
  reference_traits: string[]
  sync_strength: number
  ducking: { depth_db: number; attack_ms: number; release_ms: number }
}

export interface ScoreProject {
  id: string
  video_id: string
  name: string
  mode: Mode
  current_revision_id: string | null
  settings: ProjectSettings
}

/** What GET /projects/{id} sends for `project`: the project row plus the current revision. */
type ProjectView = ScoreProject & {
  revision_id: string; seq: number; cuesheet: CueSheet; can_undo: boolean; can_redo: boolean; target_curve: IntensityCurve | null
}

export interface Take {
  id: string
  cue_id: string
  sample_rate: number
  duration_samples: number
  ace_task: 'text2music' | 'repaint' | 'cover'
  ace_model: string
  seed: number | null
  created_at: string
}

/** The part of the state every revision-moving call answers with (edit, draft, undo, redo, select). */
export interface RevisionState {
  cuesheet: CueSheet
  revisionId: string | null
  targetCurve: IntensityCurve | null
  canUndo: boolean
  canRedo: boolean
}
/** GET /projects/{id}: the revision state plus the project itself. */
export interface ProjectState extends RevisionState {
  project: ScoreProject
}

export interface Capabilities {
  /** Every field is optional: an absent field means "the backend did not report it", never "available". */
  gpu_busy?: boolean
  vlm_available?: boolean
  ace_available?: boolean
  encoders?: { wav?: boolean; mp3?: boolean; flac?: boolean }
  ffmpeg?: boolean
  [k: string]: unknown
}

export interface SyncReport {
  hits?: Array<{ hit_id: string; target_us: number; achieved_us: number | null; error_ms: number | null; status?: string }>
  [k: string]: unknown
}

export type ExportFormat = 'wav' | 'mp3' | 'flac'
export type Interchange = 'csv' | 'json' | 'edl' | 'fcpxml' | 'otio'
export interface ExportRequest {
  formats: ExportFormat[]
  stems: boolean
  video: { mode: 'copy_video_replace_audio' | 'reencode'; mix: 'music_only' | 'dialogue_plus_music' } | null
  interchange: Interchange[]
}

/** The cue sheet operations PUT /projects/{id}/cuesheet takes (backend/app/video_score/revisions.py, `_OPS`). */
export type CueSheetOp =
  | { op: 'cue.update'; cue_id: string; fields: Partial<Cue> }
  | { op: 'cue.move'; cue_id: string; start_us: number; end_us: number }
  | { op: 'cue.split'; cue_id: string; at_us: number }
  | { op: 'cue.merge'; cue_id: string; with_cue_id: string }
  | { op: 'cue.add'; start_us: number; end_us: number }
  | { op: 'cue.delete'; cue_id: string }
  | { op: 'hit.add'; hit: { cue_id: string; target_us: number; kind: HitKind; weight?: number } }
  | { op: 'hit.update'; hit_id: string; fields: Partial<HitPoint> }
  | { op: 'hit.remove'; hit_id: string }
  | { op: 'settings.update'; fields: Partial<ProjectSettings> }
  | { op: 'curve.update'; kind: 'target'; sample_hz: number; values: number[] }

/** A failure the UI can word honestly. `code` is the backend's, or UNAVAILABLE / NETWORK for no usable answer. */
export class VsError extends Error {
  code: string
  status: number
  hint: string
  constructor(code: string, message: string, status: number, hint = '') {
    super(message)
    this.name = 'VsError'
    this.code = code
    this.status = status
    this.hint = hint
  }
}

async function toError(resp: Response): Promise<VsError> {
  let code = 'HTTP_ERROR'
  let message = resp.statusText || `HTTP ${resp.status}`
  let hint = ''
  try {
    const data = await resp.clone().json()
    if (data && typeof data.error === 'object' && data.error) {
      code = String(data.error.code ?? code)
      message = String(data.error.message ?? message)
      hint = String(data.error.hint ?? '')
    } else if (typeof data?.detail === 'string') {
      message = data.detail
    }
  } catch { /* not JSON */ }
  // A missing router (404 with no envelope) or a down proxy (502/503/504) is "backend unavailable", not a user error.
  if (code === 'HTTP_ERROR' && [404, 502, 503, 504].includes(resp.status)) code = 'UNAVAILABLE'
  return new VsError(code, message, resp.status, hint)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response
  try {
    resp = await fetch(BASE + path, init)
  } catch {
    throw new VsError('NETWORK', 'The backend did not answer.', 0)
  }
  if (!resp.ok) throw await toError(resp)
  const text = await resp.text()
  return (text ? JSON.parse(text) : undefined) as T
}

function json<T>(path: string, body: unknown, method = 'POST', headers: Record<string, string> = {}): Promise<T> {
  return request<T>(path, { method, headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) })
}

const enc = encodeURIComponent

// ---- URLs for media elements (no fetch; the browser streams with range requests) ----
export const proxyUrl = (assetId: string): string => `${BASE}/assets/${enc(assetId)}/proxy`
export const thumbUrl = (assetId: string, sceneId: string): string => `${BASE}/assets/${enc(assetId)}/thumbs/${enc(sceneId)}`
export const takeAudioUrl = (projectId: string, takeId: string): string => `${BASE}/projects/${enc(projectId)}/takes/${enc(takeId)}/audio`
export const previewUrl = (projectId: string): string => `${BASE}/projects/${enc(projectId)}/preview`
export const downloadUrl = (artifactId: string): string => `${BASE}/exports/${enc(artifactId)}/download`

// ---- calls ----
/** Maps the backend GET /status onto Capabilities. A field the backend did not send stays undefined ("not reported"). */
export function readCapabilities(raw: any): Capabilities {
  const fmts = raw?.ffmpeg?.formats
  const enc = (f: string): boolean | undefined => (fmts && fmts[f] && typeof fmts[f].available === 'boolean' ? fmts[f].available : undefined)
  const caps: Capabilities = { raw }
  if (typeof raw?.gpu_gate?.held === 'boolean') caps.gpu_busy = raw.gpu_gate.held
  // The VLM stub is a test fixture, not a model: only a configured model counts as available.
  if (raw?.vlm && typeof raw.vlm.model_configured === 'boolean') caps.vlm_available = raw.vlm.model_configured
  if (raw?.generation && typeof raw.generation.real === 'boolean') caps.ace_available = raw.generation.real
  if (raw?.ffmpeg && typeof raw.ffmpeg === 'object') {
    caps.ffmpeg = raw.ffmpeg.ffmpeg != null
    caps.encoders = { wav: enc('wav'), mp3: enc('mp3'), flac: enc('flac') }
  }
  return caps
}
export const getStatus = async (): Promise<Capabilities> => readCapabilities(await request('/status'))

export function uploadAsset(file: File, attestation: Attestation, idempotencyKey?: string): Promise<{ asset_id: string; job_id?: number | string }> {
  const form = new FormData()
  // The backend checks the rights attestation BEFORE it stores any bytes: the attestation field must come first.
  form.append('attestation', JSON.stringify(attestation))
  form.append('file', file)
  return request('/assets', { method: 'POST', body: form, headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined })
}
export const getAsset = async (id: string): Promise<VideoAsset> => (await request<{ asset: VideoAsset }>(`/assets/${enc(id)}`)).asset
export const deleteAsset = (id: string): Promise<{ deleted: boolean }> => request(`/assets/${enc(id)}`, { method: 'DELETE' })
export const analyzeAsset = (id: string, body: { vlm: boolean; vlm_frames_per_scene: number }): Promise<{ job_ids: Array<number | string> }> =>
  json(`/assets/${enc(id)}/analyze`, body)
export const getScenes = (id: string): Promise<ScenesResponse> => request<ScenesResponse>(`/assets/${enc(id)}/scenes`)

export const listProjects = async (): Promise<ScoreProject[]> => (await request<{ items: ScoreProject[] }>('/projects')).items
export const createProject = async (body: { asset_id: string; name: string; mode: Mode; settings: Partial<ProjectSettings> }): Promise<ScoreProject> =>
  (await json<{ project: ScoreProject }>('/projects', body)).project
export const setProjectMode = async (id: string, mode: Mode): Promise<ScoreProject> =>
  (await json<{ project: ScoreProject }>(`/projects/${enc(id)}`, { mode }, 'PATCH')).project

/** Reads the revision part every revision-moving call answers with: {revision_id, cuesheet, can_undo, can_redo, target_curve}. */
function readRevision(raw: any): RevisionState {
  const cuesheet: CueSheet | undefined = raw?.cuesheet
  if (!cuesheet || !Array.isArray(cuesheet.cues)) throw new VsError('BAD_RESPONSE', 'The backend sent a revision without a cue sheet.', 200)
  return {
    cuesheet: { ...cuesheet, hit_points: cuesheet.hit_points ?? [] },
    revisionId: raw.revision_id ?? null,
    targetCurve: raw.target_curve ?? null,
    canUndo: raw.can_undo === true,
    canRedo: raw.can_redo === true,
  }
}
/** GET /projects/{id} answers {project: {...project row, revision_id, cuesheet, can_undo, can_redo, target_curve}}. */
function readState(raw: any): ProjectState {
  const view: ProjectView | undefined = raw?.project
  if (!view) throw new VsError('BAD_RESPONSE', 'The backend sent no project.', 200)
  const { cuesheet: _c, revision_id: _r, seq: _s, can_undo: _u, can_redo: _d, target_curve: _t, ...project } = view
  return { project: project as ScoreProject, ...readRevision(view) }
}
export const getProject = async (id: string): Promise<ProjectState> => readState(await request(`/projects/${enc(id)}`))
export const draftCuesheet = async (id: string, body: { prompt: string; use_llm: boolean }): Promise<RevisionState> =>
  readRevision(await json(`/projects/${enc(id)}/cuesheet/draft`, body))
export const editCuesheet = async (id: string, baseRevisionId: string | null, ops: CueSheetOp[]): Promise<RevisionState> =>
  readRevision(await json(`/projects/${enc(id)}/cuesheet`, { base_revision_id: baseRevisionId, ops }, 'PUT'))
export const undo = async (id: string): Promise<RevisionState> => readRevision(await json(`/projects/${enc(id)}/undo`, {}))
export const redo = async (id: string): Promise<RevisionState> => readRevision(await json(`/projects/${enc(id)}/redo`, {}))

export const generate = (id: string, body: { cue_ids?: string[]; scope: 'all' | 'cues' | 'stale'; variants: number }): Promise<{ job_ids: Array<number | string> }> =>
  json(`/projects/${enc(id)}/generate`, body)
export const regenerateCue = (id: string, cueId: string, body: { prompt_override?: string; seed?: number; task?: 'text2music' | 'repaint' | 'cover' }): Promise<{ job_id: number | string }> =>
  json(`/projects/${enc(id)}/cues/${enc(cueId)}/regenerate`, body)
export const listTakes = async (id: string): Promise<Take[]> => (await request<{ items: Take[] }>(`/projects/${enc(id)}/takes`)).items
export const selectTake = async (id: string, takeId: string, cueId: string): Promise<RevisionState> =>
  readRevision(await json(`/projects/${enc(id)}/takes/${enc(takeId)}/select`, { cue_id: cueId }))
export const render = (id: string, body: { preview: boolean; quality: string }): Promise<{ job_id: number | string }> => json(`/projects/${enc(id)}/render`, body)
export const getSyncReport = async (id: string): Promise<SyncReport> => (await request<{ report: SyncReport }>(`/projects/${enc(id)}/sync-report`)).report
export const startExport = (id: string, body: ExportRequest, idempotencyKey?: string): Promise<{ job_id: number | string }> =>
  json(`/projects/${enc(id)}/export`, body, 'POST', idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {})
export interface JobInfo { id: string; status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'; stage?: string; progress?: number; error: { code: string; message: string } | null; result: { artifacts?: Array<{ artifact_id: string }> } | null }
export const getJob = async (jobId: string | number): Promise<JobInfo> => (await request<{ job: JobInfo }>(`/jobs/${enc(String(jobId))}`)).job
/** Export state from the job: the artifact ids are in `job.result.artifacts`. */
export async function getExportJob(jobId: string | number): Promise<{ status: JobInfo['status']; artifact_ids: string[]; error?: string }> {
  const j = await getJob(jobId)
  return { status: j.status, artifact_ids: (j.result?.artifacts ?? []).map((a) => a.artifact_id), error: j.error?.message }
}
