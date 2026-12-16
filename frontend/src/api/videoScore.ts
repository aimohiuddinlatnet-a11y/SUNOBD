// Cinematic Score Studio client: EVERY HTTP call to /api/video-score lives in this file (WP-10).
// Payload shapes mirror backend/app/video_score/models.py (all times are integer microseconds, `*_us`).
//
// ROUTES (path under BASE).  "doc" = taken from docs/VID_ARCHITECTURE.md section 5; "GUESS" = not in the architecture
// or in models.py, assumed here and to be confirmed against the backend router once it exists.
//   BASE                                         GUESS  the architecture says /api/l23/video, WP-10's brief says /api/video-score
//   GET    /status                               doc    capabilities: model residency, GPU gate, dependency check (field names GUESS)
//   POST   /assets (multipart file+attestation)  doc    -> {asset_id, job_id}
//   GET    /assets/{id}                          doc
//   DELETE /assets/{id}                          doc
//   GET    /assets/{id}/proxy                    doc    video bytes, range requests
//   GET    /assets/{id}/thumbs/{scene_id}        doc    image bytes
//   POST   /assets/{id}/analyze                  doc    {vlm, vlm_frames_per_scene}
//   GET    /assets/{id}/scenes                   doc    {scenes[], visual_curve, dialogue_regions[]}
//   POST   /projects                             doc    {asset_id, name, mode, settings}
//   GET    /projects, GET /projects/{id}         doc    response envelope {project, cuesheet, ...} is a GUESS (tolerant reader below)
//   POST   /projects/{id}/cuesheet/draft         doc    {prompt, use_llm}
//   PUT    /projects/{id}/cuesheet               doc    {base_revision_id, ops[]}; op field names are a GUESS, and
//                                                       cue.add / cue.delete are a GUESS (models.py RevisionOp has no add/delete)
//   POST   /projects/{id}/undo, /redo            doc
//   POST   /projects/{id}/generate               doc    {cue_ids?, scope, variants}
//   POST   /projects/{id}/cues/{cue}/regenerate  doc    {prompt_override?, seed?, task?}
//   GET    /projects/{id}/takes                  GUESS  list of Take for the project (the architecture has no list route)
//   GET    /projects/{id}/takes/{take}/audio     GUESS  take audio bytes for the audition
//   POST   /projects/{id}/takes/{take}/select    doc    {cue_id}
//   POST   /projects/{id}/render                 doc    {preview, quality}
//   GET    /projects/{id}/sync-report            doc
//   GET    /projects/{id}/preview                doc    mix audio, range
//   POST   /projects/{id}/export                 doc    {formats[], stems, video, interchange[]}
//   GET    /exports/{artifact}/download          doc
//   GET    /projects/{id}/exports/{job}          GUESS  export job state -> {status, artifact_ids[]}
// Errors use the envelope {schema_version, error:{code,message,hint}} (docs section 5).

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
}

export interface IntensityCurve {
  id: string
  kind: 'visual' | 'target' | 'music'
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

export interface ProjectState {
  project: ScoreProject
  cuesheet: CueSheet
  revisionId: string | null
  targetCurve: IntensityCurve | null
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

/** The cue sheet operations PUT /projects/{id}/cuesheet takes. Field names are a GUESS (see ROUTES). */
export type CueSheetOp =
  | { op: 'cue.update'; cue_id: string; patch: Partial<Cue> }
  | { op: 'cue.move'; cue_id: string; start_us: number; end_us: number }
  | { op: 'cue.split'; cue_id: string; at_us: number }
  | { op: 'cue.merge'; cue_id: string; with_cue_id: string }
  | { op: 'cue.add'; start_us: number; end_us: number }
  | { op: 'cue.delete'; cue_id: string }
  | { op: 'hit.add'; cue_id: string; target_us: number; kind: HitKind; weight?: number }
  | { op: 'hit.update'; hit_id: string; patch: Partial<HitPoint> }
  | { op: 'hit.remove'; hit_id: string }
  | { op: 'settings.update'; patch: Partial<ProjectSettings> }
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
export const getStatus = (): Promise<Capabilities> => request<Capabilities>('/status')

export function uploadAsset(file: File, attestation: Attestation, idempotencyKey?: string): Promise<{ asset_id: string; job_id?: number | string }> {
  const form = new FormData()
  form.append('file', file)
  form.append('attestation', JSON.stringify(attestation))
  return request('/assets', { method: 'POST', body: form, headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined })
}
export const getAsset = (id: string): Promise<VideoAsset> => request<VideoAsset>(`/assets/${enc(id)}`)
export const deleteAsset = (id: string): Promise<{ deleted: boolean }> => request(`/assets/${enc(id)}`, { method: 'DELETE' })
export const analyzeAsset = (id: string, body: { vlm: boolean; vlm_frames_per_scene: number }): Promise<{ job_ids: Array<number | string> }> =>
  json(`/assets/${enc(id)}/analyze`, body)
export const getScenes = (id: string): Promise<ScenesResponse> => request<ScenesResponse>(`/assets/${enc(id)}/scenes`)

export const listProjects = (): Promise<ScoreProject[]> => request<ScoreProject[]>('/projects')
export const createProject = (body: { asset_id: string; name: string; mode: Mode; settings: Partial<ProjectSettings> }): Promise<ScoreProject> =>
  json('/projects', body)

/** Reads GET /projects/{id}. The envelope is a GUESS: {project, cuesheet, revision_id?, target_curve?} or a flat project with `cuesheet`. */
function readState(raw: any): ProjectState {
  const project: ScoreProject = raw.project ?? raw
  const cuesheet: CueSheet = raw.cuesheet ?? raw.cue_sheet
  if (!cuesheet || !Array.isArray(cuesheet.cues)) throw new VsError('BAD_RESPONSE', 'The backend sent a project without a cue sheet.', 200)
  return {
    project,
    cuesheet: { ...cuesheet, hit_points: cuesheet.hit_points ?? [] },
    revisionId: raw.revision_id ?? raw.current_revision_id ?? project.current_revision_id ?? null,
    targetCurve: raw.target_curve ?? null,
  }
}
export const getProject = async (id: string): Promise<ProjectState> => readState(await request(`/projects/${enc(id)}`))
export const draftCuesheet = async (id: string, body: { prompt: string; use_llm: boolean }): Promise<ProjectState> =>
  readState(await json(`/projects/${enc(id)}/cuesheet/draft`, body))
export const editCuesheet = async (id: string, baseRevisionId: string | null, ops: CueSheetOp[]): Promise<ProjectState> =>
  readState(await json(`/projects/${enc(id)}/cuesheet`, { base_revision_id: baseRevisionId, ops }, 'PUT'))
export const undo = async (id: string): Promise<ProjectState> => readState(await json(`/projects/${enc(id)}/undo`, {}))
export const redo = async (id: string): Promise<ProjectState> => readState(await json(`/projects/${enc(id)}/redo`, {}))

export const generate = (id: string, body: { cue_ids?: string[]; scope: 'all' | 'cues' | 'stale'; variants: number }): Promise<{ job_ids: Array<number | string> }> =>
  json(`/projects/${enc(id)}/generate`, body)
export const regenerateCue = (id: string, cueId: string, body: { prompt_override?: string; seed?: number; task?: 'text2music' | 'repaint' | 'cover' }): Promise<{ job_id: number | string }> =>
  json(`/projects/${enc(id)}/cues/${enc(cueId)}/regenerate`, body)
export const listTakes = (id: string): Promise<Take[]> => request<Take[]>(`/projects/${enc(id)}/takes`)
export const selectTake = async (id: string, takeId: string, cueId: string): Promise<ProjectState> =>
  readState(await json(`/projects/${enc(id)}/takes/${enc(takeId)}/select`, { cue_id: cueId }))
export const render = (id: string, body: { preview: boolean; quality: string }): Promise<{ job_id: number | string }> => json(`/projects/${enc(id)}/render`, body)
export const getSyncReport = (id: string): Promise<SyncReport> => request<SyncReport>(`/projects/${enc(id)}/sync-report`)
export const startExport = (id: string, body: ExportRequest, idempotencyKey?: string): Promise<{ job_id: number | string }> =>
  json(`/projects/${enc(id)}/export`, body, 'POST', idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {})
export const getExportJob = (id: string, jobId: string | number): Promise<{ status: string; artifact_ids?: string[]; error?: string }> =>
  request(`/projects/${enc(id)}/exports/${enc(String(jobId))}`)
