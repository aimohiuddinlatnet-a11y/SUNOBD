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
//   GET    /scoring-config                         -> {config, config_hash, pending_owner_approval[]}
//   GET    /projects/{id}/preview                  mix audio, range
//   POST   /projects/{id}/export                   {formats[], stems, video, interchange[], accept_unresolved?, author?} -> {job_id}; 409 ARRANGEMENT_CONFLICT
//   POST   /projects/{id}/arrangement/plan         -> {preflight}  (CPU only, no job, no GPU)
//   POST   /projects/{id}/arrange                  {generate, accents, ai_accents, repaint, require_feasible, seed?, gpu_budget?} -> {job_id, preflight}
//   GET    /projects/{id}/arrangement              -> {arrangement, export_gate}; 404 INVALID_INPUT when none
//   GET    /projects/{id}/arrangement/accents/audio accent stem WAV (labelled layer), 404 when none
//   POST   /projects/{id}/hits/{hit}/correct       {strategy} -> {job_id}
//   GET    /exports/{artifact}/download
//   GET    /jobs/{job}                             -> {job: {status, result, error}}
// ROUTE_TABLE_END
// Arrangement (WP-19/21, contract docs/VID_ARRANGEMENT_API.md) is in the table above; the export body gains accept_unresolved
// (true | hit ids) and author, and a blocked gate answers 409 ARRANGEMENT_CONFLICT with top-level unresolved_mandatory[].
// "revision answer" = {revision_id, cuesheet, seq, can_undo, can_redo, target_curve}. The project settings and the
// mode change are not cue-sheet fields of that answer: settings.update is an op; the mode is PATCH /projects/{id}.
// Errors use the envelope {schema_version, error:{code,message,hint}}.

export const BASE = '/api/video-score'

export type Mode = 'emotional' | 'scene_sync' | 'precision'
export type CueRole = 'intro' | 'build' | 'hit' | 'climax' | 'release' | 'outro' | 'ambient'
export type GenStatus = 'none' | 'queued' | 'done' | 'stale' | 'failed'
export type HitKind = 'cut' | 'accent' | 'impact' | 'climax' | 'ending'
export type SnapMode = 'beat' | 'onset' | 'downbeat' | 'free'
export type HitClass = 'mandatory' | 'preferred' | 'optional'
export type HitOrigin = 'scene' | 'user' | 'vlm' | 'system'
export type HitRecipe = 'cut_hit' | 'cut_change' | 'dissolve_swell' | 'fade_out_in' | 'hold'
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
  /** WP-16 fields; an older backend omits them (the UI then shows the class as "not reported", never a guess). */
  hit_class?: HitClass
  origin?: HitOrigin
  accent_ok?: boolean
  recipe?: HitRecipe | null
  class_source?: 'default' | 'user'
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
  /** Precision only, opt-in: allow up to 8 % stretch (default off = 6 %). Shown in the UI and recorded in export metadata. */
  precision_extended_stretch?: boolean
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

/** One hit of GET /sync-report (backend sync/metrics.py HitResult + target_us / achieved_us). error_ms is the signed
 *  MEASURED offset from the target to the nearest onset of the rendered buffer; null = nothing measurable. */
export interface SyncHit {
  hit_id: string
  underlying_reason?: string
  kind?: string
  target_us: number
  target_ms?: number
  actual_ms?: number | null
  achieved_us: number | null
  error_ms: number | null
  status?: string
  reason_code?: string
  detail?: string
  tolerance_ms?: number | null
  method?: string
  alternatives?: Array<{ id: string; code?: string; label?: string }>
  /** Arrangement report extras (absent in the legacy sync report). */
  error_frames?: number | null
  within_tolerance?: boolean | null
  event_confidence?: number | null
  step?: { status?: string; method?: string | null; measured_us?: number | null } | null
  attempts?: ArrangeAttempt[]
  config_hash?: string
  hit_class?: HitClass
  /** WP-24: the conservative mix criterion on the final render (arrangement report only). */
  mix_confirmation?: MixConfirmation | null
  nearest_event_ms?: number | null
  wp13_within_tolerance?: boolean | null
}
export interface SyncReport {
  hits?: SyncHit[]
  mode?: string
  /** "final" = measured on the export render; "preview" = the 24 kHz preview, NOT the export. Absent = not stated. */
  render?: string
  sample_rate?: number
  fps?: string
  policy?: { config_hash?: string; [k: string]: unknown }
  reasons?: Record<string, number>
  /** Where the numbers came from: the arrangement report (final render) or the legacy GET /sync-report. */
  source?: 'arrangement' | 'sync-report'
  arrangement_id?: string
  /** true when the arrangement was measured on an older cue sheet revision than the current one. */
  stale?: boolean
  [k: string]: unknown
}

export interface ModePolicyView { stretch_limit: number; slew_limit: number; max_bar_edits: number; min_hit_confidence: number; stretch_limit_status: string }
export interface ScoringConfigView {
  config: { modes: Record<string, ModePolicyView>; slew_definition?: string; stretch_definition?: string; [k: string]: unknown }
  config_hash: string
  pending_owner_approval: string[]
}

export type ExportFormat = 'wav' | 'mp3' | 'flac'
export type Interchange = 'csv' | 'json' | 'edl' | 'fcpxml' | 'otio'
export interface ExportRequest {
  formats: ExportFormat[]
  stems: boolean
  video: { mode: 'copy_video_replace_audio' | 'reencode'; mix: 'music_only' | 'dialogue_plus_music' } | null
  interchange: Interchange[]
  /** Hit ids of unresolved MANDATORY hits the user explicitly accepts (audited by the backend): the list must contain EVERY
   *  unresolved mandatory hit id. Absent = accept none. */
  accept_unresolved?: string[]
  /** Optional name recorded in the audit row of the acceptance. */
  author?: string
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
  | { op: 'hit.update'; hit_id: string; fields: Partial<HitPoint> }   // hit_class changes only by an explicit user action
  | { op: 'hit.remove'; hit_id: string }
  | { op: 'settings.update'; fields: Partial<ProjectSettings> }
  | { op: 'curve.update'; kind: 'target'; sample_hz: number; values: number[] }

/** A failure the UI can word honestly. `code` is the backend's, or UNAVAILABLE / NETWORK for no usable answer. */
export class VsError extends Error {
  code: string
  status: number
  hint: string
  /** The envelope's error.details (or the whole error object) when the backend sent structured detail. */
  details: unknown = null
  /** The whole JSON body of the failed response (the 409 conflict carries top-level fields such as unresolved_mandatory). */
  body: unknown = null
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
  let details: unknown = null
  let body: unknown = null
  try {
    const data = await resp.clone().json()
    body = data
    if (data && typeof data.error === 'object' && data.error) {
      code = String(data.error.code ?? code)
      message = String(data.error.message ?? message)
      hint = String(data.error.hint ?? '')
      details = data.error.details ?? data.error
    } else if (typeof data?.detail === 'string') {
      message = data.detail
    }
  } catch { /* not JSON */ }
  // A missing router (404 with no envelope) or a down proxy (502/503/504) is "backend unavailable", not a user error.
  if (code === 'HTTP_ERROR' && [404, 502, 503, 504].includes(resp.status)) code = 'UNAVAILABLE'
  const err = new VsError(code, message, resp.status, hint)
  err.details = details
  err.body = body
  return err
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
/** The rendered preview mix as bytes (the panel decodes it for the waveform and plays it through Web Audio). */
export async function previewBytes(projectId: string): Promise<ArrayBuffer> {
  const res = await fetch(previewUrl(projectId))
  if (!res.ok) throw new VsError('PREVIEW_UNAVAILABLE', `preview ${res.status}`, res.status)
  return res.arrayBuffer()
}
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

export async function uploadAsset(file: File, attestation: Attestation, idempotencyKey?: string): Promise<{ asset_id: string; job_id?: number | string }> {
  const form = new FormData()
  // The backend checks the rights attestation BEFORE it stores any bytes: the attestation field must come first.
  form.append('attestation', JSON.stringify(attestation))
  form.append('file', file)
  // an attestation is made by the person at the trusted UI session (WP09)
  const { trustHeaders } = await import('./l23Trust') // lazy: the node unit tests load this module without a bundler
  return request('/assets', { method: 'POST', body: form, headers: { ...(await trustHeaders()), ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}) } })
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
export interface JobInfo { id: string; status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'; stage?: string; progress?: number; error: { code: string; message: string } | null; result: { artifacts?: Array<{ artifact_id: string }>; arrangement_id?: string; gpu?: GpuUse; export_gate?: { blocked?: boolean } } | null }
export const getJob = async (jobId: string | number): Promise<JobInfo> => (await request<{ job: JobInfo }>(`/jobs/${enc(String(jobId))}`)).job
/** Export state from the job: the artifact ids are in `job.result.artifacts`. */
export async function getExportJob(jobId: string | number): Promise<{ status: JobInfo['status']; artifact_ids: string[]; error?: string }> {
  const j = await getJob(jobId)
  return { status: j.status, artifact_ids: (j.result?.artifacts ?? []).map((a) => a.artifact_id), error: j.error?.message }
}

export const getScoringConfig = (): Promise<ScoringConfigView> => request<ScoringConfigView>('/scoring-config')

// ---- arrangement (docs/VID_ARRANGEMENT_API.md) ----
export type CorrectStrategy = 'auto' | 'warp' | 'bar_edit' | 'repaint' | 'accent'
export type LadderStep = 'NATIVE' | 'WARP' | 'BAR_EDIT' | 'ACCENT_SYNTH' | 'ACCENT_AI' | 'REPAINT'
/** One accent trial of an ACCENT_* attempt (docs section 3, detail.trials). */
export interface AccentTrial { level_db?: number; gain_db?: number; peak_dbfs?: number; step_db?: number | null; flux_z?: number | null; confirmed?: boolean; reason?: string | null; capped_by?: string | null; verify?: string | null }
/** Attempt detail: a string in the legacy report, an object in the WP-24 report (accent trials, bar-edit facts, seams). */
export interface AttemptDetail { accent_kind?: string; audible_kind?: string; provenance?: string; level_db?: number; trials?: AccentTrial[]; [k: string]: unknown }
export interface ArrangeAttempt { step: string; result: 'honoured' | 'rejected' | 'failed' | 'placed_not_verified' | string; reason?: string | null; detail?: string | AttemptDetail | null }
/** WP-24 mix criterion facts on the final render. */
export interface MixConfirmation {
  confirmed: boolean; reason?: string | null; onset_us?: number | null; error_ms?: number | null; step_db?: number | null
  steps_db?: Record<string, number> | null; flux_z?: number | null; post_dbfs?: number | null; agree_ms?: number | null; criterion?: string
}
/** One alternative as the report lists it: a preflight conflict's alternatives, or an arranger suggestion. */
export interface ReportAlternative {
  source?: 'preflight' | 'arranger'; conflict_id?: string; code?: string; kind?: string; description?: string; strategies?: string[]; to?: string
  alternatives?: Array<{ id?: string; kind?: string; description?: string }>
}
export interface HitOutcome {
  hit_id: string; cue_id?: string; hit_class?: HitClass; kind?: string; target_us: number
  tolerance_ms?: number; min_confidence?: number
  status: 'HONOURED' | 'PLACED_NOT_VERIFIED' | 'UNRESOLVED' | 'EXCLUDED_BY_MODE' | 'USER_ACCEPTED_UNRESOLVED' | string
  method?: LadderStep | null
  mix_confirmation?: MixConfirmation | null; wp13_within_tolerance?: boolean | null; detail?: string | null; accent_ok?: boolean
  measured_us?: number | null; error_ms?: number | null; error_frames?: number | null; within_tolerance?: boolean | null; event_confidence?: number | null
  reason_code?: string | null; nearest_event_ms?: number | null
  step?: { status?: string; method?: string | null; measured_us?: number | null } | null
  attempts?: ArrangeAttempt[]; alternatives?: ReportAlternative[]; config_hash?: string
  /** WP-26: the ladder's typed reason when reason_code is CLUSTER_TREATMENT_REQUIRED; the frozen class source. */
  underlying_reason?: string | null; class_source?: string | null
  cluster?: { cluster_id?: string; treatment?: string; rule?: string; source?: string; role?: string; chosen_before_generation?: boolean } | null
}
export interface ArrangeAggregates {
  mandatory_total?: number; mandatory_honoured?: number; mandatory_coverage_pct?: number | null; mandatory_unresolved?: string[]
  eligible_total?: number; eligible_honoured?: number; eligible_coverage_pct?: number | null
  optional_total?: number; optional_honoured?: number; excluded_by_mode?: number
  median_abs_error_ms?: number | null; p95_abs_error_ms?: number | null; max_mandatory_abs_error_ms?: number | null
  methods?: Record<string, number>; hit_numbers_informational_only?: boolean
  /** Hit ids placed but not confirmed in the mix: NOT honoured, never part of any coverage. */
  placed_not_verified?: string[]; honoured_rule?: string
  /** WP-26 separate metrics. Never combined into one score. A null disagreement count means "not measured", never 0. */
  mandatory_coverage?: Frac; eligible_coverage?: Frac
  median_abs_error_verified_ms?: number | null; max_mandatory_abs_error_verified_ms?: number | null
  missing_event_count?: number; missing_event_ids?: string[]; missing_mandatory_count?: number
  backend_verifier_disagreements?: number | null; backend_verifier_disagreement_ids?: string[] | null
  verifier_finds_event_backend_not_honoured?: string[] | null
  acceptance?: Record<string, boolean | null>
}
export interface Frac { honoured: number; total: number; fraction: number | null }
/** One owner option of a dense-cut cluster (report.clusters[].options[]). */
export interface ClusterOption {
  id: 'A' | 'B' | 'C' | 'D' | 'DEFAULT' | 'MEASURED'; kind?: string; params?: { cluster_treatments?: Record<string, string> } | null
  expected_mandatory_accent_points?: number; gpu_calls?: number | string; owner_decision?: boolean; owner_only?: boolean
  mandatory?: number; mandatory_honoured?: number; members?: number; members_honoured?: number; honoured_ids?: string[]
  description?: string; musical_cost?: string; coverage_effect?: string
}
export interface ClusterMember { hit_id: string; hit_class?: string; role?: string; status?: string; method?: string | null; reason_code?: string | null; underlying_reason?: string | null; error_ms?: number | null; target_us?: number }
export interface ClusterReport {
  cluster_id: string; treatment: 'CONTINUOUS_PHRASE' | 'INDIVIDUAL_ACCENTS' | string; rule?: string; source?: string
  owner_decision_required?: boolean; owner_request?: string | null; chosen_before_generation?: boolean
  anchor?: string | null; resolution?: string | null; gesture?: Record<string, unknown> | null
  cluster: { cue_id?: string; hit_ids: string[]; targets_us: number[]; gaps_ms: number[]; span_ms: number; min_gap_ms: number; bpm?: number; sixteenth_ms: number; min_spacing_ms?: number; capacity: number; n_mandatory: number; n_preferred: number; sub_metric?: boolean }
  members: ClusterMember[]; mandatory_unresolved: string[]; options: ClusterOption[]
}
export interface ClassFreeze {
  taken?: string; sha256: string; counts?: Record<string, number>
  post_check?: { ok?: boolean; mismatches?: unknown[]; sha256_pre?: string; sha256_post?: string; rows?: number; frozen?: number; frozen_hits_without_report_row?: string[] }
}
export interface ClusterPolicy { owner_treatments?: Record<string, string>; ignored_owner_treatments?: unknown[]; treatment_plan_sha256?: string }
/** Chance level of the render: fraction of random positions with a confident WP-13 event (and, in confirm, the WP-24 criterion) within the tolerance. */
export interface ChanceLevel {
  positions?: number; tolerance_ms?: number; min_confidence?: number; p_event_within_tolerance?: number
  confirm?: { criterion?: string; p_confirmed_within_tolerance?: number; positions?: number; tolerance_ms?: number }
  fraction?: number
}
/** Measured tempo grid of one cue (docs 7.4): why a bar edit was or was not possible. */
export interface GridFacts {
  editable?: boolean; refusal?: string | null; bpm_measured?: number; gen_bpm?: number; tempo_ratio?: number; drift_pct?: number
  octave_folded_drift_pct?: number; tempo_match_tol_pct?: number; confidence?: number; min_confidence?: number; beats_per_bar?: number
  expected_beats_per_bar?: number; n_beats?: number; n_bars?: number; bar_ms?: number; first_downbeat_ms?: number; flags?: string[]
}
export interface CueReport { cue_id: string; grid_facts?: GridFacts | null; accents?: Array<{ hit_id: string; kind?: string; label?: string; level_db?: number; verified?: boolean }>; placed_not_verified?: string[]; stretch?: { max_dev_pct?: number; max_slew_pct?: number; stretch_limit_pct?: number; slew_limit_pct?: number; violations?: number } }
export interface GpuUse {
  calls?: number; wall_s?: number; budget?: { max_calls?: number; max_wall_s?: number }; refused_calls?: number
  exceeded?: boolean; code?: string | null
}
export interface Conflict {
  id: string; code: string; hit_ids: string[]; detail?: string; anchor_hit_id?: string | null
  alternatives?: Array<{ id: string; kind: string; description: string; auto_applied?: boolean }>
}
export interface Preflight {
  ok_for_gpu: boolean
  cues?: Array<{ cue_id: string; ok_for_gpu?: boolean; gen_bpm?: number; meter?: string | number; feasible?: boolean; summary?: string; blocking_conflicts?: string[] }>
  blocking_conflicts: Conflict[]
  conflicts: Conflict[]
}
export interface ArrangementReport {
  schema_version?: number; measured_on?: string; sample_rate?: number; fps?: number; frame_ms?: number; config_hash?: string
  ladder?: string[]
  options?: { accents?: boolean; repaint?: boolean; ai_accents?: boolean; repaint_verified_by_probe?: boolean; generate?: string; requested?: { accents?: boolean; repaint?: boolean; ai_accents?: boolean }; repaint_probe?: { model?: string; repaint_ok?: boolean; gpu_budgeted?: boolean; acceptance?: string } }
  cues?: CueReport[]
  correction?: { hit_id: string; strategy: string } | null
  hits: HitOutcome[]
  aggregates?: ArrangeAggregates
  clusters?: ClusterReport[]; cluster_policy?: ClusterPolicy; class_freeze?: ClassFreeze
  chance_level?: ChanceLevel | null
  conflicts?: Conflict[]
  preflight?: Preflight | null
  gpu?: GpuUse
  accent_layer?: boolean; accent_label?: string
  labels?: { fixture?: boolean; ai_output_takes?: boolean; adapter?: string }
  continuity?: { listening_approval?: string; note?: string }
  missing_takes?: string[]
  export_gate?: { blocked?: boolean; unresolved_mandatory?: Array<string | { hit_id: string }> }
}
export interface Arrangement {
  arrangement_id: string; project_id: string; revision_id: string; current: boolean; stale: boolean
  kind: 'arrange' | 'correct'; status: 'done' | 'verifying' | 'failed' | string; mode: Mode; config_hash: string
  created_at?: string; parent_id: string | null; job_id?: string; report: ArrangementReport
}
/** One unresolved mandatory hit of the export gate (409 body or GET /arrangement). */
export interface UnresolvedMandatory { hit_id: string; cue_id?: string; target_us?: number; reason_code?: string | null; status?: string; alternatives?: ReportAlternative[] }
export interface ExportGateInfo { blocked: boolean; class_freeze_violation?: unknown[]; applied?: boolean; arrangement_id: string | null; unresolved_mandatory: UnresolvedMandatory[]; mandatory_total?: number; detail?: string }

export interface ArrangeBody {
  generate: 'missing' | 'all' | 'none'
  accents: boolean
  ai_accents: boolean
  repaint: boolean
  require_feasible: boolean
  seed?: number
  /** May only TIGHTEN the per-duration caps of the backend. */
  gpu_budget?: { max_calls?: number; max_wall_s?: number }
  /** WP-26: {cluster_id: treatment}. Only a treatment is chosen here; hit classes are frozen before generation and never changed by it. */
  cluster_treatments?: Record<string, 'CONTINUOUS_PHRASE' | 'INDIVIDUAL_ACCENTS'>
}
export interface CorrectBody { strategy: CorrectStrategy }

/** CPU-only preflight: grid plan and typed conflicts with alternatives. No job, no engine call. */
export const planArrangement = async (id: string): Promise<Preflight> =>
  (await json<{ preflight: Preflight }>(`/projects/${enc(id)}/arrangement/plan`, {})).preflight
export const arrange = (id: string, body: ArrangeBody, idempotencyKey?: string): Promise<{ job_id: number | string; replayed?: boolean; preflight?: Preflight }> =>
  json(`/projects/${enc(id)}/arrange`, body, 'POST', idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {})
/** The latest finished arrangement and the export gate; null when the project has none (404 INVALID_INPUT). */
export async function getArrangement(id: string): Promise<{ arrangement: Arrangement; export_gate: ExportGateInfo } | null> {
  try {
    return await request<{ arrangement: Arrangement; export_gate: ExportGateInfo }>(`/projects/${enc(id)}/arrangement`)
  } catch (e) {
    if (e instanceof VsError && e.status === 404 && e.code !== 'UNAVAILABLE') return null
    throw e
  }
}
export const correctHit = (id: string, hitId: string, body: CorrectBody): Promise<{ job_id: number | string }> =>
  json(`/projects/${enc(id)}/hits/${enc(hitId)}/correct`, body)
export const accentsAudioUrl = (projectId: string): string => `${BASE}/projects/${enc(projectId)}/arrangement/accents/audio`
