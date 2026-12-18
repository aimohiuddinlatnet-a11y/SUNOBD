// Voice Lab API client: /api/l23/voice/*, /api/l23/consents, /api/l23/voice-profiles. Every error is an L23 error
// ({error:{code,message,hint}}); the code is kept so the view can show a translated, honest reason.
import { resetTrust, trustHeaders } from './l23Trust'

export class VoiceApiError extends Error {
  code: string
  status: number
  hint: string
  constructor(code: string, message: string, status: number, hint = '') {
    super(message)
    this.name = 'VoiceApiError'
    this.code = code
    this.status = status
    this.hint = hint
  }
}

export type ConsentKind = 'self' | 'collaborator' | 'licensed_dataset'
export type Purpose = 'render' | 'preview' | 'training' | 'export'
export interface Consent {
  id: string
  subject_name: string
  kind: ConsentKind
  status: 'pending' | 'approved' | 'rejected' | 'revoked' | string
  allowed_purposes: string[]
  allowed_projects: string[]
  commercial: boolean
  expires_at: string | null
  document_ref: string | null
  reviewed_by?: string | null
  revoked_at?: string | null
}
export interface ConsentIn {
  subject_name: string
  kind: ConsentKind
  allowed_purposes: string[]
  allowed_projects: string[]
  commercial: boolean
  expires_at: string | null
  document_ref: string | null
}
export interface ProfileSummary {
  id: string
  name: string
  owner: string
  consent_id: string
  status: string
  enrollment: string
  consent_revision: number
  pitch_shift: number
  range_low_midi: number | null
  range_high_midi: number | null
  created_at: string
  deleted_at: string | null
}
export interface Challenge { id: string; language: string; issued_at: string; expires_at: string; status: string; verified_by: string | null; verified_at: string | null }
export interface Asset { id: string; role: string; source: string; take_id: string; sha256: string; sample_rate: number; channels: number; duration_s: number; status: string; created_at: string }
export interface Quality { sample_rate: number; channels: number; bits: number; duration_s: number; peak_dbfs: number | null; rms_dbfs: number | null; clip_fraction: number; silence_fraction: number; warnings: string[] }
export interface VoiceOutput { id: string; job_id: string; status: string; sha256: string; consent_revision: number; created_at: string; exported_at: string | null }
export interface ProfileDetail extends ProfileSummary {
  consent: (Pick<Consent, 'id' | 'kind' | 'status' | 'expires_at' | 'allowed_purposes' | 'allowed_projects' | 'commercial'> & { revoked_at: string | null }) | null
  challenges: Challenge[]
  assets: Array<Asset>
  models: Array<{ id: string; runtime: string; status: string }>
  jobs: Array<{ id: string; kind: string; status: string; error_code: string | null }>
  outputs: VoiceOutput[]
}
export interface RuntimeInfo { runtime: string; licence?: string; gpl?: boolean; repo?: string; pinned_sha?: string; tasks?: string[]; available: boolean; missing: string[]; state?: string; state_label?: string }
export interface IssuedChallenge { id: string; profile_id: string; phrase: string; language: string; expires_at: string }

async function call<T>(url: string, init: RequestInit = {}, trusted = false, retried = false): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string> | undefined) }
  if (trusted) {
    try { Object.assign(headers, await trustHeaders()) }
    catch { throw new VoiceApiError('RIGHTS_REQUIRED', 'The trusted UI session could not be established.', 403, 'Open the Voice Lab from the app window.') }
  }
  let resp: Response
  try {
    resp = await fetch(url, { ...init, headers })
  } catch {
    throw new VoiceApiError('UNREACHABLE', 'The backend did not answer.', 0)
  }
  const text = await resp.text()
  let data: any = undefined
  try { data = text ? JSON.parse(text) : undefined } catch { /* not JSON */ }
  if (!resp.ok) {
    const e = data?.error
    if (trusted && !retried && resp.status === 403) { resetTrust(); return call<T>(url, init, trusted, true) } // the backend may have restarted: one fresh secret
    if (e && typeof e === 'object') throw new VoiceApiError(String(e.code ?? 'ERROR'), String(e.message ?? ''), resp.status, String(e.hint ?? ''))
    const detail = typeof data?.detail === 'string' ? data.detail : JSON.stringify(data?.detail ?? resp.statusText)
    throw new VoiceApiError('HTTP_' + resp.status, detail, resp.status)
  }
  return data as T
}
const json = (body: unknown, method = 'POST'): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
const V = '/api/l23/voice'

export const voiceApi = {
  runtimes: () => call<{ items: RuntimeInfo[]; task_runtime: Record<string, string> }>(`${V}/runtimes`),
  listProfiles: () => call<{ items: ProfileSummary[] }>('/api/l23/voice-profiles'),
  profile: (id: string) => call<{ profile: ProfileDetail }>(`${V}/profiles/${id}`).then((r) => r.profile),
  createConsent: (b: ConsentIn) => call<{ consent: Consent }>('/api/l23/consents', json(b)).then((r) => r.consent),
  reviewConsent: (id: string, decision: 'approve' | 'reject', reviewer: string, document_ref: string | null) =>
    call<{ consent: Consent }>(`/api/l23/consents/${id}/review`, json({ decision, reviewer, document_ref }), true).then((r) => r.consent),
  revokeConsent: (id: string) => call<{ consent_id: string; jobs_cancelled: unknown }>(`/api/l23/consents/${id}/revoke`, { method: 'POST' }),
  enroll: (name: string, owner: string, consent_id: string) => call<{ profile: ProfileDetail }>(`${V}/profiles`, json({ name, owner, consent_id })).then((r) => r.profile),
  issueChallenge: (id: string, language: 'en' | 'bn') => call<{ challenge: IssuedChallenge }>(`${V}/profiles/${id}/challenge`, json({ language })).then((r) => r.challenge),
  addAsset: (id: string, wav: Blob, o: { role: string; source: 'mic' | 'upload'; challenge_id?: string; trim_start_s?: number; trim_end_s?: number | null }) => {
    const f = new FormData()
    f.append('file', wav, 'take.wav')
    f.append('role', o.role)
    f.append('source', o.source)
    if (o.challenge_id) f.append('challenge_id', o.challenge_id)
    if (o.trim_start_s) f.append('trim_start_s', String(o.trim_start_s))
    if (o.trim_end_s != null) f.append('trim_end_s', String(o.trim_end_s))
    return call<{ asset: { id: string; provenance: { quality?: Quality } } }>(`${V}/profiles/${id}/assets`, { method: 'POST', body: f }).then((r) => r.asset)
  },
  assetAudioUrl: async (id: string, assetId: string): Promise<string> => {
    const resp = await fetch(`${V}/profiles/${id}/assets/${assetId}/audio`, { headers: await trustHeaders().catch(() => ({})) })
    if (!resp.ok) throw new VoiceApiError('PREVIEW_FAILED', `HTTP ${resp.status}`, resp.status)
    return URL.createObjectURL(await resp.blob())
  },
  reviewChallenge: (cid: string, decision: 'verify' | 'reject', reviewer: string) =>
    call<{ challenge: Challenge }>(`${V}/challenges/${cid}/review`, json({ decision, reviewer }), true).then((r) => r.challenge),
  activate: (id: string, reviewer: string) => call<{ profile: ProfileDetail }>(`${V}/profiles/${id}/activate`, json({ reviewer }), true).then((r) => r.profile),
  settings: (id: string, s: { pitch_shift?: number; range_low_midi?: number | null; range_high_midi?: number | null }) =>
    call<{ profile: ProfileDetail }>(`${V}/profiles/${id}/settings`, json(s, 'PATCH')).then((r) => r.profile),
  remove: (id: string) => call<Record<string, unknown>>(`${V}/profiles/${id}`, { method: 'DELETE' }, true),
  exportCheck: (trackId: number, projectId: string | null, commercial: boolean) => {
    const q = new URLSearchParams({ track_id: String(trackId), commercial: String(commercial) })
    if (projectId) q.set('project_id', projectId)
    return call<{ ok: boolean; track_id: number; voice: boolean; provenance: Record<string, unknown> | null }>(`${V}/export-check?${q}`)
  },
  provenance: (outputId: string) => call<{ provenance: Record<string, unknown> }>(`${V}/outputs/${outputId}/provenance`).then((r) => r.provenance),
  exportOutput: (outputId: string, projectId: string | null, commercial: boolean) =>
    call<{ provenance: Record<string, unknown> }>(`${V}/outputs/${outputId}/export`, json({ project_id: projectId, commercial }), true).then((r) => r.provenance),
}
