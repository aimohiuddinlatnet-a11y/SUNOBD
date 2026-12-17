// Source-rights attestation (backend: app/l23/source_rights.py, docs/L23_RIGHTS_DESIGN.md). A job that takes source
// audio (an uploaded or picked reference, cover / repaint / lego / complete / extract, "continue" a song) must carry
// `request.source_rights`, and an attestation additionally needs the trusted-UI header (api/l23Trust.ts). A track
// made in this app is declared "own_generated" without asking; anything else needs the person to attest.
import { ApiError, apiFetch } from './http'
import { resetTrust, trustHeaders } from './l23Trust'

export interface OwnGeneratedRights { basis: 'own_generated'; track_id: number }
export interface AttestedRights { basis: 'attested'; attested: true; holder: string; rights_basis?: string; track_id?: number; expires_at?: string }
export type SourceRights = OwnGeneratedRights | AttestedRights

/** Why the person may use the audio (the dialog's list); recorded with the holder in the audit log. */
export const RIGHTS_BASES = ['own_recording', 'licensed', 'written_permission', 'cc_license', 'public_domain'] as const
export type RightsBasis = (typeof RIGHTS_BASES)[number]

/** Same rule as the backend's needs_source_rights: source audio, a source task, or a continued track. */
const SOURCE_TASKS = new Set(['cover', 'repaint', 'lego', 'complete', 'extract'])
export function needsSourceRights(request: Record<string, unknown>, hasAudio: boolean): boolean {
  const task = String(request.task_type ?? '').toLowerCase()
  return hasAudio || SOURCE_TASKS.has(task) || (request.continue_from !== undefined && request.continue_from !== null)
}

/** The library track a request builds on, when the form knows it (continue_from, or the picked reference track). */
export function sourceTrackId(request: Record<string, unknown>, params: Record<string, unknown> | undefined): number | null {
  for (const v of [request.continue_from, params?.ref_track_id]) {
    if (typeof v === 'number' && Number.isInteger(v) && v > 0) return v
  }
  return null
}

/** Header that carries the declaration for routes that are not jobs (backend: l23/source_rights.py DECL_HEADER). */
export const DECL_HEADER = 'X-L23-Source-Rights'
export function declarationHeader(d: SourceRights): Record<string, string> {
  return { [DECL_HEADER]: JSON.stringify(d) }
}

/** End of the chosen local day as an ISO-8601 instant ('YYYY-MM-DD' from a date picker); '' / invalid = no expiry. */
export function expiryFromDate(day: string | null | undefined): string | undefined {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec((day ?? '').trim())
  if (!m) return undefined
  const d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), 23, 59, 59)
  return Number.isNaN(d.getTime()) ? undefined : d.toISOString()
}

/** True for the backend's refusal because an attestation lapsed or was revoked (403 CONSENT_REVOKED). */
export function isRightsRevoked(err: unknown): err is ApiError {
  return err instanceof ApiError && err.status === 403 && err.code === 'CONSENT_REVOKED'
}

/** True for the backend's refusal for missing / invalid source rights (403 RIGHTS_REQUIRED). */
export function isRightsRequired(err: unknown): err is ApiError {
  return err instanceof ApiError && err.status === 403 && (err.code === 'RIGHTS_REQUIRED' || (err.code === null && /rights|attest/i.test(err.raw)))
}

/** The holder text sent to the backend: who, and on what basis (the backend stores one holder string). */
export function attestation(holder: string, basis: RightsBasis, trackId?: number | null, expiresAt?: string | null): AttestedRights {
  const h = holder.trim()
  return {
    basis: 'attested', attested: true, holder: `${h} [${basis}]`.slice(0, 200), rights_basis: basis,
    ...(trackId ? { track_id: trackId } : {}), ...(expiresAt ? { expires_at: expiresAt } : {}),
  }
}

/** POST /api/l23/source-rights: records the attestation for an uploaded track (stems and downloads need it). */
export async function attestTrack(trackId: number, holder: string, basis: RightsBasis, expiresAt?: string | null): Promise<void> {
  const send = async () => apiFetch('/api/l23/source-rights', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await trustHeaders()) },
    body: JSON.stringify({ track_id: trackId, holder: holder.endsWith(`[${basis}]`) ? holder : attestation(holder, basis).holder, attested: true, ...(expiresAt ? { expires_at: expiresAt } : {}) }),
  })
  try {
    await send()
  } catch (e) {
    if (e instanceof ApiError && e.status === 403) { resetTrust(); await send() } else throw e
  }
}

export interface RightsState { track_id: number; state: 'none' | 'valid' | 'expired' | 'revoked'; holder?: string | null; expires_at?: string | null; at?: string }

/** GET /api/l23/source-rights/{id}: whether the attestation of an uploaded track is valid, expired or revoked. */
export async function rightsState(trackId: number): Promise<RightsState> {
  const r = await apiFetch<RightsState | { track_id: number; state: RightsState['state'] }>(`/api/l23/source-rights/${trackId}`)
  return r as RightsState
}

export interface RevokeResult { revoked: boolean; jobs_cancelled?: unknown[] | number; voice_jobs_cancelled?: unknown[] | number }

/** POST /api/l23/source-rights/revoke: withdraws the attestation; queued jobs that depend on the track are cancelled. */
export function revokeTrackRights(trackId: number): Promise<RevokeResult> {
  return apiFetch<RevokeResult>('/api/l23/source-rights/revoke', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ track_id: trackId }),
  })
}
