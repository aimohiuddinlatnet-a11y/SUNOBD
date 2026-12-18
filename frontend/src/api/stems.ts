import { apiFetch } from './http'
import { withTrackRights } from '../composables/useSourceRights'

export interface StemsStatus {
  status: 'idle' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  error: string | null
  stems: Record<string, string> | null
  /** Set by the backend once a separation is done: measurements, the stems actually made, the model, the disclosure text. */
  qc?: StemsQc | null
  taxonomy?: string[] | null
  model?: string | null
  leakage_note?: string | null
  qualities?: Record<string, { model: string; available: boolean }>
}

export interface StemsQc {
  model?: string
  quality?: string
  sample_rate?: number
  null_test?: { residual_db: number; lag_ms: number }
  leakage?: { vocal_instrumental_correlation: number; vocal_energy_share: number }
  error?: string
}

export type StemQuality = 'quick' | 'advanced' | 'sixstem'

export interface RemainderResult {
  url: string
  qc: { target: string; lag_ms: number; leakage_correlation: number; check_sum_db: number; remainder_rms_db: number; target_rms_db: number }
}

/** An uploaded track needs a source-rights attestation first (asked here, once, when the backend refuses). */
export function startSeparation(trackId: number, force = false, quality: StemQuality = 'quick'): Promise<StemsStatus> {
  return withTrackRights(trackId, 'stems', `#${trackId}`, () => apiFetch<StemsStatus>(`/api/tracks/${trackId}/stems?force=${force}&quality=${quality}`, { method: 'POST' }))
}

/** STU-029: remainder = mix - the chosen stem (aligned), with leakage QC. */
export function makeRemainder(trackId: number, target: string): Promise<RemainderResult> {
  return withTrackRights(trackId, 'stems', `#${trackId}`, () => apiFetch<RemainderResult>(`/api/tracks/${trackId}/stems/remainder?target=${encodeURIComponent(target)}`, { method: 'POST' }))
}

export function cancelSeparation(trackId: number): Promise<StemsStatus> {
  return apiFetch<StemsStatus>(`/api/tracks/${trackId}/stems/cancel`, { method: 'POST' })
}

export function getSeparationStatus(trackId: number): Promise<StemsStatus> {
  return apiFetch<StemsStatus>(`/api/tracks/${trackId}/stems/status`)
}

export async function deleteStems(trackId: number): Promise<void> {
  await apiFetch(`/api/tracks/${trackId}/stems`, { method: 'DELETE' })
}
