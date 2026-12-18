import { apiFetch } from './http'
import { withTrackRights } from '../composables/useSourceRights'

export type MidiSource = 'full' | 'vocals' | 'drums' | 'bass' | 'other'

export interface MidiSourceState {
  status: 'idle' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  error: string | null
}

export interface MidiStatus {
  sources: Record<MidiSource, MidiSourceState>
  urls: Partial<Record<MidiSource, string>>
  available: MidiSource[]
  /** Sources made by the quick local transcriber, with the quality note to show beside them. */
  local?: Partial<Record<MidiSource, { engine: string; notes: number; quality_note: string }>>
}

export function getMidiStatus(trackId: number): Promise<MidiStatus> {
  return apiFetch<MidiStatus>(`/api/tracks/${trackId}/midi/status`)
}

export function startTranscription(trackId: number, source: MidiSource, force = false): Promise<MidiStatus> {
  // an uploaded track needs a rights attestation first (asked once, when the backend refuses)
  return withTrackRights(trackId, 'midi', `#${trackId}`, () => apiFetch<MidiStatus>(`/api/tracks/${trackId}/midi/${source}?force=${force}`, { method: 'POST' }))
}

/** STEM-008: quick transcription on this computer (signal processing, rough; works without YuE2). */
export function startLocalTranscription(trackId: number, source: MidiSource): Promise<MidiStatus> {
  return withTrackRights(trackId, 'midi', `#${trackId}`, () => apiFetch<MidiStatus>(`/api/tracks/${trackId}/midi/${source}/local`, { method: 'POST' }))
}

export function cancelTranscription(trackId: number, source: MidiSource): Promise<MidiStatus> {
  return apiFetch<MidiStatus>(`/api/tracks/${trackId}/midi/${source}/cancel`, { method: 'POST' })
}

export async function deleteMidi(trackId: number): Promise<void> {
  await apiFetch(`/api/tracks/${trackId}/midi`, { method: 'DELETE' })
}
