// Remix tools over a library track (backend: app/api/routes_remix.py): remaster presets (DSP), seamless loop export and
// the objective source-vs-output check. Rights are enforced by the backend; a refusal reopens the shared rights dialog.
import { apiFetch } from './http'
import { withTrackRights } from '../composables/useSourceRights'

export type RemasterPreset = 'subtle' | 'normal' | 'high'
interface Loud { lufs: number | null; peak_dbfs: number; balance_db: Record<string, number> }
export interface RemasterResult {
  id: number
  audio_url: string
  ab_original_url: string
  report: { preset: RemasterPreset; kind: string; generative: boolean; label: string; target_lufs: number; before: Loud; after: Loud; delta_lufs: number | null; ab_level_match_error_lu: number | null }
}
export interface LoopResult {
  id: number
  audio_url: string
  report: { crossfade_samples: number; before_wrap_db: number; after_wrap_db: number; loop_seconds: number; wrap_ratio: number; wrap_ratio_before: number; criterion: string }
}
export interface PreservationResult {
  tempo_src_bpm: number; tempo_out_bpm: number; tempo_change_pct: number | null; chroma_corr_framewise: number
  key_profile_similarity: number; rms_envelope_corr: number | null; section_boundary_match: number | null
  boundaries_src_s: number[]; boundaries_out_s: number[]; tolerance_s: number
  onset_alignment?: { available: boolean; aligned_share?: number; median_offset_ms?: number }
  interval?: { outside_diff_db: number | null; outside_bit_identical: boolean; inside_diff_db: number | null }
  note: string
}

const post = <T>(path: string, body: unknown): Promise<T> =>
  apiFetch<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const remaster = (trackId: number, preset: RemasterPreset): Promise<RemasterResult> =>
  withTrackRights(trackId, 'remaster', `#${trackId}`, () => post('/api/remix/remaster', { track_id: trackId, preset }))
export const makeLoop = (trackId: number, startS: number, endS: number | null, crossfadeMs: number): Promise<LoopResult> =>
  withTrackRights(trackId, 'loop', `#${trackId}`, () => post('/api/remix/loop', { track_id: trackId, start_s: startS, end_s: endS, crossfade_ms: crossfadeMs }))
export const comparePreservation = (sourceId: number, outputId: number, startS?: number, endS?: number): Promise<PreservationResult> =>
  withTrackRights(sourceId, 'analysis', `#${sourceId}`, () => post('/api/remix/preservation', { source_track_id: sourceId, output_track_id: outputId, start_s: startS, end_s: endS }))
