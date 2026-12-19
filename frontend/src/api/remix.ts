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

// ---- REM-008 change the lyrics of one section / REM-005 continuation preview and boundary (backend: routes_remix.py)
export interface LyricSection { index: number; tag: string; lines: string[] }
export interface LyricRepaintPlan {
  track_id: number; section: number; duration_s: number; merged_lyrics: string; sections: LyricSection[]
  interval: { start_s: number; end_s: number; source: 'given' | 'lyric_timing' | 'estimated_from_line_share' }
  change: { old: string[]; new: string[]; changed_lines: number; unchanged: boolean }
  request: Record<string, unknown>; note: string
}
export interface LyricCompareResult {
  outside_bit_identical: boolean; outside_unchanged: boolean; outside_diff_db: number | null; inside_diff_db: number | null
  inside_changed: boolean; interval_only_changed: boolean; inside_waveform_corr: number; lyrics_diff?: string[]
  seam_at_start: SeamResult; seam_at_end: SeamResult; interval_s: [number, number]; note: string
}
export interface SeamResult { available: boolean; click_ratio?: number; spectral_jump_ratio?: number; boundary_s?: number; reason?: string }
export interface BoundaryCandidate { time_s: number; cut_energy_db: number; on_beat: boolean; distance_from_requested_s: number; risk: number }
export interface ContinuePlan {
  track_id: number; duration_s: number; requested_boundary_s: number; boundary_s: number; snapped: boolean
  candidates: BoundaryCandidate[]; request: Record<string, unknown>; original_exact_until_s: number
  context_url: string; preview_url: string; note: string
}

/** Pure parse of a lyric text into sections (the same rule as the backend: a [tag] line opens a section). */
export function lyricSections(lyrics: string): LyricSection[] {
  const out: LyricSection[] = []
  let cur: LyricSection | null = null
  for (const raw of (lyrics || '').split(/\r?\n/)) {
    const s = raw.trim()
    if (/^\[[^\]]*\]$/.test(s)) { cur = { index: out.length, tag: s, lines: [] }; out.push(cur); continue }
    if (!s) continue
    if (!cur) { cur = { index: 0, tag: '', lines: [] }; out.push(cur) }
    cur.lines.push(s)
  }
  return out
}

export const planLyricRepaint = (trackId: number, section: number, newLyrics: string, startS?: number | null, endS?: number | null): Promise<LyricRepaintPlan> =>
  withTrackRights(trackId, 'lyric_repaint', `#${trackId}`, () => post('/api/remix/lyric-repaint/plan', { track_id: trackId, section, new_lyrics: newLyrics, ...(startS != null && endS != null ? { start_s: startS, end_s: endS } : {}) }))
export const compareLyricRepaint = (sourceId: number, outputId: number, startS: number, endS: number): Promise<LyricCompareResult> =>
  withTrackRights(sourceId, 'analysis', `#${sourceId}`, () => post('/api/remix/lyric-repaint/compare', { source_track_id: sourceId, output_track_id: outputId, start_s: startS, end_s: endS }))
export const planContinuation = (trackId: number, boundaryS: number | null, extraS: number, snap: boolean): Promise<ContinuePlan> =>
  withTrackRights(trackId, 'continue', `#${trackId}`, () => post('/api/remix/continue/plan', { track_id: trackId, boundary_s: boundaryS, extra_s: extraS, snap }))
export const measureSeam = (trackId: number, boundaryS: number): Promise<SeamResult> =>
  withTrackRights(trackId, 'analysis', `#${trackId}`, () => post('/api/remix/seam', { track_id: trackId, boundary_s: boundaryS }))
