/**
 * The `generate_clip` plan operation (DAW-027 / STU-035): an AI audio clip made from a TEXT prompt.
 *
 * The plan card is the same as for every other operation (dry run, hash, Confirm). What differs is the effect: the
 * project does not change at Confirm. Confirm queues ONE job on the backend's generation queue (the same queue and
 * routes as the Generate pages, so the single-heavy-GPU-job rule and the source-rights gates of the backend apply);
 * when that job has saved its take, the take is placed on the lane as a new clip, as its own undo step.
 *
 * Gates, in code:
 *  - the request is text2music with NO source audio (no reference, no continue_from, no cover/repaint task), so no
 *    rights attestation is needed; the operation has no field that could carry a source and `needsSourceRights`
 *    is asserted false for it (tests). A job that did use a source would still be refused by the backend (403
 *    RIGHTS_REQUIRED) because it goes through genQueue.submit.
 *  - nothing is submitted without Confirm; one generation per plan; nothing is faked: no take, no clip.
 */
import type { Clip, TimelineProject } from '../timelineTypes'
import type { JobBatchEntry, ServerJob } from '../../api/jobs'
import type { SavedTrack } from '../../api/tracks'
import { needsSourceRights } from '../../api/sourceRights.ts'
import type { Op } from './assistantOps'

export interface GenerateSpec { laneId: string; clipId: string; start: number; prompt: string; duration: number }

export const generateOps = (ops: readonly Op[]): Op[] => ops.filter((o) => o.op === 'generate_clip')

export function specOf(o: Op): GenerateSpec {
  return { laneId: o.lane_id as string, clipId: o.new_clip_id as string, start: o.timeline_start as number, prompt: o.prompt as string, duration: o.duration as number }
}

/** The engine request: instrumental text-to-music, one take, no seed pinned, nothing that points at other audio. */
export function buildGenerateEntry(spec: GenerateSpec, bpm: number): JobBatchEntry {
  const title = spec.prompt.length > 48 ? spec.prompt.slice(0, 47) + '…' : spec.prompt
  const request: Record<string, unknown> = {
    prompt: spec.prompt, lyrics: '[Instrumental]', task_type: 'text2music', audio_duration: spec.duration,
    batch_size: 1, use_random_seed: true, audio_format: 'wav', ...(bpm >= 30 && bpm <= 300 ? { bpm: Math.round(bpm) } : {}),
  }
  if (needsSourceRights(request, false)) throw new Error('generate_clip must not use source audio')
  return { request, takes: 1, save: { title, lyrics: '[Instrumental]', style: spec.prompt, params: { ...request, from_assistant_plan: true } } }
}

/** The clip a finished take becomes. Returns null (with a reason) when the place is no longer valid: nothing is forced in. */
export function clipForTake(project: TimelineProject, spec: GenerateSpec, track: Pick<SavedTrack, 'audio_url' | 'duration_ms'>): { clip: Clip } | { refused: 'NO_LANE' | 'FROZEN' | 'NOTE_LANE' | 'ID_USED' | 'NO_AUDIO' } {
  const lane = project.lanes.find((l) => l.id === spec.laneId)
  if (!lane) return { refused: 'NO_LANE' }
  if (lane.kind === 'instrument' || lane.kind === 'drums') return { refused: 'NOTE_LANE' }
  if (lane.frozen) return { refused: 'FROZEN' }
  if (project.lanes.some((l) => l.clips.some((c) => c.id === spec.clipId))) return { refused: 'ID_USED' }
  if (!track.audio_url) return { refused: 'NO_AUDIO' }
  const len = track.duration_ms && track.duration_ms > 0 ? track.duration_ms / 1000 : spec.duration
  return {
    clip: {
      id: spec.clipId, type: 'audio', sourceUrl: track.audio_url, sourceLabel: spec.prompt.length > 40 ? spec.prompt.slice(0, 39) + '…' : spec.prompt,
      timelineStart: spec.start, trimStart: 0, trimEnd: len,
    },
  }
}

export type GenState = 'queued' | 'running' | 'placed' | 'failed' | 'cancelled' | 'refused'
export interface Generation {
  planId: string
  spec: GenerateSpec
  jobId: number
  state: GenState
  detail?: string
  /** The project's revision right after the clip was placed: Undo is only taken while nothing has changed since. */
  placedRevision?: string
}

/** The state a generation takes from the server's view of its job. */
export function stateFromJob(j: ServerJob): { state: GenState; track?: SavedTrack; detail?: string } {
  if (j.status === 'queued') return { state: 'queued' }
  if (j.status === 'running') return { state: 'running' }
  if (j.status === 'cancelled') return { state: 'cancelled' }
  if (j.status === 'failed') return { state: 'failed', detail: j.error ?? undefined }
  const track = j.tracks[0]
  return track ? { state: 'placed', track } : { state: 'failed', detail: 'the job finished without a take' }
}
