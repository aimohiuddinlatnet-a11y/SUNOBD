// Puts the applied style conditioning (POST /api/style/conditioning, built by components/style/StyleProfilePanel.vue)
// into a job: the caption / tempo / key go into the fields the engine reads (only where the form left them empty), and
// the frozen profile revisions are saved with the take (save.params.style_profiles) so it records exactly what it used.
import type { JobBatchEntry } from '../api/jobs'
import type { ModelId } from '../types'

export interface StyleConditioning {
  caption: string
  bpm: number | null
  keyscale: string
  frozen_profiles: { profile_id: string; revision: number; weight: number; name?: string }[]
  warnings: string[]
  reference_audio?: { allowed: boolean; source_sha256: string | null }
}

const join = (a: unknown, b: string): string => [typeof a === 'string' ? a.trim() : '', b].filter(Boolean).join(', ')

export function applyStyleConditioning(engine: ModelId, batch: JobBatchEntry[], c: StyleConditioning | null): JobBatchEntry[] {
  if (!c || !c.frozen_profiles.length) return batch
  return batch.map((e) => {
    const req: Record<string, unknown> = { ...e.request }
    if (engine === 'ace_step') {
      // "from a description" (sample_mode): the engine's language model writes the caption from sample_query
      if (c.caption && req.sample_mode === true) req.sample_query = join(req.sample_query, c.caption)
      else if (c.caption) req.prompt = join(req.prompt, c.caption)
      if (req.bpm == null && c.bpm != null) req.bpm = Math.round(c.bpm)
      if (!req.key_scale && c.keyscale) req.key_scale = c.keyscale
    } else if (engine === 'ace_music') {
      if (c.caption) req.caption = join(req.caption, c.caption)
      if (req.bpm == null && c.bpm != null) req.bpm = Math.round(c.bpm)
      if (!req.keyscale && c.keyscale) req.keyscale = c.keyscale
    } else if (engine === 'stable_audio') {
      if (c.caption) req.prompt = join(req.prompt, c.caption)
    }
    const style_profiles = c.frozen_profiles.map((p) => ({ profile_id: p.profile_id, revision: p.revision, weight: p.weight }))
    return { ...e, request: req, save: { ...e.save, params: { ...e.save.params, style_profiles, style_conditioning_caption: c.caption } } }
  })
}
