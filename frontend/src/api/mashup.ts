// POST /api/mashup (backend: app/api/routes_mashup.py, REM-015). The backend checks the source rights of BOTH tracks;
// when one is an uploaded track with no attestation it answers 403 RIGHTS_REQUIRED naming the track, the person is
// asked once for that track (the same dialog as stems / downloads), the attestation is recorded and the call repeats.
import { apiFetch } from './http'
import { attestTrack, isRightsRequired } from './sourceRights'
import { askSourceRights, RightsDeclinedError } from '../composables/useSourceRights'

export interface MashupSource { track_id: number; stem?: string | null; start_s?: number; end_s?: number | null }
export interface MashupRequest {
  a: MashupSource
  b: MashupSource
  mode: 'layer' | 'crossfade'
  reference: 'a' | 'b'
  crossfade_s: number
  match_tempo: boolean
  match_key: boolean
  title?: string
}
export interface MashupResult {
  id: number
  title: string
  audio_url: string
  provenance: { sources: Array<{ track_id: number; rights_basis: string }>; plan: Record<string, unknown>; method: string; ai_generated: boolean }
}

/** The track the refusal names ("track 7 is an uploaded file ..."), else null. */
export function refusedTrackId(message: string, candidates: number[]): number | null {
  const m = /track (\d+)/i.exec(message)
  const id = m ? Number(m[1]) : NaN
  return candidates.includes(id) ? id : null
}

export async function createMashup(req: MashupRequest, subjects: Record<number, string> = {}): Promise<MashupResult> {
  const ids = [req.a.track_id, req.b.track_id]
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      return await apiFetch<MashupResult>('/api/mashup', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(req) })
    } catch (err) {
      if (!isRightsRequired(err) || attempt === 2) throw err
      const tid = refusedTrackId(err.raw, ids)
      if (tid === null) throw err
      const a = await askSourceRights({ subject: subjects[tid] ?? `#${tid}`, use: 'generic', trackId: tid })
      if (!a) throw new RightsDeclinedError('rights confirmation cancelled')
      await attestTrack(tid, a.holder, (a.rights_basis ?? 'own_recording') as never)
    }
  }
  throw new Error('unreachable')
}
