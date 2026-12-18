/**
 * What was measured on a take (params.analysis, written by the backend's take_analysis): the tempo, key and meter heard in
 * the audio against what was asked for. A compact label for the take row and a longer tooltip. Estimates only: the
 * label says "~", and a figure the analysis marks uncertain gets a "?".
 */
export interface MeasuredLabel { text: string; tip: string }

interface Analysis {
  status?: string
  tempo?: { estimated_bpm?: number; requested_bpm?: number | null; octave_folded_bpm?: number; variance_bpm?: number; within_tolerance?: boolean }
  key?: { estimated?: string | null; requested?: string | null; relation?: string; uncertain?: boolean; agrees?: boolean }
  meter?: { estimated?: string | null; requested?: string | null; uncertain?: boolean; agrees?: boolean; confidence?: number; uncertain_reasons?: string[] }
  structure?: { requested_sections?: string[]; detected_sections?: number; expected_sections?: number; status?: string }
}

export function takeMeasured(params: Record<string, unknown> | null | undefined): MeasuredLabel | null {
  const a = params?.analysis as Analysis | undefined
  if (!a || a.status !== 'ok') return null
  const parts: string[] = []
  const tips: string[] = []
  const tp = a.tempo
  if (tp && typeof tp.estimated_bpm === 'number') {
    const bpm = typeof tp.octave_folded_bpm === 'number' ? tp.octave_folded_bpm : tp.estimated_bpm
    const v = typeof tp.variance_bpm === 'number' ? ` (${tp.variance_bpm > 0 ? '+' : ''}${tp.variance_bpm})` : ''
    parts.push(`~${Math.round(bpm)} BPM${v}`)
    tips.push(`Tempo ~${bpm} BPM` + (tp.requested_bpm ? `, requested ${tp.requested_bpm}${tp.within_tolerance === false ? ' (outside tolerance)' : ''}` : ''))
  }
  const k = a.key
  if (k?.estimated) {
    parts.push(`${k.estimated}${k.uncertain ? '?' : ''}`)
    tips.push(`Key ${k.estimated}${k.uncertain ? ' (uncertain)' : ''}` + (k.requested ? `, requested ${k.requested}${k.relation ? ` [${k.relation}]` : ''}` : ''))
  }
  const m = a.meter
  if (m?.estimated) {
    parts.push(`${m.estimated}${m.uncertain ? '?' : ''}`)
    const why = m.uncertain && m.uncertain_reasons?.length ? `: ${m.uncertain_reasons.join('; ')}` : ''
    const conf = typeof m.confidence === 'number' ? ` [confidence ${m.confidence}]` : ''
    tips.push(`Meter ${m.estimated}${m.uncertain ? ' (uncertain' + why + ')' : ''}${conf}` + (m.requested ? `, requested ${m.requested}${m.agrees === false ? ' (does not match)' : ''}` : ''))
  }
  const s = a.structure
  if (s && s.requested_sections?.length) {
    tips.push(`Sections: ${s.detected_sections} found, ${s.expected_sections} expected (${s.status})`)
  }
  if (!parts.length) return null
  return { text: parts.join(' · '), tip: `${tips.join('. ')}. Measured from the audio; estimates only.` }
}
