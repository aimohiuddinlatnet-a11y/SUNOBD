/**
 * Timeline markers (DAW-011): named points on the ruler (a verse, a chorus, a cue) kept in the project
 * (`project.markers`), so they are saved and undone with it. Pure helpers; the ruler and the panel call them.
 */

export interface Marker {
  id: string
  /** Timeline second. */
  t: number
  name: string
  /** A song section (Verse, Chorus...) rather than a plain locator. */
  section?: boolean
}

export const SECTION_NAMES = ['Intro', 'Verse', 'Pre-chorus', 'Chorus', 'Bridge', 'Solo', 'Outro'] as const

export function sortMarkers(markers: readonly Marker[]): Marker[] {
  return [...markers].sort((a, b) => a.t - b.t || a.name.localeCompare(b.name))
}

/** "Marker 3": the first number not used by a name of that shape. */
export function nextMarkerName(markers: readonly Marker[], base = 'Marker'): string {
  const used = new Set(markers.map((m) => m.name))
  for (let n = 1; n < 10000; n++) if (!used.has(`${base} ${n}`)) return `${base} ${n}`
  return base
}

export function addMarker(markers: readonly Marker[], t: number, id: string, name?: string, section = false): Marker[] {
  const at = Math.max(0, Number.isFinite(t) ? t : 0)
  const label = (name ?? '').trim() || nextMarkerName(markers, section ? 'Section' : 'Marker')
  return sortMarkers([...markers, { id, t: at, name: label, ...(section ? { section: true } : {}) }])
}
export function removeMarker(markers: readonly Marker[], id: string): Marker[] {
  return markers.filter((m) => m.id !== id)
}
export function renameMarker(markers: readonly Marker[], id: string, name: string): Marker[] {
  const label = name.trim()
  return label ? markers.map((m) => (m.id === id ? { ...m, name: label.slice(0, 60) } : m)) : [...markers]
}
export function moveMarker(markers: readonly Marker[], id: string, t: number): Marker[] {
  return sortMarkers(markers.map((m) => (m.id === id ? { ...m, t: Math.max(0, t) } : m)))
}

/** The next marker strictly after t (with a little slack so a seek to a marker moves on from it), or null. */
export function nextMarker(markers: readonly Marker[], t: number, eps = 0.01): Marker | null {
  return sortMarkers(markers).find((m) => m.t > t + eps) ?? null
}
export function prevMarker(markers: readonly Marker[], t: number, eps = 0.01): Marker | null {
  const before = sortMarkers(markers).filter((m) => m.t < t - eps)
  return before.length ? before[before.length - 1] : null
}

/** The marker whose section the time is in (the last one at or before t), or null. */
export function markerAt(markers: readonly Marker[], t: number): Marker | null {
  const before = sortMarkers(markers).filter((m) => m.t <= t + 1e-9)
  return before.length ? before[before.length - 1] : null
}

/** Reads stored markers safely. */
export function normalizeMarkers(raw: unknown): Marker[] {
  if (!Array.isArray(raw)) return []
  const out: Marker[] = []
  const ids = new Set<string>()
  for (const r of raw) {
    if (!r || typeof r !== 'object') continue
    const o = r as Record<string, unknown>
    if (typeof o.id !== 'string' || !o.id || ids.has(o.id) || typeof o.t !== 'number' || !Number.isFinite(o.t)) continue
    ids.add(o.id)
    out.push({ id: o.id, t: Math.max(0, o.t), name: typeof o.name === 'string' && o.name.trim() ? o.name.trim().slice(0, 60) : 'Marker', ...(o.section === true ? { section: true } : {}) })
  }
  return sortMarkers(out)
}

/** The list as plain text, one "m:ss.mmm name" per line (what a user pastes into a video editor's notes). */
export function markersToText(markers: readonly Marker[]): string {
  return sortMarkers(markers).map((m) => {
    const min = Math.floor(m.t / 60)
    const sec = m.t - min * 60
    return `${min}:${sec.toFixed(3).padStart(6, '0')} ${m.name}`
  }).join('\n')
}
