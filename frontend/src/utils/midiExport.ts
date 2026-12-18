/**
 * The Editor's notes as a Standard MIDI File and as DAWproject note data (B-D2 / A-D02). The WAV/stems/DAWproject
 * exports carried only rendered audio, so a DAW could not edit a melody. Here every instrument and drum lane with
 * notes becomes a MIDI track (format 1, 480 PPQ, the project tempo, 4/4) and a DAWproject notes track.
 *  - what plays is what the player plays: planClipNotes (loops, trims, tempo stretch, clip window), muted clips and lanes
 *    that are muted or lose to a solo left out;
 *  - instrument lanes take channels 1.. (never 10), drum lanes channel 10 (General MIDI drums, as the kit's pads);
 *  - controllers recorded with a clip (pitch bend, mod wheel, sustain) are written at their time.
 */
import { planClip, planClipNotes } from '../audio/noteClips.ts'
import type { Clip, TimelineLane, TimelineProject } from '../audio/timelineTypes.ts'

const PPQ = 480
const isNoteLane = (l: TimelineLane): boolean => l.kind === 'instrument' || l.kind === 'drums'

export interface ExportNote { key: number; vel: number; startBeat: number; durBeat: number }
export interface ExportController { kind: 'cc' | 'bend'; cc?: number; value: number; beat: number }
export interface NoteTrack { name: string; drums: boolean; channel: number; notes: ExportNote[]; controllers: ExportController[] }

/** Lanes heard in the mix (lane mute, lane solo), as the audio export does. */
function heard(project: TimelineProject, lane: TimelineLane): boolean {
  const solo = project.lanes.some((l) => l.settings.solo)
  return !lane.settings.muted && (!solo || !!lane.settings.solo) && lane.settings.volume !== 0
}

/** Every note lane with at least one audible note, in lane order. */
export function noteTracks(project: TimelineProject): NoteTrack[] {
  const bpm = project.bpm || 120
  const beat = (sec: number): number => (sec * bpm) / 60
  const clipSolo = project.lanes.some((l) => l.clips.some((c) => c.solo))
  const out: NoteTrack[] = []
  let nextChannel = 0
  const used = new Set<number>()
  for (const lane of project.lanes) {
    if (!isNoteLane(lane) || !heard(project, lane)) continue
    const drums = lane.kind === 'drums'
    const clips = (lane.frozen ? lane.frozen.clips.filter((c) => c.type === 'midi') : lane.clips).filter((c: Clip) => c.type === 'midi' && !c.muted && (!clipSolo || c.solo))
    const notes: ExportNote[] = []
    const controllers: ExportController[] = []
    for (const clip of clips) {
      for (const n of planClipNotes(planClip(clip, bpm), 0)) {
        notes.push({ key: Math.max(0, Math.min(127, n.note)), vel: Math.max(1, Math.min(127, n.vel)), startBeat: beat(n.at), durBeat: Math.max(1 / PPQ, beat(n.held)) })
      }
      for (const c of clip.controllers ?? []) controllers.push({ kind: c.kind, cc: c.cc, value: c.value, beat: beat(clip.timelineStart + c.t) })
    }
    if (!notes.length) continue
    // STU-018: an instrument clip recorded from a MIDI keyboard keeps the channel it was played on, when no other lane has it
    const own = !drums ? clips.find((c) => c.notes?.length)?.notes?.[0]?.channel : undefined
    let channel: number
    if (drums) channel = 9
    else if (own != null && own >= 0 && own <= 15 && own !== 9 && !used.has(own)) channel = own
    else {
      while (used.has(nextChannel) || nextChannel === 9) nextChannel++
      channel = Math.min(15, nextChannel++)
    }
    used.add(channel)
    notes.sort((a, b) => a.startBeat - b.startBeat || a.key - b.key)
    out.push({ name: lane.name || (drums ? 'Drums' : 'Instrument'), drums, channel, notes, controllers: controllers.sort((a, b) => a.beat - b.beat) })
  }
  return out
}

function vlq(n: number): number[] {
  let v = Math.max(0, Math.round(n))
  const out = [v & 0x7f]
  while ((v >>= 7) > 0) out.unshift((v & 0x7f) | 0x80)
  return out
}
const u32 = (n: number): number[] => [(n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]
const text = (s: string): number[] => [...new TextEncoder().encode(s)]
const meta = (type: number, body: number[]): number[] => [0xff, type, ...vlq(body.length), ...body]
interface Ev { tick: number; order: number; bytes: number[] }
function chunk(events: Ev[]): number[] {
  const sorted = events.map((e, i) => ({ e, i })).sort((a, b) => a.e.tick - b.e.tick || a.e.order - b.e.order || a.i - b.i)
  const body: number[] = []
  let last = 0
  for (const { e } of sorted) { body.push(...vlq(e.tick - last), ...e.bytes); last = e.tick }
  body.push(...vlq(0), ...meta(0x2f, []))
  return [...text('MTrk'), ...u32(body.length), ...body]
}

/** The project's notes as a Standard MIDI File (format 1), or null when no lane has notes. */
export function projectToMidi(project: TimelineProject, title = 'Remiqora'): Uint8Array | null {
  const tracks = noteTracks(project)
  if (!tracks.length) return null
  const bpm = project.bpm || 120
  const us = Math.round(60_000_000 / bpm)
  const conductor: Ev[] = [
    { tick: 0, order: 0, bytes: meta(0x03, text(title)) },
    { tick: 0, order: 1, bytes: meta(0x51, [(us >> 16) & 0xff, (us >> 8) & 0xff, us & 0xff]) },
    { tick: 0, order: 2, bytes: meta(0x58, [4, 2, 24, 8]) },
  ]
  const chunks = [chunk(conductor)]
  for (const tr of tracks) {
    const ev: Ev[] = [{ tick: 0, order: 0, bytes: meta(0x03, text(tr.name)) }]
    if (!tr.drums) ev.push({ tick: 0, order: 1, bytes: [0xc0 | tr.channel, 0] })
    for (const n of tr.notes) {
      const on = Math.round(n.startBeat * PPQ)
      ev.push({ tick: on, order: 3, bytes: [0x90 | tr.channel, n.key, n.vel] })
      ev.push({ tick: Math.max(on + 1, Math.round((n.startBeat + n.durBeat) * PPQ)), order: 2, bytes: [0x80 | tr.channel, n.key, 0] })
    }
    for (const c of tr.controllers) {
      const tick = Math.round(c.beat * PPQ)
      if (c.kind === 'bend') {
        const v = Math.max(0, Math.min(16383, Math.round(8192 + c.value * (c.value < 0 ? 8192 : 8191))))
        ev.push({ tick, order: 4, bytes: [0xe0 | tr.channel, v & 0x7f, (v >> 7) & 0x7f] })
      } else {
        ev.push({ tick, order: 4, bytes: [0xb0 | tr.channel, (c.cc ?? 0) & 0x7f, Math.max(0, Math.min(127, Math.round(c.value)))] })
      }
    }
    chunks.push(chunk(ev))
  }
  const header = [...text('MThd'), ...u32(6), 0, 1, 0, chunks.length, (PPQ >> 8) & 0xff, PPQ & 0xff]
  return Uint8Array.from([...header, ...chunks.flat()])
}

/** A parsed look at a MIDI file (for tests and checks): format, ppq, tempo and each track's notes in ticks. */
export function readMidi(bytes: Uint8Array): { format: number; ppq: number; tempoBpm: number | null; tracks: { name: string; notes: { tick: number; dur: number; key: number; vel: number; channel: number }[]; bends: number[]; ccs: [number, number][] }[] } {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const tag = (o: number): string => String.fromCharCode(...bytes.subarray(o, o + 4))
  if (tag(0) !== 'MThd') throw new Error('not a MIDI file')
  const format = dv.getUint16(8), count = dv.getUint16(10), ppq = dv.getUint16(12)
  let o = 14
  let tempoBpm: number | null = null
  const tracks: ReturnType<typeof readMidi>['tracks'] = []
  for (let t = 0; t < count; t++) {
    if (tag(o) !== 'MTrk') throw new Error('bad track')
    const len = dv.getUint32(o + 4)
    let p = o + 8
    const end = p + len
    let tick = 0, status = 0
    const tr: ReturnType<typeof readMidi>['tracks'][number] = { name: '', notes: [], bends: [], ccs: [] }
    const open = new Map<string, { tick: number; vel: number }>()
    const rv = (): number => { let v = 0, b: number; do { b = bytes[p++]; v = (v << 7) | (b & 0x7f) } while (b & 0x80); return v }
    while (p < end) {
      tick += rv()
      if (bytes[p] >= 0x80) status = bytes[p++]
      if (status === 0xff) {
        const type = bytes[p++]
        const l = rv()
        if (type === 0x03) tr.name = String.fromCharCode(...bytes.subarray(p, p + l))
        if (type === 0x51) tempoBpm = Math.round((60_000_000 / ((bytes[p] << 16) | (bytes[p + 1] << 8) | bytes[p + 2])) * 1000) / 1000
        p += l
      } else {
        const k = status & 0xf0, ch = status & 0x0f
        const d1 = bytes[p++]
        const d2 = k === 0xc0 || k === 0xd0 ? 0 : bytes[p++]
        if (k === 0x90 && d2 > 0) open.set(`${ch}:${d1}`, { tick, vel: d2 })
        else if (k === 0x80 || k === 0x90) {
          const s = open.get(`${ch}:${d1}`)
          if (s) { tr.notes.push({ tick: s.tick, dur: tick - s.tick, key: d1, vel: s.vel, channel: ch }); open.delete(`${ch}:${d1}`) }
        } else if (k === 0xe0) tr.bends.push((d2 << 7) | d1)
        else if (k === 0xb0) tr.ccs.push([d1, d2])
      }
    }
    tracks.push(tr)
    o = end
  }
  return { format, ppq, tempoBpm, tracks }
}

const xml = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
const f6 = (v: number): string => v.toFixed(6)

/**
 * DAWproject fragments for the notes tracks: `structure` goes in <Structure>, `lanes` inside the arrangement's top
 * <Lanes>. Ids come from `nextId`. Notes are in beats, relative to their clip, which starts at beat 0 and runs to the end.
 * Written to the format's schema (Track contentType="notes", Clip > Notes > Note time/duration/channel/key/vel/rel); it was
 * not opened in a DAW here.
 */
export function dawprojectNotes(tracks: NoteTrack[], nextId: () => string, master: string, colour: (i: number) => string): { structure: string[]; lanes: string[] } {
  const structure: string[] = []
  const lanes: string[] = []
  tracks.forEach((tr, i) => {
    const trackId = nextId(), channelId = nextId(), mute = nextId(), pan = nextId(), vol = nextId()
    const lanesId = nextId(), clipsId = nextId(), notesId = nextId()
    const end = Math.max(...tr.notes.map((n) => n.startBeat + n.durBeat))
    structure.push([
      `    <Track contentType="notes" loaded="true" id="${trackId}" name="${xml(tr.name)} (notes)" color="${colour(i)}">`,
      `      <Channel audioChannels="2" destination="${master}" role="regular" solo="false" id="${channelId}">`,
      `        <Mute value="false" id="${mute}" name="Mute"/>`,
      `        <Pan max="1.000000" min="0.000000" unit="normalized" value="0.500000" id="${pan}" name="Pan"/>`,
      `        <Volume max="2.000000" min="0.000000" unit="linear" value="1.000000" id="${vol}" name="Volume"/>`,
      '      </Channel>',
      '    </Track>',
    ].join('\n'))
    lanes.push([
      `      <Lanes track="${trackId}" id="${lanesId}">`,
      `        <Clips id="${clipsId}">`,
      `          <Clip time="0.0" duration="${f6(end)}" playStart="0.0" name="${xml(tr.name)}">`,
      `            <Notes id="${notesId}">`,
      ...tr.notes.map((n) => `              <Note time="${f6(n.startBeat)}" duration="${f6(n.durBeat)}" channel="${tr.channel}" key="${n.key}" vel="${(n.vel / 127).toFixed(4)}" rel="0.5000"/>`),
      '            </Notes>',
      '          </Clip>',
      '        </Clips>',
      '      </Lanes>',
    ].join('\n'))
  })
  return { structure, lanes }
}
