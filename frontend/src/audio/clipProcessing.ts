/**
 * Audio clip processing that changes the buffer a clip plays (pure PCM, no Web Audio): reverse (STU-005), warp markers
 * (STU-004) and the audio quantize (STU-006) that is built on them. The processed buffer is built once per
 * (source, reversed, tempo, markers) and keyed in the editor's buffer map (timelineTypes.processedKey), so playback,
 * drawing, trims and export all read the same buffer through clipBuffer, exactly like the tempo stretch.
 *
 * Domains: `src` of a marker is in the (reversed, if the clip is) source's seconds; `dst` is in seconds of the processed
 * buffer. The buffer's length is source length x stretch factor, whatever the markers: they move material inside the
 * clip (the first and last points are implicit anchors), so trims, fades and the clip's length stay valid.
 */
import { detectOnsets, stretchPcm } from './wsolaStretch.ts'
import type { WarpMarker } from './timelineTypes.ts'
import { enforceRatios, LEAD_CUT_MAX_SEC } from './warpMarkers.ts'
import { shiftPcm } from './formantShift.ts'

export function reversePcm(channels: Float32Array[]): Float32Array[] {
  return channels.map((c) => {
    const out = new Float32Array(c.length)
    for (let i = 0, n = c.length; i < n; i++) out[i] = c[n - 1 - i]
    return out
  })
}

/** Markers cleaned: finite, inside (0, srcLen) x (0, dstLen), sorted, strictly increasing in both coordinates. */
export function normalizeMarkers(markers: readonly WarpMarker[] | undefined, srcLen: number, dstLen: number, minGap = 0.005): WarpMarker[] {
  const out: WarpMarker[] = []
  const sorted = [...(markers ?? [])].filter((m) => Number.isFinite(m.src) && Number.isFinite(m.dst)).sort((a, b) => a.src - b.src)
  let ps = 0, pd = 0
  for (const m of sorted) {
    // STU-006: the first hit may land on the clip's very start (dst 0): the quiet lead-in before it is cut, not stretched
    const leadCut = out.length === 0 && m.dst >= 0 && m.dst <= minGap && m.src <= LEAD_CUT_MAX_SEC
    if (m.src <= ps + minGap || m.src >= srcLen - minGap || (!leadCut && m.dst <= pd + minGap) || m.dst >= dstLen - minGap) continue
    out.push({ src: m.src, dst: leadCut ? 0 : m.dst })
    ps = m.src; pd = m.dst
  }
  return out
}

/**
 * The source reversed (when `reversed`), then stretched to `dstLen` seconds in total with the warp markers: the
 * material between two markers is time-stretched to fit between their `dst` positions (pitch unchanged). The result has
 * exactly round(dstLen x sampleRate) frames. Segment joins are cross-faded over a few milliseconds so a marker in a
 * sustained note does not click; a marker on an attack keeps the attack (the segment starts on its first sample).
 */
export function processPcm(
  channels: Float32Array[], sampleRate: number, o: { reversed?: boolean; markers?: readonly WarpMarker[]; dstSeconds: number; pitchSemitones?: number; formantSemitones?: number },
): Float32Array[] {
  const timed = processTiming(channels, sampleRate, o)
  // DAW-010 / STU-007: the pitch / formant shift runs last, on the retimed audio: the length stays dstSeconds
  return o.pitchSemitones || o.formantSemitones ? shiftPcm(timed, sampleRate, o.pitchSemitones ?? 0, o.formantSemitones ?? 0) : timed
}

function processTiming(
  channels: Float32Array[], sampleRate: number, o: { reversed?: boolean; markers?: readonly WarpMarker[]; dstSeconds: number },
): Float32Array[] {
  const srcN = channels[0]?.length ?? 0
  const dstN = Math.max(1, Math.round(o.dstSeconds * sampleRate))
  const base = o.reversed ? reversePcm(channels) : channels
  const srcLen = srcN / sampleRate
  // segments stretched past 4x either way are not rendered (warpMarkers.enforceRatios)
  const markers = enforceRatios(normalizeMarkers(o.markers, srcLen, dstN / sampleRate), srcLen, dstN / sampleRate)
  if (!markers.length) {
    return srcN === dstN ? base.map((c) => c.slice()) : stretchPcm(base, sampleRate, srcN / dstN)
  }
  const anchors = [{ src: 0, dst: 0 }, ...markers.map((m) => ({ src: Math.round(m.src * sampleRate), dst: Math.round(m.dst * sampleRate) })), { src: srcN, dst: dstN }]
  const outs = base.map(() => new Float32Array(dstN))
  const XF = Math.max(8, Math.round(sampleRate * 0.003))
  type Piece = { a: typeof anchors[number]; b: typeof anchors[number]; xf: number; last: boolean; p: Float32Array[] }
  const pieces: Piece[] = []
  for (let i = 0; i < anchors.length - 1; i++) {
    const a = anchors[i], b = anchors[i + 1]
    const segDst = b.dst - a.dst
    const segSrc = b.src - a.src
    if (segDst <= 0 || segSrc <= 0) continue
    // a little source beyond the segment end is stretched too, to cross-fade into the next segment
    const last = i === anchors.length - 2
    const xf = last ? 0 : Math.min(XF, Math.floor(segDst / 2))
    const factor = segSrc / segDst
    // the stretch's last frames fall off (they read past the piece's end): stretch more material than the cross-fade
    // needs, at the same factor, and keep only the part up to b.dst + xf
    // (60 ms of source covers the frame length plus the waveform search at any ratio)
    const extSrc = Math.min(srcN - a.src, segSrc + (last ? 0 : Math.round(xf * factor) + Math.round(sampleRate * 0.06)))
    pieces.push({ a, b, xf, last, p: stretchPcm(base.map((c) => c.subarray(a.src, a.src + extSrc)), sampleRate, extSrc / Math.round(extSrc / factor)) })
  }
  for (const { a, b, xf, last, p: piece } of pieces) {
    const i = pieces.findIndex((q) => q.a === a)
    for (let c = 0; c < outs.length; c++) {
      const out = outs[c]
      const p = piece[c]
      for (let k = 0; k < p.length && a.dst + k < dstN && a.dst + k < b.dst + xf + (last ? dstN : 0); k++) {
        const pos = a.dst + k
        // fade this piece's tail out over [b.dst, b.dst + xf) and the next one's head in over the same span
        if (pos >= b.dst) out[pos] += p[k] * (1 - (pos - b.dst + 1) / (xf + 1))
        else out[pos] += p[k] * (i > 0 && k < xf ? (k + 1) / (xf + 1) : 1)
      }
    }
  }
  return outs
}

/** Trim and fade changes that make a clip play its audio reversed (or forwards again): trims mirror in the source. */
export function reversePatch(
  clip: { trimStart: number; trimEnd: number; reversed?: boolean; fadeInDuration?: number; fadeOutDuration?: number; warpMarkers?: WarpMarker[] },
  sourceSeconds: number, stretchedSeconds: number,
): { reversed: boolean; trimStart: number; trimEnd: number; fadeInDuration?: number; fadeOutDuration?: number; warpMarkers?: WarpMarker[] } {
  const patch: ReturnType<typeof reversePatch> = {
    reversed: !clip.reversed,
    trimStart: Math.max(0, sourceSeconds - clip.trimEnd),
    trimEnd: Math.min(sourceSeconds, sourceSeconds - clip.trimStart),
    fadeInDuration: clip.fadeOutDuration,
    fadeOutDuration: clip.fadeInDuration,
  }
  if (clip.warpMarkers?.length) {
    patch.warpMarkers = clip.warpMarkers.map((m) => ({ src: sourceSeconds - m.src, dst: stretchedSeconds - m.dst })).sort((a, b) => a.src - b.src)
  }
  return patch
}

/** A marker at the source second under `atSrc` that keeps its place (dst = src x sf unless one is already there). */
export function addMarker(markers: readonly WarpMarker[] | undefined, atSrc: number, sf: number): WarpMarker[] {
  const list = [...(markers ?? [])]
  if (list.some((m) => Math.abs(m.src - atSrc) < 0.01)) return list
  // where the buffer plays that second now: along the segment between its neighbours
  const sorted = list.sort((a, b) => a.src - b.src)
  let prev: WarpMarker = { src: 0, dst: 0 }
  let next: WarpMarker | null = null
  for (const m of sorted) { if (m.src < atSrc) prev = m; else { next = m; break } }
  const dst = next ? prev.dst + ((atSrc - prev.src) / (next.src - prev.src)) * (next.dst - prev.dst) : prev.dst + (atSrc - prev.src) * sf
  return [...sorted, { src: atSrc, dst }].sort((a, b) => a.src - b.src)
}

/** Moves the marker nearest `atSrc` (within `reach` seconds) by `deltaSec` in the output; null when none is near. */
export function nudgeMarker(markers: readonly WarpMarker[] | undefined, atSrc: number, deltaSec: number, reach = 0.25): WarpMarker[] | null {
  if (!markers?.length) return null
  let best = -1
  let bd = Infinity
  markers.forEach((m, i) => { const d = Math.abs(m.src - atSrc); if (d < bd) { bd = d; best = i } })
  if (best < 0 || bd > reach) return null
  return markers.map((m, i) => (i === best ? { src: m.src, dst: m.dst + deltaSec } : { ...m }))
}

/**
 * Audio quantize (STU-006): one marker per detected onset of the clip's source, moving that onset toward the nearest
 * grid line of the timeline by `strength` (0..1). `gridSec` is the grid step in timeline seconds; the onset's timeline
 * position is clipStart + (src x sf) - trimStart x sf (+ any warp already applied is ignored: quantize replaces markers).
 */
export function quantizeMarkers(o: {
  onsetsSrc: readonly number[]; sf: number; timelineStart: number; trimStart: number; gridSec: number; strength?: number; srcLen: number
}): WarpMarker[] {
  const strength = Math.min(1, Math.max(0, o.strength ?? 1))
  const dstLen = o.srcLen * o.sf
  const raw: WarpMarker[] = []
  for (const src of o.onsetsSrc) {
    if (src <= 0.002) continue
    const pos = o.timelineStart + (src - o.trimStart) * o.sf
    const snapped = Math.round(pos / o.gridSec) * o.gridSec
    // a hit whose grid line is at or before the clip's start lands on the start (dst 0; normalizeMarkers cuts the lead-in)
    const dst = Math.max(0, src * o.sf + (snapped - pos) * strength)
    raw.push({ src, dst })
  }
  return normalizeMarkers(raw, o.srcLen, dstLen)
}

/** Onsets (source seconds) of mono-summed PCM, for quantize. */
export function onsetSeconds(channels: Float32Array[], sampleRate: number, sensitivity = 6): number[] {
  const n = channels[0]?.length ?? 0
  const mono = new Float32Array(n)
  for (let i = 0; i < n; i++) { let s = 0; for (const c of channels) s += c[i]; mono[i] = s / channels.length }
  return detectOnsets(mono, sampleRate, sensitivity).filter((p) => p > 0).map((p) => p / sampleRate)
}
