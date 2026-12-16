/**
 * Drawing helpers shared by the Sampler's piano roll, drum grid and loop lane (canvas, so a few thousand notes stay
 * smooth): a canvas sized to its box at the screen's pixel ratio, the bar ruler and the time grid. The colours come from the theme's CSS
 * tokens (COLORS, refreshed when the theme changes).
 */

import { noteLabel } from '../../audio/score/theory'
import { cssVar } from '../../theme/cssVars'
import { THEME_EVENT } from '../../theme/themeStore'

/** CSS token (theme/tokens.css, dark and light) behind each colour, and the dark fallback for when styles are absent. */
const TOKENS: Record<string, [string, string]> = {
  bg: ['--roll-bg', '#16161e'],
  rowBlack: ['--roll-row-black', '#13131a'],
  rowScale: ['--roll-row-scale', '#1b1b25'],
  rowC: ['--roll-row-c', '#2a2a36'],
  line: ['--roll-line', 'rgba(255,255,255,0.035)'],
  beat: ['--roll-beat', 'rgba(255,255,255,0.07)'],
  bar: ['--roll-bar', 'rgba(255,255,255,0.16)'],
  note: ['--roll-note', '#c2410c'],
  noteHi: ['--roll-note-hi', '#f59e4b'],
  noteEdge: ['--roll-note-edge', 'rgba(255,255,255,0.18)'],
  sel: ['--roll-sel', '#ffe2cf'],
  ghost: ['--roll-ghost', 'rgba(154,154,171,0.16)'],
  playhead: ['--roll-playhead', '#f59e4b'],
  loop: ['--roll-loop', 'rgba(230,107,48,0.16)'],
  loopEdge: ['--roll-loop-edge', 'rgba(247,160,114,0.7)'],
  text: ['--roll-text', '#9a9aab'],
  textHi: ['--roll-text-hi', '#e4e4ec'],
  band: ['--roll-band', 'rgba(247,160,114,0.12)'],
  bandEdge: ['--roll-band-edge', 'rgba(247,160,114,0.6)'],
  endShade: ['--roll-end-shade', 'rgba(0,0,0,0.35)'],
  ruler: ['--roll-ruler', '#1a1a22'],
  keyWhite: ['--roll-key-white', '#d8d8e0'],
  keyBlack: ['--roll-key-black', '#1f1f27'],
  keyLine: ['--roll-key-line', 'rgba(0,0,0,0.18)'],
  keyText: ['--roll-key-text', 'rgba(255,255,255,0.75)'],
  keyTextSel: ['--roll-key-text-sel', '#431407'],
  keyLabel: ['--roll-key-label', '#44444f'],
  keyLit: ['--roll-key-lit', 'rgba(194,65,12,0.55)'],
  velBg: ['--roll-vel-bg', '#121218'],
  drumAlt: ['--roll-drum-alt', 'rgba(255,255,255,0.045)'],
  drumLine: ['--roll-drum-line', 'rgba(255,255,255,0.055)'],
  drumBeat: ['--roll-drum-beat', 'rgba(255,255,255,0.10)'],
  drumLoop: ['--roll-drum-loop', 'rgba(194,65,12,0.16)'],
}

/** The colours in use now; read from the CSS tokens, so the theme decides them. Mutated in place on a theme change (refreshColors), so a redraw picks up the new ones. */
export const COLORS: Record<keyof typeof TOKENS, string> = Object.fromEntries(Object.entries(TOKENS).map(([k, [, d]]) => [k, d])) as Record<keyof typeof TOKENS, string>

export function refreshColors(): void {
  for (const k in TOKENS) COLORS[k] = cssVar(TOKENS[k][0], TOKENS[k][1])
}
if (typeof window !== 'undefined') {
  refreshColors()
  window.addEventListener(THEME_EVENT, refreshColors)
}

/** The 2D context of a canvas sized to its CSS box (crisp on a HiDPI screen); null when it has no size. */
export function fitCanvas(c: HTMLCanvasElement | null, w: number, h: number): CanvasRenderingContext2D | null {
  if (!c || w <= 0 || h <= 0) return null
  const dpr = window.devicePixelRatio || 1
  const W = Math.round(w * dpr)
  const H = Math.round(h * dpr)
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H }
  c.style.width = `${w}px`
  c.style.height = `${h}px`
  const g = c.getContext('2d')
  if (!g) return null
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  return g
}

export interface TimeView {
  /** Pixels per tick. */
  ppt: number
  /** Ticks scrolled off at the left. */
  scrollPx: number
  width: number
  ticksPerBar: number
  ticksPerBeat: number
  /** The grid step in ticks. */
  step: number
  totalTicks: number
}

/** Vertical lines of the grid over [0, h): steps faint, beats stronger, bars strongest; only what is in view. */
export function drawTimeLines(g: CanvasRenderingContext2D, v: TimeView, h: number): void {
  const first = Math.max(0, Math.floor(v.scrollPx / v.ppt / v.step) * v.step)
  const last = Math.min(v.totalTicks, (v.scrollPx + v.width) / v.ppt)
  // a grid too fine to see draws only beats
  const step = v.step * v.ppt < 4 ? v.ticksPerBeat : v.step
  for (let tk = Math.floor(first / step) * step; tk <= last + 1e-6; tk += step) {
    const x = Math.round(tk * v.ppt - v.scrollPx) + 0.5
    g.fillStyle = tk % v.ticksPerBar === 0 ? COLORS.bar : tk % v.ticksPerBeat === 0 ? COLORS.beat : COLORS.line
    g.fillRect(x - 0.5, 0, 1, h)
  }
  // the song's end
  const endX = v.totalTicks * v.ppt - v.scrollPx
  if (endX < v.width) {
    g.fillStyle = COLORS.endShade
    g.fillRect(endX, 0, v.width - endX, h)
  }
}

/** The bar ruler: bar numbers, beat ticks, the looped range, the playhead's head. */
export function drawRuler(g: CanvasRenderingContext2D, v: TimeView, h: number, loop: [number, number] | null, playhead: number | null): void {
  g.fillStyle = COLORS.ruler
  g.fillRect(0, 0, v.width, h)
  if (loop) {
    const a = loop[0] * v.ppt - v.scrollPx
    const b = loop[1] * v.ppt - v.scrollPx
    g.fillStyle = COLORS.loop
    g.fillRect(a, 0, b - a, h)
    g.fillStyle = COLORS.loopEdge
    g.fillRect(a, h - 3, b - a, 3)
  }
  g.font = '11px Inter, system-ui, sans-serif'
  g.textBaseline = 'middle'
  const barPx = v.ticksPerBar * v.ppt
  // label every bar, or every 2nd / 4th when bars are narrow
  const every = barPx >= 34 ? 1 : barPx >= 17 ? 2 : barPx >= 8 ? 4 : 8
  const bars = Math.ceil(v.totalTicks / v.ticksPerBar)
  const b0 = Math.max(0, Math.floor(v.scrollPx / barPx))
  for (let b = b0; b <= bars && b * barPx - v.scrollPx < v.width; b++) {
    const x = Math.round(b * barPx - v.scrollPx) + 0.5
    g.fillStyle = COLORS.bar
    g.fillRect(x - 0.5, h * 0.35, 1, h * 0.65)
    if (b < bars && b % every === 0) {
      g.fillStyle = COLORS.text
      g.fillText(String(b + 1), x + 4, h * 0.42)
    }
    if (barPx >= 40) {
      for (let k = 1; k * v.ticksPerBeat < v.ticksPerBar; k++) {
        const bx = Math.round((b * v.ticksPerBar + k * v.ticksPerBeat) * v.ppt - v.scrollPx) + 0.5
        g.fillStyle = COLORS.beat
        g.fillRect(bx - 0.5, h * 0.7, 1, h * 0.3)
      }
    }
  }
  g.fillStyle = COLORS.bar
  g.fillRect(0, h - 1, v.width, 1)
  if (playhead != null) {
    const x = playhead * v.ppt - v.scrollPx
    if (x >= -6 && x <= v.width + 6) {
      g.fillStyle = COLORS.playhead
      g.beginPath()
      g.moveTo(x - 5, h - 9)
      g.lineTo(x + 5, h - 9)
      g.lineTo(x, h - 2)
      g.fill()
    }
  }
}

/** The playhead's line over a body. */
export function drawPlayhead(g: CanvasRenderingContext2D, v: TimeView, h: number, playhead: number | null): void {
  if (playhead == null) return
  const x = Math.round(playhead * v.ppt - v.scrollPx) + 0.5
  if (x < 0 || x > v.width) return
  g.fillStyle = COLORS.playhead
  g.fillRect(x - 0.5, 0, 1.5, h)
}

export function roundRect(g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  const rr = Math.min(r, w / 2, h / 2)
  g.beginPath()
  g.moveTo(x + rr, y)
  g.arcTo(x + w, y, x + w, y + h, rr)
  g.arcTo(x + w, y + h, x, y + h, rr)
  g.arcTo(x, y + h, x, y, rr)
  g.arcTo(x, y, x + w, y, rr)
  g.closePath()
}

/** A row's or a note's name, spelled for the key when given (the one helper the sound menus and the arranger use too). */
export const pitchName = (p: number, key?: string): string => noteLabel(p, key)
export const isBlack = (p: number): boolean => [1, 3, 6, 8, 10].includes(((p % 12) + 12) % 12)
