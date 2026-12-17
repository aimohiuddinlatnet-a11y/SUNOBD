/**
 * Constant-power pan for the mixer strip (E-03 / A-D03). The Web Audio StereoPannerNode, fed a two-channel clip at
 * hard left, SUMS both channels into the left one: a dual-mono clip came out +6 dB louder than at the centre, and a
 * stereo clip panned half-right was lopsided. This is a balance with an equal-power law instead:
 *   theta = (pan + 1) * pi / 4,  gainL = sqrt(2) cos theta,  gainR = sqrt(2) sin theta
 * Centre is exactly unity on both channels (so existing projects keep their level), power gainL^2 + gainR^2 = 2 stays
 * constant across the sweep, and hard pan is +3 dB on the kept channel (not +6) with the other channel silent.
 */
export function panGains(pan: number): { l: number; r: number } {
  const p = Math.max(-1, Math.min(1, Number.isFinite(pan) ? pan : 0))
  const theta = ((p + 1) * Math.PI) / 4
  return { l: Math.SQRT2 * Math.cos(theta), r: Math.SQRT2 * Math.sin(theta) }
}

/** The law as two lookup curves over pan -1..1 (odd length, so the centre sample is exactly pan 0): left and right gain. */
export function panCurves(points = 4097): { left: Float32Array; right: Float32Array } {
  const left = new Float32Array(points)
  const right = new Float32Array(points)
  for (let i = 0; i < points; i++) {
    const g = panGains(-1 + (2 * i) / (points - 1))
    left[i] = g.l
    right[i] = g.r
  }
  return { left, right }
}

export interface PanStage {
  input: AudioNode
  output: AudioNode
  /** -1..1, like StereoPannerNode.pan (automation and the mixer set it the same way). */
  pan: AudioParam
  disconnect(): void
}

/** Builds the pan stage: up-mixes to stereo, splits, scales each side, merges. */
export function createPanStage(ctx: BaseAudioContext): PanStage {
  const input = ctx.createGain()
  input.channelCount = 2
  input.channelCountMode = 'explicit'
  input.channelInterpretation = 'speakers'
  const splitter = ctx.createChannelSplitter(2)
  const gainL = ctx.createGain()
  const gainR = ctx.createGain()
  gainL.gain.value = 0
  gainR.gain.value = 0
  // the pan value (an AudioParam, so automation can drive it) goes through the two law curves into the gains' own inputs
  const source = ctx.createConstantSource()
  const curves = panCurves()
  const shapeL = ctx.createWaveShaper()
  const shapeR = ctx.createWaveShaper()
  shapeL.curve = curves.left as Float32Array<ArrayBuffer>
  shapeR.curve = curves.right as Float32Array<ArrayBuffer>
  source.connect(shapeL)
  source.connect(shapeR)
  shapeL.connect(gainL.gain)
  shapeR.connect(gainR.gain)
  source.start()
  const merger = ctx.createChannelMerger(2)
  input.connect(splitter)
  splitter.connect(gainL, 0)
  splitter.connect(gainR, 1)
  gainL.connect(merger, 0, 0)
  gainR.connect(merger, 0, 1)
  return {
    input, output: merger, pan: source.offset,
    disconnect() {
      try { source.stop() } catch { /* already stopped */ }
      for (const n of [input, splitter, gainL, gainR, merger, source, shapeL, shapeR]) n.disconnect()
    },
  }
}
