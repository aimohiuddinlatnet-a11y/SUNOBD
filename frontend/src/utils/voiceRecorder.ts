// A small MediaRecorder helper for the Voice Lab challenge. The browser records compressed audio; the backend takes
// PCM WAV only, so the take is decoded and re-encoded here as 16-bit mono WAV. Nothing leaves the machine.

export interface VoiceTake { wav: Blob; durationS: number; sampleRate: number }

export function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buf = new ArrayBuffer(44 + samples.length * 2)
  const v = new DataView(buf)
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  str(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ')
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  str(36, 'data'); v.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([buf], { type: 'audio/wav' })
}

/** Average all channels to one. */
export function toMono(b: AudioBuffer): Float32Array {
  if (b.numberOfChannels === 1) return b.getChannelData(0).slice()
  const out = new Float32Array(b.length)
  for (let c = 0; c < b.numberOfChannels; c++) {
    const d = b.getChannelData(c)
    for (let i = 0; i < out.length; i++) out[i] += d[i] / b.numberOfChannels
  }
  return out
}

export function micSupported(): boolean {
  return typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined'
}

export class VoiceRecorder {
  private stream: MediaStream | null = null
  private rec: MediaRecorder | null = null
  private chunks: Blob[] = []

  /** Ask for the microphone and start. Rejects with the browser's error (NotAllowedError, NotFoundError ...). */
  async start(): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })
    this.chunks = []
    this.rec = new MediaRecorder(this.stream)
    this.rec.ondataavailable = (e) => { if (e.data.size) this.chunks.push(e.data) }
    this.rec.start()
  }

  get recording(): boolean { return this.rec?.state === 'recording' }

  /** Stop, release the microphone and return the take as a PCM WAV. */
  stop(): Promise<VoiceTake> {
    const rec = this.rec
    if (!rec) return Promise.reject(new Error('not recording'))
    return new Promise((resolve, reject) => {
      rec.onstop = async () => {
        this.release()
        try {
          const blob = new Blob(this.chunks, { type: rec.mimeType || 'audio/webm' })
          const ctx = new AudioContext()
          try {
            const audio = await ctx.decodeAudioData(await blob.arrayBuffer())
            resolve({ wav: encodeWav(toMono(audio), audio.sampleRate), durationS: audio.duration, sampleRate: audio.sampleRate })
          } finally { void ctx.close() }
        } catch (e) { reject(e) }
      }
      rec.stop()
    })
  }

  /** Throw the take away and free the microphone. */
  cancel(): void {
    if (this.rec && this.rec.state !== 'inactive') { this.rec.onstop = null; this.rec.stop() }
    this.release()
  }

  private release(): void {
    this.stream?.getTracks().forEach((t) => t.stop())
    this.stream = null
  }
}
