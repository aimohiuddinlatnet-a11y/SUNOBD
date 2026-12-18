/**
 * Export encoding helpers (LIB-009 / LIB-010): FLAC and MP3 are made by the app's backend with an LGPL ffmpeg
 * (backend/app/api/routes_export.py); the in-browser lamejs MP3 encoder is only the stated fallback when the backend has
 * no usable ffmpeg. A selected range is cut out of the rendered mix by samples, so the file holds exactly that many.
 */
import { encodeWav } from './wavEncoder'
import type { WavOptions } from './wavEncoder'

export type ServerFormat = 'flac' | 'mp3'

export class EncoderUnavailable extends Error {}

/** Sends a WAV to /api/export/encode and returns the encoded file. EncoderUnavailable when the backend has no LGPL ffmpeg (503). */
export async function encodeOnServer(wav: Blob, format: ServerFormat, bitDepth: 16 | 24, kbps = 320): Promise<Blob> {
  const q = new URLSearchParams({ format, bit_depth: String(bitDepth), kbps: String(kbps) })
  const resp = await fetch(`/api/export/encode?${q}`, { method: 'POST', body: wav, headers: { 'Content-Type': 'audio/wav' } })
  if (resp.status === 503) {
    let msg = 'ffmpeg unavailable'
    try { msg = (await resp.json())?.detail || msg } catch { /* not JSON */ }
    throw new EncoderUnavailable(msg)
  }
  if (!resp.ok) throw new Error(`export encoding failed (HTTP ${resp.status})`)
  return resp.blob()
}

/** The rendered mix cut to [startSec, endSec): exactly round((end - start) * rate) samples (less at the end of the mix). */
export function sliceBuffer(buffer: AudioBuffer, startSec: number, endSec: number): AudioBuffer {
  const rate = buffer.sampleRate
  const from = Math.max(0, Math.min(buffer.length, Math.round(startSec * rate)))
  const to = Math.max(from, Math.min(buffer.length, Math.round(endSec * rate)))
  const out = new AudioBuffer({ length: Math.max(1, to - from), numberOfChannels: buffer.numberOfChannels, sampleRate: rate })
  for (let c = 0; c < buffer.numberOfChannels; c++) out.copyToChannel(buffer.getChannelData(c).subarray(from, to), c)
  return out
}

/** The WAV blob a server encode starts from: 24-bit PCM when the target is 24-bit (no dither), else 16-bit with TPDF dither. */
export function wavFor(buffer: AudioBuffer, bitDepth: 16 | 24): Blob {
  const opts: WavOptions = bitDepth === 24 ? { bitDepth: 24 } : {}
  return encodeWav(buffer, opts)
}
