/**
 * A user impulse response for the convolution reverb. Local files only: the bytes come from a file the user picks
 * (never a URL), are sniffed and decode-checked before they are accepted, and are kept in this browser (IndexedDB,
 * keyed by their SHA-256) so the project only carries a small reference. Nothing is uploaded.
 */
import type { ImpulseRef } from './proMix.ts'

export const MAX_IR_BYTES = 8 * 1024 * 1024
export const MAX_IR_SEC = 10
export const MIN_IR_SEC = 0.01

export type ImpulseErrorCode = 'too_large' | 'not_audio' | 'decode_failed' | 'too_long' | 'too_short' | 'silent' | 'not_finite' | 'channels' | 'empty'
export class ImpulseError extends Error {
  code: ImpulseErrorCode
  constructor(code: ImpulseErrorCode, message: string) {
    super(message)
    this.code = code
    this.name = 'ImpulseError'
  }
}

/** The container the bytes start with, or null: WAV, FLAC, Ogg, MP3 (ID3 or frame sync), MP4/M4A. */
export function sniffAudio(bytes: Uint8Array): 'wav' | 'flac' | 'ogg' | 'mp3' | 'm4a' | null {
  const s = (o: number, t: string): boolean => t.split('').every((c, i) => bytes[o + i] === c.charCodeAt(0))
  if (bytes.length < 12) return null
  if (s(0, 'RIFF') && s(8, 'WAVE')) return 'wav'
  if (s(0, 'fLaC')) return 'flac'
  if (s(0, 'OggS')) return 'ogg'
  if (s(0, 'ID3') || (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0)) return 'mp3'
  if (s(4, 'ftyp')) return 'm4a'
  return null
}

/** The checks on decoded samples (pure, so they run without a browser): length, channels, finite values, not silent. */
export function checkImpulseData(channels: readonly Float32Array[], sampleRate: number): { peak: number; durationSec: number } {
  if (!channels.length || !channels[0].length) throw new ImpulseError('empty', 'The impulse response has no samples.')
  if (channels.length > 2) throw new ImpulseError('channels', 'Use a mono or stereo impulse response (this one has more than two channels).')
  const durationSec = channels[0].length / sampleRate
  if (durationSec > MAX_IR_SEC) throw new ImpulseError('too_long', `The impulse response is ${durationSec.toFixed(1)} s long; the limit is ${MAX_IR_SEC} s.`)
  if (durationSec < MIN_IR_SEC) throw new ImpulseError('too_short', 'The impulse response is shorter than 10 ms.')
  let peak = 0
  for (const c of channels) {
    for (let i = 0; i < c.length; i++) {
      const v = c[i]
      if (!Number.isFinite(v)) throw new ImpulseError('not_finite', 'The impulse response contains invalid (NaN or infinite) samples.')
      const a = Math.abs(v)
      if (a > peak) peak = a
    }
  }
  if (peak < 1e-6) throw new ImpulseError('silent', 'The impulse response is silent.')
  return { peak, durationSec }
}

export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest('SHA-256', bytes)
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('')
}

export interface DecodedImpulse { buffer: AudioBuffer; ref: ImpulseRef; peak: number }

/** Decodes at `sampleRate` (a ConvolverNode needs the context's own rate: decodeAudioData resamples to it). */
export async function decodeImpulse(bytes: ArrayBuffer, name: string, sampleRate: number): Promise<DecodedImpulse> {
  if (bytes.byteLength > MAX_IR_BYTES) throw new ImpulseError('too_large', `The file is larger than ${MAX_IR_BYTES / 1024 / 1024} MB.`)
  if (!sniffAudio(new Uint8Array(bytes, 0, Math.min(bytes.byteLength, 16)))) throw new ImpulseError('not_audio', 'This does not look like an audio file (WAV, FLAC, Ogg, MP3 or M4A).')
  const sha256 = await sha256Hex(bytes)
  let buffer: AudioBuffer
  try {
    buffer = await new OfflineAudioContext(2, 1, sampleRate).decodeAudioData(bytes.slice(0))
  } catch {
    throw new ImpulseError('decode_failed', 'The file could not be decoded as audio.')
  }
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) => buffer.getChannelData(c))
  const { peak, durationSec } = checkImpulseData(channels, buffer.sampleRate)
  const clean = name.replace(/[\u0000-\u001f]/g, '').slice(0, 60) || 'impulse'
  return { buffer, peak, ref: { name: clean, sha256, durationSec, channels: buffer.numberOfChannels, sampleRate: buffer.sampleRate } }
}

// ---- the store: IndexedDB where there is one, memory otherwise ----

const DB_NAME = 'l23_impulses'
const STORE = 'ir'
const memory = new Map<string, ArrayBuffer>()

function openDb(): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    if (typeof indexedDB === 'undefined') return resolve(null)
    try {
      const req = indexedDB.open(DB_NAME, 1)
      req.onupgradeneeded = () => req.result.createObjectStore(STORE)
      req.onsuccess = () => resolve(req.result)
      req.onerror = () => resolve(null)
    } catch {
      resolve(null)
    }
  })
}

export async function storeImpulseBytes(sha256: string, bytes: ArrayBuffer): Promise<void> {
  memory.set(sha256, bytes.slice(0))
  const db = await openDb()
  if (!db) return
  await new Promise<void>((resolve) => {
    const tx = db.transaction(STORE, 'readwrite')
    tx.objectStore(STORE).put(bytes.slice(0), sha256)
    tx.oncomplete = () => resolve()
    tx.onerror = () => resolve()
    tx.onabort = () => resolve()
  })
  db.close()
}

export async function loadImpulseBytes(sha256: string): Promise<ArrayBuffer | null> {
  const m = memory.get(sha256)
  if (m) return m.slice(0)
  const db = await openDb()
  if (!db) return null
  const got = await new Promise<ArrayBuffer | null>((resolve) => {
    const req = db.transaction(STORE, 'readonly').objectStore(STORE).get(sha256)
    req.onsuccess = () => resolve((req.result as ArrayBuffer | undefined) ?? null)
    req.onerror = () => resolve(null)
  })
  db.close()
  return got
}

const decodedCache = new Map<string, Promise<AudioBuffer | null>>()

/** The project's impulse as a buffer at `sampleRate`, or null when its bytes are not in this browser (the default reverb then plays). */
export function impulseBufferFor(ref: ImpulseRef | null | undefined, sampleRate: number): Promise<AudioBuffer | null> {
  if (!ref) return Promise.resolve(null)
  const key = `${ref.sha256}@${sampleRate}`
  let p = decodedCache.get(key)
  if (!p) {
    p = (async () => {
      const bytes = await loadImpulseBytes(ref.sha256)
      if (!bytes) return null
      try {
        const d = await decodeImpulse(bytes, ref.name, sampleRate)
        return d.ref.sha256 === ref.sha256 ? d.buffer : null
      } catch {
        return null
      }
    })()
    decodedCache.set(key, p)
    void p.then((b) => { if (!b) decodedCache.delete(key) })
  }
  return p
}
