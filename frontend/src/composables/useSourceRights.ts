// The one place that asks the person for a source-rights attestation. `askSourceRights()` opens the dialog
// (components/shared/SourceRightsDialog.vue, mounted once in App.vue) and resolves with what the person attested, or
// null when they cancelled. Nothing is sent from here; the callers put the answer into request.source_rights (jobs)
// or POST it (api/sourceRights.ts attestTrack) together with the trusted-UI header.
import { reactive } from 'vue'
import { attestation, attestTrack, declarationHeader, isRightsRequired, isRightsRevoked } from '../api/sourceRights'
import type { AttestedRights, RightsBasis, SourceRights } from '../api/sourceRights'
import { ApiError } from '../api/http'
import { resetTrust, trustHeaders } from '../api/l23Trust'

export interface RightsAsk {
  /** What the audio is, for the dialog text (a file name or a track title). */
  subject: string
  /** What it is needed for: the i18n key tail under sourceRights.use.* (cover, repaint, reference, continue, stems, download, ...). */
  use: string
  trackId?: number | null
}

interface Pending extends RightsAsk { resolve: (v: AttestedRights | null) => void }

/** The holder typed last, offered again in the next dialog (kept in memory only). */
export const lastHolder = { value: '' }

export const rightsDialog = reactive<{ open: boolean; ask: RightsAsk | null; error: string; notice: string }>({ open: false, ask: null, error: '', notice: '' })
let pending: Pending | null = null

export function askSourceRights(ask: RightsAsk): Promise<AttestedRights | null> {
  pending?.resolve(null)
  return new Promise((resolve) => {
    pending = { ...ask, resolve }
    rightsDialog.ask = ask
    rightsDialog.error = ''
    rightsDialog.open = true
  })
}

export function confirmRights(holder: string, basis: RightsBasis, expiresAt?: string | null): void {
  const p = pending
  pending = null
  rightsDialog.open = false
  lastHolder.value = holder.trim()
  p?.resolve(attestation(holder, basis, p.trackId, expiresAt))
}

export function dismissNotice(): void {
  rightsDialog.notice = ''
}

export function cancelRights(): void {
  const p = pending
  pending = null
  rightsDialog.open = false
  p?.resolve(null)
}

/** Thrown when the person closes the dialog: the job is not queued and the form shows this message. */
export class RightsDeclinedError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'RightsDeclinedError'
  }
}

/** Text of the active i18n language, for code outside components (loaded late: the language module touches the document). */
async function tr(key: string): Promise<string> {
  return String((await import('../i18n')).i18n.global.t(key))
}

/**
 * Runs a request about one library track (stems, a download). When the backend refuses it for missing source rights
 * (an uploaded track), the person is asked once, the attestation is recorded (POST /api/l23/source-rights with the
 * trusted-UI header) and the request is repeated. A cancelled dialog throws RightsDeclinedError.
 */
export async function withTrackRights<T>(trackId: number, use: string, subject: string, run: () => Promise<T>): Promise<T> {
  try {
    return await run()
  } catch (err) {
    if (!isRightsRequired(err)) throw err
    const a = await askSourceRights({ subject, use, trackId })
    if (!a) throw new RightsDeclinedError(await tr('sourceRights.declined'))
    await attestTrack(trackId, a.holder, (a.rights_basis ?? 'own_recording') as never, a.expires_at)
    return await run()
  }
}

/** The attestations given this session for audio that is not a library track, by file hash (see withAudioRights). */
const audioAttestations = new Map<string, AttestedRights>()

/** SHA-256 (hex) of the audio, the key the backend records it under; null where the browser cannot hash. */
export async function sha256Hex(blob: Blob): Promise<string | null> {
  try {
    const d = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer())
    return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('')
  } catch {
    return null
  }
}

const stillValid = (a: AttestedRights): boolean => !a.expires_at || Date.parse(a.expires_at) > Date.now()

/**
 * Runs a request that uploads audio that is not a library track (Stable Audio context, a reference file, a sample for
 * the engine, a song to transcribe, LoRA training data). `run` receives the headers to add: the declaration and, for an
 * attestation, the trusted-UI header. A track made in this app (`trackId`) is declared "own_generated"; anything else
 * is asked once per file (hash) and remembered for the session. A refusal is turned into a plain-language error;
 * an expired / withdrawn attestation is forgotten and asked again on the next use, not silently re-used.
 */
export async function withAudioRights<T>(o: { blob?: Blob | null; key?: string; subject: string; use: string; trackId?: number | null }, run: (headers: Record<string, string>) => Promise<T>): Promise<T> {
  const key = o.key ?? (o.blob ? (await sha256Hex(o.blob)) ?? `${o.subject}:${o.blob.size}` : o.subject)
  const send = async (decl: SourceRights): Promise<T> => {
    const attempt = async (): Promise<T> => run({ ...declarationHeader(decl), ...(decl.basis === 'attested' ? await trustHeaders() : {}) })
    try {
      return await attempt()
    } catch (err) {
      if (decl.basis === 'attested' && isRightsRequired(err)) { resetTrust(); return await attempt() } // stale session secret
      throw err
    }
  }
  let decl: SourceRights | undefined = audioAttestations.get(key)
  if (decl && decl.basis === 'attested' && !stillValid(decl)) { audioAttestations.delete(key); decl = undefined }
  if (!decl && o.trackId) decl = { basis: 'own_generated', track_id: o.trackId }
  if (decl) {
    try {
      return await send(decl)
    } catch (err) {
      audioAttestations.delete(key)
      if (isRightsRevoked(err)) throw err
      if (!isRightsRequired(err) || decl.basis === 'attested') throw err
      // an uploaded track cannot be "own_generated": fall through and ask
    }
  }
  const a = await askSourceRights({ subject: o.subject, use: o.use, trackId: o.trackId })
  if (!a) throw new RightsDeclinedError(await tr('sourceRights.declined'))
  try {
    const result = await send(a)
    audioAttestations.set(key, a)
    return result
  } catch (err) {
    // the gate accepted it but the engine failed (not running, busy): the person's statement still stands for this file
    if (!isRightsRequired(err) && !isRightsRevoked(err) && !(err instanceof ApiError && err.status === 403)) audioAttestations.set(key, a)
    throw err
  }
}

/** A refused-for-rights ApiError as a plain sentence (the ApiError message already is one); other errors unchanged. */
export function rightsFailureText(err: unknown): string | null {
  return err instanceof ApiError && (isRightsRequired(err) || isRightsRevoked(err)) ? err.message : null
}

/** Clear text for a refused request; `t` is the i18n function. */
export function rightsErrorText(err: unknown, t: (key: string) => string): string | null {
  return isRightsRequired(err) ? t('sourceRights.refused') : isRightsRevoked(err) ? t('sourceRights.revoked') : null
}
