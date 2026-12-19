import { computed, reactive } from 'vue'
import { parseNum } from './num'

/**
 * The seed range of the app: a whole number from 0 to 2147483647 (the same on the backend: POST /api/jobs refuses
 * anything else with a 400). The engines take larger numbers, but the batches count seed, seed+1, ... and the
 * MCP / covers / video tools all use this range, so a take's seed can always be reused. D-R8-1: a typed seed outside
 * it is shown as an error and blocks Create; it is never changed behind the user's back.
 */
export const SEED_MAX = 2147483647

export type SeedReason = 'number' | 'whole' | 'range'
export type SeedCheck = { ok: true; value: number | null } | { ok: false; reason: SeedReason }

/** Empty = random (null); a whole number in range = that seed; anything else is a reason, with nothing rewritten. */
export function checkSeed(raw: string): SeedCheck {
  if (raw.trim() === '') return { ok: true, value: null }
  const v = parseNum(raw)
  if (v == null) return { ok: false, reason: 'number' }
  if (!Number.isInteger(v)) return { ok: false, reason: 'whole' }
  if (v < 0 || v > SEED_MAX) return { ok: false, reason: 'range' }
  return { ok: true, value: v }
}

/** The seed fields that hold an unusable entry right now (field id -> reason): Create reads it to refuse. */
const bad = reactive(new Map<string, SeedReason>())
export function markSeed(key: string, reason: SeedReason | null, fieldId = key): void {
  if (reason) bad.set(key, reason)
  else bad.delete(key)
  fieldIds.set(key, fieldId)
}
const fieldIds = new Map<string, string>()
export const seedHasError = computed(() => bad.size > 0)
/** The DOM id of the first seed field with an unusable entry, for the form to put the focus there. */
export function firstBadSeedId(): string | undefined {
  const k = [...bad.keys()][0]
  return k === undefined ? undefined : fieldIds.get(k)
}
export function clearSeedKey(key: string): void {
  bad.delete(key)
  fieldIds.delete(key)
}
