import { defaultChannelSettings } from '../mixerEngine'
import { sanitizeSettings } from './proMix'
import type { AssistantDeps } from './assistantOps'

/** The assistant's dependencies in the app: random ids, the neutral channel for a new bus, the real clock. */
export const assistantDeps: AssistantDeps = {
  newId: () => crypto.randomUUID(),
  busBase: defaultChannelSettings,
  sanitize: sanitizeSettings,
  now: () => Date.now(),
}
