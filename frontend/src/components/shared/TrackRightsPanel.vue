<script setup lang="ts">
// Rights state of one uploaded library track (GET /api/l23/source-rights/{id}): none / valid / expired / revoked, with
// "Confirm rights" (the attestation dialog, with an optional end date) and "Revoke rights". Revoking withdraws the
// attestation at the backend: stems, exports and new jobs are refused at once and queued jobs that use the track are
// cancelled, so the person is warned first. The backend decides; this only shows and asks.
import { computed, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { askSourceRights } from '../../composables/useSourceRights'
import { attestTrack, revokeTrackRights, rightsState } from '../../api/sourceRights'
import type { RightsState } from '../../api/sourceRights'
import { useGenQueueStore } from '../../stores/genQueue'

const props = defineProps<{ trackId: number; title?: string }>()
const { t, locale } = useI18n()
const state = ref<RightsState | null>(null)
const busy = ref(false)
const error = ref('')
const note = ref('')
const confirming = ref(false)

async function load(): Promise<void> {
  error.value = ''
  try {
    state.value = await rightsState(props.trackId)
  } catch {
    state.value = null
    error.value = t('sourceRights.panel.failed')
  }
}
onMounted(load)
watch(() => props.trackId, () => { confirming.value = false; note.value = ''; void load() })

const day = (iso?: string | null): string => (iso ? new Date(iso).toLocaleDateString(locale.value) : '')
const text = computed(() => {
  const s = state.value
  if (!s) return ''
  if (s.state === 'valid') {
    const holder = s.holder ?? ''
    return s.expires_at ? t('sourceRights.panel.validUntil', { holder, date: day(s.expires_at) }) : t('sourceRights.panel.valid', { holder })
  }
  if (s.state === 'expired') return t('sourceRights.panel.expired', { date: day(s.expires_at) })
  if (s.state === 'revoked') return t('sourceRights.panel.revoked')
  return t('sourceRights.panel.none')
})
// expired / revoked are stated in words and in the weight of the text; the red status colour on this panel fell below the contrast minimum
const tone = computed(() => (state.value?.state === 'valid' || state.value?.state === 'none' ? 'text-text-dim' : 'font-semibold text-text'))

async function attest(): Promise<void> {
  const a = await askSourceRights({ subject: props.title || `#${props.trackId}`, use: 'generic', trackId: props.trackId })
  if (!a) return
  busy.value = true
  error.value = ''
  try {
    await attestTrack(props.trackId, a.holder, (a.rights_basis ?? 'own_recording') as never, a.expires_at)
    note.value = ''
    await load()
  } catch (e) {
    error.value = e instanceof Error ? e.message : t('sourceRights.panel.failed')
  } finally {
    busy.value = false
  }
}

async function revoke(): Promise<void> {
  busy.value = true
  error.value = ''
  try {
    await revokeTrackRights(props.trackId)
    confirming.value = false
    note.value = t('sourceRights.panel.revokeDone')
    await load()
    void useGenQueueStore().refresh().catch(() => {}) // the cancelled jobs leave the queue list
  } catch (e) {
    error.value = e instanceof Error ? e.message : t('sourceRights.panel.failed')
  } finally {
    busy.value = false
  }
}
const BTN = 'rounded-lg border border-border px-3 py-1.5 text-xs text-text hover:bg-panel focus-visible:outline-2 focus-visible:outline-accent1 disabled:opacity-50'
</script>

<template>
  <section class="space-y-2 rounded-lg border border-border bg-panel-2 p-3" data-testid="track-rights" :aria-label="t('sourceRights.panel.title')">
    <h3 class="text-sm font-semibold text-text">{{ t('sourceRights.panel.title') }}</h3>
    <p class="text-xs" :class="tone" data-testid="track-rights-state" :data-state="state?.state ?? 'unknown'">{{ text }}</p>
    <div v-if="!confirming" class="flex flex-wrap gap-2">
      <button type="button" :class="BTN" :disabled="busy || !state" data-testid="track-rights-attest" @click="attest">
        {{ state && (state.state === 'expired' || state.state === 'revoked') ? t('sourceRights.panel.reattest') : t('sourceRights.panel.attest') }}
      </button>
      <button v-if="state && (state.state === 'valid')" type="button" :class="BTN" :disabled="busy" data-testid="track-rights-revoke" @click="confirming = true">{{ t('sourceRights.panel.revoke') }}</button>
    </div>
    <div v-else role="alertdialog" class="space-y-2 rounded-lg border border-status-failed/50 p-2" data-testid="track-rights-revoke-confirm">
      <p class="text-xs text-text">{{ t('sourceRights.panel.revokeConfirm') }}</p>
      <div class="flex flex-wrap gap-2">
        <button type="button" :class="BTN" :disabled="busy" data-testid="track-rights-revoke-do" @click="revoke">{{ t('sourceRights.panel.revokeDo') }}</button>
        <button type="button" :class="BTN" :disabled="busy" @click="confirming = false">{{ t('sourceRights.cancel') }}</button>
      </div>
    </div>
    <p v-if="note" class="text-xs text-text-dim" role="status" data-testid="track-rights-note">{{ note }}</p>
    <p v-if="error" class="text-xs text-status-failed" role="alert">{{ error }}</p>
  </section>
</template>
