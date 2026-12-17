<script setup lang="ts">
// Export with provenance. Two things can be checked or exported: a library track made with this voice (dry-run gate
// only; the download itself carries the provenance header) and a voice output (export is recorded in the audit).
// The consent summary shows what the backend will test; the backend's answer is the only verdict, and a block is
// shown with its code, message and hint. Provenance is shown exactly as returned.
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useDialogA11y } from '../../composables/useDialogA11y'
import { voiceApi, type ProfileDetail } from '../../api/voice'
import { describeError, type Shown } from '../../utils/voiceUi'
import { BTN, BTN_PRIMARY, FIELD, LABEL } from '../score/studio/studioUi'

const props = defineProps<{ open: boolean; profile: ProfileDetail }>()
const emit = defineEmits<{ (e: 'close'): void; (e: 'changed'): void }>()
const { t, te } = useI18n()
const dialog = ref<HTMLElement | null>(null)
const { onKeydown } = useDialogA11y(dialog, () => props.open, () => emit('close'))
// Escape also works when the focus was lost (a button disabled while its request runs drops it to the page)
function onWindowKey(e: KeyboardEvent) { if (e.key === 'Escape' && props.open) emit('close') }
watch(() => props.open, (o) => { if (o) window.addEventListener('keydown', onWindowKey); else window.removeEventListener('keydown', onWindowKey) }, { immediate: true })
onBeforeUnmount(() => window.removeEventListener('keydown', onWindowKey))
const what = ref<'output' | 'track'>('output')
const outputId = ref('')
const trackId = ref('')
const projectId = ref('')
const commercial = ref(false)
const busy = ref(false)
const blocked = ref<Shown | null>(null)
const provenance = ref<Record<string, unknown> | null>(null)
const verdict = ref<'ok' | 'exported' | null>(null)

watch(() => props.open, (o) => {
  if (o) { blocked.value = null; provenance.value = null; verdict.value = null; outputId.value = props.profile.outputs[0]?.id ?? ''; what.value = props.profile.outputs.length ? 'output' : 'track' }
}, { immediate: true })
const c = computed(() => props.profile.consent)
const expired = computed(() => !!c.value?.expires_at && Date.parse(c.value.expires_at) <= Date.now())
const scope = computed(() => [
  { k: 'profile', ok: props.profile.status === 'active', text: t(`voiceLab.profileStatus.${props.profile.status}`, props.profile.status) },
  { k: 'consent', ok: c.value?.status === 'approved', text: t(`voiceLab.consentStatus.${c.value?.status ?? 'unknown'}`, c.value?.status ?? '') },
  { k: 'purpose', ok: !!c.value?.allowed_purposes.includes('export') || !!c.value?.allowed_purposes.includes('*'), text: (c.value?.allowed_purposes ?? []).join(', ') || '-' },
  { k: 'commercial', ok: !commercial.value || !!c.value?.commercial, text: c.value?.commercial ? t('voiceLab.export.yes') : t('voiceLab.export.no') },
  { k: 'expiry', ok: !expired.value, text: c.value?.expires_at ?? t('voiceLab.export.noExpiry') },
])
const ready = computed(() => (what.value === 'output' ? !!outputId.value : /^\d+$/.test(trackId.value.trim())))

async function run(doExport: boolean) {
  busy.value = true
  blocked.value = null
  provenance.value = null
  verdict.value = null
  const proj = projectId.value.trim() || null
  try {
    if (what.value === 'track') {
      const r = await voiceApi.exportCheck(Number(trackId.value), proj, commercial.value)
      provenance.value = r.provenance
      verdict.value = 'ok'
    } else if (doExport) {
      provenance.value = await voiceApi.exportOutput(outputId.value, proj, commercial.value)
      verdict.value = 'exported'
      emit('changed')
    } else {
      provenance.value = await voiceApi.provenance(outputId.value)
    }
  } catch (e) { blocked.value = describeError(e, t, te); emit('changed') } finally { busy.value = false }
}
</script>

<template>
  <div v-if="open" class="fixed inset-0 z-50 flex items-center justify-center bg-[var(--scrim)] p-3">
    <div ref="dialog" role="dialog" aria-modal="true" aria-labelledby="vl-ex-title" class="max-h-full w-full max-w-xl overflow-auto rounded-2xl border border-border bg-panel p-5 text-text shadow-[var(--shadow-pop)]" @keydown="onKeydown">
      <h2 id="vl-ex-title" class="text-lg font-semibold">{{ t('voiceLab.export.title') }}</h2>
      <p class="mt-1 text-sm text-text-dim">{{ t('voiceLab.export.intro') }}</p>

      <fieldset class="mt-3">
        <legend :class="LABEL">{{ t('voiceLab.export.what') }}</legend>
        <div class="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-sm">
          <label class="flex items-center gap-2"><input v-model="what" type="radio" value="output" data-autofocus class="accent-[var(--color-accent1-strong)]" />{{ t('voiceLab.export.output') }}</label>
          <label class="flex items-center gap-2"><input v-model="what" type="radio" value="track" class="accent-[var(--color-accent1-strong)]" />{{ t('voiceLab.export.track') }}</label>
        </div>
      </fieldset>
      <div v-if="what === 'output'" class="mt-3">
        <label for="vl-ex-out" :class="LABEL">{{ t('voiceLab.export.pickOutput') }}</label>
        <select v-if="profile.outputs.length" id="vl-ex-out" v-model="outputId" :class="[FIELD, 'mt-1']">
          <option v-for="o in profile.outputs" :key="o.id" :value="o.id">{{ o.id.slice(0, 8) }} - {{ t(`voiceLab.outputStatus.${o.status}`, o.status) }}</option>
        </select>
        <p v-else class="mt-1 text-sm text-text-dim">{{ t('voiceLab.export.noOutputs') }}</p>
      </div>
      <div v-else class="mt-3">
        <label for="vl-ex-track" :class="LABEL">{{ t('voiceLab.export.trackId') }}</label>
        <input id="vl-ex-track" v-model="trackId" inputmode="numeric" :class="[FIELD, 'mt-1']" />
      </div>
      <div class="mt-3">
        <label for="vl-ex-proj" :class="LABEL">{{ t('voiceLab.export.project') }}</label>
        <input id="vl-ex-proj" v-model="projectId" :class="[FIELD, 'mt-1']" autocomplete="off" />
      </div>
      <label class="mt-3 flex items-center gap-2 text-sm"><input v-model="commercial" type="checkbox" class="h-4 w-4 accent-[var(--color-accent1-strong)]" />{{ t('voiceLab.export.commercial') }}</label>

      <h3 class="mt-4 text-sm font-semibold">{{ t('voiceLab.export.scope') }}</h3>
      <ul class="mt-1 space-y-0.5 text-sm" data-testid="export-scope">
        <li v-for="s in scope" :key="s.k" class="flex flex-wrap gap-x-2">
          <span :class="s.ok ? 'text-status-done' : 'text-status-failed'" aria-hidden="true">{{ s.ok ? '[x]' : '[!]' }}</span>
          <span class="font-medium">{{ t(`voiceLab.export.scopeItem.${s.k}`) }}</span>
          <span class="break-all text-text-dim">{{ s.text }}</span>
          <span class="sr-only">{{ s.ok ? t('voiceLab.export.met') : t('voiceLab.export.notMet') }}</span>
        </li>
      </ul>
      <p class="mt-1 text-xs text-text-dim">{{ t('voiceLab.export.scopeNote') }}</p>

      <div v-if="blocked" role="alert" class="mt-4 rounded-lg border border-status-failed p-3 text-sm" data-testid="export-blocked">
        <p class="font-semibold text-status-failed">{{ t('voiceLab.export.blocked') }}</p>
        <p class="mt-1">{{ blocked.text }}</p>
        <p v-if="blocked.raw" class="mt-1 break-words text-text-dim">{{ blocked.raw }}</p>
        <p v-if="blocked.hint" class="mt-1 text-text-dim">{{ blocked.hint }}</p>
        <code class="mt-1 block break-all text-xs text-text-dim">{{ blocked.code }}</code>
      </div>
      <div v-if="verdict || provenance" class="mt-4" role="status">
        <p v-if="verdict" class="text-sm font-semibold text-status-done">{{ t(verdict === 'exported' ? 'voiceLab.export.exported' : 'voiceLab.export.allowed') }}</p>
        <p v-if="provenance" class="mt-1 text-xs font-medium text-text-dim">{{ t('voiceLab.export.provenance') }}</p>
        <pre v-if="provenance" tabindex="0" class="mt-1 max-h-56 overflow-auto rounded-lg border border-border bg-panel-2 p-2 text-xs" data-testid="provenance-json">{{ JSON.stringify(provenance, null, 2) }}</pre>
        <p v-else class="text-sm text-text-dim">{{ t('voiceLab.export.noProvenance') }}</p>
      </div>

      <div class="mt-5 flex flex-wrap justify-end gap-2">
        <button type="button" :class="BTN" @click="emit('close')">{{ t('common.close') }}</button>
        <button type="button" :class="BTN" :disabled="!ready || busy" @click="run(false)">{{ t(what === 'track' ? 'voiceLab.export.check' : 'voiceLab.export.showProv') }}</button>
        <button v-if="what === 'output'" type="button" :class="BTN_PRIMARY" :disabled="!ready || busy" @click="run(true)">{{ t('voiceLab.export.doExport') }}</button>
      </div>
    </div>
  </div>
</template>
