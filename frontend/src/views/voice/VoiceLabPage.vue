<script setup lang="ts">
// Voice Lab: enrol a singer (consent, reviewer, live challenge), manage recordings, pitch/range, export, revoke and
// delete, and see honestly which voice runtimes can run. Every state shown here comes from the backend.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { PAGE_EDGES } from '../../composables/pageEdges'
import { voiceApi, type ProfileDetail, type ProfileSummary, type Quality, type RuntimeInfo } from '../../api/voice'
import { describeError } from '../../utils/voiceUi'
import ActivationPanel from '../../components/voice/ActivationPanel.vue'
import AssetList from '../../components/voice/AssetList.vue'
import ChallengeRecorder from '../../components/voice/ChallengeRecorder.vue'
import ConfirmDialog from '../../components/voice/ConfirmDialog.vue'
import EnrolWizard from '../../components/voice/EnrolWizard.vue'
import ExportDialog from '../../components/voice/ExportDialog.vue'
import ProfileSettings from '../../components/voice/ProfileSettings.vue'
import RuntimePanel from '../../components/voice/RuntimePanel.vue'
import { BTN, BTN_PRIMARY, CARD } from '../../components/score/studio/studioUi'

const { t, te } = useI18n()
const profiles = ref<ProfileSummary[] | null>(null)
const selected = ref<ProfileDetail | null>(null)
const runtimes = ref<RuntimeInfo[] | null>(null)
const taskRuntime = ref<Record<string, string>>({})
const runtimeError = ref('')
const error = ref('')
const wizard = ref(false)
const exportOpen = ref(false)
const confirm = ref<'revoke' | 'delete' | null>(null)
const confirmBusy = ref(false)
const confirmError = ref('')
const notice = ref('')
const qualities = ref<Record<string, Quality>>({})

const challengeAsset = computed(() => {
  const ch = selected.value?.challenges.find((c) => c.status === 'recorded' || c.status === 'verified')
  if (!ch || !selected.value) return null
  return selected.value.assets.filter((a) => a.role === 'challenge').pop()?.id ?? null
})
const gone = computed(() => !!selected.value && (selected.value.status === 'revoked' || !!selected.value.deleted_at))

async function loadProfiles() {
  try { profiles.value = (await voiceApi.listProfiles()).items; error.value = '' }
  catch (e) { const d = describeError(e, t, te); error.value = `${d.text} (${d.code})`; profiles.value ??= [] }
}
async function loadRuntimes() {
  try { const r = await voiceApi.runtimes(); runtimes.value = r.items; taskRuntime.value = r.task_runtime; runtimeError.value = '' }
  catch (e) { const d = describeError(e, t, te); runtimeError.value = `${d.text} (${d.code})` }
}
async function select(id: string) {
  wizard.value = false
  try { selected.value = await voiceApi.profile(id); error.value = '' }
  catch (e) { const d = describeError(e, t, te); error.value = `${d.text} (${d.code})` }
}
async function refresh() {
  await loadProfiles()
  if (selected.value) await select(selected.value.id)
}
async function created(id: string) { wizard.value = false; await loadProfiles(); await select(id) }
function setQuality(id: string, q: Quality) { qualities.value = { ...qualities.value, [id]: q } }

async function doConfirm() {
  if (!selected.value || !confirm.value) return
  confirmBusy.value = true
  confirmError.value = ''
  try {
    if (confirm.value === 'revoke') { await voiceApi.revokeConsent(selected.value.consent_id); notice.value = t('voiceLab.notice.revoked') }
    else { await voiceApi.remove(selected.value.id); notice.value = t('voiceLab.notice.deleted'); selected.value = null }
    confirm.value = null
    await loadProfiles()
    if (selected.value) await select(selected.value.id)
  } catch (e) { const d = describeError(e, t, te); confirmError.value = `${d.text} ${d.hint} (${d.code})` } finally { confirmBusy.value = false }
}
onMounted(() => { void loadProfiles(); void loadRuntimes() })
</script>

<template>
  <div class="mx-auto w-full space-y-4 py-4" :class="PAGE_EDGES">
    <header class="flex flex-wrap items-center gap-2">
      <h1 class="text-xl font-semibold">{{ t('voiceLab.title') }}</h1>
      <p class="basis-full text-sm text-text-dim sm:basis-auto">{{ t('voiceLab.subtitle') }}</p>
    </header>
    <p class="rounded-lg border border-border bg-panel p-3 text-sm text-text-dim">{{ t('voiceLab.rightsNote') }}</p>
    <p v-if="error" role="alert" class="rounded-lg border border-status-failed p-3 text-sm text-status-failed">{{ error }}</p>
    <p v-if="notice" role="status" class="rounded-lg border border-border bg-panel p-3 text-sm">{{ notice }}</p>

    <div class="grid gap-4 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
      <div class="space-y-4">
        <section :class="CARD" aria-labelledby="vl-pl-h">
          <div class="flex items-center gap-2">
            <h2 id="vl-pl-h" class="text-base font-semibold">{{ t('voiceLab.profiles.title') }}</h2>
            <button type="button" :class="[BTN_PRIMARY, 'ms-auto']" @click="wizard = true">{{ t('voiceLab.profiles.new') }}</button>
          </div>
          <p v-if="!profiles" class="mt-2 text-sm text-text-dim" role="status">{{ t('common.loading') }}</p>
          <p v-else-if="!profiles.length" class="mt-2 text-sm text-text-dim">{{ t('voiceLab.profiles.none') }}</p>
          <ul v-else class="mt-3 space-y-2" data-testid="profile-list">
            <li v-for="p in profiles" :key="p.id">
              <button type="button" class="w-full rounded-lg border p-3 text-start hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus" :class="selected?.id === p.id ? 'border-accent1' : 'border-border'" :aria-pressed="selected?.id === p.id" @click="select(p.id)">
                <span class="block break-words font-medium">{{ p.deleted_at ? t('voiceLab.profiles.deletedName') : p.name }}</span>
                <span class="mt-0.5 block text-xs text-text-dim">{{ t(`voiceLab.profileStatus.${p.status}`, p.status) }} - {{ t(`voiceLab.enrollment.${p.enrollment}`, p.enrollment) }}</span>
              </button>
            </li>
          </ul>
        </section>
        <RuntimePanel :items="runtimes" :task-runtime="taskRuntime" :error="runtimeError" />
      </div>

      <div class="space-y-4">
        <EnrolWizard v-if="wizard" @created="created" @cancel="wizard = false" />
        <section v-else-if="!selected" :class="CARD"><p class="text-sm text-text-dim">{{ t('voiceLab.profiles.pick') }}</p></section>
        <template v-else>
          <section :class="CARD" aria-labelledby="vl-sel-h">
            <div class="flex flex-wrap items-center gap-2">
              <h2 id="vl-sel-h" class="break-words text-lg font-semibold">{{ selected.deleted_at ? t('voiceLab.profiles.deletedName') : selected.name }}</h2>
              <span class="rounded border border-border px-1.5 text-xs">{{ t(`voiceLab.profileStatus.${selected.status}`, selected.status) }}</span>
            </div>
            <dl class="mt-2 grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5 text-sm">
              <dt class="text-text-dim">{{ t('voiceLab.detail.consent') }}</dt>
              <dd>{{ selected.consent ? `${t(`voiceLab.kind.${selected.consent.kind}`)} - ${t(`voiceLab.consentStatus.${selected.consent.status}`, selected.consent.status)}` : '-' }} <span class="text-text-dim">(r{{ selected.consent_revision }})</span></dd>
              <dt class="text-text-dim">{{ t('voiceLab.detail.purposes') }}</dt>
              <dd>{{ selected.consent?.allowed_purposes.map((p) => t(`voiceLab.purpose.${p}`, p)).join(', ') || '-' }}</dd>
              <dt class="text-text-dim">{{ t('voiceLab.detail.commercial') }}</dt>
              <dd>{{ selected.consent?.commercial ? t('voiceLab.export.yes') : t('voiceLab.export.no') }}</dd>
              <dt class="text-text-dim">{{ t('voiceLab.detail.expires') }}</dt>
              <dd>{{ selected.consent?.expires_at ?? t('voiceLab.export.noExpiry') }}</dd>
            </dl>
            <div class="mt-3 flex flex-wrap gap-2">
              <button type="button" :class="BTN" @click="exportOpen = true">{{ t('voiceLab.export.open') }}</button>
              <button type="button" :class="BTN" :disabled="gone" @click="confirmError = ''; confirm = 'revoke'">{{ t('voiceLab.revoke.button') }}</button>
              <button type="button" :class="BTN" :disabled="!!selected.deleted_at" @click="confirmError = ''; confirm = 'delete'">{{ t('voiceLab.delete.button') }}</button>
            </div>
          </section>
          <ActivationPanel :profile="selected" :challenge-asset-id="challengeAsset" @changed="refresh" />
          <ChallengeRecorder v-if="selected.status !== 'active' && !gone" :profile="selected" @changed="refresh" @quality="setQuality" />
          <AssetList :profile="selected" :qualities="qualities" @changed="refresh" @quality="setQuality" />
          <ProfileSettings :profile="selected" @changed="refresh" />
        </template>
      </div>
    </div>

    <ConfirmDialog :open="confirm === 'revoke'" :title="t('voiceLab.revoke.title')" :body="t('voiceLab.revoke.body')" :confirm-label="t('voiceLab.revoke.confirm')" :busy="confirmBusy" :error="confirmError" @confirm="doConfirm" @cancel="confirm = null" />
    <ConfirmDialog :open="confirm === 'delete'" :title="t('voiceLab.delete.title')" :body="t('voiceLab.delete.body')" :confirm-label="t('voiceLab.delete.confirm')" :require-text="selected?.name" :busy="confirmBusy" :error="confirmError" @confirm="doConfirm" @cancel="confirm = null" />
    <ExportDialog v-if="selected" :open="exportOpen" :profile="selected" @close="exportOpen = false" @changed="refresh" />
  </div>
</template>
