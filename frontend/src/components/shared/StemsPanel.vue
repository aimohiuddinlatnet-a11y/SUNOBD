<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import * as stemsApi from '../../api/stems'
import type { StemsStatus } from '../../api/stems'
import * as projectsApi from '../../api/projects'
import { decodeStem, defaultChannelSettings, defaultMasterSettings } from '../../audio/mixerEngine'
import type { TimelineProject, TimelineLane, Clip } from '../../audio/timelineTypes'
import WaveformPlayer from './WaveformPlayer.vue'
import NotInstalled from './NotInstalled.vue'
import { useFeaturesStore } from '../../stores/features'
import type { ModelId } from '../../types'

/** `bpm`: the track's known tempo (utils/bpmFromText trackBpm), as "Open in the editor" from the library uses it. */
const props = defineProps<{ trackId: number; title: string; lyrics: string; model: ModelId; bpm?: number | null }>()
const { t } = useI18n()
/** Without Demucs a new separation cannot run; stems already made still play, download and open. */
const features = useFeaturesStore()

const router = useRouter()
const openingEditor = ref(false)

const STEM_ORDER = ['vocals', 'instrumental', 'drums', 'bass', 'guitar', 'piano', 'other'] as const
/** The stems that open as editor lanes: the separated ones (the instrumental is their sum and would double them). */
const LANE_STEMS = STEM_ORDER.filter((n) => n !== 'instrumental')
const STEM_LABELS = computed<Record<string, string>>(() => ({
  vocals: t('library.stems.vocals'),
  drums: t('library.stems.drums'),
  bass: t('library.stems.bass'),
  other: t('library.stems.other'),
  instrumental: t('stemsPanel.instrumental'),
  guitar: t('stemsPanel.guitar'),
  piano: t('stemsPanel.piano'),
}))

const status = ref<StemsStatus['status']>('idle')
const error = ref<string | null>(null)
const stemUrls = ref<Record<string, string> | null>(null)
const expanded = ref(true)
const quality = ref<stemsApi.StemQuality>('quick')
const info = ref<StemsStatus | null>(null)
const remainderTarget = ref('')
const remainderBusy = ref(false)
const remainderResult = ref<stemsApi.RemainderResult | null>(null)
const qualityOptions = computed(() => (['quick', 'advanced', 'sixstem'] as const).map((q) => ({
  id: q,
  available: q === 'quick' || info.value?.qualities?.[q]?.available === true,
  model: info.value?.qualities?.[q]?.model ?? '',
})))
const separated = computed(() => STEM_ORDER.filter((n) => n !== 'instrumental' && stemUrls.value?.[n]))

let pollTimer: ReturnType<typeof setTimeout> | null = null

function applyStatus(s: StemsStatus) {
  status.value = s.status
  error.value = s.error
  stemUrls.value = s.stems
  info.value = s
}

function clearPoll() {
  if (pollTimer != null) {
    clearTimeout(pollTimer)
    pollTimer = null
  }
}

function schedulePoll() {
  clearPoll()
  pollTimer = setTimeout(async () => {
    try {
      applyStatus(await stemsApi.getSeparationStatus(props.trackId))
    } catch {
      // transient network error - keep polling on the same schedule
    }
    if (status.value === 'queued' || status.value === 'running') schedulePoll()
  }, 2000)
}

async function start(force = false) {
  try {
    applyStatus(await stemsApi.startSeparation(props.trackId, force, quality.value))
    expanded.value = true
  } catch (e) {
    status.value = 'failed'
    error.value = e instanceof Error ? e.message : String(e)
    return
  }
  schedulePoll()
}

async function cancel() {
  clearPoll()
  applyStatus(await stemsApi.cancelSeparation(props.trackId))
}

async function removeStems() {
  if (!window.confirm(t('stemsPanel.confirmDelete'))) return
  await stemsApi.deleteStems(props.trackId)
  status.value = 'idle'
  error.value = null
  stemUrls.value = null
}

/** `?download=true`: the backend answers with a WAV carrying title/comment tags, a descriptive file name and X-Sample-Rate. */
function download(name: string, url: string) {
  const a = document.createElement('a')
  a.href = `${url}${url.includes('?') ? '&' : '?'}download=true`
  a.download = `${name}_${props.trackId}.wav`
  a.click()
}

async function makeRemainder() {
  if (!remainderTarget.value) return
  remainderBusy.value = true
  error.value = null
  try {
    remainderResult.value = await stemsApi.makeRemainder(props.trackId, remainderTarget.value)
    applyStatus(await stemsApi.getSeparationStatus(props.trackId))
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    remainderBusy.value = false
  }
}

async function openInEditor() {
  if (!stemUrls.value) return
  openingEditor.value = true
  error.value = null
  try {
    // the track's tempo when it is known, as views/library/openInEditor.ts does; 120 otherwise
    const bpm = props.bpm || 120
    const lanes: TimelineLane[] = []
    for (const name of LANE_STEMS) {
      if (stemUrls.value[name]) {
        const buffer = await decodeStem(stemUrls.value[name])
        const clip: Clip = {
          id: crypto.randomUUID(),
          sourceUrl: stemUrls.value[name],
          sourceLabel: `${props.title} — ${STEM_LABELS.value[name]}`,
          timelineStart: 0,
          trimStart: 0,
          trimEnd: buffer.duration,
          originalBpm: bpm,
        }
        lanes.push({
          id: crypto.randomUUID(),
          name: STEM_LABELS.value[name],
          settings: defaultChannelSettings(),
          clips: [clip],
        })
      }
    }
    const project: TimelineProject = {
      version: 1,
      lanes,
      master: defaultMasterSettings(),
      pxPerSecond: 40,
      bpm,
      snapEnabled: false,
    }
    const created = await projectsApi.createProject(props.title, project)
    await router.push(`/editor/${created.id}`)
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    openingEditor.value = false
  }
}

onMounted(async () => {
  try {
    applyStatus(await stemsApi.getSeparationStatus(props.trackId))
    if (status.value === 'queued' || status.value === 'running') schedulePoll()
  } catch {
    status.value = 'idle'
  }
})
onBeforeUnmount(clearPoll)
</script>

<template>
  <div class="rounded-lg border border-border bg-panel-2">
    <button
      type="button"
      class="flex w-full items-start justify-between gap-3 px-3 py-2.5 text-start"
      :aria-expanded="expanded"
      @click="expanded = !expanded"
    >
      <span class="min-w-0">
        <span class="block text-sm font-semibold text-text">{{ t('stemsPanel.title') }}</span>
        <span class="mt-0.5 block text-xs text-text-dim">{{ t('stemsPanel.hint') }}</span>
      </span>
      <span class="mt-1 shrink-0 text-text-dim" :class="!expanded && 'rtl:-scale-x-100'" aria-hidden="true">{{ expanded ? '▾' : '▸' }}</span>
    </button>

    <div v-if="expanded" class="space-y-2 border-t border-border/60 p-3">
      <NotInstalled v-if="!features.has('demucs') && (status === 'idle' || status === 'failed' || status === 'cancelled')" feature="demucs" compact />
      <div v-else-if="status === 'idle' || status === 'failed' || status === 'cancelled'" class="space-y-1.5">
        <label class="flex items-center gap-2 text-xs text-text-dim">{{ t('stemsPanel.quality') }}
          <select v-model="quality" data-testid="stems-quality" class="rounded border border-border bg-panel px-1.5 py-0.5 text-text">
            <option v-for="o in qualityOptions" :key="o.id" :value="o.id" :disabled="!o.available">
              {{ t('stemsPanel.q.' + o.id) }}{{ o.available ? '' : ' - ' + t('stemsPanel.needsWeights') }}
            </option>
          </select>
        </label>
        <button type="button" class="accent-gradient rounded-lg px-2.5 py-1 text-xs font-medium text-white" @click="start(false)">
          {{ t('stemsPanel.split') }}
        </button>
        <p class="text-[11px] text-text-dim">{{ t('stemsPanel.noTwelve') }}</p>
      </div>

      <div v-else-if="status === 'queued' || status === 'running'" class="space-y-1">
        <div class="h-2 w-full overflow-hidden rounded-full bg-panel">
          <div class="h-full w-3/5 accent-gradient animate-pulse"></div>
        </div>
        <div class="flex items-center gap-2 text-xs text-text-dim">
          <span>{{ status === 'queued' ? t('stemsPanel.queued') : t('stemsPanel.running') }}</span>
          <button type="button" class="text-text-dim hover:text-status-failed" @click="cancel">{{ t('stemsPanel.cancel') }}</button>
        </div>
      </div>

      <div v-if="status === 'failed' && error" class="rounded-lg bg-status-failed/10 p-2 text-xs text-status-failed">{{ error }}</div>
      <div v-if="status === 'cancelled'" class="rounded-lg bg-panel p-2 text-xs text-text-dim">{{ t('stemsPanel.cancelled') }}</div>

      <div v-if="status === 'done' && stemUrls" class="space-y-1.5">
        <p v-if="info?.taxonomy" class="text-[11px] text-text-dim" data-testid="stems-taxonomy">{{ t('stemsPanel.taxonomy', { n: separated.length, model: info.model ?? '', names: separated.map((n) => STEM_LABELS[n]).join(', ') }) }}</p>
        <div v-for="name in STEM_ORDER.filter((n) => stemUrls?.[n])" :key="name" class="space-y-1 rounded-lg border border-border/60 bg-panel p-2">
          <p class="text-xs text-text-dim">{{ STEM_LABELS[name] }}</p>
          <WaveformPlayer compact :src="stemUrls[name]" />
          <button type="button" class="text-xs text-accent1 hover:underline" @click="download(name, stemUrls![name])">{{ t('stemsPanel.download') }}</button>
        </div>
        <div v-if="info?.leakage_note" class="space-y-0.5 rounded-lg border border-border/60 bg-panel p-2 text-[11px] text-text-dim" data-testid="stems-leakage">
          <p>{{ info.leakage_note }}</p>
          <p v-if="info.qc?.null_test">{{ t('stemsPanel.nullTest', { db: info.qc.null_test.residual_db, ms: info.qc.null_test.lag_ms }) }}</p>
          <p v-if="info.qc?.leakage">{{ t('stemsPanel.leakage', { corr: info.qc.leakage.vocal_instrumental_correlation, share: Math.round(info.qc.leakage.vocal_energy_share * 100) }) }}</p>
        </div>
        <div class="space-y-1 rounded-lg border border-border/60 bg-panel p-2">
          <p class="text-xs text-text-dim">{{ t('stemsPanel.remainderTitle') }}</p>
          <div class="flex items-center gap-2">
            <select v-model="remainderTarget" data-testid="remainder-target" class="rounded border border-border bg-panel-2 px-1.5 py-0.5 text-xs">
              <option value="">{{ t('stemsPanel.remainderPick') }}</option>
              <option v-for="n in separated" :key="n" :value="n">{{ STEM_LABELS[n] }}</option>
            </select>
            <button type="button" data-testid="remainder-make" class="rounded-lg border border-border px-2 py-0.5 text-xs" :disabled="!remainderTarget || remainderBusy" @click="makeRemainder">{{ remainderBusy ? '...' : t('stemsPanel.remainderMake') }}</button>
          </div>
          <p v-if="remainderResult" class="text-[11px] text-text-dim" data-testid="remainder-qc">{{ t('stemsPanel.remainderQc', { target: STEM_LABELS[remainderResult.qc.target] ?? remainderResult.qc.target, leak: remainderResult.qc.leakage_correlation, sum: remainderResult.qc.check_sum_db, lag: remainderResult.qc.lag_ms }) }}</p>
        </div>
        <div v-for="name in Object.keys(stemUrls).filter((n) => n.startsWith('remainder_'))" :key="name" class="space-y-1 rounded-lg border border-border/60 bg-panel p-2">
          <p class="text-xs text-text-dim">{{ t('stemsPanel.remainderOf', { stem: STEM_LABELS[name.slice(10)] ?? name.slice(10) }) }}</p>
          <WaveformPlayer compact :src="stemUrls[name]" />
          <button type="button" class="text-xs text-accent1 hover:underline" @click="download(name, stemUrls![name])">{{ t('stemsPanel.download') }}</button>
        </div>
        <p class="text-[11px] text-text-dim">{{ t('stemsPanel.rateNote') }}</p>
        <div class="flex gap-2">
          <button v-if="features.has('demucs')" type="button" class="accent-gradient rounded-lg px-2.5 py-1 text-xs font-medium text-white" @click="start(true)">{{ t('stemsPanel.recreate') }}</button>
          <button type="button" class="rounded-lg border border-border px-2.5 py-1 text-xs font-medium text-text" :disabled="openingEditor" @click="openInEditor">
            {{ openingEditor ? '...' : t('mixer.openInEditor') }}
          </button>
          <button type="button" class="rounded-lg border border-status-failed/40 px-2.5 py-1 text-xs font-medium text-status-failed" @click="removeStems">{{ t('stemsPanel.delete') }}</button>
        </div>
      </div>
    </div>
  </div>
</template>
