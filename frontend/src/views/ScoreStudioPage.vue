<script setup lang="ts">
// Score Studio: import a video, shape the intensity and the cue sheet, generate and audition takes, export.
// Every number on this page comes from the backend; when it is unreachable the page says so and shows nothing else.
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useVideoScoreStore } from '../stores/videoScore'
import AttestationDialog from '../components/score/studio/AttestationDialog.vue'
import CreativeControls from '../components/score/studio/CreativeControls.vue'
import CueInspector from '../components/score/studio/CueInspector.vue'
import CueTable from '../components/score/studio/CueTable.vue'
import CurveEditor from '../components/score/studio/CurveEditor.vue'
import ExportPanel from '../components/score/studio/ExportPanel.vue'
import ImportPanel from '../components/score/studio/ImportPanel.vue'
import StatusBanner from '../components/score/studio/StatusBanner.vue'
import TakePanel from '../components/score/studio/TakePanel.vue'
import VideoTimeline from '../components/score/studio/VideoTimeline.vue'
import UndoIcon from '../components/shared/icons/UndoIcon.vue'
import RedoIcon from '../components/shared/icons/RedoIcon.vue'
import { BTN, BTN_PRIMARY, CARD, FIELD } from '../components/score/studio/studioUi'
import { PAGE_EDGES } from '../composables/pageEdges'

const { t } = useI18n()
const store = useVideoScoreStore()
const timeline = ref<InstanceType<typeof VideoTimeline> | null>(null)
const videoEl = computed(() => timeline.value?.video ?? null)
const cue = computed(() => store.selectedCue)
const busy = computed(() => store.busy !== '')
const ready = computed(() => !!store.project && !!store.cuesheet)
const hasTakes = computed(() => store.takes.length > 0)

onMounted(async () => {
  await store.init()
  if (store.backend === 'ok') await store.fetchProjects()
})
onBeforeUnmount(() => store.stopPolling())

async function retry() {
  await store.init()
  if (store.backend === 'ok') await store.fetchProjects()
}
function addHitAtPlayhead() {
  const c = store.cues.find((x) => store.playheadUs >= x.start_us && store.playheadUs < x.end_us)
  if (c) { store.select(c.id); void store.addHit(c.id, store.playheadUs) }
}
async function openProject(e: Event) {
  const id = (e.target as HTMLSelectElement).value
  if (id) { store.asset = null; store.scenes = null; await store.loadProject(id) }
}
</script>

<template>
  <div class="mx-auto w-full space-y-4 py-4" :class="PAGE_EDGES">
    <header class="flex flex-wrap items-center gap-2">
      <h1 class="text-xl font-semibold">{{ t('scoreStudio.title') }}</h1>
      <p class="basis-full text-sm text-text-dim sm:basis-auto">{{ t('scoreStudio.subtitle') }}</p>
      <div v-if="ready" class="ms-auto flex flex-wrap items-center gap-2">
        <button type="button" :class="BTN" :disabled="busy" @click="store.undo()"><UndoIcon class="h-4 w-4" />{{ t('scoreStudio.undo') }}</button>
        <button type="button" :class="BTN" :disabled="busy || !store.redoAvailable" @click="store.redo()"><RedoIcon class="h-4 w-4" />{{ t('scoreStudio.redo') }}</button>
        <button type="button" :class="BTN_PRIMARY" :disabled="busy || store.generating || !store.cues.length" @click="store.generate('all')">{{ t('scoreStudio.takes.generateScore') }}</button>
      </div>
    </header>

    <StatusBanner :backend="store.backend" :error="store.error" :notice="store.notice" :capabilities="store.capabilities" @retry="retry" @dismiss="store.clearError()" />

    <template v-if="store.backend === 'ok' || store.asset">
      <div class="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <ImportPanel v-model:use-vlm="store.useVlm" :busy="store.busy === 'upload' || store.busy === 'ingest' || store.busy === 'analyze' ? store.busy : ''" :attested="store.attested" :capabilities="store.capabilities" :disabled="busy" @pick="store.importVideo($event)" />
        <section v-if="store.projects.length" :class="CARD" aria-labelledby="vs-open-h">
          <h2 id="vs-open-h" class="text-base font-semibold">{{ t('scoreStudio.open.title') }}</h2>
          <label class="sr-only" for="vs-open">{{ t('scoreStudio.open.title') }}</label>
          <select id="vs-open" :class="[FIELD, 'mt-2']" :value="store.project?.id ?? ''" :disabled="busy" @change="openProject">
            <option value="">{{ t('scoreStudio.open.pick') }}</option>
            <option v-for="p in store.projects" :key="p.id" :value="p.id">{{ p.name }} ({{ t(`scoreStudio.mode.${p.mode}`) }})</option>
          </select>
        </section>
        <section v-else :class="CARD">
          <h2 class="text-base font-semibold">{{ t('scoreStudio.open.title') }}</h2>
          <p class="mt-1 text-sm text-text-dim">{{ t('scoreStudio.open.none') }}</p>
        </section>
      </div>

      <p v-if="!store.asset && !busy" class="rounded-xl border border-dashed border-border p-8 text-center text-sm text-text-dim">{{ t('scoreStudio.empty') }}</p>

      <div v-if="store.asset && store.asset.status === 'ready' && store.scenes" class="grid gap-4 xl:grid-cols-[minmax(0,1fr)_28rem]">
        <div class="min-w-0 space-y-4">
          <VideoTimeline ref="timeline" :asset="store.asset" :scenes="store.scenes.scenes" :dialogue="store.scenes.dialogue_regions" :cuesheet="store.cuesheet" :selected-cue-id="store.selectedCueId" :playhead-us="store.playheadUs" :heuristic="store.scenes.scenes.every((s) => !s.vlm_model || s.vlm_model === 'none')" @time="store.setPlayhead($event)" @select="store.select($event)" @move-hit="(id, us) => store.updateHit(id, { target_us: us })" @add-hit="addHitAtPlayhead" />
          <CurveEditor v-if="ready" :target="store.targetCurve" :visual="store.scenes.visual_curve" :duration-us="store.durationUs" :playhead-us="store.playheadUs" :disabled="busy" @commit="(v, hz) => store.setTargetCurve(v, hz)" />
          <CueTable v-if="store.cuesheet" :cuesheet="store.cuesheet" :selected-id="store.selectedCueId" :playhead-us="store.playheadUs" :video-duration-us="store.asset.duration_us" :busy="busy" @select="store.select($event); " @update="(id, p) => store.updateCue(id, p)" @move="(id, s, e) => store.moveCue(id, s, e)" @split="(id, at) => store.splitCue(id, at)" @merge="(id, w) => store.mergeCue(id, w)" @add="(s, e) => store.addCue(s, e)" @remove="store.deleteCue($event)" @regenerate="(id) => { store.select(id); store.regenerate(id) }" />
        </div>
        <div v-if="ready" class="min-w-0 space-y-4">
          <CreativeControls :mode="store.mode" :settings="store.project!.settings" :busy="busy" @mode="store.switchMode($event)" @settings="store.updateSettings($event)" @draft="(p, l) => store.draft(p, l)" />
          <template v-if="cue && store.cuesheet">
            <CueInspector :cue="cue" :cuesheet="store.cuesheet" :playhead-us="store.playheadUs" :busy="busy" @update="store.updateCue(cue.id, $event)" @add-hit="store.addHit(cue.id, $event)" @update-hit="(id, p) => store.updateHit(id, p)" @remove-hit="store.removeHit($event)" />
            <TakePanel :project-id="store.project!.id" :cue="cue" :takes="store.takesOf(cue.id)" :video="videoEl" :busy="busy" :generating="store.generating" @generate="store.generate('cues', [cue.id])" @regenerate="store.regenerate(cue.id, $event)" @select="store.chooseTake($event, cue.id)" />
          </template>
          <p v-else :class="[CARD, 'text-sm text-text-dim']">{{ t('scoreStudio.inspector.pick') }}</p>
          <section :class="CARD" :aria-label="t('scoreStudio.sync.title')">
            <div class="flex items-center gap-2"><h3 class="text-sm font-semibold">{{ t('scoreStudio.sync.title') }}</h3><button type="button" :class="[BTN, 'ms-auto']" :disabled="busy" @click="store.loadSyncReport()">{{ t('scoreStudio.sync.load') }}</button></div>
            <p v-if="!store.syncReport" class="mt-2 text-sm text-text-dim">{{ t('scoreStudio.sync.none') }}</p>
            <table v-else-if="store.syncReport.hits?.length" class="mt-2 w-full text-sm">
              <thead class="text-xs text-text-dim"><tr><th class="text-start font-medium" scope="col">{{ t('scoreStudio.sync.hit') }}</th><th class="text-end font-medium" scope="col">{{ t('scoreStudio.sync.target') }}</th><th class="text-end font-medium" scope="col">{{ t('scoreStudio.sync.achieved') }}</th><th class="text-end font-medium" scope="col">{{ t('scoreStudio.sync.error') }}</th></tr></thead>
              <tbody><tr v-for="h in store.syncReport.hits" :key="h.hit_id"><td class="truncate">{{ h.hit_id }}</td><td class="text-end tabular-nums">{{ h.target_us }}</td><td class="text-end tabular-nums">{{ h.achieved_us ?? '-' }}</td><td class="text-end tabular-nums">{{ h.error_ms === null ? '-' : Math.round(h.error_ms) + ' ms' }}</td></tr></tbody>
            </table>
            <p v-else class="mt-2 text-sm text-text-dim">{{ t('scoreStudio.sync.empty') }}</p>
          </section>
          <ExportPanel :capabilities="store.capabilities" :export-state="store.exportState" :busy="busy" :ready="ready" :has-takes="hasTakes" @export="store.exportAll($event)" />
        </div>
      </div>
    </template>

    <AttestationDialog :open="store.attestFor !== null" :purpose="store.attestFor" @confirm="store.confirmAttestation($event)" @cancel="store.cancelAttestation()" />
  </div>
</template>
