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
import ArrangePanel from '../components/score/studio/ArrangePanel.vue'
import ClusterPanel from '../components/score/studio/ClusterPanel.vue'
import MetricsPanel from '../components/score/studio/MetricsPanel.vue'
import ExportPanel from '../components/score/studio/ExportPanel.vue'
import HitPanel from '../components/score/studio/HitPanel.vue'
import ImportPanel from '../components/score/studio/ImportPanel.vue'
import IntensityOverview from '../components/score/studio/IntensityOverview.vue'
import StretchPolicy from '../components/score/studio/StretchPolicy.vue'
import SyncCompare from '../components/score/studio/SyncCompare.vue'
import SyncSummary from '../components/score/studio/SyncSummary.vue'
import { chanceView, compareReports, policyRows } from '../components/score/studio/studioHits'
import StatusBanner from '../components/score/studio/StatusBanner.vue'
import PreviewPanel from '../components/score/studio/PreviewPanel.vue'
import TakePanel from '../components/score/studio/TakePanel.vue'
import VideoTimeline from '../components/score/studio/VideoTimeline.vue'
import UndoIcon from '../components/shared/icons/UndoIcon.vue'
import RedoIcon from '../components/shared/icons/RedoIcon.vue'
import { BTN, BTN_PRIMARY, CARD, FIELD } from '../components/score/studio/studioUi'
import { classFreezeState } from '../components/score/studio/studioHits'
import { PAGE_EDGES } from '../composables/pageEdges'

const { t } = useI18n()
const store = useVideoScoreStore()
const timeline = ref<InstanceType<typeof VideoTimeline> | null>(null)
const videoEl = computed(() => timeline.value?.video ?? null)
const cue = computed(() => store.selectedCue)
const busy = computed(() => store.busy !== '')
const ready = computed(() => !!store.project && !!store.cuesheet)
const hasTakes = computed(() => store.takes.length > 0)
const selectedHitId = ref<string | null>(null)
const hitInfo = computed(() => Object.fromEntries(store.hitRows.map((r) => [r.hit.id, { cls: r.cls, state: r.state }])))
const hitTimes = computed(() => Object.fromEntries((store.cuesheet?.hit_points ?? []).map((h) => [h.id, h.target_us])))
const policy = computed(() => policyRows(store.scoringConfig))
const cmp = computed(() => (store.baselineReport && store.syncReport
  ? compareReports(store.cuesheet, store.baselineReport, store.syncReport, store.band, store.fps) : null))
const sameReport = computed(() => !!store.baselineReport && !!store.syncReport && (store.baselineReport === store.syncReport
  || (!!store.baselineReport.arrangement_id && store.baselineReport.arrangement_id === store.syncReport.arrangement_id)))
// Unresolved mandatory hits as named by the measured report; used when a 409 body does not list them.
const fallbackIds = computed(() => store.syncSummary.unresolvedMandatory)

onMounted(async () => {
  await store.init()
  if (store.backend === 'ok') { await store.fetchProjects(); void store.loadScoringConfig() }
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
  if (id) { store.asset = null; store.scenes = null; store.syncReport = null; store.baselineReport = null; store.correction = null; store.resetArrangement(); selectedHitId.value = null; await store.loadProject(id) }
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

      <div v-if="store.asset && store.asset.status === 'ready' && store.scenes" class="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-[minmax(0,1fr)_28rem]">
        <div class="min-w-0 space-y-4">
          <VideoTimeline ref="timeline" :asset="store.asset" :scenes="store.scenes.scenes" :dialogue="store.scenes.dialogue_regions" :cuesheet="store.cuesheet" :selected-cue-id="store.selectedCueId" :playhead-us="store.playheadUs" :heuristic="store.scenes.scenes.every((s) => !s.vlm_model || s.vlm_model === 'none')" :hit-info="hitInfo" @time="store.setPlayhead($event)" @select="store.select($event)" @move-hit="(id, us) => store.updateHit(id, { target_us: us })" @add-hit="addHitAtPlayhead" />
          <IntensityOverview v-if="ready" :visual="store.scenes.visual_curve" :target="store.targetCurve" :music="null" :rows="store.hitRows" :duration-us="store.durationUs" />
          <CurveEditor v-if="ready" :target="store.targetCurve" :visual="store.scenes.visual_curve" :duration-us="store.durationUs" :playhead-us="store.playheadUs" :disabled="busy" @commit="(v, hz) => store.setTargetCurve(v, hz)" />
          <CueTable v-if="store.cuesheet" :cuesheet="store.cuesheet" :selected-id="store.selectedCueId" :playhead-us="store.playheadUs" :video-duration-us="store.asset.duration_us" :busy="busy" @select="store.select($event); " @update="(id, p) => store.updateCue(id, p)" @move="(id, s, e) => store.moveCue(id, s, e)" @split="(id, at) => store.splitCue(id, at)" @merge="(id, w) => store.mergeCue(id, w)" @add="(s, e) => store.addCue(s, e)" @remove="store.deleteCue($event)" @regenerate="(id) => { store.select(id); store.regenerate(id) }" />
          <ArrangePanel v-if="ready" :project-id="store.project!.id" :mode="store.mode" :busy="busy" :planning="store.planning" :preflight="store.preflight" :preflight-current="store.preflightCurrent" :opts="store.arrangeOpts" :job="store.arrangeJob" :rec="store.arrangementRec" :gate="store.arrangementGate" :gpu="store.gpuUse" :accent="store.accentSource" :refused="store.arrangeRefused" :available="store.arrangement" :hit-times="hitTimes" @plan="store.planArrangement()" @arrange="store.startArrange($event)" @dismiss="store.dismissArrangeJob()" />
          <MetricsPanel v-if="store.arrangementRec" :aggregates="store.arrangementRec.report.aggregates ?? null" :hit-times="hitTimes" />
        </div>
        <div v-if="ready" class="min-w-0 space-y-4">
          <CreativeControls :mode="store.mode" :settings="store.project!.settings" :busy="busy" @mode="store.switchMode($event)" @settings="store.updateSettings($event)" @draft="(p, l) => store.draft(p, l)" />
          <template v-if="cue && store.cuesheet">
            <CueInspector :cue="cue" :cuesheet="store.cuesheet" :playhead-us="store.playheadUs" :busy="busy" @update="store.updateCue(cue.id, $event)" @add-hit="store.addHit(cue.id, $event)" @update-hit="(id, p) => store.updateHit(id, p)" @remove-hit="store.removeHit($event)" @classify-hit="(id, c) => store.setHitClass(id, c)" />
            <TakePanel :project-id="store.project!.id" :cue="cue" :takes="store.takesOf(cue.id)" :video="videoEl" :busy="busy" :generating="store.generating" @generate="store.generate('cues', [cue.id])" @regenerate="store.regenerate(cue.id, $event)" @select="store.chooseTake($event, cue.id)" />
          </template>
          <p v-else :class="[CARD, 'text-sm text-text-dim']">{{ t('scoreStudio.inspector.pick') }}</p>
          <PreviewPanel :project-id="store.project!.id" :video="videoEl" :dialogue="store.scenes.dialogue_regions" :duration-us="store.asset.duration_us" :has-takes="hasTakes" :busy="busy" />
          <ExportPanel :capabilities="store.capabilities" :export-state="store.exportState" :busy="busy" :ready="ready" :has-takes="hasTakes" :conflict="store.exportConflict" :fallback-ids="fallbackIds" :hit-times="hitTimes" :gate="store.arrangementGate" :freeze-bad="classFreezeState(store.arrangementRec?.report.class_freeze) === 'bad' || !!store.arrangementGate?.class_freeze_violation?.length" @export="store.exportAll($event)" @accept="(ids, author) => store.exportAcceptingUnresolved(ids, author)" @cancel-gate="store.dismissExportConflict()" />
        </div>
      </div>
      <div v-if="ready && store.asset && store.asset.status === 'ready' && store.scenes" class="grid grid-cols-[minmax(0,1fr)] items-start gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <ClusterPanel class="xl:col-span-2" v-if="store.arrangementRec" :clusters="store.arrangementRec.report.clusters" :freeze="store.arrangementRec.report.class_freeze" :policy="store.arrangementRec.report.cluster_policy" :pending="store.arrangeOpts.cluster_treatments ?? {}" :busy="busy" @select="(id, tr) => store.setClusterTreatment(id, tr)" />
        <HitPanel :rows="store.hitRows" :band="store.band" :selected-id="selectedHitId" :busy="busy" :correction="store.correction" :arrangement="store.arrangement" :mode="store.mode" @select="selectedHitId = $event" @classify="(id, c) => store.setHitClass(id, c)" @correct="(id, st) => store.requestCorrection(id, st)" @dismiss="store.dismissCorrection()" />
        <SyncSummary :rule="store.arrangementRec?.report.aggregates?.honoured_rule ?? null" :chance="chanceView(store.arrangementRec?.report.chance_level)" :report="store.syncReport" :summary="store.syncSummary" :band="store.band" :has-baseline="!!store.baselineReport" :busy="busy" @load="store.refreshMeasured()" @pin="store.pinBaseline()" @unpin="store.clearBaseline()" />
        <SyncCompare :cmp="cmp" :same="sameReport" />
        <StretchPolicy :rows="policy" :current="store.mode" :hash="store.scoringConfig?.config_hash ?? ''" />
      </div>
    </template>

    <AttestationDialog :open="store.attestFor !== null" :purpose="store.attestFor" @confirm="store.confirmAttestation($event)" @cancel="store.cancelAttestation()" />
  </div>
</template>
