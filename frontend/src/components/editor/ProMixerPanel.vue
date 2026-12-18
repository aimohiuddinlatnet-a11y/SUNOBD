<script setup lang="ts">
// Pro mixer panel (module 10): gate, sidechain compressor, insert order and bypass, buses and sends, master limiter,
// loudness / true-peak meter, a user impulse response for the reverb and mixer presets. Everything is stored in
// `project.proMix` (audio/mixPro/proMix.ts), so it saves, undoes and exports with the project.
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import { defaultChannelSettings, defaultMasterSettings } from '../../audio/mixerEngine'
import { getSharedAudioCtx } from '../../composables/audioPlayback'
import { normalizeProState } from '../../audio/mixPro/proMixGraph'
import type { LaneGr, MasterMeter } from '../../audio/mixPro/proMixGraph'
import {
  INSERT_STAGES, MASTER_ROUTE, MAX_BUSES, defaultLanePro, deletePreset, freshBusId, listPresets, makePreset, parsePreset, planPresetApply, PresetError, sanitizeSettings, savePreset,
} from '../../audio/mixPro/proMix'
import type { BypassKey, InsertStage, LaneProState, MixPreset, ProMixState } from '../../audio/mixPro/proMix'
import { ImpulseError, decodeImpulse, storeImpulseBytes } from '../../audio/mixPro/userImpulse'
import ProSlider from './ProSlider.vue'

const props = defineProps<{
  engine: {
    setProMeter(on: boolean, onMeter?: (m: MasterMeter) => void, onGr?: (laneId: string, gr: LaneGr) => void): void
    resetProMeter(): void
  }
}>()
const { t } = useI18n()
const store = useEditorStore()

const open = ref(false)
const meter = ref<MasterMeter | null>(null)
const grByLane = ref<Record<string, LaneGr>>({})
const notice = ref<{ kind: 'ok' | 'error'; text: string } | null>(null)

const laneIds = computed(() => store.project.lanes.map((l) => l.id))
const pro = computed<ProMixState>(() => normalizeProState(store.project.proMix, laneIds.value))
const lane = computed(() => store.project.lanes.find((l) => l.id === store.selectedLaneId) ?? null)
const lp = computed<LaneProState>(() => (lane.value && pro.value.lanes[lane.value.id]) || defaultLanePro())
const otherLanes = computed(() => store.project.lanes.filter((l) => l.id !== lane.value?.id))

/** Changes the state and records it: `commit` false while a slider moves, one undo step when it is released. */
function edit(mutate: (s: ProMixState) => void, commit = true): void {
  const s = normalizeProState(store.project.proMix, laneIds.value)
  mutate(s)
  store.project.proMix = normalizeProState(s, laneIds.value)
  if (commit) store.commitSnapshot()
  else store.markDirty()
}
function editLane(mutate: (l: LaneProState) => void, commit = true): void {
  const id = lane.value?.id
  if (!id) return
  edit((s) => { mutate((s.lanes[id] ??= defaultLanePro())) }, commit)
}
const commit = (): void => store.commitSnapshot()

// ---- the meter runs only while the panel is open ----
watch(open, (on) => {
  props.engine.setProMeter(on, (m) => { meter.value = m }, (id, gr) => { grByLane.value = { ...grByLane.value, [id]: gr } })
  if (!on) meter.value = null
})
onBeforeUnmount(() => props.engine.setProMeter(false))

const meterPct = (db: number): number => Math.max(0, Math.min(100, ((db + 60) / 60) * 100))
const fmt = (v: number | undefined, d = 1): string => (v === undefined || !Number.isFinite(v) || v < -200 ? '-inf' : v.toFixed(d))
const grText = computed(() => {
  const g = lane.value ? grByLane.value[lane.value.id] : null
  return g ? { gate: fmt(g.gate), comp: fmt(g.comp) } : null
})

// ---- inserts ----
function move(stage: InsertStage, by: -1 | 1): void {
  editLane((l) => {
    const i = l.insertOrder.indexOf(stage), j = i + by
    if (i < 0 || j < 0 || j >= l.insertOrder.length) return
    ;[l.insertOrder[i], l.insertOrder[j]] = [l.insertOrder[j], l.insertOrder[i]]
  })
}
function setBypass(key: BypassKey, on: boolean): void {
  editLane((l) => { if (on) l.bypass[key] = true; else delete l.bypass[key] })
}

// ---- buses ----
function addBus(): void {
  edit((s) => {
    if (s.buses.length >= MAX_BUSES) return
    s.buses.push({ id: freshBusId(s, laneIds.value), name: t('mixPro.busDefault', { n: s.buses.length + 1 }), settings: defaultChannelSettings() })
  })
}
const sendOf = (busId: string): number => lp.value.sends.find((s) => s.busId === busId)?.level ?? 0
function setSend(busId: string, level: number, doCommit: boolean): void {
  editLane((l) => {
    l.sends = l.sends.filter((s) => s.busId !== busId)
    if (level > 0) l.sends.push({ busId, level })
  }, doCommit)
}

/** A picked file's bytes / text (also where File.arrayBuffer() or text() are missing). */
function readBytes(file: File): Promise<ArrayBuffer> {
  if (typeof file.arrayBuffer === 'function') return file.arrayBuffer()
  return new Promise((resolve, reject) => { const r = new FileReader(); r.onload = () => resolve(r.result as ArrayBuffer); r.onerror = () => reject(r.error); r.readAsArrayBuffer(file) })
}
async function readText(file: File): Promise<string> {
  return new TextDecoder().decode(await readBytes(file))
}

// ---- user impulse response ----
async function pickImpulse(e: Event): Promise<void> {
  const input = e.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  notice.value = null
  try {
    if (file.size > 8 * 1024 * 1024) throw new ImpulseError('too_large', 'too large')
    const bytes = await readBytes(file)
    let rate = 48000
    try { rate = getSharedAudioCtx().sampleRate } catch { /* no AudioContext: the sniff checks still run */ }
    const d = await decodeImpulse(bytes, file.name, rate)
    await storeImpulseBytes(d.ref.sha256, bytes)
    edit((s) => { s.ir = d.ref })
    notice.value = { kind: 'ok', text: t('mixPro.ir.loaded', { name: d.ref.name, sec: d.ref.durationSec.toFixed(2) }) }
  } catch (err) {
    const code = err instanceof ImpulseError ? err.code : 'decode_failed'
    notice.value = { kind: 'error', text: t(`mixPro.ir.err.${code}`) }
  }
}

// ---- presets ----
const presetName = ref('')
const presetSel = ref('')
const kv = (): Storage | null => { try { return window.localStorage } catch { return null } }
const presets = ref<MixPreset[]>(listPresets(kv(), defaultChannelSettings, defaultMasterSettings, sanitizeSettings))
function savePresetNow(): void {
  const store0 = kv()
  if (!store0) { notice.value = { kind: 'error', text: t('mixPro.preset.noStorage') }; return }
  try {
    const p = makePreset(presetName.value, store.project.lanes, store.project.master, store.project.proMix ? pro.value : null)
    presets.value = savePreset(store0, presets.value, p)
    presetSel.value = p.name
    notice.value = { kind: 'ok', text: t('mixPro.preset.saved', { name: p.name }) }
  } catch (err) {
    notice.value = { kind: 'error', text: err instanceof PresetError ? t('mixPro.preset.needName') : t('mixPro.preset.noStorage') }
  }
}
function applyPreset(p: MixPreset): void {
  const plan = planPresetApply(p, store.project.lanes, defaultChannelSettings, sanitizeSettings)
  for (const l of plan.lanes) { const lane0 = store.project.lanes.find((x) => x.id === l.id); if (lane0) lane0.settings = l.settings }
  store.project.master = { ...defaultMasterSettings(), ...plan.master }
  if (plan.pro) store.project.proMix = plan.pro
  store.commitSnapshot()
  notice.value = { kind: 'ok', text: t('mixPro.preset.applied', { name: p.name, matched: plan.matched, unmatched: plan.unmatched }) }
}
function loadPresetNow(): void {
  const p = presets.value.find((x) => x.name === presetSel.value)
  if (p) applyPreset(p)
}
function deletePresetNow(): void {
  const store0 = kv()
  if (store0 && presetSel.value) { presets.value = deletePreset(store0, presets.value, presetSel.value); presetSel.value = '' }
}
function exportPreset(): void {
  const p = presets.value.find((x) => x.name === presetSel.value)
  if (!p) return
  const url = URL.createObjectURL(new Blob([JSON.stringify(p, null, 1)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = `${p.name.replace(/[^\p{L}\p{N}_-]+/gu, '_')}.l23mix.json`
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
async function importPreset(e: Event): Promise<void> {
  const input = e.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  try {
    const p = parsePreset(await readText(file), defaultChannelSettings, defaultMasterSettings, sanitizeSettings)
    const store0 = kv()
    if (store0) presets.value = savePreset(store0, presets.value, p)
    presetSel.value = p.name
    notice.value = { kind: 'ok', text: t('mixPro.preset.imported', { name: p.name }) }
  } catch (err) {
    notice.value = { kind: 'error', text: err instanceof PresetError ? t('mixPro.preset.badFile') : t('mixPro.preset.badFile') }
  }
}
void MASTER_ROUTE
</script>

<template>
  <details class="w-full rounded-xl border border-border/50 bg-panel-2/50 p-3" data-testid="pro-mixer" :open="open" @toggle="open = ($event.target as HTMLDetailsElement).open">
    <summary class="cursor-pointer select-none text-xs font-medium text-text">{{ t('mixPro.title') }}</summary>
    <div v-if="open" class="mt-3 grid grid-cols-1 gap-4 lg:grid-cols-3" dir="ltr">
      <p v-if="notice" role="status" class="lg:col-span-3 rounded border px-2 py-1 text-[11px]" :class="notice.kind === 'ok' ? 'border-status-done/50 text-status-done' : 'border-status-failed/60 text-status-failed'" data-testid="pro-notice">{{ notice.text }}</p>

      <!-- Meter + master chain -->
      <section class="flex flex-col gap-2" :aria-label="t('mixPro.master.title')">
        <h4 class="text-[11px] font-semibold uppercase tracking-wide text-text-dim">{{ t('mixPro.master.title') }}</h4>
        <div class="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-text-dim" data-testid="pro-meter" role="group" :aria-label="t('mixPro.meter.title')">
          <span>{{ t('mixPro.meter.momentary') }}</span><span class="tabular-nums text-text" data-testid="lufs-m">{{ fmt(meter?.m) }} LUFS</span>
          <span>{{ t('mixPro.meter.shortTerm') }}</span><span class="tabular-nums text-text" data-testid="lufs-s">{{ fmt(meter?.s) }} LUFS</span>
          <span>{{ t('mixPro.meter.integrated') }}</span><span class="tabular-nums text-text" data-testid="lufs-i">{{ fmt(meter?.i) }} LUFS</span>
          <span>{{ t('mixPro.meter.truePeak') }}</span><span class="tabular-nums text-text" data-testid="true-peak">{{ fmt(meter?.tp, 2) }} dBTP</span>
          <span>{{ t('mixPro.meter.reduction') }}</span><span class="tabular-nums text-text">{{ fmt(meter?.gr, 1) }} dB</span>
        </div>
        <div class="h-1.5 overflow-hidden rounded bg-panel" role="meter" :aria-label="t('mixPro.meter.momentary')" aria-valuemin="-60" aria-valuemax="0" :aria-valuenow="Math.round(meter?.m ?? -60)">
          <div class="h-full bg-accent1" :style="{ width: meterPct(meter?.m ?? -60) + '%' }"></div>
        </div>
        <button type="button" class="self-start rounded border border-border px-2 py-0.5 text-[11px] text-text-dim hover:bg-panel" @click="props.engine.resetProMeter()">{{ t('mixPro.meter.reset') }}</button>
        <label class="flex items-center gap-2 text-[11px] text-text">
          <input type="checkbox" :checked="pro.master.limiter.enabled" data-testid="limiter-on" @change="edit((s) => (s.master.limiter.enabled = ($event.target as HTMLInputElement).checked))" />
          {{ t('mixPro.master.limiter') }}
        </label>
        <label class="flex items-center gap-2 text-[11px] text-text">
          <input type="checkbox" :checked="pro.master.builtInLimiter" data-testid="builtin-limiter-on" @change="edit((s) => (s.master.builtInLimiter = ($event.target as HTMLInputElement).checked))" />
          {{ t('mixPro.master.builtIn') }}
        </label>
        <ProSlider :model-value="pro.master.limiter.ceilingDb" :label="t('mixPro.master.ceiling')" :min="-12" :max="0" :step="0.1" unit="dB" :disabled="!pro.master.limiter.enabled" @update:model-value="(v) => edit((s) => (s.master.limiter.ceilingDb = v), false)" @commit="commit" />
        <ProSlider :model-value="pro.master.limiter.releaseMs" :label="t('mixPro.master.release')" :min="5" :max="1000" :step="1" unit="ms" :digits="0" :disabled="!pro.master.limiter.enabled" @update:model-value="(v) => edit((s) => (s.master.limiter.releaseMs = v), false)" @commit="commit" />
        <ProSlider :model-value="pro.master.compAttackMs" :label="t('mixPro.master.compAttack')" :min="0.1" :max="100" :step="0.1" unit="ms" @update:model-value="(v) => edit((s) => (s.master.compAttackMs = v), false)" @commit="commit" />
        <ProSlider :model-value="pro.master.compReleaseMs" :label="t('mixPro.master.compRelease')" :min="5" :max="1000" :step="1" unit="ms" :digits="0" @update:model-value="(v) => edit((s) => (s.master.compReleaseMs = v), false)" @commit="commit" />
        <p class="text-[11px] text-text-dim">{{ t('mixPro.master.note') }}</p>
      </section>

      <!-- Selected lane -->
      <section class="flex flex-col gap-2" :aria-label="t('mixPro.lane.title')">
        <h4 class="text-[11px] font-semibold uppercase tracking-wide text-text-dim">{{ lane ? t('mixPro.lane.titleFor', { name: lane.name }) : t('mixPro.lane.title') }}</h4>
        <p v-if="!lane" class="text-[11px] text-text-dim">{{ t('mixPro.lane.select') }}</p>
        <template v-else>
          <label class="flex items-center gap-2 text-[11px] text-text">
            <input type="checkbox" :checked="lp.gate.enabled" data-testid="gate-on" @change="editLane((l) => (l.gate.enabled = ($event.target as HTMLInputElement).checked))" />
            {{ t('mixPro.gate.title') }} <span v-if="grText && lp.gate.enabled" class="ml-auto tabular-nums text-text-dim">{{ grText.gate }} dB</span>
          </label>
          <template v-if="lp.gate.enabled">
            <ProSlider :model-value="lp.gate.threshold" :label="t('mixPro.threshold')" :min="-90" :max="0" unit="dB" @update:model-value="(v) => editLane((l) => (l.gate.threshold = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.gate.ratio" :label="t('mixPro.gate.ratio')" :min="1" :max="50" unit=":1" @update:model-value="(v) => editLane((l) => (l.gate.ratio = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.gate.range" :label="t('mixPro.gate.range')" :min="0" :max="90" unit="dB" @update:model-value="(v) => editLane((l) => (l.gate.range = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.gate.attack" :label="t('mixPro.attack')" :min="0.05" :max="200" :step="0.05" :digits="2" unit="ms" @update:model-value="(v) => editLane((l) => (l.gate.attack = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.gate.hold" :label="t('mixPro.gate.hold')" :min="0" :max="1000" :step="1" :digits="0" unit="ms" @update:model-value="(v) => editLane((l) => (l.gate.hold = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.gate.release" :label="t('mixPro.release')" :min="1" :max="2000" :step="1" :digits="0" unit="ms" @update:model-value="(v) => editLane((l) => (l.gate.release = v), false)" @commit="commit" />
          </template>

          <label class="mt-2 flex items-center gap-2 text-[11px] text-text">
            <input type="checkbox" :checked="lp.sidechain.enabled" data-testid="sc-on" @change="editLane((l) => (l.sidechain.enabled = ($event.target as HTMLInputElement).checked))" />
            {{ t('mixPro.sidechain.title') }} <span v-if="grText && lp.sidechain.enabled" class="ml-auto tabular-nums text-text-dim">{{ grText.comp }} dB</span>
          </label>
          <template v-if="lp.sidechain.enabled">
            <label class="flex flex-col gap-0.5 text-[11px] text-text-dim">
              {{ t('mixPro.sidechain.source') }}
              <select class="rounded border border-border bg-panel px-1 py-0.5 text-text" data-testid="sc-source" :value="lp.sidechain.sourceLaneId ?? ''" @change="editLane((l) => (l.sidechain.sourceLaneId = ($event.target as HTMLSelectElement).value || null))">
                <option value="">{{ t('mixPro.sidechain.self') }}</option>
                <option v-for="o in otherLanes" :key="o.id" :value="o.id">{{ o.name || o.id }}</option>
              </select>
            </label>
            <ProSlider :model-value="lp.sidechain.threshold" :label="t('mixPro.threshold')" :min="-90" :max="0" unit="dB" @update:model-value="(v) => editLane((l) => (l.sidechain.threshold = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.sidechain.ratio" :label="t('mixPro.ratio')" :min="1" :max="40" unit=":1" @update:model-value="(v) => editLane((l) => (l.sidechain.ratio = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.sidechain.attack" :label="t('mixPro.attack')" :min="0.05" :max="300" :step="0.05" :digits="2" unit="ms" @update:model-value="(v) => editLane((l) => (l.sidechain.attack = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.sidechain.release" :label="t('mixPro.release')" :min="1" :max="2000" :step="1" :digits="0" unit="ms" @update:model-value="(v) => editLane((l) => (l.sidechain.release = v), false)" @commit="commit" />
            <ProSlider :model-value="lp.sidechain.makeup" :label="t('mixPro.makeup')" :min="-24" :max="36" unit="dB" @update:model-value="(v) => editLane((l) => (l.sidechain.makeup = v), false)" @commit="commit" />
          </template>

          <h5 class="mt-2 text-[11px] font-semibold text-text-dim">{{ t('mixPro.inserts.title') }}</h5>
          <ol class="flex flex-col gap-1" data-testid="insert-list">
            <li v-for="(stage, i) in lp.insertOrder" :key="stage" class="flex items-center gap-1 rounded border border-border/50 px-1.5 py-0.5 text-[11px] text-text">
              <span class="w-4 tabular-nums text-text-dim">{{ i + 1 }}</span>
              <span class="flex-1 truncate">{{ t(`mixPro.stage.${stage}`) }}</span>
              <label class="flex items-center gap-1 text-text-dim"><input type="checkbox" :checked="!!lp.bypass[stage]" :aria-label="t('mixPro.inserts.bypassStage', { stage: t(`mixPro.stage.${stage}`) })" :data-testid="`bypass-${stage}`" @change="setBypass(stage, ($event.target as HTMLInputElement).checked)" />{{ t('mixPro.inserts.bypass') }}</label>
              <button type="button" class="rounded px-1 text-text-dim hover:bg-panel disabled:opacity-30" :disabled="i === 0" :aria-label="t('mixPro.inserts.up', { stage: t(`mixPro.stage.${stage}`) })" :data-testid="`up-${stage}`" @click="move(stage, -1)">&#9650;</button>
              <button type="button" class="rounded px-1 text-text-dim hover:bg-panel disabled:opacity-30" :disabled="i === INSERT_STAGES.length - 1" :aria-label="t('mixPro.inserts.down', { stage: t(`mixPro.stage.${stage}`) })" :data-testid="`down-${stage}`" @click="move(stage, 1)">&#9660;</button>
            </li>
            <li class="flex items-center gap-1 rounded border border-border/50 px-1.5 py-0.5 text-[11px] text-text">
              <span class="w-4"></span><span class="flex-1">{{ t('mixPro.stage.reverb') }}</span>
              <label class="flex items-center gap-1 text-text-dim"><input type="checkbox" :checked="!!lp.bypass.reverb" data-testid="bypass-reverb" @change="setBypass('reverb', ($event.target as HTMLInputElement).checked)" />{{ t('mixPro.inserts.bypass') }}</label>
            </li>
          </ol>

          <h5 class="mt-2 text-[11px] font-semibold text-text-dim">{{ t('mixPro.routing.title') }}</h5>
          <label class="flex flex-col gap-0.5 text-[11px] text-text-dim">
            {{ t('mixPro.routing.output') }}
            <select class="rounded border border-border bg-panel px-1 py-0.5 text-text" data-testid="route" :value="lp.route" @change="editLane((l) => (l.route = ($event.target as HTMLSelectElement).value))">
              <option value="master">{{ t('mixPro.routing.master') }}</option>
              <option v-for="b in pro.buses" :key="b.id" :value="b.id">{{ b.name }}</option>
            </select>
          </label>
          <ProSlider v-for="b in pro.buses" :key="b.id" :model-value="sendOf(b.id)" :label="t('mixPro.routing.send', { bus: b.name })" :min="0" :max="2" :step="0.01" :digits="2" @update:model-value="(v) => setSend(b.id, v, false)" @commit="commit" />
        </template>
      </section>

      <!-- Buses, impulse response, presets -->
      <section class="flex flex-col gap-2" :aria-label="t('mixPro.buses.title')">
        <h4 class="text-[11px] font-semibold uppercase tracking-wide text-text-dim">{{ t('mixPro.buses.title') }}</h4>
        <div v-for="(b, i) in pro.buses" :key="b.id" class="flex flex-col gap-1 rounded border border-border/50 p-1.5" :data-testid="`bus-${b.id}`">
          <div class="flex items-center gap-1">
            <input type="text" maxlength="60" class="min-w-0 flex-1 rounded border border-border bg-panel px-1 py-0.5 text-[11px] text-text" :value="b.name" :aria-label="t('mixPro.buses.name')" @change="edit((s) => (s.buses[i].name = ($event.target as HTMLInputElement).value.trim() || b.name))" />
            <button type="button" class="rounded px-1.5 py-0.5 text-[11px]" :class="b.settings.muted ? 'bg-status-failed text-white' : 'bg-panel text-text-dim'" :aria-pressed="!!b.settings.muted" :aria-label="t('channelStrip.mute')" @click="edit((s) => (s.buses[i].settings.muted = !s.buses[i].settings.muted))">M</button>
            <button type="button" class="rounded border border-border px-1.5 py-0.5 text-[11px] text-text-dim hover:bg-panel" :aria-label="t('mixPro.buses.remove', { name: b.name })" @click="edit((s) => s.buses.splice(i, 1))">&times;</button>
          </div>
          <ProSlider :model-value="b.settings.volume" :label="t('mixPro.buses.volume')" :min="0" :max="2" :step="0.01" :digits="2" @update:model-value="(v) => edit((s) => (s.buses[i].settings.volume = v), false)" @commit="commit" />
        </div>
        <button type="button" class="self-start rounded border border-border px-2 py-0.5 text-[11px] text-text hover:bg-panel disabled:opacity-40" data-testid="add-bus" :disabled="pro.buses.length >= MAX_BUSES" @click="addBus">{{ t('mixPro.buses.add') }}</button>

        <h4 class="mt-2 text-[11px] font-semibold uppercase tracking-wide text-text-dim">{{ t('mixPro.ir.title') }}</h4>
        <p class="text-[11px] text-text-dim" data-testid="ir-state">{{ pro.ir ? t('mixPro.ir.current', { name: pro.ir.name, sec: pro.ir.durationSec.toFixed(2), ch: pro.ir.channels }) : t('mixPro.ir.none') }}</p>
        <div class="flex items-center gap-2">
          <label class="cursor-pointer rounded border border-border px-2 py-0.5 text-[11px] text-text hover:bg-panel">
            {{ t('mixPro.ir.choose') }}
            <input type="file" class="sr-only" accept=".wav,.flac,.ogg,.mp3,.m4a,audio/*" data-testid="ir-file" @change="pickImpulse" />
          </label>
          <button v-if="pro.ir" type="button" class="rounded border border-border px-2 py-0.5 text-[11px] text-text-dim hover:bg-panel" @click="edit((s) => (s.ir = null))">{{ t('mixPro.ir.clear') }}</button>
        </div>
        <p class="text-[11px] text-text-dim">{{ t('mixPro.ir.note') }}</p>

        <h4 class="mt-2 text-[11px] font-semibold uppercase tracking-wide text-text-dim">{{ t('mixPro.preset.title') }}</h4>
        <div class="flex items-center gap-1">
          <input v-model="presetName" type="text" maxlength="60" class="min-w-0 flex-1 rounded border border-border bg-panel px-1 py-0.5 text-[11px] text-text" :placeholder="t('mixPro.preset.name')" :aria-label="t('mixPro.preset.name')" data-testid="preset-name" />
          <button type="button" class="rounded border border-border px-2 py-0.5 text-[11px] text-text hover:bg-panel" data-testid="preset-save" @click="savePresetNow">{{ t('mixPro.preset.save') }}</button>
        </div>
        <div class="flex items-center gap-1">
          <select v-model="presetSel" class="min-w-0 flex-1 rounded border border-border bg-panel px-1 py-0.5 text-[11px] text-text" :aria-label="t('mixPro.preset.saved_list')" data-testid="preset-select">
            <option value="">{{ t('mixPro.preset.choose') }}</option>
            <option v-for="p in presets" :key="p.name" :value="p.name">{{ p.name }}</option>
          </select>
          <button type="button" class="rounded border border-border px-2 py-0.5 text-[11px] text-text hover:bg-panel disabled:opacity-40" :disabled="!presetSel" data-testid="preset-load" @click="loadPresetNow">{{ t('mixPro.preset.load') }}</button>
          <button type="button" class="rounded border border-border px-2 py-0.5 text-[11px] text-text-dim hover:bg-panel disabled:opacity-40" :disabled="!presetSel" @click="deletePresetNow">{{ t('mixPro.preset.delete') }}</button>
        </div>
        <div class="flex items-center gap-2">
          <button type="button" class="rounded border border-border px-2 py-0.5 text-[11px] text-text-dim hover:bg-panel disabled:opacity-40" :disabled="!presetSel" @click="exportPreset">{{ t('mixPro.preset.export') }}</button>
          <label class="cursor-pointer rounded border border-border px-2 py-0.5 text-[11px] text-text-dim hover:bg-panel">
            {{ t('mixPro.preset.import') }}
            <input type="file" class="sr-only" accept=".json,application/json" data-testid="preset-file" @change="importPreset" />
          </label>
        </div>
      </section>
    </div>
  </details>
</template>
