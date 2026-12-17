/**
 * The editor's marker, automation and MIDI-learn edits (DAW-011, DAW-020/021, STU-027/028) over the editor store:
 * each is one undo step (store.snapshot) and writes only the new project fields (`markers`, `lane.automation`,
 * `midiMap`), so the store itself is untouched.
 */
import { computed } from 'vue'
import { useEditorStore } from '../stores/editor'
import { addMarker, moveMarker, removeMarker, renameMarker } from '../audio/markers'
import type { Marker } from '../audio/markers'
import { clampParam, settingValue, withSetting } from '../audio/automation'
import type { AutoParamId, AutoPoint, AutomationLane } from '../audio/automation'
import { pruneMappings } from '../audio/midiLearn'
import type { MidiMapping } from '../audio/midiLearn'
import type { ChannelSettings, MasterSettings } from '../audio/mixerEngine'

export function useStudioTools() {
  const store = useEditorStore()

  const markers = computed<Marker[]>(() => store.project.markers ?? [])

  function addMarkerAt(t: number, name?: string, section = false): Marker {
    const id = crypto.randomUUID()
    store.project.markers = addMarker(store.project.markers ?? [], t, id, name, section)
    store.snapshot()
    return store.project.markers.find((m) => m.id === id)!
  }
  function renameMarkerTo(id: string, name: string): void {
    store.project.markers = renameMarker(store.project.markers ?? [], id, name)
    store.snapshot()
  }
  /** `commit = false` while a marker is dragged. */
  function moveMarkerTo(id: string, t: number, commit = true): void {
    store.project.markers = moveMarker(store.project.markers ?? [], id, t)
    if (commit) store.snapshot()
    else store.markDirty()
  }
  function removeMarkerById(id: string): void {
    store.project.markers = removeMarker(store.project.markers ?? [], id)
    store.snapshot()
  }

  // ---- automation ----
  const laneOf = (laneId: string) => store.project.lanes.find((l) => l.id === laneId)

  function curveOf(laneId: string, param: AutoParamId): AutomationLane | undefined {
    return laneOf(laneId)?.automation?.find((c) => c.param === param)
  }
  /** Replaces a lane's curve for a parameter (created when missing). */
  function setCurve(laneId: string, param: AutoParamId, points: AutoPoint[], commit = true): void {
    const lane = laneOf(laneId)
    if (!lane) return
    const list = lane.automation ? [...lane.automation] : []
    const i = list.findIndex((c) => c.param === param)
    const next: AutomationLane = { ...(i >= 0 ? list[i] : { param }), param, points }
    if (i >= 0) list[i] = next
    else list.push(next)
    lane.automation = list
    if (commit) store.snapshot()
    else store.markDirty()
  }
  function removeCurve(laneId: string, param: AutoParamId): void {
    const lane = laneOf(laneId)
    if (!lane?.automation) return
    lane.automation = lane.automation.filter((c) => c.param !== param)
    if (!lane.automation.length) delete lane.automation
    store.snapshot()
  }
  function setCurveEnabled(laneId: string, param: AutoParamId, on: boolean): void {
    const lane = laneOf(laneId)
    const c = lane?.automation?.find((x) => x.param === param)
    if (!lane || !c) return
    lane.automation = lane.automation!.map((x) => (x === c ? { ...x, ...(on ? { enabled: undefined } : { enabled: false }) } : x))
    store.snapshot()
  }

  /** The current static setting of a lane's (or the master's) parameter. */
  function currentValue(laneId: string, param: AutoParamId): number {
    if (laneId === 'master') return settingValue({ ...store.project.master, pan: 0, muted: false, solo: false } as ChannelSettings, param)
    const lane = laneOf(laneId)
    return lane ? settingValue(lane.settings, param) : 0
  }
  /** Moves the parameter by hand (a slider, a controller): the lane's setting, live (no undo step). */
  function setLive(laneId: string, param: AutoParamId, value: number): void {
    const v = clampParam(param, value)
    if (laneId === 'master') {
      if (param === 'pan') return
      const { pan: _p, muted: _m, solo: _s, ...rest } = withSetting({ ...store.project.master, pan: 0, muted: false, solo: false } as ChannelSettings, param, v)
      store.updateMasterSettings(rest as MasterSettings, false)
      return
    }
    const lane = laneOf(laneId)
    if (lane) store.updateLaneSettings(laneId, withSetting(lane.settings, param, v), false)
  }
  function commitLive(): void { store.commitSnapshot() }

  // ---- MIDI learn ----
  const midiMap = computed<MidiMapping[]>(() => store.project.midiMap ?? [])
  function setMidiMap(map: MidiMapping[]): void {
    store.project.midiMap = pruneMappings(map, store.project.lanes.map((l) => l.id))
    if (!store.project.midiMap.length) delete store.project.midiMap
    store.snapshot()
  }

  return {
    store, markers, addMarkerAt, renameMarkerTo, moveMarkerTo, removeMarkerById,
    curveOf, setCurve, removeCurve, setCurveEnabled, currentValue, setLive, commitLive, midiMap, setMidiMap,
  }
}
