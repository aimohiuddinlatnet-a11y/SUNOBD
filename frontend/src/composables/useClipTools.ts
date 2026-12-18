/**
 * Clip tools for the Editor's timeline, kept out of EditorPage: multi-select with Ctrl/Shift-click, Ctrl+C / X / V / D and
 * Delete on the whole selection (STU-012), Reverse (STU-005), Audio quantize (STU-006), warp markers (STU-004) and the
 * clip info panel (STU-011). Pure parts: audio/clipClipboard.ts, audio/clipProcessing.ts, audio/clipInfo.ts. It reads and
 * writes the project through the editor store (each action one undo step) and leaves the processed buffers to
 * EditorPage's ensureProcessed (clipProcessingBuffer.ts), which builds them from the clip's fields.
 *
 * Formant-preserving pitch shift (STU-007) is not here: it needs a pitch shifter for audio clips, which the Editor does not
 * have yet (the warp is tempo-only); the menu says so.
 */
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import type { Ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../stores/editor'
import type { ClipMenuEntry } from '../components/editor/ClipMenu.vue'
import { copySelection, nextSelection, planDuplicate, planPaste } from '../audio/clipClipboard'
import type { ClipboardPayload, PastePlan } from '../audio/clipClipboard'
import { addMarker, nudgeMarker, onsetSeconds, quantizeMarkers, reversePatch, reversePcm } from '../audio/clipProcessing'
import { stretchFactor } from '../audio/timelineTypes'
import type { Clip, TimelineLane } from '../audio/timelineTypes'
import { keyTarget } from '../utils/editorKeys'

export interface ClipToolsOptions {
  buffers: Ref<Map<string, AudioBuffer>>
  /** The magnet's grid step in seconds (0 or less: none). */
  gridStepSec: () => number
  reschedule: () => void
  say: (text: string) => void
}

const NUDGE_SEC = 0.01

export function useClipTools(o: ClipToolsOptions) {
  const store = useEditorStore()
  const { t } = useI18n()

  // ---- selection ----
  const extra = ref<string[]>([])
  const allClipIds = (): Set<string> => new Set(store.project.lanes.flatMap((l) => l.clips.map((c) => c.id)))
  /** Every selected clip: the primary one (store.selectedClipId) and the ones added with Ctrl/Shift. */
  const selectedIds = computed<string[]>(() => {
    const live = allClipIds()
    const s = new Set(extra.value.filter((id) => live.has(id)))
    if (store.selectedClipId && live.has(store.selectedClipId)) s.add(store.selectedClipId)
    return [...s]
  })
  /** Modifiers of the last pointer press: the lane's select event carries none. */
  let press: { shift: boolean; mod: boolean; used: boolean; at: number } | null = null
  const onPointer = (e: PointerEvent): void => { press = { shift: e.shiftKey, mod: e.ctrlKey || e.metaKey, used: false, at: Date.now() } }
  /**
   * Called by EditorPage right after it made `id` the selected clip. `extra` still holds the selection from before: a plain
   * click replaces it, Ctrl toggles the clip in or out, Shift adds it.
   */
  function onSelect(id: string): void {
    const fresh = press && !press.used && Date.now() - press.at < 600 ? press : null
    if (!fresh) {
      // a focus or keyboard selection: a multi-selection that already holds the clip stays
      if (!extra.value.includes(id)) extra.value = [id]
      return
    }
    fresh.used = true
    if (fresh.mod && extra.value.includes(id) && extra.value.length > 1) {
      // Ctrl on a selected clip takes it out; the primary moves to the one selected last
      extra.value = nextSelection(extra.value, id, 'toggle')
      store.selectedClipId = extra.value[extra.value.length - 1] ?? null
      return
    }
    extra.value = fresh.mod || fresh.shift ? nextSelection(extra.value, id, 'add') : [id]
  }
  watch(() => store.selectedClipId, (id) => {
    if (!id) extra.value = []
    else if (!extra.value.includes(id)) extra.value = [id]
  })

  function paintSelection(): void {
    if (typeof document === 'undefined') return
    const on = new Set(selectedIds.value.length > 1 ? selectedIds.value : [])
    document.querySelectorAll<HTMLElement>('[data-clip-id]').forEach((el) => {
      if (on.has(el.dataset.clipId ?? '')) el.setAttribute('data-multi', '1')
      else el.removeAttribute('data-multi')
    })
  }
  let raf = 0
  const paintSoon = (): void => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; paintSelection() }) }
  let observer: MutationObserver | null = null

  // ---- clipboard ----
  const clipboard = ref<ClipboardPayload | null>(null)
  const applyPlans = (plans: PastePlan[]): string[] => {
    const ids: string[] = []
    for (const p of plans) {
      const lane = store.project.lanes.find((l) => l.id === p.laneId)
      if (!lane) continue
      lane.clips.push(p.clip)
      ids.push(p.clip.id)
    }
    return ids
  }
  function copy(): boolean {
    const pay = copySelection(store.project, selectedIds.value)
    if (!pay) return false
    clipboard.value = pay
    o.say(t('clipTools.copied', { n: pay.entries.length }))
    return true
  }
  function removeMany(ids: string[]): void {
    const gone = new Set(ids)
    for (const lane of store.project.lanes) lane.clips = lane.clips.filter((c) => !gone.has(c.id))
    store.selectedClipId = null
    extra.value = []
    store.snapshot()
  }
  function cut(): boolean {
    if (!copy()) return false
    const n = selectedIds.value.length
    removeMany(selectedIds.value)
    o.say(t('clipTools.cutDone', { n }))
    o.reschedule()
    return true
  }
  function paste(): boolean {
    const pay = clipboard.value
    if (!pay) return false
    const lanes = store.project.lanes
    let target = lanes.findIndex((l) => l.id === store.selectedLaneId)
    if (target < 0) target = lanes.findIndex((l) => l.clips.some((c) => c.id === store.selectedClipId))
    if (target < 0) target = 0
    const topKind = pay.entries.find((e) => e.laneOffset === 0)?.laneKind ?? 'audio'
    // the top copied lane goes on the selected track, or the first track of its kind
    const sel = lanes[target]
    if (!sel || ((sel.kind ?? 'audio') === 'audio') !== (topKind === 'audio') || (sel.kind ?? 'audio') !== topKind) {
      const i = lanes.findIndex((l) => (l.kind ?? 'audio') === topKind && !l.frozen)
      if (i >= 0) target = i
    }
    const { placed, skipped } = planPaste(store.project, pay, store.playheadSec, target)
    if (!placed.length) { if (skipped) o.say(t('clipTools.pastedSkipped', { n: skipped })); return true }
    const ids = applyPlans(placed)
    store.selectedClipId = ids[ids.length - 1] ?? null
    extra.value = ids
    store.snapshot()
    o.say(skipped ? `${t('clipTools.pasted', { n: ids.length })}. ${t('clipTools.pastedSkipped', { n: skipped })}` : t('clipTools.pasted', { n: ids.length }))
    o.reschedule()
    return true
  }
  function duplicateMany(): boolean {
    const step = store.project.snapEnabled ? o.gridStepSec() : 0
    const plans = planDuplicate(store.project, selectedIds.value, step)
    if (!plans.length) return false
    const ids = applyPlans(plans)
    store.selectedClipId = ids[ids.length - 1] ?? null
    extra.value = ids
    store.snapshot()
    o.reschedule()
    return true
  }
  function selectAll(): void {
    const ids = store.project.lanes.flatMap((l) => l.clips.map((c) => c.id))
    if (!ids.length) return
    extra.value = ids
    store.selectedClipId = ids[ids.length - 1]
  }

  function onKeydown(e: KeyboardEvent): void {
    if (e.defaultPrevented || e.altKey) return
    if (document.querySelector('[aria-modal="true"]')) return
    const el = e.target as HTMLElement | null
    if (keyTarget(el ? { tagName: el.tagName, type: (el as HTMLInputElement).type, isContentEditable: el.isContentEditable, role: el.getAttribute?.('role') } : null) === 'text') return
    const mod = e.ctrlKey || e.metaKey
    const many = selectedIds.value.length > 1
    let handled = false
    if (mod && !e.shiftKey && e.code === 'KeyC' && selectedIds.value.length) handled = copy()
    else if (mod && !e.shiftKey && e.code === 'KeyX' && selectedIds.value.length) handled = cut()
    else if (mod && !e.shiftKey && e.code === 'KeyV' && clipboard.value) handled = paste()
    else if (mod && !e.shiftKey && e.code === 'KeyA') { selectAll(); handled = true }
    else if (mod && !e.shiftKey && e.code === 'KeyD' && many) handled = duplicateMany()
    else if (!mod && (e.key === 'Delete' || e.key === 'Backspace') && many) { removeMany(selectedIds.value); o.reschedule(); handled = true }
    if (handled) {
      e.preventDefault()
      // EditorPage's own Ctrl+D / Delete would act on the one primary clip as well
      e.stopImmediatePropagation()
    }
  }

  // ---- reverse, quantize, warp markers ----
  const clipOf = (id: string): { lane: TimelineLane; clip: Clip } | null => {
    for (const lane of store.project.lanes) {
      const clip = lane.clips.find((c) => c.id === id)
      if (clip) return { lane, clip }
    }
    return null
  }
  const sourceOf = (clip: Clip): AudioBuffer | null => (clip.sourceUrl ? o.buffers.value.get(clip.sourceUrl) ?? null : null)

  function reverse(clipId: string): void {
    const f = clipOf(clipId)
    const buf = f ? sourceOf(f.clip) : null
    if (!f || !buf || f.clip.type === 'midi') return
    const sf = stretchFactor(f.clip, store.project.bpm)
    const patch = reversePatch(f.clip, buf.duration, buf.duration * sf)
    if (patch.fadeInDuration === undefined) delete (patch as { fadeInDuration?: number }).fadeInDuration
    if (patch.fadeOutDuration === undefined) delete (patch as { fadeOutDuration?: number }).fadeOutDuration
    store.updateClip(clipId, patch, true)
    // fades that were unset must not stay on the clip from before the swap
    if (patch.fadeInDuration === undefined && f.clip.fadeInDuration !== undefined) { delete f.clip.fadeInDuration; store.snapshot() }
    if (patch.fadeOutDuration === undefined && f.clip.fadeOutDuration !== undefined) { delete f.clip.fadeOutDuration; store.snapshot() }
    o.reschedule()
  }

  function quantize(clipId: string): void {
    const f = clipOf(clipId)
    const buf = f ? sourceOf(f.clip) : null
    const grid = o.gridStepSec()
    if (!f || !buf || f.clip.type === 'midi' || grid <= 0) return
    const channels: Float32Array[] = []
    for (let c = 0; c < Math.min(2, buf.numberOfChannels); c++) channels.push(buf.getChannelData(c))
    const pcm = f.clip.reversed ? reversePcm(channels) : channels
    const onsets = onsetSeconds(pcm, buf.sampleRate)
    const sf = stretchFactor(f.clip, store.project.bpm)
    // only the hits inside the clip's window are moved
    const inside = onsets.filter((s) => s > f.clip.trimStart && s < f.clip.trimEnd)
    const markers = quantizeMarkers({ onsetsSrc: inside, sf, timelineStart: f.clip.timelineStart, trimStart: f.clip.trimStart, gridSec: grid, srcLen: buf.duration })
    if (!markers.length) { o.say(t('clipTools.quantizeNone')); return }
    store.updateClip(clipId, { warpMarkers: markers }, true)
    o.say(t('clipTools.quantizeDone', { n: markers.length }))
  }

  /** The source second the playhead is over in this clip (before any marker move), or null outside it. */
  function srcAtPlayhead(clip: Clip): number | null {
    const sf = stretchFactor(clip, store.project.bpm) || 1
    const rel = store.playheadSec - clip.timelineStart
    const dur = (clip.trimEnd - clip.trimStart) * sf
    if (rel <= 0.005 || rel >= dur - 0.005) return null
    return clip.trimStart + rel / sf
  }
  function markerAdd(clipId: string): void {
    const f = clipOf(clipId)
    if (!f) return
    const at = srcAtPlayhead(f.clip)
    if (at == null) { o.say(t('clipTools.markerOutside')); return }
    store.updateClip(clipId, { warpMarkers: addMarker(f.clip.warpMarkers, at, stretchFactor(f.clip, store.project.bpm)) }, true)
  }
  function markerNudge(clipId: string, dir: -1 | 1): void {
    const f = clipOf(clipId)
    if (!f) return
    const at = srcAtPlayhead(f.clip) ?? f.clip.trimStart
    const next = nudgeMarker(f.clip.warpMarkers, at, dir * NUDGE_SEC, Infinity)
    if (!next) { o.say(t('clipTools.markerNone')); return }
    store.updateClip(clipId, { warpMarkers: next }, true)
  }
  /** One step of a clip's pitch / formant (semitones), gain (dB) or pan, one undo step; 0 removes the field. */
  function bump(clipId: string, field: 'pitchSemitones' | 'formantSemitones' | 'gainDb' | 'pan', step: number, lo = -12, hi = 12): void {
    const f = clipOf(clipId)
    if (!f) return
    const now = (f.clip[field] as number | undefined) ?? 0
    const next = Math.round(Math.min(hi, Math.max(lo, now + step)) * 100) / 100
    store.updateClip(clipId, { [field]: next === 0 ? undefined : next } as Partial<Clip>, true)
  }
  /** STU-009: `times` back-to-back copies of the clip (the first is the clip itself), the same window each, on its track. */
  function repeatClip(clipId: string, times: number): void {
    const f = clipOf(clipId)
    if (!f) return
    const sf = stretchFactor(f.clip, store.project.bpm)
    const len = (f.clip.trimEnd - f.clip.trimStart) * sf
    for (let i = 1; i < times; i++) {
      const copy: Clip = { ...JSON.parse(JSON.stringify(f.clip)), id: `${f.clip.id}-r${i}-${Math.random().toString(36).slice(2, 7)}`, timelineStart: f.clip.timelineStart + i * len }
      delete copy.linkId
      f.lane.clips.push(copy)
    }
    store.snapshot()
    o.say(t('clipTools.repeated', { n: times }))
  }
  /** STU-009: the project's loop region, cut to this clip, becomes the clip's loop markers (source seconds). */
  function loopMarkersFromRegion(clipId: string): void {
    const f = clipOf(clipId)
    const r = store.project.loopRegion
    const buf = f ? sourceOf(f.clip) : null
    if (!f || !r || !buf) return
    const sf = stretchFactor(f.clip, store.project.bpm) || 1
    const a = Math.max(r.start, f.clip.timelineStart)
    const b = Math.min(r.end, f.clip.timelineStart + (f.clip.trimEnd - f.clip.trimStart) * sf)
    if (b - a < 0.02) { o.say(t('clipTools.loopOutside')); return }
    const toSrc = (tl: number): number => f.clip.trimStart + (tl - f.clip.timelineStart) / sf
    store.setClipLoopMarkers(clipId, Math.round(toSrc(a) * 1000) / 1000, Math.round(toSrc(b) * 1000) / 1000, buf.duration / sf)
    o.say(t('clipTools.loopSet'))
  }
  function markerClear(clipId: string): void {
    const f = clipOf(clipId)
    if (!f?.clip.warpMarkers?.length) return
    delete f.clip.warpMarkers
    store.snapshot()
  }

  // ---- clip info ----
  const info = reactive({ open: false, clipId: null as string | null })
  /** The warp editor panel (components/editor/WarpEditorPanel.vue). */
  const warp = reactive({ open: false, clipId: null as string | null })

  // ---- the clip menu ----
  function menuEntries(lane: TimelineLane, clip: Clip): ClipMenuEntry[] {
    const audio = clip.type !== 'midi'
    const loaded = audio && !!sourceOf(clip)
    const out: ClipMenuEntry[] = [
      { kind: 'separator' },
      { kind: 'action', id: 'ct:copy', label: t('clipTools.copy'), keys: 'Ctrl+C' },
      { kind: 'action', id: 'ct:cut', label: t('clipTools.cut'), keys: 'Ctrl+X' },
      { kind: 'action', id: 'ct:paste', label: t('clipTools.paste'), hint: t('clipTools.pasteHint'), keys: 'Ctrl+V', disabled: !clipboard.value },
    ]
    if (selectedIds.value.length > 1) out.push({ kind: 'action', id: 'ct:dupMany', label: t('clipTools.duplicateMany', { n: selectedIds.value.length }), keys: 'Ctrl+D' })
    out.push({ kind: 'action', id: 'ct:info', label: t('clipTools.infoAction') })
    if (audio && !lane.frozen) {
      const grid = o.gridStepSec()
      const n = clip.warpMarkers?.length ?? 0
      out.push({
        kind: 'group', id: 'ct:tools', label: t('clipTools.group'), hint: t('clipTools.groupHint'), entries: [
          { kind: 'action', id: 'ct:rev', label: t('clipTools.reverse'), hint: loaded ? t('clipTools.reverseHint') : t('clipTools.reverseNeedsAudio'), checked: !!clip.reversed, disabled: !loaded },
          { kind: 'action', id: 'ct:quant', label: t('clipTools.quantize'), hint: t('clipTools.quantizeHint', { grid: grid.toFixed(3) }), disabled: !loaded || grid <= 0 },
          { kind: 'action', id: 'ct:warpEdit', label: t('clipTools.warpEdit'), hint: loaded ? t('clipTools.warpEditHint') : t('clipTools.reverseNeedsAudio'), disabled: !loaded },
          { kind: 'separator' },
          { kind: 'action', id: 'ct:mAdd', label: t('clipTools.markerAdd') },
          { kind: 'action', id: 'ct:mLeft', label: t('clipTools.markerEarlier'), disabled: !n },
          { kind: 'action', id: 'ct:mRight', label: t('clipTools.markerLater'), disabled: !n },
          { kind: 'action', id: 'ct:mClear', label: t('clipTools.markerClear', { n }), disabled: !n },
          { kind: 'separator' },
          { kind: 'action', id: 'ct:pUp', label: t('clipTools.pitchUp'), hint: t('clipTools.pitchHint', { st: clip.pitchSemitones ?? 0 }), disabled: !loaded },
          { kind: 'action', id: 'ct:pDown', label: t('clipTools.pitchDown'), disabled: !loaded },
          { kind: 'action', id: 'ct:fUp', label: t('clipTools.formantUp'), hint: t('clipTools.formantHint', { st: clip.formantSemitones ?? 0 }), disabled: !loaded },
          { kind: 'action', id: 'ct:fDown', label: t('clipTools.formantDown'), disabled: !loaded },
          { kind: 'action', id: 'ct:pReset', label: t('clipTools.pitchReset'), disabled: !clip.pitchSemitones && !clip.formantSemitones },
          { kind: 'separator' },
          { kind: 'action', id: 'ct:gUp', label: t('clipTools.gainUp'), hint: t('clipTools.gainHint', { db: clip.gainDb ?? 0 }) },
          { kind: 'action', id: 'ct:gDown', label: t('clipTools.gainDown') },
          { kind: 'action', id: 'ct:panL', label: t('clipTools.panLeft'), hint: t('clipTools.panHint', { pan: (clip.pan ?? 0).toFixed(2) }) },
          { kind: 'action', id: 'ct:panR', label: t('clipTools.panRight') },
          { kind: 'separator' },
          { kind: 'action', id: 'ct:rep2', label: t('clipTools.repeat', { n: 2 }), hint: t('clipTools.repeatHint') },
          { kind: 'action', id: 'ct:rep4', label: t('clipTools.repeat', { n: 4 }) },
          { kind: 'action', id: 'ct:loop', label: t('clipTools.loopClip'), hint: t('clipTools.loopClipHint'), checked: !!clip.loop, disabled: !loaded },
          { kind: 'action', id: 'ct:loopRegion', label: t('clipTools.loopFromRegion'), hint: t('clipTools.loopFromRegionHint'), disabled: !loaded || !store.project.loopRegion },
        ],
      })
    }
    return out
  }

  /** Handles a clip-menu pick that is one of ours; false when it is not. */
  function handlePick(id: string, clipId: string): boolean {
    if (!id.startsWith('ct:')) return false
    switch (id) {
      case 'ct:copy': copy(); break
      case 'ct:cut': cut(); break
      case 'ct:paste': paste(); break
      case 'ct:dupMany': duplicateMany(); break
      case 'ct:info': info.clipId = clipId; info.open = true; break
      case 'ct:rev': reverse(clipId); break
      case 'ct:quant': quantize(clipId); break
      case 'ct:warpEdit': warp.clipId = clipId; warp.open = true; break
      case 'ct:mAdd': markerAdd(clipId); break
      case 'ct:mLeft': markerNudge(clipId, -1); break
      case 'ct:mRight': markerNudge(clipId, 1); break
      case 'ct:mClear': markerClear(clipId); break
      case 'ct:pUp': bump(clipId, 'pitchSemitones', 1); break
      case 'ct:pDown': bump(clipId, 'pitchSemitones', -1); break
      case 'ct:fUp': bump(clipId, 'formantSemitones', 1); break
      case 'ct:fDown': bump(clipId, 'formantSemitones', -1); break
      case 'ct:pReset': store.updateClip(clipId, { pitchSemitones: undefined, formantSemitones: undefined }, true); break
      case 'ct:gUp': bump(clipId, 'gainDb', 1, -60, 24); break
      case 'ct:gDown': bump(clipId, 'gainDb', -1, -60, 24); break
      case 'ct:panL': bump(clipId, 'pan', -0.25, -1, 1); break
      case 'ct:panR': bump(clipId, 'pan', 0.25, -1, 1); break
      case 'ct:rep2': repeatClip(clipId, 2); break
      case 'ct:rep4': repeatClip(clipId, 4); break
      case 'ct:loop': store.setClipLoop(clipId, !clipOf(clipId)?.clip.loop); o.say(t(clipOf(clipId)?.clip.loop ? 'clipTools.loopOn' : 'clipTools.loopOff')); break
      case 'ct:loopRegion': loopMarkersFromRegion(clipId); break
    }
    o.reschedule()
    return true
  }

  onMounted(() => {
    window.addEventListener('pointerdown', onPointer, true)
    window.addEventListener('keydown', onKeydown)
    if (typeof MutationObserver !== 'undefined') {
      observer = new MutationObserver(paintSoon)
      observer.observe(document.body, { childList: true, subtree: true })
    }
  })
  onBeforeUnmount(() => {
    window.removeEventListener('pointerdown', onPointer, true)
    window.removeEventListener('keydown', onKeydown)
    observer?.disconnect()
    if (raf) cancelAnimationFrame(raf)
    for (const el of document.querySelectorAll('[data-multi]')) el.removeAttribute('data-multi')
  })
  watch(selectedIds, paintSoon)

  return { selectedIds, onSelect, menuEntries, handlePick, info, warp, clipboard, copy, cut, paste, duplicateMany, reverse, quantize }
}
