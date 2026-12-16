<script setup lang="ts">
// Video preview with a timeline: scene boundaries, cue blocks, draggable hit markers, dialogue regions, playhead,
// and a thumbnails strip. Thumbnails and video come from the backend; when one does not load, its slot says so.
import { computed, onBeforeUnmount, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import PlayIcon from '../../shared/icons/PlayIcon.vue'
import PauseIcon from '../../shared/icons/PauseIcon.vue'
import { proxyUrl, thumbUrl } from '../../../api/videoScore'
import type { CueSheet, DialogueRegion, SceneSegment, VideoAsset } from '../../../api/videoScore'
import { formatUs, pct, xToUs, US } from './studioMath'
import { BTN_ICON, FOCUS } from './studioUi'

const props = defineProps<{ asset: VideoAsset; scenes: SceneSegment[]; dialogue: DialogueRegion[]; cuesheet: CueSheet | null; selectedCueId: string | null; playheadUs: number; heuristic: boolean }>()
const emit = defineEmits<{
  (e: 'time', us: number): void
  (e: 'select', cueId: string | null): void
  (e: 'moveHit', hitId: string, us: number): void
  (e: 'addHit'): void
}>()
const { t } = useI18n()
const video = ref<HTMLVideoElement | null>(null)
const track = ref<HTMLElement | null>(null)
const playing = ref(false)
const videoFailed = ref(false)
const failedThumbs = ref(new Set<string>())
const dragHit = ref<{ id: string; us: number } | null>(null)
const dur = computed(() => props.asset.duration_us || 1)

function seek(us: number) {
  const v = video.value
  const clamped = Math.max(0, Math.min(dur.value, us))
  if (v) v.currentTime = clamped / US
  emit('time', clamped)
}
function toggle() {
  const v = video.value
  if (!v) return
  if (v.paused) void v.play().catch(() => { videoFailed.value = true })
  else v.pause()
}
function onTimeUpdate() { if (video.value) emit('time', Math.round(video.value.currentTime * US)) }
function trackClick(e: MouseEvent) {
  const r = track.value?.getBoundingClientRect()
  if (r) seek(xToUs(e.clientX, r.left, r.width, dur.value))
}
function trackKey(e: KeyboardEvent) {
  const step = (e.shiftKey ? 10 : 1) * US
  if (e.key === 'ArrowRight') { e.preventDefault(); seek(props.playheadUs + step) }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); seek(props.playheadUs - step) }
  else if (e.key === 'Home') { e.preventDefault(); seek(0) }
  else if (e.key === 'End') { e.preventDefault(); seek(dur.value) }
  else if (e.key === ' ') { e.preventDefault(); toggle() }
}
// hit marker drag (pointer) and nudge (keyboard)
function hitDown(e: PointerEvent, id: string, us: number) {
  ;(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
  dragHit.value = { id, us }
}
function hitMove(e: PointerEvent) {
  const r = track.value?.getBoundingClientRect()
  if (dragHit.value && r) dragHit.value = { id: dragHit.value.id, us: xToUs(e.clientX, r.left, r.width, dur.value) }
}
function hitUp() {
  if (dragHit.value) emit('moveHit', dragHit.value.id, dragHit.value.us)
  dragHit.value = null
}
function hitKey(e: KeyboardEvent, id: string, us: number) {
  const step = e.shiftKey ? 100_000 : 10_000
  if (e.key === 'ArrowLeft') { e.preventDefault(); emit('moveHit', id, Math.max(0, us - step)) }
  else if (e.key === 'ArrowRight') { e.preventDefault(); emit('moveHit', id, Math.min(dur.value, us + step)) }
}
function cueOfScene(sceneId: string) { return props.cuesheet?.cues.find((c) => c.scene_ids.includes(sceneId)) ?? null }
function pickScene(s: SceneSegment) { emit('select', cueOfScene(s.id)?.id ?? null); seek(s.start_us) }
onBeforeUnmount(() => video.value?.pause())
defineExpose({ video, seek })
</script>

<template>
  <section class="space-y-2" :aria-label="t('scoreStudio.player.label')">
    <div class="overflow-hidden rounded-xl border border-border bg-panel-2">
      <!-- the video element is the backend's proxy of the user's own file; no placeholder footage is ever shown -->
      <video v-if="!videoFailed" ref="video" :src="proxyUrl(asset.id)" class="mx-auto block max-h-[46vh] w-full bg-panel-2 object-contain" preload="metadata" playsinline :aria-label="t('scoreStudio.player.video')" @timeupdate="onTimeUpdate" @play="playing = true" @pause="playing = false" @error="videoFailed = true"></video>
      <p v-else role="alert" class="p-6 text-sm text-text-dim">{{ t('scoreStudio.player.failed') }}</p>
    </div>

    <div class="flex items-center gap-2">
      <button type="button" :class="BTN_ICON" :aria-label="playing ? t('scoreStudio.player.pause') : t('scoreStudio.player.play')" :disabled="videoFailed" @click="toggle">
        <PauseIcon v-if="playing" class="h-5 w-5" /><PlayIcon v-else class="h-5 w-5" />
      </button>
      <output class="font-mono text-xs tabular-nums text-text-dim" aria-live="off">{{ formatUs(playheadUs) }} / {{ formatUs(asset.duration_us) }}</output>
      <button v-if="cuesheet && cuesheet.cues.length" type="button" class="ms-auto rounded-lg border border-border px-2.5 py-1 text-xs hover:bg-hover" :class="FOCUS" @click="emit('addHit')">{{ t('scoreStudio.player.addHit') }}</button>
    </div>

    <!-- timeline: one focusable slider; blocks and markers are real buttons -->
    <div ref="track" class="relative h-20 cursor-pointer select-none rounded-lg border border-border bg-panel-2" role="slider" tabindex="0" :aria-label="t('scoreStudio.player.timeline')" aria-valuemin="0" :aria-valuemax="Math.round(asset.duration_us / 1000)" :aria-valuenow="Math.round(playheadUs / 1000)" :aria-valuetext="formatUs(playheadUs)" :class="FOCUS" @click="trackClick" @keydown="trackKey">
      <div v-for="(d, i) in dialogue" :key="`d${i}`" class="absolute bottom-0 h-2 bg-status-running/50" :style="{ left: pct(d.start_us, dur) + '%', width: Math.max(0.2, pct(d.end_us - d.start_us, dur)) + '%' }" :title="t('scoreStudio.player.dialogue')"></div>
      <template v-if="cuesheet">
        <button v-for="c in cuesheet.cues" :key="c.id" type="button" tabindex="-1" class="absolute top-1 h-8 overflow-hidden rounded border px-1 text-start text-[11px] leading-8 whitespace-nowrap" :class="c.id === selectedCueId ? 'border-accent1 bg-accent1/25 text-text' : 'border-border bg-panel text-text-dim hover:bg-hover'" :style="{ left: pct(c.start_us, dur) + '%', width: Math.max(0.5, pct(c.end_us - c.start_us, dur)) + '%' }" :aria-label="`${c.title || t('scoreStudio.cue.untitled')} ${formatUs(c.start_us)}`" @click.stop="emit('select', c.id); seek(c.start_us)">{{ c.title || c.role }}</button>
      </template>
      <div v-for="s in scenes.slice(1)" :key="s.id" class="pointer-events-none absolute top-0 h-full w-px bg-text-dim/50" :style="{ left: pct(s.start_us, dur) + '%' }" aria-hidden="true"></div>
      <template v-if="cuesheet">
        <button v-for="h in cuesheet.hit_points" :key="h.id" type="button" class="absolute bottom-3 -ms-2 h-5 w-4 touch-none rounded-sm bg-accent1-strong text-[0px]" :class="FOCUS" :style="{ left: pct(dragHit?.id === h.id ? dragHit.us : h.target_us, dur) + '%' }" :aria-label="t('scoreStudio.player.hit', { kind: t(`scoreStudio.hitKind.${h.kind}`), time: formatUs(h.target_us) })" @click.stop @pointerdown.stop="hitDown($event, h.id, h.target_us)" @pointermove="hitMove" @pointerup="hitUp" @keydown.stop="hitKey($event, h.id, h.target_us)">{{ h.kind }}</button>
      </template>
      <div class="pointer-events-none absolute top-0 h-full w-0.5 bg-[var(--tl-playhead)]" :style="{ left: pct(playheadUs, dur) + '%' }" aria-hidden="true"></div>
    </div>

    <!-- scene thumbnails -->
    <div class="flex items-end gap-2 overflow-x-auto pb-1" role="list" :aria-label="t('scoreStudio.player.scenes', { n: scenes.length })">
      <button v-for="s in scenes" :key="s.id" type="button" role="listitem" class="w-28 shrink-0 rounded-lg border p-1 text-start text-[11px]" :class="[FOCUS, cueOfScene(s.id)?.id === selectedCueId && selectedCueId ? 'border-accent1' : 'border-border hover:bg-hover']" @click="pickScene(s)">
        <img v-if="!failedThumbs.has(s.id)" :src="thumbUrl(asset.id, s.id)" :alt="t('scoreStudio.player.sceneAlt', { n: s.idx + 1 })" class="aspect-video w-full rounded bg-panel-2 object-cover" loading="lazy" @error="failedThumbs.add(s.id)" />
        <span v-else class="flex aspect-video w-full items-center justify-center rounded bg-panel-2 text-text-dim">{{ t('scoreStudio.player.noThumb') }}</span>
        <span class="mt-1 block truncate text-text-dim">{{ s.idx + 1 }} - {{ formatUs(s.start_us) }}</span>
        <span v-if="s.vlm_emotion" class="block truncate">{{ s.vlm_emotion }}<template v-if="heuristic || s.vlm_model === 'none'"> ({{ t('scoreStudio.player.heuristic') }})</template></span>
      </button>
    </div>
  </section>
</template>
