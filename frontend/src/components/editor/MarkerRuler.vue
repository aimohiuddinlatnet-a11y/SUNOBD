<script setup lang="ts">
// Markers drawn on the ruler (DAW-011): a flag per marker with its name; click to go there, drag to move,
// double-click to rename, Delete to remove. Placed inside the ruler's own box (EditorPage), so x = t * pxPerSecond.
import { ref } from 'vue'
import type { Marker } from '../../audio/markers'

const props = defineProps<{ markers: Marker[]; pxPerSecond: number }>()
const emit = defineEmits<{
  (e: 'seek', t: number): void
  (e: 'move', id: string, t: number, commit: boolean): void
  (e: 'rename', id: string, name: string): void
  (e: 'remove', id: string): void
}>()

const drag = ref<{ id: string; startX: number; t0: number; moved: boolean } | null>(null)

function down(m: Marker, e: PointerEvent): void {
  e.stopPropagation()
  drag.value = { id: m.id, startX: e.clientX, t0: m.t, moved: false }
  ;(e.currentTarget as Element).setPointerCapture?.(e.pointerId)
}
function move(e: PointerEvent): void {
  const d = drag.value
  if (!d) return
  const dx = e.clientX - d.startX
  if (Math.abs(dx) > 3) d.moved = true
  if (d.moved) emit('move', d.id, Math.max(0, d.t0 + dx / props.pxPerSecond), false)
}
function up(m: Marker): void {
  const d = drag.value
  drag.value = null
  if (!d) return
  if (d.moved) emit('move', d.id, m.t, true)
  else emit('seek', m.t)
}
function rename(m: Marker): void {
  const name = window.prompt('Marker name', m.name)
  if (name != null && name.trim()) emit('rename', m.id, name)
}
function key(m: Marker, e: KeyboardEvent): void {
  if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); emit('remove', m.id) }
  else if (e.key === 'Enter') { e.preventDefault(); emit('seek', m.t) }
  else if (e.key === 'F2') { e.preventDefault(); rename(m) }
}
</script>

<template>
  <div
    v-for="m in markers" :key="m.id"
    class="absolute top-0 bottom-0 z-[15] flex cursor-pointer items-start border-l-2 pl-0.5 text-[10px] font-medium leading-none"
    :class="m.section ? 'border-status-done text-status-done' : 'border-accent2 text-accent2'"
    :style="{ left: m.t * pxPerSecond + 'px' }"
    :title="`${m.name} (${m.t.toFixed(2)} s) - click to go, drag to move, double-click to rename, Delete to remove`"
    tabindex="0" role="button" :aria-label="`Marker ${m.name} at ${m.t.toFixed(2)} seconds`" data-testid="ruler-marker"
    @pointerdown="down(m, $event)" @pointermove="move" @pointerup="up(m)" @click.stop @dblclick.stop="rename(m)" @keydown="key(m, $event)"
  >
    <span class="pointer-events-none mt-0.5 max-w-[9rem] truncate rounded-r bg-panel/90 px-1 py-0.5">{{ m.name }}</span>
  </div>
</template>
