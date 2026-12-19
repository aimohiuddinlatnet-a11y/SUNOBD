// VID-024: with the VLM disabled / not installed the UI says so ("heuristic"): import hint + per-scene emotion label.
import { describe, expect, it } from 'vitest'
import ImportPanel from '../../src/components/score/studio/ImportPanel.vue'
import VideoTimeline from '../../src/components/score/studio/VideoTimeline.vue'
import { mountWith } from './helpers'

const asset = { id: 'vid1', container: 'mp4', video_codec: 'h264', width: 1920, height: 1080, fps_num: 25, fps_den: 1, frame_count: 750, duration_us: 30_000_000, vfr: false } as never
const scene = (vlm_model: string) => [{ id: 's0', video_id: 'v', idx: 0, start_frame: 0, end_frame: 750, start_us: 0, end_us: 30e6, boundary_type: 'start', boundary_conf: 1, vlm_emotion: 'calm', vlm_model }] as never
const tl = (vlm_model: string, heuristic: boolean) => mountWith(VideoTimeline, { asset, scenes: scene(vlm_model), dialogue: [], cuesheet: null, selectedCueId: null, playheadUs: 0, heuristic })

describe('VID-024 heuristic label', () => {
  it('import panel states the heuristic fallback when the VLM is not available (and when capabilities are unknown)', () => {
    for (const capabilities of [{ vlm_available: false }, null]) {
      const w = mountWith(ImportPanel, { busy: '', attested: true, capabilities, useVlm: false, disabled: false })
      expect(w.text()).toContain('labelled heuristic')
      expect(w.find('input[type=checkbox]').attributes('disabled')).toBeDefined()
    }
  })
  it('import panel hides the hint when a VLM is installed', () => {
    const w = mountWith(ImportPanel, { busy: '', attested: true, capabilities: { vlm_available: true }, useVlm: true, disabled: false })
    expect(w.text()).not.toContain('labelled heuristic')
  })
  it('scene emotion from vlm_model "none" carries the (heuristic) label; a real VLM scene does not', () => {
    expect(tl('none', true).text()).toContain('calm (heuristic)')
    expect(tl('qwen3-vl', false).text()).not.toContain('(heuristic)')
  })
})
