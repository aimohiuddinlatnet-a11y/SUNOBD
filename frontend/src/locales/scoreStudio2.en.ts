// Score Studio additions (English): the preview panel. Own top-level namespace so it never overwrites scoreStudio.
export default {
  scoreStudio2: {
    sum: {
      reportTotals: 'The report itself lists {n} hits and {h} of them honoured. A cue sheet hit that the report does not list counts as not measured above.',
    },
    reason: {
      STRETCH_CAP: 'The target needs more stretch than the policy allows, so it was not forced.',
      DISPLACED: 'Another, heavier hit took its place, so this one was left.',
    },
    export: {
      encoders: 'Encoders found: {list}. FFmpeg build licence: {license}.',
      encodersNone: 'No audio encoder was reported by FFmpeg.',
      mp3Off: 'MP3 is switched off: this FFmpeg build has no MP3 encoder. WAV and FLAC still work.',
    },
    preview: {
      db: '{v} dB',
      driftValue: '{max} ms (p95 {p95} ms)',
      seconds: '{v} s',
      title: 'Preview with video',
      hint: 'Renders the fast preview mix (not the final export) and plays it against the video. Music is lowered where the video has speech.',
      render: 'Render preview',
      rendering: 'Rendering preview…',
      play: 'Play with video',
      stop: 'Stop',
      dialogue: 'Hear the original video audio (dialogue) with the music',
      needTakes: 'Generate or choose takes first: the preview mixes the chosen takes.',
      failed: 'The preview could not be rendered.',
      playFailed: 'The browser did not start playback.',
      waveAlt: 'Waveform of the preview music; shaded bands are the speech regions where the music is lowered',
      renderTime: 'Preview render time',
      levelInside: 'Music level in speech',
      levelOutside: 'Music level elsewhere',
      duckDepth: 'Lowered by',
      drift: 'Audio to video offset (max)',
      p95: 'p95',
      noDialogue: 'No speech was detected in this video, so the music is not lowered anywhere.',
    },
  },
}
