/**
 * The polyphonic synthesizer kernel, kept as plain ES2019 JavaScript text in SYNTH_SOURCE (the pattern of
 * audio/mixPro/proDsp.ts): the AudioWorklet module is this text plus a small processor, and the unit tests, the offline
 * renders and the headless-Chromium measurements evaluate the same text with `new Function`, so a live note, an offline
 * bounce and a test measure one implementation. No network, no samples, no files.
 *
 * Voice: two oscillators (saw / square / triangle / sine / band-limited wavetable) each with 1..8 unison voices, detune
 * and stereo spread, polyBLEP anti-aliasing on saw and square, mip-mapped additive wavetables (no aliasing above Nyquist);
 * a zero-delay-feedback state-variable filter (LP / HP / BP) with a cutoff envelope and key tracking; an amplitude ADSR
 * and a filter ADSR; two LFOs (sine, triangle, saw, square, sample-and-hold) with a start delay; an 8-slot modulation
 * matrix (sources: lfo1, lfo2, ampEnv, fltEnv, velocity, key, wheel, bend; destinations: pitch, cutoff, res, amp, detune,
 * pan, wtpos, pw). Polyphony 1..32 with voice stealing (oldest or quietest); a stolen voice is faded over 4 ms in a spare
 * slot while the new note starts, so stealing does not click. Everything random (unison phase, sample-and-hold) comes
 * from a seeded generator: the same notes give the same samples. The output passes a soft-clip stage (linear below 0.7,
 * smooth knee above, bounded by 1.0) so a full chord can never clip the converter.
 */

export const SYNTH_SOURCE = String.raw`
var TWO_PI = Math.PI * 2;
var BLK = 16;
var WT_SIZE = 2048;
var WT_LEVELS = 10;
var WT_FRAMES = 4;
var SRC_NAMES = ['lfo1', 'lfo2', 'ampEnv', 'fltEnv', 'velocity', 'key', 'wheel', 'bend'];
var DST_NAMES = ['pitch', 'cutoff', 'res', 'amp', 'detune', 'pan', 'wtpos', 'pw'];

function makeRng(seed) {
  var s = (seed >>> 0) || 1;
  return function () { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
function softClip(x) {
  var a = Math.abs(x);
  if (a <= 0.7) return x;
  var y = 0.7 + 0.3 * Math.tanh((a - 0.7) / 0.3);
  return x < 0 ? -y : y;
}
function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }

function defaultPatch() {
  return {
    name: 'Init',
    master: 0.5,
    bendRange: 2,
    poly: { voices: 8, steal: 'oldest' },
    osc: [
      { wave: 'saw', level: 1, semis: 0, cents: 0, unison: 1, detune: 12, spread: 0.6, pw: 0.5, wt: 0 },
      { wave: 'saw', level: 0, semis: 0, cents: 0, unison: 1, detune: 12, spread: 0.6, pw: 0.5, wt: 0 }
    ],
    ampEnv: { a: 0.005, d: 0.2, s: 0.8, r: 0.15 },
    fltEnv: { a: 0.005, d: 0.3, s: 0.0, r: 0.2 },
    filter: { type: 'lp', cutoff: 18000, res: 0.1, envAmt: 0, keyTrack: 0 },
    lfo: [
      { wave: 'sine', rate: 5, delay: 0 },
      { wave: 'sine', rate: 0.5, delay: 0 }
    ],
    mod: []
  };
}

/* ---------- band-limited wavetables: WT_FRAMES frames x WT_LEVELS mip levels (level L keeps 1024>>L harmonics) ---------- */
function frameHarmonics(frame, nh) {
  var a = new Float64Array(nh + 1);
  for (var h = 1; h <= nh; h++) {
    if (frame === 0) a[h] = h === 1 ? 1 : 0;                                  /* sine */
    else if (frame === 1) a[h] = 1 / h;                                       /* saw */
    else if (frame === 2) a[h] = (h % 2) ? 1 / h : 0;                         /* square */
    else a[h] = (1 / h) * (0.5 + 0.5 * Math.cos(h * 0.9)) * ((h % 3 === 0) ? 1.6 : 0.6); /* organ-ish / formant-like */
  }
  return a;
}
var WT = null;
function buildWavetables() {
  if (WT) return WT;
  WT = [];
  for (var f = 0; f < WT_FRAMES; f++) {
    var levels = [];
    for (var L = 0; L < WT_LEVELS; L++) {
      var nh = 1024 >> L;
      if (nh < 1) nh = 1;
      var amps = frameHarmonics(f, nh);
      var tbl = new Float32Array(WT_SIZE + 1);
      var peak = 0;
      for (var i = 0; i < WT_SIZE; i++) {
        var s = 0;
        for (var h2 = 1; h2 <= nh; h2++) if (amps[h2] !== 0) s += amps[h2] * Math.sin(TWO_PI * h2 * i / WT_SIZE);
        tbl[i] = s;
        if (Math.abs(s) > peak) peak = Math.abs(s);
      }
      if (peak > 0) for (var j = 0; j < WT_SIZE; j++) tbl[j] /= peak;
      tbl[WT_SIZE] = tbl[0];
      levels.push(tbl);
    }
    WT.push(levels);
  }
  return WT;
}
function wtLevelFor(freq, sr) {
  var maxH = (sr * 0.45) / Math.max(freq, 1);
  var L = 0;
  while (L < WT_LEVELS - 1 && (1024 >> L) > maxH) L++;
  return L;
}
function tableRead(tbl, ph) {
  var p = ph * WT_SIZE, i = p | 0, fr = p - i;
  return tbl[i] + (tbl[i + 1] - tbl[i]) * fr;
}
function polyBlep(t, dt) {
  if (t < dt) { t /= dt; return t + t - t * t - 1; }
  if (t > 1 - dt) { t = (t - 1) / dt; return t * t + t + t + 1; }
  return 0;
}

function lfoShape(wave, ph, st) {
  if (wave === 'tri') return 4 * Math.abs(ph - 0.5) - 1;
  if (wave === 'saw') return 2 * ph - 1;
  if (wave === 'square') return ph < 0.5 ? 1 : -1;
  if (wave === 'sh') return st.sh;
  return Math.sin(TWO_PI * ph);
}

function createSynth(sampleRate, seed) {
  var sr = sampleRate;
  var rng = makeRng(seed || 12345);
  var patch = defaultPatch();
  var voices = [];
  var serial = 0;
  var wheel = 0, bend = 0, sustain = false;
  var tables = buildWavetables();
  var killSamples = Math.max(8, Math.round(0.004 * sr));
  var killStep = 1 / killSamples;

  function envCoef(t) { return Math.exp(-4.6 / (Math.max(t, 0.001) * sr)); }  /* about -40 dB in t seconds */

  function newVoice() {
    var v = { active: false, note: 60, vel: 1, born: 0, held: false, dying: false, kill: 1, sustained: false,
      stage: 0, level: 0, fstage: 0, flevel: 0, lfoPh: [0, 0], lfoSt: [{ sh: 0 }, { sh: 0 }], age: 0,
      ph: [[], []], pan: [[], []], z1: 0, z2: 0, z1r: 0, z2r: 0, relMul: 1, wtp: 0 };
    return v;
  }
  function ensurePool() {
    var want = clamp(patch.poly.voices | 0, 1, 32) + 8;
    while (voices.length < want) voices.push(newVoice());
  }
  function setPatch(p) {
    var d = defaultPatch();
    patch = {
      name: p.name || d.name, master: p.master == null ? d.master : p.master, bendRange: p.bendRange == null ? d.bendRange : p.bendRange,
      poly: Object.assign({}, d.poly, p.poly || {}),
      osc: [Object.assign({}, d.osc[0], (p.osc || [])[0] || {}), Object.assign({}, d.osc[1], (p.osc || [])[1] || {})],
      ampEnv: Object.assign({}, d.ampEnv, p.ampEnv || {}), fltEnv: Object.assign({}, d.fltEnv, p.fltEnv || {}),
      filter: Object.assign({}, d.filter, p.filter || {}),
      lfo: [Object.assign({}, d.lfo[0], (p.lfo || [])[0] || {}), Object.assign({}, d.lfo[1], (p.lfo || [])[1] || {})],
      mod: (p.mod || []).slice(0, 8).filter(function (m) { return SRC_NAMES.indexOf(m.src) >= 0 && DST_NAMES.indexOf(m.dst) >= 0; })
    };
    for (var o = 0; o < 2; o++) patch.osc[o].unison = clamp(patch.osc[o].unison | 0, 1, 8);
    ensurePool();
  }

  function activeCount() { var n = 0; for (var i = 0; i < voices.length; i++) if (voices[i].active && !voices[i].dying) n++; return n; }

  function startVoice(v, note, vel) {
    v.active = true; v.note = note; v.vel = clamp(vel, 0, 1); v.born = ++serial; v.held = true; v.dying = false; v.kill = 1;
    v.sustained = false; v.stage = 1; v.level = 0; v.fstage = 1; v.flevel = 0; v.age = 0; v.z1 = v.z2 = v.z1r = v.z2r = 0;
    v.lfoPh = [0, 0]; v.lfoSt = [{ sh: rng() * 2 - 1 }, { sh: rng() * 2 - 1 }]; v.relMul = 1;
    for (var o = 0; o < 2; o++) {
      var n = patch.osc[o].unison; v.ph[o] = []; v.pan[o] = [];
      for (var u = 0; u < n; u++) {
        v.ph[o].push(n === 1 ? 0 : rng());
        v.pan[o].push(n === 1 ? 0 : (u / (n - 1)) * 2 - 1);
      }
    }
  }

  function noteOn(note, velocity) {
    ensurePool();
    var vel = velocity > 1 ? velocity / 127 : velocity;
    var limit = clamp(patch.poly.voices | 0, 1, 32);
    if (activeCount() >= limit) {
      var victim = null, vi = -1;
      for (var i = 0; i < voices.length; i++) {
        var c = voices[i];
        if (!c.active || c.dying) continue;
        if (victim === null) { victim = c; vi = i; continue; }
        if (patch.poly.steal === 'quietest') { if (c.level < victim.level || (c.level === victim.level && c.born < victim.born)) { victim = c; vi = i; } }
        else if (c.born < victim.born) { victim = c; vi = i; }
      }
      if (victim) { victim.dying = true; victim.held = false; }
    }
    var slot = null;
    for (var k = 0; k < voices.length; k++) if (!voices[k].active) { slot = voices[k]; break; }
    if (!slot) { slot = voices[0]; for (var m = 1; m < voices.length; m++) if (voices[m].born < slot.born) slot = voices[m]; }
    startVoice(slot, note, vel);
  }
  function releaseVoice(v) { v.held = false; v.stage = 4; v.fstage = 4; }
  function noteOff(note) {
    for (var i = 0; i < voices.length; i++) {
      var v = voices[i];
      if (v.active && !v.dying && v.held && v.note === note) {
        if (sustain) v.sustained = true; else releaseVoice(v);
        v.held = false;
      }
    }
  }
  function setSustain(down) {
    sustain = !!down;
    if (!sustain) for (var i = 0; i < voices.length; i++) { var v = voices[i]; if (v.active && v.sustained) { v.sustained = false; releaseVoice(v); } }
  }
  function allNotesOff() { sustain = false; for (var i = 0; i < voices.length; i++) { var v = voices[i]; if (v.active && !v.dying) { v.sustained = false; releaseVoice(v); } } }

  function oscSample(o, v, u, f, dtBase, wtpos, pw) {
    var ph = v.ph[o][u], dt = dtBase;
    var w = patch.osc[o].wave, out;
    if (w === 'saw') { out = 2 * ph - 1; out -= polyBlep(ph, dt); }
    else if (w === 'square') {
      var p = clamp(pw, 0.05, 0.95);
      out = ph < p ? 1 : -1; out += polyBlep(ph, dt); out -= polyBlep((ph + 1 - p) % 1, dt);
    }
    else if (w === 'tri') out = 4 * Math.abs(ph - 0.5) - 1;
    else if (w === 'sine') out = Math.sin(TWO_PI * ph);
    else {
      var L = wtLevelFor(f, sr), pos = clamp(wtpos, 0, 1) * (WT_FRAMES - 1), fi = Math.min(WT_FRAMES - 2, pos | 0), fr = pos - fi;
      out = tableRead(tables[fi][L], ph) * (1 - fr) + tableRead(tables[fi + 1][L], ph) * fr;
    }
    v.ph[o][u] = ph + dt; if (v.ph[o][u] >= 1) v.ph[o][u] -= 1;
    return out;
  }

  function render(L, R, start, len) {
    var master = patch.master, ae = patch.ampEnv, fe = patch.fltEnv, fl = patch.filter;
    var aA = 1 / Math.max(0.001 * sr, ae.a * sr), aD = envCoef(ae.d), aR = envCoef(Math.max(ae.r, 0.003));
    var fA = 1 / Math.max(0.001 * sr, fe.a * sr), fD = envCoef(fe.d), fR = envCoef(Math.max(fe.r, 0.003));
    var mod = patch.mod, modN = mod.length;
    var src = new Float64Array(8), dst = new Float64Array(8);
    var i = start, end = start + len;
    while (i < end) {
      var n = Math.min(BLK, end - i);
      for (var vi = 0; vi < voices.length; vi++) {
        var v = voices[vi];
        if (!v.active) continue;
        /* ---- control-rate: LFOs, filter envelope, modulation matrix ---- */
        for (var l = 0; l < 2; l++) {
          var lp = patch.lfo[l], old = v.lfoPh[l];
          v.lfoPh[l] = old + lp.rate * BLK / sr;
          if (v.lfoPh[l] >= 1) { v.lfoPh[l] -= Math.floor(v.lfoPh[l]); v.lfoSt[l].sh = rng() * 2 - 1; }
          var fade = lp.delay > 0 ? clamp(v.age / (lp.delay * sr), 0, 1) : 1;
          src[l] = lfoShape(lp.wave, v.lfoPh[l], v.lfoSt[l]) * fade;
        }
        if (v.fstage === 1) { v.flevel += fA * BLK; if (v.flevel >= 1) { v.flevel = 1; v.fstage = 2; } }
        else if (v.fstage === 2) { v.flevel = fe.s + (v.flevel - fe.s) * Math.pow(fD, BLK); }
        else if (v.fstage === 4) { v.flevel *= Math.pow(fR, BLK); }
        src[2] = v.level; src[3] = v.flevel; src[4] = v.vel; src[5] = (v.note - 60) / 60; src[6] = wheel; src[7] = bend;
        for (var d = 0; d < 8; d++) dst[d] = 0;
        for (var mi = 0; mi < modN; mi++) dst[DST_NAMES.indexOf(mod[mi].dst)] += src[SRC_NAMES.indexOf(mod[mi].src)] * mod[mi].amount;
        var semisMod = dst[0] + bend * patch.bendRange;
        var cutoffOct = dst[1] + v.flevel * fl.envAmt + (v.note - 60) / 12 * fl.keyTrack;
        var fc = clamp(fl.cutoff * Math.pow(2, cutoffOct), 20, 0.45 * sr);
        var res = clamp(fl.res + dst[2], 0, 1);
        var g = Math.tan(Math.PI * fc / sr), k = 2 - 1.96 * res;
        var a1 = 1 / (1 + g * (g + k)), a2 = g * a1, a3 = g * a2;
        var ampMul = Math.max(0, 1 + dst[3]);
        var panMod = dst[5];
        /* per-oscillator frequency step at control rate */
        var steps = [[], []], freqs = [[], []], gls = [[], []], grs = [[], []], o, u;
        for (o = 0; o < 2; o++) {
          var op = patch.osc[o];
          if (op.level <= 0) continue;
          var base = v.note + op.semis + op.cents / 100 + semisMod;
          for (u = 0; u < op.unison; u++) {
            var off = op.unison === 1 ? 0 : v.pan[o][u] * (op.detune + dst[4]) / 100;   /* cents -> semitones; +-detune cents at the outer voices */
            var f0 = 440 * Math.pow(2, (base + off - 69) / 12);
            freqs[o].push(f0); steps[o].push(clamp(f0 / sr, 0, 0.49));
            var pn = clamp(v.pan[o][u] * op.spread + panMod, -1, 1), ang = (pn + 1) * Math.PI / 4;
            gls[o].push(Math.cos(ang) * 1.4142); grs[o].push(Math.sin(ang) * 1.4142);
          }
        }
        /* ---- audio-rate ---- */
        for (var s = 0; s < n; s++) {
          if (v.dying) { v.kill -= killStep; if (v.kill <= 0) { v.active = false; v.dying = false; break; } }
          if (v.stage === 1) { v.level += aA; if (v.level >= 1) { v.level = 1; v.stage = 2; } }
          else if (v.stage === 2) { v.level = ae.s + (v.level - ae.s) * aD; }
          else if (v.stage === 4) { v.level *= aR; if (v.level < 0.00005) { v.active = false; break; } }
          var sl = 0, sr_ = 0;
          for (o = 0; o < 2; o++) {
            var op2 = patch.osc[o];
            if (op2.level <= 0) continue;
            var nu = op2.unison, norm = op2.level / Math.sqrt(nu);
            var wtpos = (op2.wt || 0) + dst[6], pw = op2.pw + dst[7];
            for (u = 0; u < nu; u++) {
              var x = oscSample(o, v, u, freqs[o][u], steps[o][u], wtpos, pw) * norm;
              sl += x * gls[o][u]; sr_ += x * grs[o][u];
            }
          }
          /* state-variable filter (Zavalishin TPT), one per channel */
          var yl, yr, hp, bp, lpv, v3;
          v3 = sl - v.z2; bp = a1 * v.z1 + a2 * v3; lpv = v.z2 + a2 * v.z1 + a3 * v3;
          v.z1 = 2 * bp - v.z1; v.z2 = 2 * lpv - v.z2;
          hp = sl - k * bp - lpv;
          yl = fl.type === 'hp' ? hp : (fl.type === 'bp' ? bp : lpv);
          v3 = sr_ - v.z2r; bp = a1 * v.z1r + a2 * v3; lpv = v.z2r + a2 * v.z1r + a3 * v3;
          v.z1r = 2 * bp - v.z1r; v.z2r = 2 * lpv - v.z2r;
          hp = sr_ - k * bp - lpv;
          yr = fl.type === 'hp' ? hp : (fl.type === 'bp' ? bp : lpv);
          var gain = v.level * ampMul * (0.4 + 0.6 * v.vel) * master * (v.dying ? v.kill : 1);
          L[i + s] += yl * gain; R[i + s] += yr * gain;
          v.age++;
        }
      }
      i += n;
    }
    /* output stage: transparent below 0.7, smooth tanh knee above it, never beyond +-1 (callers pass zero-filled buffers) */
    for (var q = start; q < end; q++) { L[q] = softClip(L[q]); R[q] = softClip(R[q]); }
  }

  setPatch(patch);
  return {
    setPatch: setPatch, getPatch: function () { return patch; }, noteOn: noteOn, noteOff: noteOff, setSustain: setSustain,
    allNotesOff: allNotesOff, render: render,
    setWheel: function (x) { wheel = clamp(x, 0, 1); }, setBend: function (x) { bend = clamp(x, -1, 1); },
    voiceCount: function () { var n = 0; for (var i = 0; i < voices.length; i++) if (voices[i].active) n++; return n; },
    heldCount: function () { var n = 0; for (var i = 0; i < voices.length; i++) if (voices[i].active && !voices[i].dying && voices[i].stage !== 4) n++; return n; },
    sampleRate: sr
  };
}

function renderNotes(sampleRate, patch, notes, seconds, seed) {
  var s = createSynth(sampleRate, seed);
  s.setPatch(patch);
  var total = Math.round(seconds * sampleRate), L = new Float32Array(total), R = new Float32Array(total);
  var ev = [];
  notes.forEach(function (n) {
    ev.push({ t: Math.round(n.start * sampleRate), on: true, note: n.note, vel: n.velocity == null ? 100 : n.velocity });
    ev.push({ t: Math.round((n.start + n.duration) * sampleRate), on: false, note: n.note });
  });
  ev.sort(function (a, b) { return a.t - b.t || (a.on ? 1 : 0) - (b.on ? 1 : 0); });
  var pos = 0, e = 0;
  while (pos < total) {
    while (e < ev.length && ev[e].t <= pos) { if (ev[e].on) s.noteOn(ev[e].note, ev[e].vel); else s.noteOff(ev[e].note); e++; }
    var next = e < ev.length ? Math.min(ev[e].t, total) : total;
    var len = Math.max(1, Math.min(next - pos, 512));
    s.render(L, R, pos, len);
    pos += len;
  }
  return { left: L, right: R, sampleRate: sampleRate };
}
`

/** The AudioWorklet module: the kernel plus a processor that takes {type:'on'|'off'|'patch'|...} messages. */
export const SYNTH_PROCESSOR_NAME = 'l23-synth'
export function synthWorkletSource(): string {
  return `${SYNTH_SOURCE}
class L23Synth extends AudioWorkletProcessor {
  constructor() {
    super();
    this.s = createSynth(sampleRate, 1);
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'patch') this.s.setPatch(m.patch);
      else if (m.type === 'on') this.s.noteOn(m.note, m.velocity);
      else if (m.type === 'off') this.s.noteOff(m.note);
      else if (m.type === 'sustain') this.s.setSustain(m.down);
      else if (m.type === 'wheel') this.s.setWheel(m.value);
      else if (m.type === 'bend') this.s.setBend(m.value);
      else if (m.type === 'panic') this.s.allNotesOff();
    };
  }
  process(inputs, outputs) {
    const o = outputs[0];
    if (!o || o.length < 1) return true;
    const L = o[0], R = o[1] || o[0];
    L.fill(0); if (R !== L) R.fill(0);
    this.s.render(L, R, 0, L.length);
    return true;
  }
}
registerProcessor('${SYNTH_PROCESSOR_NAME}', L23Synth);
`
}
