/* EXIT404 — static build.
   All room content lives in rooms.json. This file holds the component library
   (how a safe, a note, a crate look) and the engine: corridor, timer, evidence
   gate, recorded trace. The agent panel replays an authored trace; it does not
   call a language model. Gating is enforced here: the panel only ever cites
   object ids present in state.opened. */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

/* first person is the entry view; ?view=2d asks for the 2D room instead */
const TWO_D = new URLSearchParams(location.search).get('view') === '2d';
let ROOMS = [];
let PIPE = [];
let BENCH = '';
const CHAT = { say: {}, intent: {}, modes: {} };
let chatMode = 'trace';
const state = { idx: 0, opened: new Set(), anim: {}, hint: 0, cleared: {}, view: 'corridor', times: {}, kept: {}, hints: {}, room: null };

let remain = 0, tickId = null;
const room = () => ROOMS[state.idx] || { objects: [], tokens: {}, hints: [] };
const objects = () => room().objects || [];

/* ---------------- component library ---------------- */
const COMPONENT = {
  safe: o => `<div class="body"></div>
    <div class="pad"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
    <div class="dial"></div><div class="led"></div>
    ${o.stencil ? `<div class="stencil">${o.stencil}</div>` : ''}
    <div class="hs"></div>
    ${o.tag ? `<div class="tag">${o.tag}</div>` : ''}`,
  note: o => `<div class="pin"></div>
    <div class="txt">${o.onPaper || ''}</div><div class="hs"></div>`,
  box: o => `<div class="lid"></div><div class="tape"></div>
    <div class="label"><b>${(o.onBox || [''])[0]}</b><span>${(o.onBox || ['', ''])[1] || ''}</span></div>
    <div class="hs"></div>`,
  drawer: () => `<div class="face"></div>
    <div class="h" style="top:22%"></div><div class="h" style="top:78%"></div>
    <div class="gap"></div>
    <div class="drawer"><span class="key"><i class="bow"></i><i class="shaft"></i><i class="t1"></i><i class="t2"></i></span></div>
    <div class="hs"></div>`,
  crate: o => `<div class="cbody"></div><div class="slat"></div><div class="slat" style="top:44%"></div>
    ${o.stencil ? `<div class="stencil2">${o.stencil}</div>` : ''}<div class="hs"></div>`,
  book: () => `<div class="cover"></div><div class="pages"></div><div class="hs"></div>`,
  prop: () => `<div class="hs"></div>`
};

/* how a prop meets the room: on the wall, on the floor, on a shelf the engine
   draws under it, or on the desk the room already has. The engine only draws a
   shelf where the data asks for one, so nothing floats. */
const DEFAULT_REST = { note: 'wall', safe: 'wall', box: 'shelf', book: 'shelf', prop: 'shelf', crate: 'floor', drawer: 'floor' };

const DRESSING = {
  tile: d => `<div class="d-tile" style="${d.style || ''}"></div>`,
  glow: d => `<div class="d-glow" style="${d.style || ''}"></div>`,
  cab: d => `<div class="d-cab" style="${d.style || ''}"></div>`,
  frame: d => `<div class="d-frame" style="${d.style || ''}"></div>`,
  rug: d => `<div class="d-rug" style="${d.style || ''}"></div>`,
  desk: d => `<div class="d-desk" style="${d.style || ''}"></div>`,
  lamp: d => `<div class="d-lamp" style="${d.style || ''}"></div>`,
  tlamp: d => `<div class="d-tlamp" style="${d.style || ''}"></div>`,
  crate: d => `<div class="d-crate" style="${d.style || ''}"></div>`,
  stack: d => `<div class="d-stack" style="${d.style || ''}"></div>`,
  board: d => `<div class="d-board" style="${d.style || ''}"></div>`,
  hazard: d => `<div class="d-hazard" style="${d.style || ''}"></div>`,
  hatch: d => `<div class="d-hatch" style="${d.style || ''}"></div>`,
  wheel: d => `<div class="d-wheel" style="${d.style || ''}"></div>`,
  pipe: d => `<div class="d-pipe" style="${d.style || ''}"></div>`,
  water: d => `<div class="d-water" style="${d.style || ''}"></div>`,
  shelf: d => `<div class="d-shelf" style="${d.style || ''}"><i style="top:24%"></i><i style="top:48%"></i><i style="top:72%"></i>
    <b style="left:10px;bottom:76%;width:44px;height:26px"></b><b style="left:62px;bottom:76%;width:34px;height:18px"></b>
    <b style="left:14px;bottom:52%;width:38px;height:22px"></b><b style="left:58px;bottom:52%;width:52px;height:26px"></b>
    <b style="left:20px;bottom:28%;width:46px;height:20px"></b></div>`,
  chair: d => `<div class="d-chair" style="${d.style || ''}"><i class="b"></i><i class="s"></i><i class="l1"></i><i class="l2"></i></div>`,
  debris: d => `<div class="d-debris" style="${d.style || ''}"></div>`,
  books: d => `<div class="d-books" style="${d.style || ''}">
    <b style="bottom:6%"></b><b style="bottom:30%"></b><b style="bottom:56%"></b><b style="bottom:82%"></b>
    <i style="left:6%;bottom:6%;width:9%;height:18%"></i><i style="left:17%;bottom:6%;width:7%;height:15%"></i>
    <i style="left:26%;bottom:6%;width:8%;height:19%"></i><i style="left:60%;bottom:6%;width:7%;height:14%"></i>
    <i style="left:69%;bottom:6%;width:9%;height:17%"></i>
    <i style="left:6%;bottom:30%;width:8%;height:24%"></i><i style="left:15%;bottom:30%;width:7%;height:20%"></i>
    <i style="left:23%;bottom:30%;width:9%;height:26%"></i><i style="left:33%;bottom:30%;width:6%;height:18%"></i>
    <i style="left:40%;bottom:30%;width:8%;height:23%"></i><i style="left:49%;bottom:30%;width:7%;height:21%"></i>
    <i style="left:62%;bottom:30%;width:9%;height:25%"></i><i style="left:72%;bottom:30%;width:7%;height:19%"></i>
    <i style="left:6%;bottom:56%;width:7%;height:22%"></i><i style="left:14%;bottom:56%;width:9%;height:25%"></i>
    <i style="left:24%;bottom:56%;width:6%;height:18%"></i><i style="left:31%;bottom:56%;width:8%;height:24%"></i>
    <i style="left:41%;bottom:56%;width:7%;height:20%"></i><i style="left:56%;bottom:56%;width:9%;height:23%"></i>
    <i style="left:66%;bottom:56%;width:7%;height:19%"></i><i style="left:74%;bottom:56%;width:8%;height:22%"></i>
    <i style="left:8%;bottom:82%;width:8%;height:14%"></i><i style="left:18%;bottom:82%;width:7%;height:12%"></i>
    <i style="left:27%;bottom:82%;width:9%;height:15%"></i><i style="left:52%;bottom:82%;width:7%;height:13%"></i>
    <i style="left:61%;bottom:82%;width:9%;height:15%"></i>
  </div>`,
  win: d => `<div class="d-win" style="${d.style || ''}"></div>`,
  spill: d => `<div class="d-spill" style="${d.style || ''}"></div>`,
  label: d => `<div class="d-label" style="${d.style || ''}">${d.text || ''}</div>`
};

/* ---------------- shell timecode ----------------
   The header clock is a recording timecode: it counts up, so the only
   countdown on screen is the room clock in the room header. */
let tcSecs = 0;
function renderTC() {
  const el = $('#tc');
  if (!el) return;
  const h = Math.floor(tcSecs / 3600), m = Math.floor((tcSecs % 3600) / 60), s = tcSecs % 60;
  el.textContent = [h, m, s].map(v => String(v).padStart(2, '0')).join(':');
}

/* ---------------- timer ---------------- */
const fmtTime = s => String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');

function renderTimer() {
  const el = $('#timer');
  if (!el) return;
  el.querySelector('b').textContent = fmtTime(remain);
  el.classList.toggle('low', remain <= 60);
}
function startTimer() {
  stopTimer();
  renderTimer();
  tickId = setInterval(() => {
    if (state.view !== 'room') return;
    remain -= 1;
    state.times[room().id] = remain;
    if (remain <= 0) { remain = 0; renderTimer(); stopTimer(); resetRoom(); return; }
    renderTimer();
  }, 1000);
}
function stopTimer() { if (tickId) { clearInterval(tickId); tickId = null; } }
function resetRoom() {
  state.opened.clear();
  state.anim = {};
  state.hint = 0;
  remain = room().timer || 300;
  state.times[room().id] = remain;
  closeCard();
  syncRoom();
  renderTimer();
  startTimer();
  toast('Time expired · room reset');
}

/* ---------------- sound ----------------
   Every room names a recipe in rooms.json ("sound"). Each recipe is synthesised
   here with Web Audio: no files to ship, nothing to license. The context is
   only built on the click that opens a door, which is a user gesture, so the
   browser's autoplay rules are satisfied. */
const SFX = (() => {
  let ctx = null, master = null;
  function ac() {
    if (ctx) { if (ctx.state === 'suspended') ctx.resume(); return ctx; }
    const C = window.AudioContext || window.webkitAudioContext;
    if (!C) return null;
    ctx = new C();
    master = ctx.createGain();
    master.gain.value = 0.5;
    master.connect(ctx.destination);
    return ctx;
  }
  function noise(c, secs) {
    const b = c.createBuffer(1, Math.max(1, Math.floor(c.sampleRate * secs)), c.sampleRate);
    const d = b.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    return b;
  }
  function burst(c, t, dur, freq, q, peak, type) {
    const src = c.createBufferSource();
    src.buffer = noise(c, dur);
    const f = c.createBiquadFilter();
    f.type = type || 'bandpass';
    f.frequency.value = freq; f.Q.value = q || 1;
    const g = c.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + 0.015);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(f).connect(g).connect(master);
    src.start(t); src.stop(t + dur + 0.02);
  }
  function tone(c, t, dur, f0, f1, peak, type) {
    const o = c.createOscillator();
    o.type = type || 'sine';
    o.frequency.setValueAtTime(f0, t);
    if (f1 && f1 !== f0) o.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t + dur);
    const g = c.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(master);
    o.start(t); o.stop(t + dur + 0.02);
  }

  const RECIPES = {
    /* archive door: dry hinge under load, then the latch */
    creak(c, t) {
      const o = c.createOscillator();
      o.type = 'sawtooth';
      o.frequency.setValueAtTime(56, t);
      for (let i = 1; i <= 7; i++) o.frequency.linearRampToValueAtTime(56 + i * 9 + Math.random() * 7, t + i * 0.14);
      const bp = c.createBiquadFilter();
      bp.type = 'bandpass'; bp.frequency.value = 640; bp.Q.value = 7;
      const g = c.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.13, t + 0.10);
      g.gain.setValueAtTime(0.09, t + 0.86);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 1.24);
      o.connect(bp).connect(g).connect(master);
      o.start(t); o.stop(t + 1.3);
      burst(c, t + 0.02, 0.07, 1500, 3, 0.07);
      burst(c, t + 1.16, 0.11, 2500, 2.4, 0.15);
    },
    /* cold storage: steel door off a rusted hinge, then water finding the floor */
    metal(c, t) {
      [318, 507, 742, 1183, 1731].forEach((f, i) => tone(c, t, 0.9 + i * 0.26, f, f * 0.994, 0.09 / (i + 1), 'triangle'));
      burst(c, t, 0.07, 5200, 1.4, 0.20, 'highpass');
      burst(c, t + 0.05, 0.22, 620, 0.8, 0.12);
      tone(c, t + 0.95, 0.34, 940, 430, 0.05, 'sine');
      tone(c, t + 1.42, 0.28, 780, 360, 0.03, 'sine');
    },
    /* reading room: paper, board and a light wooden door */
    paper(c, t) {
      for (let i = 0; i < 5; i++) burst(c, t + i * 0.085, 0.15, 2500 + Math.random() * 2600, 1.1, 0.10 - i * 0.007);
      tone(c, t + 0.08, 0.55, 188, 118, 0.05, 'sine');
      burst(c, t + 0.62, 0.09, 900, 2.2, 0.07);
    },
    /* obsidian and ivory: a resonant stone room, the door barely sounds */
    chime(c, t) {
      tone(c, t, 2.3, 523, 523, 0.09, 'sine');
      tone(c, t + 0.02, 1.9, 784, 787, 0.05, 'sine');
      tone(c, t + 0.06, 1.4, 1046, 1043, 0.03, 'sine');
      burst(c, t, 0.55, 900, 0.6, 0.05);
      burst(c, t + 0.1, 0.30, 300, 0.7, 0.07);
    },
    /* The storm is heard from inside the room. */
    thunder(c, t) {
      const src = c.createBufferSource();
      src.buffer = noise(c, 3);
      const lp = c.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(1000, t);
      lp.frequency.exponentialRampToValueAtTime(140, t + 2.4);
      const g = c.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.19, t + 0.12);
      g.gain.exponentialRampToValueAtTime(0.07, t + 0.75);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 2.9);
      src.connect(lp).connect(g).connect(master);
      src.start(t); src.stop(t + 3);
      burst(c, t, 0.11, 920, 1.1, 0.055);
      tone(c, t + 0.04, 2.2, 62, 36, 0.075, 'sine');
      burst(c, t + 1.5, 0.5, 240, 0.6, 0.035);
    },
    /* industrial lockdown: shutter and bar */
    heavy(c, t) {
      burst(c, t, 0.15, 900, 0.8, 0.26, 'lowpass');
      tone(c, t + 0.02, 1.1, 54, 32, 0.22, 'sine');
      [196, 293, 431].forEach((f, i) => tone(c, t + 0.03, 1.4 + i * 0.3, f, f * 0.978, 0.11 / (i + 1), 'square'));
      burst(c, t + 1.35, 0.13, 700, 1.2, 0.14, 'lowpass');
    },
    /* a tape tearing: the sound of the solve moment */
    glitch(c, t) {
      burst(c, t, 0.10, 3200, 0.7, 0.15, 'highpass');
      burst(c, t + 0.13, 0.15, 1400, 1.2, 0.12);
      tone(c, t + 0.02, 0.5, 340, 58, 0.09, 'sawtooth');
      burst(c, t + 0.42, 0.20, 900, 0.9, 0.09, 'lowpass');
    },
    /* case file: a lock coming open in a folder */
    lock(c, t) {
      burst(c, t, 0.22, 2200, 0.9, 0.12);
      [0, 0.09, 0.17, 0.25].forEach((d, i) => burst(c, t + 0.28 + d, 0.055, 1800 + i * 420, 4, 0.10));
      tone(c, t + 0.58, 0.7, 250, 170, 0.08, 'sine');
      burst(c, t + 0.62, 0.18, 1200, 1.6, 0.07);
    }
  };

  function play(name) {
    if (muted) return;
    const c = ac();
    if (!c) return;
    const fn = RECIPES[name] || RECIPES.creak;
    try { fn(c, c.currentTime + 0.02); } catch (e) { /* sound is optional, never fatal */ }
  }

  /* room ambience: one looping bed, faded in on entry and out on the way back.
     Rain is filtered noise, so it needs no audio file and no licence. */
  let ambSrc = null, ambGain = null;
  function amb(kind) {
    if (muted) return;
    const c = ac();
    if (!c || !kind) return;
    ambStop();
    const src = c.createBufferSource();
    src.buffer = noise(c, 4);
    src.loop = true;
    const hp = c.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 340;
    const lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 1350;
    const g = c.createGain();
    g.gain.setValueAtTime(0.0001, c.currentTime);
    g.gain.exponentialRampToValueAtTime(0.0035, c.currentTime + 1.8);
    src.connect(hp).connect(lp).connect(g).connect(master);
    src.start();
    ambSrc = src; ambGain = g;
  }
  function ambStop() {
    if (!ambSrc || !ctx) return;
    const c = ctx, s = ambSrc, g = ambGain;
    ambSrc = null; ambGain = null;
    try {
      g.gain.cancelScheduledValues(c.currentTime);
      g.gain.setValueAtTime(g.gain.value, c.currentTime);
      g.gain.exponentialRampToValueAtTime(0.0001, c.currentTime + 0.5);
      s.stop(c.currentTime + 0.6);
    } catch (e) { /* already stopped */ }
  }
  /* ---------------- room music ----------------
     A soft bed heard through a small speaker: two detuned oscillators per note
     so it beats slowly, a band-limited speaker chain, a quiet static bed and
     the odd crackle. All synthesised, so there is no file and no licence. */
  const MOODS = {
    /* archive hum: a held A with its fifth, the sound of a room with power in it */
    hum:    { notes: [110, 164.8, 220], wave: 'sine', hp: 160, lp: 1900, stat: .008, lfo: .08, vol: .18 },
    /* cold storage: water and a low drone */
    water:  { notes: [73.4, 110, 146.8], wave: 'triangle', hp: 130, lp: 1250, stat: .012, lfo: .05, vol: .20 },
    /* reading room: warm, string-ish, a C chord with the third on top */
    string: { notes: [130.8, 196, 261.6, 329.6], wave: 'sawtooth', hp: 210, lp: 2500, stat: .006, lfo: .11, vol: .15 },
    /* the horror room: a semitone rub, low and unresolved */
    uneasy: { notes: [58.3, 87.3, 116.5], wave: 'sine', hp: 120, lp: 900, stat: .015, lfo: .04, vol: .20 },
    /* hollow rooms: bare fifth, almost no top end */
    drone:  { notes: [98, 146.8, 196], wave: 'triangle', hp: 140, lp: 1350, stat: .009, lfo: .055, vol: .19 }
  };

  let mus = null, musTimer = null;

  function musicStop(fade) {
    if (!mus || !ctx) return;
    const m = mus; mus = null;
    if (musTimer) { clearInterval(musTimer); musTimer = null; }
    const t = ctx.currentTime;
    try {
      m.gain.gain.cancelScheduledValues(t);
      m.gain.gain.setValueAtTime(Math.max(0.0001, m.gain.gain.value), t);
      m.gain.gain.linearRampToValueAtTime(0.0001, t + (fade || 1.2));
      m.nodes.forEach(n => { try { n.stop(t + (fade || 1.2) + 0.1); } catch (e) { /* one-shots */ } });
    } catch (e) { /* nothing playing */ }
  }

  function music(kind, fade) {
    if (muted) return;
    const c = ac();
    if (!c) return;
    const M = MOODS[kind] || MOODS.hum;
    musicStop(1.2);
    const out = c.createGain();
    out.gain.value = 0.0001;
    /* speaker: no deep bass, no air, a lift around 900Hz */
    const hp = c.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = M.hp;
    const lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = M.lp;
    const pk = c.createBiquadFilter(); pk.type = 'peaking'; pk.frequency.value = 900; pk.Q.value = 1.1; pk.gain.value = 5;
    hp.connect(lp).connect(pk).connect(out).connect(master);
    const nodes = [];
    M.notes.forEach((f, i) => {
      [-4, 4].forEach(det => {
        const o = c.createOscillator();
        o.type = M.wave;
        o.frequency.value = f;
        o.detune.value = det + (Math.random() * 3 - 1.5);
        const g = c.createGain();
        g.gain.value = 0.075 / (i + 1.5);
        o.connect(g).connect(hp);
        o.start();
        nodes.push(o);
      });
    });
    /* static bed */
    const st = c.createBufferSource();
    st.buffer = noise(c, 3);
    st.loop = true;
    const sb = c.createBiquadFilter(); sb.type = 'bandpass'; sb.frequency.value = 1500; sb.Q.value = 0.7;
    const sg = c.createGain(); sg.gain.value = M.stat;
    st.connect(sb).connect(sg).connect(hp);
    st.start();
    nodes.push(st);
    /* slow swell, so the bed breathes instead of sitting flat */
    const lfo = c.createOscillator(); lfo.frequency.value = M.lfo;
    const lg = c.createGain(); lg.gain.value = M.vol * 0.3;
    lfo.connect(lg).connect(out.gain);
    lfo.start();
    nodes.push(lfo);
    out.gain.exponentialRampToValueAtTime(M.vol, c.currentTime + (fade || 2.4));
    mus = { gain: out, nodes };
    /* the odd crackle, like a valve letting go */
    musTimer = setInterval(() => {
      if (!mus || muted) return;
      if (Math.random() < 0.45) {
        const src = c.createBufferSource();
        src.buffer = noise(c, 0.05);
        const f = c.createBiquadFilter(); f.type = 'highpass'; f.frequency.value = 2200 + Math.random() * 1600;
        const g = c.createGain(); g.gain.value = 0.012 + Math.random() * 0.015;
        src.connect(f).connect(g).connect(hp);
        src.start();
      }
    }, 1900);
  }

  let muted = false;
  function setMuted(v) {
    muted = !!v;
    if (ctx && master) {
      master.gain.cancelScheduledValues(ctx.currentTime);
      master.gain.setValueAtTime(muted ? 0.0001 : 0.5, ctx.currentTime);
    }
    if (muted) { musicStop(0.4); ambStop(); }
  }
  const isMuted = () => muted;

  return { play, amb, ambStop, music, musicStop, setMuted, isMuted };
})();

/* lightning: a white strike, a dark return, a second smaller flicker */
function bolt() {
  const f = $('#flash');
  if (!f) return;
  f.classList.remove('go');
  void f.offsetWidth;
  setTimeout(() => f.classList.add('go'), 110);
}

/* the wordmark wears the room's accent, and goes back to shell green in the corridor */
function paintWordmark() {
  const a = state.view === 'corridor' ? null : ((room().tokens || {}).hot || (room().tokens || {}).accent);
  const s = document.documentElement.style;
  s.setProperty('--wm', a || '#A6B477');
  s.setProperty('--wmGlow', a ? hexToRgba(a, .34) : 'transparent');
}

/* ---------------- toast ---------------- */
let toastT;
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('on');
  clearTimeout(toastT);
  toastT = setTimeout(() => t.classList.remove('on'), 2200);
}

/* ---------------- scenes ---------------- */
function parseHex(hex) {
  const h = (hex || '#ffffff').replace('#', '');
  return parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16);
}
const toHex = n => '#' + ((1 << 24) + n).toString(16).slice(1);
const packRgb = (r, g, b) => toHex((r << 16) | (g << 8) | b);

function lighten(hex, amt) {
  const n = parseHex(hex);
  const mix = v => Math.round(v + (255 - v) * amt);
  return packRgb(mix((n >> 16) & 255), mix((n >> 8) & 255), mix(n & 255));
}

function darken(hex, amt) {
  const n = parseHex(hex);
  const mix = v => Math.round(v * (1 - amt));
  return packRgb(mix((n >> 16) & 255), mix((n >> 8) & 255), mix(n & 255));
}

function hexToRgba(hex, a) {
  const n = parseHex(hex);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

/* the opened set for any room, not just the one last entered (the corridor
   dossier used to show the current room's count on every door) */
function openedFor(r) {
  if (r.id === state.room) return state.opened;
  return state.kept[r.id] || new Set();
}

function clearRoom() {
  const r = room();
  const used = (r.timer || 300) - remain;
  state.cleared[r.id] = { secs: used, hints: state.hint };
  stopTimer();
  SFX.ambStop(); SFX.musicStop(0.6);
  state.kept[r.id] = state.opened;
  state.hints[r.id] = state.hint;
  if (window.EX && EX.syncAction) EX.syncAction(r.id, '', 'clear_room');
  vhs(() => {
    paintDoors();
    if (window.EX && EX.onClear) EX.onClear(r, used);
    showVictory(r, used);
  });
}

function renderScenes() {
  const host = $('#scenes');
  host.innerHTML = '';
  ROOMS.forEach((r, i) => {
    const t = r.tokens || {};
    const sc = document.createElement('div');
    sc.className = 'scene sc-' + r.theme;
    sc.dataset.room = i;
    /* the key light is data: where it sits, what colour it throws. Every prop
       gradient, rim light and cast shadow in this scene reads from it. */
    const L = r.light || {};
    const lx = (L.x === undefined ? 34 : L.x), ly = (L.y === undefined ? 12 : L.y);
    const lc = L.color || t.accent || '#ffffff';
    const surf = t.surface || '#222222';
    sc.style.cssText = [
      `--bg:${t.bg || '#101010'}`, `--bg2:${t.bg2 || '#050505'}`,
      `--surface:${surf}`, `--accent:${t.accent || '#A6B477'}`,
      `--muted:${t.muted || '#777'}`, `--text:${t.text || '#eee'}`,
      `--ink:${hexToRgba(t.text || '#ffffff', .12)}`,
      `--glow:${hexToRgba(t.accent || '#ffffff', .30)}`,
      `--surf1:${lighten(surf, .18)}`, `--surf2:${lighten(surf, .06)}`,
      `--surf3:${darken(surf, .30)}`, `--surf4:${darken(surf, .58)}`,
      `--accL:${lighten(t.accent || '#A6B477', .22)}`, `--accD:${darken(t.accent || '#A6B477', .52)}`,
      `--rim:${hexToRgba(lighten(surf, .55), .5)}`,
      `--accentHi:${lighten(t.accent || '#A6B477', .30)}`, `--fy:${(r.stage && r.stage.floor) || 62}%`,
      `--lx:${lx}%`, `--ly:${ly}%`,
      `--lhot:${hexToRgba(lighten(lc, .35), .62)}`, `--lcol:${hexToRgba(lc, .22)}`, `--lcol2:${hexToRgba(lc, .11)}`,
      `--sdir:${lx < 50 ? 1 : -1}`
    ].join(';');
    const stage = sc;
    stage.insertAdjacentHTML('beforeend', '<div class="keylight"></div>');
    stage.insertAdjacentHTML('beforeend', '<div class="tex"></div>');
    /* the floor plane: a rotated board surface that meets the wall on a
       horizon line, so every prop has something to stand on */
    const st = r.stage || {};
    const fy = st.floor === undefined ? 62 : st.floor;
    stage.insertAdjacentHTML('beforeend', `<div class="floor" style="top:${fy}%"></div>`);
    stage.insertAdjacentHTML('beforeend', `<div class="skirt" style="top:${fy}%"></div>`);
    /* the terminal: the agent lives in the room, not beside it */
    if (st.term) {
      const tm = st.term;
      const tw = 13, th = 16;
      if (tm.desk !== false) {
        stage.insertAdjacentHTML('beforeend',
          `<div class="tdesk" style="left:${tm.x - 3}%;top:${tm.y + th}%;width:${tw + 6}%"></div>`);
      }
      stage.insertAdjacentHTML('beforeend',
        `<div class="term" style="left:${tm.x}%;top:${tm.y}%;width:${tw}%;height:${th}%" role="button" tabindex="0" aria-label="Terminal, open the agent">
           <i class="tcase"></i><i class="tscreen"></i><i class="tglow"></i><i class="tscan"></i>
           <b class="tlab">AGENT · RAG-404</b><i class="tstand"></i><i class="tfoot"></i>
         </div>`);
    }
    if (st.window) {
      const w = st.window;
      const sill = w.y + w.h;
      const spillWidth = Math.min(100, w.w + 26);
      const spillLeft = Math.min(100 - spillWidth, Math.max(0, w.x + (w.w - spillWidth) / 2));
      stage.insertAdjacentHTML('beforeend',
        `<div class="win" style="left:${w.x}%;top:${w.y}%;width:${w.w}%;height:${w.h}%">
           <i class="glass"></i><i class="rain${w.rain ? ' wet' : ''}"></i><i class="bars"></i>
         </div>
         <div class="wlight" style="left:${spillLeft}%;top:${sill - 1}%;width:${spillWidth}%;height:${Math.max(6, 100 - sill + 1)}%"></div>`);
    }
    (r.dressing || []).forEach(d => { const fn = DRESSING[d.kind]; if (fn) stage.insertAdjacentHTML('beforeend', fn(d)); });
    (r.objects || []).forEach(o => {
      const el = document.createElement('div');
      const rest = o.rest || DEFAULT_REST[o.kind] || 'shelf';
      el.className = 'obj p3d ' + (o.cls || o.kind) + (o.sealed ? ' sealed' : '') + (rest === 'wall' ? ' wall' : '');
      el.dataset.obj = o.id;
      el.setAttribute('tabindex', '0');
      el.setAttribute('role', 'button');
      el.setAttribute('aria-label', o.aria || o.label || '');
      el.style.cssText = o.style || '';
      el.innerHTML = '<i class="cast"></i><i class="cs"></i>'
        + (rest === 'shelf' ? '<i class="ledge"><b></b><b></b></i>' : '')
        + '<i class="gr"></i>' + (COMPONENT[o.kind] || COMPONENT.prop)(o);
      el.addEventListener('click', () => openObject(o.id));
      el.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openObject(o.id); } });
      stage.appendChild(el);
    });
    const tmEl = stage.querySelector('.term');
    if (tmEl) {
      tmEl.addEventListener('click', openTerm);
      tmEl.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openTerm(); } });
    }
    stage.insertAdjacentHTML('beforeend', '<div class="bokeh"><i></i><i></i><i></i></div>');
    stage.insertAdjacentHTML('beforeend', '<div class="vign"></div>');
    stage.insertAdjacentHTML('beforeend', `<div class="cam">${r.cam || ''}</div>`);
    if (BENCH) stage.insertAdjacentHTML('beforeend', `<div class="bench">${BENCH}</div>`);
    if (r.playable) stage.insertAdjacentHTML('beforeend',
      `<div class="exit" tabindex="0" role="button" aria-label="Exit door"><span>Exit locked</span><i></i></div>`);
    /* one exit per playable room. (It used to be id="exit" in every room, so only
       room 001's exit was ever wired up and rooms 002/003 could not be cleared.) */
    const ex = sc.querySelector('.exit');
    if (ex) {
      const go = () => { if (ex.classList.contains('on')) clearRoom(); };
      ex.addEventListener('click', go);
      ex.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
    }
    host.appendChild(sc);
  });
  activateScene(state.idx);
  scaleSizes();
}

/* Positions are percentages, so they follow the viewport. Fixed pixel sizes
   (prop widths, cabinet heights) are authored for a 1440 wide stage and scaled
   down on narrow screens, floored so nothing turns into a speck. */
function scaleSizes() {
  /* size the props to the room's own width, so they stay in proportion when the
     agent panel takes a slice of the screen */
  const sc = document.querySelector('#scenes .scene.sc-on');
  const vw = Math.min((sc && sc.clientWidth) || window.innerWidth || 1440, 1440);
  const s = Math.max(0.40, vw / 1440);
  const scenes = document.getElementById('scenes');
  if (scenes) scenes.style.setProperty('--pscale', String(Math.min(1, s)));
  $$('#scenes .obj, #scenes [class^="d-"]').forEach(el => {
    if (!el.dataset.base) el.dataset.base = el.getAttribute('style') || '';
    el.setAttribute('style', el.dataset.base.replace(/(-?\d*\.?\d+)px/g,
      (m, n) => (Math.round(parseFloat(n) * s * 10) / 10) + 'px'));
  });
}

function activateScene(i) {
  $$('#scenes .scene').forEach((s, k) => s.classList.toggle('sc-on', k === i));
}

/* ---------------- corridor ---------------- */
function buildDoors() {
  const track = $('#doors');
  track.innerHTML = '';
  ROOMS.forEach((r, i) => {
    const d = document.createElement('button');
    d.className = 'door';
    d.dataset.i = i;
    const n = (r.objects || []).length;
    /* the door wears the concept's brightest accent, so it is identifiable
       across the corridor; the sampled mid-tone stays on the walls and props */
    const ac = (r.tokens || {}).hot || (r.tokens || {}).accent || '#A6B477';
    /* the hue is the sampled accent from the room's concept image; the strokes
       and the lit state lift its value so a muted accent still reads on a dark
       corridor wall */
    const hi = lighten(ac, .40);
    d.style.cssText = `--accent:${ac};--accWash:${hexToRgba(hi, .34)};--acc1:${hexToRgba(hi, .34)};`
      + `--acc2:${hexToRgba(hi, .64)};--acc3:${hexToRgba(hi, .95)};--accGlow:${hexToRgba(ac, .30)};`
      + `--accHot:${lighten(ac, .52)};--accHotGlow:${hexToRgba(lighten(ac, .52), .34)}`;
    d.innerHTML = `<div class="inner"></div>
      <div class="num">${r.id}</div>
      <div class="plate"></div><div class="knob"></div>
      <div class="lbl"><b>${r.name}</b>${n + (n === 1 ? ' item' : ' items')}${r.playable ? '' : ' · sealed'}</div>`;
    d.addEventListener('click', () => select(i, true));
    track.appendChild(d);
  });
  paintDoors();
  settleTrack();
}

function paintDoors() {
  $$('.door').forEach((d, i) => {
    d.classList.toggle('active', i === state.idx);
    d.classList.toggle('done', !!state.cleared[ROOMS[i].id]);
  });
  centerTrack();
  const r = room();
  const n = objects().length;
  $('#dNum').textContent = r.id;
  $('#dName').textContent = r.name;
  $('#dDesc').textContent = r.desc;
  $('#dStatus').textContent = state.cleared[r.id] ? 'Cleared · ' + fmtTime(Math.max(0, state.cleared[r.id].secs || 0)) : (r.playable ? 'Sealed' : 'Sealed · preview');
  $('#dEv').textContent = n + (n === 1 ? ' item' : ' items');
  $('#dOp').textContent = openedFor(r).size + ' / ' + n;
  const db = $('#dBench');
  if (db) db.textContent = BENCH;
  $('#enter').textContent = r.playable ? 'Enter the room' : 'Open the door';
  const corr = $('#v-corridor');
  if (corr && r.tokens && r.tokens.accent) corr.style.setProperty('--accent', r.tokens.accent);
}

function trackX() {
  const tf = getComputedStyle($('#doors')).transform;
  if (!tf || tf === 'none') return 0;
  try { return new DOMMatrixReadOnly(tf).m41 || 0; } catch (e) { return 0; }
}

function centerTrack() {
  const track = $('#doors');
  const wrap = track.parentElement;
  const doors = Array.from(track.children);
  if (!doors.length) return;
  const wrapRect = wrap.getBoundingClientRect();
  if (!wrapRect.width) return;
  const active = doors[Math.min(state.idx, doors.length - 1)];
  const r = active.getBoundingClientRect();
  if (!r.width) return;
  /* put the active door's real painted centre on the corridor's centre line,
     at every viewport width, whether the row overflows or all eight fit */
  const dx = (wrapRect.left + wrapRect.width / 2) - (r.left + r.width / 2);
  track.style.transform = `translateX(${trackX() + dx}px)`;
}

function snapTrack() {
  /* first placement is instant: landing on a deep link or reloading must not
     animate the corridor in from the wrong door */
  const track = $('#doors');
  const prev = track.style.transition;
  track.style.transition = 'none';
  centerTrack();
  void track.offsetWidth;
  track.style.transition = prev;
}

function settleTrack() {
  snapTrack();
  requestAnimationFrame(centerTrack);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(centerTrack);
  setTimeout(centerTrack, 60);
  setTimeout(centerTrack, 240);
}

function select(i, wrap) {
  const n = ROOMS.length;
  state.idx = wrap ? (i + n) % n : i;
  paintDoors();
  paintWordmark();
}

/* ---------------- enter ---------------- */
/* the doorway copy for the selected room, shared by the click and the deep link */
function paintDoor() {
  const r = room();
  const n = objects().length;
  $('#doorStencil').textContent = r.id;
  $('#doorSlug').textContent = r.id;
  const line = $('#doorLine');
  if (line) line.textContent = r.playable
    ? `${n} items are logged inside; none of them are readable until you open them.`
    : `${n} object${n === 1 ? ' is' : 's are'} logged inside. The puzzle in this room is sealed in this build.`;
}

function enter() {
  const r = room();
  /* each room keeps its own opened set and hint level: a clue id is only
     meaningful inside its own room, so nothing leaks between rooms */
  if (state.room !== r.id) {
    state.room = r.id;
    state.opened = state.kept[r.id] || new Set();
    state.hint = state.hints[r.id] || 0;
    askLog.length = 0;
    paintAsk();
  }
  SFX.play(r.sound || 'creak');
  if (r.flash) bolt();
  paintDoor();
  activateScene(state.idx);
  show('door');
  SFX.ambStop();
  $('#swing').classList.remove('open');
  $('#fill').style.width = '0%';
  $('#pct').textContent = '0%';
  let p = 0;
  const tick = setInterval(() => {
    p = Math.min(100, p + 4);
    $('#fill').style.width = p + '%';
    $('#pct').textContent = Math.round(p * 0.47) + '%';
    if (p >= 100) clearInterval(tick);
  }, 40);
  setTimeout(() => $('#swing').classList.add('open'), 60);
  setTimeout(() => {
    clearInterval(tick);
    $('#fill').style.width = '100%';
    $('#pct').textContent = '100%';
    remain = state.times[r.id] != null ? state.times[r.id] : (r.timer || 300);
    if (window.EX && EX.syncAction) EX.syncAction(r.id, '', 'enter_room');
    /* the room opens in first person by default; the 2D room stays one link away
       in the first-person header, and ?view=2d still opens it directly */
    if (r.playable && !TWO_D) { location.assign('first-person/?room=' + encodeURIComponent(r.id)); return; }
    show('room');
    syncRoom();
    const w = (r.stage || {}).window;
    if (w && w.rain) SFX.amb('rain');
    SFX.music(r.music || 'hum');
  }, 1450);
}

/* back to the corridor from any room, sealed ones included: the door swings
   shut behind you, the clues you opened stay open, and the clock stops. */
function leave() {
  const r = room();
  SFX.ambStop();
  SFX.musicStop(1.2);
  state.times[r.id] = remain;
  state.kept[r.id] = state.opened;
  state.hints[r.id] = state.hint;
  closeCard();
  activateScene(state.idx);
  const sw = $('#swing');
  const door = $('#v-door');
  const fill = $('#fill');
  SFX.play(r.sound || 'creak');
  if (door) door.classList.add('closing');
  show('door');
  if (fill) { fill.style.width = '100%'; $('#pct').textContent = '100%'; }
  sw.style.transition = 'none';
  sw.classList.add('open');
  void sw.offsetWidth;
  sw.style.transition = 'transform .52s cubic-bezier(.4,0,.2,1)';
  setTimeout(() => sw.classList.remove('open'), 30);
  setTimeout(() => {
    sw.style.transition = '';
    if (fill) fill.style.width = '0%';
    if (door) door.classList.remove('closing');
    show('corridor');
  }, 600);
}

/* ---------------- views ---------------- */
function show(v) {
  state.view = v;
  if (v === 'room') { if (remain <= 0) remain = room().timer || 300; startTimer(); }
  else stopTimer();
  ['corridor', 'door', 'room'].forEach(k => $('#v-' + k).classList.toggle('on', k === v));
  $('#slug').textContent = v === 'corridor' ? 'Cam 03 · corridor' : v === 'door' ? 'Cam 02 · doorway' : (room().cam || 'Cam 01 · interior');
  paintWordmark();
  if (v === 'corridor') paintDoors();
}

/* ---------------- room state ---------------- */
function syncRoom() {
  const r = room();
  const firstPerson = $('#roomFirstPerson');
  firstPerson.hidden = !r.playable;
  if (r.playable) firstPerson.href = 'first-person/?room=' + encodeURIComponent(r.id);
  $$('#scenes .obj').forEach(el => {
    const id = el.dataset.obj;
    const on = state.opened.has(id) || state.anim[id];
    el.classList.toggle('open', !!on);
    el.classList.toggle('done', !!on);
    el.classList.toggle('seen', state.opened.has(id));
  });
  const n = objects().length;
  $('#evCount').textContent = state.opened.size + ' / ' + n;
  $('#agentBadge').textContent = state.opened.size;

  const inv = objects().filter(o => state.opened.has(o.id));
  $('#invCount').textContent = 'Carrying ' + inv.length;
  const slots = $('#slots');
  slots.innerHTML = '';
  for (let i = 0; i < n; i++) {
    const s = document.createElement('div');
    s.className = 'slot' + (inv[i] ? ' f' : '');
    s.innerHTML = inv[i] ? `<b>${inv[i].short || inv[i].id}</b><span>${inv[i].id.toUpperCase()}</span>` : '<span>empty</span>';
    slots.appendChild(s);
  }
  const ex = document.querySelector('#scenes .scene.sc-on .exit');
  const wasOn = ex && ex.classList.contains('on');
  const unlocked = !!r.playable && state.opened.has('e3');
  if (ex) {
    ex.classList.toggle('on', unlocked);
    const lbl = ex.querySelector('span');
    if (lbl) lbl.textContent = unlocked ? 'Exit unlocked · Leave room' : 'Exit locked';
  }
  if (ex && !wasOn && unlocked) toast('Puzzle solved — click EXIT UNLOCKED to escape!');
  renderPanel();
}

function openObject(id) {
  const r = room();
  const o = objects().find(x => x.id === id);
  if (!o) return;
  if (o.sealed || !r.playable) return sealedCard(o);
  if (o.requiredEvidence && !state.opened.has(o.id)) {
    const refs = o.requiredEvidence.filter(ref => !(ref.roomId === r.id ? state.opened : (state.kept[ref.roomId] || new Set())).has(ref.objectId));
    if (refs.length) {
      const missing = refs.map(ref => {
        const source = ROOMS.find(x => x.id === ref.roomId);
        const clue = source && source.objects.find(x => x.id === ref.objectId);
        return `<li>Room ${esc(ref.roomId)} · ${esc((clue && (clue.short || clue.label)) || ref.objectId)}</li>`;
      }).join('');
      openCard(r.id === '008' ? 'Case board · records still missing' : `Room ${r.id} · evidence still missing`, `<h3>${r.id === '008' ? 'Complete the case file' : 'Review the room evidence'}</h3>
        <p>${r.id === '008' ? 'Open the local case records and recover the named documents from earlier rooms. Return here when the evidence list is complete.' : 'Open the listed evidence before submitting this room’s deduction.'}</p>
        <ul class="cross-room-missing">${missing}</ul><button class="btn" id="crossRoomBack">Close</button>`);
      $('#crossRoomBack').addEventListener('click', closeCard);
      return;
    }
  }
  if (o.mechanic && !state.opened.has(o.id) && openMechanicPuzzle(o)) return;
  if (o.puzzleType === 'select_record' && !state.opened.has(o.id)) return openSelectPuzzle(o);
  if (o.puzzleType === 'submit_order' && !state.opened.has(o.id)) return openOrderPuzzle(o);
  if (o.kind === 'safe' && !state.opened.has(o.id)) return safePad(o);
  const first = !state.opened.has(o.id);
  if (first) log(o);
  state.anim[o.id] = true;
  syncRoom();
  showCard(o, first);
}

/* ---- shared puzzle mechanics: the same eight widgets the 3D edition uses ---- */
function mkNode(tag, value, className) {
  const element = document.createElement(tag);
  element.textContent = value || '';
  if (className) element.className = className;
  return element;
}
function mkButton(label, action, className) {
  const element = mkNode('button', label, className || '');
  element.type = 'button';
  if (action) element.addEventListener('click', action);
  return element;
}

function openMechanicPuzzle(o) {
  const api = window.EXIT404Puzzles;
  if (!api || !api.buildMechanic) return false;
  const definition = {
    id: o.id, mechanic: o.mechanic, widget: o.widget || {},
    title: o.title || o.short || 'Console',
    instructions: o.puzzlePrompt || o.prompt || '',
    length: o.length || 0,
    action: o.puzzleAction || 'submit_order',
    options: o.options || [], slots: o.slots || [],
  };
  let mechanic;
  try { mechanic = api.buildMechanic(definition, { node: mkNode, button: mkButton }); }
  catch (e) { return false; }
  if (!mechanic) return false;
  const kicker = (o.label && o.label !== definition.title) ? `${o.label} · ${definition.title}` : (o.label || definition.title);
  openCard(kicker, `
    <h3>${esc(o.stencil || 'Console')}</h3>
    <p>${esc(definition.instructions)}</p>
    <div class="mechanic-wrap" id="puzMechanic"></div>
    <p class="micro" id="puzFeedback">Work the mechanism, then submit your deduction.</p>
    <div class="win-actions"><button type="button" class="btn primary" id="puzSubmit">Submit deduction</button></div>
  `);
  const wrap = $('#puzMechanic');
  wrap.appendChild(mechanic.element);
  /* a room with a window: show it counting down in the card, and use the
     server's own remaining seconds whenever it answers */
  const rhythm = (room() || {}).rhythm || {};
  let clockEl = null;
  let clockLeft = rhythm.kind === 'clock' || rhythm.kind === 'penalty' ? Number(rhythm.seconds || 60) : null;
  if (clockLeft !== null) {
    clockEl = document.createElement('p');
    clockEl.className = 'micro';
    clockEl.id = 'puzClock';
    clockEl.textContent = 'Window: ' + clockLeft + 's';
    wrap.parentNode.insertBefore(clockEl, wrap.nextSibling);
    const tick = setInterval(() => {
      if (!document.body.contains(clockEl)) { clearInterval(tick); return; }
      clockLeft = Math.max(0, clockLeft - 1);
      clockEl.textContent = clockLeft > 0 ? 'Window: ' + clockLeft + 's' : 'The window closed. Close the console and open it again.';
      if (clockLeft === 0) {
        clearInterval(tick);
        const submitBtn = $('#puzSubmit');
        if (submitBtn) submitBtn.disabled = true;
      }
    }, 1000);
  }
  const btn = $('#puzSubmit');
  const fb = $('#puzFeedback');
  /* a refusal belongs to the value that was refused: clear it as soon as the
     mechanism changes, so nobody reads it as the answer to the new setting */
  const clearFeedback = () => { if (fb.classList.contains('bad')) { fb.classList.remove('bad'); fb.textContent = 'Work the mechanism, then submit your deduction.'; } };
  wrap.addEventListener('input', clearFeedback);
  wrap.addEventListener('change', clearFeedback);
  wrap.addEventListener('click', clearFeedback);
  btn.addEventListener('click', async () => {
    const value = mechanic.read();
    if (!value) {
      fb.textContent = 'The mechanism is not finished yet.';
      fb.classList.add('bad');
      return;
    }
    btn.disabled = true;
    const ok = window.EX && EX.verifyPuzzleAction
      ? await EX.verifyPuzzleAction(o, definition.action, value, 'player')
      : false;
    btn.disabled = false;
    if (ok) {
      log(o);
      state.anim[o.id] = true;
      closeCard();
      syncRoom();
      exitSequence(o, value);
    } else {
      SFX.play('deny');
      const answer = (window.EX && EX.lastAct) || {};
      fb.textContent = answer.message || 'The console rejected that. Re-read the opened evidence and try again.';
      fb.classList.add('bad');
      if (answer.clock_left != null && clockEl) {
        clockLeft = Number(answer.clock_left);
        clockEl.textContent = clockLeft > 0 ? 'Window: ' + clockLeft + 's' : 'The window closed. Close the console and open it again.';
      }
    }
  });
  const focus = mechanic.focus || mechanic.element.querySelector('button, input, select');
  if (focus && focus.focus) setTimeout(() => focus.focus(), 60);
  return true;
}

/* ---- the way out, as in the 3D edition: lock click, door, end card ---- */
function exitSequence(o, code) {
  const r = room();
  const used = (r.timer || 300) - remain;
  const stage = document.querySelector('#scenes .scene.sc-on');
  SFX.play('unlock');
  if (!stage) { clearRoom(); return; }
  const wrap = document.createElement('div');
  wrap.className = 'exseq';
  wrap.innerHTML = '<div class="exseq-light"></div>'
    + '<div class="exseq-lock"><i class="shackle"></i><b>UNLOCKED</b></div>'
    + '<div class="exseq-leaf l"></div><div class="exseq-leaf r"></div>';
  stage.appendChild(wrap);
  setTimeout(() => wrap.classList.add('clicked'), 80);
  setTimeout(() => { wrap.classList.add('open'); SFX.play(r.sound || 'creak'); }, 760);
  setTimeout(() => {
    wrap.remove();
    state.cleared[r.id] = { secs: used, hints: state.hint, code: code };
    stopTimer();
    SFX.ambStop(); SFX.musicStop(0.6);
    state.kept[r.id] = state.opened;
    state.hints[r.id] = state.hint;
    if (window.EX && EX.syncAction) EX.syncAction(r.id, '', 'clear_room');
    paintDoors();
    if (window.EX && EX.onClear) EX.onClear(r, used);
    showVictory(r, used, code);
  }, 1900);
}

function openSelectPuzzle(o) {
  const cands = o.candidates || [];
  let selected = '';
  openCard(`${o.label || 'Audit Console'} · select authentic record`, `
    <h3>${o.stencil || 'Audit Console'}</h3>
    <p>${esc(o.prompt || "Compare the room's records against the posted rule, then select the supported record.")}</p>
    <div class="puz-list" id="puzSelectList">
      ${cands.map(c => `<button type="button" class="puz-opt" data-cid="${esc(c.id)}">${esc(c.label)}</button>`).join('')}
    </div>
    <p class="micro" id="puzFeedback">Select a record and submit.</p>
    <div class="win-actions"><button type="button" class="btn primary" id="puzSubmit" disabled>Verify record</button></div>
  `);
  const list = $('#puzSelectList');
  const btn = $('#puzSubmit');
  const fb = $('#puzFeedback');
  list.querySelectorAll('.puz-opt').forEach(b => b.addEventListener('click', () => {
    selected = b.dataset.cid;
    list.querySelectorAll('.puz-opt').forEach(x => x.classList.toggle('on', x === b));
    btn.disabled = false;
    fb.textContent = 'Ready to verify.';
    fb.classList.remove('bad');
  }));
  btn.addEventListener('click', async () => {
    if (!selected) return;
    const ok = window.EX && EX.verifyPuzzleAction
      ? await EX.verifyPuzzleAction(o, 'select_record', selected, 'player')
      : false;
    if (ok) {
      SFX.play('unlock');
      log(o);
      state.anim[o.id] = true;
      closeCard();
      syncRoom();
      exitSequence(o, value);
    } else {
      SFX.play('deny');
      fb.textContent = 'Contradiction detected — that record violates the audit rule. Re-check the clues or ask the Agent.';
      fb.classList.add('bad');
    }
  });
}

function openMatchPuzzle(o) {
  const slots = o.matchItems || [];
  const candidates = o.candidates || [];
  const picks = Array(slots.length).fill('');
  openCard(`${o.label || 'Case Board'} · match the records`, `
    <h3>${o.stencil || 'Evidence Matching Board'}</h3>
    <p>${esc(o.prompt || 'Match each heading to one supported record.')}</p>
    <div class="puz-list" id="puzMatchList">${slots.map((s, i) => `
      <label class="puz-order-row"><span class="puz-lbl">${esc(s.label)}</span>
        <select class="puz-match-select" data-i="${i}" aria-label="Match for ${esc(s.label)}">
          <option value="">Choose a record…</option>${candidates.map(c => `<option value="${esc(c.id)}">${esc(c.label)}</option>`).join('')}
        </select></label>`).join('')}</div>
    <p class="micro" id="puzFeedback">Assign each heading, then submit.</p>
    <div class="win-actions"><button type="button" class="btn primary" id="puzSubmit" disabled>Verify matches</button></div>`);
  const list = $('#puzMatchList'), btn = $('#puzSubmit'), fb = $('#puzFeedback');
  list.querySelectorAll('select').forEach(sel => sel.addEventListener('change', () => {
    picks[Number(sel.dataset.i)] = sel.value;
    btn.disabled = picks.some(x => !x) || new Set(picks).size !== picks.length;
    fb.textContent = btn.disabled ? 'Use each record once.' : 'Ready to verify.';
  }));
  btn.addEventListener('click', async () => {
    const ok = window.EX && EX.verifyPuzzleAction
      ? await EX.verifyPuzzleAction(o, 'submit_order', picks.join(','), 'player') : false;
    if (ok) {
      SFX.play('unlock'); log(o); state.anim[o.id] = true; closeCard(); syncRoom(); exitSequence(o, picks.join(','));
    } else {
      SFX.play('deny'); fb.textContent = 'One or more matches conflict with the opened evidence. Recheck the records.'; fb.classList.add('bad');
    }
  });
}

function openOrderPuzzle(o) {
  if (o.puzzleMode === 'match') return openMatchPuzzle(o);
  let items = [...(o.orderItems || [])];
  openCard(`${o.label || 'Brass Lock Box'} · arrange the fragments`, `
    <h3>${o.stencil || 'Fragment Reader'}</h3>
    <p>${esc(o.prompt || 'Arrange the fragments using their edge marks, then submit.')}</p>
    <div class="puz-list" id="puzOrderList"></div>
    <p class="micro" id="puzFeedback">Use Up / Down to order the events.</p>
    <div class="win-actions"><button type="button" class="btn primary" id="puzSubmit">Verify sequence</button></div>
  `);
  const list = $('#puzOrderList');
  const fb = $('#puzFeedback');
  function paintOrder() {
    list.innerHTML = items.map((it, idx) => `
      <div class="puz-order-row">
        <span class="puz-idx">${idx + 1}</span>
        <span class="puz-lbl">${esc(it.label)}</span>
        <span class="puz-mv">
          <button type="button" class="mini" data-dir="-1" data-i="${idx}" ${idx === 0 ? 'disabled' : ''}>Up</button>
          <button type="button" class="mini" data-dir="1" data-i="${idx}" ${idx === items.length - 1 ? 'disabled' : ''}>Down</button>
        </span>
      </div>`).join('');
    list.querySelectorAll('button[data-dir]').forEach(b => b.addEventListener('click', () => {
      const i = Number(b.dataset.i), d = Number(b.dataset.dir);
      const j = i + d;
      if (j < 0 || j >= items.length) return;
      [items[i], items[j]] = [items[j], items[i]];
      paintOrder();
    }));
  }
  paintOrder();
  $('#puzSubmit').addEventListener('click', async () => {
    const seq = items.map(it => it.id).join(',');
    const ok = window.EX && EX.verifyPuzzleAction
      ? await EX.verifyPuzzleAction(o, 'submit_order', seq, 'player')
      : false;
    if (ok) {
      SFX.play('unlock');
      log(o);
      state.anim[o.id] = true;
      closeCard();
      syncRoom();
      exitSequence(o, value);
    } else {
      SFX.play('deny');
      fb.textContent = 'Incorrect sequence — check the timestamps and semantic matches in the room clues.';
      fb.classList.add('bad');
    }
  });
}

function showCard(o, first) {
  /* a chained clue: the writing does not resolve until the object that carries
     the addresses has been opened in this room */
  const chain = room().chain;
  if (chain && chain.object === o.id) {
    const missing = (chain.needs || []).filter(id => !state.opened.has(id));
    if (missing.length) {
      openCard(`${o.label || o.short || 'Evidence'} · ${o.id.toUpperCase()}`, `
        <h3>${o.title || o.label || ''}</h3>
        ${o.lead ? `<p>${o.lead}</p>` : ''}
        <div class="big">${esc(chain.hidden || 'The writing does not resolve yet.')}</div>
        <p class="micro">Something in this room carries the rest.</p>`);
      return;
    }
  }
  const carried = room().id === '008' && o.id === 'e1' ? (o.crossRoomRefs || []).map(ref => {
    const source = ROOMS.find(x => x.id === ref.roomId);
    const clue = source && source.objects.find(x => x.id === ref.objectId);
    const opened = (state.kept[ref.roomId] || new Set()).has(ref.objectId);
    const excerpt = clue ? [clue.lead, clue.big, clue.note].filter(Boolean).join(' · ') : '';
    return `<p class="micro"><b>Room ${esc(ref.roomId)} · ${esc((clue && (clue.short || clue.label)) || ref.objectId)}</b><br>${opened && clue ? esc(clue.title || clue.label) + ': ' + esc(excerpt) : 'Not yet recovered. Revisit this room and open the record.'}</p>`;
  }).join('') : '';
  openCard(`${o.label || o.short || 'Evidence'} · ${o.id.toUpperCase()}`, `
    <h3>${o.title || o.label || ''}</h3>
    ${o.lead ? `<p>${o.lead}</p>` : ''}
    <div class="big">${o.big || ''}</div>
    ${o.note ? `<p class="micro">${o.note}</p>` : ''}${carried ? `<section class="cross-room-files"><h4>Expedition copies</h4>${carried}</section>` : ''}
    ${first ? `<p class="micro">Logged as ${o.id.toUpperCase()} and added to the inventory.</p>` : ''}`);
}

function sealedCard(o) {
  const r = room();
  openCard(`Room ${r.id} · sealed`, `
    <h3>${o.title || r.name}</h3>
    <p>${o.lead || ''}</p>
    <div class="big">${o.big || 'SEALED'}</div>
    <p class="micro">${o.note || ''}</p>
    <div class="row"><button class="btn primary" id="cardBack2">Back to the room</button></div>`);
  const b = $('#cardBack2');
  if (b) b.addEventListener('click', closeCard);
}

function log(o) {
  if (state.opened.has(o.id)) return;
  state.opened.add(o.id);
  if (window.EX && EX.syncAction && o.kind !== 'safe') EX.syncAction(room().id, o.id, 'open');
  toast(o.id.toUpperCase() + ' logged · ' + (o.short || o.label || ''));
}

/* ---------------- safe keypad ---------------- */
let padVal = '';
function safePad(o) {
  padVal = '';
  openCard(`${o.label || 'Safe'} · needs 4 digits`, `
    <h3>${o.stencil || 'Safe'}</h3>
    <p>Four digits. The keypad has no labels and no display beyond the entry itself.</p>
    <div class="disp" id="disp">----</div>
    <div class="padui" id="pad"></div>
    <p class="micro" id="padHint">Press enter to submit.</p>`);
  const pad = $('#pad');
  ['1', '2', '3', '4', '5', '6', '7', '8', '9', 'clear', '0', 'enter'].forEach(k => {
    const b = document.createElement('button');
    b.textContent = k === 'clear' ? 'Clear' : k === 'enter' ? 'Enter' : k;
    if (k === 'clear' || k === 'enter') b.className = 'wide';
    b.addEventListener('click', () => press(k, o));
    pad.appendChild(b);
  });
  paintPad();
}
function paintPad() {
  const d = $('#disp');
  if (!d) return;
  d.textContent = (padVal + '----').slice(0, 4);
  d.classList.remove('bad');
}
function press(k, o) {
  const d = $('#disp');
  if (!d) return;
  if (k === 'clear') { padVal = ''; paintPad(); return; }
  if (k === 'enter') {
    if (padVal === (o.code || '')) {
      log(o);
      state.anim[o.id] = true;
      closeCard();
      syncRoom();
      exitSequence(o, value);
      return;
    }
    padVal = '';
    d.textContent = '----';
    d.classList.add('bad');
    $('#padHint').textContent = 'ACCESS DENIED · the code is not in this room by accident.';
    setTimeout(() => d.classList.remove('bad'), 400);
    return;
  }
  if (padVal.length < 4) { padVal += k; paintPad(); }
}

/* ---------------- agent panel ---------------- */
function labelsFor(objs) { return objs.map(o => o.id.toUpperCase()).join(', '); }

function trace() {
  const r = room();
  const objs = objects();
  const op = objs.filter(o => state.opened.has(o.id));
  const has = id => state.opened.has(id);
  const s = [];

  s.push({
    t: 'Retrieve',
    d: op.length
      ? `Queried the room index for objects the player has opened. Returned <b>${labelsFor(op)}</b>. Skipped ${objs.length - op.length} sealed item${objs.length - op.length === 1 ? '' : 's'} — they are not in the index.`
      : 'The index is empty. No object has been opened yet, so there is nothing to retrieve and nothing to reason over.'
  });

  const code = r.code;
  if (!code) {
    s.push({ t: 'Evaluate sufficiency', tag: 'no puzzle', warn: true, d: 'This room is styled and reachable, but its evidence set is sealed in this build. There is nothing to evaluate.' });
    s.push({ t: 'Staged hint', tag: 'level 0', d: (r.hints || [])[0] || 'No hint for this room.', hint: true });
    return s;
  }

  const from = code.from || [];
  const have = from.filter(has);
  if (have.length === from.length) {
    s.push({ t: 'Evaluate sufficiency', tag: code.label || 'sufficient', d: `${from.length === 2 ? 'Both required clues are' : 'All ' + from.length + ' required clues are'} in scope (${labelsFor(op.filter(o => from.includes(o.id)))}), and they answer different parts of the question. Together they support a candidate.` });
  } else if (have.length) {
    s.push({ t: 'Evaluate sufficiency', tag: 'insufficient', warn: true, d: `${have.length} of the ${from.length} required clues are in scope (${labelsFor(op.filter(o => from.includes(o.id)))}). That is not enough to state a code.` });
  } else {
    s.push({ t: 'Evaluate sufficiency', tag: 'no evidence', warn: true, d: 'With an empty index there is nothing to evaluate. The trace stops until the player opens something.' });
  }

  s.push({
    t: 'Refine query + retrieve', tag: 'hop 2',
    d: have.length && have.length < from.length
      ? `Rewrote the query for what is still missing. No further clue is open, so the re-query returns <b>${labelsFor(op)}</b> only. The agent does not go looking for what the player has not opened.`
      : have.length === from.length
        ? `Rewrote the query to tie the opened clues together. Second pass returns <b>${labelsFor(op)}</b>, and nothing else.`
        : 'Nothing to re-query against.'
  });

  if (have.length === from.length) {
    s.push({
      t: 'Multi-hop reasoning',
      d: `${from.length} clues, one chain:`,
      chain: from.map(id => {
        const o = objs.find(x => x.id === id);
        return `${id.toUpperCase()} ${o && o.find ? o.find : ''}`.trim();
      }).concat(['CODE · · · ·  (derive from clues)'])
    });
  } else {
    s.push({ t: 'Multi-hop reasoning', d: have.length ? `The opened set (${labelsFor(op)}) cannot be chained into a code on its own. The hop stays open until every required clue is opened.` : 'No chain. Nothing has been opened.' });
  }

  const H = r.hints || [];
  s.push({ t: 'Staged hint', tag: 'level ' + state.hint, d: H[Math.min(state.hint, H.length - 1)] || 'No hint.', hint: true });
  return s;
}

/* ---------------- pipeline tab ----------------
   The same six stages for every room, in rooms.json ("pipeline"). The lit stage
   follows the evidence gate, so the diagram reads as where this run sits right
   now, not as a static architecture slide. */
function pipeStates() {
  const r = room();
  const objs = objects();
  const from = (r.code && r.code.from) || [];
  const have = from.filter(id => state.opened.has(id));
  const opened = objs.filter(o => state.opened.has(o.id)).length;
  const all = from.length > 0 && have.length === from.length;
  let active = 'retrieve';
  if (opened) active = all ? 'plan' : (have.length ? 'selfcorrect' : 'evaluate');
  if (state.hint > 0) active = 'hint';
  const order = (PIPE.length ? PIPE : [{ id: 'retrieve' }, { id: 'evaluate' }, { id: 'selfcorrect' },
    { id: 'multihop' }, { id: 'plan' }, { id: 'hint' }]).map(p => p.id);
  const at = Math.max(0, order.indexOf(active));
  const done = new Set(order.slice(0, at));
  if (state.hint > 0) done.add('hint');
  if (have.length) done.add('retrieve');
  if (opened) done.add('evaluate');
  if (all) { done.add('multihop'); done.add('selfcorrect'); }
  return order.map(id => ({
    id,
    state: id === active ? 'run' : done.has(id) ? 'done' : 'idle'
  }));
}

function renderPipe() {
  const host = $('#pipe');
  if (!host) return;
  const stages = PIPE.length ? PIPE : [];
  const st = pipeStates();
  host.innerHTML = stages.map((p, i) => {
    const s = (st.find(x => x.id === p.id) || {}).state || 'idle';
    return `<div class="pnode st-${s}">
      <span class="pn-dot"></span>
      <div class="pn-b">
        <div class="pn-h"><b>${p.n || String(i + 1).padStart(2, '0')}</b><span>${p.name || ''}</span>
          <em>${s === 'run' ? 'running' : s === 'done' ? 'done' : 'waiting'}</em></div>
        <div class="pn-n">${p.note || ''}</div>
      </div>
    </div>`;
  }).join('');
}

/* the trace streams in word by word with a caret, the way a model answers,
   then settles. Layout is fixed from the first frame, so nothing jumps. */
let typeT = null;
function wrapWords(el) {
  if (!el) return [];
  const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walk.nextNode()) nodes.push(walk.currentNode);
  nodes.forEach(n => {
    if (!n.nodeValue || !n.nodeValue.trim()) return;
    const frag = document.createDocumentFragment();
    n.nodeValue.split(/(\s+)/).forEach(part => {
      if (!part) return;
      if (!part.trim()) { frag.appendChild(document.createTextNode(part)); return; }
      const sp = document.createElement('span');
      sp.className = 'tw';
      sp.textContent = part;
      frag.appendChild(sp);
    });
    if (n.parentNode) n.parentNode.replaceChild(frag, n);
  });
  return [...el.querySelectorAll('.tw')];
}

function typeTrace() {
  const host = $('#trace');
  if (!host) return;
  if (typeT) { clearInterval(typeT); typeT = null; }
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const words = [];
  host.querySelectorAll('.step .t, .step .d, .step .chain i').forEach(el => words.push(...wrapWords(el)));
  if (reduce || !words.length) { words.forEach(w => w.classList.add('on')); return; }
  host.classList.add('typing');
  let k = 0;
  typeT = setInterval(() => {
    for (let n = 0; n < 2 && k < words.length; n++, k++) words[k].classList.add('on');
    if (k >= words.length) {
      clearInterval(typeT); typeT = null;
      host.classList.remove('typing');
    }
  }, 24);
}

function renderPanel() {
  const r = room();
  const objs = objects();
  $('#pRoom').textContent = `Room ${r.id} / retriever hybrid · clue index`;
  $('#gateRows').innerHTML = objs.map(o => {
    const on = state.opened.has(o.id);
    return `<div class="grow ${on ? '' : 'off'}"><span class="k">${o.id.toUpperCase()}</span>
      <span class="n">${o.label || o.short || ''}</span><span class="s">${on ? 'opened' : 'sealed'}</span></div>`;
  }).join('');
  $('#gateCount').textContent = `readable ${state.opened.size} / ${objs.length}`;

  $('#trace').innerHTML = trace().map((s, i) => `
    <div class="step ${s.warn ? '' : 'on'}">
      <div class="i">${String(i + 1).padStart(2, '0')}</div>
      <div>
        <div class="t">${s.t}${s.tag ? `<em class="${s.warn ? 'w' : ''}">${s.tag}</em>` : ''}</div>
        <div class="d">${s.d}</div>
        ${s.chain ? `<div class="chain">${s.chain.map((c, j) => `<i>${c}</i>${j < s.chain.length - 1 ? '<s>→</s>' : ''}`).join('')}</div>` : ''}
      </div>
    </div>`).join('');

  typeTrace();

  const max = Math.max(0, (r.hints || []).length - 1);
  $('#hintLvl').textContent = state.hint;
  $$('#hintBars i').forEach((b, i) => b.classList.toggle('on', i < state.hint));
  $('#hintText').textContent = trace().slice(-1)[0].d;
  $('#hintBtn').textContent = state.hint >= max ? 'No further hint' : state.hint === 0 ? 'Ask for a hint' : 'One more hint';
  $('#hintBtn').disabled = state.hint >= max;
  renderPipe();
}

/* ---------------- ask box ----------------
   Two answering paths behind one input.

   1. recorded (default): the answer is composed here, from the clues the player
      has actually opened. No server, no network, no key.
   2. live: the question is POSTed to /api/ask, which only exists when server.py
      runs with GEMINI_API_KEY set. The proxy sees the opened clue text and
      nothing else. Any failure - no server, no key, no network - falls back to
      (1) without an error dialog.

   The evidence gate and the staged hint stay local in both modes: they are the
   integrity surfaces, and a model is never allowed to guess past them. */
const askLog = [];

const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fillTpl = (tpl, vars) => String(tpl || '').replace(/\{(\w+)\}/g, (m, k) => (vars[k] === undefined ? m : vars[k]));
const norm = s => String(s || '').toLowerCase().replace(/[^a-z0-9 ]/g, ' ').replace(/\s+/g, ' ').trim();
const tokens = s => norm(s).split(' ').filter(w => w.length > 2);

/* what a clue contributes to the index, with its markup stripped */
function clueText(o) {
  const d = document.createElement('div');
  d.innerHTML = [o.onPaper, (o.onBox || []).join(' '), o.big, o.note, o.lead, o.title].filter(Boolean).join(' · ');
  return (d.textContent || '').replace(/\s+/g, ' ').trim();
}

/* which object the question is about, if any */
function mention(q) {
  const t = ' ' + norm(q) + ' ';
  let best = null, score = 0;
  objects().forEach(o => {
    let s = 0;
    if (t.includes(' ' + norm(o.id) + ' ')) s += 6;
    tokens(o.short).forEach(w => { if (t.includes(w)) s += 3; });
    tokens(o.title).forEach(w => { if (t.includes(w)) s += 2; });
    tokens(o.label).forEach(w => { if (t.includes(w)) s += 2; });
    if (s > score) { score = s; best = o; }
  });
  return score >= 2 ? best : null;
}

function intent(q, kind) {
  const t = ' ' + norm(q) + ' ';
  return (CHAT.intent[kind] || []).some(k => t.includes(norm(k)));
}

const objLabel = o => o.label || o.short || o.id.toUpperCase();

/* the recorded answer: the gate, the hint ladder and the chain, all local */
function localAnswer(q) {
  const r = room(), objs = objects(), S = CHAT.say || {};
  const open = objs.filter(o => state.opened.has(o.id));
  const code = r.code;

  if (intent(q, 'hint')) {
    const H = r.hints || [];
    const max = Math.max(0, H.length - 1);
    if (!H.length) return { html: esc(S.empty), kind: 'refuse' };
    if (state.hint < max) {
      state.hint += 1;
      renderPanel();
      return { html: fillTpl(S.hint, { hint: esc(H[state.hint]) }), kind: 'hint' };
    }
    return { html: fillTpl(S.hintLast, { hint: esc(H[Math.min(state.hint, H.length - 1)]) }), kind: 'hint' };
  }

  if (intent(q, 'code')) {
    if (!code) return { html: esc(S.codeNone), kind: 'refuse' };
    const from = code.from || [];
    const have = from.filter(id => state.opened.has(id));
    const miss = from.filter(id => !state.opened.has(id));
    if (!miss.length) {
      const chain = from.map(id => {
        const o = objs.find(x => x.id === id);
        return (o && o.find) || id.toUpperCase();
      }).join(' → ');
      return { html: fillTpl(S.codeReady, { chain: esc(chain), code: esc(code.value) }), kind: 'answer' };
    }
    const labels = miss.map(id => objLabel(objs.find(x => x.id === id) || { id }));
    const missing = fillTpl(miss.length === 1 ? S.missingOne : S.missingMany, { labels: esc(labels.join(' · ')) });
    const hv = have.length
      ? fillTpl(have.length === 1 ? S.haveOne : S.haveMany, { labels: esc(have.map(id => id.toUpperCase()).join(', ')) })
      : '';
    return { html: fillTpl(S.codeMissing, { missing, have: hv }), kind: 'refuse' };
  }

  const o = mention(q);
  if (o) {
    if (state.opened.has(o.id)) {
      const f = o.find || o.big;
      return f
        ? { html: fillTpl(S.clue, { label: esc(objLabel(o)), finding: esc(String(f)) }), kind: 'answer' }
        : { html: fillTpl(S.clueThin, { label: esc(objLabel(o)) }), kind: 'answer' };
    }
    return { html: fillTpl(S.sealed, { label: esc(objLabel(o)) }), kind: 'refuse' };
  }

  if (intent(q, 'list')) {
    if (!open.length) return { html: esc(S.listEmpty), kind: 'refuse' };
    return { html: fillTpl(S.list, { list: esc(open.map(o => o.id.toUpperCase() + ' ' + (o.short || o.label || '')).join(', ')) }), kind: 'answer' };
  }

  if (!open.length) return { html: esc(S.empty), kind: 'refuse' };
  /* open-ended question with an index to work from: the live model may take it */
  return { html: fillTpl(S.unknown, { list: esc(open.map(o => o.id.toUpperCase()).join(', ')) }), kind: 'refuse', soft: true };
}

function paintAsk() {
  const log = $('#askLog');
  if (!log) return;
  log.innerHTML = askLog.map(m => `<div class="qa ${m.who === 'you' ? 'me' : 'agent'} ${m.kind || ''}">
      <div class="who">${m.who === 'you' ? 'You' : 'Agent'}</div>
      <div class="txt">${m.html}</div>
    </div>`).join('');
  log.scrollTop = log.scrollHeight;
}

function pushAsk(who, html, kind) {
  askLog.push({ who, html, kind: kind || '' });
  if (askLog.length > 14) askLog.shift();
  paintAsk();
}

function paintMode() {
  const label = (CHAT.modes || {})[chatMode] || '';
  const m = $('#askMode');
  if (m) m.textContent = label;
  const f = $('#modeFlag');
  if (f) f.textContent = chatMode === 'live' ? 'Local model · proxied' : 'No model · recorded answers';
}

/* a proxy that answers /api/health puts the ask box into live mode; anything
   else leaves it on the recorded answers, silently */
async function probeLive() {
  try {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 1500);
    const res = await fetch('/api/health', { signal: ctl.signal, cache: 'no-store' });
    clearTimeout(t);
    if (!res.ok) return;
    const j = await res.json();
    if (j && j.ok) { chatMode = 'live'; paintMode(); }
  } catch (e) { /* no proxy: recorded answers, no dialog */ }
}

async function askLive(q) {
  try {
    const opened = objects().filter(o => state.opened.has(o.id))
      .map(o => ({ id: o.id.toUpperCase(), label: objLabel(o), text: clueText(o) }));
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 12000);
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      signal: ctl.signal,
      body: JSON.stringify({ question: q, room: { id: room().id, name: room().name }, opened })
    });
    clearTimeout(t);
    if (!res.ok) return null;
    const j = await res.json();
    const a = j && typeof j.answer === 'string' ? j.answer.trim() : '';
    return a || null;
  } catch (e) { return null; }
}

async function ask(q) {
  q = String(q || '').trim();
  if (!q) return;
  pushAsk('you', esc(q));
  const res = localAnswer(q);
  if (res.soft && chatMode === 'live') {
    const live = await askLive(q);
    if (live) return pushAsk('agent', esc(live).replace(/\n/g, '<br>'), 'answer');
    chatMode = 'offline';
    paintMode();
    return pushAsk('agent', res.html + `<div class="qa-note">${esc((CHAT.say || {}).liveFail || '')}</div>`, res.kind);
  }
  pushAsk('agent', res.html, res.kind);
}

/* ---------------- modal ---------------- */
function openCard(kicker, html) {
  $('#cardKicker').textContent = kicker;
  $('#cardBody').innerHTML = html;
  $('#modal').classList.add('on');
  $('#modal').setAttribute('aria-hidden', 'false');
}
function showVictory(r, usedSecs, code) {
  const total = (r.objects || []).length;
  const elapsed = Math.max(0, usedSecs || 0);
  const mm = String(Math.floor(elapsed / 60)).padStart(2, '0');
  const ss = String(elapsed % 60).padStart(2, '0');
  const hasNext = state.idx + 1 < ROOMS.length && ROOMS[state.idx + 1].playable;
  openCard(`Room ${r.id} · Escaped`, `
    <h3>${r.name} — Cleared</h3>
    <p>${state.opened.size} of ${total} pieces of evidence logged. The exit lock disengaged and you escaped the room.</p>
    <div class="win-stats">
      <div class="win-stat"><span>Evidence</span><b>${state.opened.size} / ${total}</b></div>
      <div class="win-stat"><span>Time</span><b>${mm}:${ss}</b></div>
      <div class="win-stat"><span>Hints</span><b>${state.hint} / 3</b></div>
      ${code ? `<div class="win-stat"><span>Code</span><b>${esc(code)}</b></div>` : ''}
    </div>
    <div class="win-actions">
      ${hasNext ? '<button class="btn primary" id="winNext">Next room</button>' : ''}
      <button class="btn" id="winCorr">Back to corridor</button>
    </div>
  `);
  const nextBtn = $('#winNext');
  if (nextBtn) nextBtn.addEventListener('click', () => {
    closeCard();
    state.idx = (state.idx + 1) % ROOMS.length;
    show('corridor');
    paintDoors();
    enter();
  });
  const corrBtn = $('#winCorr');
  if (corrBtn) corrBtn.addEventListener('click', () => {
    closeCard();
    show('corridor');
    paintDoors();
  });
}
function closeCard() {
  $('#modal').classList.remove('on');
  $('#modal').setAttribute('aria-hidden', 'true');
}

/* ---------------- the terminal ----------------
   Clicking the monitor pushes the camera in on its screen and the agent
   interface becomes that screen: same trace, same pipeline, same ask box,
   drawn in phosphor. Closing pulls the camera back to the room. */
function openTerm() {
  if (state.view !== 'room') return;
  const sc = document.querySelector('#scenes .scene.sc-on');
  const t = sc && sc.querySelector('.term');
  if (sc && t) {
    const cx = t.offsetLeft + t.offsetWidth / 2;
    const cy = t.offsetTop + t.offsetHeight / 2;
    sc.style.transformOrigin = cx + 'px ' + cy + 'px';
    sc.classList.add('pushed');
  }
  $('#app').classList.add('crt-on');
  $('#panel').classList.add('crt');
  $('#panel').classList.add('on');
  $('#panel').setAttribute('aria-hidden', 'false');
  $('#scrim').classList.add('on');
  renderPanel();
  const p = $('#panel');
  p.style.transition = 'none'; void p.offsetWidth; p.style.transition = '';
  const inp = $('#askIn');
  if (inp && window.matchMedia('(min-width: 761px)').matches) setTimeout(() => inp.focus({ preventScroll: true }), 420);
}

function closeTerm() {
  const sc = document.querySelector('#scenes .scene.sc-on');
  if (sc) { sc.classList.remove('pushed'); sc.style.transformOrigin = ''; }
  $('#app').classList.remove('crt-on');
  $('#panel').classList.remove('crt');
  const inp = $('#askIn');
  if (inp) inp.blur();
}

/* ---------------- signature moments ---------------- */
/* boot: tape static, the mark assembles, then START. Once per load, any click
   ends it, and deep links skip it entirely so captures stay clean. */
function bootSeq() {
  const b = $('#boot');
  if (!b) return;
  const q = new URLSearchParams(location.search);
  if ([...q.keys()].length) { b.remove(); return; }
  const short = window.matchMedia('(max-width: 760px)').matches;
  const go = $('#bootGo');
  setTimeout(() => { if (go) go.classList.add('on'); }, short ? 900 : 1900);
  let done = false;
  const end = () => {
    if (done) return;
    done = true;
    b.classList.add('off');
    setTimeout(() => b.remove(), 700);
  };
  b.addEventListener('click', end);
  setTimeout(end, short ? 4200 : 6500);   /* never hold a demo hostage */
}

/* solve moment: a short tape tear, then the corridor */
function vhs(done) {
  const g = $('#glitch');
  if (!g) { done(); return; }
  SFX.play('glitch');
  g.classList.remove('go');
  void g.offsetWidth;
  g.classList.add('go');
  setTimeout(() => { g.classList.remove('go'); done(); }, 620);
}

/* ---------------- boot ---------------- */
async function boot() {
  bootSeq();
  try {
    const res = await fetch('rooms.json', { cache: 'no-store' });
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();
    ROOMS = data.rooms || [];
    PIPE = data.pipeline || [];
    BENCH = data.benchmark || '';
    Object.assign(CHAT, data.chat || {});
  } catch (e) {
    document.body.insertAdjacentHTML('beforeend',
      `<div style="position:fixed;inset:0;display:grid;place-items:center;background:#0b0d09;color:#D6DBC2;font:13px/1.7 monospace;text-align:center;padding:40px;z-index:99">
        <div><b style="font-size:16px;letter-spacing:.1em">rooms.json could not be loaded</b>
        <p style="max-width:44ch;margin:14px auto 0;color:#6E775E">Serve this folder over http so the browser may read it:<br><br>
        <code style="color:#A6B477">python3 -m http.server 8000 --directory exit404-app</code><br><br>
        then open <code style="color:#A6B477">http://localhost:8000</code></p></div></div>`);
    return;
  }

  const q = new URLSearchParams(location.search);
  if (q.get('idx') !== null) {
    state.idx = Math.min(ROOMS.length - 1, Math.max(0, parseInt(q.get('idx'), 10) || 0));
  }

  renderScenes();
  buildDoors();
  syncRoom();

  $('#prev').addEventListener('click', () => select(state.idx - 1, true));
  $('#next').addEventListener('click', () => select(state.idx + 1, true));
  $('#enter').addEventListener('click', enter);
  $('#backBtn').addEventListener('click', leave);
  $('#roomFirstPerson').addEventListener('click', async event => {
    if (event.button || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const pending = window.EX?.flushRoomActions?.();
    if (!pending) return;
    event.preventDefault();
    const target = event.currentTarget.href;
    await pending;
    location.assign(target);
  });
  $('#cardClose').addEventListener('click', closeCard);
  $('#modal').addEventListener('click', e => { if (e.target.id === 'modal') closeCard(); });

  const wide = () => window.matchMedia('(min-width: 761px)').matches;
  function dockPanel() {
    /* desktop: the room gives up the width; phone: the panel is a sheet over it */
    if (!wide()) return;
    $('#app').classList.add('shift');
    $('#scrim').classList.add('dock');
    requestAnimationFrame(centerTrack);
    setTimeout(centerTrack, 400);
    setTimeout(scaleSizes, 400);
  }
  function undockPanel() {
    $('#app').classList.remove('shift');
    $('#scrim').classList.remove('dock');
    requestAnimationFrame(centerTrack);
    setTimeout(centerTrack, 400);
    setTimeout(scaleSizes, 400);
  }
  $('#agentBtn').addEventListener('click', () => {
    closeTerm();
    $('#panel').classList.add('on');
    $('#panel').setAttribute('aria-hidden', 'false');
    $('#scrim').classList.add('on');
    dockPanel();
  });
  $('#panelClose').addEventListener('click', shut);
  $('#scrim').addEventListener('click', shut);
  function shut() {
    closeTerm();
    $('#panel').classList.remove('on');
    $('#panel').setAttribute('aria-hidden', 'true');
    $('#scrim').classList.remove('on');
    undockPanel();
  }
  /* tabs: TRACE is the default; PIPELINE is the architecture view */
  $$('.ptab').forEach(t => t.addEventListener('click', () => {
    const name = t.dataset.tab;
    $$('.ptab').forEach(x => {
      x.classList.toggle('on', x === t);
      x.setAttribute('aria-selected', String(x === t));
    });
    $$('.pane').forEach(p => p.classList.toggle('on', p.id === 'pane-' + name));
    if (name === 'pipe') renderPipe();
  }));
  $('#hintBtn').addEventListener('click', async () => {
    const max = Math.max(0, (room().hints || []).length - 1);
    if (state.hint >= max) return;
    if (window.EX && EX.live && EX.askHint) {
      const nextLvl = Math.min(3, state.hint + 1);
      const res = await EX.askHint(room().id, nextLvl);
      if (res && res.hint) {
        state.hint = res.level || nextLvl;
        renderPanel();
        $('#hintText').textContent = res.hint;
        return;
      }
    }
    state.hint += 1;
    renderPanel();
  });

  /* ask box: recorded answers out of the box, local model when server.py is up */
  $('#askForm').addEventListener('submit', e => {
    e.preventDefault();
    const inp = $('#askIn');
    const v = inp.value;
    inp.value = '';
    ask(v);
  });
  paintMode();
  probeLive();

  /* one mute control, covering music, ambience and every door sound */
  $('#muteBtn').addEventListener('click', () => {
    const v = !SFX.isMuted();
    SFX.setMuted(v);
    const b = $('#muteBtn');
    b.textContent = v ? 'Muted' : 'Sound on';
    b.classList.toggle('off', v);
    b.setAttribute('aria-pressed', v ? 'true' : 'false');
    if (!v && state.view === 'room') {
      const r = room();
      SFX.music(r.music || 'hum', 1.2);
      const w = (r.stage || {}).window;
      if (w && w.rain) SFX.amb('rain');
    }
  });

  document.addEventListener('keydown', e => {
    /* typing in the ask box must never move the player or leave the room */
    if (e.target && e.target.id === 'askIn') { if (e.key === 'Escape') e.target.blur(); return; }
    if (state.view === 'corridor' && e.key === 'ArrowLeft') select(state.idx - 1, true);
    if (state.view === 'corridor' && e.key === 'ArrowRight') select(state.idx + 1, true);
    if (e.key === 'Escape') {
      if ($('#modal').classList.contains('on')) { closeCard(); return; }
      if (state.view === 'room') { leave(); return; }
      shut();
    }
  });

  window.addEventListener('resize', () => { centerTrack(); scaleSizes(); });

  /* the REC clock runs from load and only ever counts up */
  renderTC();
  setInterval(() => { tcSecs += 1; renderTC(); }, 1000);

  /* deep links for review: ?room=2&open=e1,e2&panel=1&secs=30 */
  if (q.get('room') !== null) {
    const i = Math.min(ROOMS.length - 1, Math.max(0, parseInt(q.get('room'), 10) || 0));
    state.idx = i;
    if (q.get('secs')) ROOMS[i].timer = Math.max(1, parseInt(q.get('secs'), 10) || 1);
    activateScene(i);
    remain = ROOMS[i].timer;
    show('room');
    syncRoom();
    if (q.get('from') === 'first-person' && window.EX?.loadRoomState && room().playable) {
      const id = room().id;
      state.room = id;
      try {
        const saved = await EX.loadRoomState(id);
        if (state.view === 'room' && room().id === id) {
          const discovered = new Set([...saved.opened_ids, ...saved.solved_objects]);
          for (const item of objects()) {
            if (!item.sealed && discovered.has(item.id)) state.opened.add(item.id);
          }
          syncRoom();
        }
      } catch { /* The static 2D build can still open the requested room. */ }
    }
  }
  if (q.get('open')) {
    q.get('open').split(',').forEach(id => {
      const o = objects().find(x => x.id === id);
      if (o) { state.opened.add(id); state.anim[id] = true; }
    });
    syncRoom();   /* paint the opened props (drawer out, safe open) before the shot */
  }
  if (q.get('tab') === 'pipe') {
    const t = document.querySelector('.ptab[data-tab="pipe"]');
    if (t) t.click();
  }
  if (q.get('panel')) {
    syncRoom(); $('#agentBtn').click();
    /* a deep link lands the panel already open, not mid-slide */
    const p = $('#panel'); p.style.transition = 'none'; void p.offsetWidth; p.style.transition = '';
    const v = document.querySelector('.view.on'); if (v) { v.style.transition = 'none'; void v.offsetWidth; v.style.transition = ''; }
    centerTrack();
  }
  if (q.get('term')) { setTimeout(() => openTerm(), 80); }
  if (q.get('ask')) {
    $('#agentBtn').click();
    const p2 = $('#panel'); p2.style.transition = 'none'; void p2.offsetWidth; p2.style.transition = '';
    setTimeout(() => ask(q.get('ask')), 60);
  }
  if (q.get('vhs')) setTimeout(() => vhs(() => {}), 350);
  if (q.get('bolt')) bolt();
  if (q.get('view') === 'door') {
    paintDoor();
    show('door');
    if (q.get('still')) { const sw = $('#swing'); sw.style.transition = 'none'; sw.classList.add('open'); $('#fill').style.width = '100%'; $('#pct').textContent = '47%'; }
    else setTimeout(() => $('#swing').classList.add('open'), 60);
  }
}

document.addEventListener('DOMContentLoaded', boot);

