/* EXIT404 — Member 5 extensions (Marwan).
   Loaded after app.js. Adds, without rewriting the engine:
     1. Backend link    : talks to the FastAPI server (/api/health, /api/ask, /api/act)
     2. HITL            : the agent proposes actions ("enter 0801", "open the drawer"); you approve or reject
     3. Live run monitor: real per-node trace, latency, tokens, retries from the backend
     4. Evidence board  : a corkboard graph of clues → chain → code → safe (third panel tab)
     5. Case report     : benchmark dashboard (LLM vs RAG vs Agentic RAG) + this session's stats
     6. QR access       : scan to play on a phone
     7. Best times      : per-room records kept in this browser
   Solutions never reach the browser: codes are checked by the server (/api/act) or,
   on a static host with no server, against salted hashes in rooms.json. */

const EX = window.EX = {
  live: false, health: null, mode: 'auto', runs: [], pending: {}, nextAct: 1, devKey: '',
  stats: { asked: 0, approved: 0, rejected: 0, actionsOk: 0, actionsFail: 0 }
};

/* ------------------------------------------------------------------ utils */
const exFetch = async (path, body, ms = 15000) => {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), ms);
  try {
    const res = await fetch(path, body === undefined ? { signal: ctl.signal, cache: 'no-store' } : {
      method: 'POST', headers: { 'content-type': 'application/json' }, signal: ctl.signal, body: JSON.stringify(body)
    });
    if (!res.ok) throw new Error(res.status);
    return await res.json();
  } finally { clearTimeout(t); }
};
const exStore = {
  get(k, d) { try { return JSON.parse(localStorage.getItem('exit404.' + k)) ?? d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('exit404.' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } }
};
const SESSION_ID = (() => {
  let s = exStore.get('sid', null);
  if (!s) { s = Math.random().toString(36).slice(2, 12); exStore.set('sid', s); }
  return s;
})();

/* sha256 → hex. crypto.subtle needs https or localhost; phones on plain http get the JS fallback. */
async function sha256hex(text) {
  const data = new TextEncoder().encode(text);
  if (window.crypto && crypto.subtle) {
    const buf = await crypto.subtle.digest('SHA-256', data);
    return [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
  }
  return sha256Fallback(data);
}
function sha256Fallback(bytes) {
  const K = [0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
  const H = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
  const l = bytes.length, withOne = l + 9, total = Math.ceil(withOne / 64) * 64;
  const m = new Uint8Array(total); m.set(bytes); m[l] = 0x80;
  const dv = new DataView(m.buffer); dv.setUint32(total - 4, l * 8); dv.setUint32(total - 8, Math.floor(l / 0x20000000));
  const w = new Uint32Array(64), r = (x, n) => (x >>> n) | (x << (32 - n));
  for (let o = 0; o < total; o += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
    for (let i = 16; i < 64; i++) {
      const s0 = r(w[i-15], 7) ^ r(w[i-15], 18) ^ (w[i-15] >>> 3), s1 = r(w[i-2], 17) ^ r(w[i-2], 19) ^ (w[i-2] >>> 10);
      w[i] = (w[i-16] + s0 + w[i-7] + s1) | 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const t1 = (h + (r(e, 6) ^ r(e, 11) ^ r(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const t2 = ((r(a, 2) ^ r(a, 13) ^ r(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    [a, b, c, d, e, f, g, h].forEach((v, i) => { H[i] = (H[i] + v) | 0; });
  }
  return H.map(v => (v >>> 0).toString(16).padStart(8, '0')).join('');
}

/* clue text for the agent: keep a space where the markup had a line break
   (the original glued "Archive note" + "08 · 01" into "Archive note08 · 01") */
clueText = function (o) {
  const parts = [o.onPaper, (o.onBox || []).join(' '), o.big, o.note, o.lead, o.title].filter(Boolean)
    .map(h => { const d = document.createElement('div'); d.innerHTML = String(h).replace(/<[^>]+>/g, ' '); return d.textContent; });
  return parts.join(' · ').replace(/\s+/g, ' ').trim();
};

/* ------------------------------------------------------------------ 1. backend link */
probeLive = async function () {
  try {
    const j = await exFetch('/api/health', undefined, 1500);
    if (j && j.ok) {
      EX.live = true; EX.health = j; chatMode = 'live';
      paintMode(); paintLiveChip(); renderRun();
      const flag = document.querySelector('.p-flags .flag');
      if (flag) flag.textContent = j.mode === 'live_api' ? 'Live LLM + RAG' : 'Multi-Query RAG';
      const mf = document.getElementById('modeFlag');
      if (mf) mf.textContent = j.mode_label || 'Local Multi-Query RAG';
      const am = document.getElementById('askMode');
      if (am) am.textContent = j.mode_label || 'Local Multi-Query RAG';
      const hon = document.querySelector('.honesty');
      if (hon) hon.textContent = 'Live RAG mode: retrieval runs server-side over unlocked room evidence only (sealed items are excluded before retrieval). Codes are checked server-side and never exposed to players.';
    }
  } catch (e) { /* static host: recorded answers + hashed code check */ }
  paintLiveChip();
};

const pendingRoomActions = new Set();
EX.syncAction = async function (roomId, objectId, action) {
  if (!EX.live) return;
  const sync = exFetch('/api/act', {
    session_id: SESSION_ID, room_id: roomId, object_id: objectId || '', action, decision: 'player'
  });
  pendingRoomActions.add(sync);
  try {
    await sync;
  } catch (e) { /* ignore sync error if offline */ }
  finally { pendingRoomActions.delete(sync); }
};

EX.flushRoomActions = () => pendingRoomActions.size ? Promise.allSettled(pendingRoomActions) : null;
EX.loadRoomState = roomId => exFetch(`/api/state/${encodeURIComponent(SESSION_ID)}/${encodeURIComponent(roomId)}`, undefined, 1500);

EX.askHint = async function (roomId, level) {
  if (!EX.live) return null;
  try {
    return await exFetch('/api/hint', { session_id: SESSION_ID, room_id: roomId, level: level || null });
  } catch (e) { return null; }
};

askLive = async function (q) {
  try {
    const opened = objects().filter(o => state.opened.has(o.id))
      .map(o => ({ id: o.id.toUpperCase(), label: objLabel(o), text: clueText(o) }));
    const j = await exFetch('/api/ask', {
      question: q, session_id: SESSION_ID, room: { id: room().id, name: room().name }, opened, mode: EX.mode
    }, 30000);
    if (!j || typeof j.answer !== 'string' || !j.answer.trim()) return null;
    EX.runs.push({ room: room().id, q, ...j, at: Date.now() });
    renderRun(j);
    return j;
  } catch (e) { return null; }
};

const exOrigAsk = ask;
ask = async function (q) {
  q = String(q || '').trim();
  if (!q) return;
  EX.stats.asked += 1;
  const act = parseAction(q);
  if (act) { pushAsk('you', esc(q)); return proposeAction(act); }
  if (EX.live && EX.mode !== 'recorded_demo') {
    if (intent(q, 'hint')) {
      pushAsk('you', esc(q));
      const nextLvl = Math.min(3, (state.hint || 0) + 1);
      const h = await EX.askHint(room().id, nextLvl);
      if (h && h.hint) {
        state.hint = h.level || nextLvl;
        renderPanel();
        return pushAsk('agent', esc(h.hint), 'hint');
      }
    }
    pushAsk('you', esc(q));
    pushAsk('agent', '<span class="ex-dots">validating gate · multi-query retrieving · synthesizing</span>', '');
    const j = await askLive(q);
    const k = askLog.findIndex(m => m.html.includes('ex-dots'));
    if (k >= 0) askLog.splice(k, 1);
    if (j && j.model_unavailable) {
      return pushAsk('agent', `${esc(j.answer)} <div class="qa-note"><button type="button" class="mini" id="exUseLocalRag">Use Local Multi-Query RAG</button> <button type="button" class="mini" id="exUseDemo">Use Recorded Demo</button></div>`, 'refuse');
    }
    if (j && j.answer) return pushAsk('agent', esc(j.answer).replace(/\n/g, '<br>'), 'answer');
    return pushAsk('agent', 'The RAG backend could not be reached. No silent fallback was used — retry or switch explicitly to Recorded Demo mode.', 'refuse');
  }
  return exOrigAsk(q);
};

/* the keypad: checked by the server, or by hash on a static host. Never by a plain code in the page. */
async function verifyCode(o, value, decision) {
  const r = room();
  if (EX.live) {
    try {
      const j = await exFetch('/api/act', { session_id: SESSION_ID, room_id: r.id, object_id: o.id,
        action: 'enter_code', value, decision: decision || 'player' });
      return !!j.success;
    } catch (e) { /* server went away: fall through to the hash */ }
  }
  if (!o.codeHash) return false;
  return (await sha256hex(`exit404:${r.id}:${o.id}:${value}`)) === o.codeHash;
}

EX.verifyPuzzleAction = async function (o, action, value, decision) {
  const r = room();
  if (!EX.live) {
    if (!o.codeHash) return false;
    return (await sha256hex(`exit404:${r.id}:${o.id}:${value}`)) === o.codeHash;
  }
  try {
    const j = await exFetch('/api/act', {
      session_id: SESSION_ID, room_id: r.id, object_id: o.id,
      action, value, decision: decision || 'player'
    });
    EX.lastAct = j;
    return !!j.success;
  } catch (e) { return false; }
};

const exOrigPress = press;
press = function (k, o) {
  if (k !== 'enter') return exOrigPress(k, o);
  const value = padVal;
  verifyCode(o, value, 'player').then(ok => exOrigPress('enter', { ...o, code: ok ? value : '\u0000' }));
};

/* ------------------------------------------------------------------ 2. HITL */
function parseAction(q) {
  const r = room();
  if (!r.playable) return null;
  const t = q.toLowerCase();
  const code = t.match(/\b(?:enter|type|try|input|punch(?:\s+in)?|use|dial)\s+(?:the\s+)?(?:code\s+|combination\s+|pin\s+|digits\s+)?(\d{3,6})\b/);
  if (code) {
    const safe = objects().find(o => o.codeHash && !state.opened.has(o.id)) || objects().find(o => o.codeHash);
    if (!safe) return null;
    return { type: 'enter_code', obj: safe, value: code[1] };
  }
  const op = t.match(/^\s*(?:please\s+|can you\s+|could you\s+)?(open|search|inspect|examine|pull out|look in(?:to)?|check)\s+(.+?)\??$/);
  if (op && !/^(what|which|how)\b/.test(op[2])) {
    const o = mention(op[2]);
    if (!o) return null;
    if (o.codeHash && !state.opened.has(o.id)) return { type: 'needs_code', obj: o };
    return { type: 'open', obj: o };
  }
  return null;
}

function proposeAction(act) {
  const o = act.obj;
  if (act.type === 'needs_code') {
    return pushAsk('agent', `<b>${esc(objLabel(o))}</b> is locked by a keypad. Tell me <b>enter ####</b> with the digits you derived and I will ask before I try them.`, 'refuse');
  }
  if (act.type === 'open' && state.opened.has(o.id)) {
    return pushAsk('agent', `<b>${esc(objLabel(o))}</b> is already open. Click it in the room to read it again.`, 'answer');
  }
  const id = EX.nextAct++;
  EX.pending[id] = act;
  const what = act.type === 'enter_code'
    ? `enter_code → ${esc(objLabel(o))} (${o.id.toUpperCase()}) · value ${esc(act.value)}`
    : `open → ${esc(objLabel(o))} (${o.id.toUpperCase()})`;
  pushAsk('agent', `<div class="ex-hitl" data-act="${id}">
      <div class="ex-hitl-h">Agent wants to act · your approval is needed</div>
      <code>${what}</code>
      <div class="ex-hitl-b"><button type="button" data-d="approved">Approve</button><button type="button" data-d="rejected">Reject</button></div>
    </div>`, 'hitl');
  renderRun({ route: 'game_action', proposed: true, execution_trace: [
    { node: 'router', duration_ms: 0, summary: 'route = game_action' },
    { node: 'propose_action', duration_ms: 0, summary: what.replace(/<[^>]+>/g, '') },
    { node: 'human_review', duration_ms: 0, summary: 'waiting for you', status: 'running' }] });
}

async function decide(id, decision) {
  const act = EX.pending[id];
  if (!act) return;
  delete EX.pending[id];
  const entry = askLog.find(m => m.html.includes(`data-act="${id}"`));
  const o = act.obj;
  let result;
  if (decision === 'rejected') {
    EX.stats.rejected += 1;
    result = 'Rejected. Nothing was touched.';
    if (EX.live) exFetch('/api/act', { session_id: SESSION_ID, room_id: room().id, object_id: o.id, action: act.type, value: act.value || null, decision }).catch(() => {});
  } else {
    EX.stats.approved += 1;
    if (act.type === 'enter_code') {
      const ok = await verifyCode(o, act.value, 'approved');
      if (ok) {
        EX.stats.actionsOk += 1;
        log(o); state.anim[o.id] = true; syncRoom(); showCard(o, true);
        result = `Approved · executed. The keypad took ${esc(act.value)} and ${esc(objLabel(o))} opened.`;
      } else {
        EX.stats.actionsFail += 1;
        result = `Approved · executed. ACCESS DENIED — ${esc(act.value)} is not the code.`;
      }
    } else {
      EX.stats.actionsOk += 1;
      if (EX.live) exFetch('/api/act', { session_id: SESSION_ID, room_id: room().id, object_id: o.id, action: 'open', value: null, decision }).catch(() => {});
      openObject(o.id);
      result = `Approved · executed. ${esc(objLabel(o))} is open.`;
    }
  }
  if (entry) { entry.html = `<div class="ex-hitl done ${decision}"><div class="ex-hitl-h">${decision === 'approved' ? 'Approved by you' : 'Rejected by you'}</div><span>${result}</span></div>`; entry.kind = 'hitl'; }
  paintAsk();
  const tr = (EX.lastRun && EX.lastRun.execution_trace) || [];
  renderRun({ route: 'game_action', execution_trace: tr.filter(t => t.node !== 'human_review').concat([
    { node: 'human_review', duration_ms: 0, summary: decision },
    ...(decision === 'approved' ? [{ node: 'execute_action', duration_ms: 0, summary: result.replace(/<[^>]+>/g, '') }] : [])]) });
}

/* ------------------------------------------------------------------ 3. live run monitor */
function renderRun(j) {
  if (j) EX.lastRun = j;
  const host = document.getElementById('exRun');
  if (!host) return;
  const run = EX.lastRun;
  if (!run) {
    host.innerHTML = `<div class="ex-run-h"><span>Live run</span><b>${EX.live ? 'ready · ask the agent a question' : 'backend offline · recorded trace below'}</b></div>`;
    return;
  }
  const tr = run.execution_trace || [];
  const max = Math.max(1, ...tr.map(t => t.duration_ms || 0));
  const ev = run.evaluation_result || {};
  const f = v => (v == null ? '–' : Number(v).toFixed(2));
  const pt = run.player_trace || null;
  const nlpBlock = pt ? `
    <div class="ex-nlp">
      <div><span>Method</span><b>${esc(pt.retrieval_method || 'multiquery_bm25')}</b></div>
      <div><span>Query refined</span><b>${pt.query_refined ? 'Yes (Multi-Query)' : 'No'}</b></div>
      <div><span>Sufficient</span><b>${pt.sufficient ? 'Yes' : 'Insufficient'}</b></div>
      <div><span>Retrieved</span><b>${(pt.retrieved_sources || []).map(s => esc(s.id)).join(', ') || 'None'}</b></div>
    </div>` : '';
  host.innerHTML = `
    <div class="ex-run-h"><span>${EX.live ? esc(run.mode_label || 'Live RAG') : 'Recorded Demo'}</span><b>${esc(run.route || '')}${run.latency_ms != null ? ' · ' + Math.round(run.latency_ms) + ' ms' : ''}</b></div>
    ${nlpBlock}
    <div class="ex-run-k">
      <div><span>Tokens</span><b>${run.tokens_in != null ? run.tokens_in + ' → ' + run.tokens_out : '–'}</b></div>
      <div><span>Refined</span><b>${run.retries != null ? (run.retries > 0 ? 'Yes' : 'No') : '–'}</b></div>
      <div><span>Relevance</span><b>${f(ev.relevance_score)}</b></div>
      <div><span>Grounded</span><b>${f(ev.groundedness_score)}</b></div>
    </div>
    <div class="ex-nodes">${tr.map(t => `<div class="ex-node ${t.status === 'running' ? 'run' : ''}">
        <span class="n">${esc(t.node)}</span>
        <span class="bar"><i style="width:${Math.max(3, (t.duration_ms || 0) / max * 100)}%"></i></span>
        <span class="ms">${t.duration_ms != null ? (t.duration_ms < 10 ? t.duration_ms.toFixed(1) : Math.round(t.duration_ms)) : ''}</span>
        <span class="s">${esc(t.summary || '')}</span></div>`).join('')}</div>
    <div class="ex-run-f">${run.model ? `mode ${esc(run.mode_label || run.model)}` : ''}${run.redacted ? ' · code redacted' : ''} · <button type="button" class="mini" id="exDevBtn">Dev diagnostics</button></div>
    <div class="ex-dev" id="exDevOut"></div>`;
  const devBtn = document.getElementById('exDevBtn');
  if (devBtn) devBtn.addEventListener('click', async () => {
    const key = EX.devKey || window.prompt('Enter Developer Key (X-EXIT404-DEV-KEY):') || '';
    if (!key) return;
    EX.devKey = key;
    const out = document.getElementById('exDevOut');
    try {
      const res = await fetch(`/api/dev/diagnostics?session_id=${encodeURIComponent(SESSION_ID)}&room_id=${encodeURIComponent(room().id)}`, {
        headers: { 'X-EXIT404-DEV-KEY': key }, cache: 'no-store'
      });
      if (!res.ok) { out.textContent = 'Access denied (invalid developer key).'; return; }
      const d = await res.json();
      out.innerHTML = `<pre>${esc(JSON.stringify(d, null, 2))}</pre>`;
    } catch (e) { out.textContent = 'Diagnostics unavailable.'; }
  });
}

/* ------------------------------------------------------------------ 4. evidence board */
function renderBoard() {
  const host = document.getElementById('exBoard');
  if (!host) return;
  const r = room(), objs = objects();
  if (!r.playable || !r.code) {
    host.innerHTML = `<div class="ex-empty">No evidence chain in this room yet. The board fills in when a room has a puzzle.</div>`;
    return;
  }
  const W = 380, H = 330, from = r.code.from || [];
  const safe = objs.find(o => o.codeHash);
  const others = objs.filter(o => !from.includes(o.id) && o !== safe);
  const pos = {};
  from.forEach((id, i) => { pos[id] = { x: (W / (from.length + 1)) * (i + 1), y: 62 }; });
  others.forEach((o, i) => { pos[o.id] = { x: (W / (others.length + 1)) * (i + 1), y: 272 }; });
  const codeP = { x: W * 0.36, y: 170 };
  if (safe) pos[safe.id] = { x: W * 0.76, y: 170 };
  const have = from.filter(id => state.opened.has(id)).length, closed = have === from.length;
  const card = (o, p) => {
    const on = state.opened.has(o.id), w = 112, h = 54;
    const text = on ? (o.find || o.short || '') : 'sealed';
    return `<g class="ex-card ${on ? 'on' : 'off'}" data-obj="${o.id}" transform="translate(${p.x - w / 2},${p.y - h / 2})">
      <rect width="${w}" height="${h}" rx="2"/>
      <circle cx="${w / 2}" cy="4" r="3.2" class="pin"/>
      <text x="8" y="19" class="k">${o.id.toUpperCase()} · ${esc((o.short || o.label || '').slice(0, 14))}</text>
      <text x="8" y="38" class="v">${esc(String(text).slice(0, 15))}</text></g>`;
  };
  const string = (a, b, on) => `<path d="M${a.x},${a.y} Q${(a.x + b.x) / 2},${Math.max(a.y, b.y) + 22} ${b.x},${b.y}" class="ex-str ${on ? 'on' : ''}"/>`;
  let s = '';
  from.forEach(id => { s += string(pos[id], codeP, state.opened.has(id)); });
  if (safe) s += string(codeP, pos[safe.id], closed);
  s += from.map(id => card(objs.find(o => o.id === id), pos[id])).join('');
  s += others.map(o => card(o, pos[o.id])).join('');
  if (safe) s += card(safe, pos[safe.id]);
  s += `<g class="ex-code ${closed ? 'on' : ''}" transform="translate(${codeP.x - 58},${codeP.y - 24})">
      <rect width="116" height="48" rx="2"/><text x="58" y="20" text-anchor="middle" class="k">${esc(r.code.label || 'code')}</text>
      <text x="58" y="38" text-anchor="middle" class="v">${closed ? '· · · ·  derive it' : have + ' / ' + from.length + ' clues'}</text></g>`;
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="ex-svg" role="img" aria-label="Evidence board">${s}</svg>
    <p class="pipe-foot">${closed ? 'Every required clue is pinned. The string closes on the keypad: the code is yours to derive.' : `Red string = a clue the code depends on. ${from.length - have} still sealed.`} Tap an open card to reread it.</p>`;
  host.querySelectorAll('.ex-card').forEach(g => g.addEventListener('click', () => {
    const o = objs.find(x => x.id === g.dataset.obj);
    if (o && state.opened.has(o.id)) showCard(o, false); else toast('Sealed · open it in the room first');
  }));
}

const exOrigRenderPanel = renderPanel;
renderPanel = function () { exOrigRenderPanel(); renderBoard(); renderRun(); };

/* ------------------------------------------------------------------ 5. case report */
async function openReport() {
  const ov = document.getElementById('exReport');
  ov.classList.add('on');
  const body = ov.querySelector('.ex-rep-b');
  body.innerHTML = '<p class="ex-empty">Reading the case file…</p>';
  let bench = null, usage = null;
  try { bench = EX.live ? await exFetch('/benchmark/summary') : await exFetch('results/benchmark_summary.json'); } catch (e) { /* none */ }
  if (EX.live) { try { usage = await exFetch('/api/stats'); } catch (e) { /* none */ } }
  body.innerHTML = reportBench(bench) + reportSession(usage);
  const run = body.querySelector('#exRunBench');
  if (run) run.addEventListener('click', async () => {
    run.disabled = true; run.textContent = 'Running…';
    try { await exFetch('/benchmark/run', { runs: 3 }); } catch (e) { run.textContent = 'Could not start'; return; }
    const poll = setInterval(async () => {
      const j = await exFetch('/benchmark/summary').catch(() => null);
      const st = j && j.status;
      if (st && st.status === 'running') run.textContent = `Running ${st.progress}/${st.total}`;
      else { clearInterval(poll); openReport(); }
    }, 1000);
  });
}

const SYS = { llm: ['LLM only', '#8a8f7c'], rag: ['RAG', '#7fb3c8'], agentic_rag: ['Agentic RAG', '#A6B477'] };
function bars(title, rows, key, fmt, max) {
  const m = max || Math.max(1e-9, ...rows.map(r => r[key] || 0));
  return `<div class="ex-chart"><div class="ex-chart-t">${title}</div>${rows.map(r => {
    const v = r[key];
    return `<div class="ex-bar"><span>${(SYS[r.system] || [r.system])[0]}</span>
      <i><b style="width:${v == null ? 0 : Math.max(1.5, v / m * 100)}%;background:${(SYS[r.system] || [0, '#ccc'])[1]}"></b></i>
      <em>${v == null ? 'n/a' : fmt(v)}</em></div>`;
  }).join('')}</div>`;
}
function reportBench(j) {
  const S = (j && j.summary) || [];
  if (!S.length) {
    return `<section><h3>Model comparison</h3><p class="ex-empty">No benchmark results yet. ${EX.live
      ? '<button class="ex-btn" id="exRunBench">Run the benchmark (3 runs)</button>'
      : 'Start the FastAPI server and run <code>python -m benchmark.run_benchmark --runs 3</code>.'}</p></section>`;
  }
  const m = j.meta || {}, pct = v => Math.round(v * 100) + '%', ms = v => Math.round(v) + ' ms';
  const best = [...S].sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0))[0];
  return `<section>
    <h3>Model comparison <small>${esc(m.num_questions || '?')} questions × ${esc(m.runs || '?')} runs · ${esc(m.llm_model || '')}</small></h3>
    ${m.note && /mock/i.test(m.note) ? `<p class="ex-warn">${esc(m.note)}</p>` : ''}
    <div class="ex-kpis">${S.map(s => `<div class="ex-kpi ${s === best ? 'best' : ''}">
        <span style="color:${(SYS[s.system] || [0, '#ccc'])[1]}">${(SYS[s.system] || [s.system])[0]}</span>
        <b>${pct(s.accuracy || 0)}</b><em>accuracy</em>
        <div>p50 ${ms(s.latency_p50_ms)} · ${Math.round(s.tokens_total_avg)} tok · ${s.avg_retries || 0} retries</div></div>`).join('')}</div>
    <div class="ex-charts">
      ${bars('Accuracy', S, 'accuracy', pct, 1)}
      ${bars('Retrieval hit rate', S, 'retrieval_hit_rate', pct, 1)}
      ${bars('Faithfulness', S, 'faithfulness', v => v.toFixed(2), 1)}
      ${bars('Latency p50', S, 'latency_p50_ms', ms)}
      ${bars('Latency p95', S, 'latency_p95_ms', ms)}
      ${bars('Tokens per query', S, 'tokens_total_avg', v => Math.round(v))}
    </div>
    <div class="ex-row">${EX.live ? '<button class="ex-btn" id="exRunBench">Re-run (3 runs)</button><a class="ex-btn" href="/benchmark/runs.csv">Download CSV</a>' : ''}
      <span class="micro">generated ${m.generated_at ? new Date(m.generated_at).toLocaleString() : ''}</span></div>
  </section>`;
}
function reportSession(usage) {
  const cleared = Object.entries(state.cleared);
  const best = exStore.get('best', {});
  const lat = EX.runs.map(r => r.latency_ms).filter(v => v != null);
  const avg = lat.length ? Math.round(lat.reduce((a, b) => a + b, 0) / lat.length) + ' ms' : '–';
  const tok = EX.runs.reduce((a, r) => a + (r.tokens_in || 0) + (r.tokens_out || 0), 0);
  return `<section><h3>This session <small>${EX.live ? 'live agent' : 'recorded agent'}</small></h3>
    <div class="ex-kpis small">
      <div class="ex-kpi"><b>${cleared.length}</b><em>rooms cleared</em></div>
      <div class="ex-kpi"><b>${EX.stats.asked}</b><em>questions asked</em></div>
      <div class="ex-kpi"><b>${EX.stats.approved} / ${EX.stats.rejected}</b><em>actions approved / rejected</em></div>
      <div class="ex-kpi"><b>${avg}</b><em>avg live latency · ${tok} tokens</em></div>
    </div>
    ${ROOMS.filter(r => r.playable).map(r => {
      const c = state.cleared[r.id];
      return `<div class="ex-line"><span>${r.id} · ${esc(r.name)}</span><b>${c ? 'cleared in ' + fmtTime(c.secs) + ' · ' + c.hints + ' hints' : 'not cleared'}</b><em>${best[r.id] != null ? 'best ' + fmtTime(best[r.id]) : ''}</em></div>`;
    }).join('')}
    ${usage ? `<h3 style="margin-top:22px">All players on this server</h3><div class="ex-kpis small">
      <div class="ex-kpi"><b>${usage.asks}</b><em>agent runs</em></div>
      <div class="ex-kpi"><b>${usage.latency_p50_ms != null ? Math.round(usage.latency_p50_ms) + ' ms' : '–'}</b><em>p50 latency</em></div>
      <div class="ex-kpi"><b>${usage.approval_rate != null ? Math.round(usage.approval_rate * 100) + '%' : '–'}</b><em>HITL approval rate</em></div>
      <div class="ex-kpi"><b>${usage.code_attempts}</b><em>code attempts · ${usage.code_success} correct</em></div></div>` : ''}
  </section>`;
}

/* ------------------------------------------------------------------ 6. QR */
function openQR() {
  const url = (EX.health && EX.health.public_url) || (location.origin + location.pathname);
  const ov = document.getElementById('exQR');
  const qr = qrcode(0, 'M'); qr.addData(url); qr.make();
  ov.querySelector('.ex-qr-img').innerHTML = qr.createSvgTag({ cellSize: 6, margin: 3, scalable: true });
  ov.querySelector('.ex-qr-url').textContent = url;
  const local = /^(localhost|127\.|0\.0\.0\.0|\[::1\])/.test(location.hostname) && !(EX.health && EX.health.public_url);
  ov.querySelector('.ex-qr-warn').style.display = local ? 'block' : 'none';
  ov.classList.add('on');
}

/* ------------------------------------------------------------------ 7. best times */
EX.onClear = (r, secs) => {
  const best = exStore.get('best', {});
  const isBest = best[r.id] == null || secs < best[r.id];
  if (isBest) { best[r.id] = secs; exStore.set('best', best); setTimeout(() => toast(`New best for room ${r.id} · ${fmtTime(secs)}`), 1600); }
  paintBest();
};
function paintBest() {
  const el = document.getElementById('dBest');
  if (!el) return;
  const b = exStore.get('best', {})[room().id];
  el.textContent = b != null ? fmtTime(b) : '–';
}
const exOrigPaintDoors = paintDoors;
paintDoors = function () { exOrigPaintDoors(); paintBest(); };

/* ------------------------------------------------------------------ DOM (inserted before the engine binds its handlers) */
function paintLiveChip() {
  const c = document.getElementById('exLive');
  if (!c) return;
  c.classList.toggle('on', EX.live);
  if (!EX.live) {
    c.textContent = 'Recorded demo';
    c.title = 'Static offline mode: recorded answers, codes checked by hash';
    return;
  }
  const m = (EX.health && EX.health.mode) || 'local_rag';
  c.textContent = m === 'live_api' ? 'Live LLM + RAG' : (m === 'model_unavailable' ? 'Model unavailable' : 'Local RAG');
  c.title = (EX.health && EX.health.mode_label) || 'Local Multi-Query RAG';
}

function mountNotebookSearch(tabs) {
  const form = document.getElementById('notebookSearch');
  const dataset = document.getElementById('notebookDataset');
  const filter = document.getElementById('notebookScopeFilter');
  const scope = document.getElementById('notebookScope');
  const question = document.getElementById('notebookQuestion');
  const submit = form.querySelector('button');
  const status = document.getElementById('notebookStatus');
  const evidence = document.getElementById('notebookEvidence');
  let scopes = [], scopeRequest = 0, searchRequest = 0, timer, loading = false;

  function selectScope() {
    searchRequest++;
    evidence.replaceChildren();
    const selected = scopes.find(item => item.id === scope.value);
    question.value = selected?.query || '';
    question.disabled = !selected;
    submit.disabled = !selected;
    status.textContent = selected ? '' : 'No matching questions or scenarios.';
  }

  function loadScopes() {
    const request = ++scopeRequest;
    clearTimeout(timer);
    scopes = [];
    scope.replaceChildren();
    scope.disabled = true;
    selectScope();
    status.textContent = 'Finding questions and scenarios…';
    timer = setTimeout(async () => {
      try {
        const params = new URLSearchParams({ dataset: dataset.value, q: filter.value.trim() });
        const result = await exFetch('/api/notebooks/scopes?' + params);
        if (request !== scopeRequest) return;
        scopes = result.scopes;
        scopes.forEach(item => scope.add(new Option(item.query || item.label, item.id)));
        scope.disabled = !scopes.length;
        selectScope();
      } catch {
        if (request === scopeRequest) status.textContent = 'Could not load scopes. Try a different filter or dataset.';
      }
    }, 220);
  }

  tabs.addEventListener('click', async event => {
    if (event.target.dataset.tab !== 'data' || loading || !dataset.disabled) return;
    loading = true;
    status.textContent = 'Checking local notebook data…';
    try {
      const { collections } = await exFetch('/api/notebooks/collections');
      dataset.replaceChildren();
      for (const item of collections) {
        const option = new Option(item.available ? item.label : item.label + ' (missing)', item.id);
        option.disabled = !item.available;
        dataset.add(option);
      }
      const available = collections.filter(item => item.available);
      if (!available.length) {
        form.style.display = 'none';
        status.textContent = 'This demo runs without the notebook datasets, so this tab has nothing to search. '
          + 'The room game and the agent on the trace tab work on the bundled clue data.';
        return;
      }
      dataset.value = available.find(item => item.id === 'musique')?.id || available[0].id;
      dataset.disabled = filter.disabled = false;
      loadScopes();
    } catch {
      status.textContent = 'Notebook data requires the local FastAPI server. Select this tab to retry.';
    } finally { loading = false; }
  });
  dataset.addEventListener('change', () => { filter.value = ''; loadScopes(); });
  filter.addEventListener('input', loadScopes);
  scope.addEventListener('change', selectScope);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const query = question.value.trim();
    if (!query || !scope.value) return;
    const request = ++searchRequest;
    submit.disabled = true;
    evidence.replaceChildren();
    status.textContent = 'Searching this scope…';
    try {
      const result = await exFetch('/api/notebooks/search', {
        dataset: dataset.value, scope_id: scope.value, query, top_k: 5
      }, 30000);
      if (request !== searchRequest) return;
      status.textContent = result.documents.length
        ? `${result.documents.length} evidence results · BM25`
        : 'No evidence matched this query.';
      for (const doc of result.documents) {
        const item = document.createElement('li');
        const source = document.createElement('code');
        const passage = document.createElement('p');
        source.textContent = doc.document_id;
        passage.textContent = doc.text;
        item.append(source, passage);
        evidence.append(item);
      }
    } catch {
      if (request === searchRequest) status.textContent = 'Search failed. Check that the dataset is available and try again.';
    } finally {
      if (request === searchRequest) submit.disabled = false;
    }
  });
}

(function mountUI() {
  const hudR = document.querySelector('.hud-r');
  hudR.insertAdjacentHTML('afterbegin', `
    <span class="ex-chip" id="exLive">Recorded</span>
    <button class="mutebtn ex-hbtn" id="exReportBtn" title="Case report: benchmark + session">Report</button>
    <button class="mutebtn ex-hbtn" id="exQRBtn" title="Play on your phone">QR</button>`);

  const tabs = document.getElementById('ptabs');
  tabs.insertAdjacentHTML('beforeend', '<button class="ptab" data-tab="board" role="tab">Board</button>');
  document.getElementById('pane-pipe').insertAdjacentHTML('afterend', '<div class="pane" id="pane-board"><div id="exBoard"></div></div>');
  document.getElementById('pane-trace').insertAdjacentHTML('afterbegin', '<div class="ex-run" id="exRun"></div>');

  document.querySelector('.d-meta').insertAdjacentHTML('beforeend', '<div><span>Best</span><b id="dBest">–</b></div>');

  document.body.insertAdjacentHTML('beforeend', `
    <div class="ex-ov" id="exReport" aria-hidden="true"><div class="ex-rep">
      <div class="ex-rep-h"><div><span class="micro">EXIT404 · case report</span><h2>LLM vs RAG vs Agentic RAG</h2></div><button class="close" data-close>Close</button></div>
      <div class="ex-rep-b"></div></div></div>
    <div class="ex-ov" id="exQR" aria-hidden="true"><div class="ex-qrbox">
      <div class="ex-rep-h"><div><span class="micro">Play on your phone</span><h2>Scan to enter</h2></div><button class="close" data-close>Close</button></div>
      <div class="ex-qr-img"></div><div class="ex-qr-url"></div>
      <p class="ex-qr-warn">This address is <b>localhost</b>, which a phone cannot open. Use the public link (Colab tunnel / deployed URL) or set <code>PUBLIC_URL</code> on the server.</p>
    </div></div>`);

  document.getElementById('exReportBtn').addEventListener('click', openReport);
  document.getElementById('exQRBtn').addEventListener('click', openQR);
  document.querySelectorAll('.ex-ov').forEach(ov => ov.addEventListener('click', e => {
    if (e.target === ov || e.target.hasAttribute('data-close')) ov.classList.remove('on');
  }));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') document.querySelectorAll('.ex-ov.on').forEach(o => o.classList.remove('on')); }, true);
  document.getElementById('askLog').addEventListener('click', e => {
    const b = e.target.closest('.ex-hitl button[data-d]');
    if (b) { decide(b.closest('.ex-hitl').dataset.act, b.dataset.d); return; }
    if (e.target.id === 'exUseLocalRag') {
      EX.mode = 'local_rag';
      paintLiveChip();
      const mf = document.getElementById('modeFlag');
      if (mf) mf.textContent = 'Local Multi-Query RAG (explicitly selected)';
      toast('Switched to Local Multi-Query RAG');
    } else if (e.target.id === 'exUseDemo') {
      EX.mode = 'recorded_demo';
      chatMode = 'trace';
      paintMode();
      const mf = document.getElementById('modeFlag');
      if (mf) mf.textContent = 'Recorded demo (explicitly selected)';
      toast('Switched to Recorded Demo mode');
    }
  });
  tabs.addEventListener('click', e => { if (e.target.dataset && e.target.dataset.tab === 'board') renderBoard(); });
  mountNotebookSearch(tabs);

  /* review deep links for the new parts: ?report=1  ?qr=1  (with ?room=0 etc.) */
  const q = new URLSearchParams(location.search);
  window.addEventListener('load', () => setTimeout(() => {
    if (q.get('report')) openReport();
    if (q.get('qr')) openQR();
    if (q.get('tab') === 'board') { const t = document.querySelector('.ptab[data-tab="board"]'); if (t) t.click(); }
    if (q.get('tab') === 'data') document.querySelector('.ptab[data-tab="data"]').click();
    paintBest();
  }, 400));
})();
