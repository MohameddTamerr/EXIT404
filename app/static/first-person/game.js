import { World } from './world.js?v=18';
import { Input, CONTROLLER_ACTIONS, buttonName } from './input.js';
import { buildDiscoveryControls } from './discovery.js?v=20';
import { buildMechanic } from './puzzles.js?v=1';
import { runExit } from './exit.js?v=1';

const get = id => document.getElementById(id);
const canvas = get('world');
const view = get('view');
const panel = get('panel');
const content = get('panel-content');
const enter = get('enter');
const base = '/api/first-person/session';
const requestedRoom = new URLSearchParams(location.search).get('room');
const storageKey = requestedRoom ? 'exit404.firstPersonRoom.' + requestedRoom : 'exit404.firstPersonSession';
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const histories = new Map();
let world, state, activePanel, previousTarget, focusBeforePanel, toastTimer;
let lastTargetCheck = 0;
let entered = false;
let wasMoving = false;
let busy = false;
let transitioning = false;
let available = false;
let inventoryReturn = null;
let audio;
let audioMuted = true;
let agentMode = 'auto';
let roomStartedAt = 0;

// ---- player identity, run clock and the finishing leaderboard ----
const NAME_KEY = 'exit404.player.name';
const DEVICE_KEY = 'exit404.player.device';
const RUN_KEY = 'exit404.run.start';
const nameInput = get('player-name');
const timerEl = get('room-timer');
let playerName = '';
let clockId = 0;

function readStore(key) {
  try { return localStorage.getItem(key) || ''; } catch { return ''; }
}
function writeStore(key, value) {
  try { localStorage.setItem(key, value); } catch { /* storage is optional */ }
}
function deviceId() {
  // A browser cannot read a MAC address, so the device gets its own id once.
  let id = readStore(DEVICE_KEY);
  if (!id) {
    id = typeof crypto !== 'undefined' && crypto.randomUUID
      ? crypto.randomUUID()
      : 'dev-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
    writeStore(DEVICE_KEY, id);
  }
  return id;
}
function clockText(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  return String(Math.floor(total / 60)).padStart(2, '0') + ':' + String(total % 60).padStart(2, '0');
}
function tickClock() {
  if (timerEl) timerEl.textContent = clockText(roomStartedAt ? performance.now() - roomStartedAt : 0);
}
function startClock() {
  stopClock();
  tickClock();
  clockId = setInterval(tickClock, 500);
}
function stopClock() {
  if (clockId) clearInterval(clockId);
  clockId = 0;
}
function syncNameGate() {
  if (available) enter.disabled = !playerName;
}
function submitRun() {
  const name = (playerName || readStore(NAME_KEY) || '').trim() || 'Anonymous';
  const startedAt = Number(readStore(RUN_KEY) || 0);
  const total = startedAt
    ? Math.round((Date.now() - startedAt) / 1000)
    : Math.round((roomStartedAt ? performance.now() - roomStartedAt : 0) / 1000);
  const rooms = state && state.single_room ? 1 : 8;
  try {
    fetch('/api/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, device_id: deviceId(), total_seconds: total, rooms_cleared: rooms }),
      keepalive: true,
    }).catch(() => {});
  } catch { /* the leaderboard never blocks play */ }
  try { localStorage.removeItem(RUN_KEY); } catch { /* optional */ }
}
if (nameInput) {
  nameInput.value = readStore(NAME_KEY);
  playerName = nameInput.value.trim();
  nameInput.addEventListener('input', () => { playerName = nameInput.value.trim(); syncNameGate(); });
  nameInput.addEventListener('keydown', event => {
    if (event.key === 'Enter' && playerName) { event.preventDefault(); explore(); }
  });
}
const roomCodes = {};
const roomAttempts = {};

function telemetry(event, extra = {}) {
  try {
    const body = JSON.stringify({
      event,
      room: state?.room?.id || '',
      session: state?.session_id || '',
      seconds: roomStartedAt ? Math.round((performance.now() - roomStartedAt) / 1000) : 0,
      ...extra,
    });
    if (navigator.sendBeacon) navigator.sendBeacon('/api/telemetry', new Blob([body], { type: 'application/json' }));
    else fetch('/api/telemetry', { method: 'POST', body, headers: { 'Content-Type': 'application/json' }, keepalive: true }).catch(() => {});
  } catch { /* telemetry never blocks play */ }
}

function node(tag, value = '', className = '') {
  const element = document.createElement(tag);
  element.textContent = value;
  element.className = className;
  return element;
}

function button(label, action, className = '') {
  const element = node('button', label, className);
  element.type = 'button';
  element.addEventListener('click', action);
  return element;
}

function actionBar(...items) {
  const actions = node('div', '', 'actions');
  actions.append(...items);
  return actions;
}

async function request(path = '', data) {
  const response = await fetch(base + path, {
    method: data === undefined ? 'GET' : 'POST',
    ...(data === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }),
    cache: 'no-store',
    signal: AbortSignal.timeout(50000),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const error = new Error(typeof payload.detail === 'string' ? payload.detail : 'The room server is unavailable. Try again.');
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function sessionPath(path = '') {
  return '/' + encodeURIComponent(state.session_id) + path;
}

function tell(message) {
  get('toast').textContent = message;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { get('toast').textContent = ''; }, 4200);
}

function updatePrompts(device = input.device) {
  const pad = ['xbox', 'playstation'].includes(device);
  get('game').dataset.input = device;
  panel.dataset.input = device;
  document.querySelectorAll('[data-prompt]').forEach(key => { key.textContent = input.prompt(key.dataset.prompt); });
  get('interaction').querySelector('kbd').textContent = input.prompt('interact');
  get('move-prompt').textContent = pad ? 'Left stick' : device === 'touch' ? 'Thumb pad' : 'WASD';
  get('look-prompt').textContent = pad ? 'Right stick' : device === 'touch' ? 'Drag' : 'Mouse';
  get('device-status').textContent = { xbox: 'Xbox controller', playstation: 'PlayStation controller', touch: 'Touch controls', keyboard: 'Keyboard & mouse' }[device];
}

const input = new Input({ canvas, touchMove: get('touch-move'), onAction: dispatch, onDevice: updatePrompts });
if (matchMedia('(pointer: coarse)').matches) input.setDevice('touch');

function refreshHud() {
  const { room, opened_ids: opened, solved_objects: solved } = state;
  get('sector').textContent = 'Room ' + room.id + (room.year ? ' / ' + room.year : '');
  get('location').textContent = room.name;
  const view2d = get('view2d');
  view2d.href = '/?room=' + (Number(room.id) - 1) + '&from=first-person';
  view2d.textContent = '2D view';
  get('fallback').href = view2d.href;
  const unlocked = room.objects.some(prop => prop.kind === 'safe' && solved.includes(prop.id)) || solved.length > 0;
  const status = get('door-status');
  status.textContent = unlocked ? 'Exit unlocked' : 'Exit locked';
  status.closest('.room-status').dataset.unlocked = unlocked;
  const evidence = room.objects.filter(prop => prop.kind !== 'safe').length;
  get('evidence-count').textContent = 'Evidence ' + opened.length + ' / ' + evidence;
  get('objective').textContent = room.search_objective || (opened.length >= evidence
    ? 'All clues found. Aim at the marked puzzle device and press ' + input.prompt('interact') + '.'
    : 'Aim at a lit clue and press ' + input.prompt('interact') + ' to inspect it.');
  const progress = document.querySelector('.session-progress');
  progress.replaceChildren();
  for (let index = 1; index <= 8; index++) {
    const step = node('span');
    const current = Number(room.id);
    step.className = state.completed || index < current ? 'done' : index === current ? 'current' : '';
    step.setAttribute('aria-label', 'Room ' + index + (step.className ? ' ' + step.className : ''));
    if (index === current) step.setAttribute('aria-current', 'step');
    progress.append(step);
  }
  world.setProgress(opened, unlocked, room.unmarked_objects);
}

function briefing() {
  const roomLabel = 'Room ' + state.room.id + (state.single_room ? '' : ' of 008');
  get('brief-code').textContent = state.completed && !state.single_room ? 'Investigation complete' : roomLabel;
  get('brief-title').textContent = state.completed ? (state.single_room ? 'Room cleared' : 'Case closed') : state.room.name;
  get('brief-desc').textContent = state.completed
    ? (state.single_room ? 'You unlocked the exit in ' + state.room.name + '.' : 'You cleared all eight rooms and filed your findings.')
    : state.room.search_objective || 'Follow the lit markers. Aim at each clue and press ' + input.prompt('interact') + ' to inspect it. Then use the marked puzzle device to unlock the transit door.';
  enter.firstElementChild.textContent = state.completed ? (state.single_room ? 'Replay room' : 'New investigation') : 'Enter room';
  enter.hidden = false;
  enter.disabled = false;
  syncNameGate();
  if (playerName || !nameInput) enter.focus({ preventScroll: true });
  else nameInput.focus({ preventScroll: true });
}

async function start(renew = false) {
  enter.disabled = true;
  try {
    let saved;
    let legacySession;
    try {
      saved = renew ? null : localStorage.getItem(storageKey);
      if (requestedRoom) legacySession = JSON.parse(localStorage.getItem('exit404.sid'));
    } catch { /* Storage is optional. */ }
    const lastSession = state?.session_id;
    if (requestedRoom) {
      state = await request('', {
        room_id: requestedRoom,
        legacy_session_id: typeof legacySession === 'string' ? legacySession : undefined,
        resume_session_id: saved || undefined,
      });
      if (!state.single_room || state.room.id !== requestedRoom) {
        throw new Error('Restart FastAPI to enable switching to this room.');
      }
    } else {
      state = saved ? await request('/' + encodeURIComponent(saved)).catch(error => {
        if (error.status === 404) return null;
        throw error;
      }) : null;
      if (!state) state = await request('', {});
    }
    if (state.session_id !== lastSession) {
      histories.clear();
      viewedEvidence = null;
    }
    try { localStorage.setItem(storageKey, state.session_id); } catch { /* Storage is optional. */ }
    world.build(state.room);
    refreshHud();
    get('fallback').hidden = true;
    available = true;
    briefing();
    if (state.single_room && !state.completed) explore();
  } catch (error) {
    get('brief-code').textContent = 'Connection interrupted';
    get('brief-desc').textContent = error.message;
    get('fallback').hidden = false;
    enter.firstElementChild.textContent = 'Retry connection';
    enter.disabled = false;
    enter.focus({ preventScroll: true });
    available = false;
  }
}

function explore() {
  if (!available) return void start();
  if (state.completed) return void start(true);
  entered = true;
  get('game').classList.add('playing');
  get('briefing').hidden = true;
  document.querySelector('.room-status').hidden = false;
  document.querySelector('.session-progress').hidden = Boolean(state.single_room);
  get('reticle').hidden = false;
  roomStartedAt = performance.now();
  if (!readStore(RUN_KEY)) writeStore(RUN_KEY, String(Date.now()));
  startClock();
  telemetry('room_start');
  canvas.focus({ preventScroll: true });
  if (!audioMuted) toggleAmbience(true);
  const review = new URLSearchParams(location.search).get('review');
  if (review) setTimeout(() => interact(review), 600);
}

function toggleAmbience(on) {
  audioMuted = !on;
  try {
    if (!audio && on) {
      const context = new AudioContext();
      const gain = context.createGain();
      gain.gain.value = .011;
      gain.connect(context.destination);
      for (const frequency of [53, 81, 107]) {
        const source = context.createOscillator();
        source.type = 'sine';
        source.frequency.value = frequency;
        source.connect(gain);
        source.start();
      }
      audio = context;
    }
    if (audio) (on ? audio.resume() : audio.suspend()).catch(() => {});
  } catch { audioMuted = true; }
}

function setPanel(type, title, context, preferred) {
  input.releasePointer();
  if (!panel.open) focusBeforePanel = document.activeElement;
  activePanel = type;
  panel.dataset.panel = type;
  get('panel-title').textContent = title;
  get('panel-context').textContent = context;
  content.replaceChildren();
  if (!panel.open) panel.showModal();
  panel.scrollTop = 0;
  return () => {
    updatePrompts();
    (preferred ? content.querySelector(preferred) : content.querySelector('button:not(:disabled), input, select, textarea'))?.focus({ preventScroll: true });
  };
}

function closePanel() {
  if (!panel.open) return;
  input.cancelBinding();
  activePanel = null;
  panel.close();
  const previous = focusBeforePanel;
  if (previous && previous !== get('interaction') && previous.isConnected && previous.getClientRects().length) previous.focus({ preventScroll: true });
  else if (entered) canvas.focus({ preventScroll: true });
}

function back() {
  if (activePanel === 'detail-inventory') inventory(inventoryReturn);
  else if (activePanel === 'detail-agent') agent();
  else if (activePanel === 'settings') pause();
  else closePanel();
}

function nav(direction) {
  const items = [...panel.querySelectorAll('button:not(:disabled), a[href], [data-pad-focus]')]
    .filter(item => item.getClientRects().length && !item.closest('[hidden]'));
  if (!items.length) return;
  const current = document.activeElement;
  if (!items.includes(current)) return items[0].focus();
  const rect = current.getBoundingClientRect();
  const x = rect.left + rect.width / 2;
  const y = rect.top + rect.height / 2;
  const horizontal = direction === 'left' || direction === 'right';
  const sign = direction === 'up' || direction === 'left' ? -1 : 1;
  let best = Infinity;
  let next;
  for (const item of items) {
    if (item === current) continue;
    const box = item.getBoundingClientRect();
    const dx = box.left + box.width / 2 - x;
    const dy = box.top + box.height / 2 - y;
    const primary = sign * (horizontal ? dx : dy);
    const offset = Math.abs(horizontal ? dy : dx);
    if (primary <= 4 || (horizontal && offset > Math.max(14, box.height * .52))) continue;
    const cost = primary + offset * (horizontal ? 4 : 2.3);
    if (cost < best) { best = cost; next = item; }
  }
  if (next) next.focus();
  else {
    const index = items.indexOf(current);
    items[(index + sign + items.length) % items.length].focus();
  }
}

function dispatch(action) {
  if (transitioning) return;
  if (panel.open) {
    if (action === 'interact') {
      const focus = document.activeElement;
      if (focus?.matches('button, a')) focus.click();
      else content.querySelector('button:not(:disabled)')?.focus();
    } else if (action === 'back' || action === 'pause') back();
    else if (action === 'evidence' && state) activePanel === 'inventory' ? closePanel() : inventory();
    else if (action === 'agent' && state) activePanel === 'agent' ? closePanel() : agent();
    else if (action === 'hint' && state) activePanel === 'hints' ? closePanel() : hints();
    else if (action === 'previous' || action === 'next') cycleEvidence(action === 'next' ? 1 : -1);
    else if (['up', 'down', 'left', 'right'].includes(action)) nav(action);
    return;
  }
  if (action === 'pause' || action === 'back') return pause();
  if (action === 'interact' && !entered) return enter.disabled ? undefined : explore();
  if (!state) return;
  if (action === 'interact') interact();
  if (action === 'evidence') inventory();
  if (action === 'agent') agent();
  if (action === 'hint') hints();
  if (action === 'previous' || action === 'next') cycleEvidence(action === 'next' ? 1 : -1);
}

async function interact(forceId) {
  if (!entered || busy) return;
  const forced = forceId ? (state.room.objects || []).find(o => o.id === forceId) : null;
  const prop = forced || world.target();
  if (!prop) return;
  const door = prop.kind === 'exit';
  if (door && state.solved_objects.length) return exitSequence();
  busy = true;
  try {
    const result = await request(sessionPath('/act'), {
      room_id: state.room.id, object_id: door ? '' : prop.id, action: door ? 'advance' : 'inspect',
    });
    state = result.state;
    refreshHud();
    if (!result.success) return tell(result.message || 'This object is unavailable.');
    if (door) return tell('The transit door is open.');
    if (result.evidence) {
      telemetry('clue', { object: prop.id, opened: state.opened_ids.length });
      detail(result.evidence);
    }
    if (result.archive_search) archiveSearch(prop.id, result.archive_search);
    if (result.discovery) openDiscovery(prop.id, result.discovery);
    if (result.puzzle) puzzle(result.puzzle);
  } catch (error) {
    tell(error.message);
    if (error.status === 409) {
      try { await transition(await request(sessionPath())); } catch (recoveryError) { tell(recoveryError.message); }
    } else if (error.status === 404) {
      // The free host restarts and drops in-memory sessions: reopen the room instead of
      // leaving the player in a room that no longer answers.
      tell('The room session expired. Reopening the room.');
      await start(true);
    }
  } finally { busy = false; }
}

function archiveSearch(objectId, files) {
  clearTimeout(toastTimer);
  get('toast').textContent = '';
  const ready = setPanel('archive-search', 'Archive box', 'Room ' + state.room.id + ' / Transfer files');
  const roomId = state.room.id;
  const choices = node('div', '', 'stack archive-files');
  const feedback = node('p', '', 'feedback');
  feedback.setAttribute('role', 'status');
  for (const file of files) {
    const choice = button(file.label, async () => {
      if (busy) return;
      busy = true;
      choices.setAttribute('aria-busy', 'true');
      feedback.textContent = 'Checking the file…';
      try {
        const result = await request(sessionPath('/act'), {
          room_id: roomId, object_id: objectId, action: 'search_archive', value: file.id,
        });
        state = result.state;
        refreshHud();
        if (activePanel !== 'archive-search') return;
        if (result.evidence) detail(result.evidence);
        else feedback.textContent = result.message;
      } catch (error) {
        feedback.textContent = error.message;
      } finally {
        busy = false;
        choices.removeAttribute('aria-busy');
      }
    });
    choices.append(choice);
  }
  content.append(node('p', 'The files are sorted by transfer category. Which file matches the cabinet’s tag?', 'prose'),
    choices, feedback, actionBar(button('Review evidence', () => inventory(() => archiveSearch(objectId, files)))));
  ready();
}

function openDiscovery(objectId, definition) {
  const roomId = state.room.id;
  const { field, read } = buildDiscoveryControls(definition, node, button);
  const form = node('form');
  const feedback = node('p', '', 'feedback');
  feedback.setAttribute('role', 'status');
  const submit = button(definition.submit, () => {}, 'primary');
  submit.type = 'submit';
  const show = () => {
    const ready = setPanel('discovery', definition.title, 'Room ' + roomId + ' / Evidence station');
    content.append(node('p', definition.prompt, 'prose'), form);
    ready();
  };
  form.append(field, feedback, actionBar(submit, button('Review evidence', () => inventory(show))));
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (busy) return;
    const value = read();
    if (value === null) {
      feedback.textContent = 'Finish the selection before submitting.';
      return;
    }
    busy = true;
    form.setAttribute('aria-busy', 'true');
    try {
      const result = await request(sessionPath('/act'), {
        room_id: roomId, object_id: objectId, action: 'solve_discovery', value,
      });
      state = result.state;
      refreshHud();
      if (activePanel !== 'discovery') return;
      if (result.evidence) detail(result.evidence);
      else feedback.textContent = result.message;
    } catch (error) {
      feedback.textContent = error.message;
    } finally {
      busy = false;
      form.removeAttribute('aria-busy');
    }
  });
  show();
}

async function transition(snapshot) {
  transitioning = true;
  closePanel();
  get('interaction').hidden = true;
  input.releasePointer();
  const fade = !reducedMotion.matches;
  if (fade) {
    view.classList.add('transitioning');
    await new Promise(resolve => setTimeout(resolve, 219));
  }
  state = snapshot;
  if (state.completed) {
    entered = false;
    get('game').classList.remove('playing');
    get('reticle').hidden = true;
    get('briefing').hidden = false;
    briefing();
  } else {
    world.build(state.room);
    tell('Room ' + state.room.id + ' opened');
    canvas.focus({ preventScroll: true });
  }
  previousTarget = null;
  refreshHud();
  if (fade) await new Promise(resolve => setTimeout(resolve, 251));
  view.classList.remove('transitioning');
  transitioning = false;
}

function inventory(returnToFiles = null) {
  inventoryReturn = typeof returnToFiles === 'function' ? returnToFiles : null;
  const ready = setPanel('inventory', 'Evidence inventory', 'Field records');
  const list = node('div', '', 'stack');
  for (const entry of [...state.discovered].reverse()) {
    const item = button(entry.label, () => loadEvidence(entry, 'inventory'));
    item.append(node('small', entry.room_id));
    list.append(item);
  }
  if (!list.childElementCount) list.append(node('p', 'Inspect objects in the room to add documents here.', 'subtle'));
  content.append(list);
  if (inventoryReturn) content.append(actionBar(button('Back to files', inventoryReturn)));
  ready();
}

let viewedEvidence;
function detail(evidence, from = '') {
  viewedEvidence = evidence;
  const ready = setPanel(from ? 'detail-' + from : 'detail', evidence.title, 'Room ' + evidence.room_id + ' / ' + evidence.id.toUpperCase());
  const record = node('article', evidence.text, 'record prose');
  const previous = button('‹ Previous', () => cycleEvidence(-1));
  const next = button('Next ›', () => cycleEvidence(1));
  previous.prepend(node('kbd', input.prompt('previous')));
  next.append(node('kbd', input.prompt('next')));
  previous.firstChild.dataset.prompt = 'previous';
  next.lastChild.dataset.prompt = 'next';
  previous.disabled = next.disabled = state.discovered.length < 2;
  content.append(record, actionBar(previous, next, button('Inventory', () => inventory(from === 'inventory' ? inventoryReturn : null))));
  ready();
}

async function loadEvidence(entry, from = 'inventory') {
  const origin = activePanel;
  try {
    const evidence = await request(sessionPath('/evidence/' + entry.room_id + '/' + entry.id));
    if (activePanel === origin) detail(evidence, from);
  } catch (error) {
    if (panel.open) content.append(node('p', error.message, 'feedback'));
    else tell(error.message);
  }
}

function cycleEvidence(direction) {
  const list = state.discovered;
  if (!list.length) return entered ? inventory() : undefined;
  const shown = activePanel?.startsWith('detail');
  const index = shown ? list.findIndex(entry => entry.id === viewedEvidence.id && entry.room_id === viewedEvidence.room_id) : direction > 0 ? -1 : 0;
  const from = activePanel === 'detail-agent' ? 'agent' : 'inventory';
  loadEvidence(list[(index + direction + list.length) % list.length], from);
}

function puzzle(definition) {
  const mechanic = definition.mechanic ? buildMechanic(definition, { node, button }) : null;
  if (mechanic) return mechanicPuzzle(definition, mechanic);
  const ready = setPanel('puzzle', definition.title, 'Room ' + state.room.id + ' / Console', '[data-puzzle-focus]');
  const feedback = node('output', '', 'feedback');
  feedback.setAttribute('aria-live', 'polite');
  const instructions = node('p', definition.instructions, 'prose');
  const form = node('form');
  const submit = button('Submit deduction', () => {}, 'primary');
  submit.type = 'submit';
  const action = definition.action;
  const slots = definition.slots || [];
  const options = definition.options || [];
  const length = definition.length;
  let textField;
  let values = [];
  let locked = state.solved_objects.includes(definition.id);
  const field = node('fieldset', '', 'options');
  field.disabled = locked;
  feedback.textContent = locked ? 'The exit is unlocked. Use the transit door to continue.' : '';

  if (action === 'enter_code') {
    field.append(node('legend', 'Enter the access code'));
    textField = node('input');
    textField.type = 'text';
    textField.inputMode = 'numeric';
    textField.autocomplete = 'off';
    textField.maxLength = length;
    textField.setAttribute('aria-label', 'Access code');
    textField.addEventListener('input', () => { textField.value = textField.value.replace(/[^0-9]/g, ''); });
    const keypad = node('div', '', 'numpad');
    for (const digit of '1234567890') {
      const key = button(digit, () => { if (textField.value.length < length) textField.value += digit; });
      if (digit === '1') key.dataset.puzzleFocus = '';
      keypad.append(key);
    }
    keypad.append(button('⌫', () => { textField.value = textField.value.slice(0, -1); }));
    keypad.lastChild.setAttribute('aria-label', 'Delete digit');
    field.append(textField, keypad);
  } else {
    const legend = node('legend');
    const sequence = node('ol', '', 'sequence');
    const choices = node('div', '', 'stack');
    const order = action === 'submit_order';
    const optionButtons = options.map((option, index) => {
      const choice = button(option.label || option.id, () => {
        if (order && values.length < length && !values.includes(option.id)) values.push(option.id);
        if (!order) values = [option.id];
        refreshChoices();
      });
      if (!index) choice.dataset.puzzleFocus = '';
      choice.dataset.option = option.id;
      choices.append(choice);
      return choice;
    });
    function refreshChoices() {
      const slot = slots[values.length];
      legend.textContent = order ? slot?.label || (values.length < length ? 'Choose item ' + (values.length + 1) + ' of ' + length : 'Sequence ready') : 'Choose one record';
      sequence.replaceChildren(...values.map((id, index) => {
        const label = options.find(option => option.id === id)?.label || id;
        return node('li', slots[index] ? slots[index].label + ' → ' + label : label);
      }));
      optionButtons.forEach(choice => {
        choice.setAttribute('aria-pressed', values.includes(choice.dataset.option));
      });
    }
    field.append(legend);
    if (order) field.append(sequence);
    field.append(choices);
    if (order) field.append(actionBar(button('Undo', () => { values.pop(); refreshChoices(); }), button('Clear', () => { values = []; refreshChoices(); })));
    refreshChoices();
  }
  form.append(field, feedback, actionBar(submit));
  submit.disabled = locked;
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const value = textField ? textField.value : values.join(',');
    if ((action === 'enter_code' ? value.length : values.length) !== length) {
      feedback.textContent = 'Complete the deduction before submitting.';
      return;
    }
    submit.disabled = true;
    feedback.textContent = 'Checking deduction…';
    try {
      const result = await request(sessionPath('/act'), { room_id: state.room.id, object_id: definition.id, action, value });
      state = result.state;
      refreshHud();
      locked = result.success;
      field.disabled = locked;
      feedback.textContent = locked ? result.message + ' Use the transit door to continue.' : result.message;
      if (locked && activePanel === 'puzzle') panel.querySelector('.close').focus();
    } catch (error) { feedback.textContent = error.message; }
    finally { submit.disabled = locked; }
  });
  content.append(instructions, form);
  ready();
  if (locked) panel.querySelector('.close').focus();
}

function mechanicPuzzle(definition, mechanic) {
  const roomId = state.room.id;
  const ready = setPanel('puzzle', definition.title, 'Room ' + roomId + ' / Console', '[data-puzzle-focus]');
  const feedback = node('output', '', 'feedback');
  feedback.setAttribute('aria-live', 'polite');
  const form = node('form');
  const submit = button('Submit', () => {}, 'primary');
  submit.type = 'submit';
  let locked = state.solved_objects.includes(definition.id);
  feedback.textContent = locked ? 'The exit is unlocked. Use the transit door to continue.' : '';
  const rhythm = definition.rhythm || '';
  let clockTimer = null;
  if (rhythm === 'clock' && definition.clock_seconds) {
    /* a window that runs while the player works: the server holds the deadline,
       the panel shows it, and the submit closes when it runs out */
    const clock = node('div', '', 'clock');
    let left = Math.round(definition.clock_seconds);
    const paint = () => {
      clock.textContent = 'Window: ' + Math.max(0, left) + 's';
      clock.dataset.state = left <= 10 ? 'urgent' : 'open';
    };
    paint();
    clockTimer = setInterval(() => {
      left -= 1;
      paint();
      if (left <= 0) {
        clearInterval(clockTimer);
        clockTimer = null;
        submit.disabled = true;
        feedback.textContent = 'The window closed. Start the console again.';
        const again = button('Start the console again', () => interact());
        form.append(again);
      }
    }, 1000);
    form.append(clock);
  }
  form.append(mechanic.element, feedback, actionBar(submit));
  submit.disabled = locked;
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (locked || busy) return;
    const value = mechanic.read();
    if (value === null) {
      feedback.textContent = 'Finish the console before submitting.';
      return;
    }
    busy = true;
    submit.disabled = true;
    feedback.textContent = 'Checking the console…';
    try {
      const result = await request(sessionPath('/act'), {
        room_id: roomId, object_id: definition.id, action: definition.action, value,
      });
      state = result.state;
      refreshHud();
      if (result.success) {
        locked = true;
        roomCodes[roomId] = value;
        feedback.textContent = result.message || 'The exit is unlocked.';
        closePanel();
        await exitSequence();
      } else {
        roomAttempts[roomId] = (roomAttempts[roomId] || 0) + 1;
        telemetry('attempt', { tries: roomAttempts[roomId] });
        feedback.textContent = result.message;
      }
    } catch (error) {
      feedback.textContent = error.message;
      if (error.status === 404) {
        tell('The room session expired. Reopening the room.');
        closePanel();
        await start(true);
      }
    } finally {
      busy = false;
      submit.disabled = locked;
    }
  });
  content.append(node('p', definition.instructions, 'prose'), form);
  ready();
  if (locked) panel.querySelector('.close').focus();
}

async function exitSequence() {
  if (transitioning) return;
  transitioning = true;
  busy = true;
  closePanel();
  get('interaction').hidden = true;
  input.releasePointer();
  const room = state.room;
  const seconds = roomStartedAt ? (performance.now() - roomStartedAt) / 1000 : 0;
  const code = roomCodes[room.id] || 'the room code';
  const last = Boolean(state.single_room) || room.id === '008';
  telemetry('solve', { code, seconds: Math.round(seconds), tries: roomAttempts[room.id] || 0 });
  try {
    await runExit({
      world, state, code, seconds, tell,
      options: {
        last,
        done: async () => {
          telemetry('exit', { code, seconds: Math.round(seconds) });
          const result = await request(sessionPath('/act'), { room_id: room.id, object_id: '', action: 'advance' }).catch(() => null);
          transitioning = false;
          busy = false;
          if (!result?.state) return;
          state = result.state;
          if (state.completed) {
            stopClock();
            submitRun();
            entered = false;
            get('game').classList.remove('playing');
            get('reticle').hidden = true;
            get('briefing').hidden = false;
            briefing();
            return;
          }
          roomStartedAt = performance.now();
          startClock();
          world.build(state.room);
          refreshHud();
          tell('Room ' + state.room.id + ' opened');
          telemetry('room_start');
          canvas.focus({ preventScroll: true });
        },
        stay: () => {
          transitioning = false;
          busy = false;
          world.build(state.room);
          refreshHud();
          canvas.focus({ preventScroll: true });
        },
      },
    });
  } catch (error) {
    tell(error.message);
    transitioning = false;
    busy = false;
  }
}

function hints() {
  const ready = setPanel('hints', 'Investigation hints', 'Room ' + state.room.id);
  const output = node('p', 'Choose how much guidance to reveal.', 'prose');
  output.setAttribute('role', 'status');
  const levels = ['General direction', 'Evidence guidance', 'Reasoning guidance'];
  const list = node('div', '', 'stack');
  for (let index = 0; index < levels.length; index++) {
    const choice = button((index + 1) + '  ' + levels[index], async () => {
      for (const item of list.children) item.setAttribute('aria-pressed', String(item === choice));
      output.textContent = 'Checking available evidence…';
      try {
        const result = await request(sessionPath('/hint'), { room_id: state.room.id, level: index + 1 });
        if (choice.getAttribute('aria-pressed') === 'true') output.textContent = result.hint;
      } catch (error) { output.textContent = error.message; }
    });
    choice.setAttribute('aria-pressed', 'false');
    list.append(choice);
  }
  content.append(list, output);
  ready();
}

function agent() {
  const room = state.room.id;
  if (!histories.has(room)) histories.set(room, { messages: [], draft: '', pending: false });
  const history = histories.get(room);
  const ready = setPanel('agent', 'AI Agent', 'Room ' + room + ' / Opened evidence', '[data-agent-focus]');
  const log = node('div', '', 'chat-log');
  log.setAttribute('aria-live', 'polite');
  const form = node('form');
  const question = node('textarea');
  question.id = 'agent-question';
  question.maxLength = 400;
  question.value = history.draft;
  question.placeholder = 'Ask about a document or how two clues connect.';
  question.addEventListener('input', () => { history.draft = question.value; });
  const label = node('label', 'Question');
  label.htmlFor = question.id;
  const keyboard = node('div', '', 'keyboard');
  keyboard.hidden = true;
  const keysButton = button('On-screen keyboard', () => {
    keyboard.hidden = !keyboard.hidden;
    keysButton.setAttribute('aria-expanded', String(!keyboard.hidden));
    if (!keyboard.hidden) keyboard.querySelector('button').focus();
  });
  keysButton.setAttribute('aria-expanded', 'false');
  keysButton.dataset.agentFocus = '';
  const modeLabels = { auto: 'Auto', local_rag: 'Offline', live_api: 'Live LLM' };
  const modes = Object.keys(modeLabels);
  const mode = button('Mode / ' + modeLabels[agentMode], () => {
    agentMode = modes[(modes.indexOf(agentMode) + 1) % modes.length];
    mode.textContent = 'Mode / ' + modeLabels[agentMode];
  });
  const send = button('Ask', () => {}, 'primary');
  send.type = 'submit';
  send.disabled = history.pending;
  function appendEntry(entry) {
    const article = node('article');
    article.append(node('strong', entry.question ? 'You' : entry.result?.mode_label || 'AI Agent'));
    article.append(node('p', entry.question || entry.result?.answer || entry.error, 'prose'));
    const trace = entry.result?.player_trace;
    if (trace) {
      const statuses = {
        grounded: 'Evidence sufficient',
        insufficient_evidence: 'More evidence needed',
        retrieval_failed: 'Evidence retrieval failed',
        unsupported_answer: 'Live answer failed grounding',
        spoiler_blocked: 'Puzzle solution withheld',
        provider_failure: 'Live provider unavailable',
      };
      article.append(node('small', [
        statuses[trace.status] || (trace.sufficient ? 'Evidence sufficient' : 'More evidence needed'),
        trace.fallback ? 'Showing grounded fallback' : '',
        trace.retrieved_sources?.length + ' retrieved',
        trace.query_refined ? 'Query expanded' : '',
      ].filter(Boolean).join(' · '), 'info'));
      const citations = node('div', '', 'citations');
      const sourceIds = new Set(trace.contributing_sources || entry.result.cited || []);
      for (const citation of trace.retrieved_sources || []) {
        if (!sourceIds.has(citation.id)) continue;
        const id = citation.id.match(/(\d{3}).*?(e\d+)/i);
        const discovered = id && state.discovered.find(doc => doc.room_id === id[1] && doc.id === id[2].toLowerCase());
        citations.append(discovered
          ? button(citation.label, () => loadEvidence(discovered, 'agent'))
          : node('span', citation.label, 'subtle'));
      }
      article.append(citations);
    }
    log.append(article);
  }
  history.messages.forEach(appendEntry);
  function addKey(key) {
    if (key === '⌫') question.value = question.value.slice(0, -1);
    else question.value = (question.value + (key === 'Space' ? ' ' : key)).slice(0, question.maxLength);
    history.draft = question.value;
  }
  for (const row of ['1234567890', 'qwertyuiop', 'asdfghjkl', 'zxcvbnm,?']) {
    const keys = node('div', '', 'keyboard-row');
    for (const key of row) keys.append(button(key, () => addKey(key)));
    keyboard.append(keys);
  }
  keyboard.append(actionBar(button('Space', () => addKey('Space')), button('⌫', () => addKey('⌫')), button('Hide keyboard', () => {
    keyboard.hidden = true;
    keysButton.setAttribute('aria-expanded', 'false');
    keysButton.focus();
  })));
  const error = node('output', '', 'feedback');
  error.setAttribute('role', 'status');
  form.append(label, question, actionBar(keysButton, mode, send), keyboard, error);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (history.pending) return;
    const query = question.value.trim();
    if (!query) { error.textContent = 'Enter a question about your evidence first.'; return; }
    const asked = { question: query };
    history.messages.push(asked);
    appendEntry(asked);
    history.draft = question.value = '';
    send.disabled = history.pending = true;
    error.textContent = 'Searching your opened evidence…';
    let answer;
    try {
      answer = { result: await request(sessionPath('/ask'), { room_id: room, question: query, mode: agentMode }) };
    } catch (problem) { answer = { error: problem.message }; }
    history.messages.push(answer);
    history.pending = false;
    if (log.isConnected) {
      appendEntry(answer);
      send.disabled = false;
      error.textContent = '';
      form.scrollIntoView({ block: 'nearest' });
    } else if (activePanel === 'agent' && state.room.id === room) agent();
  });
  content.append(node('p', 'Ask about evidence you’ve opened. Use citations to return to the original records.', 'subtle'), log, form);
  ready();
}

function pause() {
  const ready = setPanel('pause', entered ? 'Investigation paused' : 'Controls', 'EXIT404');
  const list = node('div', '', 'stack');
  list.append(
    button(entered ? 'Resume investigation' : 'Back to briefing', closePanel, 'primary'),
    button('Input settings', settings),
    button(audioMuted ? 'Enable ambient audio' : 'Mute ambient audio', () => { toggleAmbience(audioMuted); pause(); }),
  );
  if (state && entered && !state.solved_objects.length) {
    list.append(button('Give up on this room', () => {
      telemetry('giveup');
      closePanel();
      start(true);
    }));
  }
  if (state && Number(state.room.id) <= 3) {
    list.append(button('Switch to 2D view', () => { location.assign(get('view2d').href); }));
    list.append(button('Leaderboard', () => { location.assign('/leaderboard'); }));
  }
  const keys = node('p', 'Keyboard and mouse: WASD to move, click or drag the room to look, and E to interact. Arrow keys also look around. Tab and Enter navigate panels.', 'subtle');
  const gamepad = node('p', 'Controller: left stick to move, right stick to look, D-pad or left stick to navigate panels. Press a button to connect and see your button prompts.', 'subtle');
  content.append(list, keys, gamepad);
  ready();
}

function settings() {
  const ready = setPanel('settings', 'Input settings', 'EXIT404');
  const notice = node('output', '', 'feedback');
  notice.setAttribute('role', 'status');
  const list = node('div', '', 'stack');
  function adjustment(label, key, step, min, max) {
    const row = node('div', '', 'settings-row');
    const value = node('output', input.settings[key].toFixed(2));
    function adjust(direction) {
      input.configure({ [key]: input.settings[key] + direction * step });
      value.textContent = input.settings[key].toFixed(2);
    }
    const less = button('−', () => adjust(-1));
    const more = button('+', () => adjust(1));
    less.setAttribute('aria-label', 'Decrease ' + label);
    more.setAttribute('aria-label', 'Increase ' + label);
    row.append(node('span', label + ' (' + min + '–' + max + ')'), actionBar(less, value, more));
    return row;
  }
  list.append(adjustment('Stick dead zone', 'deadzone', .025, .05, .5));
  list.append(adjustment('Controller sensitivity', 'lookSensitivity', .25, .25, 3));
  list.append(adjustment('Mouse sensitivity', 'mouseSensitivity', .25, .25, 3));
  const invert = button('Invert vertical look / ' + (input.settings.invertY ? 'On' : 'Off'), () => {
    input.configure({ invertY: !input.settings.invertY });
    invert.textContent = 'Invert vertical look / ' + (input.settings.invertY ? 'On' : 'Off');
    invert.setAttribute('aria-pressed', input.settings.invertY);
  });
  invert.setAttribute('aria-pressed', input.settings.invertY);
  list.append(invert);
  const binds = node('div', '', 'stack');
  const bindKeys = Object.entries(CONTROLLER_ACTIONS);
  const refreshBindings = () => {
    bindKeys.forEach(([action, label], index) => {
      binds.children[index].textContent = label + ' / ' + buttonName(input.settings.bindings[action], input.device);
    });
  };
  for (const [action, label] of bindKeys) {
    binds.append(button(label, () => {
      input.captureBinding(action, index => {
        notice.textContent = index == null ? 'Binding canceled.' : 'Binding saved.';
        refreshBindings();
      });
      notice.textContent = 'Press the controller button for ' + label.toLowerCase() + '. Press D-pad Left or Esc to cancel.';
    }));
  }
  refreshBindings();
  content.append(list, node('p', 'Select a binding, then press its new controller button.', 'subtle'), binds, notice,
    button('Restore defaults', () => { input.resetSettings(); settings(); }));
  ready();
}

function drawFrame(now) {
  requestAnimationFrame(drawFrame);
  const seconds = Math.min(.05, (now - (drawFrame.last || now)) / 1000);
  drawFrame.last = now;
  const playing = entered && !panel.open && !transitioning;
  const menu = panel.open || (!entered && !enter.disabled && !enter.hidden);
  const motion = input.read(seconds, playing ? 'world' : menu ? 'menu' : 'blocked');
  if (!playing || panel.open || transitioning) return;
  const moving = Boolean(motion.forward || motion.strafe || motion.yaw || motion.pitch);
  if (moving) {
    wasMoving = true;
    world.move(motion, seconds);
    world.trackFrame(seconds * 1000);
    world.render();
  } else if (wasMoving) {
    world.restoreQuality();
    world.render();
    wasMoving = false;
  }
  if (now - lastTargetCheck < 33) return;
  lastTargetCheck = now;
  const target = world.target();
  if (target === previousTarget) return;
  previousTarget = target;
  const interact = get('interaction');
  interact.hidden = !target;
  get('reticle').classList.toggle('ready', Boolean(target));
  if (target) {
    const label = target.kind === 'exit' && state.solved_objects.length ? 'Use transit door' : target.label;
    interact.querySelector('span').textContent = label;
  }
}

document.addEventListener('pointerdown', event => {
  if (event.pointerType === 'touch') input.setDevice('touch');
});
document.addEventListener('click', event => {
  const control = event.target.closest('[data-action]');
  if (control) dispatch(control.dataset.action);
});
panel.addEventListener('cancel', event => { event.preventDefault(); });
enter.addEventListener('keydown', event => {
  if (event.code === 'KeyE' && !event.repeat && !event.altKey && !event.ctrlKey && !event.metaKey) {
    event.preventDefault();
    explore();
  }
});
enter.addEventListener('click', explore);
window.addEventListener('pagehide', () => {
  if (state && entered && !state.solved_objects.length) telemetry('giveup', { reason: 'left' });
});
updatePrompts();
try {
  world = new World(canvas);
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    if (entered) pause();
    tell('3D rendering paused. Resume when your browser restores the graphics context.');
  });
  canvas.addEventListener('webglcontextrestored', () => world.render());
  requestAnimationFrame(drawFrame);
  start();
} catch {
  get('brief-code').textContent = 'Graphics unavailable';
  get('brief-desc').textContent = 'This browser could not start WebGL 2.';
  enter.hidden = true;
  get('fallback').hidden = false;
}
