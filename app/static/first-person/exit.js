// The way out: the lock clicks, the lights change, the door opens, the player
// walks through, and an end card reports the room, the time and the code.

function click(context, when = 0) {
  const length = 0.05;
  const buffer = context.createBuffer(1, context.sampleRate * length, context.sampleRate);
  const data = buffer.getChannelData(0);
  for (let index = 0; index < data.length; index++) {
    data[index] = (Math.random() * 2 - 1) * Math.pow(1 - index / data.length, 3);
  }
  const source = context.createBufferSource();
  const gain = context.createGain();
  gain.gain.value = 0.34;
  source.buffer = buffer;
  source.connect(gain).connect(context.destination);
  source.start(context.currentTime + when);
  const thud = context.createOscillator();
  const thudGain = context.createGain();
  thud.frequency.value = 92;
  thudGain.gain.setValueAtTime(0.22, context.currentTime + when);
  thudGain.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + when + 0.28);
  thud.connect(thudGain).connect(context.destination);
  thud.start(context.currentTime + when);
  thud.stop(context.currentTime + when + 0.3);
}

function lockSound() {
  try {
    const context = new (window.AudioContext || window.webkitAudioContext)();
    context.resume().then(() => click(context)).catch(() => {});
    setTimeout(() => context.close().catch(() => {}), 1600);
  } catch { /* silence is fine */ }
}

export function formatTime(seconds) {
  const total = Math.max(0, Math.round(seconds));
  return Math.floor(total / 60) + ':' + String(total % 60).padStart(2, '0');
}

function card(room, seconds, code, options) {
  const overlay = document.createElement('div');
  overlay.className = 'end-card';
  overlay.setAttribute('role', 'dialog');
  overlay.setAttribute('aria-modal', 'true');
  overlay.setAttribute('aria-label', 'Room cleared');

  const panel = document.createElement('div');
  panel.className = 'end-panel';

  const eyebrow = document.createElement('div');
  eyebrow.className = 'end-eyebrow';
  eyebrow.textContent = 'Sector ' + room.id + (room.year ? ' · ' + room.year : '') + ' · exit cleared';

  const title = document.createElement('h2');
  title.textContent = room.name;

  const stamp = document.createElement('p');
  stamp.className = 'end-code';
  stamp.textContent = code;

  const stats = document.createElement('dl');
  stats.className = 'end-stats';
  const rows = [
    ['Room', room.id + (room.year ? ' / ' + room.year : '')],
    ['Time', formatTime(seconds)],
    ['Code', code],
  ];
  for (const [label, value] of rows) {
    const dt = document.createElement('dt');
    dt.textContent = label;
    const dd = document.createElement('dd');
    dd.textContent = value;
    stats.append(dt, dd);
  }

  const actions = document.createElement('div');
  actions.className = 'end-actions';
  const next = document.createElement('button');
  next.type = 'button';
  next.className = 'primary';
  next.textContent = options.last ? 'File the case' : 'Next room';
  next.addEventListener('click', () => { overlay.remove(); options.done(); });
  actions.append(next);

  const again = document.createElement('button');
  again.type = 'button';
  again.textContent = 'Stay in the room';
  again.addEventListener('click', () => { overlay.remove(); options.stay(); });
  actions.append(again);

  panel.append(eyebrow, title, stamp, stats, actions);
  overlay.append(panel);
  document.getElementById('view').append(overlay);
  next.focus({ preventScroll: true });
  return overlay;
}

export async function runExit({ world, state, code, seconds, options, tell }) {
  tell('The lock clicks.');
  lockSound();
  await new Promise(resolve => setTimeout(resolve, 520));
  tell('The lights change. The door opens.');
  await world.openExit();
  await world.walkOut(2100);
  return card(state.room, seconds, code, options);
}
