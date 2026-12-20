export const CONTROLLER_ACTIONS = {
  interact: 'Interact', back: 'Back', evidence: 'Evidence', agent: 'AI Agent',
  previous: 'Previous evidence', next: 'Next evidence', pause: 'Pause', hint: 'Hints',
};

export const DEFAULT_BINDINGS = {
  interact: 0, back: 1, evidence: 2, agent: 3, previous: 4, next: 5, pause: 9, hint: 8,
};

const KEY_ACTIONS = {
  KeyE: 'interact', KeyB: 'back', KeyI: 'evidence', KeyY: 'agent',
  KeyQ: 'previous', KeyR: 'next', Escape: 'pause', KeyH: 'hint',
};
const KEY_PROMPTS = Object.fromEntries(
  Object.entries(KEY_ACTIONS).map(([key, action]) => [action, key === 'Escape' ? 'Esc' : key.at(-1)]),
);
const CONTROLLER_BUTTONS = {
  xbox: ['A', 'B', 'X', 'Y', 'LB', 'RB', 'LT', 'RT', 'View', 'Start', 'LS', 'RS'],
  playstation: ['✕', '○', '□', '△', 'L1', 'R1', 'L2', 'R2', 'Share', 'Options', 'L3', 'R3'],
};
const STORAGE_KEY = 'exit404.firstPersonInput';
const DEFAULT_SETTINGS = { deadzone: 0.18, lookSensitivity: 1, mouseSensitivity: 1, invertY: false };
const MOVEMENT_KEYS = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];

export function buttonName(index, device = 'xbox') {
  return (CONTROLLER_BUTTONS[device] ?? CONTROLLER_BUTTONS.xbox)[index] ?? `Button ${index + 1}`;
}

function limit(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function numberSetting(value, fallback, min, max) {
  return typeof value === 'number' && Number.isFinite(value) ? limit(value, min, max) : fallback;
}

function applyBindings(current, patch) {
  const bindings = { ...current };
  for (const [action, index] of Object.entries(patch ?? {})) {
    if (!Object.hasOwn(bindings, action) || !Number.isInteger(index) || index < 0 || index > 11 || index === bindings[action]) continue;
    const other = Object.keys(bindings).find(key => bindings[key] === index);
    if (other) bindings[other] = bindings[action];
    bindings[action] = index;
  }
  return bindings;
}

function settingsFrom(value = {}) {
  return {
    deadzone: numberSetting(value.deadzone, DEFAULT_SETTINGS.deadzone, 0.05, 0.5),
    lookSensitivity: numberSetting(value.lookSensitivity, DEFAULT_SETTINGS.lookSensitivity, 0.25, 3),
    mouseSensitivity: numberSetting(value.mouseSensitivity, DEFAULT_SETTINGS.mouseSensitivity, 0.25, 3),
    invertY: value.invertY === true,
    bindings: applyBindings(DEFAULT_BINDINGS, value.bindings),
  };
}

function radial(x, y, deadzone) {
  const radius = Math.hypot(x, y);
  if (radius <= deadzone) return [0, 0];
  const scale = (Math.min(radius, 1) - deadzone) / ((1 - deadzone) * radius);
  return [x * scale, y * scale];
}

function isPlayStation(pad) {
  return /dualshock|dualsense|playstation|sony|054c|^wireless controller/i.test(pad.id);
}

function connectedPads() {
  try {
    return Array.from(navigator.getGamepads?.() ?? []).filter(pad => pad?.connected && pad.mapping === 'standard');
  } catch {
    return [];
  }
}

function pointerCapture(target, pointerId) {
  try { target.setPointerCapture(pointerId); } catch { /* The pointer may already be released. */ }
}

export class Input {
  constructor({ canvas, touchMove, onAction = () => {}, onDevice = () => {} }) {
    this.canvas = canvas;
    this.touchMove = touchMove;
    this.onAction = onAction;
    this.onDevice = onDevice;
    this.device = 'keyboard';
    this.context = 'blocked';
    this.keys = new Set();
    this.actions = new Set();
    this.mouse = { x: 0, y: 0 };
    this.touch = { x: 0, y: 0 };
    this.padButtons = [];
    this.controllerIndex = null;
    this.repeat = { direction: '', due: 0 };
    this.pointerWasLocked = false;
    this.releasingPointer = false;
    this.abort = new AbortController();
    try {
      this.settings = settingsFrom(JSON.parse(localStorage.getItem(STORAGE_KEY)) ?? {});
    } catch {
      this.settings = settingsFrom();
    }
    this.listen();
  }

  listen() {
    const options = { signal: this.abort.signal };
    window.addEventListener('keydown', event => this.keyDown(event), options);
    window.addEventListener('keyup', event => this.keys.delete(event.code), options);
    window.addEventListener('blur', () => this.clearMotion(), options);
    window.addEventListener('gamepaddisconnected', event => {
      if (this.controllerIndex !== event.gamepad.index) return;
      this.controllerIndex = null;
      this.padButtons = [];
      this.repeat.direction = '';
      if (this.device === 'xbox' || this.device === 'playstation') this.setDevice('keyboard');
      this.cancelBinding();
    }, options);
    document.addEventListener('pointerlockchange', () => {
      const locked = document.pointerLockElement === this.canvas;
      if (this.pointerWasLocked && !locked && !this.releasingPointer && this.context === 'world') this.actions.add('pause');
      this.pointerWasLocked = locked;
      this.releasingPointer = false;
    }, options);
    document.addEventListener('mousemove', event => {
      if (this.context !== 'world' || document.pointerLockElement !== this.canvas) return;
      this.setDevice('keyboard');
      this.mouse.x += event.movementX;
      this.mouse.y += event.movementY;
    }, options);
    this.canvas.addEventListener('pointerdown', event => this.beginLook(event), options);
    this.canvas.addEventListener('pointermove', event => this.dragLook(event), options);
    this.canvas.addEventListener('pointerup', event => this.endLook(event), options);
    for (const name of ['pointercancel', 'lostpointercapture']) {
      this.canvas.addEventListener(name, event => {
        if (this.drag?.id === event.pointerId) this.drag = null;
      }, options);
    }
    if (this.touchMove) {
      this.touchMove.addEventListener('pointerdown', event => this.beginTouchMove(event), options);
      this.touchMove.addEventListener('pointermove', event => this.updateTouchMove(event), options);
      for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
        this.touchMove.addEventListener(name, event => {
          if (event.pointerId === this.touch.id) this.resetTouch();
        }, options);
      }
    }
  }

  setDevice(device) {
    if (device === this.device) return;
    this.device = device;
    this.onDevice(device);
  }

  prompt(action) {
    if (this.device === 'xbox' || this.device === 'playstation') {
      return buttonName(this.settings.bindings[action], this.device);
    }
    return this.device === 'touch' ? 'Tap' : KEY_PROMPTS[action] ?? '';
  }

  configure(patch) {
    this.settings = settingsFrom({ ...this.settings, ...patch,
      bindings: applyBindings(this.settings.bindings, patch.bindings),
    });
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(this.settings)); } catch { /* Private browsing. */ }
    this.onDevice(this.device);
    return this.settings;
  }

  resetSettings() {
    return this.configure({ ...DEFAULT_SETTINGS, bindings: DEFAULT_BINDINGS });
  }

  captureBinding(action, callback) {
    if (!Object.hasOwn(CONTROLLER_ACTIONS, action)) return false;
    this.cancelBinding();
    this.binding = { action, callback };
    return true;
  }

  cancelBinding() {
    if (!this.binding) return;
    const { callback } = this.binding;
    this.binding = null;
    callback(null);
  }

  releasePointer() {
    if (document.pointerLockElement !== this.canvas) return;
    this.releasingPointer = true;
    document.exitPointerLock();
  }

  clearMotion() {
    this.keys.clear();
    this.mouse.x = 0;
    this.mouse.y = 0;
    this.drag = null;
    this.resetTouch();
  }

  keyDown(event) {
    if (event.ctrlKey || event.altKey || event.metaKey || event.isComposing || this.context === 'blocked') return;
    if (event.code === 'Escape' && this.binding) {
      event.preventDefault();
      this.cancelBinding();
      return;
    }
    const editable = event.target instanceof Element && event.target.closest('textarea, input, select, [contenteditable="true"]');
    if (editable && event.code !== 'Escape') return;
    const action = KEY_ACTIONS[event.code];
    if (this.context !== 'world') {
      if (event.code === 'Tab' || event.code === 'Enter' || event.code === 'Space') this.setDevice('keyboard');
      if (!['back', 'pause', 'previous', 'next'].includes(action)) return;
      event.preventDefault();
      this.setDevice('keyboard');
      if (!event.repeat) this.actions.add(action === 'pause' ? 'back' : action);
      return;
    }
    if (action || MOVEMENT_KEYS.includes(event.code)) {
      event.preventDefault();
      this.setDevice('keyboard');
    }
    if (action && !event.repeat) this.actions.add(action);
    if (MOVEMENT_KEYS.includes(event.code)) this.keys.add(event.code);
  }

  beginLook(event) {
    if (this.context !== 'world' || event.button !== 0 || this.drag || document.pointerLockElement === this.canvas) return;
    this.setDevice(event.pointerType === 'touch' ? 'touch' : 'keyboard');
    this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY, distance: 0 };
    pointerCapture(this.canvas, event.pointerId);
  }

  dragLook(event) {
    if (this.context !== 'world' || this.drag?.id !== event.pointerId) return;
    const dx = event.clientX - this.drag.x;
    const dy = event.clientY - this.drag.y;
    this.drag.x = event.clientX;
    this.drag.y = event.clientY;
    this.drag.distance += Math.hypot(dx, dy);
    this.mouse.x += dx;
    this.mouse.y += dy;
  }

  endLook(event) {
    if (this.drag?.id !== event.pointerId) return;
    const click = this.drag.distance < 4;
    this.drag = null;
    if (this.context !== 'world' || !click || event.pointerType !== 'mouse') return;
    try {
      this.canvas.requestPointerLock?.()?.catch(() => { /* Drag look remains available. */ });
    } catch { /* Drag look remains available. */ }
  }

  beginTouchMove(event) {
    if (this.context !== 'world' || this.touch.id != null || event.button !== 0) return;
    this.setDevice(event.pointerType === 'touch' ? 'touch' : 'keyboard');
    const bounds = this.touchMove.getBoundingClientRect();
    this.touch = { id: event.pointerId, x: 0, y: 0, centerX: bounds.x + bounds.width / 2,
      centerY: bounds.y + bounds.height / 2, radius: Math.max(12, Math.min(bounds.width, bounds.height) * 0.42),
    };
    pointerCapture(this.touchMove, event.pointerId);
    this.touchMove.dataset.active = 'true';
    this.updateTouchMove(event);
  }

  updateTouchMove(event) {
    if (this.context !== 'world' || event.pointerId !== this.touch.id) return;
    const rawX = (event.clientX - this.touch.centerX) / this.touch.radius;
    const rawY = (event.clientY - this.touch.centerY) / this.touch.radius;
    const [x, y] = radial(rawX, rawY, 0.08);
    Object.assign(this.touch, { x, y });
    this.touchMove.style.setProperty('--move-x', `${x * this.touch.radius}px`);
    this.touchMove.style.setProperty('--move-y', `${y * this.touch.radius}px`);
  }

  resetTouch() {
    if (this.touch.id == null) return;
    this.touch = { x: 0, y: 0 };
    delete this.touchMove.dataset.active;
    this.touchMove.style.removeProperty('--move-x');
    this.touchMove.style.removeProperty('--move-y');
  }

  readPad() {
    const pads = connectedPads();
    const pad = pads.find(candidate => candidate.index === this.controllerIndex) ??
      pads.find(candidate => candidate.buttons.some(button => button.pressed) ||
        candidate.axes.some(axis => Math.abs(axis) > this.settings.deadzone)) ?? pads[0];
    if (!pad) {
      this.controllerIndex = null;
      this.padButtons = [];
      this.repeat.direction = '';
      return null;
    }
    if (this.controllerIndex !== pad.index) this.padButtons = [];
    this.controllerIndex = pad.index;
    const buttons = pad.buttons.map(button => button.pressed);
    const pressed = buttons.flatMap((down, index) => down && !this.padButtons[index] ? [index] : []);
    this.padButtons = buttons;
    const [strafe, dy] = radial(pad.axes[0] ?? 0, pad.axes[1] ?? 0, this.settings.deadzone);
    const [lookX, lookY] = radial(pad.axes[2] ?? 0, pad.axes[3] ?? 0, this.settings.deadzone);
    if (pressed.length || lookX || lookY || strafe || dy) this.setDevice(isPlayStation(pad) ? 'playstation' : 'xbox');
    return { buttons, pressed, strafe, dy, lookX, lookY };
  }

  handlePad(pad, context) {
    if (!pad || context === 'blocked') return;
    if (!pad.buttons[14]) this.cancelHeld = false;
    if (this.binding) {
      if (pad.pressed.includes(14)) {
        this.cancelHeld = true;
        this.cancelBinding();
        return;
      }
      const index = pad.pressed.find(button => button < 12);
      if (index == null) return;
      const { action, callback } = this.binding;
      this.binding = null;
      this.configure({ bindings: { [action]: index } });
      callback(index);
      return;
    }
    for (const [action, index] of Object.entries(this.settings.bindings)) {
      if (pad.pressed.includes(index)) this.actions.add(action);
    }
    if (context !== 'menu') return;
    const { buttons, dy, strafe } = pad;
    let direction = '';
    if (buttons[12]) direction = 'up';
    else if (buttons[13]) direction = 'down';
    else if (buttons[14] && !this.cancelHeld) direction = 'left';
    else if (buttons[15]) direction = 'right';
    else if (Math.abs(dy) >= Math.abs(strafe) && Math.abs(dy) > 0.36) direction = dy > 0 ? 'down' : 'up';
    else if (Math.abs(strafe) > 0.36) direction = strafe > 0 ? 'right' : 'left';

    const now = performance.now();
    if (direction && (direction !== this.repeat.direction || now >= this.repeat.due)) {
      this.actions.add(direction);
      this.repeat.due = now + (direction === this.repeat.direction ? 105 : 310);
    }
    this.repeat.direction = direction;
  }

  read(dt, context) {
    if (context !== this.context) {
      this.context = context;
      if (context !== 'world') this.clearMotion();
      if (context !== 'menu') this.repeat.direction = '';
    }
    const pad = this.readPad();
    this.handlePad(pad, context);
    const actions = [...this.actions];
    this.actions.clear();
    if (context !== 'blocked') actions.forEach(this.onAction);
    if (context !== 'world') return { forward: 0, strafe: 0, yaw: 0, pitch: 0 };

    const key = code => Number(this.keys.has(code));
    const x = key('KeyD') - key('KeyA') + (pad?.strafe ?? 0) + this.touch.x;
    const y = key('KeyW') - key('KeyS') - (pad?.dy ?? 0) - this.touch.y;
    const magnitude = Math.max(1, Math.hypot(x, y));
    const keyboardYaw = (key('ArrowLeft') - key('ArrowRight')) * dt * 1.55;
    const keyboardPitch = (key('ArrowUp') - key('ArrowDown')) * dt * 1.25;
    const stickRate = dt * 2.1 * this.settings.lookSensitivity;
    const mouseRate = 0.00245 * this.settings.mouseSensitivity;
    const yaw = keyboardYaw - this.mouse.x * mouseRate - (pad?.lookX ?? 0) * stickRate;
    const pitch = keyboardPitch - this.mouse.y * mouseRate - (pad?.lookY ?? 0) * stickRate;
    this.mouse.x = 0;
    this.mouse.y = 0;
    return { forward: y / magnitude, strafe: x / magnitude, yaw, pitch: this.settings.invertY ? -pitch : pitch };
  }

  destroy() {
    this.abort.abort();
    this.releasePointer();
    this.clearMotion();
    this.cancelBinding();
  }
}
