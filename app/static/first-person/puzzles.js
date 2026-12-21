// Room-specific puzzle mechanics. One builder per room; each returns the
// controls element and a read() that yields the value to submit, or null.

const BUILDERS = {
  year_drawers: (w, def, node, button) => {
    const element = node('div', '', 'mechanic drawers');
    const stack = node('div', '', 'drawer-stack');
    const readout = node('output', 'Choose the drawer the transfer order points at.', 'feedback');
    readout.setAttribute('aria-live', 'polite');
    const entry = node('input', '', 'code-entry');
    entry.type = 'text';
    entry.inputMode = 'numeric';
    entry.autocomplete = 'off';
    entry.maxLength = def.length;
    entry.setAttribute('aria-label', 'Digits on the card');
    entry.addEventListener('input', () => { entry.value = entry.value.replace(/[^0-9]/g, ''); });
    for (const year of w.years) {
      stack.append(button(String(year), () => {
        if (year === w.year) {
          readout.textContent = 'Drawer ' + year + ': one card, typed ' + w.card + '.';
          entry.value = '';
          entry.focus();
        } else {
          readout.textContent = 'Drawer ' + year + ': transfer files, nothing sealed.';
        }
      }, 'drawer'));
    }
    stack.firstChild.dataset.puzzleFocus = '';
    const keypad = node('div', '', 'numpad');
    for (const digit of '1234567890') keypad.append(button(digit, () => {
      if (entry.value.length < def.length) entry.value += digit;
    }));
    keypad.append(button('⌫', () => { entry.value = entry.value.slice(0, -1); }));
    element.append(node('p', 'Year drawers · ' + w.years[0] + ' to ' + w.years[w.years.length - 1], 'subtle'), stack, readout, entry, keypad);
    return { element, read: () => entry.value.length === def.length ? entry.value : null, focus: stack.firstChild };
  },

  thermostats: (w, def, node, button) => {
    const element = node('div', '', 'mechanic thermostats');
    const values = w.dials.map(() => w.min);
    const outputs = [];
    w.dials.forEach((dial, index) => {
      const row = node('div', '', 'dial-row');
      const value = node('output', String(values[index]), 'dial-value');
      const less = button('−', () => adjust(index, -1), 'dial-key');
      const more = button('+', () => adjust(index, 1), 'dial-key');
      less.setAttribute('aria-label', 'Turn ' + dial.label + ' down');
      more.setAttribute('aria-label', 'Turn ' + dial.label + ' up');
      outputs.push(value);
      row.append(node('span', dial.label + ' · dial ' + dial.id), less, value, more);
      if (!index) less.dataset.puzzleFocus = '';
      element.append(row);
    });
    function adjust(index, step) {
      values[index] = Math.max(w.min, Math.min(w.max, values[index] + step));
      outputs[index].textContent = String(values[index]);
    }
    element.append(node('p', 'Dials read ' + w.min + ' to ' + w.max + (w.unit || '') + ', whole steps.', 'subtle'));
    return { element, read: () => values.join(','), focus: element.querySelector('button') };
  },

  book_cipher: (w, def, node, button) => {
    const element = node('div', '', 'mechanic cipher');
    const rows = [];
    const letters = [];
    w.addresses.forEach((address, index) => {
      const row = node('div', '', 'cipher-row');
      const fields = {};
      for (const key of ['page', 'line', 'word']) {
        const field = node('input');
        field.type = 'number';
        field.min = '1';
        field.className = 'cipher-field';
        field.setAttribute('aria-label', ['Address ' + (index + 1) + ' ' + key][0]);
        field.value = '';
        fields[key] = field;
      }
      const letter = node('output', '·', 'cipher-letter');
      letters.push(letter);
      for (const field of Object.values(fields)) field.addEventListener('input', () => resolve(index));
      if (!index) fields.page.dataset.puzzleFocus = '';
      row.append(node('span', String(index + 1), 'cipher-index'), fields.page, fields.line, fields.word, letter);
      rows.push(fields);
      element.append(row);
    });
    function resolve(index) {
      const { page, line, word } = rows[index];
      const text = w.pages?.[page.value]?.[line.value];
      const token = text ? text.split(/\s+/)[Number(word.value) - 1] : null;
      letters[index].textContent = token ? token[0].toUpperCase() : '·';
      letters[index].dataset.ready = token ? 'true' : 'false';
    }
    element.append(node('p', 'Page · line · word, then the ' + w.rule + '.', 'subtle'));
    return {
      element,
      read: () => letters.every(letter => letter.dataset.ready === 'true')
        ? letters.map(letter => letter.textContent).join(',') : null,
      focus: element.querySelector('input'),
    };
  },

  tape_count: (w, def, node, button) => {
    const element = node('div', '', 'mechanic tape');
    const status = node('output', 'Reel 4, band 2. Ready to play.', 'feedback');
    status.setAttribute('aria-live', 'polite');
    const inputs = w.bursts.map(() => {
      const field = node('input');
      field.type = 'number';
      field.min = '0';
      field.max = '9';
      field.className = 'tape-count';
      field.setAttribute('aria-label', 'Tones in burst');
      return field;
    });
    const counters = node('div', '', 'tape-counts');
    inputs.forEach((field, index) => {
      const cell = node('label', 'Burst ' + (index + 1), 'tape-cell');
      cell.append(field);
      counters.append(cell);
    });
    let context;
    const play = button('▶ Play the reel', async () => {
      play.disabled = true;
      status.textContent = 'Playing. Count the clear tones in each burst.';
      try {
        context = context || new (window.AudioContext || window.webkitAudioContext)();
        await context.resume();
        for (let index = 0; index < w.bursts.length; index++) {
          status.textContent = 'Burst ' + (index + 1) + '…';
          await burst(context, w.bursts[index], w.toneHz);
          if (index < w.bursts.length - 1) {
            await hiss(context, w.gapMs, w.hissHz);
            status.textContent = 'Hiss. Next burst.';
          }
        }
        status.textContent = 'End of band. Enter the three counts.';
      } catch {
        status.textContent = 'This browser could not play the reel. Read the tape log instead.';
      } finally {
        play.disabled = false;
      }
    }, 'primary');
    play.dataset.puzzleFocus = '';
    element.append(status, play, counters);
    return {
      element,
      read: () => inputs.every(field => field.value !== '') ? inputs.map(field => Number(field.value)).join(',') : null,
      focus: play,
    };
  },

  piano_order: (w, def, node, button) => {
    const element = node('div', '', 'mechanic piano');
    const chosen = [];
    const display = node('ol', '', 'sequence');
    const board = node('div', '', 'piano-keys');
    const black = new Set(['cs', 'eb', 'fs', 'ab', 'bb']);
    const labels = {};
    for (const option of def.options) {
      const key = button(option.label, () => press(option), black.has(option.id) ? 'piano-key black' : 'piano-key');
      key.dataset.option = option.id;
      labels[option.id] = option.label;
      board.append(key);
    }
    board.querySelector('button').dataset.puzzleFocus = '';
    function press(option) {
      if (chosen.length >= def.length) return;
      chosen.push(option.id);
      paint();
    }
    function paint() {
      display.replaceChildren(...chosen.map((id, index) => node('li', (def.slots[index]?.label || String(index + 1)) + ' · ' + labels[id])));
      board.querySelectorAll('button').forEach(key => {
        key.setAttribute('aria-pressed', String(chosen.includes(key.dataset.option)));
      });
    }
    paint();
    element.append(node('p', 'Written keys: ' + def.options.map(option => option.label).join(' · '), 'subtle'), board, display,
      node('div', '', 'actions').appendChild(button('Undo', () => { chosen.pop(); paint(); })).parentElement);
    return { element, read: () => chosen.length === def.length ? chosen.join(',') : null, focus: board.querySelector('button') };
  },

  memory_grid: (w, def, node, button) => {
    const element = node('div', '', 'mechanic memory');
    const status = node('output', 'Press to light the shelves. They stay lit for four seconds.', 'feedback');
    status.setAttribute('aria-live', 'polite');
    const grid = node('div', '', 'shelf-grid');
    const cells = [];
    for (let index = 1; index <= w.shelves; index++) {
      const cell = node('div', String(index), 'shelf-cell');
      cell.dataset.shelf = String(index);
      cells.push(cell);
      grid.append(cell);
    }
    let revealed = false;
    const show = button('Light the shelves', () => {
      if (revealed) return;
      revealed = true;
      show.disabled = true;
      status.textContent = 'Watch where the three items sit.';
      paintItems(true);
      setTimeout(() => {
        paintItems(false);
        status.textContent = 'Lights out. Name the shelf each item was on.';
        answers[0]?.focus();
      }, w.showMs);
    }, 'primary');
    show.dataset.puzzleFocus = '';
    function paintItems(on) {
      for (const cell of cells) { cell.textContent = cell.dataset.shelf; cell.classList.remove('held'); }
      if (!on) return;
      for (const item of w.items) {
        const cell = cells[item.shelf - 1];
        cell.textContent = item.label;
        cell.classList.add('held');
      }
    }
    const ask = node('div', '', 'stack');
    const answers = w.ask.map(itemId => {
      const item = w.items.find(entry => entry.id === itemId);
      const field = node('input');
      field.type = 'number';
      field.min = '1';
      field.max = String(w.shelves);
      field.className = 'shelf-answer';
      field.setAttribute('aria-label', 'Shelf the ' + item.label.toLowerCase() + ' was on');
      const row = node('label', item.label, 'memory-row');
      row.append(field);
      ask.append(row);
      return field;
    });
    element.append(status, show, grid, ask);
    return {
      element,
      read: () => answers.every(field => field.value !== '') ? answers.map(field => Number(field.value)).join(',') : null,
      focus: show,
    };
  },

  power_sequence: (w, def, node, button) => {
    const element = node('div', '', 'mechanic breakers');
    const chosen = [];
    const board = node('div', '', 'breaker-board');
    const labels = {};
    const keys = def.options.map(option => {
      labels[option.id] = option.label;
      const key = button(option.label, () => {
        if (chosen.length >= def.length || chosen.includes(option.id)) return;
        chosen.push(option.id);
        paint();
      }, 'breaker');
      key.dataset.option = option.id;
      board.append(key);
      return key;
    });
    keys[0].dataset.puzzleFocus = '';
    const display = node('ol', '', 'sequence');
    const feedback = node('output', 'Close the breakers in the order that restores power.', 'feedback');
    feedback.setAttribute('aria-live', 'polite');
    function paint() {
      display.replaceChildren(...chosen.map((id, index) => node('li', (def.slots[index]?.label || String(index + 1)) + ' · ' + labels[id])));
      keys.forEach(key => key.setAttribute('aria-pressed', String(chosen.includes(key.dataset.option))));
    }
    paint();
    element.append(feedback, board, display,
      node('div', '', 'actions').appendChild(button('Undo', () => { chosen.pop(); paint(); })).parentElement);
    return { element, read: () => chosen.length === def.length ? chosen.join(',') : null, focus: keys[0] };
  },

  deduction_board: (w, def, node, button) => {
    const element = node('div', '', 'mechanic deduction');
    let picked = null;
    const cards = w.statements.map(statement => {
      const card = button('', () => { picked = statement.id; paint(); }, 'suspect-card');
      card.append(node('strong', statement.name + ' · file ' + statement.file));
      card.append(node('span', '“' + statement.text + '”', 'prose'));
      card.dataset.suspect = statement.id;
      card.dataset.puzzleFocus = '';
      element.append(card);
      return card;
    });
    const feedback = node('output', 'One statement is false. Name the liar.', 'feedback');
    feedback.setAttribute('aria-live', 'polite');
    function paint() {
      cards.forEach(card => {
        const active = card.dataset.suspect === picked;
        card.setAttribute('aria-pressed', String(active));
        card.classList.toggle('named', active);
      });
      const pickedName = w.statements.find(statement => statement.id === picked);
      feedback.textContent = pickedName ? 'Naming ' + pickedName.name + ', file ' + pickedName.file + '.' : 'One statement is false. Name the liar.';
    }
    element.append(feedback);
    return { element, read: () => picked, focus: cards[0] };
  },
};

BUILDERS.breaker_match = (w, def, node, button) => {
  const element = node('div', '', 'mechanic breakers match');
  const lines = w.lines || [];
  const breakers = w.breakers || [];
  const picks = lines.map(() => '');
  const feedback = node('output', 'Match every line to the breaker that drives it, then energise.', 'feedback');
  feedback.setAttribute('aria-live', 'polite');
  lines.forEach((line, index) => {
    const row = node('label', '', 'match-row');
    row.append(node('span', line.label, 'match-line'));
    const select = document.createElement('select');
    select.className = 'match-select';
    select.setAttribute('aria-label', 'Breaker for ' + line.label);
    const blank = document.createElement('option');
    blank.value = '';
    blank.textContent = 'Choose a breaker';
    select.append(blank);
    for (const breaker of breakers) {
      const option = document.createElement('option');
      option.value = breaker.id;
      option.textContent = breaker.label;
      select.append(option);
    }
    select.addEventListener('change', () => { picks[index] = select.value; paint(); });
    row.append(select);
    if (!index) select.dataset.puzzleFocus = '';
    element.append(row);
  });
  function paint() {
    const chosen = picks.filter(Boolean);
    const ready = chosen.length === lines.length && new Set(chosen).size === chosen.length;
    feedback.textContent = ready ? 'Every line matched. Energise when ready.'
      : chosen.length === lines.length ? 'Each breaker drives one line only.' : 'Match every line to a breaker.';
    element.dataset.ready = String(ready);
  }
  paint();
  return {
    element,
    read: () => (picks.every(Boolean) && new Set(picks).size === picks.length) ? picks.join(',') : null,
    focus: element.querySelector('select'),
  };
};

function tone(context, frequency, at, seconds, gainPeak) {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.type = 'sine';
  oscillator.frequency.value = frequency;
  gain.gain.setValueAtTime(0.0001, at);
  gain.gain.exponentialRampToValueAtTime(gainPeak, at + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
  oscillator.connect(gain).connect(context.destination);
  oscillator.start(at);
  oscillator.stop(at + seconds + 0.02);
}

function burst(context, count, frequency) {
  const length = 0.22;
  const gap = 0.14;
  const total = count * (length + gap) * 1000;
  const start = context.currentTime + 0.08;
  for (let index = 0; index < count; index++) tone(context, frequency, start + index * (length + gap), length, 0.16);
  return new Promise(resolve => setTimeout(resolve, total));
}

function hiss(context, ms, frequency) {
  const start = context.currentTime + 0.05;
  tone(context, frequency, start, ms / 1000, 0.035);
  return new Promise(resolve => setTimeout(resolve, ms));
}

export function buildMechanic(definition, ui) {
  const builder = BUILDERS[definition.mechanic];
  if (!builder) return null;
  return builder(definition.widget || {}, definition, ui.node, ui.button);
}

if (typeof window !== 'undefined') window.EXIT404Puzzles = { buildMechanic };
