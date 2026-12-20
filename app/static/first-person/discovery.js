export function buildDiscoveryControls(definition, node, button) {
  const field = node('div', '', 'discovery-controls discovery-' + definition.mode);
  const { mode } = definition;
  let read;

  if (mode === 'dials') {
    const positions = definition.controls.map(control => control.start);
    definition.controls.forEach((control, index) => {
      const group = node('fieldset', '', 'dial-control');
      const current = node('output', control.values[positions[index]]);
      current.setAttribute('aria-live', 'polite');
      const adjust = delta => {
        positions[index] = (positions[index] + delta + control.values.length) % control.values.length;
        current.textContent = control.values[positions[index]];
      };
      const down = button('−', () => adjust(-1));
      const up = button('+', () => adjust(1));
      down.setAttribute('aria-label', 'Lower ' + control.label);
      up.setAttribute('aria-label', 'Raise ' + control.label);
      const dial = node('div', '', 'dial-buttons');
      dial.append(down, current, up);
      group.append(node('legend', control.label), dial);
      field.append(group);
    });
    read = () => positions.join(',');
  } else if (mode === 'rotate') {
    const directions = ['Up', 'Right', 'Down', 'Left'];
    let orientation = 0;
    const stamp = node('div', '↑', 'turning-stamp');
    stamp.setAttribute('aria-hidden', 'true');
    const current = node('output', 'Arrow points up');
    current.setAttribute('aria-live', 'polite');
    const turn = step => {
      orientation = (orientation + step + directions.length) % directions.length;
      stamp.style.rotate = orientation * 90 + 'deg';
      current.textContent = 'Arrow points ' + directions[orientation].toLowerCase();
    };
    const turns = node('div', '', 'actions');
    turns.append(button('Turn left', () => turn(-1)), button('Turn right', () => turn(1)));
    field.append(stamp, current, turns);
    read = () => String(orientation);
  } else if (mode === 'lookup') {
    const label = node('label', 'Work-jacket name');
    const entry = node('input');
    entry.type = 'text';
    entry.maxLength = 40;
    entry.autocomplete = 'off';
    entry.spellcheck = false;
    label.append(entry);
    const keys = node('div', '', 'discovery-keys');
    keys.hidden = true;
    const toggle = button('On-screen keys', () => {
      keys.hidden = !keys.hidden;
      toggle.setAttribute('aria-expanded', String(!keys.hidden));
      if (!keys.hidden) keys.firstElementChild.focus();
    });
    toggle.setAttribute('aria-expanded', 'false');
    for (const letter of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
      keys.append(button(letter, () => { if (entry.value.length < entry.maxLength) entry.value += letter; }));
    }
    keys.append(button('Delete', () => { entry.value = entry.value.slice(0, -1); }));
    field.append(label, toggle, keys);
    read = () => entry.value.trim() || null;
  } else if (mode === 'rub' || mode === 'compare') {
    const selected = new Set();
    const status = node('output', '0 / ' + definition.count + ' selected');
    status.setAttribute('aria-live', 'polite');
    const cards = node('div', '', 'discovery-cards');
    for (const choice of definition.choices) {
      const card = node('article', '', 'discovery-card');
      const mark = button(mode === 'rub' ? choice.label : 'Mark wrapper', () => {
        if (selected.has(choice.id)) selected.delete(choice.id);
        else if (selected.size < definition.count) selected.add(choice.id);
        else {
          status.textContent = 'Clear a selection before adding another.';
          return;
        }
        mark.setAttribute('aria-pressed', String(selected.has(choice.id)));
        status.textContent = selected.size + ' / ' + definition.count + ' selected';
      });
      mark.setAttribute('aria-pressed', 'false');
      if (mode === 'compare') {
        const face = node('p', '', 'stamp-impression');
        const flip = button('Turn over ' + choice.label, () => {
          face.textContent = choice.face;
          flip.hidden = true;
          mark.hidden = false;
          mark.focus();
        });
        mark.hidden = true;
        mark.setAttribute('aria-label', 'Mark ' + choice.label);
        card.append(node('strong', choice.label), flip, face);
      } else {
        const texture = node('span', '', 'rub-texture');
        texture.dataset.face = choice.face;
        texture.setAttribute('aria-hidden', 'true');
        mark.prepend(texture);
        mark.append(node('small', choice.face === 'paired' ? 'Paired ridges' : choice.face === 'single' ? 'Single ridge' : 'Smooth'));
      }
      card.append(mark);
      cards.append(card);
    }
    field.append(cards, status);
    read = () => selected.size === definition.count ? [...selected].join(',') : null;
  } else if (mode === 'trace') {
    const options = new Map(definition.choices.map(item => [item.id, item]));
    const route = [definition.start];
    const trail = node('ol', '', 'discovery-trail');
    const next = node('div', '', 'actions');
    const undo = button('Undo step', () => { route.pop(); render(); undo.focus(); });
    const render = () => {
      trail.replaceChildren(...route.map(id => node('li', options.get(id).label)));
      next.replaceChildren(...options.get(route.at(-1)).next.map(id =>
        button(options.get(id).label, () => { route.push(id); render(); (next.firstElementChild || undo).focus(); })));
      undo.disabled = route.length === 1;
    };
    field.append(trail, next, undo);
    render();
    read = () => route.length === definition.count ? route.join(',') : null;
  } else if (mode === 'pins') {
    const selection = definition.slots.map(() => '');
    definition.slots.forEach((name, index) => {
      const slot = node('fieldset', '', 'pin-slot');
      const options = node('div', '', 'pin-options');
      for (const choice of definition.choices) {
        const pin = button(choice.label, () => {
          selection[index] = choice.id;
          [...options.children].forEach(option => option.setAttribute('aria-pressed', String(option === pin)));
        });
        pin.setAttribute('aria-pressed', 'false');
        options.append(pin);
      }
      slot.append(node('legend', name), options);
      field.append(slot);
    });
    read = () => {
      return selection.every(Boolean) && new Set(selection).size === selection.length ? selection.join(',') : null;
    };
  }

  return { field, read };
}
