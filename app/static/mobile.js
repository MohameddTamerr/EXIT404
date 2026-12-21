/* EXIT404 — phone behaviour: landscape prompt, first-tap fullscreen, installable app.
 *
 * The game is drawn for a wide stage, so on a phone held upright it is asked to be
 * turned. The overlay below blocks play until the phone is in landscape; it never
 * fires on a desktop or a tablet. screen.orientation.lock is deliberately not used:
 * it does not exist on iOS Safari, and the manifest's own orientation hint covers
 * the installed-app case on the platforms that honour it.
 */
(function () {
  'use strict';

  var PHONE = '(max-width: 900px)';
  var PORTRAIT = '(orientation: portrait)';
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

  function isPhone() {
    return window.matchMedia(PHONE).matches && window.matchMedia('(pointer: coarse)').matches;
  }
  function isPortrait() {
    return window.matchMedia(PORTRAIT).matches;
  }

  /* ---------- rotate prompt ---------- */
  var overlay = null;

  function build() {
    overlay = document.createElement('div');
    overlay.className = 'rotate-gate';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-label', 'Turn your phone sideways to play');
    overlay.innerHTML =
      '<div class="rg-in">' +
      '  <div class="rg-phone" aria-hidden="true"><i></i></div>' +
      '  <div class="rg-kicker">EXIT<i>404</i></div>' +
      '  <h2>Turn your phone</h2>' +
      '  <p>This room is drawn for a wide screen. Rotate the phone to landscape to keep playing.</p>' +
      '  <button type="button" class="rg-go">Play in landscape</button>' +
      '</div>';
    document.body.appendChild(overlay);
    var go = overlay.querySelector('.rg-go');
    if (go) go.addEventListener('click', function () { fullscreen(); sync(); });
  }

  function sync() {
    if (!overlay) return;
    var show = isPhone() && isPortrait();
    overlay.classList.toggle('on', show);
    overlay.setAttribute('aria-hidden', show ? 'false' : 'true');
    document.documentElement.classList.toggle('rg-blocked', show);
    if (!show) return;
    /* an open agent sheet or card would sit under the gate; close it so the
       player comes back to a clean room when the phone is turned */
    var panel = document.getElementById('panel');
    if (panel) { panel.classList.remove('on'); panel.setAttribute('aria-hidden', 'true'); }
    var modal = document.getElementById('modal');
    if (modal) modal.classList.remove('on');
    var scrim = document.getElementById('scrim');
    if (scrim) scrim.classList.remove('on');
  }

  /* ---------- fullscreen on the first tap ---------- */
  function fullscreen() {
    var el = document.documentElement;
    var req = el.requestFullscreen || el.webkitRequestFullscreen;
    if (!req || document.fullscreenElement || document.webkitFullscreenElement) return;
    try {
      var out = req.call(el);
      if (out && typeof out.catch === 'function') out.catch(function () { /* iOS and refusals: stay as is */ });
    } catch (e) { /* not available: the game still runs in the browser tab */ }
  }

  var asked = false;
  function firstTap() {
    if (asked) return;
    asked = true;
    if (isPhone()) fullscreen();
    window.removeEventListener('pointerdown', firstTap, true);
    window.removeEventListener('keydown', firstTap, true);
  }

  function init() {
    if (!document.body) { document.addEventListener('DOMContentLoaded', init); return; }
    build();
    sync();
    window.addEventListener('resize', sync);
    window.addEventListener('orientationchange', function () { setTimeout(sync, 120); });
    if (window.matchMedia) {
      var mq = window.matchMedia('(orientation: portrait)');
      if (mq.addEventListener) mq.addEventListener('change', sync);
      else if (mq.addListener) mq.addListener(sync);
    }
    window.addEventListener('pointerdown', firstTap, true);
    window.addEventListener('keydown', firstTap, true);
    if (reduced.matches) document.documentElement.classList.add('rg-still');
  }

  init();
})();
