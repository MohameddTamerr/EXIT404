/* EXIT404 — phone behaviour: landscape prompt, first-tap fullscreen, installable app.
 *
 * The game is drawn for a wide stage, so on a phone held upright it is asked to be
 * turned. The gate below blocks play until the phone is in landscape; it never
 * fires on a desktop or a tablet. screen.orientation.lock is deliberately not used:
 * it does not exist on iOS Safari, and the manifest's own orientation hint covers
 * the installed-app case on the platforms that honour it.
 *
 * The gate's CSS ships inside this file so every page that loads it gets the same
 * gate, whichever stylesheet that page uses.
 */
(function () {
  'use strict';

  var PHONE = '(max-width: 900px)';
  var PORTRAIT = '(orientation: portrait)';
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

  var GATE_CSS = [
    '.rotate-gate{position:fixed;inset:0;z-index:2147483000;display:none;align-items:center;justify-content:center;',
    '  padding:24px;text-align:center;color:#D6DBC2;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;',
    '  background:radial-gradient(ellipse 90% 60% at 50% 0%, rgba(166,180,119,.08), transparent 70%),',
    '    linear-gradient(180deg,#1B2018,#0C0F0A)}',
    '.rotate-gate.on{display:flex}',
    '.rotate-gate::after{content:"";position:absolute;inset:0;pointer-events:none;',
    '  background:repeating-linear-gradient(180deg, rgba(0,0,0,.18) 0 1px, transparent 1px 3px);opacity:.5}',
    '.rotate-gate .rg-in{position:relative;z-index:1;max-width:320px}',
    '.rotate-gate .rg-phone{width:64px;height:104px;margin:0 auto 22px;border-radius:8px;',
    '  box-shadow:inset 0 0 0 1px rgba(166,180,119,.34);display:grid;place-items:center;',
    '  background:rgba(9,11,8,.6);animation:rgTurn 3.4s ease-in-out infinite}',
    '.rotate-gate .rg-phone i{display:block;width:44px;height:1px;background:#A6B477;',
    '  box-shadow:0 0 10px rgba(166,180,119,.7)}',
    '@keyframes rgTurn{0%,18%{transform:rotate(0)}42%,78%{transform:rotate(90deg)}100%{transform:rotate(0)}}',
    '.rotate-gate .rg-kicker{font-family:inherit;font-size:15px;letter-spacing:.02em;color:#A6B477;margin-bottom:12px}',
    '.rotate-gate .rg-kicker i{font-style:normal;color:#D6DBC2}',
    '.rotate-gate h2{font-size:22px;letter-spacing:.01em;text-transform:uppercase;margin:0 0 10px;',
    '  font-weight:700;line-height:1.2}',
    '.rotate-gate p{font-size:12px;line-height:1.75;color:#8A9377;letter-spacing:.04em;margin:0 0 20px}',
    '.rotate-gate .rg-go{display:inline-flex;align-items:center;justify-content:center;padding:13px 22px;',
    '  width:100%;font-size:10px;letter-spacing:.2em;text-transform:uppercase;background:#A6B477;',
    '  color:#10130D;font-weight:700;border:0;cursor:pointer;font-family:inherit}',
    '.rotate-gate .rg-go:active{background:#B9C68C}',
    'html.rg-blocked,html.rg-blocked body{overflow:hidden;overscroll-behavior:none}',
    'html.rg-still .rotate-gate .rg-phone{animation:none}'
  ].join('\n');

  function isPhone() {
    return window.matchMedia(PHONE).matches && window.matchMedia('(pointer: coarse)').matches;
  }
  function isPortrait() {
    return window.matchMedia(PORTRAIT).matches;
  }

  function style() {
    if (document.getElementById('rotate-gate-style')) return;
    var st = document.createElement('style');
    st.id = 'rotate-gate-style';
    st.textContent = GATE_CSS;
    (document.head || document.documentElement).appendChild(st);
  }

  /* ---------- rotate prompt ---------- */
  var overlay = null;

  function build() {
    if (overlay) return;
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
    /* Portrait is a supported layout now: the corridor and the room both fit a
       phone held upright, so the gate never blocks play. It stays out of the way
       entirely rather than asking the player to turn the phone. */
    var show = false;
    overlay.classList.toggle('on', show);
    overlay.setAttribute('aria-hidden', 'true');
    document.documentElement.classList.remove('rg-blocked');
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
    style();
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
