"""Notebook-friendly 2D SVG game view for the EXIT404 mock engine."""
from html import escape
import json


def build_game_html(game_state, on_action="exit404Action"):
    """Build a self-contained SVG scene with clickable object hotspots."""
    room_id = game_state["room_id"]
    if room_id == "archive":
        title = "THE ARCHIVE"
        background = "#182b35"
        objects = [
            ("desk", 190, 315, "DESK", "#b87945"),
            ("brass_key", 340, 394, "KEY", "#e5bf58"),
            ("archive_note", 405, 298, "NOTE", "#e9dfbc"),
            ("archive_door", 725, 260, "SEALED DOOR", "#8a6548"),
        ]
    else:
        title = "THE OBSERVATORY"
        background = "#131c3a"
        objects = [
            ("star_chart", 250, 220, "STAR CHART", "#d8e4ff"),
            ("lens", 420, 390, "LENS", "#65d9eb"),
            ("lens_hint", 470, 280, "INSCRIPTION", "#e8d6a5"),
            ("exit_door", 740, 265, "EXIT", "#d1b05d"),
        ]
    hotspots = []
    for object_id, x, y, label, color in objects:
        hotspots.append(
            f'<g class="hotspot" aria-label="{escape(label)}" '

            f'onkeydown="">'
            f'<circle cx="{x}" cy="{y}" r="32" fill="{color}" opacity=".92" stroke="#fff1c6" stroke-width="3"/>'
            f'<text x="{x}" y="{y+55}" text-anchor="middle" class="label">{escape(label)}</text></g>'
        )
    game_status = escape(game_state["game_status"])
    title = escape(title)
    room_svg = f'''<svg viewBox="0 0 900 520" class="scene" role="img" aria-label="{title} escape room">
    <defs><linearGradient id="wall" x2="0" y2="1"><stop stop-color="{background}"/><stop offset="1" stop-color="#26374a"/></linearGradient>
    <radialGradient id="glow"><stop stop-color="#fff4c4" stop-opacity=".25"/><stop offset="1" stop-color="#fff4c4" stop-opacity="0"/></radialGradient></defs>
    <rect width="900" height="520" rx="24" fill="url(#wall)"/><circle cx="450" cy="230" r="360" fill="url(#glow)"/>
    <path d="M0 430 Q450 360 900 430 L900 520 L0 520Z" fill="#111c29"/>
    <path d="M55 80 H845 V440 H55Z" fill="none" stroke="#aab6b8" stroke-opacity=".28" stroke-width="4"/>
    <text x="450" y="54" text-anchor="middle" class="room-title">{title}</text>
    {''.join(hotspots)}
    <text x="450" y="493" text-anchor="middle" class="caption">Select an object in the controls below, then choose an available action.</text>
    </svg>'''
    return f'''<div class="exit404-game">
<style>
.exit404-game{{font-family:system-ui,sans-serif;background:#0d1522;color:#f2ead5;padding:14px;border-radius:18px;max-width:960px;margin:auto}}
.exit404-game .scene{{width:100%;height:auto;display:block;background:#111c29;border-radius:16px;box-shadow:0 12px 30px #0008}}
.exit404-game .room-title{{font:700 25px system-ui;letter-spacing:5px;fill:#fff1c6}}
.exit404-game .label{{font:700 13px system-ui;letter-spacing:1px;fill:#fff1c6;paint-order:stroke;stroke:#111c29;stroke-width:4px}}
.exit404-game .caption{{font:14px system-ui;fill:#bdc9d1}}
.exit404-game .hotspot{{cursor:pointer;transition:filter .15s,transform .15s;transform-box:fill-box;transform-origin:center}}
.exit404-game .hotspot:hover,.exit404-game .hotspot:focus{{filter:drop-shadow(0 0 12px #ffe497);transform:scale(1.08);outline:none}}
.exit404-game .hud{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.exit404-game .pill{{background:#1d2b3d;padding:8px 12px;border-radius:999px;font-size:14px}}
.exit404-game .hint{{color:#b8c6d8;font-size:14px;margin:8px 2px}}
</style>
{room_svg}
<div class="hud"><span class="pill">Status: {game_status}</span><span class="pill">Inventory: {escape(', '.join(game_state['inventory']) or 'empty')}</span><span class="pill">Clues: {escape(', '.join(game_state['discovered_clues']) or 'none')}</span><span class="pill">Solved: {escape(', '.join(game_state['solved_puzzles']) or 'none')}</span></div>
<div class="hint">2D scene preview. Click an object, then choose an available engine action below.</div>
</div>'''
