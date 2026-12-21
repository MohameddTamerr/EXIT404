import * as THREE from '../vendor/three.module.min.js';

const WIDTH = 10.6;
const DEPTH = 13.2;
const HEIGHT = 3.55;
const EYE = 1.66;
const REACH = 2.45;
const PLAYER_RADIUS = 0.29;
const EXIT = { id: 'exit', label: 'Transit door', kind: 'exit' };

const THEMES = {
  archive:    { wall: 0x55604b, floor: 0x4c493d, wood: 0x63513a, metal: 0x313b34, light: 0xffdeaa, fill: 0x9cae89, accent: 0xe6e3a3, sign: 'RECORDS ANNEX', furniture: 'shelves' },
  cold:       { wall: 0x59727a, floor: 0x3f5158, wood: 0x779196, metal: 0x344c53, light: 0xcbecff, fill: 0x8bc4e1, accent: 0xa4dbef, sign: 'COLD STORAGE', furniture: 'crates' },
  crimson:    { wall: 0x603737, floor: 0x52423a, wood: 0x623f2e, metal: 0x51453c, light: 0xffca8d, fill: 0xd19b88, accent: 0xeeae79, sign: 'READING ROOM', furniture: 'library' },
  silent:     { wall: 0x5f6558, floor: 0x454d43, wood: 0x6d6953, metal: 0x424b45, light: 0xe1edc5, fill: 0xb9bd97, accent: 0xd6e69d, sign: 'SILENT ARCHIVE', furniture: 'files' },
  obsidian:   { wall: 0x474449, floor: 0x343439, wood: 0xb4a18a, metal: 0x363439, light: 0xffedc8, fill: 0xa8a3ce, accent: 0xf3debc, sign: 'OBSIDIAN & IVORY', furniture: 'plinths' },
  forgot:     { wall: 0x655944, floor: 0x483e32, wood: 0x745438, metal: 0x45382e, light: 0xffc884, fill: 0xb19a8a, accent: 0xf3cb8f, sign: 'FORGOTTEN ROOM', furniture: 'trunks' },
  industrial: { wall: 0x575e5f, floor: 0x414848, wood: 0x686158, metal: 0x3c4447, light: 0xd7e8f0, fill: 0x97a7aa, accent: 0xf1b86a, sign: 'PLANT OPERATIONS', furniture: 'workshop' },
  casefile:   { wall: 0x57635e, floor: 0x434947, wood: 0x625442, metal: 0x3c4a48, light: 0xf1deb3, fill: 0x95aeb0, accent: 0xe8d49e, sign: 'CASE FILES', furniture: 'board' },
};

// Each evidence station has a clear approach from the central aisle.
const STATIONS = {
  e1: [ 1.55,  2.1], e2: [-2.9,  1.3], e3: [ 2.8, -4.7],
  e4: [-2.9, -1.5], e5: [ 2.9, -1.25], e6: [-2.6, -4.7],
};

function noiseTexture(type) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const data = ctx.createImageData(256, 256);
  let seed = 51437;
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const noise = (seed >>> 26) - 28;
      let shade = 208 + noise;
      if (type === 'wall') shade = 218 + noise * 0.52 - (y % 32 < 2 ? 14 : 0);
      if (type === 'floor') shade += x % 64 < 2 || (y + (x >> 6) * 47) % 128 < 2 ? -66 : 0;
      if (type === 'wood') shade += 18 * Math.sin(y * 0.35 + 2 * Math.sin(x * 0.025));
      const offset = (x + y * 256) * 4;
      data.data.fill(shade, offset, offset + 3);
      data.data[offset + 3] = 255;
    }
  }
  ctx.putImageData(data, 0, 0);
  const map = new THREE.CanvasTexture(canvas);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.repeat.set(type === 'floor' ? 4 : 2, type === 'floor' ? 7 : 2);
  map.anisotropy = 4;
  return map;
}

export class World {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.33;
    this.maxPixelRatio = Math.min(window.devicePixelRatio || 1, 1.4);
    this.qualityScale = 1;
    this.frameSamples = [];
    this.camera = new THREE.PerspectiveCamera(69, 1, 0.045, 30);
    this.camera.rotation.order = 'YXZ';
    this.ray = new THREE.Raycaster();
    this.ray.far = REACH;
    this.center = new THREE.Vector2();
    this.boxGeometry = new THREE.BoxGeometry();
    this.flatGeometry = new THREE.PlaneGeometry();
    this.cylinderGeometry = new THREE.CylinderGeometry(1, 1, 1, 16);
    this.meshTransform = new THREE.Object3D();
    this.maps = Object.fromEntries(['wall', 'floor', 'wood'].map(type => [type, noiseTexture(type)]));
    this.resizeObserver = new ResizeObserver(() => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (!w || !h) return;
      this.maxPixelRatio = Math.min(window.devicePixelRatio || 1, 1.4);
      this.applyPixelRatio();
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.fov = w / h < 0.9 ? (w / h < 0.7 ? 90 : 82) : 69;
      this.camera.updateProjectionMatrix();
      this.render();
    });
    this.resizeObserver.observe(canvas);
  }

  build(room) {
    if (this.scene) {
      for (const object of this.scene.children) {
        if (object.isInstancedMesh) object.dispose();
      }
      for (const mat of this.materials) mat.dispose();
      for (const map of this.signs) map.dispose();
      this.scene.clear();
    }
    const style = THEMES[room.theme] || THEMES.archive;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x151917);
    this.scene.fog = new THREE.FogExp2(0x262b26, 0.032);
    this.materials = [];
    this.signs = [];
    this.hitMesh = [];
    this.solids = [];
    this.batches = new Map();
    this.parts = {};
    this.accents = new Map();

    const material = (color, overrides = {}) => {
      const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.91, ...overrides });
      this.materials.push(mat);
      return mat;
    };
    this.parts.wall = material(style.wall, { map: this.maps.wall });
    this.parts.floor = material(style.floor, { map: this.maps.floor });
    this.parts.wood = material(style.wood, { map: this.maps.wood });
    this.parts.metal = material(style.metal, { metalness: 0.2 });
    this.parts.black = material(0x202521);
    this.parts.paper = material(0xd8c89f);
    this.parts.edge = material(0x818478);
    this.parts.brass = material(0xa0804e, { metalness: 0.3 });
    this.parts.glow = material(style.light, { emissive: style.light, emissiveIntensity: 1.6 });
    this.parts.led = material(0xdb8f53, { emissive: 0x9e4114, emissiveIntensity: 1.7 });
    this.parts.mark = material(style.accent, { emissive: style.accent, emissiveIntensity: 0.62 });
    this.parts.water = material(0x247f96, { transparent: true, opacity: 0.48, roughness: 0.24, metalness: 0.15 });
    this.parts.frost = material(0x9bd5e2, { emissive: 0x356e7c, emissiveIntensity: 0.48, roughness: 0.36 });
    this.parts.hazard = material(0xc68d3a, { emissive: 0x4d2b0a, emissiveIntensity: 0.25 });
    [0x695742, 0x665e47, 0x454e49, 0x704e42, 0x77735e].forEach((color, index) => { this.parts['spines' + index] = material(color); });
    this.parts.rug = material(room.theme === 'crimson' ? 0x6a3e37 : 0x787258, { map: this.maps.wall });

    this.box(0, -.12, 0, WIDTH, .24, DEPTH, 'floor');
    this.box(0, HEIGHT + .09, 0, WIDTH, .18, DEPTH, 'wall');
    for (const side of [-1, 1]) {
      this.box(side * WIDTH / 2, HEIGHT / 2, 0, .21, HEIGHT, DEPTH, 'wall', true);
      this.box(0, HEIGHT / 2, side * DEPTH / 2, WIDTH, HEIGHT, .21, 'wall', true);
      this.box(side * 5.13, .2, 0, .1, .39, DEPTH, 'metal');
      this.box(0, .2, side * 6.45, WIDTH, .39, .1, 'metal');
      this.box(side * 5.15, 2.78, 0, .09, .12, DEPTH, 'edge');
      this.box(0, 2.78, side * 6.45, WIDTH, .12, .09, 'edge');
    }
    for (const z of [-4.1, -.35, 3.5]) {
      this.box(0, 3.48, z, 10.2, .16, .17, 'metal');
      this.box(0, 3.34, z, 1.8, .14, .38, 'black');
      this.box(0, 3.25, z, 1.58, .07, .24, 'glow');
      const light = new THREE.PointLight(style.light, z === -.35 ? 33 : 26, 10.5, 2);
      light.position.set(0, 3.11, z);
      this.scene.add(light);
    }
    this.scene.add(new THREE.HemisphereLight(style.fill, 0x5a5247, 1.65));
    const doorwayLight = new THREE.PointLight(style.fill, 14, 6, 2);
    doorwayLight.position.set(0, 2.45, -5.55);
    this.scene.add(doorwayLight);
    this.doorwayLight = doorwayLight;

    this.floorRoute(style.furniture, style);
    this.door(room, style);
    this.furnish(style.furniture);
    this.themeDetails(style);
    for (const prop of room.objects) this.station(prop, style, room);
    this.flushBatches();

    this.camera.position.set(0, EYE, 4.8);
    const [puzzleX, puzzleZ] = STATIONS.e3;
    this.yaw = ['crates', 'workshop'].includes(style.furniture)
      ? Math.atan2(-puzzleX, this.camera.position.z - puzzleZ)
      : 0;
    this.pitch = -0.035;
    this.camera.rotation.set(this.pitch, this.yaw, 0);
    this.scene.updateMatrixWorld(true);
    this.render();
  }

  box(x, y, z, width, height, depth, kind, solid = false, prop = null, rayBlocker = true) {
    const material = this.parts[kind];
    if (solid && y + height / 2 > .3 && y - height / 2 < 1.9) {
      this.solids.push([x - width / 2, x + width / 2, z - depth / 2, z + depth / 2]);
    }
    if (prop || solid) {
      const mesh = new THREE.Mesh(this.boxGeometry, material);
      mesh.position.set(x, y, z);
      mesh.scale.set(width, height, depth);
      if (prop) mesh.userData.prop = prop;
      if (prop || rayBlocker) this.hitMesh.push(mesh);
      this.scene.add(mesh);
      return mesh;
    }
    const batch = this.batches.get(material) || [];
    batch.push([x, y, z, width, height, depth]);
    this.batches.set(material, batch);
    return null;
  }

  flushBatches() {
    for (const [material, boxes] of this.batches) {
      const mesh = new THREE.InstancedMesh(this.boxGeometry, material, boxes.length);
      boxes.forEach(([x, y, z, w, h, d], index) => {
        this.meshTransform.position.set(x, y, z);
        this.meshTransform.scale.set(w, h, d);
        this.meshTransform.updateMatrix();
        mesh.setMatrixAt(index, this.meshTransform.matrix);
      });
      mesh.instanceMatrix.needsUpdate = true;
      this.scene.add(mesh);
    }
  }

  cylinder(x, y, z, radius, height, kind, prop = null, horizontal = false) {
    const mesh = new THREE.Mesh(this.cylinderGeometry, this.parts[kind]);
    mesh.position.set(x, y, z);
    mesh.scale.set(radius, height, radius);
    if (horizontal) mesh.rotation.x = Math.PI / 2;
    if (prop) {
      mesh.userData.prop = prop;
      this.hitMesh.push(mesh);
    }
    this.scene.add(mesh);
    return mesh;
  }

  sign(lines, x, y, z, width, height, style) {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 160;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#171d19';
    ctx.fillRect(0, 0, 512, 160);
    ctx.lineWidth = 4;
    ctx.strokeStyle = '#81846a';
    ctx.strokeRect(8, 8, 496, 144);
    ctx.fillStyle = '#' + style.accent.toString(16).padStart(6, '0');
    ctx.textAlign = 'center';
    ctx.font = '700 33px monospace';
    ctx.fillText(lines[0], 256, 72, 456);
    ctx.font = '19px monospace';
    ctx.fillText(lines[1], 256, 113, 456);
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    this.signs.push(map);
    const mat = new THREE.MeshBasicMaterial({ map, toneMapped: false });
    this.materials.push(mat);
    const mesh = new THREE.Mesh(this.flatGeometry, mat);
    mesh.position.set(x, y, z);
    mesh.scale.set(width, height, 1);
    this.scene.add(mesh);
  }

  door(room, style) {
    this.box(0, 1.26, -6.39, 2.11, 2.58, .28, 'metal', true);
    this.exitPanel = this.box(0, 1.2, -6.2, 1.65, 2.35, .15, 'black', true, EXIT);
    for (const x of [-.94, .94]) this.box(x, 1.29, -6.03, .12, 2.58, .12, 'edge');
    this.box(0, 2.55, -6.03, 2, .11, .12, 'edge');
    this.box(0, 1.43, -6.107, .62, .43, .05, 'metal');
    this.box(.51, 1.32, -6.085, .14, .26, .08, 'brass');
    this.box(0, 2.38, -6.02, .32, .08, .1, 'led');
    this.sign([style.sign, 'SECTOR ' + room.id + '  /  TRANSIT'], 0, 2.96, -6.376, 2.62, .52, style);
  }

  openExit() {
    const panel = this.exitPanel;
    const light = this.doorwayLight;
    if (!panel) return Promise.resolve();
    const start = performance.now();
    return new Promise(resolve => {
      const step = now => {
        const t = Math.min(1, (now - start) / 1500);
        const ease = t * t * (3 - 2 * t);
        panel.position.x = -1.34 * ease;
        panel.scale.x = 1 - .8 * ease;
        if (light) light.intensity = 14 + 36 * ease;
        this.render();
        if (t < 1) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  walkOut(ms = 2000) {
    const start = performance.now();
    const from = this.camera.position.z;
    const yaw = this.yaw || 0;
    return new Promise(resolve => {
      const step = now => {
        const t = Math.min(1, (now - start) / ms);
        const ease = t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
        this.camera.position.z = from + (-7.7 - from) * ease;
        this.camera.position.x = this.camera.position.x * (1 - ease);
        this.camera.rotation.set(-.035, yaw * (1 - ease), 0);
        this.render();
        if (t < 1) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
  }

  floorRoute(kind, style) {
    if (kind === 'crates') {
      const water = new THREE.Mesh(new THREE.PlaneGeometry(8.85, 10.6), this.parts.water);
      water.rotation.x = -Math.PI / 2;
      water.position.set(0, .025, -.45);
      this.scene.add(water);
      // A raised service catwalk cuts through the leak so the room's route is
      // legible at a glance and guides the player toward the pump console.
      this.box(0, .055, -.25, 1.52, .07, 10.9, 'metal');
      for (const x of [-.74, .74]) {
        this.box(x, .1, -.25, .055, .045, 10.9, 'frost');
        for (let z = -5.1; z < 5; z += .62) this.box(x * .8, .096, z, .9, .018, .035, 'edge');
      }
      for (const x of [-4.42, 4.42]) {
        this.box(x, .07, -.45, .065, .06, 10.6, 'edge');
        this.box(x, .105, -.45, .028, .025, 10.5, 'frost');
      }
      return;
    }
    if (kind === 'workshop') {
      for (const x of [-2.28, -.72]) this.box(x, .026, -.4, .045, .018, 11.7, 'hazard');
      for (const z of [-4.3, -1.8, .7, 3.2]) this.box(-1.5, .034, z, 1.6, .012, .09, 'hazard');
      return;
    }
    if (kind === 'board') {
      this.box(0, .018, -.2, 5.3, .018, 8.2, 'edge');
      return;
    }
    const widths = { shelves: 1.95, library: 3.4, files: 1.4, plinths: 2.7, trunks: 2.25 };
    const width = widths[kind] || 1.95;
    const material = kind === 'plinths' ? 'black' : 'rug';
    this.box(.35, .014, -.45, width, .022, 10.2, material);
    if (kind === 'forgot') {
      this.box(-.62, .027, -2.1, .7, .008, 2.4, 'brass');
      this.box(.88, .027, 1.6, .55, .008, 2.8, 'brass');
    } else {
      for (const x of [.35 - width / 2, .35 + width / 2]) {
        this.box(x, .033, -.45, .038, .006, 10, kind === 'library' ? 'brass' : 'edge');
      }
    }
    if (kind === 'plinths') {
      for (let i = 0; i < 7; i++) this.box(-2.7 + i * .9, .03, -4.8, .11, .025, .11, 'brass');
    }
    if (kind === 'files') {
      for (const z of [-3.6, -.6, 2.4]) this.box(-.35, .027, z, 1.8, .008, .065, 'brass');
    }
    if (kind === 'shelves') {
      for (const x of [-.65, 1.35]) this.box(x, .033, -.45, .035, .006, 10, 'brass');
    }
    if (kind === 'library') {
      this.box(-2.4, .026, -.4, .075, .009, 10.1, 'brass');
    }
  }

  furnish(kind) {
    if (kind === 'shelves') {
      for (const side of [-1, 1]) {
        for (const z of [-3.65, -.35, 2.85]) {
          const x = side * 4.68;
          this.box(x, 1.38, z, .58, 2.55, 2.3, 'metal', true);
          for (const y of [.3, .92, 1.54, 2.16, 2.78]) {
            this.box(x - side * .24, y, z, .63, .065, 2.28, 'wood');
            if (y > 2.5) continue;
            for (let i = 0; i < 10; i++) {
              const height = .22 + ((i * 37) % 16) * .014;
              this.box(x - side * .23, y + height / 2 + .04, z - .9 + i * .19,
                .32, height, .15, 'spines' + i % 5);
            }
          }
        }
      }
      this.box(0, .53, -2.45, 2.2, 1.06, 1.05, 'wood', true);
      this.box(0, 1.08, -2.45, 2.35, .1, 1.18, 'brass');
      return;
    }

    if (kind === 'crates') {
      for (const z of [-3.5, -.2, 3.15]) {
        this.box(-4.55, 1.12, z, .72, 2.1, 2.35, 'metal', true);
        this.box(-4.15, 1.15, z, .08, 1.78, 2.05, 'black');
        this.box(-4.09, 1.17, z, .035, 1.52, 1.72, 'edge');
        for (const y of [.63, .75, .87]) this.box(-4.06, y, z, .045, .035, 1.45, 'frost');
        this.box(-4.035, 1.48, z + .72, .04, .09, .13, 'led');
      }
      this.box(3.8, .55, -2.6, 1.45, 1.1, 1.25, 'wood', true);
      this.box(4.1, .92, -2.6, 1.05, .14, 1.22, 'edge');
      this.box(3.7, .36, 2.3, 1.4, .72, 1.55, 'metal', true);
      this.box(4.0, .47, 2.3, .055, .42, 1.2, 'black');
      for (const z of [1.9, 2.1, 2.3, 2.5, 2.7]) this.box(4.035, .48, z, .03, .035, .13, 'frost');
      return;
    }

    if (kind === 'library') {
      for (const z of [-3.7, -.5, 2.8]) {
        this.box(-4.65, 1.35, z, .58, 2.45, 2.25, 'metal', true);
        for (const y of [.42, 1.12, 1.82, 2.52]) {
          this.box(-4.42, y, z, .62, .07, 2.2, 'wood');
          if (y < 2.4) for (let i = 0; i < 7; i++) {
            this.box(-4.37, y + .23, z - .78 + i * .24, .34, .39, .18, 'spines' + (i + 1) % 5);
          }
        }
      }
      this.box(0, .46, -2.35, 2.85, .92, 1.45, 'wood', true);
      this.box(0, .95, -2.35, 3.05, .075, 1.62, 'brass');
      for (const x of [-1.85, 1.85]) {
        this.box(x, .48, -2.35, .66, .82, .66, 'wood', true);
        this.box(x, .9, -2.35, .72, .055, .72, 'edge');
      }
      return;
    }

    if (kind === 'files') {
      for (const side of [-1, 1]) {
        for (const z of [-3.8, 2.6]) {
          const x = side * 4.55;
          this.box(x, 1.2, z, .72, 2.2, 2.35, 'metal', true);
          for (const y of [.45, .98, 1.51, 2.04]) {
            this.box(x - side * .38, y, z, .08, .42, 2.05, 'edge');
            for (const offset of [-.68, 0, .68]) {
              this.box(x - side * .43, y, z + offset, .04, .16, .22, 'brass');
            }
          }
        }
      }
      this.box(0, .55, -2.55, 2.55, 1.1, 1.15, 'wood', true);
      this.box(0, 1.12, -2.55, 2.72, .1, 1.3, 'edge');
      return;
    }

    if (kind === 'plinths') {
      for (const x of [-4.1, 4.1]) {
        this.box(x, 1.15, -2.75, .9, 2.3, 1.15, 'black', true);
        this.box(x, 2.34, -2.75, 1.08, .12, 1.3, 'edge');
      }
      this.box(0, .55, -1.25, 3.25, 1.1, 1.4, 'wood', true);
      this.box(0, 1.14, -1.25, 3.45, .12, 1.56, 'paper');
      return;
    }

    if (kind === 'trunks') {
      const trunks = [[-4.05, -3.4, 1.3], [4.1, -3.2, 1.05], [-4.15, 2.8, 1.2], [4.2, 2.6, .85]];
      trunks.forEach(([x, z, height], i) => {
        this.box(x, height / 2, z, 1.45, height, 1.35, i % 2 ? 'wood' : 'metal', true);
        this.box(x, height + .07, z, 1.55, .13, 1.45, 'edge');
        this.box(x, height * .57, z + .7, .42, .11, .045, 'brass');
      });
      this.box(0, .42, -2.2, 2.3, .84, 1.5, 'wood', true);
      this.box(0, .88, -2.2, 2.42, .12, 1.62, 'edge');
      return;
    }

    if (kind === 'workshop') {
      this.box(-1.5, .48, -.45, 1.25, .96, 6.2, 'metal', true);
      this.box(-1.5, 1.0, -.45, 1.42, .08, 6.35, 'black');
      for (let z = -3.1; z <= 2.2; z += .66) this.cylinder(-1.5, .9, z, .13, 1.2, 'edge', null, true);
      for (const side of [-1, 1]) {
        this.box(side * 4.25, .91, -.4, .95, 1.82, 7.6, 'metal', true);
        for (const z of [-3, -.4, 2.2]) this.box(side * 3.73, .82, z, .05, .06, 1.95, 'hazard');
      }
      return;
    }

    if (kind === 'board') {
      for (const x of [-4.45, 4.45]) {
        this.box(x, 1.18, -.2, .78, 2.25, 3.7, 'metal', true);
        this.box(x, 2.38, -.2, .94, .12, 3.86, 'wood');
      }
      this.box(0, .48, -2.25, 3.05, .96, 1.3, 'wood', true);
      this.box(0, 1, -2.25, 3.2, .1, 1.45, 'brass');
      return;
    }
  }

  themeDetails(style) {
    const kind = style.furniture;
    if (kind === 'shelves') {
      this.sign(['CATALOGUE 07', 'ORIGINAL RECORDS'], -3.45, 2.68, -6.37, 2.15, .55, style);
      this.box(3.4, 2.16, -6.31, 2.2, 1.32, .13, 'wood');
      this.box(3.4, 2.17, -6.22, 1.92, 1.04, .018, 'black');
      for (let i = 0; i < 7; i++) this.box(2.58 + i * .27, 1.77 + (i % 3) * .2, -6.19, .19, .24, .03, 'paper');
      return;
    }
    if (kind === 'crates') {
      // Exposed refrigeration pipes, a pressure gauge, and a shutoff valve
      // make this a service room rather than another paper-covered archive.
      for (const x of [-4.72, 4.72]) {
        this.cylinder(x, 2.92, 0, .105, 12.2, 'metal');
        this.cylinder(x + (x < 0 ? .16 : -.16), 2.66, 0, .04, 12.2, 'frost');
        for (const z of [-4.1, -1.1, 1.9, 4.2]) this.box(x, 1.75, z, .2, 1.8, .18, 'edge');
      }
      this.cylinder(3.5, 2.38, -5.95, .29, .1, 'brass', null, true);
      this.cylinder(3.5, 2.38, -5.84, .2, .07, 'black', null, true);
      this.cylinder(3.5, 2.38, -5.78, .035, .22, 'frost');
      this.cylinder(3.5, 1.42, -5.84, .34, .1, 'brass', null, true);
      this.cylinder(3.5, 1.42, -5.73, .045, .38, 'metal');
      this.cylinder(3.5, 1.42, -5.73, .045, .38, 'metal', null, true);
      this.box(3.5, 1.4, -5.7, .92, .055, .055, 'metal');
      return;
    }
    if (kind === 'library') {
      this.sign(['READING ROOM', 'LAST ENTRY  /  11:20'], 0, 2.68, -6.37, 2.65, .58, style);
      for (const x of [-2.7, 2.7]) {
        this.box(x, 1.52, -5.95, .1, 2.8, .1, 'brass');
        this.box(x, 2.88, -5.95, .74, .12, .74, 'black');
        this.box(x, 2.8, -5.95, .62, .06, .62, 'glow');
      }
      this.box(-3.45, 2.05, -6.31, 1.7, 1.15, .12, 'wood');
      for (let i = 0; i < 4; i++) this.box(-3.95 + i * .34, 1.86 + i % 2 * .22, -6.22, .25, .28, .025, 'paper');
      return;
    }
    if (kind === 'files') {
      this.sign(['SILENT ARCHIVE', 'FOLIO INDEX  /  1983'], 0, 2.72, -6.37, 3.05, .58, style);
      for (let i = 0; i < 8; i++) {
        const x = -3.45 + i * .98;
        this.box(x, 1.93, -6.32, .83, 1.2, .12, 'metal');
        for (let row = 0; row < 3; row++) {
          this.box(x, 1.56 + row * .34, -6.22, .69, .28, .08, 'edge');
          this.box(x - .2, 1.56 + row * .34, -6.16, .12, .09, .025, 'brass');
        }
      }
      return;
    }
    if (kind === 'plinths') {
      this.sign(['OBSIDIAN / IVORY', 'FOUR-STRIP READER'], 0, 2.72, -6.37, 3.05, .58, style);
      for (let i = 0; i < 4; i++) {
        const x = -1.5 + i;
        this.box(x, 1.58, -6.24, .7, .07, .25, i % 2 ? 'black' : 'paper');
        this.box(x - .28, 1.58, -6.08, .08, .06, .08, 'brass');
        this.box(x + .28, 1.58, -6.08, .08, .06, .08, 'edge');
      }
      return;
    }
    if (kind === 'trunks') {
      this.sign(['DISPATCH LOCKERS', 'CLAIMED / UNCLAIMED'], 0, 2.72, -6.37, 3.1, .58, style);
      for (let i = 0; i < 6; i++) {
        const x = -3.65 + i * 1.46;
        this.box(x, 1.85, -6.31, 1.24, 1.55, .16, 'metal');
        this.box(x, 1.83, -6.2, 1.03, 1.27, .04, 'wood');
        this.box(x, 1.84, -6.15, .48, .12, .035, 'paper');
        this.cylinder(x + .39, 1.48, -6.1, .07, .08, 'brass');
      }
      return;
    }
    if (kind === 'workshop') {
      this.sign(['SORTER TEST BAY', 'Q7  /  REVIEW REQUIRED'], 0, 2.72, -6.37, 3.25, .58, style);
      this.box(3.5, 2.02, -6.3, 2.3, 1.52, .14, 'metal');
      this.box(3.5, 2.06, -6.19, 1.95, 1.12, .025, 'black');
      for (let i = 0; i < 4; i++) {
        const x = 2.9 + i * .4;
        this.box(x, 1.55, -6.13, .25, .12, .05, i === 3 ? 'led' : 'edge');
      }
      for (let i = 0; i < 4; i++) this.box(-3.4 + i * .62, .48, -6.21, .46, .88, .08, i === 3 ? 'hazard' : 'metal');
      return;
    }
    if (kind === 'board') {
      this.box(-2.2, 2.03, -6.31, 4.85, 1.55, .15, 'wood');
      this.box(-2.2, 2.03, -6.21, 4.55, 1.27, .025, 'black');
      for (let i = 0; i < 6; i++) {
        const x = -4.05 + (i % 3) * 1.48;
        const y = 1.72 + Math.floor(i / 3) * .57;
        this.box(x, y, -6.17, .82, .4, .025, i % 2 ? 'paper' : 'edge');
        this.box(x, y + .1, -6.145, .57, .035, .02, 'brass');
      }
      for (const x of [-3.3, -1.8, -.3]) this.box(x, 2.02, -6.14, .018, .66, .015, 'hazard');
      this.sign(['CASE FILE  /  VESPERA', 'DOCKET  ·  WITNESS  ·  CUSTODY'], 2.1, 2.72, -6.37, 3.45, .58, style);
    }
  }

  station(prop, style, room) {
    const coords = STATIONS[prop.id];
    if (!coords) throw new Error('Unplaced evidence station: ' + prop.id);
    const [x, z] = coords;
    const puzzle = prop.kind === 'safe' || prop.kind === 'puzzle' || prop.id === 'e3';
    const elevated = prop.id === 'e1' || puzzle;
    const top = puzzle ? 1.07 : elevated ? 1.34 : .97;
    const cabinets = ['crates', 'workshop', 'trunks'].includes(style.furniture);
    const stand = cabinets || style.furniture === 'plinths';
    if (stand) {
      this.box(x, top / 2, z, .94, top, .7, 'metal', true, null, false);
      this.box(x, top / 2 + .09, z + .36, .62, .055, .065, 'edge');
    } else {
      const support = style.furniture === 'files' ? 'metal' : 'wood';
      this.box(x, top * .57, z, 1.12, top * .87, .52, support, true, null, false);
      for (const dx of [-.43, .43]) this.box(x + dx, .49, z, .075, .98, .5, 'metal');
    }
    this.box(x, top, z, 1.28, .085, .74, style.furniture === 'files' ? 'metal' : 'wood', true, null, false);
    const kind = prop.kind;
    if (puzzle) {
      this.puzzleDevice(room, prop, style, x, top, z);
    } else if (['box', 'crate', 'cabinet', 'trunk', 'drawer'].includes(kind)) {
      this.box(x, top + .24, z - .025, .81, .39, .52, 'metal', false, prop);
      this.box(x, top + .29, z + .25, .35, .14, .033, 'paper');
      this.box(x + .29, top + .18, z + .255, .09, .19, .031, 'brass');
      if (kind === 'drawer') this.box(x, top + .155, z + .266, .24, .035, .06, 'brass');
    } else if (kind === 'book' || kind === 'log') {
      this.box(x, top + .25, z - .055, .62, .41, .185, 'metal', false, prop);
      this.box(x, top + .25, z + .044, .49, .32, .019, 'wood');
      this.box(x - .243, top + .25, z + .061, .055, .37, .043, 'brass');
      this.box(x + .02, top + .303, z + .061, .28, .105, .025, 'paper');
    } else if (kind === 'terminal' || kind === 'computer' || kind === 'monitor') {
      this.box(x, top + .28, z - .10, .65, .45, .29, 'black', false, prop);
      this.box(x, top + .29, z + .056, .54, .31, .026, 'metal');
      for (let i = 0; i < 3; i++) this.box(x - .109 + i * .021, top + .35 - i * .066, z + .074, .24 - i * .026, .015, .01, 'mark');
      this.box(x, top + .08, z + .18, .54, .065, .23, 'edge');
    } else {
      this.box(x, top + .25, z - .07, .63, .38, .17, 'paper', false, prop);
      this.box(x, top + .25, z - .169, .69, .45, .036, 'black');
      for (let i = 0; i < 4; i++) this.box(x - .07 + i % 2 * .052, top + .343 - i * .066, z + .021, .35 - i * .037, .014, .015, 'metal');
      this.box(x, top + .104, z + .04, .65, .07, .44, 'brass');
    }
    if (!puzzle) this.clueArtifact(room, prop, style, x, top, z);
    const marker = this.box(x, top + .55, z, .08, .08, .08, 'mark', false, prop);
    marker.rotation.z = Math.PI / 4;
    this.accents.set(prop.id, marker);
  }

  puzzleDevice(room, prop, style, x, top, z) {
    const face = z + (room.id === '002' ? .41 : .235);
    if (room.id === '001' || room.id === '003') {
      const width = room.id === '001' ? .92 : 1.08;
      this.box(x, top + .34, z - .06, width, .62, .58, room.id === '003' ? 'brass' : 'metal', true, prop);
      this.box(x, top + .33, face, width * .78, .35, .035, 'black');
      if (room.id === '001') {
        this.cylinder(x - .27, top + .34, face + .035, .105, .07, 'brass', null, true);
        for (let i = 0; i < 9; i++) {
          const col = i % 3, row = Math.floor(i / 3);
          this.box(x + .07 + col * .115, top + .24 + row * .1, face + .05, .065, .065, .04, 'edge');
        }
      } else {
        this.box(x, top + .25, face + .05, .38, .12, .04, 'paper');
        this.box(x + .28, top + .34, face + .04, .11, .29, .045, 'black');
      }
      return;
    }
    if (room.id === '002') {
      this.box(x, top + .43, z - .02, 1.04, .84, .76, 'metal', true, prop);
      this.box(x, top + .43, face, .78, .58, .04, 'black');
      this.box(x - .27, top + .43, face + .035, .22, .4, .04, 'metal');
      this.box(x - .27, top + .43, face + .06, .13, .27, .025, 'edge');
      this.box(x + .27, top + .43, face + .035, .16, .39, .04, 'black');
      this.box(x + .27, top + .47, face + .065, .055, .27, .025, 'edge');
      for (let i = 0; i < 12; i++) {
        const col = i % 3, row = Math.floor(i / 3);
        const digit = i === 9 ? 'edge' : i === 11 ? 'led' : 'metal';
        this.box(x + .02 + col * .105, top + .28 + row * .09, face + .055, .055, .052, .035, digit);
      }
      this.cylinder(x + .38, top + .74, face + .04, .06, .06, 'led', null, true);
      return;
    }
    if (room.id === '004') {
      this.box(x, top + .37, z - .05, 1.16, .72, .65, 'metal', true, prop);
      for (let i = 0; i < 4; i++) {
        this.box(x - .38 + i * .25, top + .32, face, .2, .33, .035, i % 2 ? 'paper' : 'edge');
        this.box(x - .38 + i * .25, top + .21, face + .03, .12, .035, .025, 'brass');
      }
      this.box(x, top + .74, z - .05, 1.25, .08, .72, 'brass');
      return;
    }
    if (room.id === '005') {
      this.box(x, top + .3, z - .05, 1.22, .58, .8, 'black', true, prop);
      for (let i = 0; i < 4; i++) {
        this.box(x - .43 + i * .29, top + .62, z - .05, .21, .035, .64, i % 2 ? 'edge' : 'paper');
        this.box(x - .43 + i * .29, top + .64, z + .25, .12, .025, .05, 'brass');
      }
      this.box(x, top + .18, face, .8, .16, .04, 'metal');
      return;
    }
    if (room.id === '006') {
      this.box(x, top + .39, z - .05, 1.18, .76, .66, 'wood', true, prop);
      for (let i = 0; i < 3; i++) {
        this.box(x - .38 + i * .38, top + .38, face, .3, .44, .04, 'black');
        this.box(x - .38 + i * .38, top + .51, face + .035, .17, .12, .025, i % 2 ? 'paper' : 'brass');
      }
      return;
    }
    if (room.id === '007') {
      this.box(x, top + .4, z - .08, 1.2, .78, .56, 'metal', true, prop);
      this.box(x, top + .48, face, .86, .37, .035, 'black');
      for (let i = 0; i < 4; i++) {
        this.box(x - .3 + i * .2, top + .3, face + .04, .08, .08, .035, i === 2 ? 'led' : 'edge');
      }
      this.box(x, top + .14, face + .035, .44, .075, .04, 'hazard');
      return;
    }
    this.box(x, top + .39, z - .05, 1.2, .76, .66, 'wood', true, prop);
    for (let i = 0; i < 3; i++) {
      this.box(x - .38 + i * .38, top + .42, face, .3, .42, .04, i === 1 ? 'paper' : 'edge');
      this.box(x - .38 + i * .38, top + .62, face + .03, .12, .045, .025, 'brass');
    }
  }

  clueArtifact(room, prop, style, x, top, z) {
    if (room.id === '001' && prop.id === 'e2') {
      this.cylinder(x - .15, top + .42, z - .06, .17, .09, 'black', null, true);
      this.cylinder(x - .15, top + .42, z - .06, .1, .1, 'brass', null, true);
      this.cylinder(x + .18, top + .42, z - .06, .17, .09, 'black', null, true);
      this.cylinder(x + .18, top + .42, z - .06, .1, .1, 'paper', null, true);
      this.box(x, top + .32, z + .18, .46, .09, .06, 'brass');
      return;
    }
    if (room.id === '002' && prop.kind === 'crate') {
      for (let i = 0; i < 4; i++) this.box(x - .25 + i * .16, top + .48, z + .2, .08, .04, .04, i % 2 ? 'edge' : 'brass');
      this.box(x, top + .22, z + .27, .5, .11, .045, 'black');
      return;
    }
    if (room.id === '003' && prop.kind === 'book') {
      this.box(x + .08, top + .44, z + .08, .11, .045, .36, 'brass');
      this.box(x + .08, top + .47, z + .08, .045, .035, .13, 'paper');
      return;
    }
    if (room.id === '004' && prop.kind === 'book') {
      for (let i = 0; i < 3; i++) this.box(x - .2 + i * .2, top + .44 + i * .04, z + .1, .52, .06, .38, i === 1 ? 'paper' : 'brass');
      return;
    }
    if (room.id === '005' && prop.kind === 'note') {
      this.box(x, top + .43, z - .12, .58, .045, .22, 'paper');
      this.box(x, top + .47, z + .06, .58, .045, .22, 'edge');
      this.box(x, top + .51, z + .24, .58, .045, .22, 'black');
      return;
    }
    if (room.id === '006' && prop.kind === 'box') {
      for (let i = 0; i < 3; i++) {
        this.box(x - .22 + i * .22, top + .45, z + .06, .16, .34, .045, i === 1 ? 'paper' : 'edge');
        this.box(x - .22 + i * .22, top + .47, z + .09, .05, .05, .02, 'brass');
      }
      return;
    }
    if (room.id === '007' && prop.id === 'e4') {
      this.box(x, top + .42, z + .16, .38, .035, .26, 'paper');
      this.box(x, top + .45, z + .25, .2, .035, .1, 'hazard');
      return;
    }
    if (room.id === '008' && prop.id === 'e1') {
      for (let i = 0; i < 3; i++) {
        this.box(x - .23 + i * .23, top + .42, z + .1, .19, .27, .03, i === 1 ? 'paper' : 'edge');
        this.box(x - .23 + i * .23, top + .44, z + .12, .06, .04, .02, 'hazard');
      }
    }
  }

  setProgress(openedIds, cleared, unmarkedIds = []) {
    for (const [id, marker] of this.accents) {
      marker.visible = !openedIds.includes(id) && !unmarkedIds.includes(id);
    }
    this.parts.led.emissive.setHex(cleared ? 0x437b32 : 0x9e4114);
    this.parts.led.color.setHex(cleared ? 0xb9e48d : 0xdb8f53);
    this.render();
  }

  move(input, seconds) {
    this.yaw += input.yaw;
    this.pitch = THREE.MathUtils.clamp(this.pitch + input.pitch, -1.38, 1.38);
    this.camera.rotation.set(this.pitch, this.yaw, 0);
    const travel = 2.85 * seconds;
    const sine = Math.sin(this.yaw), cosine = Math.cos(this.yaw);
    const pos = this.camera.position;
    const dx = (input.strafe * cosine - input.forward * sine) * travel;
    const dz = (-input.forward * cosine - input.strafe * sine) * travel;
    if (!this.blocked(pos.x + dx, pos.z)) pos.x += dx;
    if (!this.blocked(pos.x, pos.z + dz)) pos.z += dz;
    this.camera.updateMatrixWorld();
  }

  blocked(x, z) {
    return this.solids.some(([left, right, near, far]) => {
      const dx = x - THREE.MathUtils.clamp(x, left, right);
      const dz = z - THREE.MathUtils.clamp(z, near, far);
      return dx * dx + dz * dz < PLAYER_RADIUS * PLAYER_RADIUS;
    });
  }

  target() {
    this.camera.updateMatrixWorld();
    this.ray.setFromCamera(this.center, this.camera);
    const hits = this.ray.intersectObjects(this.hitMesh, false).filter(hit => hit.object.visible);
    for (const hit of hits) {
      if (hit.object.userData.prop) return hit.object.userData.prop;
      if (hit.object.userData.rayBlocker !== false) return null;
    }
    return null;
  }

  trackFrame(frameMs) {
    this.frameSamples.push(frameMs);
    if (this.frameSamples.length < 30) return;
    const average = this.frameSamples.reduce((sum, sample) => sum + sample, 0) / this.frameSamples.length;
    this.frameSamples.length = 0;

    const previous = this.qualityScale;
    if (average > 17.8) this.qualityScale = Math.max(0.45, this.qualityScale * 0.9);
    else if (average < 16.8) this.qualityScale = Math.min(1, this.qualityScale + 0.025);
    if (Math.abs(previous - this.qualityScale) < 0.02) return;
    this.applyPixelRatio();
    const width = this.renderer.domElement.clientWidth;
    const height = this.renderer.domElement.clientHeight;
    this.renderer.setSize(width, height, false);
  }

  applyPixelRatio() {
    this.renderer.setPixelRatio(this.maxPixelRatio * this.qualityScale);
  }

  restoreQuality() {
    if (this.qualityScale === 1) return;
    this.qualityScale = 1;
    this.frameSamples.length = 0;
    this.applyPixelRatio();
    this.renderer.setSize(this.renderer.domElement.clientWidth, this.renderer.domElement.clientHeight, false);
  }

  render() {
    if (this.scene) this.renderer.render(this.scene, this.camera);
  }
}
