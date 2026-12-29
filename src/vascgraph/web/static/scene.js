// The 3D view. A volume of any size is drawn from bricks of 64 voxels, taken at the resolution that this view
// needs, so the graphics card holds a fixed amount of data. Vessels are smooth surfaces where they are wide enough
// on the screen, and otherwise tubes, each on one flat rectangle that faces the viewer. All lengths here count
// voxels of the finest side.
import * as T from './vendor/three.module.min.js';

const BRICK = 66, FOV = 35 * Math.PI / 180, MAX_LEVELS = 14, FEW_LINKS = 200000;
const BACK = { black: [.027, .031, .047], white: [1, 1, 1] };
export const RAMP = ['#5b62d6', '#3795c9', '#2fb79a', '#93d558', '#fde33a'];
export const rampCss = `linear-gradient(90deg,${RAMP.join()})`;

// Neighbouring branching levels stay apart for people with colour blindness. After the last colour they start again.
export const LEVELS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
export const MARKS = { black: { source: '#ffffff', sink: '#ffd60a', unsure: '#9aa1b0' }, white: { source: '#111318', sink: '#a87900', unsure: '#767d8c' } };
const rgb = c => { const n = parseInt(c.slice(1), 16); return new T.Vector3(n >> 16, n >> 8 & 255, n & 255).divideScalar(255) };

const shade = `
uniform vec3 back;
vec3 lit(vec3 c, vec3 n, vec3 toEye, float dist, vec2 fade, float marked) {
  vec3 l = normalize(vec3(.3, .5, .8));
  float d = max(dot(n, l), 0.), s = pow(max(dot(n, normalize(l + toEye)), 0.), 48.);
  vec3 v = c * (.3 + .68 * d) + .16 * s;
  return mix(v, back, .5 * smoothstep(fade.x, fade.y, dist) * (1. - marked));
}
vec3 byRadius(float r, vec2 range, vec3 tone[5]) {
  float t = clamp((r - range.x) / max(range.y - range.x, 1e-6), 0., 1.) * 4.;
  int i = int(min(t, 3.));
  return mix(tone[i], tone[i + 1], t - float(i));
}`;
const hues = `
uniform highp usampler2D levels;
uniform vec3 levelTone[8], rest;
uniform uint most;
vec3 hue(uint n) {
  float h = fract(float(n % 65521u) * .61803398875), l = .75 + .25 * fract(float(n % 251u) * .37);
  return l * (.35 + .65 * clamp(abs(fract(h + vec3(0., .667, .333)) * 6. - 3.) - 1., 0., 1.));
}
vec3 byLevel(uint vessel) {
  int w = textureSize(levels, 0).x;
  uint n = texelFetch(levels, ivec2(int(vessel) % w, int(vessel) / w), 0).r;
  return n == 0u || n > most ? rest : levelTone[int((n - 1u) % 8u)];
}
vec3 paint(uint vessel, uint part, int colouring, vec3 solid) {
  if (colouring == 4) return byLevel(vessel);
  return colouring == 1 ? hue(vessel + 1u) : colouring == 2 ? (part == 0u ? solid : hue(part)) : solid;
}`;
// The surface of the vessels, as triangles that the server makes for the parts in view.
const wallVertex = `
attribute vec4 place, turn;
attribute uvec2 ids;
uniform vec3 solid;
uniform int colouring;
uniform uint chosen;
varying vec3 n, middle, world;
varying float thick;
flat varying vec3 tint;
flat varying float marked;
${hues}
void main() {
  vec4 at = modelMatrix * vec4(place.xyz, 1.), e = viewMatrix * at;
  world = at.xyz; middle = e.xyz;
  thick = place.w * modelMatrix[0][0];
  n = mat3(viewMatrix) * turn.xyz;
  marked = ids.x == chosen ? 1. : 0.;
  tint = paint(ids.x, ids.y, colouring, solid);
  gl_Position = projectionMatrix * e;
}`;
const wallFragment = `
uniform vec3 clipMin, clipMax, tone[5];
uniform vec2 range, fade;
uniform int colouring;
varying vec3 n, middle, world;
varying float thick;
flat varying vec3 tint;
flat varying float marked;
${shade}
void main() {
  if (any(lessThan(world, clipMin)) || any(greaterThan(world, clipMax))) discard;
  vec3 c = marked > .5 ? vec3(1., .42, .2) : colouring == 0 ? byRadius(thick, range, tone) : tint;
  vec3 m = normalize(n);
  if (!gl_FrontFacing && dot(m, middle) > 0.) { c *= .55; m = -m; }        // the inside, where a crop cuts a vessel open
  gl_FragColor = vec4(lit(c, m, normalize(-middle), -middle.z, fade, marked), 1.);
}`;
const tubeVertex = `
attribute vec4 a, b;
attribute uvec2 ids;
uniform float pixel, grow;
uniform vec3 clipMin, clipMax, solid, tone[5];
uniform vec2 range;
uniform int colouring;
uniform uint chosen;
varying vec2 at;
flat varying vec4 shape;
flat varying vec3 tint, U, Q, W, start;
flat varying float marked;
varying vec3 middle;
varying float thick;
${hues}
void main() {
  vec3 centre = (a.xyz + b.xyz) * .5;
  if (any(lessThan(centre, clipMin)) || any(greaterThan(centre, clipMax))) { gl_Position = vec4(2., 2., 2., 1.); return; }
  vec3 A = (viewMatrix * vec4(a.xyz, 1.)).xyz, B = (viewMatrix * vec4(b.xyz, 1.)).xyz;
  float least = pixel * max(-(A.z + B.z) * .5, 0.);
  float ra = max(a.w * grow, least), rb = max(b.w * grow, least);
  vec3 d = B - A;
  W = normalize(-(A + B) * .5);
  float rise = dot(d, W), len;                 // the link in a frame that faces the viewer: U along it, W to the eye
  vec3 flatD = d - W * rise;
  len = length(flatD);
  U = len > 1e-5 ? flatD / len : normalize(cross(W, abs(W.y) < .9 ? vec3(0., 1., 0.) : vec3(1., 0., 0.)));
  Q = cross(W, U);
  float r = max(ra, rb), along = mix(-ra, len + rb, position.x);
  at = vec2(along, position.y * r);
  shape = vec4(len, rise, ra, rb);
  start = A;
  middle = A + U * along + Q * at.y + W * rise * position.x;
  thick = mix(a.w, b.w, position.x);
  marked = ids.x == chosen ? 1. : 0.;
  tint = paint(ids.x, ids.y, colouring, solid);
  gl_Position = projectionMatrix * vec4(middle, 1.);
}`;
const tubeFragment = `
uniform vec3 tone[5];
uniform vec2 range, fade;
uniform int colouring;
uniform mat4 projectionMatrix;
varying vec2 at;
flat varying vec4 shape;
flat varying vec3 tint, U, Q, W, start;
flat varying float marked;
varying vec3 middle;
varying float thick;
${shade}
void main() {
  float len = shape.x, rise = shape.y, whole = max(length(shape.xy), 1e-6);
  float r = mix(shape.z, shape.w, len > 0. ? clamp(at.x / len, 0., 1.) : 0.), rest = r * r - at.y * at.y;
  if (rest < 0.) discard;
  // the first point of a cylinder with round ends on a line of sight along W
  vec2 axis = vec2(len, rise) / whole;
  vec3 n;
  float up = -1e9, side = sqrt(rest);
  if (axis.x > .02) {
    float w = (at.x * axis.y + side) / axis.x, s = at.x * axis.x + w * axis.y;
    if (s >= 0. && s <= whole) { up = w; n = (Q * at.y + (W * axis.x - U * axis.y) * side) / r; }
  }
  if (up < -1e8) {
    for (int k = 0; k < 2; k++) {
      float x = at.x - (k == 0 ? 0. : len), q = rest - x * x;
      if (q < 0.) continue;
      float w = (k == 0 ? 0. : rise) + sqrt(q);
      if (w > up) { up = w; n = (U * x + Q * at.y + W * sqrt(q)) / r; }
    }
    if (up < -1e8) discard;
  }
  vec3 c = marked > .5 ? vec3(1., .42, .2) : colouring == 0 ? byRadius(thick, range, tone) : tint;
  gl_FragColor = vec4(lit(c, n, vec3(0., 0., 1.), -middle.z, fade, marked), 1.);
#ifdef ROUND
  vec4 p = projectionMatrix * vec4(start + U * at.x + Q * at.y + W * up, 1.);
  gl_FragDepth = clamp(p.z / p.w * .5 + .5, 0., 1.);
#endif
}`;

// Arrows along the vessels that point the way the blood runs. Each is drawn in front of its own vessel, and behind others.
const arrowVertex = `
attribute vec4 a, b;
attribute uint level;
attribute float lift;
uniform uint most;
uniform vec3 clipMin, clipMax;
varying vec3 n, middle;
void main() {
  if (level > most || any(lessThan(a.xyz, clipMin)) || any(greaterThan(a.xyz, clipMax))) { gl_Position = vec4(2., 2., 2., 1.); return; }
  vec3 w = b.xyz, u = normalize(cross(w, abs(w.y) < .9 ? vec3(0., 1., 0.) : vec3(1., 0., 0.))), v = cross(u, w);
  mat3 turn = mat3(u, w, v);
  vec4 e = viewMatrix * vec4(a.xyz + turn * (position * vec3(a.w, b.w, a.w)), 1.);
  middle = e.xyz; n = mat3(viewMatrix) * turn * (normal / vec3(a.w, b.w, a.w));
  gl_Position = projectionMatrix * e;
  vec4 near = projectionMatrix * vec4(e.xyz * max(.05, 1. - lift / length(e.xyz)), 1.);
  gl_Position.z = near.z / near.w * gl_Position.w;
}`;
const arrowFragment = `
uniform vec3 solid;
uniform vec2 fade;
varying vec3 n, middle;
${shade}
void main() { vec3 m = normalize(n); gl_FragColor = vec4(mix(solid, lit(solid, gl_FrontFacing ? m : -m, normalize(-middle), -middle.z, fade, 1.), .55), 1.); }`;

const screenVertex = `varying vec2 uv2; void main() { uv2 = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }`;
const volumeFragment = `
precision highp sampler3D;
uniform sampler3D atlas, table;
uniform sampler2D depth;
uniform vec3 size, grid, eye, side, low, high, factor[${MAX_LEVELS}];
uniform float across, stepSize, opacity, seed;
uniform vec3 ink;
uniform vec2 window;
uniform int look;
uniform mat4 unproject;
varying vec2 uv2;
vec4 cellAt(vec3 p) { return floor(texelFetch(table, ivec3(clamp(floor(p / 64.), vec3(0.), grid - 1.)), 0) * 255. + .5); }
float inBrick(vec3 p, vec4 w, vec3 f) { return textureLod(atlas, (w.rgb * 66. + 1. + mod(p / f, 64.)) / across, 0.).r; }
float value(vec3 p) { vec4 w = cellAt(p); return w.a < .5 ? 0. : inBrick(p, w, factor[int(w.a) - 1]); }
void main() {
  float z = texture2D(depth, uv2).r;
  vec4 f = unproject * vec4(uv2 * 2. - 1., 1., 1.), n = unproject * vec4(uv2 * 2. - 1., z * 2. - 1., 1.);
  vec3 ray = f.xyz / f.w;                       // from the eye, in lengths
  float stop = z < 1. ? length(n.xyz / n.w) : 1e9;
  ray = normalize(ray);
  vec3 d = ray / side, i = 1. / (d + vec3(equal(d, vec3(0.))) * 1e-9), p0 = (low - eye) * i, p1 = (high - eye) * i, m = min(p0, p1), M = max(p0, p1);
  float t = max(0., max(m.x, max(m.y, m.z))) + .001, end = min(stop, min(M.x, min(M.y, M.z))), best = 0.;
  t += stepSize * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)) + seed) * 43758.5453) * .5;
  bool hit = false;
  float dt = 1.;
  vec3 p, f3 = vec3(1.);
  for (int k = 0; k < 6000; k++) {
    if (t >= end || best >= window.y) break;
    p = eye + d * t;
    vec4 w = cellAt(p);
    if (w.a < .5) {
      vec3 c = floor(p / 64.) * 64., x = max((c - p) * i, (c + 64. - p) * i);
      t += max(min(x.x, min(x.y, x.z)), 0.) + .02;
      continue;
    }
    f3 = factor[int(w.a) - 1];
    vec3 s3 = f3 * side;
    dt = min(s3.x, min(s3.y, s3.z)) * stepSize;
    float v = inBrick(p, w, f3);
    if (look == 1 && v > window.x) { hit = true; break; }
    best = max(best, v);
    t += dt;
  }
  gl_FragColor = vec4(0.);
  if (look == 1) {
    if (!hit) return;
    float back = max(t - dt, 0.), front = t;    // find the surface between the last two steps
    for (int k = 0; k < 5; k++) { float half_ = (back + front) * .5; if (value(eye + d * half_) > window.x) front = half_; else back = half_; }
    p = eye + d * front;
    vec3 g = vec3(value(p + vec3(f3.x, 0., 0.)) - value(p - vec3(f3.x, 0., 0.)), value(p + vec3(0., f3.y, 0.)) - value(p - vec3(0., f3.y, 0.)), value(p + vec3(0., 0., f3.z)) - value(p - vec3(0., 0., f3.z))) / (f3 * side);
    vec3 normal = length(g) > 1e-6 ? -normalize(g) : -ray;
    float light = .25 + .75 * abs(dot(normal, -ray));
    gl_FragColor = vec4(vec3(.86, .87, .9) * light * opacity, opacity);
  } else {
    float o = clamp((best - window.x) / max(window.y - window.x, 1e-4), 0., 1.) * opacity;
    gl_FragColor = vec4(ink * o, o);
  }
}`;
const mixFragment = `
uniform sampler2D graph, volume, depth;
uniform float withVolume, share, seed, shadows;
uniform vec2 planes, texel;
varying vec2 uv2;
float away(vec2 p) { float d = texture2D(depth, p).r; return d >= 1. ? 1e9 : planes.x * planes.y / (planes.y - d * (planes.y - planes.x)); }
void main() {
  vec4 g = texture2D(graph, uv2), v = withVolume > .5 ? texture2D(volume, uv2) : vec4(0.);
  float z = away(uv2);
  if (z < 1e8 && shadows > .5) {                                   // vessels in front throw a soft shadow on those behind
    float hidden = 0., turn = 6.2832 * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)) + seed) * 43758.5453), near = 24. * texel.y * z;
    for (int i = 0; i < 10; i++) {
      float a = turn + float(i) * 2.39996, r = 24. * sqrt((float(i) + .5) / 10.);
      float d = z - away(uv2 + vec2(cos(a), sin(a)) * r * texel);
      hidden += d > near * .4 && d < near * 12. ? 1. - smoothstep(near * 3., near * 12., d) : 0.;
    }
    g.rgb *= 1. - .6 * smoothstep(.15, .95, hidden / 10.);
  }
  gl_FragColor = vec4(g.rgb * (1. - v.a) + v.rgb, share);
}`;
const copyFragment = `uniform sampler2D picture; varying vec2 uv2; void main() { gl_FragColor = vec4(texture2D(picture, uv2).rgb, 1.); }`;
const DETAIL = [.4, .75, 1.2]; // side of the triangles, as a share of the vessel radius
const STILL = 8;            // a still view is the mean of this many pictures, which smooths edges and noise
const WALL_ROOM = matchMedia('(pointer:coarse)').matches ? 1e6 : 3e6; // most triangles kept, so that a laptop can turn them smoothly

// the side on top: the direction that points up, and the one that points to the viewer; x goes to the right where it can
const TOPS = { 'z-': [[0, 0, -1], [0, 1, 0]], 'z+': [[0, 0, 1], [0, -1, 0]], 'y-': [[0, -1, 0], [0, 0, -1]], 'y+': [[0, 1, 0], [0, 0, 1]], 'x-': [[-1, 0, 0], [0, 0, 1]], 'x+': [[1, 0, 0], [0, 0, 1]] };

export class Scene {
  // fetchBricks(layer id, list) gives the bricks one after the other in an ArrayBuffer
  constructor(box, { fetchBricks, fetchWall, onPick, onRate, onView }) {
    Object.assign(this, { box, fetchBricks, fetchWall, onPick, onRate, onView });
    this.renderer = new T.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    this.renderer.autoClear = false;
    this.gl = this.renderer.getContext();
    box.prepend(this.renderer.domElement);
    this.camera = new T.PerspectiveCamera(35, 1, 1, 1e5);
    const tones = RAMP.map(rgb);
    this.shared = {
      pixel: { value: 1 }, clipMin: { value: new T.Vector3(-1e9, -1e9, -1e9) }, clipMax: { value: new T.Vector3(1e9, 1e9, 1e9) },
      tone: { value: tones }, range: { value: new T.Vector2(0, 1) }, fade: { value: new T.Vector2(0, 1) }, chosen: { value: 0xffffffff }, back: { value: new T.Vector3(...BACK.black) },
      levels: { value: null }, levelTone: { value: LEVELS.map(rgb) }, rest: { value: new T.Vector3(.3, .32, .37) }, most: { value: 0xffffffff },
    };
    const tube = (round, more) => new T.ShaderMaterial({
      side: T.DoubleSide, defines: round ? { ROUND: 1 } : {}, vertexShader: tubeVertex, fragmentShader: tubeFragment,
      uniforms: { ...this.shared, ...more },
    });
    this.wall = new T.ShaderMaterial({ side: T.DoubleSide, vertexShader: wallVertex, fragmentShader: wallFragment });
    this.look = { colouring: { value: 0 }, solid: { value: new T.Vector3(.36, .62, .95) }, grow: { value: 1 } };
    this.wall.uniforms = { ...this.shared, colouring: this.look.colouring, solid: this.look.solid };
    this.flat = tube(false, this.look);
    this.round = tube(true, this.look);
    const dot = (r, g, b, grow) => tube(true, { colouring: { value: 3 }, solid: { value: new T.Vector3(r, g, b) }, grow: { value: grow }, pixel: { value: 1 }, chosen: { value: 0xffffffff } });
    this.dots = { junctions: dot(1, .55, .2, 1.3), ends: dot(.95, .35, .75, 1.3), nodes: dot(1, .5, .25, 0), source: dot(1, 1, 1, 1.6), sink: dot(1, .84, .04, 1.6), unsure: dot(.6, .63, .69, 1.6), target: dot(1, .42, .2, 1.9) };
    const arrow = (...c) => new T.ShaderMaterial({ side: T.DoubleSide, vertexShader: arrowVertex, fragmentShader: arrowFragment, uniforms: { ...this.shared, solid: { value: new T.Vector3(...c) } } });
    this.arrow = { arrows: arrow(1, 1, 1), estimates: arrow(.55, .58, .65) };
    this._setLevels(new Uint32Array(1));
    this.world = new T.Scene();
    this.links = new T.Group();
    this.world.add(this.links);
    this.graphTarget = new T.WebGLRenderTarget(4, 4, { depthTexture: new T.DepthTexture(4, 4, T.UnsignedIntType) });
    this.volumeTarget = new T.WebGLRenderTarget(4, 4, { depthBuffer: false });
    this.canAdd = !!(this.gl.getExtension('EXT_color_buffer_float') || this.gl.getExtension('EXT_color_buffer_half_float'));
    this.still = new T.WebGLRenderTarget(4, 4, { depthBuffer: false, type: T.HalfFloatType });
    this._makeAtlas();
    this.volumeMaterial = new T.ShaderMaterial({
      depthTest: false, depthWrite: false, vertexShader: screenVertex, fragmentShader: volumeFragment, blending: T.NoBlending,
      uniforms: {
        atlas: { value: this.atlas }, table: { value: null }, depth: { value: this.graphTarget.depthTexture }, size: { value: new T.Vector3() }, grid: { value: new T.Vector3() },
        eye: { value: new T.Vector3() }, side: { value: new T.Vector3() }, low: { value: new T.Vector3() }, high: { value: new T.Vector3() },
        factor: { value: Array.from({ length: MAX_LEVELS }, () => new T.Vector3(1, 1, 1)) }, across: { value: BRICK * this.slots }, stepSize: { value: 1 },
        opacity: { value: .5 }, seed: { value: 0 }, ink: { value: new T.Vector3(.88, .94, 1) }, window: { value: new T.Vector2(.1, .9) }, look: { value: 0 }, unproject: { value: new T.Matrix4() },
      },
    });
    const sheet = (fragmentShader, uniforms, more) => new T.ShaderMaterial({ depthTest: false, depthWrite: false, vertexShader: screenVertex, fragmentShader, uniforms, ...more });
    const mixing = { graph: { value: this.graphTarget.texture }, volume: { value: this.volumeTarget.texture }, depth: { value: this.graphTarget.depthTexture }, withVolume: { value: 0 }, share: { value: 1 }, shadows: { value: 1 }, seed: { value: 0 }, planes: { value: new T.Vector2(1, 2) }, texel: { value: new T.Vector2() } };
    this.mixMaterial = sheet(mixFragment, mixing, { blending: T.NoBlending });
    this.addMaterial = sheet(mixFragment, mixing, { blending: T.CustomBlending, blendSrc: T.SrcAlphaFactor, blendDst: T.OneMinusSrcAlphaFactor, transparent: true });
    this.copyMaterial = sheet(copyFragment, { picture: { value: this.still.texture } }, { blending: T.NoBlending });
    this.sheet = new T.Mesh(new T.PlaneGeometry(2, 2), this.mixMaterial);
    this.sheet.frustumCulled = false;
    this.sheetScene = new T.Scene().add(this.sheet);
    Object.assign(this, { yaw: .6, pitch: .35, distance: 1, reach: 100, above: 'z-', focus: new T.Vector3(), showGraph: true, layer: null, sharp: 1, cost: 0, shownAt: 0, dirty: true, last: 0, gaps: [], limits: null, style: 'smooth', pad: 0, walls: new Map(), wallCount: 0, stills: 0 });
    this._listen();
    this.watch = new ResizeObserver(() => this.resize());
    this.watch.observe(box);
    this.resize();
    const loop = now => { this._frame(now); this.request = requestAnimationFrame(loop) };
    this.request = requestAnimationFrame(loop);
  }

  _makeAtlas() {
    const { gl } = this, most = Math.floor(gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) / BRICK);
    const phone = matchMedia('(pointer:coarse)').matches;
    for (this.slots = Math.min(phone ? 6 : 10, most); ; this.slots -= 2) {
      const n = BRICK * this.slots;
      this.atlas = new T.Data3DTexture(null, n, n, n);
      Object.assign(this.atlas, { format: T.RedFormat, minFilter: T.LinearFilter, magFilter: T.LinearFilter, unpackAlignment: 1, needsUpdate: true });
      this.atlas.source.dataReady = false;
      while (gl.getError() && !gl.isContextLost());
      this.renderer.initTexture(this.atlas);
      if (gl.getError() !== gl.OUT_OF_MEMORY || this.slots <= 4) return;
      this.atlas.dispose();
    }
  }

  // ---- volume

  setLayer(layer) { // null, or what /api/layer gives
    this.layer = layer; this.want = []; this.used = new Set(); this.missing = []; this.slotOf = new Map(); this.loading = 0; this.coming = new Set();
    this.free = Array.from({ length: this.slots ** 3 }, (_, i) => i);
    this.table?.dispose();
    if (layer) {
      const u = this.volumeMaterial.uniforms, G = layer.grids[0];
      this.cells = new Uint8Array(G[0] * G[1] * G[2] * 4);
      this.table = new T.Data3DTexture(this.cells, ...G);
      Object.assign(this.table, { format: T.RGBAFormat, needsUpdate: true });
      u.table.value = this.table; u.size.value.set(...layer.dims[0]); u.grid.value.set(...G); u.side.value.set(...layer.side);
      layer.factors.forEach((f, l) => u.factor.value[l].set(...f));
      this.top = layer.dims.length - 1;
      this.missing = [[this.top, 0, 0, 0]];
      this._load();
    }
    this.touch();
  }

  setWindow(low, high) { const w = this.volumeMaterial.uniforms.window.value; w.set(low, Math.max(high, low + 1 / 255)); this.touch() }
  setLook(name) { this.volumeMaterial.uniforms.look.value = name === 'surface' ? 1 : 0; this.touch() }
  setOpacity(v) { this.volumeMaterial.uniforms.opacity.value = v; this.touch() }

  _choose() { // split the brick that looks coarsest until voxels are about a pixel or the room is used up
    const { layer, camera } = this, { grids, maxima, factors, side, origin } = layer, pixel = this._pixel();
    const frustum = new T.Frustum().setFromProjectionMatrix(new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    const box = new T.Box3(), piles = new Map(), want = [], room = this.slots ** 3 - 60, least = Math.max(1, Math.floor(this.volumeMaterial.uniforms.window.value.x * 255));
    const clipLow = this.shared.clipMin.value, clipHigh = this.shared.clipMax.value;
    const push = (l, x, y, z) => {
      const f = factors[l], s = [0, 1, 2].map(k => 64 * f[k] * side[k]);
      box.min.set(origin[0] + (x * s[0]), origin[1] + (y * s[1]), origin[2] + (z * s[2]));
      box.max.set(box.min.x + s[0], box.min.y + s[1], box.min.z + s[2]);
      const seen = frustum.intersectsBox(box) && box.max.x > clipLow.x && box.max.y > clipLow.y && box.max.z > clipLow.z && box.min.x < clipHigh.x && box.min.y < clipHigh.y && box.min.z < clipHigh.z;
      const need = seen ? Math.min(...f.map((v, k) => v * side[k])) / (Math.max(1, box.distanceToPoint(camera.position)) * pixel) : 0;
      const pile = Math.round(Math.log2(Math.max(need, 1e-3)) * 4);
      if (!piles.has(pile)) piles.set(pile, []);
      piles.get(pile).push([l, x, y, z, need]);
    };
    push(this.top, 0, 0, 0);
    let count = 1;
    while (piles.size) {
      const k = Math.max(...piles.keys()), pile = piles.get(k), b = pile.pop(), l = b[0] - 1;
      if (!pile.length) piles.delete(k);
      if (!b[0] || b[4] <= 1.2 || count >= room) { want.push(b); continue }
      count--;
      const n = [0, 1, 2].map(k => factors[b[0]][k] / factors[l][k]), g = grids[l];
      for (let z = b[3] * n[2]; z < Math.min(g[2], (b[3] + 1) * n[2]); z++) for (let y = b[2] * n[1]; y < Math.min(g[1], (b[2] + 1) * n[1]); y++) for (let x = b[1] * n[0]; x < Math.min(g[0], (b[1] + 1) * n[0]); x++)
        if (maxima[l][x + g[0] * (y + g[1] * z)] >= least) { push(l, x, y, z); count++ }
    }
    this.want = want.sort((a, b) => b[4] - a[4]);
    this._index();
  }

  _index() { // write down where each part of the volume is; missing bricks are covered by coarser ones
    const { layer, slots, slotOf } = this, { factors, grids } = layer, G = grids[0];
    this.cells.fill(0); this.used = new Set(); this.missing = [];
    for (const [l, x, y, z, need] of this.want) {
      let L = l, at = [x, y, z], key = `${l},${at}`;
      if (!slotOf.has(key) && need > 0 && !this.coming.has(key)) this.missing.push([l, x, y, z]);
      while (!slotOf.has(key) && L < this.top) { at = at.map((v, k) => Math.floor(v * factors[L][k] / factors[L + 1][k])); L++; key = `${L},${at}` }
      const s = slotOf.get(key);
      if (s === undefined) continue;
      this.used.add(key);
      const f = factors[l], sx = s % slots, sy = Math.floor(s / slots) % slots, sz = Math.floor(s / slots / slots);
      for (let k = z * f[2]; k < Math.min(G[2], (z + 1) * f[2]); k++) for (let j = y * f[1]; j < Math.min(G[1], (y + 1) * f[1]); j++) for (let i = x * f[0]; i < Math.min(G[0], (x + 1) * f[0]); i++) {
        const o = 4 * (i + G[0] * (j + G[1] * k)); this.cells[o] = sx; this.cells[o + 1] = sy; this.cells[o + 2] = sz; this.cells[o + 3] = L + 1;
      }
    }
    this.table.needsUpdate = true;
  }

  _load() {
    while (this.loading < 3 && this.missing.length) {
      const asked = this.missing.splice(0, 24), { layer, edition } = this;
      this.loading++;
      for (const b of asked) this.coming.add(b.join());
      this.fetchBricks(layer.id, asked).then(data => {
        if (this.layer !== layer) return;
        this.loading--;
        asked.forEach((b, i) => { this.coming.delete(b.join()); if (edition === this.edition || b[0] === this.top) this._put(b.join(), new Uint8Array(data, i * BRICK ** 3, BRICK ** 3)) });
        if (this.want.length) this._index();
        this.touch(); this._load();
      }).catch(() => { if (this.layer === layer) { this.loading--; for (const b of asked) this.coming.delete(b.join()) } });
    }
  }

  _put(key, data) {
    if (this.slotOf.has(key)) return;
    let s = this.free.pop();
    if (s === undefined) for (const [k, v] of this.slotOf) if (!this.used.has(k) && !k.startsWith(this.top + ',')) { this.slotOf.delete(k); s = v; break }
    if (s === undefined) return;
    this.slotOf.set(key, s);
    this._write(s, data);
  }
  _write(s, data) {
    const { gl, renderer, slots } = this;
    renderer.state.activeTexture(gl.TEXTURE0);
    renderer.state.bindTexture(gl.TEXTURE_3D, renderer.properties.get(this.atlas).__webglTexture);
    for (const [name, value] of [['ALIGNMENT', 1], ['FLIP_Y_WEBGL', 0], ['PREMULTIPLY_ALPHA_WEBGL', 0], ['ROW_LENGTH', 0], ['IMAGE_HEIGHT', 0], ['SKIP_PIXELS', 0], ['SKIP_ROWS', 0], ['SKIP_IMAGES', 0]]) gl.pixelStorei(gl['UNPACK_' + name], value);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, s % slots * BRICK, Math.floor(s / slots) % slots * BRICK, Math.floor(s / slots / slots) * BRICK, BRICK, BRICK, BRICK, gl.RED, gl.UNSIGNED_BYTE, data);
  }

  // The voxels in this box, [x0, y0, z0, x1, y1, z1], were changed: ask for the bricks that hold them again
  async changed(box) {
    const { layer } = this; if (!layer) return;
    this.edition = (this.edition || 0) + 1; // bricks that are on their way may hold the voxels from before
    const old = [...this.slotOf.keys()].map(k => k.split(',').map(Number)).filter(([l, ...at]) => at.every((v, k) => { const f = layer.factors[l][k]; return (v * 64 - 1) * f < box[k + 3] && ((v + 1) * 64 + 1) * f > box[k] }));
    if (this.stale?.layer !== layer) this.stale = { layer, keys: new Set() };
    const { edition, stale: { keys } } = this; // with those that an earlier change asked for and that have not come yet
    for (const b of [...old, [this.top, 0, 0, 0]]) keys.add(b.join());
    const want = [...keys].map(k => k.split(',').map(Number));
    await Promise.all(Array.from({ length: Math.ceil(want.length / 24) }, async (_, i) => {
      const some = want.slice(i * 24, i * 24 + 24), data = await this.fetchBricks(layer.id, some);
      if (this.layer !== layer || edition !== this.edition) return;
      some.forEach((b, n) => { keys.delete(b.join()); const s = this.slotOf.get(b.join()); if (s !== undefined) this._write(s, new Uint8Array(data, n * BRICK ** 3, BRICK ** 3)) });
    }));
    this.touch();
  }

  // ---- graph

  // null, or { id, box, range, tiles, widest, tileSide, partOf, junctions, ends, sets: { smooth, exact } }, where a set has
  // { blocks, fine, fineIds, coarse, coarseIds } and may come later
  setGraph(g) {
    this._dropWalls();
    for (const m of [...this.links.children, ...(this.marks || [])]) { m.removeFromParent(); m.geometry.dispose() }
    this.setFlow(null);
    this.graph = g; this.marks = []; this.pieces = []; this.sets = {}; this.shared.chosen.value = 0xffffffff;
    if (g) {
      for (const name of ['junctions', 'ends']) this.addMarks(name, g[name]);
      this.shared.range.value.set(...g.range);
      this.setStyle(this.style);
    }
    this.touch();
  }

  _mesh([links, ids], start, count, box, material) { // some of the links in these buffers
    this.corners ||= new T.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3);
    this.corner ||= new T.BufferAttribute(new Uint16Array([0, 1, 2, 0, 2, 3]), 1);
    const geometry = new T.InstancedBufferGeometry(), whole = new T.InterleavedBufferAttribute(ids, 2, start * 2);
    whole.gpuType = T.IntType;
    geometry.setIndex(this.corner).setAttribute('position', this.corners).setAttribute('a', new T.InterleavedBufferAttribute(links, 4, start * 8)).setAttribute('b', new T.InterleavedBufferAttribute(links, 4, start * 8 + 4)).setAttribute('ids', whole);
    geometry.instanceCount = count;
    geometry.boundingBox = box; geometry.boundingSphere = box.getBoundingSphere(new T.Sphere());
    return new T.Mesh(geometry, material);
  }

  addMarks(name, at) { // x, y, z and radius of each
    const g = this.graph, n = at.length / 4, twice = new Float32Array(n * 8), whole = new T.Box3().makeEmpty();
    for (let i = 0; i < n; i++) twice.set(at.subarray(i * 4, i * 4 + 4), i * 8), twice.set(at.subarray(i * 4, i * 4 + 4), i * 8 + 4);
    if (g.box) whole.set(new T.Vector3(...g.box.slice(0, 3)), new T.Vector3(...g.box.slice(3)));
    const m = this._mesh([new T.InstancedInterleavedBuffer(twice, 8), new T.InstancedInterleavedBuffer(new Uint32Array(n * 2), 2)], 0, n, whole, this.dots[name]);
    m.visible = false; m.name = name; this.world.add(m); this.marks.push(m);
  }

  // smooth: smooth walls; exact: a tube for each link of the graph; lines: thin lines along the links
  setStyle(style) {
    this.style = style;
    const g = this.graph, name = style === 'smooth' ? 'smooth' : 'exact', set = g?.sets[name];
    this.look.grow.value = style === 'lines' ? 0 : 1;
    this.pieces = [];
    if (set) {
      if (!this.sets[name]) {
        const all = [[set.fine, set.fineIds], [set.coarse, set.coarseIds]].map(([l, i]) => [new T.InstancedInterleavedBuffer(l, 8), new T.InstancedInterleavedBuffer(i, 2)]);
        this.sets[name] = set.blocks.map((b, tile) => {
          const s = g.tileSide, low = g.tiles[tile].map(v => v * s);
          const cube = new T.Box3(new T.Vector3(...low), new T.Vector3(...low.map(v => v + s)));
          const box = b[1] || b[3] ? new T.Box3(new T.Vector3(...b.slice(4, 7)), new T.Vector3(...b.slice(7, 10))) : cube;
          const piece = { tile, box, cube, step: b[10], widest: Math.max(b[11], name === 'smooth' ? g.widest[tile] : 0), count: b[1] };
          if (b[1]) piece.fine = this._mesh(all[0], b[0], b[1], box, this.flat);
          if (b[3]) piece.coarse = this._mesh(all[1], b[2], b[3], box, this.flat);
          return piece;
        });
      }
      this.pieces = this.sets[name];
    }
    this.links.clear();
    for (const p of this.pieces) for (const m of [p.fine, p.coarse, style === 'smooth' && this.walls.get(p.tile)?.mesh]) if (m) this.links.add(m);
    this.touch();
  }
  get drawnSet() { return this.graph?.sets[this.style === 'smooth' ? 'smooth' : 'exact'] }

  _dropWalls() { for (const w of this.walls.values()) { w.mesh?.removeFromParent(); w.mesh?.geometry.dispose() } this.walls = new Map(); this.wallCount = 0; this.wallsComing = 0; this.wallWait = [] }

  // Ask for the surface where vessels are wide enough on the screen to show it. want: [tile, detail level, size]
  _wantWalls(want) {
    want.sort((a, b) => b[2] - a[2]);
    const now = performance.now(); let room = 0; this.wallWait = [];
    for (const [tile, level] of want) {
      const w = this.walls.get(tile);
      room += w?.count ?? 40 * (this.graph.sets.smooth.blocks[tile][1] + 20);
      if (room > WALL_ROOM) break;
      if (w) w.used = now;
      if (!w || level < w.level && !w.last) this.wallWait.push([tile, level]);
    }
    if (this.wallCount > WALL_ROOM) for (const [tile, w] of [...this.walls].sort((a, b) => a[1].used - b[1].used)) {
      if (this.wallCount <= WALL_ROOM || w.used === now) break;
      w.mesh?.removeFromParent(); w.mesh?.geometry.dispose(); this.wallCount -= w.count; this.walls.delete(tile);
    }
    this._loadWalls();
  }
  _chooseWalls() {
    if (this.style !== 'smooth' || !this.graph) return;
    const { camera } = this, pixel = this._pixel(), want = [];
    const frustum = new T.Frustum().setFromProjectionMatrix(new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    for (const p of this.pieces) if (frustum.intersectsBox(p.box)) {
      const wide = p.widest / (Math.max(1, p.box.distanceToPoint(camera.position)) * pixel);
      if (wide > 3) want.push([p.tile, wide > 60 ? 0 : wide > 12 ? 1 : 2, wide]);
    }
    this._wantWalls(want);
  }
  _loadWalls() {
    while (this.wallsComing < 4 && this.wallWait.length) {
      const [tile, level] = this.wallWait.shift(), g = this.graph;
      if (this.asking?.has(tile)) continue;
      (this.asking ||= new Set()).add(tile); this.wallsComing++;
      this.fetchWall(g.id, tile, DETAIL[level]).then(data => {
        if (this.graph !== g) return;
        const old = this.walls.get(tile), w = { level, used: performance.now(), count: 0, last: !!data?.last };
        if (old) { old.mesh?.removeFromParent(); old.mesh?.geometry.dispose(); this.wallCount -= old.count }
        const [points, triangles] = new Uint32Array(data.bytes, 0, 2);
        if (triangles) {
          const [x, y, z, size] = new Float32Array(data.bytes, 8, 4), geometry = new T.BufferGeometry(), all = new T.InterleavedBuffer(new Uint16Array(data.bytes, 24, points * 8), 8);
          const bytes = new T.InterleavedBuffer(new Int8Array(data.bytes, 24, points * 16), 16), vessel = new Uint32Array(data.bytes, 24, points * 4), ids = new Uint32Array(points * 2);
          for (let i = 0; i < points; i++) { ids[2 * i] = vessel[4 * i + 3]; ids[2 * i + 1] = g.partOf[vessel[4 * i + 3]] }
          const whole = new T.BufferAttribute(ids, 2); whole.gpuType = T.IntType;
          geometry.setAttribute('place', new T.InterleavedBufferAttribute(all, 4, 0, true)).setAttribute('turn', new T.InterleavedBufferAttribute(bytes, 3, 8, true)).setAttribute('ids', whole);
          geometry.setIndex(new T.BufferAttribute(new Uint32Array(data.bytes, 24 + points * 16, triangles * 3), 1));
          geometry.boundingSphere = new T.Sphere(new T.Vector3(.5, .5, .5), .8661);
          w.mesh = new T.Mesh(geometry, this.wall); w.mesh.position.set(x, y, z); w.mesh.scale.setScalar(size); w.count = triangles;
          if (this.style === 'smooth') this.links.add(w.mesh);
        }
        this.walls.set(tile, w); this.wallCount += w.count; this.version = (this.version || 0) + 1;
        this.touch(); this.onWall?.();
      }).catch(() => { /* the graph was replaced meanwhile */ }).finally(() => { this.asking.delete(tile); if (this.graph === g) { this.wallsComing--; this._loadWalls() } });
    }
  }

  // Where the walls cross the plane that is at this place on one axis, as [x, y, x, y, ...] pairs in the plane; null when there is too much to load
  outline(k, at) {
    const g = this.graph; if (!g?.sets.smooth || this.style !== 'smooth') return null;
    const key = `${k},${at},${this.version}`; if (this.cut?.key === key && this.cut.g === g) return this.cut.lines;
    const s = g.tileSide, near = [], want = [], out = [], [U, V] = [[1, 2], [0, 2], [0, 1]][k];
    g.tiles.forEach((t, tile) => { if (t[k] * s <= at + 1 && (t[k] + 1) * s >= at - 1) { near.push(tile); want.push([tile, 1, 1]) } });
    if (near.length > 200) return null;
    this._wantWalls(want);
    for (const tile of near) {
      const w = this.walls.get(tile); if (!w?.mesh) continue;
      const { position: o, scale: { x: size }, geometry } = w.mesh, from = o.getComponent(k); if (at < from || at > from + size) continue;
      const p = geometry.attributes.place.data.array, t = geometry.index.array, f = size / 65535, level = (at - from) / f + 1e-3, ou = o.getComponent(U), ov = o.getComponent(V);
      for (let i = 0; i < t.length; i += 3) {
        const a = t[i] * 8, b = t[i + 1] * 8, c = t[i + 2] * 8, A = p[a + k] > level, B = p[b + k] > level, C = p[c + k] > level;
        if (A === B && B === C) continue;
        const [q, r, e] = A === B ? [c, a, b] : A === C ? [b, a, c] : [a, b, c];
        for (const x of [r, e]) { const m = (level - p[q + k]) / (p[x + k] - p[q + k]); out.push(ou + f * (p[q + U] + m * (p[x + U] - p[q + U])), ov + f * (p[q + V] + m * (p[x + V] - p[q + V]))) }
      }
    }
    this.cut = { key, g, lines: out };
    return out;
  }

  _setLevels(levels) { // the branching level of each vessel, in a picture that the shaders can look up
    const w = Math.min(4096, Math.max(1, levels.length)), h = Math.max(1, Math.ceil(levels.length / w)), all = new Uint32Array(w * h);
    all.set(levels);
    this.shared.levels.value?.dispose();
    this.shared.levels.value = Object.assign(new T.DataTexture(all, w, h, T.RedIntegerFormat, T.UnsignedIntType), { internalFormat: 'R32UI', needsUpdate: true });
  }
  // null, or { levels, arrows, arrowLevels, estimates, estimateLevels }
  setFlow(f) {
    for (const m of this.flowMeshes || []) { m.removeFromParent(); m.geometry.dispose() }
    this.flowMeshes = [];
    this._setLevels(f?.levels || new Uint32Array(1));
    if (f) for (const [name, at, level] of [['arrows', f.arrows, f.arrowLevels], ['estimates', f.estimates, f.estimateLevels]]) {
      const b = this.graph.box, least = Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]) * .004, out = [], lift = [], levels = [];
      for (let i = 0; i < level.length; i++) {
        const o = i * 8, r = at[o + 3], room = at[o + 7], wide = Math.min(Math.max(.7 * r, least), room * .25);
        if (wide < .5 * least) continue; // the vessel is too short for an arrow that can be seen
        out.push(at[o], at[o + 1], at[o + 2], wide, at[o + 4], at[o + 5], at[o + 6], wide * 2.8); lift.push(1.6 * r + wide); levels.push(level[i]);
      }
      if (!levels.length) continue;
      const cone = new T.ConeGeometry(1, 1, 14, 1), g = new T.InstancedBufferGeometry(), all = new T.InstancedInterleavedBuffer(new Float32Array(out), 8), n = new T.InstancedBufferAttribute(new Uint32Array(levels), 1);
      n.gpuType = T.IntType;
      g.setIndex(cone.index).setAttribute('position', cone.attributes.position).setAttribute('normal', cone.attributes.normal).setAttribute('a', new T.InterleavedBufferAttribute(all, 4, 0)).setAttribute('b', new T.InterleavedBufferAttribute(all, 4, 4)).setAttribute('level', n).setAttribute('lift', new T.InstancedBufferAttribute(new Float32Array(lift), 1));
      g.instanceCount = levels.length;
      const m = new T.Mesh(g, this.arrow[name]); m.frustumCulled = false; m.visible = !!this.arrowsOn; this.world.add(m); this.flowMeshes.push(m);
    }
    this.touch();
  }
  setArrows(on) { this.arrowsOn = on; for (const m of this.flowMeshes) m.visible = on; this.touch() }
  setMost(level) { this.shared.most.value = level; this.touch() } // vessels of later levels are grey
  replaceMarks(name, at) { // all marks of this kind, or none
    this.marks = (this.marks || []).filter(m => { if (m.name !== name) return true; m.removeFromParent(); m.geometry.dispose() });
    if (at.length && this.graph) this.addMarks(name, new Float32Array(at));
    this.setMarks(name, true);
  }
  place([x, y, z], w = this.box.clientWidth, h = this.box.clientHeight, pad = this.pad) { // where a point is on the screen, or null behind the viewer
    const p = new T.Vector3(x, y, z).applyMatrix4(this.camera.matrixWorldInverse), k = h / 2 / Math.tan(FOV / 2);
    return p.z < 0 ? [w / 2 - pad / 2 + k * p.x / -p.z, h / 2 - k * p.y / -p.z] : null;
  }
  scaleAt([x, y, z]) { const p = new T.Vector3(x, y, z).applyMatrix4(this.camera.matrixWorldInverse); return this.box.clientHeight / 2 / Math.tan(FOV / 2) / Math.max(1e-6, -p.z) } // screen pixels per length at this place
  ray(x, y) { // the line of sight under a point of the canvas: a place and a direction
    const ray = new T.Raycaster(); ray.setFromCamera(new T.Vector2(x / this.box.clientWidth * 2 - 1, 1 - y / this.box.clientHeight * 2), this.camera);
    return [...ray.ray.origin.toArray(), ...ray.ray.direction.toArray()];
  }
  get clip() { return [this.shared.clipMin.value.toArray(), this.shared.clipMax.value.toArray()] }
  goTo([x, y, z], radius) { this.focus.set(x, y, z); this.distance = Math.min(this.distance, Math.max(.12, 25 * radius / (this.size || 100))); this.touch() }

  setMarks(name, on) { for (const m of this.marks || []) if (m.name === name) m.visible = on; this.touch() }
  setColouring(name) { this.look.colouring.value = ['radius', 'vessel', 'part', 'one', 'level'].indexOf(name); this.touch() }
  setGraphShown(on) { this.showGraph = on; this.touch() }
  setChosen(id) { this.shared.chosen.value = id ?? 0xffffffff; this.touch() }

  // ---- view

  // the side of the volume that is on top, such as 'z-' for the first slice
  setTop(top) { if (top === this.above || !TOPS[top]) return; this.above = top; if (this.limits) this.reset() }

  // the box that holds everything, [x0, y0, z0, x1, y1, z1]
  setLimits(limits) { this.limits = limits; this.setClip([0, 0, 0, 1, 1, 1]); this.reset() }
  setClip(part) {
    const l = this.limits; if (!l) return;
    const at = (k, v, open) => part[k] === open ? (open ? 1e9 : -1e9) : l[k % 3] + v * (l[k % 3 + 3] - l[k % 3]);
    this.shared.clipMin.value.set(at(0, part[0], 0), at(1, part[1], 0), at(2, part[2], 0));
    this.shared.clipMax.value.set(at(3, part[3], 1), at(4, part[4], 1), at(5, part[5], 1));
    this.touch();
  }
  reset() {
    const l = this.limits; if (!l) return;
    this.focus.set((l[0] + l[3]) / 2, (l[1] + l[4]) / 2, (l[2] + l[5]) / 2);
    this.size = Math.hypot(l[3] - l[0], l[4] - l[1], l[5] - l[2]);
    Object.assign(this, { yaw: .6, pitch: .35, distance: 1 });
    this.resize();
  }
  frame(b) { // look at one part, [x0, y0, z0, x1, y1, z1]
    this.focus.set((b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2);
    this.distance = Math.min(1, Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]) / (this.size || 1)); this.touch();
  }
  zoom(by) { this.distance = Math.max(.004, Math.min(4, this.distance * by)); this.touch() }
  touch() { this.dirty = true }
  setPad(right, left = 0) { this.pad = right - left; this.touch() } // pixels that are covered at the sides
  setBack(name) { // black or white
    this.shared.back.value.set(...BACK[name]); this.volumeMaterial.uniforms.ink.value.set(...name === 'white' ? [.22, .27, .36] : [.88, .94, 1]);
    for (const [kind, c] of Object.entries(MARKS[name])) this.dots[kind].uniforms.solid.value.copy(rgb(c));
    this.arrow.arrows.uniforms.solid.value.set(...name === 'white' ? [.1, .11, .14] : [1, 1, 1]);
    this.shared.rest.value.set(...name === 'white' ? [.78, .8, .84] : [.3, .32, .37]);
    this.touch();
  }
  get perLength() { return 1 / (this._pixel() * this.reach * this.distance) } // screen pixels per length, in the middle of the view

  resize() {
    const w = this.box.clientWidth, h = this.box.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(ratio); this.renderer.setSize(w, h);
    this.graphTarget.setSize(Math.round(w * ratio), Math.round(h * ratio));
    this.volumeTarget.setSize(Math.round(w * ratio), Math.round(h * ratio));
    this.still.setSize(Math.round(w * ratio), Math.round(h * ratio));
    this.camera.aspect = w / h;
    this.reach = (this.size || 100) * 1.45 / Math.min(1, w / h);
    this.touch();
  }
  _pixel() { return 2 * Math.tan(FOV / 2) / Math.max(1, this.box.clientHeight) }

  _place() {
    const { camera, focus } = this, c = Math.cos(this.pitch), far = this.reach * this.distance, size = this.size || 100;
    const [up, front] = TOPS[this.above].map(v => new T.Vector3(...v)), side = up.clone().cross(front);
    camera.up.copy(up);
    camera.position.set(0, 0, 0).addScaledVector(side, Math.sin(this.yaw) * c).addScaledVector(up, Math.sin(this.pitch)).addScaledVector(front, Math.cos(this.yaw) * c).multiplyScalar(far).add(focus);
    camera.lookAt(focus);
    const middle = this.limits ? new T.Vector3((this.limits[0] + this.limits[3]) / 2, (this.limits[1] + this.limits[4]) / 2, (this.limits[2] + this.limits[5]) / 2) : focus;
    const away = camera.position.distanceTo(middle);
    camera.near = Math.max(away - size * .55, far * .02, .2); camera.far = away + size * .6 + 1;
    this._aim(0, 0); camera.updateMatrixWorld();
    this.shared.fade.value.set(Math.max(0, away - size * .5), away + size * .5);
  }

  _aim(x, y) { // move the picture by parts of a pixel, and to the middle of what a panel leaves free
    const w = this.graphTarget.width, h = this.graphTarget.height;
    this.camera.setViewOffset(w, h, x + this.pad / 2 * w / this.box.clientWidth, y, w, h);
  }

  _frame(now) {
    const moving = now - (this.acted || -1e9) < 180;
    if (!this.box.clientWidth || this.gl.isContextLost()) return;
    if (!this.dirty && !(this.rough && !moving)) {
      this.last = 0;
      if (this.drew) { this.cost = now - this.drew; this.drew = 0; return }
      if (this.canAdd && this.stills && this.stills < STILL && this.cost < 700 && now - this.shownAt > 1.5 * this.cost) { this._add(); this.drew = this.shownAt = now }
      return;
    }
    if (this.drew) { this.cost = now - this.drew; this.drew = 0 } // how long the last picture held up the browser
    const filling = !moving && (this.wallsComing > 0 || this.layer && (this.loading > 0 || this.missing.length > 0));
    if (filling) { // pieces of the picture are arriving: leave time between the pictures
      if (now - this.shownAt < Math.max(150, 3 * this.cost)) return;
      if (this.cost > 60) this.sharp = Math.max(.2, this.sharp * .75);
    }
    if (moving && this.last) { // draw the volume with fewer rays when this computer cannot keep up
      this.gaps.push(now - this.last);
      if (this.gaps.length >= 8) {
        const gap = this.gaps.sort((a, b) => a - b)[4]; this.gaps = [];
        if (gap > 30) this.sharp = Math.max(.2, this.sharp * .75); else if (gap < 19) this.sharp = Math.min(1, this.sharp * 1.15);
        this.onRate?.(1000 / gap);
      }
    }
    this.last = moving ? now : 0; this.dirty = false; this.rough = moving || filling;
    this._place();
    if (this.layer && (now - (this.chose || 0) > 120 || !moving)) { this.chose = now; if (this.slotOf.size) this._choose(); this._load() }
    if (this.graph && (now - (this.chosen || 0) > 200 || !moving)) { this.chosen = now; this._chooseWalls() }
    this.draw(this.rough ? this.sharp : 1, this.rough ? 1.5 : 1);
    this.stills = this.rough ? 0 : 1; this.onView?.();
    this.drew = this.shownAt = now;
  }

  _add() { // one more picture of a still view, moved by part of a pixel
    const n = this.stills, R = this.renderer, at = (i, b) => { let f = 1, r = 0; for (; i; i = Math.floor(i / b)) { f /= b; r += f * (i % b) } return r - .5 };
    const put = (material, target) => { this.sheet.material = material; R.setRenderTarget(target); R.render(this.sheetScene, this.camera) };
    if (n === 1) { this._one(0, 1); put(this.addMaterial, this.still) }
    this._aim(at(n, 2), at(n, 3));
    this._one(n, 1 / (n + 1)); put(this.addMaterial, this.still);
    this._aim(0, 0);
    put(this.copyMaterial, null);
    this.stills = n + 1;
  }
  _one(n, share) { const m = this.mixMaterial.uniforms; m.shadows.value = 1; m.seed.value = this.volumeMaterial.uniforms.seed.value = n * 1.7; m.share.value = share; this._layers(1, 1) }

  draw(sharp = 1, step = 1) {
    this.mixMaterial.uniforms.share.value = 1;
    this.mixMaterial.uniforms.shadows.value = sharp < .8 ? 0 : 1; // the first thing to leave out on a slow computer
    this._layers(sharp, step);
    this.sheet.material = this.mixMaterial; this.renderer.setRenderTarget(null); this.renderer.render(this.sheetScene, this.camera);
  }
  _layers(sharp, step) { // the graph and the volume, each in its own picture
    const { renderer: R, camera } = this, pixel = this._pixel(), ratio = R.getPixelRatio();
    this.shared.pixel.value = (this.style === 'lines' ? 1.1 : .6) * pixel;
    for (const m of Object.values(this.dots)) m.uniforms.pixel.value = (m === this.dots.nodes ? 2.6 : m === this.dots.target ? 9 : [this.dots.source, this.dots.sink, this.dots.unsure].includes(m) ? 6 : 3) * pixel;
    const simple = this.drawnSet?.fine.length / 8 > FEW_LINKS, thin = this.style === 'lines';
    for (const p of this.pieces || []) {
      const one = 1 / (Math.max(1, p.box.distanceToPoint(camera.position)) * pixel); // screen pixels per length
      const far = simple && p.step * one < 2.5;
      const wall = this.style === 'smooth' && this.walls.get(p.tile);
      if (wall?.mesh) wall.mesh.visible = p.widest * one > 1.5;
      const tubes = !wall || !!wall.mesh && !wall.mesh.visible;
      for (const [m, on] of [[p.fine, !far], [p.coarse, far]]) if (m) { m.visible = on && tubes; m.material = !thin && p.widest * one > 4 ? this.round : this.flat }
    }
    this.world.visible = this.showGraph && !!this.graph;
    R.setRenderTarget(this.graphTarget); R.setClearColor(new T.Color().setRGB(...this.shared.back.value.toArray(), T.LinearSRGBColorSpace), 1); R.clear(); R.render(this.world, camera);
    const { layer } = this;
    if (layer) {
      const u = this.volumeMaterial.uniforms, w = this.graphTarget.width, h = this.graphTarget.height;
      const eye = camera.position.toArray().map((v, k) => (v - layer.origin[k]) / layer.side[k] + .5);
      u.eye.value.set(...eye); u.stepSize.value = step;
      const view = new T.Matrix4().extractRotation(camera.matrixWorld);
      u.unproject.value.multiplyMatrices(view, camera.projectionMatrixInverse);
      const lo = this.shared.clipMin.value.toArray(), hi = this.shared.clipMax.value.toArray();
      u.low.value.set(...lo.map((v, k) => Math.max(0, (v - layer.origin[k]) / layer.side[k] + .5)));
      u.high.value.set(...hi.map((v, k) => Math.min(layer.dims[0][k], (v - layer.origin[k]) / layer.side[k] + .5)));
      const W = Math.max(1, Math.round(w * sharp)), H = Math.max(1, Math.round(h * sharp));
      if (this.volumeTarget.width !== W || this.volumeTarget.height !== H) this.volumeTarget.setSize(W, H);
      this.sheet.material = this.volumeMaterial; R.setRenderTarget(this.volumeTarget); R.render(this.sheetScene, camera);
    }
    const u = this.mixMaterial.uniforms;
    u.withVolume.value = layer ? 1 : 0; u.planes.value.set(camera.near, camera.far); u.texel.value.set(1 / this.graphTarget.width, 1 / this.graphTarget.height);
  }

  async picture(times = 1) { // a canvas with the view, this many times larger than on the screen
    const { renderer: R, box } = this, w = box.clientWidth, h = box.clientHeight, most = Math.min(8192, this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE));
    const ratio = Math.min(times * Math.min(devicePixelRatio || 1, 2), most / w, most / h), W = Math.round(w * ratio), H = Math.round(h * ratio);
    const { pad } = this; this.pad = 0; this._place(); this._chooseWalls();
    for (let i = 0; i < 100 && (this.wallsComing || this.loading); i++) await new Promise(r => setTimeout(r, 100));
    R.setPixelRatio(1); R.setSize(W, H, false);
    for (const t of [this.graphTarget, this.volumeTarget, this.still]) t.setSize(W, H);
    this._place();
    const many = this.cost > 700 ? 2 : STILL;       // without a graphics card each one takes seconds
    if (this.canAdd) for (this.stills = 1; this.stills < many;) this._add(); else this.draw();
    const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').drawImage(R.domElement, 0, 0);
    this.pad = pad; this.resize();
    return c;
  }

  pick(x, y) { // the vessel under a point of the canvas
    const g = this.graph; if (!g || !this.showGraph) return null;
    const ray = new T.Raycaster(); ray.setFromCamera(new T.Vector2(x / this.box.clientWidth * 2 - 1, 1 - y / this.box.clientHeight * 2), this.camera);
    const [ox, oy, oz] = ray.ray.origin.toArray(), [dx, dy, dz] = ray.ray.direction.toArray(), L = this.drawnSet?.fine, ids = this.drawnSet?.fineIds, slack = this._pixel() * 4;
    const lo = this.shared.clipMin.value, hi = this.shared.clipMax.value, box = new T.Box3(), hitAt = new T.Vector3();
    let best = Infinity, found = null;
    if (!L) return null;
    for (const [start, count, , , x0, y0, z0, x1, y1, z1] of this.drawnSet.blocks) {
      if (!count) continue;
      box.min.set(x0, y0, z0); box.max.set(x1, y1, z1); box.expandByScalar(slack * box.distanceToPoint(this.camera.position) + 1);
      if (!ray.ray.intersectBox(box, hitAt) && !box.containsPoint(ray.ray.origin)) continue;
      for (let i = start, o = start * 8; i < start + count; i++, o += 8) {
        // nearest points of the ray and the link
        const ax = L[o] - ox, ay = L[o + 1] - oy, az = L[o + 2] - oz, ux = L[o + 4] - L[o], uy = L[o + 5] - L[o + 1], uz = L[o + 6] - L[o + 2];
        const uu = ux * ux + uy * uy + uz * uz, ud = ux * dx + uy * dy + uz * dz, au = ax * ux + ay * uy + az * uz, ad = ax * dx + ay * dy + az * dz, den = uu - ud * ud;
        const s = den > 1e-9 ? Math.max(0, Math.min(1, (ud * ad - au) / den)) : 0, t = ad + s * ud;
        if (t <= 0 || t >= best) continue;
        const px = ax + s * ux - t * dx, py = ay + s * uy - t * dy, pz = az + s * uz - t * dz, r = Math.max(L[o + 3] + s * (L[o + 7] - L[o + 3]), slack * t);
        if (px * px + py * py + pz * pz > r * r) continue;
        const mx = (L[o] + L[o + 4]) / 2, my = (L[o + 1] + L[o + 5]) / 2, mz = (L[o + 2] + L[o + 6]) / 2;
        if (mx < lo.x || my < lo.y || mz < lo.z || mx > hi.x || my > hi.y || mz > hi.z) continue;
        best = t; found = { vessel: ids[i * 2], part: ids[i * 2 + 1] };
      }
    }
    if (found) found.point = [ox + dx * best, oy + dy * best, oz + dz * best];
    return found;
  }

  _listen() {
    const el = this.renderer.domElement, down = new Map();
    let moved = 0;
    const act = () => { this.acted = performance.now(); this.touch() };
    const slide = (dx, dy) => {
      const k = this._pixel() * this.reach * this.distance, x = new T.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0), y = new T.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 1);
      this.focus.addScaledVector(x, -dx * k).addScaledVector(y, dy * k);
    };
    el.tabIndex = 0;
    el.setAttribute('aria-label', '3D view. Arrow keys turn it, plus and minus zoom.');
    const at = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] };
    // a tool can take a drag that begins on a vessel; until it has decided, the view stays still
    el.addEventListener('pointerdown', e => {
      el.setPointerCapture(e.pointerId); down.set(e.pointerId, [e.clientX, e.clientY]); if (down.size === 1) moved = 0; this.drag = true;
      if (down.size === 1 && this.tool?.begin && e.button === 0 && !e.shiftKey) { const mine = this.grab = { sure: false }; this.tool.begin(at(e)).then(yes => { if (yes) mine.sure = true; else if (this.grab === mine) this.grab = null }) }
      else if (this.grab) { this.tool?.cancel?.(); this.grab = null }
    });
    el.addEventListener('pointerleave', () => this.tool?.hover?.(null));
    el.addEventListener('pointermove', e => {
      const p = down.get(e.pointerId); if (!p) { this.tool?.hover?.(at(e)); return }
      if (this.grab) { moved += Math.abs(e.clientX - p[0]) + Math.abs(e.clientY - p[1]); down.set(e.pointerId, [e.clientX, e.clientY]); this.tool.move(at(e)); return }
      const dx = e.clientX - p[0], dy = e.clientY - p[1];
      moved += Math.abs(dx) + Math.abs(dy);
      if (down.size === 2) {
        const o = [...down].find(([id]) => id !== e.pointerId)[1];
        this.zoom(Math.max(10, Math.hypot(p[0] - o[0], p[1] - o[1])) / Math.max(10, Math.hypot(e.clientX - o[0], e.clientY - o[1]))); slide(dx / 2, dy / 2);
      } else if (e.shiftKey || e.buttons & 6) slide(dx, dy);
      else { this.yaw -= dx * .006; this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * .006)) }
      down.set(e.pointerId, [e.clientX, e.clientY]); act();
    });
    const up = e => { if (!down.delete(e.pointerId)) return; this.drag = down.size > 0; this.touch(); if (this.grab) { this.grab = null; if (e.type === 'pointerup') this.tool?.end?.(at(e)); else this.tool?.cancel?.(); return } if (e.type === 'pointerup' && moved < 5 && !down.size && e.button === 0) { const r = el.getBoundingClientRect(); this.onPick?.(this.pick(e.clientX - r.left, e.clientY - r.top), [e.clientX - r.left, e.clientY - r.top]) } };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
    el.addEventListener('contextmenu', e => e.preventDefault());
    el.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY * (e.deltaMode ? 20 : 1))) * .003)); act() }, { passive: false });
    el.addEventListener('dblclick', e => { const r = el.getBoundingClientRect(), hit = !this.tool && this.pick(e.clientX - r.left, e.clientY - r.top); if (hit) { this.focus.set(...hit.point); this.zoom(.5) } });
    el.addEventListener('keydown', e => {
      const go = { ArrowLeft: () => this.yaw -= .1, ArrowRight: () => this.yaw += .1, ArrowUp: () => this.pitch = Math.min(1.5, this.pitch + .1), ArrowDown: () => this.pitch = Math.max(-1.5, this.pitch - .1), '+': () => this.zoom(.8), '=': () => this.zoom(.8), '-': () => this.zoom(1.25) }[e.key];
      if (go) { e.preventDefault(); go(); act() }
    });
  }
}
