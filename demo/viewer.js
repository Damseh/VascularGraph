// The VascGraph demo: one scan at a time, from the raw image to the 3D model. Plain three.js, no other scripts.
import * as T from './three.module.min.js';

T.ColorManagement.enabled = false;
const $ = (s) => document.querySelector(s);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (x) => ((x = clamp(x)), x * x * (3 - 2 * x));
const between = (x, a, b) => ease((x - a) / (b - a));

// ---------------------------------------------------------------- reading a packed result
async function read(url) {
  const got = await fetch(url);
  if (!got.ok) throw new Error(`${url}: ${got.status}`);
  const all = await new Response(got.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const n = new DataView(all).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(all, 4, n)));
  const part = (k, Kind = Uint8Array) => {
    const p = head.parts[k];
    return p && new Kind(all.slice(4 + n + p.at, 4 + n + p.at + p.bytes));
  };
  return { head, part };
}
const columns = (a, d) => {
  const n = a.length / d, out = new a.constructor(a.length);
  for (let k = 0; k < d; k++) for (let i = 0; i < n; i++) out[d * i + k] = a[k * n + i];
  return out;
};
const undelta = (b) => {
  const n = b.length / 4, out = new Uint32Array(n);
  let v = 0;
  for (let i = 0; i < n; i++) {
    const z = b[i] + b[n + i] * 256 + b[2 * n + i] * 65536 + b[3 * n + i] * 16777216;
    v += z % 2 ? -(z + 1) / 2 : z / 2;
    out[i] = v;
  }
  return out;
};

// ---------------------------------------------------------------- shaders
const LIGHT = `
vec3 shade(vec3 base, vec3 n, vec3 v, float depth) {
  vec3 key = normalize(vec3(.45, .75, .6)), fill = normalize(vec3(-.7, -.1, .5));
  float d = max(dot(n, key), 0.), f = max(dot(n, fill), 0.);
  float s = pow(max(dot(n, normalize(key + v)), 0.), 48.);
  float rim = pow(1. - max(dot(n, v), 0.), 3.);
  vec3 c = base * (.20 + .80 * d + .22 * f) + vec3(1., .96, .92) * s * .38 + base * rim * .45;
  return mix(c, vec3(.043, .063, .125), clamp(depth, 0., 1.) * .5);
}`;
const volumeMaterial = () => new T.ShaderMaterial({
  glslVersion: T.GLSL3, side: T.BackSide, transparent: true, depthTest: false, depthWrite: false,
  uniforms: { raw: { value: null }, map: { value: null }, box: { value: new T.Vector3() }, eye: { value: new T.Vector3() }, view: { value: new T.Matrix3() },
    showRaw: { value: 0 }, showMap: { value: 0 }, strip: { value: 0 }, dark: { value: 0 }, grain: { value: 1 }, colour: { value: new T.Color() }, steps: { value: 260 }, size: { value: new T.Vector3() }, away: { value: 1 }, reach: { value: 1 } },
  vertexShader: `out vec3 at; uniform vec3 box; void main() { at = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
  fragmentShader: `precision highp float; precision highp sampler3D;
in vec3 at; out vec4 colourOut;
uniform sampler3D raw, map; uniform vec3 box, eye, colour, size; uniform mat3 view;
uniform float showRaw, showMap, strip, steps, away, reach, dark, grain;
${LIGHT}
float vessel(vec3 p) { vec2 m = texture(map, p).rg; return max(m.r, m.g * (1. - strip)); }
void main() {
  vec3 dir = normalize(at - eye), a = (-.5 * box - eye) / dir, b = (.5 * box - eye) / dir;
  vec3 lo = min(a, b), hi = max(a, b);
  float t0 = max(max(max(lo.x, lo.y), lo.z), 0.), t1 = min(min(hi.x, hi.y), hi.z);
  if (t1 <= t0) discard;
  float dt = length(box) / steps, best = 0., sum = 0., hit = -1.;
  float t = t0 + dt * grain * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float skin = -1., low = 1.;
  for (int i = 0; i < 700 && t < t1; i++, t += dt) {
    vec3 p = (eye + dir * t) / box + .5;
    if (showRaw > 0.) {
      float v = texture(raw, p).r;
      if (dark > 0.) { if (skin < 0. && v > .05) skin = t; if (skin > 0. && t < skin + dark && v > .05) low = min(low, v); if (skin > 0. && t > skin + dark && showMap <= 0.) break; }
      else { best = max(best, v); sum += v * dt; }
    }
    if (showMap > 0. && hit < 0. && vessel(p) > .42) { hit = t; if (showRaw <= 0.) break; }
  }
  float g = pow(best, 1.35) * .92 + sum / length(box) * .5;
  vec4 c = vec4(vec3(.80, .90, 1.) * g, clamp(g * 1.4, 0., 1.)) * showRaw;
  if (dark > 0.) c = skin > 0. ? vec4(vec3(.80, .90, 1.) * pow(low, 1.25) * 1.2, 1.) * showRaw : vec4(0.);
  if (hit > 0.) {
    float l = hit - dt, h = hit;
    for (int i = 0; i < 5; i++) { float m = .5 * (l + h); if (vessel((eye + dir * m) / box + .5) > .42) h = m; else l = m; }
    vec3 p = (eye + dir * h) / box + .5, e = 1.1 / size;
    vec3 n = -vec3(vessel(p + vec3(e.x, 0, 0)) - vessel(p - vec3(e.x, 0, 0)), vessel(p + vec3(0, e.y, 0)) - vessel(p - vec3(0, e.y, 0)), vessel(p + vec3(0, 0, e.z)) - vessel(p - vec3(0, 0, e.z))) / (box * e);
    n = normalize(view * n + vec3(0, 0, 1e-5));
    vec2 k = texture(map, p).rg;
    vec3 base = k.g > k.r ? vec3(.50, .56, .66) : colour;
    float fade = k.g > k.r ? showMap * (1. - strip) : showMap;
    vec3 s = shade(base, n, vec3(0, 0, 1), (h - away) / reach + .5);
    c = mix(c, vec4(s, 1.), fade);
  }
  colourOut = c;
}`,
});
const wallMaterial = () => new T.ShaderMaterial({
  glslVersion: T.GLSL3, side: T.DoubleSide,
  uniforms: { grow: { value: 0 }, low: { value: new T.Vector3() }, span: { value: new T.Vector3() }, rmax: { value: 1 }, thinColour: { value: new T.Color() }, thickColour: { value: new T.Color() }, graphColour: { value: new T.Color('#8fd0ff') },
    ramp: { value: 0 }, r0: { value: 0 }, r1: { value: 1 }, away: { value: 1 }, reach: { value: 1 }, show: { value: 1 }, blood: { value: 0 }, time: { value: 0 }, wave: { value: 1 }, tall: { value: 1 } },
  vertexShader: `const vec3 TONES[8] = vec3[8](vec3(0.18, 0.53, 0.92), vec3(0.91, 0.39, 0.11), vec3(0.03, 0.64, 0.51), vec3(0.82, 0.55, 0.00), vec3(0.88, 0.31, 0.54), vec3(0.07, 0.65, 0.16), vec3(0.62, 0.51, 0.95), vec3(0.93, 0.38, 0.38));
in float radius, level, phase; out vec4 tone; out float run; uniform vec3 low, span; uniform float grow, rmax, r0, r1, show; out vec3 n; out vec3 seen; out float t;
void main() {
  float r = radius * rmax; vec3 m = normalize(normal); tone = level > .5 ? vec4(TONES[int(level + .5) - 1], 1.) : vec4(.30, .33, .40, 0.); run = phase;
  float want = show * r * grow;
  vec4 p = modelViewMatrix * vec4(low + position * span - m * (r - want), 1.);
  n = normalMatrix * m; seen = p.xyz; t = clamp((sqrt(r) - sqrt(r0)) / (sqrt(r1) - sqrt(r0)), 0., 1.);
  gl_Position = projectionMatrix * p;
}`,
  fragmentShader: `precision highp float; in vec3 n; in vec3 seen; in float t; in vec4 tone; in float run; out vec4 colourOut;
uniform vec3 thinColour, thickColour, graphColour; uniform float blood, time, wave, tall, ramp, grow, away, reach, show;
${LIGHT}
vec3 five(float x) { vec3 c[5] = vec3[5](vec3(.36,.38,.84), vec3(.22,.58,.79), vec3(.18,.72,.60), vec3(.58,.84,.35), vec3(.99,.89,.23)); x *= 4.; int i = int(min(floor(x), 3.)); return mix(c[i], c[i + 1], x - float(i)); }
void main() {
  if (show < .01) discard;
  vec3 v = normalize(-seen), m = normalize(n); if (dot(m, v) < 0.) m = -m;
  vec3 base = mix(mix(thinColour, thickColour, t), five(t), ramp);
  base = mix(graphColour, base, smoothstep(.0, .5, grow));
  if (blood > 0.) {
    // where two vessels meet, the place along the flow jumps, so the light is left out there
    float jump = length(vec2(dFdx(run), dFdy(run))) * tall / max(max(length(dFdx(seen)), length(dFdy(seen))), 1e-7), w = fract(run * wave - time);
    float light = tone.a * (1. - smoothstep(1.6, 2.6, jump)) * smoothstep(.55, .97, w) * (1. - smoothstep(.97, 1., w));
    base = mix(base, tone.rgb * (.72 + .5 * light) + vec3(.55) * light * light, blood);
  }
  colourOut = vec4(shade(base, m, v, (length(seen) - away) / reach + .5), 1.);
}`,
});
const dotMaterial = () => new T.ShaderMaterial({
  glslVersion: T.GLSL3, transparent: true,
  uniforms: { low: { value: new T.Vector3() }, span: { value: new T.Vector3() }, big: { value: 1 }, height: { value: 1 }, show: { value: 0 }, away: { value: 1 }, reach: { value: 1 } },
  vertexShader: `in float degree; uniform vec3 low, span; uniform float big, height, show; out float k; out float far; uniform float away, reach;
void main() { vec4 p = modelViewMatrix * vec4(low + position * span, 1.); k = degree; far = (length(p.xyz) - away) / reach + .5;
  p.xyz += normalize(-p.xyz) * big; gl_Position = projectionMatrix * p;
  gl_PointSize = show * height * projectionMatrix[1][1] * big * (degree > 2.5 ? 2.1 : .95) / gl_Position.w; }`,
  fragmentShader: `precision highp float; in float k; in float far; out vec4 colourOut; uniform float show;
void main() { vec2 q = gl_PointCoord * 2. - 1.; float d = dot(q, q); if (d > 1. || show < .01) discard;
  vec3 c = k > 2.5 ? vec3(1., .71, .33) : vec3(.93, .97, 1.);
  c *= .55 + .45 * sqrt(1. - d); colourOut = vec4(mix(c, vec3(.043, .063, .125), clamp(far, 0., 1.) * .42), 1.); }`,
});
const linkMaterial = () => new T.ShaderMaterial({
  glslVersion: T.GLSL3, side: T.DoubleSide,
  uniforms: { low: { value: new T.Vector3() }, span: { value: new T.Vector3() }, wide: { value: 1 }, show: { value: 0 }, away: { value: 1 }, reach: { value: 1 } },
  vertexShader: `in vec3 other; in float side; uniform vec3 low, span; uniform float wide, show, away, reach; out float k; out float far;
void main() { vec4 p = modelViewMatrix * vec4(low + position * span, 1.), q = modelViewMatrix * vec4(low + other * span, 1.);
  vec3 a = cross(normalize(p.xyz), q.xyz - p.xyz); a = length(a) > 1e-9 ? normalize(a) : vec3(0.);
  far = (length(p.xyz) - away) / reach + .5; k = side; p.xyz += a * abs(side) * sign(side) * wide * show; gl_Position = projectionMatrix * p; }`,
  fragmentShader: `precision highp float; in float k; in float far; out vec4 colourOut;
void main() { vec3 c = vec3(.56, .82, 1.) * (.55 + .45 * sqrt(max(0., 1. - k * k))); colourOut = vec4(mix(c, vec3(.043, .063, .125), clamp(far, 0., 1.) * .42), 1.); }`,
});
const cloudMaterial = () => new T.ShaderMaterial({
  glslVersion: T.GLSL3, transparent: true,
  uniforms: { mix1: { value: 0 }, big: { value: 1 }, height: { value: 1 }, show: { value: 1 }, away: { value: 1 }, reach: { value: 1 }, low: { value: new T.Vector3() }, span: { value: new T.Vector3() } },
  vertexShader: `in vec3 next; in float deep; uniform vec3 low, span; uniform float mix1, big, height, show, away, reach; out float k; out float far;
void main() { vec4 p = modelViewMatrix * vec4(low + mix(position, next, mix1) * span, 1.); k = deep; far = (length(p.xyz) - away) / reach + .5; gl_Position = projectionMatrix * p; gl_PointSize = show * height * projectionMatrix[1][1] * big / gl_Position.w; }`,
  fragmentShader: `precision highp float; in float k; in float far; out vec4 colourOut; uniform float show;
void main() { vec2 q = gl_PointCoord * 2. - 1.; float d = dot(q, q); if (d > 1. || show < .01) discard;
  vec3 c = mix(vec3(1., .52, .42), vec3(1., .86, .55), k) * (.5 + .5 * sqrt(1. - d));
  colourOut = vec4(mix(c, vec3(.043, .063, .125), clamp(far, 0., 1.) * .7), 1.); }`,
});

// ---------------------------------------------------------------- the scene
const canvas = $('canvas');
const renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.outputColorSpace = T.LinearSRGBColorSpace;
renderer.setClearColor('#0b1020');
const scene = new T.Scene(), camera = new T.PerspectiveCamera(30, 1, .01, 100), world = new T.Group();
scene.add(world);
const view = { turn: .5, tilt: .32, zoom: 1, x: 0, y: 0 };
const state = { stage: 0, target: 0, ramp: 0, strip: 0, wantStrip: 0, auto: true, play: true, hold: 0, sample: null };
let now = null, quality = 1;

function build({ head, part }) {
  const g = new T.Group(), size = new T.Vector3(...head.box), scale = 2 / size.length();
  const centre = new T.Vector3(...head.origin).addScaledVector(size, .5);
  const inner = new T.Group();
  inner.position.copy(centre).negate();
  const turned = new T.Group();
  turned.scale.setScalar(scale);
  turned.rotation.set(...(head.pose || [0, 0, 0]));
  turned.add(inner);
  g.add(turned);
  const out = { group: g, head, scale, turned, inner };
  if (head.parts.map) {
    const [dz, dy, dx] = head.parts.map.shape;
    const texture = (data, [z, y, x], format) => {
      const t = new T.Data3DTexture(data, x, y, z);
      Object.assign(t, { format, type: T.UnsignedByteType, minFilter: T.LinearFilter, magFilter: T.LinearFilter, unpackAlignment: 1, needsUpdate: true });
      return t;
    };
    const kept = part('map'), gone = part('outside'), both = new Uint8Array(kept.length * 2);
    for (let i = 0; i < kept.length; i++) (both[2 * i] = kept[i]), (both[2 * i + 1] = gone ? gone[i] : 0);
    const vm = (out.volume = volumeMaterial()), u = vm.uniforms;
    if (part('raw')) u.raw.value = texture(part('raw'), head.parts.raw.shape, T.RedFormat);
    u.map.value = texture(both, head.parts.map.shape, T.RGFormat);
    u.size.value.set(dx, dy, dz);
    u.box.value.copy(size);
    u.colour.value.set(head.colours[1]);
    u.dark.value = head.dark || 0;
    const box = (out.box = new T.Mesh(new T.BoxGeometry(size.x, size.y, size.z), vm));
    box.position.copy(centre);
    box.renderOrder = -1;
    inner.add(box);
  }
  // Some scans may not be passed on, so their first two stages are still pictures taken from the start view.
  out.pictures = (head.pictures || []).map((src) => Object.assign(new Image(), { src, alt: '', className: 'picture' }));

  const low = new T.Vector3(...head.low), span = new T.Vector3(...head.high).sub(low);
  const place = (m) => (m.uniforms.low.value.copy(low), m.uniforms.span.value.copy(span), m);
  const walls = new T.BufferGeometry();
  walls.setAttribute('position', new T.BufferAttribute(columns(part('points', Uint16Array), 3), 3, true));
  walls.setAttribute('normal', new T.BufferAttribute(columns(part('normals', Int8Array), 3), 3, true));
  walls.setAttribute('radius', new T.BufferAttribute(part('radii', Uint16Array), 1, true));
  const count = walls.attributes.radius.count;
  walls.setAttribute('level', new T.BufferAttribute(part('level') || new Uint8Array(count), 1));
  walls.setAttribute('phase', new T.BufferAttribute(part('phase', Uint16Array) || new Uint16Array(count), 1, true));
  walls.setIndex(new T.BufferAttribute(undelta(part('triangles')), 1));
  const wm = (out.walls = place(wallMaterial())).uniforms, [r0, , r1] = head.facts.radius;
  wm.rmax.value = head.radius, wm.r0.value = r0, wm.r1.value = r1;
  wm.thinColour.value.set(head.colours[0]), wm.thickColour.value.set(head.colours[2]);
  out.thin = head.thin || size.length() * .0011;
  const wallsMesh = (out.wallsMesh = new T.Mesh(walls, out.walls));
  if (head.blood) {
    wm.tall.value = head.blood.top * scale;
    wm.wave.value = head.blood.top / (size.length() * (head.wave || .09));
  }
  const dots = new T.BufferGeometry(), at = columns(part('nodes', Uint16Array), 3);
  const ends = undelta(part('links')), links = new T.BufferGeometry(), m = ends.length / 2;
  const here = new Uint16Array(m * 12), there = new Uint16Array(m * 12), side = new Float32Array(m * 4), quads = new Uint32Array(m * 6);
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < 4; k++) {
      const a = 3 * ends[2 * i + (k >> 1)], b = 3 * ends[2 * i + 1 - (k >> 1)];
      for (let e = 0; e < 3; e++) (here[12 * i + 3 * k + e] = at[a + e]), (there[12 * i + 3 * k + e] = at[b + e]);
      side[4 * i + k] = (k % 2 ? 1 : -1) * (k >> 1 ? -1 : 1);
    }
    quads.set([0, 1, 2, 2, 1, 3].map((k) => 4 * i + k), 6 * i);
  }
  links.setAttribute('position', new T.BufferAttribute(here, 3, true)), links.setAttribute('other', new T.BufferAttribute(there, 3, true));
  links.setAttribute('side', new T.BufferAttribute(side, 1)), links.setIndex(new T.BufferAttribute(quads, 1));
  out.links = place(linkMaterial()), (out.links.uniforms.wide.value = out.thin * scale);
  out.linksMesh = new T.Mesh(links, out.links);
  dots.setAttribute('position', new T.BufferAttribute(at, 3, true));
  dots.setAttribute('degree', new T.BufferAttribute(Float32Array.from(part('degree')), 1));
  out.dots = place(dotMaterial());
  out.dots.uniforms.big.value = out.thin * 2.1 * scale;
  out.dotsMesh = new T.Points(dots, out.dots);
  for (const m of [wallsMesh, out.linksMesh, out.dotsMesh]) (m.frustumCulled = false), inner.add(m);

  if (head.flow) {
    const n = head.flow.nodes, s = head.flow.steps, f = part('flow', Uint16Array);
    out.steps = Array.from({ length: s }, (_, k) => columns(f.subarray(3 * n * k, 3 * n * (k + 1)), 3));
    const c = (out.cloudGeometry = new T.BufferGeometry());
    c.setAttribute('position', new T.BufferAttribute(out.steps[0].slice(), 3, true));
    c.setAttribute('next', new T.BufferAttribute(out.steps[1].slice(), 3, true));
    c.setAttribute('deep', new T.BufferAttribute(part('deep'), 1, true));
    out.cloud = cloudMaterial();
    out.cloud.uniforms.span.value.setScalar(1).copy(size), out.cloud.uniforms.low.value.set(...head.origin);
    out.cloud.uniforms.big.value = head.flow.dot * scale;
    out.cloudMesh = new T.Points(c, out.cloud);
    out.cloudMesh.frustumCulled = false;
    inner.add(out.cloudMesh);
    out.step = -1;
  }
  return out;
}
function setFlow(x) {
  const k = Math.min(Math.floor(x), now.steps.length - 2);
  if (k !== now.step) {
    now.step = k;
    for (const [name, j] of [['position', k], ['next', k + 1]]) {
      const a = now.cloudGeometry.attributes[name];
      a.array.set(now.steps[j]), (a.needsUpdate = true);
    }
  }
  now.cloud.uniforms.mix1.value = x - k;
}

// The state of the picture for a stage between 0 and 3, or 4 when the result has blood flow.
function pose() {
  const s = state.stage, v = now.volume?.uniforms, w = now.walls.uniforms, d = now.dots.uniforms;
  let raw, map, thin, grow, dots;
  if (now.steps) {
    raw = 0;
    map = 1 - between(s, .25, .8);
    const cloud = between(s, .1, .6) * (1 - between(s, 2, 2.35));
    now.cloud.uniforms.show.value = cloud * (1 - .45 * between(s, 1, 2));
    now.cloudMesh.visible = cloud > 0;
    setFlow(between(s, 1, 2) * (now.steps.length - 1));
    thin = between(s, 1.9, 2.1), dots = thin * (1 - between(s, 2.15, 2.6)), grow = between(s, 2.3, 3);
  } else {
    raw = 1 - .82 * between(s, .1, 1) - .1 * between(s, 1, 2) - .08 * between(s, 2, 2.6);
    map = between(s, .15, 1) * (1 - between(s, 1.25, 1.9));
    thin = between(s, 1.15, 1.6);
    dots = between(s, 1.4, 2) * (1 - between(s, 2.05, 2.5));
    grow = between(s, 2.05, 3);
  }
  if (v) {
    v.showRaw.value = raw < .004 ? 0 : raw * (now.head.glow || 1), v.showMap.value = map, v.strip.value = state.strip;
    now.box.visible = raw > .004 || map > 0;
  }
  if (now.pictures.length) (now.pictures[0].style.opacity = 1 - between(s, .1, 1)), (now.pictures[1].style.opacity = map);
  const blood = now.head.blood ? between(s, 3, 3.8) : 0;
  w.blood.value = blood, w.time.value = (state.time || 0) % 1;
  w.show.value = grow > 0 ? 1 : 0, w.grow.value = grow, w.ramp.value = state.ramp, now.wallsMesh.visible = grow > 0;
  now.links.uniforms.show.value = thin, now.linksMesh.visible = thin > 0 && grow < 1;
  d.show.value = dots, now.dotsMesh.visible = dots > 0;
}
// A path through the vessels, in the direction of the flow: where the eye is and where it looks.
const tourAt = (list, x) => {
  const f = clamp(x) * (list.length - 1), i = Math.min(Math.floor(f), list.length - 2), k = f - i;
  return now.inner.localToWorld(new T.Vector3(...list[i]).lerp(new T.Vector3(...list[i + 1]), k));
};
function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = state.ratio || Math.min(devicePixelRatio, 2) * quality;
  const size = renderer.getSize(new T.Vector2());
  if (size.x !== w || size.y !== h || renderer.getPixelRatio() !== dpr) renderer.setPixelRatio(dpr), renderer.setSize(w, h, false);
  if (!now) return renderer.render(scene, camera);
  camera.aspect = w / h;
  const fit = Math.max(1, 1.25 / camera.aspect);
  const far = ((now.head.distance || 3.6) * fit) / view.zoom;
  camera.position.set(Math.sin(view.turn) * Math.cos(view.tilt), Math.sin(view.tilt), Math.cos(view.turn) * Math.cos(view.tilt)).multiplyScalar(far);
  const inside = now.head.tour ? ease(state.tour || 0) : 0, aim = new T.Vector3();
  world.updateMatrixWorld(true);
  if (inside > 0) camera.position.lerp(tourAt(now.head.tour.eye, state.at || 0), inside), aim.lerp(tourAt(now.head.tour.look, state.at || 0), Math.min(1, inside * 1.15));
  const near = far + (.42 - far) * inside, deep = 1.7 + (.9 - 1.7) * inside;
  camera.near = .01 - .006 * inside, camera.fov = 30 + 22 * inside;
  camera.up.set(0, 1, 0), camera.lookAt(aim);
  camera.setViewOffset(w, h, (view.x - (state.shift ?? (w > 1000 ? .07 : 0)) * w) * (1 - inside), (view.y + (state.lift ?? .05) * h) * (1 - inside), w, h);
  camera.updateProjectionMatrix(), camera.updateMatrixWorld(), world.updateMatrixWorld(true);
  pose();
  if (now.volume) {
    const eye = now.box.worldToLocal(camera.position.clone()), v = now.volume.uniforms;
    v.eye.value.copy(eye), v.view.value.getNormalMatrix(new T.Matrix4().multiplyMatrices(camera.matrixWorldInverse, now.box.matrixWorld));
    v.grain.value = state.grain ?? 1;
    v.away.value = near / now.scale, v.reach.value = deep / now.scale, v.steps.value = state.steps || 300 * quality + 60;
  }
  // the pictures were taken with the same camera, so they lie exactly over the model
  for (const p of now.pictures) {
    p.style.height = `${(h / fit) * view.zoom}px`;
    p.style.left = `${w / 2 + (state.shift ?? (w > 1000 ? .07 : 0)) * w - view.x}px`;
    p.style.top = `${h / 2 - (state.lift ?? .05) * h - view.y}px`;
  }
  for (const m of [now.walls, now.links, now.dots, now.cloud]) if (m) (m.uniforms.away.value = near), (m.uniforms.reach.value = deep), m.uniforms.height && (m.uniforms.height.value = h * dpr);
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------- the page
const SAMPLES = [
  { id: 'two-photon', tab: 'Two-photon microscopy' },
  { id: 'two-photon-deep', tab: 'Two-photon, deep stack' },
  { id: 'mri', tab: 'MRI' },
  { id: 'mra', tab: 'MR angiography' },
  { id: 'flow', tab: 'Blood flow' },
  { id: 'method', tab: 'How it works' },
];
const loaded = new Map(), query = new URLSearchParams(location.search);
async function open(id) {
  if (!SAMPLES.some((s) => s.id === id)) id = SAMPLES[0].id;
  state.sample = id;
  document.body.classList.add('loading');
  for (const b of document.querySelectorAll('#samples button')) {
    b.setAttribute('aria-pressed', b.dataset.id === id);
    if (b.dataset.id === id) b.parentNode.scrollLeft = b.offsetLeft - 60;
  }
  $('#message').textContent = '';
  try {
    if (!loaded.has(id)) loaded.set(id, read(`data/${id}.bin`).then(build));
    const got = await loaded.get(id);
    if (state.sample !== id) return;
    world.clear(), world.add(got.group);
    $('#pictures').replaceChildren(...got.pictures);
    now = got;
  } catch (e) {
    loaded.delete(id);
    $('#message').textContent = 'This sample could not be loaded. ' + e.message;
    document.body.classList.remove('loading');
    return;
  }
  const h = now.head;
  Object.assign(state, { stage: 0, target: 0, hold: 0, play: true, strip: 0, wantStrip: 0, tour: 0, travel: false, at: 0 });
  Object.assign(view, { turn: h.view[0], tilt: h.view[1], zoom: 1, x: 0, y: 0 });
  $('h1').textContent = h.title, $('#about').textContent = h.about;
  $('#facts').innerHTML = '';
  for (const [k, x] of h.shown) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    (dt.textContent = k), (dd.textContent = x), $('#facts').append(dt, dd);
  }
  $('#source').innerHTML = '';
  for (const [text, link] of h.source) {
    const a = document.createElement(link ? 'a' : 'span');
    a.textContent = text; if (link) a.href = link;
    $('#source').append(a);
  }
  $('#stages').innerHTML = '';
  h.stages.forEach((name, i) => {
    const b = document.createElement('button');
    b.innerHTML = `<i>${i + 1}</i>`; b.append(name);
    b.onclick = () => { state.play = false; state.target = i; update(); };
    $('#stages').append(b);
  });
  document.body.classList.remove('loading');
  update();
  if (!state.frozen) try { history.replaceState(null, '', '?sample=' + id); } catch { /* not allowed inside some frames */ }
}
const last = () => (now ? now.head.stages.length - 1 : 3);
function update() {
  document.querySelectorAll('#stages button').forEach((b, i) => b.setAttribute('aria-pressed', i === state.target));
  $('#travel').hidden = !now?.head.tour || state.target < 3;
  $('#travel').textContent = state.travel ? 'Leave the vessels' : 'Travel inside';
  $('#play').textContent = state.play ? 'Pause' : 'Play';
  $('#caption').textContent = now ? now.head.captions[state.target] : '';
  $('#mask').hidden = !now?.head.parts.outside || state.target !== 1;   // the graph is made from the vessels inside the mask
  $('#mask').setAttribute('aria-pressed', state.wantStrip > 0);
  $('#mask').textContent = state.wantStrip ? 'Brain mask: on' : 'Brain mask: off';
  $('#ramp').setAttribute('aria-pressed', state.ramp > 0);
  $('#ramp').hidden = state.target > 3;   // the blood flow step has colours of its own
}
for (const s of SAMPLES) {
  const b = document.createElement('button');
  (b.textContent = s.tab), (b.dataset.id = s.id), (b.onclick = () => open(s.id)), $('#samples').append(b);
}
$('#play').onclick = () => { state.play = !state.play; if (state.play && state.target === last()) (state.target = 0), (state.wantStrip = 0); state.hold = 0; update(); };
$('#travel').onclick = () => { state.travel = !state.travel; if (state.travel) (state.play = false), (state.at = state.tour > 0 ? state.at : 0); update(); };
$('#mask').onclick = () => { state.play = false; if (state.target !== 1) state.target = 1, state.wantStrip = 0; else state.wantStrip = 1 - state.wantStrip; update(); };
$('#ramp').onclick = () => { state.ramp = 1 - state.ramp; if (state.ramp) (state.play = false), (state.target = 3); update(); };

const held = new Map();
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); held.set(e.pointerId, [e.clientX, e.clientY]); state.auto = false; });
canvas.addEventListener('pointermove', (e) => {
  const old = held.get(e.pointerId);
  if (!old) return;
  const dx = e.clientX - old[0], dy = e.clientY - old[1];
  if (held.size === 2) {
    const other = [...held].find(([k]) => k !== e.pointerId)[1], d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    view.zoom = clamp((view.zoom * d([e.clientX, e.clientY], other)) / Math.max(d(old, other), 1), .4, 12);
    (view.x -= dx / 2), (view.y -= dy / 2);
  } else if (e.shiftKey || e.buttons === 2) (view.x -= dx), (view.y -= dy);
  else (view.turn -= dx * .006 / Math.sqrt(view.zoom)), (view.tilt = clamp(view.tilt + dy * .006 / Math.sqrt(view.zoom), -1.5, 1.5));
  held.set(e.pointerId, [e.clientX, e.clientY]);
});
for (const k of ['pointerup', 'pointercancel']) canvas.addEventListener(k, (e) => held.delete(e.pointerId));
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('wheel', (e) => { e.preventDefault(); state.auto = false; view.zoom = clamp(view.zoom * Math.exp(-e.deltaY * .0012), .4, 12); }, { passive: false });
canvas.addEventListener('dblclick', () => { Object.assign(view, { turn: now.head.view[0], tilt: now.head.view[1], zoom: 1, x: 0, y: 0 }); state.auto = true; });
canvas.addEventListener('keydown', (e) => {
  const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .12], ArrowDown: [0, -.12] }[e.key];
  if (k) (view.turn += k[0]), (view.tilt = clamp(view.tilt + k[1], -1.5, 1.5));
  else if (e.key === '+' || e.key === '=') view.zoom = clamp(view.zoom * 1.15, .4, 12);
  else if (e.key === '-') view.zoom = clamp(view.zoom / 1.15, .4, 12);
  else return;
  (state.auto = false), e.preventDefault();
});

const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
if (still) state.auto = state.play = false;
let before = 0, slow = 0;
function tick(t) {
  if (state.frozen) return;
  const real = Math.min((t - before) / 1000, .5), dt = Math.min(real, .05);
  before = t;
  if (now && !document.hidden) {
    // lower the resolution on slow graphics, raise it again when there is room
    slow = slow * .92 + real * .08;
    if (slow > .045 && quality > .4) (quality *= .85), (slow = .025);
    else if (slow < .018 && quality < 1) (quality = Math.min(1, quality * 1.03));
    if (now.pictures.length && state.stage < 1.95 && state.target < 3) {
      // back to the view of the pictures
      const [turn, tilt] = now.head.view, off = Math.atan2(Math.sin(turn - view.turn), Math.cos(turn - view.turn)), k = Math.min(1, dt * 7);
      (view.turn += off * k), (view.tilt += (tilt - view.tilt) * k);
    } else if (state.auto && !state.travel) view.turn += dt * .16;
    if (state.travel && state.target < 3) (state.travel = false), update();
    state.tour = clamp((state.tour || 0) + (state.travel ? dt : -dt) / 2.2);
    if (state.travel && state.tour > .6) { state.at += dt * 45 / now.head.tour.length; if (state.at >= 1) (state.at = 1), (state.travel = false), update(); }
    if (!still) state.time = (state.time || 0) + dt * .55;
    const pace = now.steps && state.stage >= .98 && state.target === 2 ? .22 : .75;
    const gap = state.target - state.stage;
    state.stage += Math.sign(gap) * Math.min(Math.abs(gap), dt * pace * (still ? 99 : 1));
    state.strip += clamp(state.wantStrip - state.strip, -dt, dt);
    if (state.play && gap === 0) {
      state.hold += dt;
      const masked = now.head.parts.outside && state.target === 1;
      if (masked && !state.wantStrip && state.hold > 1.8) (state.wantStrip = 1), update();
      if (state.hold > (state.target === last() ? 6 : state.target === 3 ? 3 : masked ? 4.6 : 2)) {
        state.hold = 0;
        if (state.target === last()) state.play = false; else state.target++;
        update();
      }
    }
    // the graph is made from the vessels inside the mask
    if (state.stage > 1.2) state.strip = state.wantStrip = 1;
    draw();
  }
  requestAnimationFrame(tick);
}
window.demo = { state, view, draw, open, get now() { return now; } };
if (query.has('still')) state.frozen = true;
open(query.get('sample') || SAMPLES[0].id).then(() => {
  const s = query.get('stage');
  if (s !== null && now) (state.play = false), (state.target = state.stage = clamp(+s || 0, 0, last())), (state.target = Math.round(state.target)), update();
  if (!state.frozen) requestAnimationFrame(tick);
});
