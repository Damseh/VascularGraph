// The slice view: one plane of the volume, with the vessels of the graph that cross it.
export class Slices {
  constructor(canvas, { fetchSlice, onMove, outline }) {
    Object.assign(this, { canvas, fetchSlice, onMove, outline, axis: 'z', at: { x: 0, y: 0, z: 0 }, zoom: 1, shift: [0, 0], layer: null, graph: null, showGraph: true, low: 0, high: 1, shown: false, over: null, tool: null });
    this.image = document.createElement('canvas'); this.tint = document.createElement('canvas');
    const drag = {};
    canvas.addEventListener('wheel', e => { e.preventDefault(); if (e.ctrlKey || e.metaKey) this.scale(Math.exp(-e.deltaY * .003)); else { drag.wheel = (drag.wheel || 0) + e.deltaY * (e.deltaMode ? 30 : 1); const n = Math.trunc(drag.wheel / 30); if (n) { drag.wheel -= n * 30; this.go(this.at[this.axis] + n) } } }, { passive: false });
    const at = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] };
    canvas.addEventListener('contextmenu', e => { if (this.tool) e.preventDefault() });
    canvas.addEventListener('pointerleave', () => { if (!drag.tool) this.tool?.hover(null) });
    canvas.addEventListener('pointerdown', e => {
      canvas.setPointerCapture(e.pointerId);
      if (this.tool && this.data && e.button === 0 && !e.shiftKey) { drag.tool = true; this.tool.begin(at(e)) } else drag.from = [e.clientX, e.clientY];
    });
    canvas.addEventListener('pointermove', e => {
      if (drag.tool) { for (const one of e.getCoalescedEvents?.() || []) this.tool?.move(at(one)); this.tool?.move(at(e)); return }
      if (!drag.from) { this.tool?.hover(at(e)); return } this.shift[0] += e.clientX - drag.from[0]; this.shift[1] += e.clientY - drag.from[1]; drag.from = [e.clientX, e.clientY]; this.draw() });
    for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, e => { drag.from = null; if (drag.tool) { drag.tool = false; this.tool?.end(at(e)) } });
    canvas.addEventListener('keydown', e => { const n = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[e.key]; if (n) { e.preventDefault(); this.go(this.at[this.axis] + n) } });
    this.watch = new ResizeObserver(() => this.draw());
    this.watch.observe(canvas);
  }
  setLayer(layer) {
    const old = this.layer; this.layer = layer; this.data = null;
    if (layer && (!old || String(old.dims[0]) !== String(layer.dims[0]))) { const d = layer.dims[0]; this.at = { x: d[0] >> 1, y: d[1] >> 1, z: d[2] >> 1 }; this.fit() }
    this.load();
  }
  setOver(layer) { if (this.over === layer) return; this.over = layer; this.overData = null; this.load() } // a vessel map that is shown in colour on the image
  count() { return this.layer ? this.layer.dims[0]['xyz'.indexOf(this.axis)] : 1 }
  turn(axis) { this.axis = axis; this.data = null; this.fit(); this.load() }
  go(i) { this.at[this.axis] = Math.max(0, Math.min(this.count() - 1, Math.round(i))); this.load() }
  fit() { this.zoom = 1; this.shift = [0, 0] }
  scale(by) { const z = Math.max(.5, Math.min(60, this.zoom * by)); this.shift = this.shift.map(v => v * z / this.zoom); this.zoom = z; this.draw() }
  setWindow(low, high) { this.low = low; this.high = Math.max(high, low + 1 / 255); this.paint(); this.draw() }
  show(on) { this.shown = on; if (on) this.load() }
  async load() {
    this.onMove?.();
    if (!this.layer || !this.shown) { this.draw(); return }
    if (this.running) { this.again = true; return }
    this.running = true;
    try {
      do {
        this.again = false;
        const { layer, axis, over } = this, index = this.at[axis], k = 'xyz'.indexOf(axis);
        const there = over ? index + Math.round((layer.origin[k] - over.origin[k]) / layer.side[k]) : -1, inside = over && there >= 0 && there < over.dims[0][k];
        const [got, more] = await Promise.all([this.data && this.from === `${layer.id},${axis},${index}` ? this.data : this.fetchSlice(layer.id, axis, index), inside ? this.fetchSlice(over.id, axis, there) : null]);
        if (this.layer === layer && this.axis === axis) { this.data = got; this.from = `${layer.id},${axis},${index}`; this.index = index; this.overData = this.over === over ? more : null; if (!this.again) this.tool?.fresh?.(); this.paint(); this.draw() }
      } while (this.again);
    } catch { /* the volume was closed meanwhile */ } finally { this.running = false; if (this.again) this.load() }
  }
  paint() {
    if (!this.data) return;
    const { bytes, rows, columns } = this.data, c = this.image, g = c.getContext('2d');
    c.width = columns; c.height = rows;
    const px = g.createImageData(columns, rows), out = new Uint32Array(px.data.buffer), tone = new Uint32Array(256);
    for (let i = 0; i < 256; i++) { const v = Math.max(0, Math.min(255, Math.round((i / 255 - this.low) / (this.high - this.low) * 255))); tone[i] = 0xff000000 | v << 16 | v << 8 | v }
    for (let i = 0; i < out.length; i++) out[i] = tone[bytes[i]];
    g.putImageData(px, 0, 0);
    if (!this.overData) return;
    const m = this.overData, t = this.tint.getContext('2d'); this.tint.width = m.columns; this.tint.height = m.rows;
    const shade = t.createImageData(m.columns, m.rows), into = new Uint32Array(shade.data.buffer);
    for (let i = 0; i < into.length; i++) if (m.bytes[i]) into[i] = 0x80ffc800; // light blue, half see-through
    t.putImageData(shade, 0, 0);
  }
  // Between the canvas and the lengths that are drawn: s pixels per length, and where length 0 is on the two axes of the picture
  _frame() {
    const { canvas: c, layer } = this, k = 'xyz'.indexOf(this.axis), [U, V] = [[1, 2], [0, 2], [0, 1]][k], { side, origin } = layer, dims = layer.dims[0];
    const wide = dims[U] * side[U], tall = dims[V] * side[V], s = Math.min((c.clientWidth - 32) / wide, (c.clientHeight - 32) / tall) * this.zoom;
    const x0 = (c.clientWidth - wide * s) / 2 + this.shift[0], y0 = (c.clientHeight - tall * s) / 2 + this.shift[1];
    return { k, U, V, s, x0, y0, ox: x0 + (side[U] / 2 - origin[U]) * s, oy: y0 + (side[V] / 2 - origin[V]) * s, plane: origin[k] + (this.index ?? this.at[this.axis]) * side[k] };
  }
  toSpace([x, y]) { const f = this._frame(), p = []; p[f.k] = f.plane; p[f.U] = (x - f.ox) / f.s; p[f.V] = (y - f.oy) / f.s; return p }
  toScreen(p, f = this._frame()) { return [f.ox + p[f.U] * f.s, f.oy + p[f.V] * f.s] }
  draw() {
    const { canvas: c, layer } = this, ratio = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    if (c.width !== Math.round(w * ratio) || c.height !== Math.round(h * ratio)) { c.width = Math.round(w * ratio); c.height = Math.round(h * ratio) }
    const g = c.getContext('2d'); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.fillStyle = '#07080c'; g.fillRect(0, 0, w, h);
    if (!layer || !this.data) return;
    const f = this._frame(), { k, U, V, s, x0, y0, ox, oy, plane } = f, side = layer.side;
    g.imageSmoothingEnabled = s * side[U] < 3;
    g.drawImage(this.image, x0, y0, this.data.columns * this.data.step * side[U] * s, this.data.rows * this.data.step * side[V] * s);
    const { over, overData: m } = this;
    if (over && m) {
      const x = x0 + (over.origin[U] - layer.origin[U]) * s, y = y0 + (over.origin[V] - layer.origin[V]) * s, W = m.columns * m.step * side[U] * s, H = m.rows * m.step * side[V] * s;
      g.imageSmoothingEnabled = false; g.drawImage(this.tint, x, y, W, H);
      if (String(over.dims[0]) !== String(layer.dims[0])) { g.strokeStyle = '#00c8ff'; g.lineWidth = 1; g.setLineDash([5, 4]); g.strokeRect(x, y, W, H); g.setLineDash([]) } // the map ends here
    }
    if (this.graph && this.showGraph) this._vessels(g, f, w, h);
    this.tool?.draw(g, f);
  }
  _vessels(g, { k, U, V, s, ox, oy, plane }, w, h) {
    const L = this.links, near = this.layer.side[k] / 2;
    g.strokeStyle = '#ff7a3c'; g.lineWidth = 1.5; g.beginPath();
    const walls = this.outline?.(k, plane);         // where the smooth walls cross this slice
    if (walls) {
      for (let i = 0; i < walls.length; i += 4) { g.moveTo(ox + walls[i] * s, oy + walls[i + 1] * s); g.lineTo(ox + walls[i + 2] * s, oy + walls[i + 3] * s) }
      g.stroke(); return;
    }
    if (!L) return;
    for (let o = 0; o < L.length; o += 8) {
      const a = L[o + k] - plane, b = L[o + 4 + k] - plane;
      if (a > near && b > near || a < -near && b < -near) continue;
      const t = a === b ? .5 : Math.max(0, Math.min(1, a / (a - b)));
      const x = ox + (L[o + U] + t * (L[o + 4 + U] - L[o + U])) * s, y = oy + (L[o + V] + t * (L[o + 4 + V] - L[o + V])) * s, r = Math.max(1.5, (L[o + 3] + t * (L[o + 7] - L[o + 3])) * s);
      if (x < -r || y < -r || x > w + r || y > h + r) continue;
      g.moveTo(x + r, y); g.arc(x, y, r, 0, 6.2832);
    }
    g.stroke();
  }
}
