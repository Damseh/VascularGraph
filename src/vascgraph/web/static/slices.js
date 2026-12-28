// The slice view: one plane of the volume, with the vessels of the graph that cross it.
export class Slices {
  constructor(canvas, { fetchSlice, onMove, outline }) {
    Object.assign(this, { canvas, fetchSlice, onMove, outline, axis: 'z', at: { x: 0, y: 0, z: 0 }, zoom: 1, shift: [0, 0], layer: null, graph: null, showGraph: true, low: 0, high: 1, shown: false });
    this.image = document.createElement('canvas');
    const drag = {};
    canvas.addEventListener('wheel', e => { e.preventDefault(); if (e.ctrlKey || e.metaKey) this.scale(Math.exp(-e.deltaY * .003)); else { drag.wheel = (drag.wheel || 0) + e.deltaY * (e.deltaMode ? 30 : 1); const n = Math.trunc(drag.wheel / 30); if (n) { drag.wheel -= n * 30; this.go(this.at[this.axis] + n) } } }, { passive: false });
    canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); drag.from = [e.clientX, e.clientY] });
    canvas.addEventListener('pointermove', e => { if (!drag.from) return; this.shift[0] += e.clientX - drag.from[0]; this.shift[1] += e.clientY - drag.from[1]; drag.from = [e.clientX, e.clientY]; this.draw() });
    for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, () => drag.from = null);
    canvas.addEventListener('keydown', e => { const n = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[e.key]; if (n) { e.preventDefault(); this.go(this.at[this.axis] + n) } });
    this.watch = new ResizeObserver(() => this.draw());
    this.watch.observe(canvas);
  }
  setLayer(layer) {
    const old = this.layer; this.layer = layer; this.data = null;
    if (layer && (!old || String(old.dims[0]) !== String(layer.dims[0]))) { const d = layer.dims[0]; this.at = { x: d[0] >> 1, y: d[1] >> 1, z: d[2] >> 1 }; this.fit() }
    this.load();
  }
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
        const { layer, axis } = this, index = this.at[axis], got = await this.fetchSlice(layer.id, axis, index);
        if (this.layer === layer && this.axis === axis) { this.data = got; this.index = index; this.paint(); this.draw() }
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
  }
  draw() {
    const { canvas: c, layer } = this, ratio = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    if (c.width !== Math.round(w * ratio) || c.height !== Math.round(h * ratio)) { c.width = Math.round(w * ratio); c.height = Math.round(h * ratio) }
    const g = c.getContext('2d'); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.fillStyle = '#07080c'; g.fillRect(0, 0, w, h);
    if (!layer || !this.data) return;
    const k = 'xyz'.indexOf(this.axis), [U, V] = [[1, 2], [0, 2], [0, 1]][k], side = layer.side, dims = layer.dims[0];
    const wide = dims[U] * side[U], tall = dims[V] * side[V], s = Math.min((w - 32) / wide, (h - 32) / tall) * this.zoom;
    const x0 = (w - wide * s) / 2 + this.shift[0], y0 = (h - tall * s) / 2 + this.shift[1];
    g.imageSmoothingEnabled = s * side[U] < 3;
    g.drawImage(this.image, x0, y0, this.data.columns * this.data.step * side[U] * s, this.data.rows * this.data.step * side[V] * s);
    if (!this.graph || !this.showGraph) return;
    const L = this.links, plane = layer.origin[k] + this.index * side[k], near = side[k] / 2;
    const ox = x0 + (side[U] / 2 - layer.origin[U]) * s, oy = y0 + (side[V] / 2 - layer.origin[V]) * s;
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
