// Changing the vessel map and the graph by hand, on the slices and in the 3D view.
const ADD = '#00c8ff', TAKE = '#ff3b4e', NEW = '#7dff6a', SNAP = 14; // SNAP: pixels from which a click still takes a node
const between = (a, b, t) => a.map((v, k) => v + t * (b[k] - v));
const apart = (a, b) => Math.hypot(...a.map((v, k) => v - b[k]));

export class Editor {
  // page: what this needs from the page, see app.js
  constructor(page) {
    const { $ } = page;
    Object.assign(this, { page, on: false, what: 'map', mapTool: 'paint', graphTool: 'add', brush: 3, flat: true, strokes: [], points: [], line: [], picked: new Set(), pointer: null, near: null, kept: null, order: Promise.resolve() });
    $('edit-on').onclick = () => this.on ? this.close() : this.open(); $('edit-close').onclick = () => this.close();
    const each = (name, act) => { for (const e of document.querySelectorAll(`input[name=${name}]`)) e.onchange = () => act(e.value) };
    each('edit-what', v => { this.what = v; this.clear(); this.begin() });
    each('map-tool', v => { this.mapTool = v; this.redraw(); this.panel() });
    each('graph-tool', v => { this.graphTool = v; this.clear(); this.arrange(); this.panel() });
    each('brush-kind', v => { this.flat = v === 'flat' });
    $('brush').oninput = () => this.size(+$('brush').value);
    $('map-shown').onchange = () => { this.arrange(); page.refresh() };
    $('map-empty').onclick = () => this.start({ how: 'empty' });
    $('map-pick').onclick = () => page.pickMap(what => this.start({ how: 'file', ...what })); $('map-browse').onclick = () => page.browse(what => this.start({ how: 'file', ...what }));
    for (const [id, act] of [['map-undo', 'undo'], ['map-redo', 'redo']]) $(id).onclick = () => this.change(act);
    for (const [id, act] of [['graph-undo', 'undo'], ['graph-redo', 'redo']]) $(id).onclick = () => page.order(`api/edit/graph/${act}`);
    $('map-run').onclick = () => page.run(true); $('map-save').onclick = () => page.download('map');
    $('vessel-add').onclick = () => this.finish(); $('vessel-back').onclick = () => this.back(); $('vessel-clear').onclick = () => this.clear();
    $('follow').onchange = $('new-radius').onchange = () => this.trace();
    $('remove-now').onclick = () => this.finish(); $('remove-clear').onclick = () => this.clear(); $('remove-part').onclick = () => this.wholePart();
    addEventListener('keydown', e => this.key(e));
    this.sheet = $('over');
  }
  get flatView() { return this.page.chosen('view') === 'slices' }
  get busy() { return !!this.page.state.busy }

  // ---- opening and arranging
  open() {
    const { page } = this;
    this.kept = { layer: page.chosen('layer'), style: page.chosen('style'), drawn: page.$('drawn').value, nodes: page.$('nodes').checked, graph: page.$('graph-on').checked };
    this.on = true;
    if (!page.graph) this.what = 'map'; else if (!page.layers.raw || !page.layers.map && !page.isMap()) this.what = 'graph';
    page.closeVessel(); this.begin();
  }
  close() {
    const { page, kept } = this; if (!this.on) return;
    this.on = false; this.clear(); this.arranged = null;
    const { layers } = page;
    if (kept.layer === 'none' || layers[kept.layer]) page.choose('layer', kept.layer);
    page.choose('style', kept.style); page.setDrawn(kept.drawn, kept.nodes); page.setGraph(kept.graph); page.looks();
    page.refresh();
  }
  begin() { // a vessel map that is open can be changed at once; a raw image may need a start
    const { page } = this, { state, layers } = page;
    page.choose('edit-what', this.what);
    if (this.what === 'map' && layers.raw && !layers.map && page.isMap() && !state.busy) this.start({ how: 'copy', threshold: page.threshold() });
    this.arranged = null; page.refresh();
  }
  async start(what) { if (this.what === 'map') await this.page.order('api/edit/map/start', what) }
  arrange() { // show what the tool works on; the user can change it afterwards
    const { page } = this, map = this.what === 'map';
    if (map) {
      if (this.flatView) page.choose('layer', 'raw');
      else if (page.layers.map) { page.choose('layer', 'map'); page.choose('style', 'surface') }
      page.setGraph(false);
    } else {
      page.setGraph(true);
      if (this.graphTool === 'add') page.setDrawn('lines', true); else page.setDrawn(this.kept.drawn, this.kept.nodes);
      if (!this.flatView) page.choose('style', this.kept.style);
      page.loadExact();
    }
    page.looks();
  }
  refresh() { // the page is about to be drawn again; returns the vessel map to show on the slices
    const { page } = this, { layers, scene, slices } = page;
    if (this.on) {
      const key = [this.what, this.flatView, !!layers.map, !!page.graph].join();
      if (key !== this.arranged) { this.arranged = key; this.points = []; this.line = []; this.arrange() }
    }
    const tool = !this.on ? null : this.what === 'map' ? layers.map ? this.brushTool() : null : page.graph ? this.graphTools() : null;
    if (scene) scene.tool = tool?.space || null;
    slices.tool = tool?.slice || null; slices.canvas.classList.toggle('tool', !!tool);
    slices.setOver(this.on && this.what === 'map' && page.$('map-shown').checked ? layers.map || null : null);
    this.panel(); this.redraw();
  }
  graphMade() { if (this.on) { this.what = 'graph'; this.page.choose('edit-what', 'graph'); this.arranged = null; this.kept.layer = 'none' } } // go on with the graph
  graphChanged() { this.clear() } // vessels and nodes have other numbers now
  clear() { this.points = []; this.line = []; this.picked.clear(); this.near = null; this.wait = (this.wait || 0) + 1; this.panel(); this.redraw() }

  panel() {
    const { page } = this, { $, show, state, layers, graph } = page, map = this.what === 'map', e = state.edits, flat = this.flatView, { busy } = this;
    show('edit', this.on); $('edit-on').setAttribute('aria-expanded', this.on);
    document.body.classList.toggle('editing', this.on);
    if (!this.on) return;
    show('edit-map', map); show('edit-graph', !map);
    document.querySelector('input[name=edit-what][value=map]').disabled = !layers.raw; document.querySelector('input[name=edit-what][value=graph]').disabled = !graph;
    show('map-start', !layers.map && !busy); show('map-tools', !!layers.map); show('brush-row', this.mapTool !== 'piece'); show('brush-kinds', flat && this.mapTool !== 'piece'); show('map-shown-row', flat);
    $('brush').value = this.brush; $('brush-out').textContent = `${page.number(this.brush)} voxel${this.brush === 1 ? '' : 's'}`;
    const word = { paint: 'add vessel voxels', erase: 'remove vessel voxels' }[this.mapTool];
    $('map-help').textContent = this.mapTool === 'piece' ? 'Click a piece to remove it, with all voxels that are connected to it.'
      : flat ? `Drag on the slice to ${word}. Scroll to change the slice, hold Shift and drag to move the picture.`
        : this.mapTool === 'paint' ? 'Drag along a vessel to add voxels. To close a gap, drag from one vessel to the other. Drag beside the vessels to turn the view.'
          : 'Drag along a vessel to remove voxels. Drag beside the vessels to turn the view.';
    $('map-undo').disabled = busy || !e?.map.undo; $('map-redo').disabled = busy || !e?.map.redo; $('map-run').disabled = busy;
    $('map-count').textContent = e?.map.count ? `${e.map.count.toLocaleString()} change${e.map.count > 1 ? 's' : ''} to the vessel map.${graph ? ' The graph follows when you make it again.' : ''}` : ''; show('map-count', !!e?.map.count);
    const add = this.graphTool === 'add', n = this.points.length, last = this.points[n - 1], n2 = this.picked.size;
    show('add-panel', add); show('remove-panel', !add); show('follow-row', !!layers.raw);
    $('add-help').textContent = !n ? 'Click a node where the new segment starts: a junction, an end or any other node.' : n === 1 ? `Click where it goes. Click another node to join it there.${flat ? ' You can change the slice between clicks.' : ' In the 3D view, a free point lands on the vessel or the bright spot under it.'}` : last.node !== undefined ? 'It joins the two nodes. Press Add segment.' : 'Click on to go further, or press Add segment to end here.';
    $('vessel-add').disabled = busy || n < 2; $('vessel-back').disabled = $('vessel-clear').disabled = !n;
    $('remove-help').textContent = n2 ? `${n2.toLocaleString()} segment${n2 > 1 ? 's' : ''} chosen. Click one again to leave it out.` : 'Click the segments to remove. A segment runs from one branch point or end to the next.';
    $('remove-now').textContent = n2 > 1 ? `Remove ${n2.toLocaleString()} segments` : 'Remove segment'; $('remove-now').disabled = busy || !n2; $('remove-part').disabled = $('remove-clear').disabled = !n2;
    $('graph-undo').disabled = busy || !e?.graph.undo; $('graph-redo').disabled = busy || !e?.graph.redo;
  }
  size(r) { this.brush = Math.max(.5, Math.min(30, r)); this.panel(); this.redraw() }
  key(e) {
    if (!this.on || e.target.closest?.('dialog,textarea,select,input:not([type=range]):not([type=radio]):not([type=checkbox])')) return;
    const { $ } = this.page, map = this.what === 'map', push = id => { if (!$(id).disabled) $(id).click() }, button = e.target.closest?.('button,summary');
    const act = (e.ctrlKey || e.metaKey) ? { z: () => push(`${this.what}-${e.shiftKey ? 'redo' : 'undo'}`), y: () => push(`${this.what}-redo`) }[e.key.toLowerCase()]
      : map ? { '[': () => this.size(this.brush - (this.brush > 5 ? 1 : .5)), ']': () => this.size(this.brush + (this.brush >= 5 ? 1 : .5)) }[e.key]
        : { Enter: button ? null : () => this.finish(), Escape: () => this.clear(), Backspace: () => this.graphTool === 'add' && this.back(), Delete: () => this.graphTool === 'remove' && this.finish() }[e.key];
    if (act) { e.preventDefault(); act() }
  }

  // ---- the vessel map
  brushTool() {
    const piece = () => this.mapTool === 'piece', erase = () => this.mapTool === 'erase';
    let now = null; // the stroke that is being drawn
    const slice = {
      hover: at => { this.pointer = at; this.redraw() },
      begin: at => { this.pointer = at; const { slices } = this.page; if (this.busy) return; now = piece() ? null : { points: [slices.toSpace(at)], erase: erase(), r: this.brush, axis: slices.axis }; if (now) this.strokes.push(now); else this.change('remove-piece', { at: slices.toSpace(at) }); this.redraw() },
      move: at => { this.pointer = at; const p = this.page.slices.toSpace(at); if (now && apart(p, now.points.at(-1)) > Math.min(1, now.r / 4)) now.points.push(p); this.redraw() },
      end: () => { if (!now) return; const s = now; now = null; this.change(s.erase ? 'erase' : 'paint', { points: s.points, radius: s.r, flat: this.flat ? s.axis : null }, s) },
      fresh: () => { this.strokes = this.strokes.filter(s => !s.done) },
      draw: (g, f) => {
        const { slices } = this.page, to = p => slices.toScreen(p, f);
        for (const s of this.strokes) if (s.axis === slices.axis && Math.abs(s.points[0][f.k] - f.plane) < .01) this.stroke(g, s.points.map(to), 2 * s.r * f.s, s.erase);
        if (this.pointer && !piece()) this.ring(g, this.pointer, this.brush * f.s, erase() ? TAKE : ADD);
      },
    };
    const reach = () => piece() ? .5 : this.brush;
    const space = {
      hover: at => { this.pointer = at; if (at) this.look(at, reach()); else this.near = null; this.redraw() },
      begin: async at => {
        this.pointer = at; if (this.busy) return false;
        const mine = now = { seen: [], erase: erase(), r: this.brush, space: true, one: piece(), points: [] };
        const [hit] = await this.cast([at], reach());
        if (now !== mine && !mine.over) return false;
        if (!hit) { if (now === mine) now = null; mine.gone = true; return false }
        mine.seen.unshift({ at, hit }); this.near = hit; mine.sure = true;
        if (!mine.one) this.strokes.push(mine);
        if (mine.over) this.done3d(mine); else this.follow3d(mine);
        return true;
      },
      move: at => { this.pointer = at; if (!now) return; now.seen.push({ at }); if (now.sure) this.follow3d(now); this.redraw() },
      end: () => { const s = now; now = null; if (!s) return; s.over = true; if (s.sure) this.done3d(s) },
      cancel: () => { if (now) { this.strokes = this.strokes.filter(s => s !== now); now = null } },
    };
    return this._brush ||= { slice, space };
  }
  async cast(list, reach) { // what lies under these points of the 3D view
    const { scene } = this.page, [low, high] = scene.clip, rays = list.map(([x, y]) => scene.ray(x, y));
    const got = await this.page.get(`api/rays/${scene.layer.id}`, { rays, low, high, reach });
    return got.map((h, i) => h && { ...h, ray: rays[i] });
  }
  async look(at, reach) { // one question at a time while the pointer moves
    this.asked = at; if (this.looking || !this.page.scene.layer) return;
    this.looking = true;
    try { while (this.asked) { const p = this.asked; this.asked = null; const [hit] = await this.cast([p], reach); this.near = this.pointer ? hit : null; this.redraw() } } catch { /* the volume was closed */ } finally { this.looking = false }
  }
  async follow3d(s) {
    if (s.asking) return s.asking;
    return s.asking = (async () => {
      for (;;) {
        const some = s.seen.filter(p => p.hit === undefined).slice(0, 200); if (!some.length) break;
        const rays = some.map(p => this.page.scene.ray(...p.at)), hits = await this.cast(some.map(p => p.at), s.r);
        some.forEach((p, i) => { p.ray = rays[i]; p.hit = hits[i] }); this.settle(s); this.redraw();
      }
    })().finally(() => { s.asking = null });
  }
  settle(s) { // the depth of each point: on the vessel, and in a gap between the depths on its two sides
    const all = s.seen.filter(p => p.hit !== undefined), out = [], far = 3 * s.r + 4; let last = null, gap = false, open = [];
    for (const p of all) {
      const d = p.hit?.depth, off = p.hit && last && Math.abs(d - last.d) > far;
      if (!p.hit || off && !gap) { if (!p.hit) gap = true; open.push(p); continue } // a vessel behind this one is no part of the stroke
      if (last) open.forEach((q, i) => out.push([q, last.d + (d - last.d) * (i + 1) / (open.length + 1)]));
      open = []; gap = false; last = { d }; out.push([p, d]);
    }
    if (last && !s.erase) for (const q of open) out.push([q, last.d]);
    const points = [];
    for (const [p, d] of out) { const [x, y, z, u, v, w] = p.ray || p.hit.ray, at = [x + d * u, y + d * v, z + d * w]; if (!points.length || apart(at, points.at(-1)) > Math.min(1, s.r / 4)) points.push(at) }
    s.points = points;
  }
  async done3d(s) {
    if (s.one) { this.change('remove-piece', { at: s.seen[0].hit.at }); return }
    try { await this.follow3d(s); await this.follow3d(s) } catch (e) { this.page.fail(e.message) }
    this.settle(s); this.change(s.erase ? 'erase' : 'paint', { points: s.points, radius: s.r }, s);
  }
  change(what, body = {}, stroke) { // one after the other, in the order they were drawn
    const { page } = this;
    return this.order = this.order.then(async () => {
      try {
        const r = await page.get(`api/edit/map/${what}`, body);
        page.fail(''); await this.changed(r);
      } catch (e) { page.fail(e.message) }
      if (stroke) stroke.done = true;
      if (stroke?.space || !page.slices.shown) this.strokes = this.strokes.filter(s => s !== stroke); else await page.slices.load();
      this.redraw();
    });
  }
  async changed({ version, box, maxima, edits }) { // the server changed the voxels in this box
    const { page } = this, { layers, scene, slices, state } = page;
    page.seen.mapVersion = version; if (edits) state.edits = edits;
    if (box && layers.map) {
      layers.map.maxima = maxima;
      if (scene?.layer === layers.map) await scene.changed(box);
      if (slices.over === layers.map || slices.layer === layers.map) { if (slices.layer === layers.map) slices.from = null; slices.load() }
    }
    page.mapChanged(); this.panel();
  }

  // ---- the graph
  graphTools() {
    const slice = { hover: at => { this.pointer = at; this.near = at && this.nodeAt(at); this.redraw() }, begin: at => { this.from = at }, move() { }, end: at => { if (apart(at, this.from) < 6) this.click(at) }, draw: (g, f) => this.drawGraph(g, p => this.page.slices.toScreen(p, f), () => f.s, f) };
    const space = { hover: at => { this.pointer = at; if (this.waiting) return; this.waiting = requestAnimationFrame(() => { this.waiting = null; this.near = this.pointer && this.nodeAt(this.pointer); this.redraw() }) } };
    return this._graph ||= { slice, space };
  }
  node(i) { const { spots: nodes } = this.page.graph; return { node: i, at: [...nodes.subarray(4 * i, 4 * i + 3)], r: nodes[4 * i + 3] } }
  nodeAt(at) { // the node, or for removing the vessel, under the pointer
    const { page } = this, { graph, scene, slices } = page; if (!graph?.spots) return null;
    if (!this.flatView) {
      const hit = scene.pick(...at); if (!hit) return null;
      if (this.graphTool === 'remove') return hit;
      const { spots: nodes, links } = graph; let best = Infinity, found = -1;
      for (const i of links) { const o = 4 * i, d = (nodes[o] - hit.point[0]) ** 2 + (nodes[o + 1] - hit.point[1]) ** 2 + (nodes[o + 2] - hit.point[2]) ** 2; if (d < best) { best = d; found = i } }
      return found < 0 ? null : this.node(found);
    }
    const f = slices._frame(), p = slices.toSpace(at);
    if (this.graphTool === 'remove') return this.vesselOnSlice(p, f);
    const { spots: nodes, links } = graph, slack = SNAP / f.s; let best = Infinity, found = -1;
    for (const i of links) {
      const o = 4 * i, off = Math.abs(nodes[o + f.k] - f.plane); if (off > Math.max(slices.layer.side[f.k], nodes[o + 3])) continue;
      const d = Math.hypot(nodes[o + f.U] - p[f.U], nodes[o + f.V] - p[f.V]); if (d > slack) continue;
      if (d + off < best) { best = d + off; found = i }
    }
    return found < 0 ? null : this.node(found);
  }
  vesselOnSlice(p, { k, U, V, s, plane }) {
    const set = this.page.graph.sets.exact; if (!set) return null;
    const L = set.fine, near = this.page.slices.layer.side[k] / 2; let best = 0, found = null;
    for (let o = 0, i = 0; o < L.length; o += 8, i += 2) {
      const a = L[o + k] - plane, b = L[o + 4 + k] - plane; if (a > near && b > near || a < -near && b < -near) continue;
      const u = L[o + 4 + U] - L[o + U], v = L[o + 4 + V] - L[o + V], uu = u * u + v * v, t = uu ? Math.max(0, Math.min(1, ((p[U] - L[o + U]) * u + (p[V] - L[o + V]) * v) / uu)) : 0;
      const off = Math.hypot(L[o + U] + t * u - p[U], L[o + V] + t * v - p[V]) - Math.max(L[o + 3], L[o + 7]) - 8 / s;
      if (off < best) { best = off; found = { vessel: set.fineIds[i], part: set.fineIds[i + 1] } }
    }
    return found;
  }
  async click(at) { // from both views
    if (!this.on || this.what !== 'graph' || this.busy) return;
    const hit = this.nodeAt(at), { page } = this, last = this.points.at(-1);
    if (this.graphTool === 'remove') { if (hit) { if (!this.picked.delete(hit.vessel)) this.picked.add(hit.vessel) } this.panel(); this.redraw(); return }
    if (!last) { if (hit) this.points.push(hit); this.panel(); this.redraw(); return }
    if (this.points.length > 1 && last.node !== undefined) return; // it has both of its ends
    if (hit) { if (hit.node === this.points[0].node) return; this.points.push(hit) } else if (this.flatView) this.points.push({ at: page.slices.toSpace(at) }); else {
      const { scene } = page, { wait } = this; let free = null;
      if (scene.layer) try { [free] = await this.cast([at], 1e9) } catch { /* use the plane */ }
      if (this.wait !== wait) return;
      if (free) free = free.at; else { // on the plane through the last point that faces the viewer
        const [x, y, z, u, v, w] = scene.ray(...at), [, , , a, b, c] = scene.ray(page.$('space').clientWidth / 2, page.$('space').clientHeight / 2), t = ((last.at[0] - x) * a + (last.at[1] - y) * b + (last.at[2] - z) * c) / (u * a + v * b + w * c);
        free = [x + t * u, y + t * v, z + t * w];
      }
      this.points.push({ at: free });
    }
    this.panel(); this.trace();
  }
  body() { const { $ } = this.page, r = parseFloat($('new-radius').value); return { points: this.points.map(p => p.node === undefined ? p.at : { node: p.node }), radius: r > 0 ? r : null, follow: $('follow').checked, dark: this.page.chosen('vessels') === 'dark' } }
  async trace() { // show where the new segment would run
    const id = this.tracing = (this.tracing || 0) + 1; this.line = []; this.redraw();
    if (this.points.length < 2) return;
    try { const line = await this.page.get('api/edit/graph/trace', this.body()); if (id === this.tracing && this.points.length > 1) { this.line = line; this.page.fail(''); this.redraw() } } catch (e) { if (id === this.tracing) this.page.fail(e.message) }
  }
  back() { this.points.pop(); this.panel(); this.trace() }
  finish() {
    if (this.busy || !this.on || this.what !== 'graph') return;
    if (this.graphTool === 'add') { if (this.points.length > 1) this.page.order('api/edit/graph/add', this.body()) } else if (this.picked.size) this.page.order('api/edit/graph/remove', { vessels: [...this.picked] });
  }
  wholePart() { const { partOf } = this.page.graph, parts = new Set([...this.picked].map(v => partOf[v])); partOf.forEach((p, v) => { if (parts.has(p)) this.picked.add(v) }); this.panel(); this.redraw() }

  // ---- drawing
  redraw() { if (this.drawing) return; this.drawing = requestAnimationFrame(() => { this.drawing = null; if (this.flatView) this.page.slices.draw(); this.draw3d() }) }
  ring(g, [x, y], r, tone) { for (const [c, w] of [['#000a', 3], [tone, 1.5]]) { g.strokeStyle = c; g.lineWidth = w; g.beginPath(); g.arc(x, y, Math.max(2, r), 0, 6.2832); g.stroke() } }
  stroke(g, points, width, erase) {
    if (!points.length) return;
    g.save(); g.globalAlpha = .55; g.strokeStyle = g.fillStyle = erase ? TAKE : ADD; g.lineCap = g.lineJoin = 'round'; g.lineWidth = Math.max(1, width); g.beginPath();
    points.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); if (points.length === 1) g.lineTo(points[0][0] + .01, points[0][1]); g.stroke(); g.restore();
  }
  draw3d() { // on a sheet that lies over the 3D view
    const { sheet, page } = this, { scene } = page; if (!scene) return;
    const w = sheet.clientWidth, h = sheet.clientHeight, ratio = Math.min(devicePixelRatio || 1, 2), idle = !this.on || this.flatView;
    if (idle && !this.dirty) return;
    if (sheet.width !== Math.round(w * ratio) || sheet.height !== Math.round(h * ratio)) { sheet.width = Math.round(w * ratio); sheet.height = Math.round(h * ratio) }
    const g = sheet.getContext('2d'); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, w, h); this.dirty = !idle;
    if (idle) return;
    if (this.what === 'graph') { if (page.graph) this.drawGraph(g, p => scene.place(p), p => scene.scaleAt(p)); return }
    for (const s of this.strokes) if (s.space && s.points.length) this.stroke(g, s.points.map(p => scene.place(p)).filter(Boolean), 2 * s.r * scene.scaleAt(s.points[0]), s.erase);
    if (this.pointer && this.near && this.mapTool !== 'piece') this.ring(g, this.pointer, this.brush * scene.scaleAt(this.near.at), this.mapTool === 'erase' ? TAKE : ADD);
  }
  drawGraph(g, to, scale, f) { // f: on a slice, where only what is near the slice is drawn in full
    const { graph } = this.page, faint = p => f && Math.abs(p[f.k] - f.plane) > this.page.slices.layer.side[f.k] ? .35 : 1;
    g.save(); g.lineCap = 'round';
    if (f && graph.spots && this.graphTool === 'add') { // the nodes near this slice
      g.fillStyle = '#ff9d6b'; const { spots: nodes, links } = graph, side = this.page.slices.layer.side[f.k];
      for (const i of links) { const o = 4 * i; if (Math.abs(nodes[o + f.k] - f.plane) > side) continue; const x = f.ox + nodes[o + f.U] * f.s, y = f.oy + nodes[o + f.V] * f.s; g.fillRect(x - 1.5, y - 1.5, 3, 3) }
    }
    if (this.picked.size) {
      const set = graph.sets.exact || graph.sets.smooth; g.strokeStyle = TAKE;
      if (set && this.shape?.set !== set) this.shape = { set, of: new Map() };
      const missing = set ? [...this.picked].filter(v => !this.shape.of.has(v)) : [];
      if (missing.length) { for (const v of missing) this.shape.of.set(v, []); const some = new Set(missing); for (let i = 0; i < set.fineIds.length; i += 2) if (some.has(set.fineIds[i])) this.shape.of.get(set.fineIds[i]).push(i * 4) }
      if (set) for (const v of this.picked) for (const o of this.shape.of.get(v)) {
        const L = set.fine, a = [L[o], L[o + 1], L[o + 2]], b = [L[o + 4], L[o + 5], L[o + 6]], p = to(a), q = to(b); if (!p || !q) continue;
        g.globalAlpha = .75 * faint(between(a, b, .5)); g.lineWidth = Math.max(3, 2 * L[o + 3] * scale(a)); g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke();
      }
    }
    const { line, points, near } = this;
    g.strokeStyle = NEW;
    if (line.length) for (let i = 1, k; i < line.length; i = k) { // one stroke for each part that is near the slice or far from it, so that its links do not show
      const tone = faint(line[i]); let wide = 0; g.beginPath(); g.globalAlpha = .8 * tone;
      for (k = i; k < line.length && faint(line[k]) === tone; k++) { const p = to(line[k - 1]), q = to(line[k]); wide += line[k][3] * scale(line[k]); if (!p || !q) continue; if (k === i) g.moveTo(...p); g.lineTo(...q) }
      g.lineWidth = Math.max(2.5, 2 * wide / (k - i)); g.lineJoin = 'round'; g.stroke();
    }
    else if (points.length > 1) { g.globalAlpha = .8; g.lineWidth = 2; g.setLineDash([6, 5]); g.beginPath(); points.map(p => to(p.at)).filter(Boolean).forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.stroke(); g.setLineDash([]) }
    g.globalAlpha = 1;
    for (const p of points) { const at = to(p.at); if (!at) continue; g.beginPath(); g.arc(...at, 5, 0, 6.2832); g.fillStyle = p.node === undefined ? '#111318' : NEW; g.fill(); g.strokeStyle = p.node === undefined ? NEW : '#111318'; g.lineWidth = 2; g.stroke() }
    if (near?.node !== undefined) { const at = to(near.at); if (at) this.ring(g, at, 8, '#fff') }
    g.restore();
  }
}
