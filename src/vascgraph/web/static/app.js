// The page: opens files, runs the pipeline and connects the controls to the 3D view and the slices.
import { Scene, RAMP as ramp, rampCss, LEVELS, MARKS } from './scene.js';
import { Slices } from './slices.js';
import { Editor } from './edit.js';
import { shared, has, text, answer } from './shared.js';

const $ = id => document.getElementById(id);
const chosen = name => document.querySelector(`input[name="${name}"]:checked`)?.value;
const choose = (name, value) => { const e = document.querySelector(`input[name="${name}"][value="${value}"]`); if (e) e.checked = true };
const STAGES = { download: 'Downloading the model', segment: 'Finding vessels', loading: 'Reading the volume' };
let about = {}, state = {}, layers = {}, graph = null, lastOpen = null, again = null, started = 0, stage = '', crop = [0, 0, 0, 1, 1, 1], seen = { raw: null, map: null, graph: null, flow: null, proposal: null, made: null, mapVersion: 0 }, editor = null, flow = null;

async function ask(path, body) {
  if (shared) return answer(path, body);
  const r = await fetch(path, body === undefined ? undefined : { method: 'POST', body: JSON.stringify(body) });
  if (!r.ok) { let text = `The server answered ${r.status}`; try { text = (await r.json()).error || text } catch { /* no details */ } throw new Error(text) }
  return r;
}
const get = async (path, body) => (await ask(path, body)).json();
const bytes = async (path, body) => (await ask(path, body)).arrayBuffer();
const show = (id, on) => { $(id).hidden = !on };
function fail(text) { $('error').textContent = text || ''; show('error', !!text) }
// ask before something drops changes that were made by hand
const sure = text => new Promise(done => { $('sure-text').textContent = text; $('sure').returnValue = 'cancel'; $('sure').onclose = () => done($('sure').returnValue === 'ok'); $('sure').showModal() });
const mayDrop = async (map = true, all = true) => { const e = state.edits, words = [map && e?.map.count && 'the vessel map', all && e?.graph.count && 'the graph'].filter(Boolean); return !words.length || sure(`You changed ${words.join(' and ')} by hand. This step drops those changes. Save ${words.length > 1 ? 'both' : 'it'} first if you want to keep them.`) };
const order = async (path, body) => { fail(''); try { await ask(path, body ?? {}); await poll() } catch (e) { fail(e.message) } };
const number = v => !Number.isFinite(v) ? '–' : v !== 0 && Math.abs(v) < .01 ? v.toExponential(1) : v >= 1e6 ? Math.round(v).toLocaleString() : (+v.toPrecision(4)).toLocaleString(undefined, { maximumFractionDigits: 4 });
const unitName = u => u === 'um' ? 'µm' : u === 'voxel' ? 'voxels' : u;
const size = n => n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
const facts = (id, rows) => $(id).replaceChildren(...rows.flatMap(([k, v]) => { const a = document.createElement('dt'), b = document.createElement('dd'); a.textContent = k; b.textContent = v; return [a, b] }));

// ---- views
let scene;
try {
  scene = new Scene($('space'), { fetchBricks: (id, list) => bytes(`api/bricks/${id}`, list), onPick: (hit, at) => picked(hit, at), onView: () => { scaleBar(); placeLabels(); editor?.draw3d() }, onWall: null,
    fetchWall: async (id, tile, detail) => shared ? { bytes: has(`mesh/${tile}`) ? await bytes(`api/mesh/${id}/${tile}`) : new ArrayBuffer(24), last: true } : { bytes: await bytes(`api/mesh/${id}/${tile}/${detail}`) } });
} catch {
  $('empty').textContent = 'The 3D view needs WebGL 2. Turn on hardware acceleration in this browser, or use a current Chrome, Edge, Firefox or Safari.';
}
const slices = new Slices($('slice'), {
  fetchSlice: async (id, axis, index) => { const r = await ask(`api/slice/${id}?axis=${axis}&index=${index}`); return { bytes: new Uint8Array(await r.arrayBuffer()), rows: +r.headers.get('X-Rows'), columns: +r.headers.get('X-Columns'), step: +r.headers.get('X-Step') } },
  outline: (k, at) => scene?.outline(k, at),
  onMove: () => { const n = slices.count(); $('slice-at').max = n - 1; $('slice-at').value = slices.at[slices.axis]; $('slice-out').textContent = `${slices.at[slices.axis] + 1} of ${n}` },
});

if (scene) scene.onWall = () => { if (slices.shown) slices.draw() };

// ---- what the server is doing
let timer, polling = false;
async function poll() {
  clearTimeout(timer);
  if (shared && seen.graph !== null) return;
  if (polling) { timer = setTimeout(poll, 100); return }
  polling = true;
  try {
    const now = await get('api/state');
    await follow(now);
    if ($('error').dataset.lost) { delete $('error').dataset.lost; fail(state.error) }
  } catch (e) {
    if (e instanceof TypeError) { fail('VascGraph is not running any more. Start it again and open the new address.'); $('error').dataset.lost = 1 } else fail(e.message);
  } finally { polling = false }
  if (shared) return;
  timer = setTimeout(poll, state.busy ? 400 : document.hidden ? 5000 : 2000);
}

async function follow(now) {
  const before = state; state = now;
  const { busy, source } = now;
  if (busy) {
    if (stage !== busy.stage) { stage = busy.stage; started = Date.now() }
    const part = busy.total > 0 ? busy.done / busy.total : 0, past = (Date.now() - started) / 1000;
    let text = STAGES[busy.stage] || busy.stage[0].toUpperCase() + busy.stage.slice(1);
    if (busy.total > 0) text += `, ${Math.floor(part * 100)}%`;
    if (part > .02 && past > 8) { const left = past / part - past; text += left > 90 ? `, about ${Math.round(left / 60)} minutes left` : left > 5 ? `, about ${Math.ceil(left / 10) * 10} seconds left` : '' }
    $('work-text').textContent = text;
    if (busy.total > 0) { $('work-bar').max = 1; $('work-bar').value = part } else $('work-bar').removeAttribute('value');
  } else stage = '';
  show('work', !!busy);
  kindChanged();
  for (const id of ['pick-file', 'pick-folder', 'browse', 'sample', 'spacing-apply', 'mask-pick', 'mask-browse', 'mask-apply', 'mask-off', 'nodes-every', 'largest', 'smooth', 'share-open', 'save-all', 'suggest', 'ask-ai', 'map-empty', 'map-pick', 'map-browse']) $(id).disabled = !!busy;
  if (now.error !== before.error || busy !== before.busy && !busy) fail(now.error);
  if (JSON.stringify(now.notes) !== JSON.stringify(before.notes)) $('notes').replaceChildren(...now.notes.map(t => { const p = document.createElement('p'); p.className = 'note'; p.textContent = t; return p }));
  if (now.choice && JSON.stringify(now.choice) !== JSON.stringify(before.choice)) askChoice(now.choice);
  if (JSON.stringify(source) !== JSON.stringify(before.source)) showSource(source);
  if (source?.top) { scene?.setTop(source.top); $('top').value = source.top }

  const fresh = now.layers.raw !== seen.raw, other = now.made !== seen.made || now.graph === null; // not when only its nodes, or a part of it, changed
  for (const name of ['raw', 'map']) if (now.layers[name] !== seen[name]) {
    const id = now.layers[name]; seen[name] = id;
    layers[name] = id === undefined ? null : { id, ...await get(`api/layer/${id}`) };
    if (name === 'map') { seen.mapVersion = now.map_version; if (layers.map) { choose('layer', 'map'); $('use-map').checked = true } }
  }
  if (now.map_version !== seen.mapVersion && layers.map) await editor.changed({ version: now.map_version, box: [0, 0, 0, ...layers.map.dims[0]], maxima: (await get(`api/layer/${layers.map.id}`)).maxima });
  if (fresh) { choose('layer', 'raw'); setCropAll(); aim(); looks() }
  if (now.graph !== seen.graph) { seen.graph = now.graph; seen.made = now.made; await loadGraph(); if (fresh || other && !layers.raw) aim(); if (graph && other) { choose('layer', 'none'); editor.graphMade() } if (other && graph?.box && crop.some((v, k) => v !== (k > 2 ? 1 : 0))) scene?.frame(graph.box) }
  if (now.flow !== seen.flow) { seen.flow = now.flow; await loadFlow() }
  if (now.proposal !== seen.proposal) { seen.proposal = now.proposal; if (now.proposal > (now.flow || 0)) await showProposal() }
  if (busy !== before.busy) marksChanged();
  mapChanged();
  if (busy !== before.busy) editor.panel();
  if (fresh || now.flow !== before.flow || now.graph !== before.graph || JSON.stringify(now.layers) !== JSON.stringify(before.layers)) refresh();
}

function aim() {
  const l = layers.raw;
  if (l) scene?.setLimits([...l.origin.map((o, k) => o - l.side[k] / 2), ...l.origin.map((o, k) => o + (l.dims[0][k] - .5) * l.side[k])]);
  else if (graph?.box) scene?.setLimits(graph.box);
}

function refresh() {
  editor.refresh();
  const any = !!(layers.raw || graph);
  show('empty', !any); show('tools', any); show('display', any && $('display-on').getAttribute('aria-expanded') === 'true');
  for (const name of ['raw', 'map']) document.querySelector(`input[name=layer][value=${name}]`).disabled = !layers[name];
  if (!layers.raw) choose('layer', 'none');
  document.querySelector('input[name=view][value=slices]').disabled = !layers.raw;
  if (!layers.raw && chosen('view') === 'slices') choose('view', '3d');
  const flat = chosen('view') === 'slices';
  scene?.setPad($('display-on').getAttribute('aria-expanded') === 'true' && any && innerWidth > 820 ? 244 : 0, editor.on && innerWidth > 820 ? 244 : 0);
  document.querySelector('input[name=layer][value=none]').disabled = flat;
  if (flat && chosen('layer') === 'none') choose('layer', 'raw');
  const name = chosen('layer'), layer = layers[name] || null;
  document.body.classList.toggle('slices', flat);
  show('plane', flat); show('space', !flat); show('graph-toggle', !!graph); show('graph-display', !!graph); show('graph-3d', !flat); show('smooth-row', $('drawn').value === 'smooth' && !shared); show('style', !flat);
  show('volume-display', !!layer && (!flat || !layer.is_map)); show('levels', !layer?.is_map); show('see', !flat); show('crop-display', !flat); show('top-display', !flat);
  $('help').textContent = flat ? 'Scroll to move through the slices, drag to move the picture. ' + ($('drawn').value === 'smooth' ? 'Lines show the smooth vessel walls.' : 'Circles show the vessels of the graph and their radius.') : 'Drag to turn, scroll to zoom, Shift and drag to move. Click a vessel to measure it, double-click to go to it.'; show('bar', !flat && any && !!unitOf()); show('legend', !!graph && !flat && $('colour').value === 'radius' && $('graph-on').checked);
  show('level-legend', !!flow && !flat && $('colour').value === 'level' && $('graph-on').checked); show('flow-display', !!flow); $('colour-level').disabled = !flow; show('labels', $('graph-on').checked); show('result', !!graph); show('save-map', !!layers.map);
  if (scene && scene.layer !== layer) { scene.setLayer(layer); looks() }
  const under = layer || layers.raw;
  slices.graph = graph; slices.links = graph?.sets.exact?.fine; slices.showGraph = $('graph-on').checked;
  if (editor.on) $('help').textContent = flat ? 'Scroll to move through the slices, hold Shift and drag to move the picture.' : 'Drag to turn, scroll to zoom, Shift and drag to move.';
  if (slices.layer !== under) slices.setLayer(under);
  slices.show(flat); slices.draw();
}

// ---- opening
function showSource(s) {
  show('file', !!s); $('drop').classList.toggle('small', !!s); show('run-panel', !!s?.size); show('spacing-form', !!s?.size);
  document.title = s ? `${s.name} – VascGraph` : 'VascGraph';
  if (!s) return;
  $('file-name').textContent = s.name;
  $('file-size').textContent = s.size ? `${s.size.join(' × ')} voxels (x, y, z), ${s.type.replace(/^[<>=|]/, '')}` : 'Saved graph';
  if (!s.size) return;
  s.spacing.forEach((v, k) => { $(['sx', 'sy', 'sz'][k]).value = +v.toPrecision(6) });
  $('unit').value = s.unit; show('spacing-note', !s.spacing_known && s.unit === 'voxel'); show('spacing-apply', false);
  show('mask-panel', true); show('mask-help', !s.mask); show('mask-add', !s.mask); show('mask-form', !!s.mask);
  if (s.mask) { $('mask-name').textContent = `Mask: ${s.mask.name}`; $('mask-grow').value = s.mask.grow; $('mask-unit').textContent = unitName(s.unit); $('mask-part').textContent = `Keeps ${number(+(s.mask.part * 100).toPrecision(2))}% of the volume.` }
  choose('kind', s.kind); $('threshold').value = 0; kindChanged();
}
for (const id of ['sx', 'sy', 'sz', 'unit']) $(id).oninput = () => show('spacing-apply', true);
$('spacing-form').onsubmit = async e => { e.preventDefault(); if (await mayDrop()) order('api/spacing', { spacing: ['sx', 'sy', 'sz'].map(id => +$(id).value), unit: $('unit').value || 'unit' }) };

async function upload(list, then = open) { // [[name, File]]
  if (!list.length || state.busy) return;
  fail('');
  const batch = crypto.getRandomValues(new Uint32Array(2)).join(''), total = list.reduce((n, [, f]) => n + f.size, 0);
  let before = 0, stopped = false, request;
  show('work', true); const stop = $('stop').onclick; $('stop').onclick = () => { stopped = true; request?.abort() };
  clearTimeout(timer);
  try {
    for (const [name, file] of list) {
      await new Promise((done, bad) => {
        request = new XMLHttpRequest(); request.open('POST', `api/upload?batch=${batch}&name=${encodeURIComponent(name)}`);
        request.upload.onprogress = e => { const p = (before + e.loaded) / Math.max(1, total); $('work-text').textContent = `Copying, ${Math.floor(p * 100)}% of ${size(total)}`; $('work-bar').max = 1; $('work-bar').value = p };
        request.onload = () => { if (request.status === 200) done(); else { let t; try { t = JSON.parse(request.responseText).error } catch { /* no details */ } bad(new Error(t || 'The file could not be copied.')) } };
        request.onerror = () => bad(new Error('The file could not be copied. There may be too little disk space.')); request.onabort = () => bad(new Error('Stopped.'));
        request.send(file);
      });
      before += file.size; if (stopped) throw new Error('Stopped.');
    }
    $('stop').onclick = stop; await then({ batch });
  } catch (e) { $('stop').onclick = stop; show('work', false); await poll(); fail(e.message) }
}
const open = async what => { if (!await mayDrop()) return; lastOpen = what; again = open; return order('api/open', what) };
const openMask = async what => { if (!await mayDrop()) return; lastOpen = what; again = openMask; return order('api/mask', what) };
$('mask-pick').onclick = () => $('input-mask').click();
$('input-mask').onchange = e => { const list = [...e.target.files].map(f => [f.name, f]); e.target.value = ''; upload(list, openMask) };
$('mask-browse').onclick = () => browse(openMask);
$('mask-form').onsubmit = async e => { e.preventDefault(); if (await mayDrop()) order('api/mask', { grow: +$('mask-grow').value }) };
$('mask-off').onclick = async () => { if (await mayDrop()) order('api/mask') };
$('pick-file').onclick = () => $('input-file').click();
$('pick-folder').onclick = () => $('input-folder').click();
for (const id of ['input-file', 'input-folder']) $(id).onchange = e => { const list = [...e.target.files].map(f => [f.webkitRelativePath || f.name, f]); e.target.value = ''; upload(list) };
$('sample').onclick = async () => { if (await mayDrop()) order('api/sample') };
$('stop').onclick = () => order('api/stop');

async function dropped(items) { // files and whole folders
  const out = [], walk = async (entry, path) => {
    if (entry.isFile) out.push([path + entry.name, await new Promise((a, b) => entry.file(a, b))]);
    else { const reader = entry.createReader(); for (;;) { const some = await new Promise((a, b) => reader.readEntries(a, b)); if (!some.length) break; for (const e of some) await walk(e, `${path}${entry.name}/`) } }
  };
  const entries = [...items].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
  for (const e of entries) await walk(e, '');
  return out;
}
let over = 0;
addEventListener('dragenter', () => { over++; document.body.classList.add('dragging') });
addEventListener('dragleave', () => { if (--over <= 0) { over = 0; document.body.classList.remove('dragging') } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', async e => { e.preventDefault(); over = 0; document.body.classList.remove('dragging'); try { await upload(await dropped(e.dataTransfer.items)) } catch (x) { fail(x.message) } });

let here = null, chosenFile = null; // what to do with the file that is picked
async function list(path) {
  try { here = await get(`api/list${path ? `?path=${encodeURIComponent(path)}` : ''}`) } catch (e) { fail(e.message); return }
  $('files-path').value = here.path;
  const join = name => here.path.endsWith(here.separator) ? here.path + name : here.path + here.separator + name;
  const row = (text, more, act) => { const li = document.createElement('li'), b = document.createElement('button'), s = document.createElement('span'); b.type = 'button'; b.textContent = text; s.textContent = more; b.append(s); b.onclick = act; li.append(b); return li };
  const pick = path => { $('files').close(); chosenFile({ path }) };
  $('files-list').replaceChildren(...here.up ? [row('Up one folder', '', () => list(here.up))] : [], ...here.folders.map(f => row(`${f.name}${here.separator}`, f.open ? 'volume' : 'folder', () => f.open ? pick(join(f.name)) : list(join(f.name)))), ...here.files.map(f => row(f.name, size(f.bytes), () => pick(join(f.name)))));
  $('files-list').scrollTop = 0;
}
const browse = async then => { chosenFile = then; await list(here?.path); $('files').showModal() };
$('browse').onclick = () => browse(open);
$('files').onsubmit = e => {
  const what = e.submitter?.value, path = $('files-path').value.trim();
  if (what === 'cancel') return;
  if (what === 'folder') { chosenFile({ path: here.path }); return }
  e.preventDefault();
  if (path === here.path) return;
  if (here.files.some(f => path.endsWith(here.separator + f.name)) || /\.\w+$/.test(path)) { $('files').close(); chosenFile({ path }) } else list(path);
};

function askChoice({ option, choices }) {
  const words = { channel: ['Choose a channel', 'channel'], time: ['Choose a time point', 'time point'], image: ['Choose an image', 'image'], raw: ['Describe this .raw file', ''] }[option], body = $('ask-body');
  $('ask-title').textContent = words[0];
  if (option === 'raw') {
    const field = (label, id, value) => { const l = document.createElement('label'); l.textContent = label; const i = document.createElement('input'); Object.assign(i, { id, type: 'number', min: 1, step: 1, required: true, value }); l.append(i); return l };
    const l = document.createElement('label'), s = document.createElement('select'); l.textContent = 'Voxel type'; s.id = 'raw-type';
    for (const t of ['uint8', 'uint16', 'int16', 'uint32', 'int32', 'float32', 'float64', '>u2', '>i2', '>f4']) s.add(new Option({ '>u2': 'uint16, big-endian', '>i2': 'int16, big-endian', '>f4': 'float32, big-endian' }[t] || t, t));
    l.append(s); body.replaceChildren(field('Columns (x)', 'raw-x', ''), field('Rows (y)', 'raw-y', ''), field('Slices (z)', 'raw-z', ''), l);
  } else {
    const s = document.createElement('select'); s.id = 'ask-which'; s.setAttribute('aria-label', words[1]);
    if (option === 'time') s.add(new Option('All of them: they are the slices of one stack', 'z'));
    choices.forEach((c, i) => s.add(new Option(c ? `${i + 1}: ${c}` : `${words[1][0].toUpperCase()}${words[1].slice(1)} ${i + 1}`, i)));
    if (option === 'time') s.selectedIndex = 1;
    body.replaceChildren(s);
  }
  $('ask').onsubmit = e => {
    if (e.submitter?.value !== 'ok') return;
    const more = option === 'raw' ? { shape: ['raw-x', 'raw-y', 'raw-z'].map(id => +$(id).value), dtype: $('raw-type').value } : { [option]: $('ask-which').value === 'z' ? 'z' : +$('ask-which').value };
    again({ ...lastOpen, ...more });
  };
  $('ask').showModal();
}

// ---- running
function kindChanged() {
  const mine = byHand(), used = mine && $('use-map').checked, raw = chosen('kind') === 'raw' && !used;
  show('use-map-row', mine); show('raw-options', raw); show('raw-more', raw); show('map-more', !raw && !used); show('run-note', !!state.edits?.graph.count);
  show('torch', raw && !about.torch && about.can_torch); show('no-torch', raw && !about.torch && !about.can_torch); $('run').disabled = !!state.busy || raw && !about.torch;
}
const byHand = () => { const m = state.edits?.map; return !!layers.map && !!m && (m.count > 0 || m.start === 'empty' || m.start === 'file') };
const mapChanged = () => { kindChanged(); show('save-edits', !!(state.edits?.map.count || state.edits?.graph.count)) };
for (const e of document.querySelectorAll('input[name=kind]')) e.onchange = kindChanged;
$('use-map').onchange = kindChanged;
$('model').onchange = () => { const m = about.models.find(m => m.id === $('model').value); $('licence').textContent = m ? `${m.megabytes} MB, downloaded once. Licence: ${m.licence.split('; ')[0]}.` : '' };
$('probability').oninput = () => { $('probability-out').textContent = $('probability').value };
$('run-panel').onsubmit = e => { e.preventDefault(); run(byHand() && $('use-map').checked) };
async function run(useMap) {
  if (!useMap && chosen('kind') === 'raw' && !await mayDrop(true, false)) return;
  const d = layers.raw.dims[0], part = [0, 1, 2].map(k => [Math.floor(crop[k] * d[k]), Math.ceil(crop[k + 3] * d[k])]);
  order('api/run', {
    use_map: useMap, kind: chosen('kind'), crop: part, model: $('model').value, vessels: chosen('vessels'), probability: +$('probability').value, thick: $('thick').checked, threshold: +$('threshold').value,
    accuracy: $('accuracy').checked, grid: +$('grid').value || null, margin: +$('margin').value || 16, block: Math.max(100, 4 * +$('margin').value || 0), threads: +$('threads').value || null,
  });
}

// ---- the graph
// the links to draw: smooth walls need one set, and tubes and centrelines the other
async function loadSet(g, name = $('drawn').value === 'smooth' ? 'smooth' : 'exact') {
  if (g.sets[name]) return;
  const [fine, fineIds, coarse, coarseIds] = await Promise.all(['fine', 'fine_ids', 'coarse', 'coarse_ids'].map(n => bytes(`api/graph/${name}_${n}`)));
  g.sets[name] = { blocks: g.blocks[name], fine: new Float32Array(fine), fineIds: new Uint32Array(fineIds), coarse: new Float32Array(coarse), coarseIds: new Uint32Array(coarseIds) };
}
async function nodesShown() {
  const g = graph, on = $('nodes').checked;
  if (on && g && !g.nodesReady) { g.nodesReady = true; const at = new Float32Array(await bytes('api/graph/nodes')); if (graph !== g) return; scene?.addMarks('nodes', at) }
  scene?.setMarks('nodes', $('nodes').checked);
}
async function loadGraph() {
  pickVessel(null); editor.graphChanged();
  if (seen.graph === null) { graph = null; flow = null; marks.clear(); scene?.setGraph(null); marksChanged(); return }
  const id = seen.graph, info = await get('api/graph/info');
  const [junctions, ends, table, partOf, endNodes] = await Promise.all(['junctions', 'ends', 'vessels', 'parts', 'end_nodes'].map(n => bytes(`api/graph/${n}`)));
  if (seen.graph !== id) return;
  const s = state.source, scale = s.spacing ? 1 / Math.min(...s.spacing) : info.scale;
  graph = { ...info, id, sets: {}, tileSide: info.tile_side, partOf: new Uint32Array(partOf), junctions: new Float32Array(junctions), ends: new Float32Array(ends), table: new Float32Array(table), endNodes: new Uint32Array(endNodes) };
  keepMarks();
  if (!showsSet) { showsSet = true; $('shows').value = info.unit === 'mm' ? 'arteries' : 'both' }
  graph.range = info.radius_range.map(r => r * scale);
  await loadSet(graph);
  if (seen.graph !== id) return;
  scene?.setGraph(graph); showFlow(); marksChanged(); if (editor.on) loadExact();
  for (const n of ['junctions', 'ends']) scene?.setMarks(n, $(n).checked);
  if ($('nodes').checked) nodesShown();
  $('nodes-every').value = info.node_spacing === null ? '' : [...$('nodes-every').options].some(o => o.value === String(info.node_spacing)) ? String(info.node_spacing) : 'own';
  if (info.node_spacing !== null) $('nodes-own').value = info.node_spacing;
  show('nodes-own-row', $('nodes-every').value === 'own');
  $('largest').checked = info.largest;
  $('largest-note').textContent = info.largest ? `Kept 1 of ${info.parts_made.toLocaleString()} parts, with ${number(info.length_share * 100)}% of the vessel length. The original graph is kept.` : 'Leaves out the small pieces that are not connected to it, for the numbers and the files below.';
  $('smooth').value = [...$('smooth').options].some(o => o.value === String(info.smooth)) ? String(info.smooth) : '1';
  const u = unitName(info.unit);
  facts('numbers', [['Vessels', info.vessels.toLocaleString()], ['Junctions', info.junctions.toLocaleString()], ['Vessel ends', info.ends.toLocaleString()], ['Loops', info.loops.toLocaleString()], ['Connected parts', info.parts.toLocaleString()], [`Total length (${u})`, number(info.total_length)], [`Mean radius (${u})`, number(info.line_radius)], [`Vessel volume (${u}³)`, number(info.volume)], ['Nodes', info.nodes.toLocaleString()], [`Mean node distance (${u})`, number(info.total_length / Math.max(1, info.edges))]]);
  $('legend-low').textContent = number(info.radius_range[0]); $('legend-high').textContent = `${number(info.radius_range[1])} ${u} radius`;
  histogram(info.radii, u);
}
function histogram({ edges, counts }, unit) {
  const svg = $('radii'), w = 300, h = 120, top = Math.max(...counts, 1e-9), n = counts.length, tag = (name, a, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', name); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; return e };
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svg.replaceChildren(...counts.map((c, i) => { const b = tag('rect', { x: i * w / n + .5, width: w / n - 1, y: 96 - c / top * 92, height: c / top * 92 }); b.append(tag('title', {}, `${number(edges[i])} to ${number(edges[i + 1])} ${unit}: length ${number(c)} ${unit}`)); return b }), tag('line', { x1: 0, x2: w, y1: 96.5, y2: 96.5 }), tag('text', { x: 0, y: 113 }, '0'), tag('text', { x: w, y: 113, 'text-anchor': 'end' }, n ? `radius ${number(edges[n])} ${unit}` : ''));
}
function pickVessel(hit) {
  show('vessel', !!hit); scene?.setChosen(hit?.vessel); if (!hit) choosePlace(null);
  if (!hit) return;
  const [length, radius, volume, bend] = graph.table.subarray(hit.vessel * 4, hit.vessel * 4 + 4), u = unitName(graph.unit);
  $('vessel-name').textContent = `Vessel ${hit.vessel}`;
  facts('vessel-numbers', [[`Length (${u})`, number(length)], [`Mean radius (${u})`, number(radius)], [`Volume (${u}³)`, number(volume)], ['Tortuosity', bend < 1e30 ? number(bend) : 'closed loop'], ['Connected part', hit.part + 1], ...flow ? [['Branching level', flow.levels[hit.vessel] || 'not reached'], ...Number.isFinite(flow.shares[hit.vessel]) ? [['Share of the blood', `${number(+(flow.shares[hit.vessel] * 100).toPrecision(2))}%`]] : []] : []]);
}
// ---- sources and sinks
// marks: what the user is choosing, by node number. flow: the directed graph that was made from them.
const marks = new Map(), ROLES = { source: 'Source', sink: 'Sink' };
let showsSet = false, chosenNode = null, usedMarks = '[]', madeMarks = new Map(), labels = [];
const markKey = () => JSON.stringify([...marks.values()].filter(m => m.role).map(m => [m.node, m.role]).sort((a, b) => a[0] - b[0]));
const byRole = role => [...marks.values()].filter(m => m.role === role);
const endAt = i => ({ node: graph.endNodes[2 * i], vessel: graph.endNodes[2 * i + 1], at: [...graph.ends.subarray(4 * i, 4 * i + 3)], r: graph.ends[4 * i + 3] });
const allEnds = () => graph.list ||= Array.from({ length: graph.endNodes.length / 2 }, (_, i) => endAt(i));
const endOf = node => (graph.byNode ||= new Map(allEnds().map(e => [e.node, e]))).get(node);
const placeKey = at => at.map(v => v.toFixed(2)).join();

function keepMarks() { // other nodes or parts are shown now: find the same places in the new graph
  const at = new Map(allEnds().map(e => [placeKey(e.at), e])), old = [...marks.values()];
  marks.clear(); chosenNode = null;
  for (const m of old) { const e = at.get(placeKey(m.at)); if (e) marks.set(e.node, { ...m, ...e }) }
}
function setRole(node, role, more = {}) { // role: source, sink, or null for undecided
  const e = marks.get(node) || endOf(node);
  if (e) marks.set(node, { ...e, ...more, role });
}
function names() { // Source 1, Source 2, Sink 1: the widest first
  for (const role of ['source', 'sink', null]) byRole(role).sort((a, b) => b.r - a.r || a.node - b.node).forEach((m, i) => { m.name = role ? `${ROLES[role]} ${i + 1}` : `Undecided ${i + 1}`; m.kind = role || 'unsure' });
}
function choosePlace(node, go = false) {
  const before = chosenNode; chosenNode = node;
  const m = node === null ? null : marks.get(node) || endOf(node);
  scene?.replaceMarks('target', m ? [...m.at, m.r] : []);
  if (go && m) scene?.goTo(m.at, m.r);
  show('end', !!m && !shared);
  if (m) { $('end-name').textContent = marks.get(node)?.name || 'Open end near your click'; choose('end-role', marks.get(node)?.role || '') }
  if (before !== node) drawList();
}
function marksChanged() { // redraw everything that shows the marks
  names();
  const count = r => byRole(r).length, [s, k, u] = [count('source'), count('sink'), count(null)], key = markKey(), changed = key !== usedMarks || !!flow && $('levels-from').value !== flow.levels_from && s && k;
  for (const [kind, role] of [['source', 'source'], ['sink', 'sink'], ['unsure', null]]) scene?.replaceMarks(kind, graph ? byRole(role).flatMap(m => [...m.at, m.r]) : []);
  choosePlace(marks.has(chosenNode) || !$('vessel').hidden ? chosenNode : null);
  const words = [[s, 'source'], [k, 'sink'], [u, 'undecided']].filter(([n]) => n).map(([n, w]) => `${n.toLocaleString()} ${w}${n > 1 && w !== 'undecided' ? 's' : ''}`);
  $('marks-head').textContent = words.join(', '); show('marks-head', marks.size > 0); show('marks', marks.size > 0);
  show('flow-change', !shared && (marks.size > 0 || !!flow)); show('from-row', s > 0 && k > 0); show('others', s + k > 0);
  show('labels-row', marks.size > 0); show('photo-labels-row', marks.size > 0);
  $('direct').textContent = !flow ? 'Make the directed graph' : s + k ? 'Make the directed graph again' : 'Remove the directions';
  $('direct').disabled = !!state.busy || !changed; $('marks-undo').disabled = !!state.busy || key === usedMarks && !u; show('marks-undo', !!flow);
  $('direct-note').textContent = [flow && changed ? 'The view and the files still show the directions made before your changes.' : flow ? 'Up to date. Change a role above to make it again.' : !(s + k) && marks.size ? 'Set at least one end to source or sink.' : '', u && s + k ? `Undecided ends are not used.` : ''].filter(Boolean).join(' ');
  show('direct-note', !!$('direct-note').textContent);
  drawList(); drawLabels();
}
function drawList() {
  const u = graph ? unitName(graph.unit) : '', order = { source: 0, unsure: 1, sink: 2 };
  const all = [...marks.values()].sort((a, b) => order[a.kind] - order[b.kind] || b.r - a.r || a.node - b.node), most = 300;
  const shown = all.filter((m, i) => i < most || m.node === chosenNode);
  const top = $('marks').scrollTop;
  $('marks').replaceChildren(...shown.map(m => {
    const li = document.createElement('li'), name = document.createElement('button'), dot = document.createElement('i'), why = document.createElement('p');
    dot.className = `dot ${m.kind}`; name.type = 'button'; name.className = 'mark-name'; name.append(dot, m.name); name.title = 'Show it in the 3D view';
    li.classList.toggle('chosen', m.node === chosenNode); li.dataset.node = m.node;
    li.onclick = e => { if (!e.target.closest('select,button:not(.mark-name)')) { choose('view', '3d'); refresh(); pickVessel(null); choosePlace(m.node, true) } };
    why.textContent = [`Node ${m.node}, radius ${number(m.radius ?? m.r / (graph.scale || 1))} ${u}`, [m.role && m.confidence && `${m.confidence} confidence`, m.why].filter(Boolean).join(': ')].filter(Boolean).map(t => t[0].toUpperCase() + t.slice(1)).join('. ');
    li.append(name);
    if (!shared) {
      const s = document.createElement('select'); s.setAttribute('aria-label', `Role of ${m.name}`);
      s.append(new Option('Source', 'source'), new Option('Sink', 'sink')); if (!m.role) s.add(new Option('Undecided', 'unsure'), 0); s.add(new Option('Remove', 'none')); s.value = m.kind;
      s.onchange = () => { if (s.value === 'none') marks.delete(m.node); else setRole(m.node, s.value, { why: 'set by hand', confidence: null }); marksChanged() };
      li.append(s);
    }
    li.append(why);
    const same = m.role && m.tree ? all.filter(o => o.tree === m.tree && o.role !== m.role) : [];
    if (same.length && !shared) { const b = document.createElement('button'); b.type = 'button'; b.textContent = `Also ${ROLES[m.role].toLowerCase()} for ${same.length} other end${same.length > 1 ? 's' : ''} of this wide vessel tree`; b.onclick = () => { for (const o of same) setRole(o.node, m.role, { why: `same tree as ${m.name}`, confidence: null }); marksChanged() }; li.append(b) }
    return li;
  }), ...all.length > shown.length ? [Object.assign(document.createElement('li'), { textContent: `and ${(all.length - shown.length).toLocaleString()} more thin ends` })] : []);
  $('marks').scrollTop = top;
  const li = $('marks').querySelector('.chosen'); if (li) li.scrollIntoView({ block: 'nearest' });
}
function drawLabels() { // names in the 3D view; with many sinks, only those of the widest
  let left = 40;
  const some = $('labels-on').checked && graph ? [...byRole('source'), ...byRole(null), ...byRole('sink').sort((a, b) => b.r - a.r)].filter(m => m.node === chosenNode || left-- > 0) : [];
  labels = some.map(m => { const e = document.createElement('span'); e.className = m.kind; e.textContent = m.name; e.classList.toggle('chosen', m.node === chosenNode); return { m, e } });
  $('labels').replaceChildren(...labels.map(l => l.e)); placeLabels();
}
function placeLabels() {
  const taken = []; // a label that would cover an earlier one is left out; sources come first
  for (const l of [...labels].sort((a, b) => (b.m.node === chosenNode) - (a.m.node === chosenNode))) {
    const p = scene?.place(l.m.at), x = p?.[0] + 10, y = p?.[1] - 26, w = l.e.textContent.length * 7 + 16;
    l.e.hidden = !p || taken.some(t => Math.abs(t[1] - y) < 20 && x < t[0] + t[2] && t[0] < x + w);
    if (!l.e.hidden) { taken.push([x, y, w]); l.e.style.transform = `translate(${x}px,${y}px)` }
    l.e.classList.toggle('chosen', l.m.node === chosenNode);
  }
}
function picked(hit, [x, y]) { // a click in the 3D view: a mark, or a vessel and its nearest open end
  if (editor.on) { editor.click([x, y]); return }
  let best = 14, mark = null;
  if ($('graph-on').checked) for (const m of marks.values()) { const p = scene.place(m.at), d = p ? Math.hypot(p[0] - x, p[1] - y) : 1e9; if (d < best) { best = d; mark = m } }
  if (mark) { const v = mark.vessel ?? hit?.vessel; if (v !== undefined) pickVessel({ vessel: v, part: graph.partOf[v] }); choosePlace(mark.node); return }
  pickVessel(hit);
  if (!hit) return;
  const near = allEnds().filter(e => e.vessel === hit.vessel).map(e => [Math.hypot(...e.at.map((v, k) => v - hit.point[k])), e]).sort((a, b) => a[0] - b[0])[0];
  choosePlace(near ? near[1].node : null);
}
for (const e of document.querySelectorAll('input[name=end-role]')) e.onchange = () => { if (e.value) setRole(chosenNode, e.value, { why: 'set by hand', confidence: null }); else marks.delete(chosenNode); marksChanged() };
const say = text => { $('flow-note').textContent = text; show('flow-note', !!text) };
$('suggest').onclick = async () => {
  fail(''); say('');
  try {
    const kind = $('shows').value, found = await get(`api/openings?vessels=${kind}`);
    marks.clear();
    for (const o of found) setRole(o.node, o.role, { why: o.reason, confidence: o.confidence, tree: kind === 'both' ? o.tree : null, radius: o.radius });
    say(!found.length ? 'No likely openings were found. Click a vessel in the 3D view near its open end.' : kind === 'both' ? 'These wide ends belong to arteries or veins, and the shape cannot tell which. Set each one to source or sink.' : 'These are suggestions from the vessel widths. Check them in the list, and click a name to see the place.');
    marksChanged();
  } catch (e) { fail(e.message) }
};
const others = role => { const word = ROLES[role].toLowerCase(); for (const e of allEnds()) if (!marks.get(e.node)?.role) setRole(e.node, role, { why: `set with all other ends`, confidence: null }); say(`All other ends are ${word}s now.`); marksChanged() };
$('others-sink').onclick = () => others('sink'); $('others-source').onclick = () => others('source');
$('marks-clear').onclick = () => { marks.clear(); say(''); marksChanged() };
$('marks-undo').onclick = () => { say(''); takeMarks(); marksChanged() };
$('levels-from').onchange = marksChanged; $('labels-on').onchange = drawLabels;
$('direct').onclick = () => { say(''); const list = role => byRole(role).map(m => m.node), sources = list('source'), sinks = list('sink'); order('api/direct', { sources, sinks, levels_from: sources.length && sinks.length ? $('levels-from').value : null, notes: [...marks.values()].filter(m => m.role).map(m => ({ node: m.node, reason: m.why, confidence: m.confidence })) }) };

function takeMarks() { // the marks of the directed graph, with the reasons that are saved in it
  const old = new Map([...madeMarks, ...marks]);
  marks.clear();
  for (const m of flow?.marks || []) marks.set(m.node, { tree: old.get(m.node)?.tree, radius: old.get(m.node)?.radius, ...m, vessel: endOf(m.node)?.vessel });
  if (flow) $('levels-from').value = flow.levels_from;
}
async function loadFlow() {
  const id = seen.flow, first = !flow;
  if (id === null) { flow = null; usedMarks = '[]'; madeMarks = new Map() } else {
    const [info, ...data] = await Promise.all([get('api/flow/info'), ...['levels', 'shares', 'arrows', 'arrow_levels', 'estimates', 'estimate_levels'].map(n => bytes(`api/flow/${n}`))]);
    if (seen.flow !== id) return;
    flow = { ...info, levels: new Uint32Array(data[0]), shares: new Float32Array(data[1]), arrows: new Float32Array(data[2]), arrowLevels: new Uint32Array(data[3]), estimates: new Float32Array(data[4]), estimateLevels: new Uint32Array(data[5]) };
    flow.top = Math.max(1, info.levels); takeMarks(); usedMarks = markKey(); madeMarks = new Map(marks);
    $('most').max = flow.top; $('most').value = flow.top;
    if (first) $('colour').value = 'level';
  }
  if (!flow && $('colour').value === 'level') $('colour').value = 'radius';
  scene?.setColouring($('colour').value);
  showFlow(); pickVessel(null); marksChanged();
}
function showFlow() {
  if (!graph) return;
  scene?.setFlow(flow); scene?.setArrows($('arrows').checked); mostShown();
  show('flow-numbers', !!flow); if (!flow) return;
  const share = v => `${number(+(v * 100).toPrecision(3))}%`, dead = flow.reached_share - flow.carries_share;
  facts('flow-numbers', [['Branching levels', flow.top], ['Vessel length reached', share(flow.reached_share)], ['Direction certain', share(flow.certain_share)], ...dead > .0005 ? [['Dead ends, without flow', share(dead)]] : []]);
  $('level-legend').replaceChildren(document.createTextNode(flow.top > 8 ? 'Branching level (colours repeat after 8)' : 'Branching level'), document.createElement('div'));
  $('level-legend').lastChild.append(...LEVELS.slice(0, flow.top).map((c, i) => { const s = document.createElement('span'), b = document.createElement('i'); b.style.background = c; s.append(b, levelNames(i)); return s }));
}
const levelNames = i => { const all = []; for (let n = i + 1; n <= flow.top; n += 8) all.push(n); return all.length > 2 ? `${all[0]}, ${all[1]}…` : all.join(', ') };
function mostShown() { const n = +$('most').value; $('most-out').textContent = !flow || n >= flow.top ? 'all' : n === 1 ? 'only 1' : `1 to ${n}`; scene?.setMost(!flow || n >= flow.top ? 0xffffffff : n) }
$('most').oninput = mostShown; $('arrows').onchange = () => scene?.setArrows($('arrows').checked);

$('ask-ai').onclick = () => { show('ai-missing', !about.ai); show('ai-key-set', !!about.ai_key); $('ai-key').required = !about.ai_key; $('ai-ok').disabled = !about.ai; $('ai').showModal() };
$('ai').onsubmit = e => { if (e.submitter?.value === 'ok') { say(''); order('api/ask-ai', { vessels: $('shows').value, about: $('ai-about').value, key: $('ai-key').value }) } };
async function showProposal() {
  if (seen.proposal === null) return;
  const p = await get('api/proposal'); if (!p) return;
  marks.clear();
  for (const o of p.openings) setRole(o.node, o.role, { why: o.reason, confidence: o.confidence });
  if (p.rest !== 'neither') for (const e of allEnds()) if (!marks.has(e.node)) setRole(e.node, p.rest, { why: 'set with all other ends by the AI', confidence: null });
  say(`Proposal of the AI, for you to check: ${p.summary} (${p.tokens.toLocaleString()} tokens used)`); marksChanged();
}
$('vessel-close').onclick = () => pickVessel(null);
async function download(what) {
  fail(''); const b = document.querySelector(`[data-as=${what}]`); if (b) b.disabled = true;
  try {
    const r = await ask(`api/export/${what}`), given = r.headers.get('Content-Disposition');
    save(await r.blob(), given ? decodeURIComponent(given.split("''")[1]) : `${page.stem}_${{ csv: 'graph_csv.zip', vessels: 'vessels.csv' }[what]}`);
  } catch (e) { fail(e.message) } finally { if (b) b.disabled = false }
}
for (const b of document.querySelectorAll('[data-as]')) b.onclick = () => download(b.dataset.as);
function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000) }

$('nodes-every').onchange = () => { const v = $('nodes-every').value; show('nodes-own-row', v === 'own'); if (v !== 'own') order('api/nodes', { spacing: v ? +v : null }) };
$('largest').onchange = () => order('api/largest', { only: $('largest').checked });
$('nodes-own-row').onsubmit = e => { e.preventDefault(); order('api/nodes', { spacing: +$('nodes-own').value }) };

$('share-open').onclick = () => {
  $('share-title').value ||= (state.source?.name || 'Vessels').split('.')[0]; show('share-image-row', !!layers.raw && !layers.raw.is_map); $('share').showModal();
};
$('share').onsubmit = async e => {
  if (e.submitter?.value !== 'ok') return;
  e.preventDefault(); fail('');
  $('share-ok').disabled = true; $('share-ok').textContent = 'Making the page…';
  try {
    const r = await ask('api/share', { title: $('share-title').value, notes: $('share-notes').value, image: $('share-image').checked }), blob = await r.blob();
    save(blob, decodeURIComponent(r.headers.get('Content-Disposition').split("''")[1])); $('share').close();
    $('share-done').textContent = `Saved in your downloads folder (${size(blob.size)}). Send that one file, and it opens in any browser.`; show('share-done', true);
  } catch (x) { $('share').close(); fail(x.message) } finally { $('share-ok').disabled = false; $('share-ok').textContent = 'Save the page' }
};

// ---- display
function looks() {
  const low = +$('low').value / 255, high = Math.max(+$('high').value / 255, low + .02), l = layers[chosen('layer')] || layers.raw;
  scene?.setWindow(low, high); slices.setWindow(low, high);
  scene?.setLook(chosen('style')); scene?.setOpacity(+$('opacity').value);
  if (l) for (const [id, v] of [['low', low], ['high', high]]) $(`${id}-out`).textContent = l.is_map ? '' : number(l.low + v * (l.high - l.low));
}
for (const e of [...document.querySelectorAll('input[name=style]'), $('low'), $('high'), $('opacity')]) e.oninput = looks;
for (const e of document.querySelectorAll('input[name=view],input[name=layer]')) e.onchange = refresh;
$('graph-on').onchange = () => { scene?.setGraphShown($('graph-on').checked); refresh() };
$('drawn').onchange = async () => { const g = graph; if (g) { await loadSet(g); if (graph !== g) return } scene?.setStyle($('drawn').value); refresh() };
$('smooth').onchange = () => order('api/look', { smooth: +$('smooth').value });
$('nodes').onchange = () => { if ($('nodes').checked && $('drawn').value === 'smooth') { $('drawn').value = 'lines'; $('drawn').onchange() } nodesShown() }; // walls would hide them
for (const e of document.querySelectorAll('input[name=back]')) e.onchange = () => { scene?.setBack(chosen('back')); $('space').classList.toggle('white', chosen('back') === 'white') };
$('colour').onchange = () => { scene?.setColouring($('colour').value); refresh() };
for (const n of ['junctions', 'ends']) $(n).onchange = () => scene?.setMarks(n, $(n).checked);
$('reset').onclick = () => { scene?.reset(); slices.fit(); slices.draw() };
$('top').onchange = () => { const top = $('top').value; scene?.setTop(top); if (!shared) order('api/top', { top }) };
$('picture').onclick = () => $('photo').showModal();
$('photo').onsubmit = async e => {
  if (e.submitter?.value !== 'ok') return;
  const flat = chosen('view') === 'slices', times = +$('photo-size').value, c = flat ? $('slice') : await scene.picture(times), out = document.createElement('canvas'), g = out.getContext('2d');
  out.width = c.width; out.height = c.height; g.drawImage(c, 0, 0);
  if (!flat) {
    const k = c.width / $('space').clientWidth, white = chosen('back') === 'white', bar = barLength(), u = unitOf();
    g.fillStyle = white ? '#17191f' : '#eceef2'; g.font = `${15 * k}px system-ui, sans-serif`; g.textBaseline = 'alphabetic';
    if ($('photo-bar').checked && bar) { const w = bar.pixels * k, x = c.width - 24 * k - w, y = c.height - 24 * k; g.fillRect(x, y, w, 4 * k); g.textAlign = 'center'; g.fillText(`${number(bar.length)} ${u}`, x + w / 2, y - 8 * k) }
    if ($('photo-labels').checked && $('graph-on').checked) for (const m of [...marks.values()].filter(m => labels.some(l => l.m === m && !l.e.hidden))) {
      const p = scene.place(m.at, $('space').clientWidth, $('space').clientHeight, 0); if (!p) continue;
      const tone = MARKS[m.kind === 'source' && white ? 'white' : 'black'][m.kind], ink = g.fillStyle; g.save(); g.font = `600 ${12 * k}px system-ui, sans-serif`; const w = g.measureText(m.name).width + 14 * k, x = (p[0] + 10) * k, y = (p[1] - 26) * k;
      g.fillStyle = tone; g.strokeStyle = '#111318'; g.lineWidth = k; g.beginPath(); g.roundRect(x, y, w, 20 * k, 9 * k); g.fill(); g.stroke(); g.fillStyle = m.kind === 'source' && white ? '#fff' : '#111318'; g.textAlign = 'left'; g.fillText(m.name, x + 7 * k, y + 14.5 * k); g.restore(); g.fillStyle = ink;
    }
    if ($('photo-legend').checked && flow && $('graph-on').checked && $('colour').value === 'level') {
      const ink = g.fillStyle, y = c.height - 34 * k; g.font = `${13 * k}px system-ui, sans-serif`; g.textAlign = 'left'; g.fillText($('level-legend').firstChild.data, 24 * k, y - 8 * k); g.textAlign = 'center';
      LEVELS.slice(0, flow.top).forEach((tone, i) => { g.fillStyle = tone; g.fillRect((24 + 42 * i) * k, y, 38 * k, 10 * k); g.fillStyle = ink; g.fillText(levelNames(i), (43 + 42 * i) * k, y + 26 * k) });
    }
    if ($('photo-legend').checked && graph && $('graph-on').checked && $('colour').value === 'radius') {
      const y = c.height - 30 * k, w = 140 * k, low = $('legend-low').textContent, x = 24 * k, fill = g.createLinearGradient(x, 0, x + w, 0); ramp.forEach((c, i) => fill.addColorStop(i / (ramp.length - 1), c));
      const ink = g.fillStyle; g.fillStyle = fill; g.fillRect(x, y, w, 10 * k); g.fillStyle = ink; g.textAlign = 'left'; g.fillText(low, x, y - 8 * k); g.textAlign = 'right'; g.fillText(number(graph.radius_range[1]), x + w, y - 8 * k); g.textAlign = 'left'; g.fillText(`radius (${u})`, x + w + 10 * k, y + 10 * k);
    }
  }
  out.toBlob(b => save(b, `${(state.source?.name || 'vascgraph').split('.')[0]}.png`), 'image/png');
};
const unitOf = () => graph ? unitName(graph.unit) : state.source?.unit ? unitName(state.source.unit) : '';
function barLength() { // a round length that takes up to 160 pixels in the middle of the view
  const s = state.source, scale = s?.spacing ? 1 / Math.min(...s.spacing) : graph?.scale; if (!scale || !scene) return null;
  const one = scene.perLength * scale, most = 160 / one, ten = 10 ** Math.floor(Math.log10(most)), length = [5, 2, 1].find(v => v * ten <= most) * ten;
  return Number.isFinite(length) ? { length, pixels: length * one } : null;
}
function scaleBar() { const b = barLength(); if (!b) return; $('bar-line').style.width = `${b.pixels}px`; $('bar-text').textContent = `${number(b.length)} ${unitOf()}` }
$('display-on').onclick = () => { const on = $('display-on').getAttribute('aria-expanded') !== 'true'; $('display-on').setAttribute('aria-expanded', on); show('display', on); document.body.classList.toggle('wide', !on); refresh() };
$('display').onsubmit = e => e.preventDefault();
document.querySelector('#legend i').style.background = rampCss;

const bars = ['x', 'y', 'z'].flatMap((axis, k) => {
  const row = document.createElement('div'); row.append(axis);
  const pair = [0, 1].map(end => { const i = document.createElement('input'); Object.assign(i, { type: 'range', min: 0, max: 1, step: .005, value: end, id: `crop-${axis}${end}`, ariaLabel: `${axis}, ${end ? 'to' : 'from'}` }); row.append(i); return i });
  pair.forEach((i, end) => { i.oninput = () => { const other = +pair[1 - end].value; if (end ? +i.value < other + .01 : +i.value > other - .01) i.value = end ? other + .01 : other - .01; crop[k + 3 * end] = +i.value; cropped() } });
  $('crop').append(row); return pair;
});
function cropped() {
  scene?.setClip(crop);
  const part = crop.some((v, k) => v !== (k > 2 ? 1 : 0)), d = layers.raw?.dims[0];
  show('crop-note', part && !!d);
  if (d) $('crop-note').textContent = `Only the cropped part will be used: ${[0, 1, 2].map(k => Math.ceil(crop[k + 3] * d[k]) - Math.floor(crop[k] * d[k])).join(' × ')} voxels.`;
}
function setCropAll() { crop = [0, 0, 0, 1, 1, 1]; bars.forEach((b, i) => { b.value = i % 2 }); cropped() }
$('crop-reset').onclick = setCropAll;

for (const e of document.querySelectorAll('input[name=axis]')) e.onchange = () => slices.turn(chosen('axis'));
$('slice-at').oninput = () => slices.go(+$('slice-at').value);
$('slice-in').onclick = () => slices.scale(1.4); $('slice-away').onclick = () => slices.scale(1 / 1.4);

// ---- changes by hand
async function loadExact() { // the links and nodes as they are, which the tools for the graph work on
  const g = graph; if (!g) return;
  await loadSet(g, 'exact');
  if (!g.spots) {
    const at = new Float32Array(await bytes('api/graph/nodes')), used = new Uint8Array(at.length / 4), key = (a, o) => `${a[o]},${a[o + 1]},${a[o + 2]}`, places = new Set(), L = g.sets.exact.fine;
    for (let o = 0; o < L.length; o += 4) places.add(key(L, o));
    for (let i = 0; i < used.length; i++) used[i] = places.has(key(at, 4 * i));
    g.links = Uint32Array.from(used.keys()).filter(i => used[i]); g.spots = at; // nodes without a vessel cannot be seen, so they are left out
  }
  if (graph === g) { slices.links = g.sets.exact.fine; editor.redraw() }
}
function setDrawn(style, nodes) {
  const before = $('drawn').value; $('drawn').value = style; $('nodes').checked = nodes; nodesShown();
  if (style !== before && graph) $('drawn').onchange();
}
editor = new Editor({
  $, show, choose, chosen, get, order, fail, number, scene, slices, seen, refresh, looks, run, browse, download, setDrawn, loadExact, mapChanged,
  get state() { return state }, get layers() { return layers }, get graph() { return graph },
  closeVessel: () => pickVessel(null), isMap: () => chosen('kind') === 'map', threshold: () => +$('threshold').value || 0,
  setGraph: on => { $('graph-on').checked = on; scene?.setGraphShown(on) },
  pickMap: then => { $('input-map').onchange = e => { const list = [...e.target.files].map(f => [f.name, f]); e.target.value = ''; upload(list, then) }; $('input-map').click() },
});

// ---- start
let page = null;
if (shared) {
  page = JSON.parse(await text('shared'));
  $('shared-title').textContent = page.title; $('shared-notes').textContent = page.notes; $('shared-method').textContent = page.method; show('shared-notes', !!page.notes); show('shared-head', true);
  for (const b of document.querySelectorAll('[data-as]')) b.hidden = !page.exports.includes(b.dataset.as);
}
try {
  about = await get('api/about');
  $('version').textContent = about.version;
  if (!shared) { $('model').replaceChildren(...about.models.map(m => new Option(m.title, m.id))); $('model').onchange() }
  await poll();
  if (page) document.title = page.title;
} catch (e) { fail(e.message); if (shared) show('empty', false) }
globalThis.vascgraph = { scene, slices, editor };
