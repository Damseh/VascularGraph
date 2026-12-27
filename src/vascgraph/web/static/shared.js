// A page that was made with "Share" carries its data. This answers the page in place of the local server.
const parts = new Map([...document.querySelectorAll('script[data-name]')].map(e => [e.dataset.name, e]));
export const shared = parts.size > 0;

const opened = new Map();
async function data(name) {
  if (!opened.has(name)) opened.set(name, (async () => {
    const e = parts.get(name); if (!e) throw new Error('This page does not hold that.');
    const text = atob(e.textContent), packed = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) packed[i] = text.charCodeAt(i);
    e.remove();
    return new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  })());
  return opened.get(name);
}
export const has = name => parts.has(name);
export const text = async name => new TextDecoder().decode(await data(name));

const SIDE = 64;
async function bricks(id, list) { // the same bricks as the server cuts, with one voxel of the neighbours around them
  const about = JSON.parse(await text(`layer/${id}`)), B = SIDE + 2, out = new Uint8Array(list.length * B ** 3);
  for (let n = 0; n < list.length; n++) {
    const [l, x, y, z] = list[n], [w, h, d] = about.dims[l], from = new Uint8Array(await data(`level/${id}/${l}`)), inside = (v, most) => Math.max(0, Math.min(most - 1, v));
    let o = n * B ** 3;
    for (let k = -1; k <= SIDE; k++) for (let j = -1; j <= SIDE; j++) {
      const row = w * (inside(y * SIDE + j, h) + h * inside(z * SIDE + k, d));
      for (let i = -1; i <= SIDE; i++) out[o++] = from[row + inside(x * SIDE + i, w)];
    }
  }
  return out;
}
async function slice(id, axis, index) {
  const [w, h, d] = JSON.parse(await text(`layer/${id}`)).dims[0], from = new Uint8Array(await data(`level/${id}/0`));
  const [columns, rows, at] = { z: [w, h, (i, j) => i + w * (j + h * index)], y: [w, d, (i, j) => i + w * (index + h * j)], x: [h, d, (i, j) => index + w * (i + h * j)] }[axis];
  const out = new Uint8Array(columns * rows);
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) out[i + columns * j] = from[at(i, j)];
  return new Response(out, { headers: { 'X-Rows': rows, 'X-Columns': columns, 'X-Step': 1 } });
}
export async function answer(path, body) {
  const url = new URL(path, 'http://page/'), [, , what, ...rest] = url.pathname.split('/'), name = rest.join('/');
  if (what === 'bricks') return new Response(await bricks(name, body));
  if (what === 'slice') return slice(name, url.searchParams.get('axis'), +url.searchParams.get('index'));
  if (what === 'graph') return new Response(await data(name === 'info' ? 'info' : `graph/${name}`));
  if (what === 'mesh') return new Response(await data(`mesh/${rest[1]}`));
  return new Response(await data(name ? `${what}/${name}` : what));
}
