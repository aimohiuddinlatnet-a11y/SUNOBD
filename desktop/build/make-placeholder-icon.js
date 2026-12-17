'use strict';
// Generates the PLAIN PLACEHOLDER icon (icon.png 512x512, icon.ico with one 256px PNG image): a dark rounded square
// with the letters "L23" in a block font. Not a logo or trademark; replace with real artwork (see ICON_TODO.md).
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const N = 512;
const G = { L: ['10000', '10000', '10000', '10000', '10000', '10000', '11111'],
  2: ['01110', '10001', '00001', '00110', '01000', '10000', '11111'],
  3: ['11110', '00001', '00001', '01110', '00001', '00001', '11110'] };
const text = ['L', '2', '3'];
const cell = 22, gap = cell * 1.5, gw = 5 * cell, total = 3 * gw + 2 * gap;
const x0 = (N - total) / 2, y0 = (N - 7 * cell) / 2;
const px = Buffer.alloc(N * N * 4);
const R = 96;
for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
  const i = (y * N + x) * 4;
  const cx = Math.min(Math.max(x, R), N - 1 - R), cy = Math.min(Math.max(y, R), N - 1 - R);
  if ((x - cx) ** 2 + (y - cy) ** 2 > R * R) continue; // transparent corner
  let c = [31, 27, 46, 255];
  text.forEach((ch, k) => {
    const gx = Math.floor((x - (x0 + k * (gw + gap))) / cell), gy = Math.floor((y - y0) / cell);
    if (gx >= 0 && gx < 5 && gy >= 0 && gy < 7 && G[ch][gy][gx] === '1') c = [255, 255, 255, 255];
  });
  px.set(c, i);
}
const crcT = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b) => { let c = 0xffffffff; for (const v of b) c = crcT[(c ^ v) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (t, d) => { const l = Buffer.alloc(4); l.writeUInt32BE(d.length); const td = Buffer.concat([Buffer.from(t), d]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
function png(size, src) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  const f = N / size;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const s = ((Math.floor(y * f)) * N + Math.floor(x * f)) * 4;
    raw[y * (size * 4 + 1)] = 0; src.copy(raw, y * (size * 4 + 1) + 1 + x * 4, s, s + 4);
  }
  const ih = Buffer.alloc(13); ih.writeUInt32BE(size, 0); ih.writeUInt32BE(size, 4); ih[8] = 8; ih[9] = 6;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ih), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}
const p512 = png(512, px), p256 = png(256, px);
fs.writeFileSync(path.join(__dirname, 'icon.png'), p512);
const hdr = Buffer.alloc(22); hdr.writeUInt16LE(1, 2); hdr.writeUInt16LE(1, 4);
hdr[6] = 0; hdr[7] = 0; hdr.writeUInt16LE(1, 10); hdr.writeUInt16LE(32, 12); hdr.writeUInt32LE(p256.length, 14); hdr.writeUInt32LE(22, 18);
fs.writeFileSync(path.join(__dirname, 'icon.ico'), Buffer.concat([hdr, p256]));
console.log('placeholder icon written');
