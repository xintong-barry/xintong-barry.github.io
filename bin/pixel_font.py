#!/usr/bin/env python3
"""Build "Snow Pixel Serif", the pixel serif used for homepage titles.

Each glyph of Instrument Serif (SIL Open Font License 1.1) is rasterised onto
a coarse grid and traced back into square-cornered outlines, giving a
condensed pixel serif. Under the OFL the result is a derivative font: it
carries a new name and stays under the same license
(assets/fonts/OFL-snow-pixel-serif.txt). The site ships the roman only;
pass --italic to also build an italic from Instrument Serif Italic.

    npm install --prefix /tmp/pixel-font opentype.js@1.3.4
    NODE_PATH=/tmp/pixel-font/node_modules python3 bin/pixel_font.py

Needs Pillow (with FreeType), NumPy, Node and opentype.js. The Instrument
Serif TTFs are downloaded from Google Fonts unless --src points at a folder
that already holds them.
"""

import argparse
import json
import struct
import subprocess
import tempfile
import urllib.request
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "assets/fonts"
SOURCES = {
    "regular": (
        "InstrumentSerif-Regular.ttf",
        "https://fonts.gstatic.com/s/instrumentserif/v5/jizBRFtNs2ka5fXjeivQ4LroWlx-2zI.ttf",
    ),
    "italic": (
        "InstrumentSerif-Italic.ttf",
        "https://fonts.gstatic.com/s/instrumentserif/v5/jizHRFtNs2ka5fXjeivQ4LroWlx-6zATiw.ttf",
    ),
}
FAMILY = "Snow Pixel Serif"
GRID = 22  # pixels per em
UNIT = 64  # font units per pixel
SUPERSAMPLE = 8
THRESHOLD = 0.35  # coverage needed to light a pixel
STROKE = 1  # supersampled pixels of extra weight, so hairline serifs survive the grid
TRACKING = 1  # extra pixel between letters, so neighbours never fuse
CHARS = [chr(c) for c in range(0x20, 0x7F)] + [chr(c) for c in range(0xA0, 0x100)] + list("‘’“”–—…•€™")


def rasterise(ttf, ch):
    """Return (bitmap, left offset, baseline row, advance) on the pixel grid."""
    size = GRID * SUPERSAMPLE
    font = ImageFont.truetype(str(ttf), size)
    pad, base = GRID, int(GRID * 1.4)
    canvas = Image.new("L", (GRID * 4 * SUPERSAMPLE, GRID * 2 * SUPERSAMPLE), 0)
    ImageDraw.Draw(canvas).text(
        (pad * SUPERSAMPLE, base * SUPERSAMPLE), ch, font=font, fill=255, anchor="ls", stroke_width=STROKE, stroke_fill=255
    )
    a = np.asarray(canvas).astype(float) / 255
    h, w = a.shape[0] // SUPERSAMPLE, a.shape[1] // SUPERSAMPLE
    coverage = a[: h * SUPERSAMPLE, : w * SUPERSAMPLE].reshape(h, SUPERSAMPLE, w, SUPERSAMPLE).mean((1, 3))
    advance = round(font.getlength(ch) / SUPERSAMPLE) + TRACKING
    return coverage > THRESHOLD, pad, base, advance


def trace(bitmap):
    """Outline the lit pixels as closed rectilinear loops (image coordinates)."""
    edges = {}
    for r, c in zip(*np.nonzero(bitmap)):
        corners = [(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            if (b, a) in edges:  # an edge shared with a lit neighbour is interior
                del edges[(b, a)]
            else:
                edges[(a, b)] = True
    outgoing = {}
    for a, b in edges:
        outgoing.setdefault(a, []).append(b)
    loops = []
    while outgoing:
        start = next(iter(outgoing))
        loop, point = [start], start
        while True:
            nxt = outgoing[point].pop()
            if not outgoing[point]:
                del outgoing[point]
            if nxt == start:
                break
            loop.append(nxt)
            point = nxt
        # Drop points in the middle of straight runs.
        simple = []
        for i, p in enumerate(loop):
            prev, nxt = loop[i - 1], loop[(i + 1) % len(loop)]
            if not ((prev[0] == p[0] == nxt[0]) or (prev[1] == p[1] == nxt[1])):
                simple.append(p)
        loops.append(simple)
    return loops


def glyph_table(ttf):
    notdef = rasterise(ttf, "￿")[0]
    font = ImageFont.truetype(str(ttf), GRID * SUPERSAMPLE)
    ascent, descent = font.getmetrics()
    glyphs = []
    for ch in CHARS:
        bitmap, pad, base, advance = rasterise(ttf, ch)
        if ch != " " and np.array_equal(bitmap, notdef):
            continue  # not in the source font
        contours = [[[int(x - pad) * UNIT, int(base - y) * UNIT] for x, y in loop] for loop in trace(bitmap)]
        glyphs.append({"unicode": ord(ch), "advance": advance * UNIT, "contours": contours})
    return {
        "unitsPerEm": GRID * UNIT,
        "ascender": round(ascent / SUPERSAMPLE) * UNIT,
        "descender": -round(descent / SUPERSAMPLE) * UNIT,
        "glyphs": glyphs,
    }


BUILD_JS = r"""
const fs = require('fs');
const opentype = require('opentype.js');
const [, , input, output, family, style] = process.argv;
const spec = JSON.parse(fs.readFileSync(input, 'utf8'));
const notdef = new opentype.Glyph({ name: '.notdef', unicode: 0, advanceWidth: spec.unitsPerEm / 2, path: new opentype.Path() });
const glyphs = [notdef];
for (const g of spec.glyphs) {
  const path = new opentype.Path();
  for (const c of g.contours) {
    c.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
    path.close();
  }
  const name = g.unicode === 32 ? 'space' : 'uni' + g.unicode.toString(16).toUpperCase().padStart(4, '0');
  glyphs.push(new opentype.Glyph({ name, unicode: g.unicode, advanceWidth: g.advance, path }));
}
const font = new opentype.Font({
  familyName: family,
  styleName: style,
  unitsPerEm: spec.unitsPerEm,
  ascender: spec.ascender,
  descender: spec.descender,
  designer: 'Derived from Instrument Serif by The Instrument Serif Project Authors',
  copyright: 'Copyright 2022 The Instrument Serif Project Authors (https://github.com/Instrument/instrument-serif)',
  license: 'This Font Software is licensed under the SIL Open Font License, Version 1.1.',
  licenseURL: 'https://openfontlicense.org',
  version: '1.000',
  weightClass: 400,
  fsSelection: style === 'Italic' ? 0x01 : 0x40,
  glyphs,
});
fs.writeFileSync(output, Buffer.from(font.toArrayBuffer()));
"""


def to_woff(otf_bytes):
    """Wrap an sfnt in WOFF 1.0 with per-table zlib compression."""
    flavor, num = struct.unpack(">IH", otf_bytes[:6])
    tables = []
    for i in range(num):
        tag, checksum, offset, length = struct.unpack(">4sIII", otf_bytes[12 + 16 * i : 28 + 16 * i])
        data = otf_bytes[offset : offset + length]
        packed = zlib.compress(data, 9)
        if len(packed) >= length:
            packed = data
        tables.append((tag, checksum, length, packed))
    tables.sort()
    header_size, entry_size = 44, 20
    offset = header_size + entry_size * num
    directory, blobs = b"", b""
    for tag, checksum, length, packed in tables:
        directory += struct.pack(">4sIIII", tag, offset + len(blobs), len(packed), length, checksum)
        blobs += packed + b"\0" * (-len(packed) % 4)
    total_sfnt = 12 + 16 * num + sum((t[2] + 3) & ~3 for t in tables)
    total = offset + len(blobs)
    header = struct.pack(">4sIIHHIHHIIIII", b"wOFF", flavor, total, num, 0, total_sfnt, 1, 0, 0, 0, 0, 0, 0)
    return header + directory + blobs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, help="folder holding the Instrument Serif TTFs")
    parser.add_argument("--italic", action="store_true", help="also build the italic")
    args = parser.parse_args()
    styles = ["regular", "italic"] if args.italic else ["regular"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = args.src or tmp
        script = tmp / "build.js"
        script.write_text(BUILD_JS)
        for style in styles:
            filename, url = SOURCES[style]
            ttf = src / filename
            if not ttf.exists():
                urllib.request.urlretrieve(url, ttf)
            spec = tmp / f"{style}.json"
            spec.write_text(json.dumps(glyph_table(ttf)))
            otf = tmp / f"{style}.otf"
            subprocess.run(["node", str(script), str(spec), str(otf), FAMILY, style.title()], check=True)
            out = FONTS / f"snow-pixel-serif-{style}.woff"
            out.write_bytes(to_woff(otf.read_bytes()))
            print("Wrote", out.relative_to(ROOT), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
