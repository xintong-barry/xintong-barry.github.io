#!/usr/bin/env python3
"""Generate the grayscale pixel art used on the homepage: the winter scene,
the portrait (both from photos) and one hand-built illustration per selected
paper.

Every image shares one seven-step gray palette. The lightest step is the
snow tone of the landscape and is written as transparent, so the page
background (--paper in _sass/_homepage.scss, #ececec) shows through and
the art has no visible frame.

    python3 bin/pixel_art.py

Needs only Pillow and NumPy. Outputs go to assets/img/home-pixels/.
"""

from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "assets/img"
OUT = IMG / "home-pixels"

# Ink to snow. The last value must match --paper in _sass/_homepage.scss.
PALETTE = np.array([24, 60, 98, 138, 176, 208, 236])
SNOW = len(PALETTE) - 1
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


def to_image(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")


def bayer(h, w):
    return np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]


def block_pool(a, w, h, percentile, mix):
    """Downsample by blocks, mixing the mean with a percentile so thin lines survive."""
    H, W = a.shape
    ys = np.linspace(0, H, h + 1).astype(int)
    xs = np.linspace(0, W, w + 1).astype(int)
    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            block = a[ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
            out[i, j] = (1 - mix) * block.mean() + mix * np.percentile(block, percentile)
    return out


def save_levels(levels, path, transparent_snow=True):
    """Write palette indices as an LA PNG; snow becomes transparent."""
    gray = PALETTE[levels].astype(np.uint8)
    alpha = np.where((levels == SNOW) & transparent_snow, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([gray, alpha]), "LA").save(path, optimize=True)


# --------------------------------------------------------------------------
# Hero: the snow landscape
# --------------------------------------------------------------------------
def _clear_trees(c, k=15, scale=3):
    """Snow with the trees lifted out: a grayscale closing keeps broad shadows only."""
    small = to_image(c).resize((c.shape[1] // scale, c.shape[0] // scale), Image.BILINEAR)
    closed = small.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    closed = closed.filter(ImageFilter.GaussianBlur(3)).resize((c.shape[1], c.shape[0]), Image.BILINEAR)
    return np.asarray(closed).astype(float)


def hero(width=360, height=148, crop_bottom=0.555, split=(0.425, 0.465), calm=0.14, fades=(0.12, 0.12, 0.26, 0.18)):
    """A wide winter scene: the trees on the right, open snow on the left for the title.

    The photo's left-hand trees are lifted out and that snow is stretched
    sideways, so the title sits in a clearing. Shadows there are softened
    (calm) to keep the text legible.
    """
    photo = Image.open(IMG / "site-background.webp").convert("L")
    a = np.asarray(photo).astype(float)
    H, W = a.shape
    c = a[: int(crop_bottom * H)]
    clean = _clear_trees(c)
    xs = (np.arange(W) / W)[None, :]
    w = np.clip((xs - split[0]) / (split[1] - split[0]), 0, 1)
    c = clean + (c - clean) * w * w * (3 - 2 * w)

    # Keep the trees at their own scale; stretch the snow to fill the left.
    cut = int(split[0] * W)
    right = c[:, cut:]
    px = right.shape[0] / height  # photo pixels per scene pixel
    right_cols = round(right.shape[1] / px)
    left_cols = width - right_cols
    left = np.asarray(to_image(c[:, :cut]).resize((round(left_cols * px), c.shape[0]), Image.BICUBIC)).astype(float)
    work = np.hstack([left, right])
    p = block_pool(work, width, height, percentile=4, mix=0.8)
    lo, hi = np.percentile(a, 1.5), np.percentile(a, 82)
    t = np.clip((p - lo) / (hi - lo), 0, 1)  # 0 = ink, 1 = snow

    yy, xx = np.mgrid[0:height, 0:width].astype(float)
    u, v = xx / width, yy / height
    # Soften the shadows in the clearing where the text sits.
    clearing = np.clip((left_cols / width + 0.03 - u) / 0.18, 0, 1)
    t = 1 - (1 - t) * (1 - (1 - calm) * clearing)
    # Fade toward snow at every edge, so the scene never shows a border.
    fl, ft, fb, fr = fades
    keep = np.clip(u / fl, 0, 1) * np.clip(v / ft, 0, 1) ** 0.6 * np.clip((1 - v) / fb, 0, 1) * np.clip((1 - u) / fr, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    t = 1 - (1 - t) * keep

    scaled = t * SNOW
    dither = (bayer(height, width) - 0.5) * np.maximum(1 - keep, clearing * 0.8) * 0.95
    levels = np.clip(np.floor(scaled + 0.5 + dither), 0, SNOW).astype(int)
    save_levels(levels, OUT / "winter.png")
    print("hero", width, "x", height, "trees from column", left_cols)
    return levels


# --------------------------------------------------------------------------
# Portrait
# --------------------------------------------------------------------------
def _box_mean(z, r):
    p = np.pad(z, r, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _flood(cand, seeds):
    seen = np.zeros(cand.shape, bool)
    q = deque()
    for y, x in seeds:
        if cand[y, x] and not seen[y, x]:
            seen[y, x] = True
            q.append((y, x))
    h, w = cand.shape
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    return seen


def _largest_component(mask):
    best, best_mask = 0, mask
    remaining = mask.copy()
    while remaining.any():
        y, x = np.argwhere(remaining)[0]
        comp = _flood(remaining, [(y, x)])
        remaining &= ~comp
        if comp.sum() > best:
            best, best_mask = comp.sum(), comp
    return best_mask


def portrait_mask(photo, n=240):
    """Separate the sitter from the smooth studio backdrop."""
    rgb = np.asarray(photo.resize((n, n), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.6))).astype(float)
    g = rgb.mean(2)
    mu = _box_mean(g, 2)
    texture = np.sqrt(np.clip(_box_mean(g * g, 2) - mu * mu, 0, None))
    yy, xx = np.mgrid[0:n, 0:n] / n
    feats = np.stack(
        [np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy, xx**3, yy**3, xx * xx * yy, xx * yy * yy], -1
    ).reshape(-1, 10)
    bg = np.zeros((n, n), bool)
    bg[:, :12] = bg[:, -12:] = bg[:12, :] = True
    bg[int(n * 0.75) :, :] = False
    seeds = [(0, i) for i in range(n)] + [(i, 0) for i in range(n)] + [(i, n - 1) for i in range(n)]
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(feats[bg.ravel()], rgb.reshape(-1, 3)[bg.ravel()], rcond=None)
        residual = np.linalg.norm(rgb - (feats @ coef).reshape(n, n, 3), axis=2)
        bg = _flood((residual < 22) & (texture < 5), seeds)
    fg = to_image(~bg * 255.0)
    fg = fg.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    fg = fg.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    fg = _largest_component(np.asarray(fg) > 127)
    return np.asarray(to_image(fg * 255.0).filter(ImageFilter.MinFilter(7))) > 127


def portrait(n=96, crop=(0.12, 0.10, 0.82, 0.80), lo=12, hi=215, gamma=0.85, dark_detail=0.2):
    photo = Image.open(IMG / "prof_pic.jpg").convert("RGB")
    mask = portrait_mask(photo)
    S = 960
    gray = photo.convert("L").resize((S, S), Image.LANCZOS)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=6, percent=120, threshold=2))
    m = to_image(mask * 255.0).resize((S, S), Image.BILINEAR)
    box = tuple(int(v * S) for v in crop)
    # Keep some of each block's darkest detail so eyes and glasses survive.
    g = block_pool(np.asarray(gray.crop(box)).astype(float), n, n, percentile=12, mix=dark_detail)
    inside = np.asarray(m.crop(box).resize((n, n), Image.BOX)) > 127
    t = np.clip((g - lo) / (hi - lo), 0, 1) ** gamma
    levels = np.clip(np.round(t * SNOW), 0, SNOW).astype(int)

    # A one-pixel ink outline, sprite style, keeps light clothing off the paper.
    pad = np.pad(inside, 1)
    touching = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    outline = ~inside & touching
    outline[-1, :] = False

    gray_out = PALETTE[levels].astype(np.uint8)
    gray_out[outline] = PALETTE[1]
    alpha = np.where(inside | outline, 255, 0).astype(np.uint8)
    Image.fromarray(np.dstack([gray_out, alpha]), "LA").save(OUT / "portrait.png", optimize=True)


# --------------------------------------------------------------------------
# Selected publications: one small illustration per paper
# --------------------------------------------------------------------------
# Drawn from scratch on a 48-pixel grid rather than traced from the paper
# figures: each one is a clean pixel drawing of what the paper images.
N = 48  # grid
SS = 8  # supersampling for shapes and strokes
INK, DARK, MID, SOFT, PALE, LIGHT = 0, 1, 2, 3, 4, 5


def _canvas():
    return Image.new("L", (N * SS, N * SS), 0)


def _down(img, thr=0.5, blur=0):
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur * SS))
    a = np.asarray(img).astype(float) / 255
    return a.reshape(N, SS, N, SS).mean((1, 3)) > thr


def ellipse(cx, cy, rx, ry, angle=0, wobble=(), n=180):
    """Outline points of an ellipse; wobble = [(amplitude, frequency, phase)]."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + sum(a * np.sin(f * t + p) for a, f, p in wobble)
    x, y = rx * k * np.cos(t), ry * k * np.sin(t)
    ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return list(zip(cx + x * ca - y * sa, cy + x * sa + y * ca))


def shape(*polys, blur=0, thr=0.5):
    im = _canvas()
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([(x * SS, y * SS) for x, y in p], fill=255)
    return _down(im, thr, blur)


def stroke(paths, width, thr=0.45):
    """Mask of polylines drawn with round caps, width in grid pixels."""
    im = _canvas()
    d = ImageDraw.Draw(im)
    w = width * SS
    for pts in paths:
        sp = [(x * SS, y * SS) for x, y in pts]
        if len(sp) > 1:
            d.line(sp, fill=255, width=max(1, round(w)), joint="curve")
        for x, y in sp:
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=255)
    return _down(im, thr)


def erode(m):
    e = m.copy()
    e[1:] &= m[:-1]
    e[:-1] &= m[1:]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return e


def dilate(m):
    return ~erode(~m)


def rim(m):
    return m & ~erode(m)


def shade(m, light=(-0.55, -0.85), base=0.55, edge=0.45, tilt=0.4, lo=PALE, grain=0.5):
    """Rounded, lit-from-the-top-left fill: darker toward the rim and away from the light.

    Mostly flat tones; ordered dithering (grain) only where two tones meet.
    """
    yy, xx = np.mgrid[0:N, 0:N] + 0.5
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean() + 0.5, ys.mean() + 0.5
    r = max(np.ptp(xs), np.ptp(ys)) / 2 + 1
    depth, cur = np.zeros((N, N)), m.copy()
    for _ in range(4):
        depth += cur
        cur = erode(cur)
    g = ((xx - cx) * light[0] + (yy - cy) * light[1]) / r
    v = np.clip(base + edge * (depth / 4 - 0.6) + tilt * g, 0, 1)
    lv = np.floor(lo + v * (SNOW - lo) + 0.5 + (bayer(N, N) - 0.5) * grain)
    return np.clip(lv, lo, SNOW).astype(int)


def vessels(rng, x, y, ang, length, depth=3, spread=(24, 40), decay=(0.62, 0.78), wobble=12, side=0.6, gen=0, out=None):
    """A branching vessel: list of (points, generation)."""
    out = [] if out is None else out
    steps = max(2, int(length / 1.4))
    pts, a = [(x, y)], ang
    for _ in range(steps):
        a += rng.normal(0, wobble)
        x += np.cos(np.radians(a)) * length / steps
        y += np.sin(np.radians(a)) * length / steps
        pts.append((x, y))
    out.append((pts, gen))
    if gen < depth:
        for s in (-1, 1):
            if gen >= 1 and rng.random() < 0.2:
                continue
            child = a + s * rng.uniform(*spread)
            vessels(rng, x, y, child, length * rng.uniform(*decay), depth, spread, decay, wobble, side, gen + 1, out)
        if rng.random() < side and len(pts) > 3:  # a side branch from partway along
            px, py = pts[len(pts) // 2]
            child = a + rng.choice((-1, 1)) * rng.uniform(45, 75)
            vessels(rng, px, py, child, length * 0.45, depth, spread, decay, wobble, 0, gen + 2, out)
    return out


def paint_vessels(lv, segs, clip, widths=(2.2, 1.5, 1.1, 1.0, 1.0), tones=(INK, INK, DARK, DARK, MID)):
    """Thinnest generation first, so trunks sit on top."""
    for g in range(len(widths) - 1, -1, -1):
        paths = [p for p, gen in segs if gen == g]
        if paths:
            m = stroke(paths, widths[g]) & clip
            lv[m] = tones[g]
    return lv


def blank():
    return np.full((N, N), SNOW, int)


def solid(lv, m, tone=None, light=(-0.55, -0.85), outline=INK, **kw):
    """Fill a shape with shading (or a flat tone) and outline it."""
    lv[m] = (shade(m, light, **kw) if tone is None else np.full((N, N), tone))[m]
    if outline is not None:
        lv[rim(m)] = outline
    return lv


def dashed_ring(cx, cy, r, dash=3, gap=2, width=1.0):
    """Points of short arcs around a circle."""
    n = max(8, int(2 * np.pi * r / (dash + gap)))
    arcs = []
    for i in range(n):
        t0 = 2 * np.pi * i / n
        t = np.linspace(t0, t0 + 2 * np.pi * dash / (dash + gap) / n, 4)
        arcs.append(list(zip(cx + r * np.cos(t), cy + r * np.sin(t))))
    return stroke(arcs, width)


# -- the eight drawings ----------------------------------------------------
def _curve(p0, p1, p2, n=24):
    """Quadratic Bezier through p1's pull."""
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return [tuple(p) for p in (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2]


def art_breast_pact():
    """Panoramic breast PACT: the ring array around the breast, vessels inside, one lesion boxed."""
    rng = np.random.default_rng(21)
    lv, c, R = blank(), np.array([24.0, 24.0]), 16.5
    disc = shape(ellipse(c[0], c[1], R, R))
    solid(lv, disc, base=0.7)
    # The transducer ring: short radial elements all the way round.
    ticks = []
    for t in np.linspace(0, 2 * np.pi, 44, endpoint=False):
        u = np.array([np.cos(t), np.sin(t)])
        ticks.append([tuple(c + 19.6 * u), tuple(c + 22.2 * u)])
    lv[stroke(ticks, 1.0)] = DARK
    mains, twigs = [], []
    for ang in (200, 255, 300, 5, 55, 105, 150):
        a = ang + rng.normal(0, 6)
        u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        x, y = c + (R - 0.5) * u
        pts, heading = [(x, y)], a + 180 + rng.normal(0, 15)
        for _ in range(11):
            heading += rng.normal(0, 13)
            x, y = x + np.cos(np.radians(heading)) * 1.25, y + np.sin(np.radians(heading)) * 1.25
            pts.append((x, y))
        mains.append(pts)
        for k in (3, 6, 9):
            (x0, y0), (x1, y1) = pts[k], pts[k + 1]
            h = np.degrees(np.arctan2(y1 - y0, x1 - x0))
            for s in (-1, 1):
                if rng.random() < 0.6:
                    vessels(rng, x0, y0, h + s * rng.uniform(40, 70), rng.uniform(2.5, 4.5), depth=1,
                            spread=(25, 45), wobble=12, side=0, out=twigs)
    inside = erode(disc)
    paint_vessels(lv, twigs, inside, widths=(1.0, 1.0), tones=(DARK, MID))
    lv[stroke(mains, 1.4) & inside] = INK
    # The lesion and its feeding vessels.
    lx, ly = 29.5, 18.5
    feed = []
    for ang in (150, 210, 260, 310):
        vessels(rng, lx, ly, ang, 3.5, depth=1, spread=(30, 50), side=0, out=feed)
    paint_vessels(lv, feed, inside, widths=(1.0, 1.0), tones=(DARK, MID))
    blob = shape(ellipse(lx, ly, 3.0, 2.6, 20, wobble=[(0.12, 3, 1.0)]))
    lv[dilate(blob) & inside] = LIGHT
    lv[blob] = DARK
    lv[erode(blob)] = INK
    # Detection box: four corner brackets, cleared around for legibility.
    x0, y0, x1, y1, k = 23.5, 12.5, 35.5, 24.5, 3.5
    corners = [
        [(x0, y0 + k), (x0, y0), (x0 + k, y0)],
        [(x1 - k, y0), (x1, y0), (x1, y0 + k)],
        [(x1, y1 - k), (x1, y1), (x1 - k, y1)],
        [(x0 + k, y1), (x0, y1), (x0, y1 - k)],
    ]
    box = stroke(corners, 1.0)
    halo = dilate(box) & ~box & disc & (lv <= MID)
    lv[halo] = PALE
    lv[box] = INK
    lv[rim(disc)] = INK
    return lv


def art_breast_therapy():
    """Breast in profile during chemotherapy: the tumour shrinks inside its earlier outlines."""
    rng = np.random.default_rng(11)
    lv = blank()
    dome = shape([(8, 4)] + [(8 + 27 * np.sin(t), 24 - 20 * np.cos(t)) for t in np.linspace(0, np.pi, 60)] + [(8, 44)])
    nipple = shape(ellipse(35.2, 24, 1.8, 2.2))
    body = dome | nipple
    solid(lv, body, light=(-0.2, -1))
    # Chest wall with ribs.
    lv[stroke([[(5.5, 2), (5.5, 46)]], 1.6)] = DARK
    for y in (8, 16, 24, 32, 40):
        lv[shape(ellipse(2.4, y, 1.9, 1.4))] = SOFT
    segs = []
    for y0, ang in ((12, -8), (24, 0), (36, 8)):
        vessels(rng, 8, y0, ang + rng.normal(0, 4), 10, depth=3, spread=(20, 34), out=segs)
    paint_vessels(lv, segs, erode(body), widths=(1.6, 1.1, 1.0, 1.0, 1.0), tones=(INK, DARK, DARK, MID, MID))
    tx, ty = 21.5, 22
    for r, tone in ((9, SOFT), (6, MID)):
        ring = dashed_ring(tx, ty, r) & erode(body)
        lv[dilate(ring) & ~ring & erode(body)] = np.maximum(lv[dilate(ring) & ~ring & erode(body)], PALE)
        lv[ring] = tone
    core = shape(ellipse(tx, ty, 2.8, 2.6, 0, wobble=[(0.1, 4, 0.3)]))
    lv[dilate(core) & ~core] = LIGHT
    lv[core] = INK
    lv[rim(body)] = INK
    return lv


def art_liver():
    """Rat liver: the portal vein entering at the hilum and branching through both lobes."""
    rng = np.random.default_rng(3)
    lv = blank()
    outline = [(3, 22), (5, 14), (10, 9), (18, 7), (27, 7.5), (35, 9), (42, 11.5), (46, 14), (45, 16.5),
               (39, 19), (33, 22.5), (28, 27.5), (23, 33), (18, 37.5), (12, 39), (7, 36), (4, 30)]
    liver = shape(outline, blur=1.4)
    solid(lv, liver)
    # Lobe fissure.
    lv[stroke([[(29, 8), (28, 13), (26.5, 19), (25, 25)]], 1.0) & erode(liver)] = SOFT
    gall = shape(ellipse(19.5, 37, 2.3, 3.3, -35))
    segs = []
    vessels(rng, 23, 30, -155, 10, depth=3, spread=(22, 36), out=segs)
    vessels(rng, 23, 30, -100, 8.5, depth=3, spread=(22, 36), out=segs)
    vessels(rng, 23, 30, -35, 10, depth=3, spread=(22, 36), out=segs)
    paint_vessels(lv, segs, erode(liver), widths=(1.7, 1.2, 1.0, 1.0, 1.0))
    trunk = stroke([[(27.5, 45), (25.5, 37), (23, 30)]], 2.2)
    lv[trunk] = INK
    solid(lv, gall, tone=MID, outline=INK)
    lv[rim(liver) & ~trunk] = INK
    return lv


def art_heart():
    """Rat heart: chambers, great vessels and the coronary arteries on its surface."""
    rng = np.random.default_rng(5)
    lv = blank()
    aorta = stroke([[(26, 22), (26, 11), (28, 7), (32, 6), (36, 8), (37, 13)]], 5.2)
    branches = stroke([[(27.5, 7), (26.5, 2)], [(31, 5.5), (31, 1)], [(34.5, 6.5), (36, 2)]], 2.0)
    pulmonary = stroke([[(20, 22), (19, 15), (16, 10), (12, 9)]], 4.6)
    body = shape(ellipse(24, 30, 13.5, 12, 0), ellipse(29.5, 35, 9.5, 8, 40), blur=0.8)
    solid(lv, aorta | branches, light=(-0.6, -0.8))
    solid(lv, pulmonary, light=(-0.6, -0.8))
    solid(lv, body)
    # Septum line between the ventricles, and coronary arteries along it.
    segs = []
    vessels(rng, 23, 21, 62, 8, depth=3, spread=(24, 38), wobble=8, out=segs)
    vessels(rng, 18, 23, 115, 8, depth=2, spread=(26, 40), wobble=8, out=segs)
    paint_vessels(lv, segs, erode(body), widths=(1.6, 1.2, 1.0, 1.0), tones=(INK, DARK, DARK, MID))
    lv[rim(body)] = INK
    return lv


def _fish_space(scale=1.14, angle=16, cx=23, cy=25):
    """Map fish coordinates (drawn level, 48 wide) to the canvas: larger and swimming upward."""
    ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))

    def to_canvas(pts):
        return [(cx + scale * ((x - 24) * ca - (y - 24.5) * sa), cy + scale * ((x - 24) * sa + (y - 24.5) * ca)) for x, y in pts]

    def to_fish(xx, yy):
        u, v = (xx - cx) / scale, (yy - cy) / scale
        return 24 + u * ca + v * sa, 24.5 - u * sa + v * ca

    return to_canvas, to_fish


def art_zebrafish():
    """Zebrafish: striped body, forked tail, and a few bubbles."""
    lv = blank()
    T, F = _fish_space()
    def fshape(*polys, **kw):
        return shape(*[T(p) for p in polys], **kw)

    def fstroke(paths, w):
        return stroke([T(p) for p in paths], w)
    top = [(3, 24.5), (5, 21.5), (9, 19.6), (15, 18.6), (22, 18.6), (29, 19.6), (35, 21.6), (39.5, 23.2)]
    bottom = [(39.5, 25.2), (35, 26.8), (29, 28.4), (22, 29.4), (15, 29.4), (9, 28.8), (5, 27.2), (3, 25.5)]
    body = fshape(top + bottom, blur=0.5)
    tail = fshape([(38.5, 23.2), (43.5, 17.8), (46.5, 18.4), (43.6, 24.2), (46.5, 30), (43.5, 30.6), (38.5, 25.2)])
    dorsal = fshape([(24, 19.4), (28.5, 15.2), (32, 15.6), (33.5, 20.6)])
    anal = fshape([(21, 28.8), (25, 33.2), (33, 32.6), (34.5, 27.4)])
    pelvic = fshape([(15, 28.8), (17.5, 31.8), (20, 29.2)])
    fins = tail | dorsal | anal | pelvic
    lv[fins] = LIGHT
    yy, xx = np.mgrid[0:N, 0:N] + 0.5
    fx, fy = F(xx, yy)
    # Horizontal stripes through body and fins, converging toward the tail.
    half = np.interp(fx, [3, 10, 30, 39, 48], [1.5, 4.6, 4.9, 1.2, 6.5])
    t = (fy - 24.2) / half
    stripes = (np.abs(np.round(t * 1.6) - t * 1.6) < 0.24) & (fx > 10.5)
    lv[fins & stripes] = MID
    lv[rim(fins)] = DARK
    solid(lv, body, light=(-0.2, -1), base=0.5)
    lv[body & stripes & ~rim(body)] = DARK
    lv[fstroke([[(11, 21.5), (12, 24.5), (11, 27.5)]], 1.0) & body] = SOFT  # gill cover
    lv[rim(body)] = INK
    eye = fshape(ellipse(7.8, 22.8, 2.0, 2.0))
    lv[eye] = INK
    ey, ex = np.argwhere(eye).min(0)
    lv[ey + 1, ex + 1] = SNOW  # catch-light
    for cx, cy, r in ((9.5, 9.5, 1.1), (13, 5.5, 1.8), (8, 2.5, 1.0)):
        ring = stroke([ellipse(cx, cy, r, r, n=24) + [ellipse(cx, cy, r, r, n=24)[0]]], 1.0)
        lv[ring] = SOFT
    return lv


def art_cells():
    """Cancer cells: irregular membranes, granular cytoplasm, dark nuclei."""
    rng = np.random.default_rng(2)
    lv = blank()
    cells = [  # back to front: centre, radius, nucleus offset, wobble seed
        ((36, 36), 8.5, (1.0, 0.5)),
        ((35, 13), 9.0, (0.5, 1.0)),
        ((19, 26), 13.5, (-1.5, 1.0)),
    ]
    for (cx, cy), r, (nx, ny) in cells:
        wob = [(0.07, 3, rng.uniform(0, 6)), (0.05, 5, rng.uniform(0, 6))]
        m = shape(ellipse(cx, cy, r, r * 0.94, rng.uniform(0, 90), wobble=wob))
        solid(lv, m, base=0.6)
        inner = erode(erode(m))
        grains = (rng.random((N, N)) < 0.08) & inner
        lv[grains] = np.minimum(lv[grains], PALE)
        nuc = shape(ellipse(cx + nx, cy + ny, r * 0.45, r * 0.37, rng.uniform(0, 180), wobble=[(0.06, 4, 1)]))
        lv[nuc] = MID
        lv[nuc & (shade(nuc, base=0.3, lo=DARK) <= MID)] = DARK
        lv[rim(nuc)] = DARK
        nucleolus = shape(ellipse(cx + nx + r * 0.1, cy + ny - r * 0.08, 1.2, 1.1))
        lv[nucleolus] = INK
        lv[rim(m)] = INK
    return lv


def art_brain():
    """Rat brain from above: sagittal and transverse sinuses with cortical veins."""
    rng = np.random.default_rng(9)
    lv = blank()
    cerebellum = shape(ellipse(24, 40, 9, 5.6), ellipse(16.5, 39.5, 3.4, 4.2, 20), ellipse(31.5, 39.5, 3.4, 4.2, -20),
                       blur=0.4)
    bulbs = shape(ellipse(21, 6.4, 3.0, 3.9, 10), ellipse(27, 6.4, 3.0, 3.9, -10))
    left = shape(ellipse(17.6, 22.5, 9.8, 15.2, -5))
    right = shape(ellipse(30.4, 22.5, 9.8, 15.2, 5))
    solid(lv, cerebellum, base=0.5)
    for r in (2.6, 4.6):  # folia
        arc = [(24 + r * 1.7 * np.cos(t), 37.5 + r * np.sin(t)) for t in np.linspace(0.25, np.pi - 0.25, 12)]
        lv[stroke([arc], 1.0) & erode(cerebellum)] = SOFT
    lv[stroke([[(24, 37), (24, 45)]], 1.0) & erode(cerebellum)] = MID  # vermis
    solid(lv, bulbs)
    solid(lv, left)
    solid(lv, right)
    hemis = left | right
    segs = []
    for y in (11, 16, 21, 26, 31):
        for s in (-1, 1):
            ang = (180 if s < 0 else 0) - s * rng.uniform(10, 30)
            vessels(rng, 24 + s * 1.2, y + rng.normal(0, 0.8), ang, rng.uniform(6.5, 8.5), depth=2,
                    spread=(25, 40), out=segs)
    paint_vessels(lv, segs, erode(hemis), widths=(1.2, 1.0, 1.0), tones=(DARK, DARK, MID))
    sinus = stroke([[(24, 8.5), (24, 36.5)]], 2.0)
    transverse = stroke([[(24, 36.5), (18, 36.2), (12, 35)], [(24, 36.5), (30, 36.2), (36, 35)]], 1.6)
    lv[(sinus | transverse) & dilate(hemis)] = INK
    lv[rim(hemis) & ~sinus] = INK
    return lv


def art_photon_pair():
    """Type-II down-conversion: two emission rings; entangled pairs where they cross."""
    lv = blank()
    yy, xx = np.mgrid[0:N, 0:N] + 0.5
    R, off = 12.5, 7.0
    d = np.minimum(np.abs(np.hypot(xx - 24 + off, yy - 24) - R), np.abs(np.hypot(xx - 24 - off, yy - 24) - R))
    b = bayer(N, N)
    lv[(d < 2.6) & (b < 0.3)] = PALE  # faint glow
    lv[(d < 1.8) & (b < 0.45)] = SOFT
    lv[d < 1.05] = DARK
    lv[d < 0.55] = INK
    iy = np.sqrt(R * R - off * off)
    lv[(np.abs(xx - 24) < 0.5) & (np.abs(yy - 24) < iy - 3) & (yy.astype(int) % 2 == 0)] = MID  # the link
    for cy in (24 - iy, 24 + iy):
        r = np.hypot(xx - 24, yy - cy)
        star = (r < 5.2) & ((np.abs(xx - 24) < 0.6) | (np.abs(yy - cy) < 0.6))
        lv[dilate(star) & (r < 6)] = np.maximum(lv[dilate(star) & (r < 6)], LIGHT)
        lv[star] = INK
        lv[(r < 1.6)] = INK
        lv[(r < 0.6)] = SNOW
    pump = np.hypot(xx - 24, yy - 24) < 1.6
    lv[dilate(pump)] = LIGHT
    lv[pump] = INK
    return lv


ART = {
    "breast-pact-2026": art_breast_pact,  # Nature Biomedical Engineering 2026
    "fatty-liver-2023": art_liver,  # Advanced Science 2023
    "heart-pact-2023": art_heart,  # Light: Science & Applications 2023
    "quantum-ice-2024": art_zebrafish,  # Science Advances 2024
    "quantum-microscopy-2023": art_cells,  # Nature Communications 2023
    "3d-pact-2021": art_brain,  # Nature Communications 2021
    "breast-therapy-2021": art_breast_therapy,  # Advanced Science 2021
    "quantum-sr4-2026": art_photon_pair,  # Science Advances 2026
}


def previews():
    for name, draw in ART.items():
        save_levels(draw(), OUT / f"{name}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hero()
    portrait()
    previews()
    print("Wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
