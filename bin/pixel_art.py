#!/usr/bin/env python3
"""Generate the grayscale pixel art used on the homepage.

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
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "assets/img"
PREVIEW = IMG / "publication_preview"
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
def hero(width=150, crop=(0.26, 0.0, 1.0, 0.6), fade_left=0.42, fade_bottom=0.3, fade_top=0.14):
    photo = Image.open(IMG / "site-background.webp").convert("L")
    a = np.asarray(photo).astype(float)
    H, W = a.shape
    x0, y0, x1, y1 = crop
    c = a[int(y0 * H) : int(y1 * H), int(x0 * W) : int(x1 * W)]
    height = round(width * c.shape[0] / c.shape[1])
    # A low percentile keeps trunks and branches as solid one-pixel strokes.
    p = block_pool(c, width, height, percentile=4, mix=0.8)
    lo, hi = np.percentile(a, 1.5), np.percentile(a, 82)
    t = np.clip((p - lo) / (hi - lo), 0, 1)  # 0 = ink, 1 = snow

    # Fade toward snow on three sides so the scene dissolves into the page.
    yy, xx = np.mgrid[0:height, 0:width].astype(float)
    fx = np.clip((xx / width) / fade_left, 0, 1)
    fy = np.clip(((height - 1 - yy) / height) / fade_bottom, 0, 1)
    ft = np.clip((yy / height) / fade_top, 0, 1) ** 0.6
    keep = (fx * fy * ft) ** 0.9
    keep = keep * keep * (3 - 2 * keep)  # smoothstep
    t = 1 - (1 - t) * keep

    # Flat posterised tones in the scene, ordered dithering only inside the fades.
    scaled = t * SNOW
    dither = (bayer(height, width) - 0.5) * (1 - keep) * 0.95
    levels = np.clip(np.floor(scaled + 0.5 + dither), 0, SNOW).astype(int)
    save_levels(levels, OUT / "winter.png")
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
# Selected publication previews
# --------------------------------------------------------------------------
def _load_panel(name, box, mode="max", kill_white=False, mask=(), work=360):
    im = Image.open(PREVIEW / name).convert("RGB")
    W, H = im.size
    c = np.asarray(im.crop((int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)))).astype(float)
    if kill_white:  # annotations: scale bars, dashed boxes, arrows
        white = to_image((c.min(2) > 185) * 255.0).filter(ImageFilter.MaxFilter(9))
        c[np.asarray(white) > 0] = 0
    g = c.max(2) if mode == "max" else c @ [0.299, 0.587, 0.114]
    h, w = g.shape
    for x0, y0, x1, y1 in mask:
        g[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = 0
    im = to_image(g)
    s = work / max(im.size)
    return np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)).astype(float)


def _tophat(g, k, dark=False, sigma=6):
    """Remove slowly varying background so vessels or cell walls stand alone."""
    im = to_image(g)
    if dark:
        bg = im.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    else:
        bg = im.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    bg = np.asarray(bg.filter(ImageFilter.GaussianBlur(sigma))).astype(float)
    return bg - g if dark else g - bg


def _despeckle(levels):
    ink = (levels < SNOW).astype(int)
    pad = np.pad(ink, 1)
    h, w = ink.shape
    neighbours = sum(
        pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx
    )
    out = levels.copy()
    out[(ink == 1) & (neighbours == 0)] = SNOW
    return out


def _to_levels(t, edge):
    """t in [0, 1] is signal strength. Strong signal becomes dark ink."""
    h, w = t.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]).astype(float)
    t = t * np.clip((d + 0.5) / edge, 0, 1) ** 0.8
    levels = np.clip(np.round((1 - t) * SNOW), 0, SNOW).astype(int)
    return _despeckle(levels)


def figure(panel, n, k=0, dark=False, lo_p=40, hi_p=99.5, gamma=0.8, floor=0.1, edge=6):
    v = _tophat(panel, k, dark) if k else panel
    p = block_pool(v, n, n, percentile=85, mix=0.6)
    lo, hi = np.percentile(p, lo_p), np.percentile(p, hi_p)
    t = np.clip((p - lo) / (hi - lo + 1e-6), 0, 1) ** gamma
    t[t < floor] = 0
    return _to_levels(t, edge)


def photon_pairs(n, ss=12):
    """Type-II down-conversion: two emission cones; entangled pairs where they cross."""
    W = n * ss
    yy, xx = np.mgrid[0:W, 0:W].astype(float)
    c, r, off, width = W / 2, 0.29 * W, 0.19 * W, 0.022 * W

    def ring(cx):
        return np.exp(-(((np.hypot(xx - cx, yy - c) - r) / width) ** 2))

    a = np.maximum(ring(c - off), ring(c + off))
    iy = np.sqrt(r * r - off * off)
    for sign in (-1, 1):
        a = np.maximum(a, 1.6 * np.exp(-((xx - c) ** 2 + (yy - (c + sign * iy)) ** 2) / (2 * (0.04 * W) ** 2)))
    a = np.maximum(a, 1.2 * np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * (0.02 * W) ** 2)))
    small = np.asarray(to_image(np.clip(a, 0, 1.6) / 1.6 * 255).resize((n, n), Image.BOX)).astype(float) / 255
    t = np.clip(small * 1.35, 0, 1)
    t[t < 0.1] = 0
    return _to_levels(t, edge=1)


# name: (source file, crop box, loader options, figure options)
FIGURES = {
    # Nature Biomedical Engineering 2026: breast vasculature, panoramic PACT
    "breast-pact-2026": ("NBME_2025.png", (0.53, 0.59, 0.975, 0.975), dict(kill_white=True), dict(k=9)),
    # Advanced Science 2023: rat liver vasculature
    "fatty-liver-2023": ("AS_2022.png", (0.02, 0.6, 0.5, 1.0), {}, dict(k=15, lo_p=30)),
    # Light: Science & Applications 2023: rat heart vasculature
    "heart-pact-2023": ("LSA_2022.gif", (0.42, 0.1, 0.98, 0.97), dict(mode="lum"), dict(k=13, lo_p=35)),
    # Science Advances 2024: zebrafish
    "quantum-ice-2024": (
        "SA_2024.png",
        (0.03, 0.02, 1.0, 0.47),
        dict(mode="lum", mask=[(0, 0, 0.6, 0.28), (0, 0, 0.34, 0.43), (0.96, 0, 1, 1)]),
        dict(lo_p=55, gamma=0.7, floor=0.15),
    ),
    # Nature Communications 2023: cancer cells
    "quantum-microscopy-2023": (
        "NC_2023.png",
        (0.53, 0.15, 0.9, 0.97),
        dict(mode="lum"),
        dict(k=17, dark=True, lo_p=45),
    ),
    # Nature Communications 2021: rat brain vasculature
    "3d-pact-2021": ("NC_2021.png", (0.62, 0.05, 0.97, 0.47), dict(mode="lum"), dict(k=11, lo_p=35)),
    # Advanced Science 2021: a second breast, during chemotherapy
    "breast-therapy-2021": ("AS_2021.png", (0.385, 0.36, 0.68, 0.66), dict(mode="lum"), dict(lo_p=40, gamma=0.7)),
}


def previews(n=48):
    for name, (src, box, load_opts, fig_opts) in FIGURES.items():
        save_levels(figure(_load_panel(src, box, **load_opts), n, **fig_opts), OUT / f"{name}.png")
    # Science Advances 2026: entangled photon pairs
    save_levels(photon_pairs(n), OUT / "quantum-sr4-2026.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hero()
    portrait()
    previews()
    print("Wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
