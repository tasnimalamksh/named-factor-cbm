"""Relational-shift compositor: remove the interacting object (inpainting) and paste a donor
asset (RGBA), scaled so its longest side matches the original object box, centred at the
original box centre, alpha-feathered."""
from __future__ import annotations

import cv2
import numpy as np


def placement(orig_box, asset_hw):
    """Return (x0, y0, new_w, new_h) for pasting an asset of shape (h, w) over orig_box."""
    x1, y1, x2, y2 = orig_box
    bw, bh = x2 - x1, y2 - y1
    ah, aw = asset_hw
    s = max(bw, bh) / max(ah, aw)
    nw, nh = max(1, int(round(aw * s))), max(1, int(round(ah * s)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return int(round(cx - nw / 2)), int(round(cy - nh / 2)), nw, nh


def paste(img: np.ndarray, asset_rgba: np.ndarray, orig_box, feather_px: int = 4):
    """Paste asset onto img (H,W,3 uint8). Returns (out, paste_box xyxy clipped)."""
    H, W = img.shape[:2]
    x0, y0, nw, nh = placement(orig_box, asset_rgba.shape[:2])
    a = cv2.resize(asset_rgba, (nw, nh), interpolation=cv2.INTER_LINEAR if nw > 1 else cv2.INTER_NEAREST)
    alpha = a[..., 3].astype(np.float32) / 255.0
    if feather_px > 0:
        k = 2 * feather_px + 1
        # zero borders: asset masks touch their crop edges, which must be feathered too
        alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        alpha = cv2.GaussianBlur(alpha, (k, k), feather_px / 2, borderType=cv2.BORDER_CONSTANT)
    # clip to image
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + nw), min(H, y0 + nh)
    if dx1 <= dx0 or dy1 <= dy0:
        return img.copy(), [0, 0, 0, 0]
    sw, sh = dx1 - dx0, dy1 - dy0
    al = alpha[sy0:sy0 + sh, sx0:sx0 + sw, None]
    out = img.copy().astype(np.float32)
    out[dy0:dy1, dx0:dx1] = al * a[sy0:sy0 + sh, sx0:sx0 + sw, :3] + (1 - al) * out[dy0:dy1, dx0:dx1]
    return out.clip(0, 255).astype(np.uint8), [dx0, dy0, dx1, dy1]


def choose_donor(rng, own_category, own_group, assets_by_cat: dict, cat2group: dict, mode: str,
                 exclude_source=None):
    """Deterministic donor choice.
    break    : category from a DIFFERENT affordance group (group chosen uniformly first)
    preserve : different category from the SAME group
    identity : same category, different source instance
    Returns an asset record or None if no eligible asset exists."""
    cats = [c for c, a in assets_by_cat.items() if a]
    if mode == "break":
        groups = sorted({cat2group[c] for c in cats if cat2group[c] != own_group})
        if not groups:
            return None
        g = groups[rng.randint(len(groups))]
        pool = sorted(c for c in cats if cat2group[c] == g)
    elif mode == "preserve":
        pool = sorted(c for c in cats if cat2group[c] == own_group and c != own_category)
    elif mode == "identity":
        pool = [own_category] if own_category in cats else []
    else:
        raise ValueError(mode)
    if not pool:
        return None
    c = pool[rng.randint(len(pool))]
    cands = [a for a in assets_by_cat[c] if a["source"] != exclude_source]
    if not cands:
        return None
    return cands[rng.randint(len(cands))]
