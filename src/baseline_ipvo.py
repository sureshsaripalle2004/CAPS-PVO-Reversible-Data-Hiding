"""Baseline: IPVO (Peng, Li, Yang, Digit. Signal Process. 2014), blocks processed in
ascending order of the PVO-invariant complexity x_(n-1) - x_(2). Side information is
NOT counted (favours the baseline)."""
import numpy as np, math

def ipvo_curve(img, u, v, payloads, seed=0):
    H, W = img.shape
    rng = np.random.default_rng(seed)
    blocks = []
    for r in range(0, H - u + 1, u):
        for c in range(0, W - v + 1, v):
            blk = img[r:r + u, c:c + v].astype(np.int64).ravel()
            o = np.argsort(blk, kind="stable")
            xs = blk[o]
            comp = xs[-2] - xs[1]
            # max side
            d = xs[-1] - xs[-2]
            cap = 0; dist = 0.0
            if d == 0 or (d == 1 and o[-1] < o[-2]): cap += 1; dist += 0.5
            else: dist += 1
            d = xs[1] - xs[0]
            if d == 0 or (d == 1 and o[0] > o[1]): cap += 1; dist += 0.5
            else: dist += 1
            blocks.append((comp, cap, dist))
    blocks.sort(key=lambda t: t[0])
    caps = np.cumsum([b[1] for b in blocks]); dists = np.cumsum([b[2] for b in blocks])
    out = {}
    for P in payloads:
        k = np.searchsorted(caps, P)
        if k >= len(caps): out[P] = None; continue
        mse = dists[k] / (H * W)
        out[P] = 10 * math.log10(255 ** 2 / mse)
    return out

def ipvo_best(img, payloads, sizes=((2,2),(2,3),(3,2),(3,3),(2,4),(4,2),(3,4),(4,3),(4,4))):
    best = {P: None for P in payloads}
    for (u, v) in sizes:
        c = ipvo_curve(img, u, v, payloads)
        for P in payloads:
            if c[P] is not None and (best[P] is None or c[P] > best[P]):
                best[P] = c[P]
    return best
