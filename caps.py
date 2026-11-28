"""
CAPS-PVO : Class-Adaptive Paired-pixel Selective PVO
Reversible data hiding for 8-bit grayscale images (no ML).

Framework
  * Two layers (checkerboard). Layer A (i+j even) is embedded first, predicted ONLY from
    layer B; layer B is embedded second, predicted from marked layer A. Inside a layer all
    predictions are therefore mutually independent.
  * Embedding unit = a diagonal pixel pair of the same layer: (i, j) & (i+1, j+1), i even.
  * Units are ranked by a decoder-reproducible complexity (other-layer pixels only) and split
    into NCLS equal-population classes (quantiles, recomputed identically by the decoder).
  * Each class gets one option, chosen by the encoder with a multiple-choice knapsack:
        0 = skip, or (context, k, dim) with
        context in {R4, R12, R24}  (full-enclosing other-layer neighbourhoods)
        k-th extreme reference: hi = k-th largest, lo = k-th smallest of the context
        dim 1 = independent 1D maps, dim 2 = joint "strip-shift" 2D map.
  * Per pixel:  p >= hi -> up, d = p - hi ;  p <= lo -> down, d = lo - p ; else inactive.
    1D:  d = 0 -> d + b ; d >= 1 -> d + 1 ; (moves outward only)
    2D (both active):
        (0,0) -> (0,0) '0' | (1,0) '10' | (0,1) '11'
        (1,0) -> (2,0) '0' | (2,1) '1'       (0,1) -> (0,2) '0' | (1,2) '1'
        (a>=2, b<=1) -> (a+1, b)             (a<=1, b>=2) -> (a, b+1)
        (1,1) and (a>=2, b>=2) unchanged     <- zero-cost points
  * Selective overflow handling (no global pre-shift): an up pixel whose reference hi >= 254
    (down: lo <= 1) is inactive by rule; an isolated active pixel with p = 255 (down: 0) is
    made inactive and flagged. Flags/options of layer A travel in layer B's payload; layer
    B's own flags/options and the header sit in row 0 (LSB replacement; original LSBs are
    carried in the payload).
"""
import numpy as np, math

MARGIN = 4
R4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
R12 = R4 + [(-1, -2), (-1, 2), (1, -2), (1, 2), (-2, -1), (-2, 1), (2, -1), (2, 1)]
R24 = R12 + [(-3, 0), (3, 0), (0, -3), (0, 3), (-2, -3), (-2, 3), (2, -3), (2, 3),
             (-3, -2), (-3, 2), (3, -2), (3, 2)]
CTXS = [R4, R12, R24]
# option table: index -> (ctx, k, dim); 0 = skip
OPTS = [None]
for dim in (1, 2):
    for ctx, k in ((0, 1), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3)):
        OPTS.append((ctx, k, dim))
NOPT_BITS = 4
DYN = [False]          # set while computing stats/embedding for gran 3
NCLS = 32
G18 = [((-1, 0), (0, -1)), ((0, -1), (1, 0)), ((1, 0), (0, 1)), ((0, 1), (-1, 0)),
       ((-1, 0), (1, 0)), ((0, -1), (0, 1)), ((-1, -2), (1, -2)), ((-1, 2), (1, 2)),
       ((-2, -1), (-2, 1)), ((2, -1), (2, 1)), ((-1, 0), (-1, -2)), ((-1, 0), (-1, 2)),
       ((1, 0), (1, -2)), ((1, 0), (1, 2)), ((0, -1), (-2, -1)), ((0, -1), (2, -1)),
       ((0, 1), (-2, 1)), ((0, 1), (2, 1))]


def _sh(x, dr, dc):
    H, W = x.shape
    p = np.pad(x, 3, mode='edge')
    return p[3 + dr:3 + dr + H, 3 + dc:3 + dc + W]


def complexity(x, kind=0):
    x = x.astype(np.int64)
    if kind == 0:
        g = np.zeros_like(x)
        for a, b in G18:
            g += np.abs(_sh(x, *a) - _sh(x, *b))
        return g
    C = np.stack([_sh(x, *o) for o in R24]).astype(np.float64)
    return np.round(C.std(0) * 64).astype(np.int64)


def units(H, W, layer, gran=2):
    """gran 2: diagonal pairs (anchor, partner); gran 1: single pixels (partner = -1)"""
    ii, jj = np.indices((H, W))
    if gran in (1, 3):
        ok = ((ii + jj) % 2 == layer) & (ii >= MARGIN) & (ii < H - MARGIN) & (jj >= MARGIN) & (jj < W - MARGIN)
        a = np.flatnonzero(ok.ravel())
        return a, np.full(len(a), -1)
    ok = (ii % 2 == 0) & ((ii + jj) % 2 == layer) & (ii >= MARGIN) & (ii + 1 < H - MARGIN) \
        & (jj >= MARGIN) & (jj + 1 < W - MARGIN)
    a = np.flatnonzero(ok.ravel())
    return a, a + W + 1


def refs(x2d, ctx, k):
    C = np.sort(np.stack([_sh(x2d, *o) for o in CTXS[ctx]]).reshape(len(CTXS[ctx]), -1), axis=0)
    return C[-k], C[k - 1]                    # hi, lo (flat)


def layer_setup(x, shape, layer, cpx, gran=2):
    """decoder-reproducible: unit order (ascending complexity) and class of each unit"""
    a, b = units(*shape, layer, gran)
    g = complexity(x.reshape(shape), cpx).ravel()
    c = g[a] + g[b] if gran == 2 else 2 * g[a]
    o = np.lexsort((a, c))
    a, b, c = a[o], b[o], c[o]
    qs = np.quantile(c, np.linspace(0, 1, NCLS + 1)[1:-1]) if len(c) else np.zeros(NCLS - 1)
    cls = np.searchsorted(qs, c, side='right')
    return a, b, cls


def _state(p, hi, lo):
    """returns (active, up, d) with overflow rules applied (vectorised or scalar)"""
    up = p >= hi
    down = (~up) & (p <= lo) if isinstance(up, np.ndarray) else ((not up) and p <= lo)
    d = np.where(up, p - hi, lo - p) if isinstance(up, np.ndarray) else (p - hi if up else lo - p)
    return up, down, d


# ------------------------------------------------------------- encoder stats ----
def option_stats(x, shape, layer, a, b, cls, cache=None):
    """exact expected (bits, cost) per class for every option (independent predictions)."""
    x2 = x.reshape(shape)
    B = np.zeros((NCLS, len(OPTS))); Cc = np.zeros((NCLS, len(OPTS)))
    single = b[0] < 0 if len(b) else False
    pa = x[a]; pb = x[a] if single else x[b]
    for oi, opt in enumerate(OPTS):
        if opt is None:
            continue
        ctx, k, dim = opt
        if single and dim == 2 and not DYN[0]:
            continue
        hi, lo = refs(x2, ctx, k)
        da = _dvec(pa, hi[a], lo[a])
        db = np.full(len(a), -1) if single else _dvec(pb, hi[b], lo[b])
        if single and dim == 2:                       # dynamic pairing of active pixels (gran 3)
            bb = np.zeros(len(a)); cc = np.zeros(len(a))
            for k_ in range(NCLS):
                idx = np.flatnonzero((cls == k_) & (da >= 0))
                dd = da[idx]; npair = len(dd) // 2
                z1 = dd[:2 * npair:2]; z2 = dd[1:2 * npair:2]
                B2 = np.select([(z1 == 0) & (z2 == 0), ((z1 == 1) & (z2 == 0)) | ((z1 == 0) & (z2 == 1))], [1.5, 1.0], 0.0)
                C2 = np.select([(z1 == 0) & (z2 == 0), ((z1 == 1) & (z2 == 0)) | ((z1 == 0) & (z2 == 1)),
                                ((z1 <= 1) & (z2 >= 2)) | ((z2 <= 1) & (z1 >= 2))], [0.5, 1.5, 1.0], 0.0)
                if len(idx):
                    bb[idx[0]] += B2.sum(); cc[idx[0]] += C2.sum()
                    if len(dd) % 2:
                        bb[idx[0]] += dd[-1] == 0; cc[idx[0]] += .5 if dd[-1] == 0 else 1.0
        elif dim == 1:
            bb = (da == 0) * 1.0 + (db == 0) * 1.0
            cc = np.where(da == 0, .5, np.where(da > 0, 1., 0.)) + np.where(db == 0, .5, np.where(db > 0, 1., 0.))
        else:
            both = (da >= 0) & (db >= 0)
            b2 = np.select([(da == 0) & (db == 0), ((da == 1) & (db == 0)) | ((da == 0) & (db == 1))], [1.5, 1.0], 0.0)
            c2 = np.select([(da == 0) & (db == 0), ((da == 1) & (db == 0)) | ((da == 0) & (db == 1)),
                            ((da <= 1) & (db >= 2)) | ((db <= 1) & (da >= 2))], [0.5, 1.5, 1.0], 0.0)
            b1 = (da == 0) * 1.0 + (db == 0) * 1.0
            c1 = np.where(da == 0, .5, np.where(da > 0, 1., 0.)) + np.where(db == 0, .5, np.where(db > 0, 1., 0.))
            bb = np.where(both, b2, b1); cc = np.where(both, c2, c1)
        B[:, oi] = np.bincount(cls, bb, NCLS); Cc[:, oi] = np.bincount(cls, cc, NCLS)
    return B, Cc


def _dvec(p, hi, lo):
    up = p >= hi; down = (~up) & (p <= lo)
    d = np.where(up, p - hi, np.where(down, lo - p, -1))
    bad = (up & ((hi >= 254) | (p == 255))) | (down & ((lo <= 1) | (p == 0)))
    return np.where(bad, -1, d)


def choose_options(B, C, target, allowed=None):
    """multiple-choice knapsack (greedy on per-class lower convex hulls)."""
    incs = []
    for k in range(NCLS):
        pts = sorted({(0.0, 0.0, 0)} | {(B[k, o], C[k, o], o) for o in range(1, len(OPTS))
                                        if B[k, o] > 0 and (allowed is None or o in allowed)})
        hull = [pts[0]]
        for p in pts[1:]:
            if p[0] <= hull[-1][0]:
                if p[1] < hull[-1][1] and p[0] == hull[-1][0]:
                    hull[-1] = p
                continue
            while len(hull) >= 2:
                (x1, y1, _), (x2, y2, _) = hull[-2], hull[-1]
                if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):
                    hull.pop()
                else:
                    break
            hull.append(p)
        for h0, h1 in zip(hull, hull[1:]):
            incs.append(((h1[1] - h0[1]) / (h1[0] - h0[0]), k, h1[2], h1[0] - h0[0]))
    incs.sort()
    choice = [0] * NCLS; got = 0.0
    for r, k, o, db in incs:
        if got >= target:
            break
        choice[k] = o; got += db
    return choice, got


# ------------------------------------------------------------- embed / extract ----
def _shift(a): return a + 1 if a >= 1 else a


def embed_layer(x, shape, layer, cpx, choice, bits, pos, target, gran=2):
    a, b, cls = layer_setup(x, shape, layer, cpx, gran)
    x2 = x.reshape(shape)
    R = {}
    for o in set(choice):
        if o:
            ctx, k, _ = OPTS[o]
            R[(ctx, k)] = refs(x2, ctx, k)
    used = 0; dist = 0; flags = []; K = 0
    n = len(a)

    def getb():
        nonlocal used
        v = int(bits[pos + used]); used += 1
        return v

    def info(j, hi, lo):
        p = int(x[j]); h = int(hi[j]); l = int(lo[j])
        up = p >= h; down = (not up) and p <= l
        if not (up or down):
            return None, p
        if (up and h >= 254) or (down and l <= 1):
            return None, p
        if (up and p == 255) or (down and p == 0):
            return 'flag', p
        return (up, p - h if up else l - p, h, l), p

    def setv(j, st, dnew):
        nonlocal dist
        up, d, h, l = st
        q = h + dnew if up else l - dnew
        dist += (q - x[j]) ** 2
        x[j] = q

    def pair2(j1, s1, j2, s2):
        d1, d2 = s1[1], s2[1]
        if (d1, d2) == (0, 0):
            if getb() == 0:
                n1, n2 = 0, 0
            elif getb() == 0:
                n1, n2 = 1, 0
            else:
                n1, n2 = 0, 1
        elif (d1, d2) == (1, 0):
            n1, n2 = 2, getb()
        elif (d1, d2) == (0, 1):
            n1, n2 = getb(), 2
        elif d1 >= 2 and d2 <= 1:
            n1, n2 = d1 + 1, d2
        elif d1 <= 1 and d2 >= 2:
            n1, n2 = d1, d2 + 1
        else:
            n1, n2 = d1, d2
        setv(j1, s1, n1); setv(j2, s2, n2)

    def one(j, s_):
        d = s_[1]
        setv(j, s_, getb() if d == 0 else d + 1)

    pending = {}
    t = 0
    while t < n and used < target:
        o = choice[cls[t]]
        if o == 0:
            t += 1; continue
        ctx, k, dim = OPTS[o]
        hi, lo = R[(ctx, k)]
        s1, _ = info(a[t], hi, lo); s2 = info(b[t], hi, lo)[0] if b[t] >= 0 else None
        act1 = isinstance(s1, tuple); act2 = isinstance(s2, tuple)
        if b[t] < 0 and dim == 2:                    # gran 3: dynamic pairing per option
            if act1:
                if o in pending:
                    j0, s0 = pending.pop(o); pair2(j0, s0, a[t], s1)
                else:
                    pending[o] = (a[t], s1)
        elif dim == 2 and act1 and act2:
            pair2(a[t], s1, b[t], s2)
        else:
            for s_, j in ((s1, a[t]), (s2, b[t])):
                if j >= 0 and isinstance(s_, tuple):
                    one(j, s_)
        t += 1
    for o in sorted(pending):
        one(*pending[o])
    K = t
    # flags: every selected pixel whose marked value is 255 (up-looking) / 0 (down-looking)
    for t in range(K):
        o = choice[cls[t]]
        if o == 0:
            continue
        ctx, k, _ = OPTS[o]; hi, lo = R[(ctx, k)]
        for j in (a[t], b[t]):
            if j < 0:
                continue
            q = int(x[j]); h = int(hi[j]); l = int(lo[j])
            up = q >= h; down = (not up) and q <= l
            if (up and q == 255 and h < 254) or (down and q == 0 and l > 1):
                flags.append(1 if _orig_sat(j) else 0)
    return used, K, flags, dist


_SAT = set()
def _orig_sat(j): return j in _SAT


def extract_layer(x, shape, layer, cpx, choice, K, flags, gran=2):
    a, b, cls = layer_setup(x, shape, layer, cpx, gran)
    x2 = x.reshape(shape)
    R = {}
    for o in set(choice):
        if o:
            ctx, k, _ = OPTS[o]
            R[(ctx, k)] = refs(x2, ctx, k)
    fl = iter(flags); out = []
    seq = []
    pending = {}
    for t in range(K):                         # classify with flags (forward order = encoder order)
        o = choice[cls[t]]
        if o == 0:
            continue
        ctx, k, dim = OPTS[o]; hi, lo = R[(ctx, k)]
        st = []
        for j in (a[t], b[t]):
            if j < 0:
                st.append(None); continue
            q = int(x[j]); h = int(hi[j]); l = int(lo[j])
            up = q >= h; down = (not up) and q <= l
            if not (up or down) or (up and h >= 254) or (down and l <= 1):
                st.append(None); continue
            if (up and q == 255) or (down and q == 0):
                if next(fl) == 1:
                    st.append(None); continue
            st.append((up, q - h if up else l - q, h, l, j))
        if b[t] < 0 and dim == 2:
            if st[0] is not None:
                if o in pending:
                    seq.append((2, [pending.pop(o), st[0]]))
                else:
                    pending[o] = st[0]
        else:
            seq.append((dim, st))
    for o in sorted(pending):
        seq.append((1, [pending[o], None]))

    def setv(s, dold):
        up, _, h, l, j = s
        x[j] = h + dold if up else l - dold

    for dim, (s1, s2) in seq:
        if dim == 2 and s1 is not None and s2 is not None:
            A_, B_ = s1[1], s2[1]
            if (A_, B_) == (0, 0):
                out.append(0); o1, o2 = 0, 0
            elif (A_, B_) == (1, 0):
                out += [1, 0]; o1, o2 = 0, 0
            elif (A_, B_) == (0, 1):
                out += [1, 1]; o1, o2 = 0, 0
            elif A_ == 2 and B_ in (0, 1):
                out.append(B_); o1, o2 = 1, 0
            elif B_ == 2 and A_ in (0, 1):
                out.append(A_); o1, o2 = 0, 1
            elif A_ >= 3 and B_ <= 1:
                o1, o2 = A_ - 1, B_
            elif A_ <= 1 and B_ >= 3:
                o1, o2 = A_, B_ - 1
            else:
                o1, o2 = A_, B_
            setv(s1, o1); setv(s2, o2)
        else:
            for s in (s1, s2):
                if s is not None:
                    d = s[1]
                    if d in (0, 1):
                        out.append(d); setv(s, 0)
                    else:
                        setv(s, d - 1)
    return out


# --------------------------------------------------------------------- top level ----
def _bits(v, n): return [(int(v) >> (n - 1 - i)) & 1 for i in range(n)]
def _int(b):
    v = 0
    for t in b:
        v = (v << 1) | int(t)
    return v


def psnr(a, b):
    m = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float('inf') if m == 0 else 10 * math.log10(255 ** 2 / m)


# header: nested 1 | gran 2 | cpx 1 | KA 20 | KB 20 | L 22 | uA 22 | nfA 16 | nfB 14 | choiceB 32*4 | flagsB
HB = 1 + 2 + 1 + 20 + 20 + 22 + 22 + 16 + 14 + NCLS * NOPT_BITS


def embed(cover, secret, cpx=0, split=0.5, slack=(1.0, 1.05, 1.15, 1.3, 1.6), allowed=None, gran=2, nested=0):
    """allowed: optional set of option indices (ablation); None = all."""
    global _SAT
    H, W = cover.shape; shape = (H, W)
    secret = np.asarray(secret, np.int64); L = len(secret)
    x0 = cover.astype(np.int64).ravel()
    _SAT = set(np.flatnonzero((x0 == 0) | (x0 == 255)).tolist())
    nA = min(int(math.ceil(L * split)), L)
    best = None
    for sA in slack:                         # layer A
        xA = x0.copy()
        a, b, cls = layer_setup(xA, shape, 0, cpx, gran)
        DYN[0] = gran == 3
        BA, CA = option_stats(xA, shape, 0, a, b, cls)
        chA, _ = choose_options(BA, CA, nA * sA, allowed)
        uA, KA, fA, _ = embed_layer(xA, shape, 0, cpx, chA, np.concatenate([secret, np.zeros(64, np.int64)]), 0, nA, gran)
        if uA >= nA:
            break
    else:
        return None, 'capacity A'
    extra = [_bits(c, NOPT_BITS) for c in chA]
    tailA = sum(extra, []) + fA                      # A's options + flags travel in B's payload
    nfB = 0
    for sB in slack:
        ok = False
        for _ in range(4):
            nh = HB + nfB
            if nh > W:
                return None, 'header'
            stream = np.concatenate([secret, x0[:nh] & 1, np.array(tailA, np.int64), np.zeros(64, np.int64)])
            total = L + nh + len(tailA)
            x = xA.copy()
            a, b, cls = layer_setup(x, shape, 1, cpx, gran)
            DYN[0] = gran == 3
            BB, CB = option_stats(x, shape, 1, a, b, cls)
            chB, _ = choose_options(BB, CB, (total - uA) * sB, allowed)
            uB, KB, fB, _ = embed_layer(x, shape, 1, cpx, chB, stream, uA, total - uA, gran)
            if uB < total - uA:
                break
            if len(fB) <= nfB:
                ok = True; break
            nfB = len(fB)
        if ok:
            break
    else:
        return None, 'capacity B'
    fB = fB + [0] * (nfB - len(fB))                  # header reserves exactly nh = HB + nfB
    hdr = (_bits(nested, 1) + _bits(gran - 1, 2) + _bits(cpx, 1) + _bits(KA, 20) + _bits(KB, 20) + _bits(L, 22) + _bits(uA, 22)
           + _bits(len(fA), 16) + _bits(nfB, 14) + sum((_bits(c, NOPT_BITS) for c in chB), []) + fB)
    hdr += [0] * (nh - len(hdr))
    x[:nh] = (x[:nh] & ~1) | np.array(hdr, np.int64)
    return x.reshape(shape).astype(np.uint8), dict(KA=KA, KB=KB, nh=nh, flags=len(fA) + len(fB),
                                                   chA=chA, chB=chB, gran=gran)


def extract(marked, return_nested=False):
    H, W = marked.shape; shape = (H, W)
    x = marked.astype(np.int64).ravel().copy()
    h = (x[:HB] & 1).tolist()
    p = 0
    def take(n):
        nonlocal p
        v = h[p:p + n]; p += n
        return v
    nested = _int(take(1)); gran = _int(take(2)) + 1; cpx = _int(take(1)); KA = _int(take(20)); KB = _int(take(20)); L = _int(take(22))
    uA = _int(take(22)); nfA = _int(take(16)); nfB = _int(take(14))
    chB = [_int(take(NOPT_BITS)) for _ in range(NCLS)]
    fB = (x[HB:HB + nfB] & 1).tolist()
    nh = HB + nfB
    bB = extract_layer(x, shape, 1, cpx, chB, KB, fB, gran)
    stream_B = np.array(bB, np.int64)              # = stream[uA : ...]
    off = L + nh - uA                              # where tailA starts inside B's bits
    tail = stream_B[off:off + NCLS * NOPT_BITS + nfA]
    chA = [_int(tail[i * NOPT_BITS:(i + 1) * NOPT_BITS]) for i in range(NCLS)]
    fA = tail[NCLS * NOPT_BITS:].tolist()
    bA = extract_layer(x, shape, 0, cpx, chA, KA, fA, gran)
    stream = np.concatenate([np.array(bA[:uA], np.int64), stream_B])
    x[:nh] = (x[:nh] & ~1) | stream[L:L + nh]
    if return_nested:
        return x.reshape(shape).astype(np.uint8), stream[:L], nested
    return x.reshape(shape).astype(np.uint8), stream[:L]


# ------------------------------------------------------------- multi-round (capacity) ----
def embed_multi(cover, secret, rounds_split=(1.0,), cfgs=None):
    """Nested rounds for payloads beyond single-round capacity. rounds_split: fractions of the
    secret per round (sum 1). cfgs: per-round (cpx, split, gran); default: search each round."""
    secret = np.asarray(secret, np.int64); L = len(secret)
    cuts = np.round(np.cumsum((0,) + tuple(rounds_split)) * L).astype(int)
    x = cover.copy()
    for r in range(len(rounds_split)):
        part = secret[cuts[r]:cuts[r + 1]]
        best = None
        for cpx, sp, gran in (cfgs[r:r + 1] if cfgs else [(c, s_, g) for g in (2, 3) for c in (0, 1) for s_ in (0.5, 0.6)]):
            m, info = embed(x, part, cpx, sp, gran=gran, nested=int(r > 0))
            if m is not None:
                p = psnr(cover, m)
                if best is None or p > best[0]:
                    best = (p, m)
        if best is None:
            return None, f'capacity (round {r + 1})'
        x = best[1]
    return x, dict(rounds=len(rounds_split))


def extract_multi(marked):
    x = marked; parts = []
    while True:
        x, s, nested = extract(x, return_nested=True)
        parts.append(s)
        if not nested:
            break
    return x, np.concatenate(parts[::-1])
