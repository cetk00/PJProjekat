"""Detekcija feromagnetnih čestica (samo OpenCV + NumPy).

    python detect.py ULAZNI_FOLDER IZLAZNI_FOLDER [--overlay FOLDER]
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

# Parametri koje treba podesiti prema referentnim anotacijama
P = dict(
    sigma=2.5,        # zaglađivanje šuma i ogrebotina
    thr_scale=1.0,    # množilac Otsu praga
    crack_size=11,    # veličina jezgra za black-hat (širina pukotina)
    crack_thr=12,     # minimalni kontrast pukotine
    h=30,            # dubina "doline" potrebna za razdvajanje čestica (px)
    min_area=100,      # najmanja površina čestice
    grow=0,           # proširenje (+) ili sužavanje (-) maske čestice
    hole=700,         # najveća rupa unutar čestice koja se popunjava
    channel="r",      # kanal za segmentaciju
    flat=0.25,         # jačina korekcije osvjetljenja (0 = bez korekcije)
    median=5,         # veličina medijan filtra
    open=1,           # morfološko otvaranje maske
    merge=0.95,        # spajanje regiona bez jasne granice (0 = isključeno)
    pad=0.5,          # dodatak na stranice pravougaonika
    csigma=1.0,       # zaglađivanje za detekciju tankih pukotina
    c2_size=5,        # veličina jezgra za tanke pukotine
    c2_thr=12,       # prag tankih pukotina (255 = isključeno)
    cdil=1,
    weak=9.9,         # najmanja "slabost" pukotine (tamnoća/svjetlina) za spajanje; >2 = isključeno
    wlen=0.5,         # najmanja dužina pukotine u odnosu na manji region
    wrad=4,           # najveća širina pukotine koja se premošćuje (px)
    big=1000000000.0,          # komponente veće od ovoga koriste hbig umjesto h
    hbig=8.0,         # osjetljivost dijeljenja za velike komponente
    ropen=0.0,        # (1) otvaranje regiona: polumjer = ropen * sqrt(površina); 0 = isključeno
    sol=0.0,          # (2) regioni sa solidnošću ispod ovoga se dodatno dijele; 0 = isključeno
    hsol=3.0,         # (2) osjetljivost dijeljenja za takve regione
    solmin=3000,      # (2) najmanja površina regiona koji se dijeli
    hess=14,       # (5) prag Hessian filtra za doline; 255 = isključeno
    hscales=4,      # (5) skala Hessian filtra
    ws="auto",
    wsd="dist",       # kod ws="auto": režim za rijetke slike ("dist", "color", "tree")
    wsc="color",      # kod ws="auto": režim za guste slike
    tlev=20,          # (tree) broj nivoa praga svjetline
    tstep=3.0,        # (tree) korak praga svjetline
    tdelta=0.02,      # (tree) potrebno poboljšanje solidnosti za dijeljenje
    tseed=150,        # (tree) najmanja površina zrna-sjemena
    combo=2,          # 2 = za svaku komponentu bira najbolju od više podjela (po konveksnosti); 0 = jedna podjela
    cdelta=-0.05,     # (combo) tdelta za podjelu iz stabla
    cseed=300,        # (combo) tseed za podjelu iz stabla
    extra=(("color", {"h": 60}),),  # (combo=2) dodatni kandidati: ((ws, {parametri}), ...)
    ebias=-0.005,      # prednost dodatnih kandidata
    cbias=-0.02,        # (combo=2) prednost podjele iz stabla (negativno = manje preferirana)
    wcov=0.43,        # (7) kod ws="auto": gušće slike (veći udio bakra) koriste "color", rjeđe "dist"
    hd=25,          # (7) h za "dist" režim       # (6) "color" ili "dist": po čemu se računa watershed
    a_size=61,        # prozor lokalnog praga (neparan)
    a_off=-255,       # ofset lokalnog praga (-255 = isključeno)
    a_sigma=0,        # zaglađivanje za lokalni prag           # debljanje pukotina radi zatvaranja linija
)
COLUMNS = ["centroid_x", "centroid_y", "area_px",
           "major_axis_px", "minor_axis_px", "orientation_deg"]


def ellipse(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def foreground(img, p):
    smooth = cv2.GaussianBlur(cv2.medianBlur(img, p["median"]), (0, 0), p["sigma"])
    if p["channel"] == "l":
        red = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)[:, :, 0]
    elif p["channel"] == "max":
        red = smooth.max(axis=2)
    elif p["channel"] == "a":
        lab_ = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
        red = lab_[:, :, 1]
    elif p["channel"] == "rb":
        red = np.clip(smooth[:, :, 2].astype(np.int16) - smooth[:, :, 0] + 100, 0, 255).astype(np.uint8)
    elif p["channel"] == "sat":
        red = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)[:, :, 1]
    elif p["channel"] == "maxa":
        lab_ = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
        red = cv2.addWeighted(smooth.max(axis=2), 0.5, lab_[:, :, 1], 0.5, 0)
    elif p["channel"] == "rg":
        red = cv2.addWeighted(smooth[:, :, 2], 0.7, smooth[:, :, 1], 0.3, 0)
    else:
        red = smooth[:, :, 2]
    # prag koji prati neravnomjerno osvjetljenje
    local_max = cv2.dilate(cv2.resize(red, None, fx=0.125, fy=0.125,
                                      interpolation=cv2.INTER_AREA), ellipse(31))
    local_max = cv2.GaussianBlur(local_max, (0, 0), 15)
    local_max = cv2.resize(local_max, red.shape[::-1]).astype(np.float32)
    gain = np.median(local_max) / np.maximum(local_max, 1)
    flat = np.clip(red * gain ** p["flat"], 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = (flat > t * p["thr_scale"]).astype(np.uint8) * 255
    base = mask.copy()
    # uske tamne pukotine između čestica
    cracks = cv2.morphologyEx(flat, cv2.MORPH_BLACKHAT, ellipse(p["crack_size"]))
    mask[cracks > p["crack_thr"]] = 0
    if p["hess"] < 255:
        g32 = flat.astype(np.float32)
        valley = np.zeros_like(g32)
        for sg in (p["hscales"], p["hscales"] * 1.6):
            gb = cv2.GaussianBlur(g32, (0, 0), sg)
            ixx = cv2.Sobel(gb, cv2.CV_32F, 2, 0, ksize=3)
            iyy = cv2.Sobel(gb, cv2.CV_32F, 0, 2, ksize=3)
            ixy = cv2.Sobel(gb, cv2.CV_32F, 1, 1, ksize=3)
            lam = 0.5 * (ixx + iyy) + np.sqrt(0.25 * (ixx - iyy) ** 2 + ixy ** 2)
            valley = np.maximum(valley, np.maximum(lam, 0) * sg * sg / 8.0)
        hv = (valley > p["hess"]).astype(np.uint8)
        if p["cdil"] > 0:
            hv = cv2.dilate(hv, ellipse(2 * p["cdil"] + 1))
        mask[hv > 0] = 0
    if p["a_off"] > -255:
        # tamnije doline unutar svijetle površine: piksel mora biti bar a_off
        # iznad lokalne srednje vrijednosti (a_off < 0 dozvoljava malo tamnije)
        src = cv2.GaussianBlur(flat, (0, 0), p["a_sigma"]) if p["a_sigma"] else flat
        local = cv2.blur(src, (p["a_size"], p["a_size"]))
        mask[src.astype(np.int16) < local.astype(np.int16) + p["a_off"]] = 0
    if p["c2_thr"] < 255:
        fine = cv2.GaussianBlur(cv2.medianBlur(img, 3), (0, 0), p["csigma"]).max(axis=2)
        fine = np.clip(fine * gain ** p["flat"], 0, 255).astype(np.uint8)
        thin = cv2.morphologyEx(fine, cv2.MORPH_BLACKHAT, ellipse(p["c2_size"]))
        thin = (thin > p["c2_thr"]).astype(np.uint8)
        if p["cdil"] > 0:
            thin = cv2.dilate(thin, ellipse(2 * p["cdil"] + 1))
        mask[thin > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(p["open"]))
    # popunjavanje samo malih rupa (ogrebotine, tačke)
    n, lab, st, _ = cv2.connectedComponentsWithStats(255 - mask, connectivity=4)
    small = st[:, cv2.CC_STAT_AREA] < p["hole"]
    small[0] = False
    mask[small[lab]] = 255
    return mask, smooth, base, flat


def h_maxima_markers(dist, h):
    """Regionalni maksimumi visine bar h (morfološka rekonstrukcija)."""
    rec = np.maximum(dist - h, 0)
    kernel = np.ones((3, 3), np.uint8)
    while True:
        new = np.minimum(cv2.dilate(rec, kernel), dist)
        if np.max(new - rec) < 1e-3:
            break
        rec = new
    dome = cv2.dilate(rec, kernel)
    # pikseli regionalnih maksimuma rekonstruisane mape
    peaks = (rec >= dome - 1e-3) & (rec > 0)
    n, lab = cv2.connectedComponents(peaks.astype(np.uint8))
    # odbaci dijelove platoa koji se spuštaju ka višem susjedu
    higher = (dome > rec + 1e-3).astype(np.uint8)
    near = cv2.dilate(rec * (1 - higher), kernel)
    bad = np.unique(lab[peaks & (near > rec + 1e-3)])
    lab[np.isin(lab, bad)] = 0
    return lab


def merge_regions(lab, mask, dist, smooth, limit):
    """Spaja susjedne regione čija zajednička granica nije ni uska ni tamna."""
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float64)
    n = int(lab.max()) + 1
    flat = lab.ravel()
    count = np.maximum(np.bincount(flat, minlength=n), 1)
    mean = np.bincount(flat, gray.ravel(), minlength=n) / count
    peak = np.zeros(n)
    np.maximum.at(peak, flat, dist.ravel())
    pairs, d, g = [], [], []
    # pikseli granice razvodnica: gledaju se susjedi lijevo/desno i gore/dolje
    border = (lab == 0) & (mask > 0)
    ys, xs = np.nonzero(border[1:-1, 1:-1])
    ys, xs = ys + 1, xs + 1
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a, b = lab[ys - dy, xs - dx], lab[ys + dy, xs + dx]
        ok = (a > 0) & (b > 0) & (a != b)
        pairs.append(np.minimum(a[ok], b[ok]).astype(np.int64) * n
                     + np.maximum(a[ok], b[ok]))
        d.append(dist[ys[ok], xs[ok]])
        g.append(gray[ys[ok], xs[ok]])
    pairs, d, g = map(np.concatenate, (pairs, d, g))
    if not pairs.size:
        return lab
    keys, inv = np.unique(pairs, return_inverse=True)
    saddle = np.zeros(keys.size)
    np.maximum.at(saddle, inv, d)
    light = np.bincount(inv, g) / np.bincount(inv)
    a, b = keys // n, keys % n
    narrow = saddle / np.maximum(np.minimum(peak[a], peak[b]), 1)
    bright = light / np.maximum(np.minimum(mean[a], mean[b]), 1)
    score = narrow * np.clip(bright, 0, 1.2) ** 2
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in np.flatnonzero(score > limit):
        ra, rb = root(a[k]), root(b[k])
        if ra != rb:
            parent[rb] = ra
    roots = np.array([root(i) for i in range(n)])
    out = roots[lab].astype(np.int32)
    # popunjavanje linija razvodnica unutar spojenih regiona
    closed = cv2.dilate(out.astype(np.float32), np.ones((3, 3), np.uint8))
    eroded = out.astype(np.float32).copy()
    eroded[eroded == 0] = 1e9
    eroded = cv2.erode(eroded, np.ones((3, 3), np.uint8))
    fill = border & (closed == eroded)
    out[fill] = closed[fill].astype(np.int32)
    return out


def merge_cracks(lab, crack, flat, p):
    """Spaja regione razdvojene "slabom" pukotinom (npr. ogrebotinom na zrnu).

    Pukotina je slaba ako je skoro jednako svijetla kao zrna koja razdvaja i
    ako je dugačka u odnosu na manji od dva regiona.
    """
    n = int(lab.max()) + 1
    ys, xs = np.nonzero(crack & (lab == 0))
    if not ys.size:
        return lab
    h, w = lab.shape
    key = np.full(ys.size, -1, np.int64)
    for d in range(1, p["wrad"] + 1):
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            y1, x1, y2, x2 = ys - d * dy, xs - d * dx, ys + d * dy, xs + d * dx
            ok = (key < 0) & (y1 >= 0) & (y2 >= 0) & (y1 < h) & (y2 < h) \
                & (x1 >= 0) & (x2 >= 0) & (x1 < w) & (x2 < w)
            a = np.zeros(ys.size, np.int64)
            b = np.zeros(ys.size, np.int64)
            a[ok], b[ok] = lab[y1[ok], x1[ok]], lab[y2[ok], x2[ok]]
            hit = ok & (a > 0) & (b > 0) & (a != b)
            key[hit] = np.minimum(a[hit], b[hit]) * n + np.maximum(a[hit], b[hit])
    found = key >= 0
    if not found.any():
        return lab
    keys, inv = np.unique(key[found], return_inverse=True)
    g = flat[ys[found], xs[found]].astype(np.float64)
    count = np.bincount(inv)
    dark = np.bincount(inv, g) / count
    area = np.maximum(np.bincount(lab.ravel(), minlength=n), 1)
    mean = np.bincount(lab.ravel(), flat.ravel().astype(np.float64), minlength=n) / area
    a, b = keys // n, keys % n
    weakness = dark / np.maximum(np.minimum(mean[a], mean[b]), 1)
    length = count / np.sqrt(np.minimum(area[a], area[b]))
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in np.flatnonzero((weakness > p["weak"]) & (length > p["wlen"])):
        ra, rb = root(a[k]), root(b[k])
        if ra != rb:
            parent[rb] = ra
    roots = np.array([root(i) for i in range(n)])
    merged = (roots[keys // n] == roots[keys % n])[inv]
    out = roots[lab].astype(np.int32)
    # piksele pukotine dodijeli spojenom regionu
    sel = np.flatnonzero(found)[merged]
    out[ys[sel], xs[sel]] = roots[keys[inv[merged]] // n]
    return out


def tree_seeds(mask, flat, p):
    """Sjemena iz stabla komponenti: prag svjetline se postepeno diže, a komponenta
    se dijeli samo ako joj se time poveća konveksnost (solidnost) za bar tdelta."""
    seeds = np.zeros(mask.shape, np.int32)
    inside = mask > 0
    if not inside.any():
        return seeds
    base = float(np.percentile(flat[inside], 2))
    minseed = p["tseed"]
    nid = [1]

    def comps(binm):
        n, lab, st, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
        sol = np.ones(n)
        pts = {}
        cs, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            x, y = c[0][0]
            l = int(lab[y, x])
            if l == 0 or st[l, cv2.CC_STAT_AREA] < minseed:
                continue
            pts[l] = (y, x)
            hull = cv2.convexHull(c)
            ha = cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1
            sol[l] = min(st[l, cv2.CC_STAT_AREA] / ha, 1.0)
        return lab, st, sol, pts

    def region(lab, st, l):
        x, y, w, h = st[l, 0], st[l, 1], st[l, 2], st[l, 3]
        return (y, x, lab[y:y + h, x:x + w] == l)

    def paint(r):
        y, x, m = r
        seeds[y:y + m.shape[0], x:x + m.shape[1]][m] = nid[0]
        nid[0] += 1

    lab, st, sol, pts = comps(mask)
    active = {l: [sol[l], region(lab, st, l)] for l in pts}
    prev = lab
    for k in range(1, int(p["tlev"]) + 1):
        if not active:
            break
        binm = ((flat > base + k * p["tstep"]) & inside).astype(np.uint8)
        lab, st, sol, pts = comps(binm)
        kids = {}
        for l, (y, x) in pts.items():
            par = int(prev[y, x])
            if par in active:
                kids.setdefault(par, []).append(l)
        nxt = {}
        for par, chain in active.items():
            ch = kids.get(par, [])
            if not ch:
                paint(chain[1])
            elif len(ch) == 1:
                nxt[ch[0]] = chain
            else:
                ar = np.array([st[c, cv2.CC_STAT_AREA] for c in ch], float)
                avg = float((ar * sol[ch]).sum() / ar.sum())
                if avg > chain[0] + p["tdelta"]:
                    for c in ch:
                        nxt[c] = [sol[c], region(lab, st, c)]
                else:
                    paint(chain[1])
        active, prev = nxt, lab
    for chain in active.values():
        paint(chain[1])
    return seeds


def split_nonconvex(lab, p):
    """Dijeli regione niske solidnosti (spojena zrna) distance-transform watershedom."""
    out = lab.copy()
    nxt = int(lab.max()) + 1
    ys, xs = np.nonzero(lab)
    v = lab[ys, xs]
    order = np.argsort(v, kind="stable")
    ys, xs, v = ys[order], xs[order], v[order]
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], v.size]):
        if b - a < p["solmin"]:
            continue
        py, px = ys[a:b], xs[a:b]
        hull = cv2.convexHull(np.column_stack((px, py)).astype(np.int32))
        ha = cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1
        if (b - a) / ha >= p["sol"]:
            continue
        y0, x0 = py.min() - 2, px.min() - 2
        m = np.zeros((py.max() - y0 + 3, px.max() - x0 + 3), np.uint8)
        m[py - y0, px - x0] = 255
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        seeds = h_maxima_markers(d, p["hsol"])
        if seeds.max() < 2:
            continue
        mk = np.where(seeds > 0, seeds + 1, 0).astype(np.int32)
        mk[m == 0] = 1
        land = np.clip(255 - d * (255.0 / max(d.max(), 1)), 0, 255).astype(np.uint8)
        cv2.watershed(cv2.merge([land, land, land]), mk)
        for k in np.unique(mk[(mk > 1) & (m > 0)])[1:]:
            sel = (mk == k) & (m > 0)
            out[np.nonzero(sel)[0] + y0, np.nonzero(sel)[1] + x0] = nxt
            nxt += 1
    return out


def region_solidity(lab, min_area):
    """Površina i solidnost svakog regiona: {oznaka: (površina, solidnost)}."""
    out = {}
    ys, xs = np.nonzero(lab)
    v = lab[ys, xs]
    order = np.argsort(v, kind="stable")
    ys, xs, v = ys[order], xs[order], v[order]
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], v.size]):
        if b - a < min_area:
            continue
        hull = cv2.convexHull(np.column_stack((xs[a:b], ys[a:b])).astype(np.int32))
        ha = cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1
        out[int(v[a])] = (b - a, min((b - a) / ha, 1.0))
    return out


def combine_n(labs, biases, p):
    """Za svaku povezanu komponentu bira podjelu (od više kandidata) s najkonveksnijim regionima."""
    union = np.zeros(labs[0].shape, bool)
    for l in labs:
        union |= l > 0
    n, comp = cv2.connectedComponents(union.astype(np.uint8))
    quality = []
    for lab in labs:
        info = region_solidity(lab, p["min_area"])
        tot, wsum = np.zeros(n), np.zeros(n)
        ys, xs = np.nonzero(lab)
        v = lab[ys, xs]
        order = np.argsort(v, kind="stable")
        v, ys, xs = v[order], ys[order], xs[order]
        for a in np.flatnonzero(np.r_[True, v[1:] != v[:-1]]):
            l = int(v[a])
            if l in info:
                c = comp[ys[a], xs[a]]
                tot[c] += info[l][0] * info[l][1]
                wsum[c] += info[l][0]
        quality.append(tot / np.maximum(wsum, 1))
    best = np.argmax(np.array(quality) + np.array(biases)[:, None], axis=0)
    out = np.zeros(labs[0].shape, np.int32)
    off = 0
    for k, lab in enumerate(labs):
        sel = (best[comp] == k) & (comp > 0) & (lab > 0)
        out[sel] = lab[sel] + off
        off += int(lab.max()) + 1
    return out


def segment(img, p=P):
    if p["combo"] == 2:
        base_p = dict(p, combo=0)
        labs = [segment_one(img, dict(base_p, ws="dist")),
                segment_one(img, dict(base_p, ws="color")),
                segment_one(img, dict(base_p, ws="tree", tdelta=p["cdelta"], tseed=p["cseed"]))]
        biases = [0.0, 0.0, p["cbias"]]
        for ws_, over in p["extra"]:
            labs.append(segment_one(img, dict(base_p, ws=ws_, **over)))
            biases.append(p["ebias"])
        return combine_n(labs, biases, p)
    return segment_one(img, p)


def segment_one(img, p=P):
    mask, smooth, base, flat = foreground(img, p)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    mode = p["ws"]
    if mode == "auto":
        mode = p["wsc"] if (mask > 0).mean() > p["wcov"] else p["wsd"]
    p = dict(p, ws=mode, h=p["h"] if mode == "color" else p["hd"])
    seeds = tree_seeds(mask, flat, p) if mode == "tree" else h_maxima_markers(dist, p["h"])
    if p["big"] < 1e9:
        nc, cl, st, _ = cv2.connectedComponentsWithStats(mask)
        isbig = st[:, cv2.CC_STAT_AREA] > p["big"]
        isbig[0] = False
        if isbig.any():
            sb = h_maxima_markers(dist, p["hbig"])
            seeds = np.where(isbig[cl], sb, seeds)
    # svaka povezana komponenta mora imati bar jedno sjeme
    n, comps = cv2.connectedComponents(mask)
    has = np.zeros(n, bool)
    has[np.unique(comps[seeds > 0])] = True
    missing = (~has[comps]) & (mask > 0)
    next_id = seeds.max() + 1
    seeds[missing] = comps[missing] + next_id
    markers = seeds.astype(np.int32)
    markers[mask > 0] += 1          # 1 je rezervisano za pozadinu
    markers[(mask > 0) & (seeds == 0)] = 0
    markers[mask == 0] = 1
    if p["ws"] == "dist":
        land = np.clip(255 - dist * (255.0 / 40.0), 0, 255).astype(np.uint8)
        cv2.watershed(cv2.merge([land, land, land]), markers)
    else:
        cv2.watershed(smooth, markers)
    markers[(mask == 0) | (markers <= 1)] = 0
    if p["merge"] > 0:
        markers = merge_regions(markers, mask, dist, smooth, p["merge"])
    if p["sol"] > 0:
        markers = split_nonconvex(markers, p)
    if p["weak"] <= 2:
        markers = merge_cracks(markers, (base > 0) & (mask == 0), flat, p)
    return markers


def particles(labels, p=P):
    rows, contours = [], []
    # granične kutije svih oznaka u jednom prolazu
    ys, xs = np.nonzero(labels)
    v = labels[ys, xs]
    order = np.argsort(v, kind="stable")
    ys, xs, v = ys[order], xs[order], v[order]
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], v.size]):
        if b - a < p["min_area"]:
            continue
        pts = np.column_stack((xs[a:b], ys[a:b])).astype(np.float32)
        if p["ropen"] > 0 and b - a > 400:
            r = int(round(p["ropen"] * np.sqrt(b - a)))
            if r >= 2:
                y0, x0 = int(ys[a:b].min()) - r - 1, int(xs[a:b].min()) - r - 1
                m = np.zeros((int(ys[a:b].max()) - y0 + r + 2, int(xs[a:b].max()) - x0 + r + 2), np.uint8)
                m[ys[a:b] - y0, xs[a:b] - x0] = 255
                mo = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(2 * r + 1))
                nc, cl, st, _ = cv2.connectedComponentsWithStats(mo)
                if nc > 1:
                    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                    oy, ox = np.nonzero(cl == k)
                    if oy.size >= p["min_area"]:
                        pts = np.column_stack((ox + x0, oy + y0)).astype(np.float32)
        c = cv2.convexHull(pts.astype(np.int32))
        area = int(b - a)
        (cx, cy), _, _ = rect = cv2.minAreaRect(pts)
        q = cv2.boxPoints(rect)
        e1, e2 = q[1] - q[0], q[2] - q[1]
        l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
        e = e1 if l1 >= l2 else e2
        angle = float(np.degrees(np.arctan2(e[1], e[0])) % 180)
        angle = 0.0 if round(angle, 2) >= 180 else angle
        rows.append([round(float(cx), 2), round(float(cy), 2), area,
                     round(float(max(l1, l2)) + p["pad"], 2),
                     round(float(min(l1, l2)) + p["pad"], 2), round(angle, 2)])
        contours.append(c)
    return rows, contours


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--overlay", type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.overlay:
        args.overlay.mkdir(parents=True, exist_ok=True)
    images = sorted(f for f in args.input.iterdir()
                    if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".bmp"})
    if not images:
        raise SystemExit(f"Nema slika u {args.input}")
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"{path.name}: ne mogu da učitam sliku")
            continue
        rows, contours = particles(segment(img))
        with open(args.output / f"{path.stem}.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(rows)
        print(f"{path.name}: {len(rows)} čestica")
        if args.overlay:
            vis = img.copy()
            cv2.drawContours(vis, contours, -1, (0, 255, 0), 1)
            for r in rows:
                box = cv2.boxPoints(((r[0], r[1]), (r[3], r[4]), r[5]))
                cv2.polylines(vis, [np.int32(box.round())], True, (255, 255, 0), 1)
            cv2.imwrite(str(args.overlay / f"{path.stem}.jpg"), vis)


if __name__ == '__main__':
    main()