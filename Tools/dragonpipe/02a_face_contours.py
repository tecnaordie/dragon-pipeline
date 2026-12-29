"""Eye and mouth contours.
Eyes: from renders taken along each eye's own axis (bl_render job_eye.json). The cut follows the inner edge of
the painted dark lid line, so that line stays on the skin as the lid rim.
Mouth: from the hero geometry: the upper-lip overhang step is measured in 2 mm columns."""
import sys, json, numpy as np
from mh_common import *
from PIL import Image, ImageDraw
from scipy import ndimage as nd

ORTHO, RES = CFG['eyes']['L']['width'], CFG['eyes']['L']['res']


def eye_frame(side):
    e = CFG['eyes'][side]
    cs = np.array(e['center'], float); w = np.array(e['axis'], float); w = w / np.linalg.norm(w)
    up = np.array([0, 1., 0]) - w[1] * w; up /= np.linalg.norm(up)
    right = np.cross(-w, up)
    target = np.array(e['target'], float)
    return cs, w, up, right, target


def px_to_world(side, u, v):
    cs, w, up, right, target = eye_frame(side); s = ORTHO / RES
    a = (np.asarray(u) - RES / 2) * s; b = -(np.asarray(v) - RES / 2) * s
    return target + a[..., None] * right + b[..., None] * up


def eye_contour(side):
    img = np.asarray(Image.open(WORK / 'probe' / f'eye_{side}.png').convert('RGB')).astype(float)
    lum = img.mean(2)
    EC = CFG['eyes'][side]
    if EC.get('poly_px'):      # hand-set opening polygon in the 720 px eye probe (closed, any count): used when no colour threshold separates the eye
        Pp = np.array(EC['poly_px'] + [EC['poly_px'][0]], float); sl = np.r_[0, np.cumsum(np.hypot(*np.diff(Pp, axis=0).T))]; tt = np.linspace(0, sl[-1], 360, endpoint=False)
        U = np.interp(tt, sl, Pp[:, 0]); V = np.interp(tt, sl, Pp[:, 1])
        vis = Image.fromarray(img.astype(np.uint8)); ImageDraw.Draw(vis).line(list(zip(U, V)) + [(U[0], V[0])], fill=(255, 0, 0), width=2); vis.save(QA / f'face_contour_eye_{side}.png')
        return U, V
    notskin = EC.get('contour_mode') == 'notskin'     # eyes with no dark lid line: the opening is where the colour leaves the skin colour
    if notskin:
        patches = np.concatenate([img[a:a + 50, b:b + 50].reshape(-1, 3) for a in (0, RES - 50) for b in (0, RES - 50)])
        skin = np.median(patches, axis=0); dark = np.linalg.norm(img - skin, axis=2) > EC.get('skin_dist', 70)
        dark = nd.binary_opening(dark, iterations=3)
    else: dark = lum < EC.get('dark_thr', 70)       # species config: dark-skinned dragons need a lower threshold
    lab, n = nd.label(nd.binary_closing(dark, iterations=EC.get('close_it', 3)))
    # the lid line is the largest dark ring touching the eye centre area
    sizes = nd.sum(np.ones_like(lum), lab, range(1, n + 1)); big = 1 + int(np.argmax(sizes))
    if notskin: big = lab[RES // 2 + 10, RES // 2 + 40] or big     # component holding the window centre
    blob = nd.binary_fill_holes(lab == big)
    blob = nd.binary_opening(blob, iterations=4)
    cy, cx = nd.center_of_mass(blob)
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False); outer = np.zeros(360); inner = np.zeros(360)
    for i, a in enumerate(ang):
        r = np.arange(0, 700, 0.5); x = cx + r * np.cos(a); y = cy + r * np.sin(a)
        ok = (x >= 0) & (x < RES - 1) & (y >= 0) & (y < RES - 1); r, x, y = r[ok], x[ok], y[ok]
        inb = blob[y.astype(int), x.astype(int)]
        ro = r[np.flatnonzero(inb)[-1]]; outer[i] = ro
        # walk inward from the outer edge until 4 consecutive light pixels (inner edge of the dark band)
        seg = (r <= ro) & (r > ro - 120)
        rr = r[seg][::-1]; ll = lum[y[seg].astype(int)[::-1], x[seg].astype(int)[::-1]]
        light = ll > 95; k = 0; found = ro - 6
        for j in range(len(rr) - 8):
            if light[j:j + 8].all(): found = rr[j]; break
        inner[i] = found
    band = outer - inner
    band = nd.median_filter(band, size=61, mode='wrap')            # remove pupil/ridge outliers
    band = np.clip(band, 6, 40)
    if notskin: band = np.full(360, 0.0)                           # cut right on the eye / skin boundary
    rin = outer - band - 1.0                                          # 0.25 mm inside the light edge
    F = np.fft.rfft(rin); F[14:] = 0; rin = np.fft.irfft(F, n=len(rin))   # low-pass: keep 13 harmonics
    U = cx + rin * np.cos(ang); V = cy + rin * np.sin(ang)
    vis = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(vis)
    d.line(list(zip(U, V)) + [(U[0], V[0])], fill=(255, 0, 0), width=2)
    d.line(list(zip(cx + outer * np.cos(ang), cy + outer * np.sin(ang))), fill=(0, 255, 0), width=1)
    vis.save(QA / f'face_contour_eye_{side}.png')
    return U, V


if __name__ == '__main__':
    out = {}
    for side in ('L', 'R'):
        U, V = eye_contour(side); P3 = px_to_world(side, U, V)
        cs, w, up, right, target = eye_frame(side)
        out[f'eye_{side}'] = dict(poly_ab=np.c_[(P3 - target) @ right, (P3 - target) @ up].tolist(), cs=cs.tolist(), w=w.tolist(),
                                  up=up.tolist(), right=right.tolist(), target=target.tolist())
        print(side, 'contour extent mm', np.ptp((P3 - target) @ right) * 1000, np.ptp((P3 - target) @ up) * 1000)
    jdump(out, WORK / 'face_contours.json')

