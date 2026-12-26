"""Moving chimney smoke, ray-marched in numpy on the camera image: the column of fx/smoke.py (same shape and numbers), a few seconds a frame instead of minutes.
Reads steam.json. Every plume is drawn far to near over the picture and is hidden by whatever stands in front of it (dist = metres along each ray)."""
import json, numpy as np
from scipy import ndimage as ni
from common import *
HOLE, WIDEN, BEND, WANDER, RISE = .26, .118, .62, .34, 1.0
DIM, LIT = np.array([.112, .118, .148], np.float32), np.array([.136, .145, .180], np.float32)      # thin and dense smoke, measured in the Cycles render of the still
STEPS = 28
def _tile(n, octaves, seed):
    """noise that repeats, 0..1 around .5, one cell of the first octave = 4 voxels"""
    r = np.random.default_rng(seed); a = 0; w = 1.; s = 0
    for o in range(octaves):
        k = n//4*2**o
        if k > n: break
        g = r.random((k,)*3).astype(np.float32); b = ni.zoom(np.pad(g, 2, mode='wrap'), n/k, order=1, grid_mode=True, mode='nearest') if k < n else np.pad(g, 2, mode='wrap'); c = (b.shape[0]-n)//2; b = b[c:c+n, c:c+n, c:c+n]
        a = a + w*(ni.gaussian_filter(b, .5*n/k, mode='wrap')); s += w; w *= .6
    a = (a/s); return np.clip(.5 + (a-a.mean())/a.std()*.125, 0, 1).astype(np.float32)
BIG, FINE = _tile(64, 3, 3), _tile(64, 3, 9)
def look3(A, q, f):
    return ni.map_coordinates(A, [(c*f*4) for c in q], order=1, mode='grid-wrap')
def ss(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
_w = np.random.default_rng(21).random((64, 512, 2))
def wander(i, x):
    x = np.asarray(x) + 200; k = np.floor(x).astype(int); u = x-k; u = u*u*(3-2*u); t = _w[i % 64]; return t[k % 512]*(1-u)[..., None] + t[(k+1) % 512]*u[..., None]
def centre(i, h, lift, t):
    w = .5 + (wander(i, h*.16 - t*.14)-.5)*.8; a = h*WANDER; return h*h/(h+lift)*BEND + (w[..., 0]-.5)*a, (w[..., 1]-.5)*a
def draw(img, dist, cam, lens, t, spec=None):
    H, W = dist.shape; spec = spec or json.load(open(ROOT+'/steam.json')); R, C = cam[:3, :3], cam[:3, 3]; F = W*lens/36; img = img.copy()
    order = sorted(range(len(spec)), key=lambda i: -np.linalg.norm(np.array(spec[i]['at'])-C))
    for i in order:
        s = spec[i]; sc, tall, lift, a = s.get('scale', 1.), s.get('tall', 24.), s.get('lift', 9.), np.radians(s.get('turn', 0)); Z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); at = np.array(s['at'], float)
        h = np.linspace(0, tall, 40); cx, cy = centre(i, h, lift, t); r = HOLE + h*WIDEN; P = at + np.stack([cx, cy, h], 1)*sc @ Z.T; q = (P-C) @ R; d = -q[:, 2]
        if d.min() < 1: continue
        u, v = q[:, 0]/d*F + W/2, H/2 - q[:, 1]/d*F; pr = r*sc/d*F*2.0; x0, x1 = int(max((u-pr).min(), 0)), int(min((u+pr).max()+1, W)); y0, y1 = int(max((v-pr).min(), 0)), int(min((v+pr).max()+1, H))
        if x1-x0 < 2 or y1-y0 < 2: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; near = np.zeros(xx.shape, bool)
        best = np.full(xx.shape, 1e9)
        hm = np.zeros(xx.shape)
        for k in range(len(h)-1):                                         # which height each pixel looks at, and whether it can touch the column at all
            e = np.array([u[k+1]-u[k], v[k+1]-v[k]]); g = np.clip(((xx+.5-u[k])*e[0] + (yy+.5-v[k])*e[1])/max(e @ e, 1e-6), 0, 1); dd = np.hypot(xx+.5-u[k]-g*e[0], yy+.5-v[k]-g*e[1])/(pr[k]+(pr[k+1]-pr[k])*g); m = dd < best; best[m] = dd[m]; hm[m] = (h[k] + g*(h[k+1]-h[k]))[m]
        near = best < 1; Y, X = yy[near], xx[near]
        if not len(X): continue
        D = np.stack([(X+.5-W/2)/F, (H/2-Y-.5)/F, -np.ones(len(X))], 1); D /= np.linalg.norm(D, axis=1)[:, None]; D = D @ R.T
        hp = hm[near]; ccx, ccy = centre(i, hp, lift, t); Pc = at + np.stack([ccx, ccy, hp], 1)*sc @ Z.T; mid = ((Pc-C)*D).sum(1); half = (HOLE+hp*WIDEN)*sc*2.2; dz = 2*half/STEPS
        jit = np.random.default_rng(i*1000+7).random((H, W))[Y, X]; tk = mid[:, None] - half[:, None] + (np.arange(STEPS)[None]+jit[:, None])*dz[:, None]
        L = ((C + D[:, None]*tk[..., None] - at) @ Z)/sc; z = L[..., 2]; hh = np.maximum(z, 0); ax, ay = centre(i, hh, lift, t); r = HOLE+hh*WIDEN; qx, qy = (L[..., 0]-ax)/r, (L[..., 1]-ay)/r
        p = (qx + i*13.7, qy, np.log(r)/.135 - t*RISE); dd = np.sqrt(qx*qx+qy*qy) + (look3(BIG, p, .62)-.5)*2.4
        body = ss(1., .1, dd)
        w = body > 0; fine = np.zeros_like(body); fine[w] = look3(FINE, [c[w] for c in p], 1.9)
        body = np.maximum(body - np.maximum(fine-.36, 0)*2.1, 0)
        rho = body*(HOLE/r)**1.05*ss(tall*.98, tall*.35, hh)*ss(-.1, .12, z)*12.5*s.get('density', 1.)/sc
        vis = np.clip((dist[Y, X][:, None]-tk)/dz[:, None]+.5, 0, 1); al = 1-np.exp(-(rho*vis).sum(1)*dz)
        A = np.zeros(xx.shape, np.float32); A[near] = al; A = ni.gaussian_filter(A, .6); A = A*(ni.maximum_filter(near, 3)); A = A[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1]*(1-A) + A*(DIM+(LIT-DIM)*A)
    return img
