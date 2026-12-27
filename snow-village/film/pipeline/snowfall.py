"""snowfall.py <beauty_dir> <graded_dir> <out_dir> --frames 1-120[:step] [--amount 1.0]
Falling snow over finished frames, no re-render. Flakes live in world space (so the moving camera passes through them), drift with the wind, are blurred by the
shutter and hidden behind whatever stands nearer (ray distance from the beauty EXR). A thin veil with distance stands in for the snow too far off to see."""
import sys, os, argparse, time
from common import *
from comp import load, save16, blur, FPS, ROOT
from scipy import ndimage as ni
#          near far  flakes/m3 radius(m) opacity
SHELLS = [(1.6, 13,  1.6,      .0095,    .85),
          (11,  42,  .55,      .0145,    .85),
          (36, 120,  .055,     .026,     .80)]
WIND, SHUTTER = np.array([.55, -.18, 0.]), .5/FPS
AIR, VEIL, FAR = np.array([.71, .745, .85], np.float32), np.array([.40, .425, .53], np.float32), 1100.
def ss(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def flakes(k, amount):
    n, f, dens, rad, op = SHELLS[k]; L = 1.75*f; N = int(dens*amount*L**3); r = np.random.default_rng(100+k)
    return dict(near=n, far=f, L=L, op=op, base=r.random((N, 3))*L, fall=r.uniform(.85, 1.6, N), r=rad*np.exp(r.normal(0, .32, N)), ph=r.random((N, 2))*2*np.pi, om=r.uniform(1.2, 3.2, N), am=r.uniform(.04, .16, N))
def where(s, t, c):
    g = .8 + .35*np.sin(.7*t+s['ph'][:, 0]*.25)                                             # soft gusts, slightly different for each flake
    p = s['base'] + WIND*t*1. + np.stack([s['am']*np.sin(s['om']*t+s['ph'][:, 0]) + .12*g, s['am']*np.cos(s['om']*t+s['ph'][:, 1]), -s['fall']*t], 1)
    return p
def draw(img, dist, cam, lens, t, S):
    H, W = dist.shape; R, C = cam[:3, :3], cam[:3, 3]; F = W*lens/36; mass = {}
    for s in S:
        L = s['L']; c = C - R[:, 2]*s['far']/2; p0 = where(s, t-SHUTTER/2, c); p1 = where(s, t+SHUTTER/2, c)
        a = c + np.mod(p0-c+L/2, L) - L/2; b = a + (p1-p0); q0, q1 = (a-C) @ R, (b-C) @ R; d = -q0[:, 2]
        m = (d > s['near']) & (d < s['far']) & (np.abs(q0[:, 0]) < d*W/F*.56) & (np.abs(q0[:, 1]) < d*H/F*.6)
        q0, q1, d, r = q0[m], q1[m], d[m], s['r'][m]
        u0, v0 = q0[:, 0]/d*F+W/2, H/2-q0[:, 1]/d*F; d1 = -q1[:, 2]; u1, v1 = q1[:, 0]/d1*F+W/2, H/2-q1[:, 1]/d1*F
        w = s['far']-s['near']; fade = ss(s['near'], s['near']+.15*w, d)*ss(s['far'], s['far']-.2*w, d)
        px = r*F/d; soft = .0032*F/d; area = np.pi*px*px*s['op']*fade; sg = np.sqrt((px*.55)**2+soft**2+.42**2); bn = np.round(np.log2(sg)*2).astype(int)
        n = np.clip(np.ceil(np.hypot(u1-u0, v1-v0)/np.maximum(sg*.7, .5)).astype(int), 1, 24)
        i = np.repeat(np.arange(len(d)), n); k = np.concatenate([np.arange(j) for j in n])if len(n) else np.zeros(0); f = (k+.5)/n[i]
        x = u0[i]+(u1-u0)[i]*f-.5; y = v0[i]+(v1-v0)[i]*f-.5; g = area[i]/n[i]; xi = np.clip((x+.5).astype(int), 0, W-1); yi = np.clip((y+.5).astype(int), 0, H-1); g = g*(dist[yi, xi] > d[i])
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x-x0, y-y0
        for j in np.unique(bn[i]):
            z = bn[i] == j; P = 40; A = mass.setdefault(j, np.zeros((H+2*P, W+2*P)))
            for ox, oy, ww in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)), (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
                X, Y = x0+ox+P, y0+oy+P; o = z & (X >= 0) & (Y >= 0) & (X < W+2*P) & (Y < H+2*P); A += np.bincount(Y[o]*(W+2*P)+X[o], (g*ww)[o], A.size).reshape(A.shape)
    M = sum(ni.gaussian_filter(A, 2**(j/2)) for j, A in mass.items())[P:-P, P:-P]
    A = (1-np.exp(-M))[..., None].astype(np.float32); v = (.34*(1-np.exp(-dist/FAR*2)))[..., None].astype(np.float32); img = img*(1-v)+VEIL*v
    glow = blur(np.maximum(img-img.mean(-1, keepdims=True), 0)*ss(.45, .9, img.max(-1))[..., None], 22*W/1280); col = np.clip(AIR*(.72+.28*blur(img, 40*W/1280).mean(-1, keepdims=True)/.45) + glow*1.6, 0, .97)
    return np.clip(img*(1-A)+col*A, 0, 1)
if __name__ == '__main__':
    q = argparse.ArgumentParser(); q.add_argument('beauty'); q.add_argument('graded'); q.add_argument('out'); q.add_argument('--frames', default='1-120'); q.add_argument('--amount', type=float, default=1.)
    A = q.parse_args(); os.makedirs(A.out, exist_ok=True); r, st = (A.frames.split(':')+['1'])[:2]; r = [int(k) for k in r.split('-')]; C = np.load(ROOT+'/pipeline/cams.npz'); S = [flakes(k, A.amount) for k in range(len(SHELLS))]; print('flakes', [len(s['r']) for s in S])
    for f in range(r[0], r[-1]+1, int(st)):
        t = time.time(); dist = load([A.beauty], f)[0][3]; i = oiio.ImageInput.open(f'{A.graded}/comp_{f:04d}.png'); a = i.read_image(0, 0, 0, 3, oiio.UINT16).astype(np.float32)/65535; i.close()
        save16(f'{A.out}/comp_{f:04d}.png', draw(a, dist, C['M'][f], float(C['lens']), f/FPS, S)); print(f'SNOW {f} {time.time()-t:.1f}s', flush=True)
