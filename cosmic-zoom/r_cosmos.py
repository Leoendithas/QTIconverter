"""Cosmic web -> galaxy field -> Milky Way -> local stars -> Sun: one exponential dive onto a single target.
World unit: kpc, origin = Sun. Web positions come from sim_universe.py."""
from common import *
from numba import njit, prange
import galaxy as G
from sky import splat, bb, draw_stars
NF = 552; WG = .034
BOX = 236e3; FOC = 1/(2*math.tan(math.radians(29)))
SUNG = np.array([8.2*math.cos(-1.05), 8.2*math.sin(-1.05), .02])             # Sun in galaxy frame (inter-arm spur)
GR = look(np.zeros(3), [.35, .55, -.62], (0.2, 0, 1)); GR = np.linalg.qr(GR.T)[0].T; GR *= np.sign(np.linalg.det(GR))   # world->galaxy rotation
DIR = norm([-.80, -.46, .38])                                                # arrival direction, world frame
from sky import EQ2GAL
_g = norm(-SUNG*[1, 1, 0]); W2EQ = EQ2GAL.T@np.array([_g, np.cross([0, 0, 1.], _g), [0, 0, 1.]])@GR     # world -> equatorial, matching the real sky
def dist(f):
    s = f/(NF-1); K = np.array([0, .16, .34, .47, .60, .74, .88, 1.]); L = np.log([150e3, 34e3, 2.6e3, 210., 34., 1.3, 4e-3, 1.2e-5])
    from scipy.interpolate import PchipInterpolator
    return math.exp(float(PchipInterpolator(K, L)(s)))
_lead = [dist(f) for f in range(NF)]
def cam(f):
    d = np.interp(f, np.arange(NF), np.log(_lead)); d = math.exp(d); s = f/(NF-1)
    # rotate the approach slowly so parallax reveals depth; swing low over the galactic disc
    th = .55*(1-s)**1.5; c, q = math.cos(th), math.sin(th); v = np.array([DIR[0]*c-DIR[1]*q, DIR[0]*q+DIR[1]*c, DIR[2]])
    g = norm(GR.T@np.array([-.62, -.52, .60])); w = float(smooth(7.5, 4.2, math.log(d))); w2 = float(smooth(2.6, -1.2, math.log(d))); g2 = norm(GR.T@np.array([.42, -.88, .16]))
    v = norm(v*(1-w)+g*w); v = norm(v*(1-w2)+g2*w2); pos = v*d
    gc = -GR.T@SUNG; ctr = float(smooth(1.6, 4.4, math.log(d)))          # frame the whole galaxy, then the Sun
    aim = gc*ctr*.85; up = norm(np.array([0, 0, 1.])*(1-w)+GR.T@np.array([0, 0, 1.])*w)
    return pos, look(pos, aim, up), d
@njit(parallel=True, fastmath=True, cache=True)
def web(X, lum, col, o, M, foc, W, H, box, dmax, bufs, nearf):
    """Adaptive splat: each particle goes to the mip buffer matching its projected size."""
    n = len(X); nt = 4
    for th in prange(nt):
        for i in range(th*n//nt, (th+1)*n//nt):
            b0, b1, b2 = X[i, 0]-o[0], X[i, 1]-o[1], X[i, 2]-o[2]
            b0 -= box*math.floor(b0/box+.5); b1 -= box*math.floor(b1/box+.5); b2 -= box*math.floor(b2/box+.5)
            for im in range(27):
                p0, p1, p2 = b0+(im % 3-1)*box, b1+(im//3 % 3-1)*box, b2+(im//9-1)*box
                z = M[2, 0]*p0+M[2, 1]*p1+M[2, 2]*p2
                if z < nearf*.4 or z > dmax: continue
                q = foc/z; x = W/2+q*(M[0, 0]*p0+M[0, 1]*p1+M[0, 2]*p2); y = H/2-q*(M[1, 0]*p0+M[1, 1]*p1+M[1, 2]*p2)
                if x < -92 or y < -92 or x >= W+92 or y >= H+92: continue
                s = q*lum[i, 1]; l = 0
                while s > 1.4 and l < 5: s *= .5; l += 1
                f = lum[i, 0]*q*q*9e4*math.exp(-z/90e3)*min(1., (z/nearf-.4)/1.6)*min(1., (dmax-z)/(.25*dmax))
                k = 2.**-l; x = (x+96)*k-.5; y = (y+96)*k-.5; a, b = int(x), int(y); u, v = x-a, y-b; B = bufs[l]; f *= k*k
                if a < 0 or b < 0 or a+1 >= B.shape[2] or b+1 >= B.shape[1]: continue
                for c in range(3):
                    g = f*col[i, c]; B[th, b, a, c] += g*(1-u)*(1-v); B[th, b, a+1, c] += g*u*(1-v); B[th, b+1, a, c] += g*(1-u)*v; B[th, b+1, a+1, c] += g*u*v
@njit(fastmath=True, cache=True)
def board(img, S, cx, cy, half, c, s, gain):
    """Additive rotated billboard of sprite S (n,n,3)."""
    H, W = img.shape[:2]; n = S.shape[0]; r = half*1.42
    for j in range(max(0, int(cy-r)), min(H, int(cy+r)+1)):
        for i in range(max(0, int(cx-r)), min(W, int(cx+r)+1)):
            x, y = (i+.5-cx)/half, (j+.5-cy)/half; u = ((c*x+s*y)*.5+.5)*n-.5; v = ((-s*x+c*y)*.5+.5)*n-.5
            if u < 0 or v < 0 or u >= n-1 or v >= n-1: continue
            a, b = int(v), int(u); f, g = v-a, u-b
            for k in range(3): img[j, i, k] += gain*((S[a, b, k]*(1-g)+S[a, b+1, k]*g)*(1-f)+(S[a+1, b, k]*(1-g)+S[a+1, b+1, k]*g)*f)
def prep():
    fn = f"{DATA}/cosmos.npz"
    if os.path.exists(fn): z = np.load(fn); return [z[k] for k in z.files]
    X = np.load(f"{DATA}/web_x.npy"); rho = np.load(f"{DATA}/web_rho.npy"); from scipy.ndimage import gaussian_filter
    n = 256; rs = gaussian_filter(rho, 1., mode='wrap')
    I = np.minimum((X*(n/160.)).astype(int), n-1); d = rs[I[:, 0], I[:, 1], I[:, 2]]
    rng = np.random.default_rng(4); big = gaussian_filter(rho, 5., mode='wrap')        # target: a group-scale node inside a rich region
    cand = np.where((d > 14) & (d < 30))[0]; cand = cand[rng.integers(0, len(cand), 4000)]; J = I[cand]; q = big[J[:, 0], J[:, 1], J[:, 2]]; t = X[cand[np.argmin(np.abs(q-np.quantile(q, .30)))]]; print("target", t)
    X = ((X-t+80) % 160-80)*(BOX/160.)
    l = np.log10(np.clip(d, .05, 400)); u = np.clip((l+.5)/2.7, 0, 1)[:, None]
    ramp = np.array([[.05, .07, .30], [.16, .16, .72], [.52, .26, .86], [1., .50, .42], [1., .80, .52], [1., .95, .85]]); xs = np.linspace(0, 1, 6)
    col = np.stack([np.interp(u[:, 0], xs, ramp[:, c]) for c in range(3)], 1).astype(np.float32)
    lum = np.stack([(d**.42)/(1+d/22)**.75, 620*np.clip(d, .08, 200)**(-.40)], 1).astype(np.float32)
    k = np.where(d > 5)[0]; r = np.linalg.norm(X[k], axis=1); pr = np.exp(-r/28e3)+.02; k = rng.choice(k, 42000, replace=False, p=pr/pr.sum()); gal = X[k]+rng.normal(0, 260, (len(k), 3))
    np.savez(fn, X=X, lum=lum, col=col, gal=gal); return X, lum, col, gal
def sprites():
    fn = f"{DATA}/sprites.npy"
    if os.path.exists(fn): return np.load(fn)
    N = np.ascontiguousarray(fbm3(96, 3.4, 8)); out = []; rng = np.random.default_rng(6)
    for k in range(16):
        T = G.maps(seed=20+k, n=768, arms=[2, 2, 4, 2, 3][k % 5], pitch=[16, 11, 20, 24, 14][k % 5], bar=[1, .2, 0, .8, .1][k % 5], flocc=rng.uniform(.2, .9), dustk=rng.uniform(.5, 1.4), tight=rng.uniform(.14, .4))
        if k % 4 == 3: T[..., 1:] *= .03; T[..., 0] *= .55
        inc = [20, 78, 50, 88, 35, 65, 10, 83][k % 8]; a = math.radians(inc); p = np.array([math.sin(a), 0, math.cos(a)])*90
        im, _ = G.render(384, 384, p, look(p, [0, 0, 0], (0, 1, 0)), 384*90/34., T, N, k, [1., .7, .6, 2.2][k % 4], 90); yy, xx = np.mgrid[-1:1:384j, -1:1:384j]; im *= smooth(1, .85, np.hypot(xx, yy))[..., None]; out.append(im)
    out = np.array(out, np.float32); np.save(fn, out); return out
def starshells(d, o, M, W, H, foc, img, tr):
    """Scale-invariant star field: nested shells of stars around the target, so the dive never runs dry."""
    k0 = math.log2(max(d, 1e-9)/6.)
    for m in range(-9, 4):
        k = math.floor(k0)+m; s = 6.*2.**k
        if s > 7: continue
        rng = np.random.default_rng(abs(int(k))*7+1); n = 2600 if m < 3 else 9000
        p = rng.uniform(-1, 1, (n, 3))*s*2.2; p = p[np.linalg.norm(p, axis=1) > s*.18]
        if s > .15: g = p@GR.T; p = (g*np.array([1, 1, min(1, .15/s)]))@GR
        v = (p-o)@M.T; ok = v[:, 2] > 1e-4*s; L = rng.pareto(1.25, len(p)).clip(0, 120)+.15; T = rng.choice([3300, 4300, 5600, 7000, 9500, 16000], len(p), p=[.2, .24, .2, .16, .12, .08]); v, L, T = v[ok], L[ok], T[ok]
        r = np.linalg.norm(v, axis=1); fl = L*(s/r)**2*4.0*(W/1920)**2*smooth(3.2, 1.2, m+math.floor(k0)-k0)*float(smooth(7, 3, s)); sg = (.72+np.clip(np.log10(fl+1e-3)-.9, 0, 2)*.55)*max(.6, W/1920)
        x, y = W/2+foc*v[:, 0]/v[:, 2], H/2-foc*v[:, 1]/v[:, 2]; q = (x > 0) & (x < W) & (y > 0) & (y < H); C = np.array([bb(t) for t in T]) if len(T) else np.zeros((0, 3))
        splat(img, x[q], y[q], np.minimum(fl[q], 900.), C[q].astype(np.float32), sg[q])
if __name__ == "__main__":
    X, lum, col, gal = prep(); SP = sprites(); fn = f"{DATA}/mw.npy"
    if not os.path.exists(fn): np.save(fn, G.maps(1, 4096))
    MW = np.load(fn); N3 = np.ascontiguousarray(fbm3(128, 3.4, 8)); foc = W*FOC; rng = np.random.default_rng(9)
    gk = rng.integers(0, 16, len(gal)); ga = rng.uniform(0, 6.283, len(gal)); gs = rng.lognormal(0, .35, len(gal))*30; gb = rng.lognormal(0, .5, len(gal))
    # hand-placed companions: Andromeda-like spiral and a few passers-by near the flight line
    pp = []
    for ff, sx, sy in ((150, -.32, .12), (176, .38, -.16), (196, -.42, -.18), (216, .36, .20), (238, -.55, .1)):
        o, M, d = cam(ff); z = d*.34; pp.append(o+M[2]*z+M[0]*z*sx/FOC+M[1]*z*sy/FOC)
    gal = np.vstack([gal, pp]); gk = np.r_[gk, [0, 5, 2, 1, 8]]; ga = np.r_[ga, [.5, 2, 1, 2.6, 4]]; gs = np.r_[gs, [60, 45, 30, 26, 24]]; gb = np.r_[gb, [1.2]*5]
    for f in ([float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else frames("cosmos", NF)):
        t0 = __import__('time').time(); o, M, d = cam(f); img = np.zeros((H, W, 3), np.float32); fade = float(smooth(3, 40, d))
        wv = float(smooth(250, 5000, d))
        if wv > 0:
            bufs = tuple(np.zeros((4, (H+192)//2**l+2, (W+192)//2**l+2, 3), np.float32) for l in range(6)); web(X, lum, col, o, M, foc, W, H, BOX, 230e3, bufs, min(22000., .5*d+600))
            for l in range(5, -1, -1):
                b = cv2.GaussianBlur(bufs[l].sum(0), (0, 0), .8); img += cv2.warpAffine(b, np.float32([[2**l, 0, (2**l-1)/2-96], [0, 2**l, (2**l-1)/2-96]]), (W, H), flags=cv2.INTER_LINEAR)
            m = img*WG; img = m/(1+m.max(-1, keepdims=True)/2.6); img *= (1920/W)**0*wv*float(np.interp(math.log10(d), [3.3, 4, 5], [.35, .7, 1]))
        if fade > 0:
            v = (gal-o)@M.T; r = v[:, 2]; ok = np.where((r > 60) & (r < 60e3) & (np.linalg.norm(gal, axis=1) > 420))[0]; ok = ok[np.argsort(-r[ok])]; px, py = W/2+foc*v[ok, 0]/r[ok], H/2-foc*v[ok, 1]/r[ok]; hs = foc*gs[ok]*1.7/r[ok]
            on = (px > -hs) & (px < W+hs) & (py > -hs) & (py < H+hs); small = on & (hs < 2.2)
            c = np.array([[1, .82, .62], [.8, .85, 1.]], np.float32)[(gk[ok][small] % 4 != 3).astype(int)]; splat(img, px[small], py[small], (.55*hs[small]**2*gb[ok][small]*fade).astype(float), c, np.full(small.sum(), .75))
            for i in np.where(on & ~small)[0]:
                g = ok[i]; board(img, SP[gk[g]], px[i], py[i], hs[i], math.cos(ga[g]), math.sin(ga[g]), .55*gb[g]*fade*float(smooth(60, 160, r[g])))
        gd = GR@o+SUNG; img *= float(smooth(20, 300, d))    # neighbours fade as the Milky Way takes over
        if d < 9e4:
            S = 1 if W < 1000 or d < .5 else 2; acc = 0; v = M@(GR.T@(-SUNG)-o); vis = float(smooth(9e4, 2.5e4, d))
            hw = foc*19/max(v[2], 1); near = hw > min(W, H)/3 or v[2] < 60
            if near:
                if d < .25: q = np.zeros_like(img)
                else: k = .6 if W > 1000 else 1; q, _ = G.render(int(W*k), int(H*k), gd, M@GR.T, foc*k, MW, N3, f*3.3, 1., 120); q = cv2.resize(q, (W, H), interpolation=cv2.INTER_CUBIC).clip(0)*float(smooth(.25, 1.6, d))
                img = img+q*float(np.interp(math.log10(d), [-1.5, .7, 1.6], [.42, .8, 1]))
            elif v[2] > 0:
                cx, cy = foc*v[0]/v[2], foc*v[1]/v[2]; b = max(8, int(hw*1.05)); ss = 4 if b < 24 else 2 if b < 230 else 1
                q, _ = G.render(2*b*ss, 2*b*ss, gd, M@GR.T, foc*ss, MW, N3, f*3.3, 1., 110, -cx*ss, -cy*ss); q = cv2.resize(q, (2*b, 2*b), interpolation=cv2.INTER_AREA); q = np.asarray(q)
                x0, y0 = W//2-b+int(0), H//2-b
                # q is centred on (cx,cy) offset rays, so place it at the projected centre
                X0, Y0 = int(round(W/2+cx-b)), int(round(H/2-cy-b)); a0, b0 = max(0, -X0), max(0, -Y0); a1, b1 = min(2*b, W-X0), min(2*b, H-Y0)
                if a1 > a0 and b1 > b0: img[Y0+b0:Y0+b1, X0+a0:X0+a1] += q[b0:b1, a0:a1]*vis
        if d < 2.2: img += draw_stars(W, H, foc, M@W2EQ.T, .10+.10*float(smooth(1e-5, .3, d)), .6)*float(smooth(2.2, .5, d))
        if d < 40: starshells(d, o, M, W, H, foc, img, None)
        # the Sun
        if d < .02:
            v = -o@M.T; x, y = W/2+foc*v[0]/v[2], H/2-foc*v[1]/v[2]; fl = 260*(1e-3/d)**1.05*(W/1920)**2; c = np.array([[1., .90, .72]]*5, np.float32); g = 1+min(2.2, max(0, math.log10(1e-3/d)))*1.6
            splat(img, np.full(5, x), np.full(5, y), fl*np.array([.42, .28, .17, .09, .04]), c, np.array([1.2, 3.2, 9, 30, 110])*g*W/1920)
        save("cosmos", int(f), img); print(f, f"d={d:.3g} kpc {__import__('time').time()-t0:.1f}s", flush=True)
