"""Real sky: 40k catalogue stars (d3-celestial, mag<8) over the Gaia EDR3 Milky Way panorama."""
import json
from common import *
from numba import njit, prange
_mw = tex(f"{NPM}/astraeus-data/package/src/textures/milky-way.jpg")
_mw = cv2.resize(_mw, (1920, 960), interpolation=cv2.INTER_AREA)*np.float32([1.08, .88, .98])
def _load():
    c = f"{DATA}/stars.npy"
    if os.path.exists(c): return np.load(c)
    L = []
    for s in json.load(open(f"{NPM}/d3-celestial/package/data/stars.8.json"))["features"]:
        ra, de = np.radians(s["geometry"]["coordinates"]); m = s["properties"]["mag"]
        try: bv = float(s["properties"]["bv"])
        except ValueError: bv = .6
        L.append((np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de), 10**(-.4*m)*22, *bvrgb(bv)))
    a = np.array(L, np.float32); np.save(c, a); return a
def bvrgb(bv):
    T = 4600*(1/(.92*np.clip(bv, -.35, 2)+1.7)+1/(.92*np.clip(bv, -.35, 2)+.62)); return bb(T)
def bb(T):
    l = np.array([610., 545., 465.])*1e-9; b = 1/(l**5*(np.exp(.014388/(l*T))-1)); b6 = 1/(l**5*(np.exp(.014388/(l*6200))-1)); c = b/b6; return c/c.max()
STARS = _load()
EQ2GAL = np.array([[-.0548756, -.8734371, -.4838350], [.4941094, -.4448296, .7469822], [-.8676661, -.1980764, .4559838]])
@njit(parallel=True, fastmath=True, cache=True)
def _pano(W, H, foc, A, T):
    o = np.empty((H, W, 3), np.float32); h, w = T.shape[:2]
    for j in prange(H):
        for i in range(W):
            x, y = (i+.5-W/2)/foc, (H/2-j-.5)/foc; il = 1/math.sqrt(1+x*x+y*y)
            a = (A[0, 0]*x+A[0, 1]*y+A[0, 2])*il; b = (A[1, 0]*x+A[1, 1]*y+A[1, 2])*il; c = (A[2, 0]*x+A[2, 1]*y+A[2, 2])*il
            u = (.5-math.atan2(b, a)/(2*math.pi))*w-.5; v = (.5-math.asin(max(-1., min(1., c)))/math.pi)*h-.5
            v = min(max(v, 0.), h-1.001); u %= w; i0, j0 = int(v), int(u) % w; f, g = v-i0, u-int(u); j1 = (j0+1) % w
            for k in range(3): o[j, i, k] = (T[i0, j0, k]*(1-g)+T[i0, j1, k]*g)*(1-f)+(T[i0+1, j0, k]*(1-g)+T[i0+1, j1, k]*g)*f
    return o
@njit(fastmath=True, cache=True)
def splat(img, px, py, fl, col, sig):
    """Energy-conserving gaussian star splats."""
    H, W = img.shape[:2]
    for n in range(len(px)):
        s = sig[n]; r = int(3*s)+1; x, y = px[n], py[n]; i0, j0 = int(x), int(y)
        if i0 < -r or j0 < -r or i0 >= W+r or j0 >= H+r: continue
        k = fl[n]/(2*math.pi*s*s)
        for j in range(max(0, j0-r), min(H, j0+r+1)):
            for i in range(max(0, i0-r), min(W, i0+r+1)):
                g = k*math.exp(-((i+.5-x)**2+(j+.5-y)**2)/(2*s*s))
                img[j, i, 0] += g*col[n, 0]; img[j, i, 1] += g*col[n, 1]; img[j, i, 2] += g*col[n, 2]
def draw_stars(W, H, foc, Mg, pano=.10, gain=1.):
    """Mg rows: camera right/up/forward in equatorial (geocentric) coordinates."""
    img = _pano(W, H, foc, EQ2GAL@Mg.T, _mw)*pano
    d = STARS[:, :3]@Mg.T; ok = d[:, 2] > .05; d = d[ok]; s = STARS[ok]; k = W/1920
    splat(img, W/2+foc*d[:, 0]/d[:, 2], H/2-foc*d[:, 1]/d[:, 2], (s[:, 3]*gain*k*k*18).astype(np.float64), s[:, 4:7], np.full(len(d), .85*max(k, .6)))
    return img
