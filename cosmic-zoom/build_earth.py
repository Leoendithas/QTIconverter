"""Merge the raw clipmap levels into colour-matched, hole-free uint16 linear-RGB (+water mask) pyramids."""
import numpy as np, cv2
from scipy import ndimage as nd
from common import DATA, NPM, tex, smooth
HALF = [1024000, 256000, 64000, 16000, 4000, 1000, 256]; N = 4096
def up(a, half, h2):                       # crop the centre h2 of level `half`, resize to N
    k = h2/half; c = N/2; M = np.array([[k, 0, c-c*k-.5+k/2], [0, k, c-c*k-.5+k/2]], np.float32)
    return cv2.warpAffine(a, M, (N, N), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
OCEAN = np.array([.006, .019, .042], np.float32); DEEP = np.array([.009, .033, .052], np.float32)      # sea, glacial lakes
def feather(valid, px):
    v = np.pad(valid, 1, constant_values=False); return np.clip(cv2.distanceTransform(v.astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]/px, 0, 1)
rgb = np.lib.format.open_memmap(f"{DATA}/clip_rgb.npy", 'w+', np.uint16, (7, N, N, 4)); hgt = np.lib.format.open_memmap(f"{DATA}/clip_h.npy", 'w+', np.float32, (7, N, N))
prev = None
for i, h in enumerate(HALF):
    if h >= 16000:
        a = np.load(f"{DATA}/s2_{h}.npy").transpose(1, 2, 0)/1e4; dem = np.load(f"{DATA}/dem_{h}.npy"); bad = ~np.isfinite(a).all(-1)
        dem = cv2.resize(np.nan_to_num(dem, nan=0.), (N, N), interpolation=cv2.INTER_LINEAR)
        z = np.nan_to_num(a.mean(-1)); near = cv2.blur(z, (25, 25))/np.maximum(cv2.blur((~bad).astype(np.float32), (25, 25)), .02)
        snow = bad & (dem > 700) & (near > .14); a[snow] = .55; dark = bad & (dem > 5) & ~snow; a[dark] = [.018, .028, .018]; bad &= ~dark; bad &= ~snow; a = np.nan_to_num(a)*1.55
        lum = a.mean(-1, keepdims=True); a = np.clip(lum+(a-lum)*1.12, 0, .85)
        wat = (dem < 1) if h > 64000 else np.zeros((N, N), bool)
        ws = max(5, int(260/(2*h/N))|1); gx = cv2.blur(dem, (ws, ws)); flat = np.sqrt(np.maximum(cv2.blur((dem-gx)**2, (ws, ws)), 0)) < 1.2; flat = cv2.dilate(flat.astype(np.uint8), np.ones((ws, ws), np.uint8)) > 0; flat &= np.abs(dem-cv2.erode(dem, np.ones((ws, ws), np.uint8))) < 3
        blue = (a[..., 2] > a[..., 0]*1.25) & (a.mean(-1) < .11)
        if h <= 64000: wat = flat & blue
        else: wat |= flat & blue & (dem > 1)
        # lakes: the DEM is hydro-flattened, so water is *exactly* level; the imagery itself has gaps there
        m5 = cv2.blur(dem, (5, 5)); lake = (np.sqrt(np.maximum(cv2.blur((dem-m5)**2, (5, 5)), 0)) < .03) & (dem > 1.5) & (dem < 900)
        lb, n = nd.label(lake); sz = np.bincount(lb.ravel()); lake = (sz[lb] > max(40, 3e5/(2*h/N)**2)) & lake; lake = cv2.dilate(lake.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; lake &= np.abs(dem-cv2.erode(dem, np.ones((5, 5), np.uint8))) < 1.5
        lakes = cv2.GaussianBlur(lake.astype(np.float32), (0, 0), 1.2)
        wat = cv2.GaussianBlur(nd.binary_opening(wat, iterations=1).astype(np.float32), (0, 0), 1.2)
        a = a*(1-bad[..., None])+OCEAN*bad[..., None]
        w = np.maximum(wat, bad); sea = (cv2.GaussianBlur((dem < 1).astype(np.float32), (0, 0), 3) if h > 64000 else 0*wat)*wat
        coast = np.clip(cv2.distanceTransform((w > .5).astype(np.uint8), cv2.DIST_L2, 5)*2*h/N/9000, 0, 1) if h > 64000 else 0*w
        a = a*(1-(sea*coast)[..., None])+OCEAN*(sea*coast)[..., None]
        a = a*(1-lakes[..., None])+DEEP*lakes[..., None]; wat = np.maximum(np.maximum(wat, bad), lakes) if h > 64000 else np.maximum(lakes, bad)
        H = dem
    else:
        a = np.load(f"{DATA}/linz_{h}.npy").transpose(1, 2, 0)/255; ok = np.isfinite(a).all(-1) & (np.nan_to_num(a).sum(-1) > .02)
        a = np.clip(np.nan_to_num(a), 0, 1)**2.2
        base = up(prev[0], HALF[i-1], h)
        if h == 4000: gain = np.median(cv2.blur(base, (31, 31))[ok], 0)/np.median(cv2.blur(a, (31, 31))[ok], 0); gain = gain*.5+.5*gain.mean(); print("gain", gain)
        s = np.load(f"{DATA}/dsm_{h}.npy"); hb = up(prev[1], HALF[i-1], h); s = cv2.resize(s, (N, N), interpolation=cv2.INTER_LINEAR)
        g = feather(np.isfinite(s), 60)
        H = np.nan_to_num(s)*g+hb*(1-g)
        lake = (H < 311.5) & (cv2.blur((H-cv2.blur(H, (9, 9)))**2, (9, 9)) < .05)
        wat = cv2.GaussianBlur(lake.astype(np.float32), (0, 0), 1.5); e = nd.binary_erosion(ok, iterations=3, border_value=1)
        # over water the photo survey ends mid-lake: melt it into the deep-water colour over ~600 m
        f = feather(e, 60 if h == 4000 else 40*4000//h); fw = feather(e, 300*4000//h); f = f*(1-wat)+fw*fw*(3-2*fw)*wat; f = f[..., None]
        a = a*gain*f+base*(1-f)
    prev = (a.astype(np.float32), H.astype(np.float32), wat)
    hgt[i] = H; rgb[i, ..., :3] = np.clip(a, 0, 1)*65535; rgb[i, ..., 3] = np.clip(wat, 0, 1)*65535; print(h, a.mean((0, 1)), H.max(), wat.mean(), flush=True)
# region texture (lat/lon) for Australasia
au = np.load(f"{DATA}/aus.npy").transpose(1, 2, 0)/1e4*1.55; m = (au.sum(-1) > 0).astype(np.float32)
lum = au.mean(-1, keepdims=True); au = np.clip(lum+(au-lum)*1.12, 0, .85)
g = tex(f"{NPM}/astraeus/package/src/assets/textures/earth-bmng-july-4k.jpg"); G = cv2.resize(g, (8192, 4096), interpolation=cv2.INTER_CUBIC)
def water(c): return smooth(1.15, 1.8, c[..., 2]/(c[..., 0]+.004))*smooth(.16, .07, c.mean(-1))
gw = water(G); G = G*(1-gw[..., None]*.75)+OCEAN*gw[..., None]*.75
aw = water(au); mm = m*(1-aw*.9)
np.save(f"{DATA}/glob.npy", np.dstack([G, gw]).astype(np.float32)); np.save(f"{DATA}/ausr.npy", np.dstack([au, mm]).astype(np.float32))
c = cv2.imread(f"{NPM}/three-globe/package/example/clouds/clouds.png", cv2.IMREAD_UNCHANGED); c = c[..., 3] if c.ndim == 3 and c.shape[2] == 4 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
print("cloud", c.shape, c.mean()); np.save(f"{DATA}/cloud.npy", cv2.GaussianBlur((c/255.).astype(np.float32), (0, 0), 2.2))
night = tex(f"{NPM}/three-globe/package/example/img/earth-night.jpg"); n = np.clip(night[..., 0]*1.0-.45*night[..., 2], 0, 1); np.save(f"{DATA}/night.npy", n.astype(np.float32)); print(n.max(), n.mean())
