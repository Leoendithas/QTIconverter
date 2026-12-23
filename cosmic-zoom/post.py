"""Film response shared by previews and the final encode: bloom, ACES tone curve, vignette, grain."""
from common import *
A1 = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]], np.float32)
A2 = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], np.float32)
def bloom(x, k=.10):
    h, w = x.shape[:2]; s = np.zeros_like(x); lo = cv2.resize(np.minimum(x, 60), (w//2, h//2), interpolation=cv2.INTER_AREA)
    for i, g in enumerate((.42, .28, .18, .12)):
        b = cv2.GaussianBlur(lo, (0, 0), 2.2*w/1920+.4); s += g*cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
        lo = cv2.resize(b, (max(8, lo.shape[1]//2), max(8, lo.shape[0]//2)), interpolation=cv2.INTER_AREA)
        if i > 0: lo = cv2.GaussianBlur(lo, (0, 0), 2.5*w/1920+.4)
    return x*(1-k)+s*k*1.15
def tone(x, exposure=1., k=.10):
    x = bloom(x.astype(np.float32), k)*exposure*.72; v = x@A1.T; v = (v*(v+.0245786)-.000090537)/(v*(.983729*v+.4329510)+.238081)
    v = np.clip(v@A2.T, 0, 1); return np.where(v < .0031308, v*12.92, 1.055*v**(1/2.4)-.055)
_V = {}
def finish(x, exposure=1., seed=0, k=.10, grain=.010):
    h, w = x.shape[:2]
    if (h, w) not in _V:
        yy, xx = np.mgrid[0:h, 0:w]; _V[h, w] = (1-.28*(((xx-w/2)/(w/2))**2*.6+((yy-h/2)/(h/2))**2*.4)**1.3)[..., None].astype(np.float32)
    v = tone(x*_V[h, w], exposure, k); n = np.random.default_rng(seed).standard_normal((h, w, 1)).astype(np.float32)
    return np.clip(v+n*grain*(.35+.65*np.sqrt(np.clip(v, 0, 1))*(1-v*.6)), 0, 1)
def sheet(scene, idx, out, cols=3, w=640, **kw):
    ims = []
    for i in idx:
        for d in (scene+"_p", scene):
            p = next((q for e in ("npy", "exr") if os.path.exists(q := f"{FR}/{d}/{i:04d}.{e}")), None)
            if p: break
        x = load(p); y = (finish(x, **kw)*255).astype(np.uint8)[..., ::-1].copy()
        y = cv2.resize(y, (w, w*9//16), interpolation=cv2.INTER_AREA); cv2.putText(y, str(i), (8, 20), 0, .5, (90, 220, 255), 1); ims.append(y)
    while len(ims) % cols: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(out, np.vstack([np.hstack(ims[i:i+cols]) for i in range(0, len(ims), cols)]))
if __name__ == "__main__": sheet(sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3], *[int(x) for x in sys.argv[4:]])
