"""Shared helpers: paths, HDR frame IO, camera maths, tileable noise."""
import os, sys, math
import numpy as np, cv2
ROOT = os.environ.get("CZ_WORK", "/tmp/claude-0/s/128598304116/scratchpad")
DATA, FR, NPM = f"{ROOT}/data", f"{ROOT}/fr", f"{ROOT}/npm"
FPS = 24
SCALE = float(os.environ.get("CZ_SCALE", "1"))
W, H = int(1920 * SCALE), int(1080 * SCALE)

def save(scene, i, img):
    """Write a linear-light HDR RGB frame as a half-float array."""
    d = f"{FR}/{scene}" + ("" if SCALE == 1 else "_p"); os.makedirs(d, exist_ok=True)
    img = np.nan_to_num(np.clip(img, 0, 6e4)).astype(np.float32)
    tmp = f"{d}/t{os.getpid()}_{i:04d}.npy"; np.save(tmp, img.astype(np.float16)); os.replace(tmp, f"{d}/{i:04d}.npy")
def load(path):
    """Read a linear HDR frame (.npy from the ray-marchers, .exr from Blender)."""
    if path.endswith("npy"): return np.load(path).astype(np.float32)
    import OpenEXR
    c = OpenEXR.File(path).channels(); return (c["RGB"] if "RGB" in c else c["RGBA"]).pixels[..., :3].astype(np.float32)

def frames(scene, n):
    """Frame list from argv `start stop step`, skipping frames already rendered."""
    a = [int(x) for x in sys.argv[1:4]] + [0, n, 1][len(sys.argv[1:4]):]
    d = f"{FR}/{scene}" + ("" if SCALE == 1 else "_p")
    for i in range(a[0], min(a[1], n), a[2]):
        if SCALE != 1 or not os.path.exists(f"{d}/{i:04d}.npy"): yield i

def tex(path, srgb=True):
    im = cv2.imread(path, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    return np.where(im < .04045, im / 12.92, ((im + .055) / 1.055) ** 2.4).astype(np.float32) if srgb else im

def norm(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def look(pos, target, up=(0, 0, 1), roll=0.):
    """Rows: right, up, forward."""
    f = norm(np.asarray(target, float) - pos); r = norm(np.cross(f, up)); u = np.cross(r, f)
    c, s = math.cos(roll), math.sin(roll)
    return np.array([c * r + s * u, -s * r + c * u, f])
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def fbm2(n, beta=3., seed=0):
    """Periodic 2-D gaussian random field with power k^-beta, unit variance."""
    rng = np.random.default_rng(seed); f = np.fft.rfft2(rng.standard_normal((n, n)).astype(np.float32))
    ky = np.fft.fftfreq(n)[:, None] * n; kx = np.fft.rfftfreq(n)[None] * n
    k = np.hypot(kx, ky); k[0, 0] = 1; f *= k ** (-beta / 2); f[0, 0] = 0
    a = np.fft.irfft2(f, (n, n)); return (a / a.std()).astype(np.float32)
def fbm3(n, beta=3.7, seed=0):
    rng = np.random.default_rng(seed); f = np.fft.rfftn(rng.standard_normal((n,) * 3).astype(np.float32))
    k1 = np.fft.fftfreq(n) * n; kz = np.fft.rfftfreq(n) * n
    k = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None] ** 2); k[0, 0, 0] = 1
    f *= k ** (-beta / 2); f[0, 0, 0] = 0
    a = np.fft.irfftn(f, (n,) * 3); return (a / a.std()).astype(np.float32)
