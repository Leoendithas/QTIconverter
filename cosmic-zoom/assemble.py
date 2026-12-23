"""Grade, cross-dissolve, title and encode. `assemble.py still 100,200` writes a contact sheet; `assemble.py video [clean]` encodes."""
from common import *
from timeline import *
from post import finish
from PIL import Image, ImageDraw, ImageFont
import subprocess
from concurrent.futures import ProcessPoolExecutor
F = lambda w, s: ImageFont.truetype(f"{NPM}/font/package/files/inter-latin-{w}-normal.woff", s)
EXPO = dict(cosmos=1.15, planets=1.25, earth=1.25, leaf=1.30, cell=2.0, dna=1.9, quantum=1.2)
def shot(n, f, zoom=1.):
    p = next((q for e in ("npy", "exr") if os.path.exists(q := f"{FR}/{n}/{f:04d}.{e}")), None)
    if p is None: raise FileNotFoundError(f"{n} {f}")
    x = load(p)
    if x.shape[0] != 1080: x = np.expm1(cv2.resize(np.log1p(x), (1920, 1080), interpolation=cv2.INTER_LANCZOS4)).clip(0); x = np.maximum(x+.35*(x-cv2.GaussianBlur(x, (0, 0), 1.4)), 0)
    e = EXPO[n]
    if n == "earth": e *= 1+.25*float(smooth(330, 431, f))
    x = x*e
    if n == 'earth':                       # gentle contrast + saturation through the haze
        k = float(smooth(100, 160, f)*smooth(330, 280, f)); l = x@np.float32([.2126, .7152, .0722]); x = np.maximum(l[..., None]+(x-l[..., None])*(1.10+.18*k), 0)*(np.maximum(l, 1e-5)/.16)[..., None]**(.10+.22*k)
    dx = dy = 0.
    if n == "cosmos" and f > 496:          # pan off the Sun so it never sits on top of Saturn in the dissolve
        q = float(smooth(496, 548, f)); zoom = 1+.42*q; dx, dy = -395*q, -190*q
    if zoom != 1: x = cv2.warpAffine(x, np.float32([[zoom, 0, 960*(1-zoom)+dx], [0, zoom, 540*(1-zoom)+dy]]), (1920, 1080), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return x
def hdr(t):
    act = [(k, t-START[k]) for k in range(7) if 0 <= t-START[k] < SHOTS[k][2]]
    if len(act) == 1: x = shot(SHOTS[act[0][0]][0], act[0][1])
    else:
        (a, fa), (b, fb) = act; w = (fb+1)/(XF[a]+1); s = w*w*(3-2*w); x = shot(SHOTS[a][0], fa, 1+.45*w*w)*(1-s)+shot(SHOTS[b][0], fb, 1+.10*(1-w)**2)*s
    x *= float(smooth(-1, 30, t))
    if t > TOTAL-26: k = float(smooth(TOTAL-26, TOTAL-1, t)); x = x*(1-k)**2
    return x
def titles(im, t):
    """Quiet lower-left caption + live powers-of-ten readout."""
    o = Image.new("L", (1920, 1080), 0); d = ImageDraw.Draw(o)
    for n, a, b, ti, su in LABELS:
        q = t-T0[n]; al = float(smooth(a, a+12, q)*smooth(b, b-12, q))
        if al > 0: d.text((96, 928), ti, font=F(300, 50), fill=int(238*al)); d.text((98, 992), su, font=F(300, 25), fill=int(178*al))
    al = float(smooth(10, 30, t)*smooth(TOTAL-8, TOTAL-34, t))
    if al > 0:
        e = SC[t]; k = math.floor(e+.5); y = 946; f1, f2 = F(300, 46), F(300, 27); s = str(k).replace("-", "\u2212"); w2 = d.textlength(s, font=f2); wm = d.textlength(" m", font=f1); w1 = d.textlength("10", font=f1); x = 1824-wm-w2-w1
        d.text((x, y), "10", font=f1, fill=int(225*al)); d.text((x+w1+2, y-4), s, font=f2, fill=int(225*al)); d.text((x+w1+w2+2, y), " m", font=f1, fill=int(225*al))
        lo, hi = SC[-1], SC[0]; X0, X1 = 1464, 1824; d.line((X0, 1016, X1, 1016), fill=int(70*al), width=2); c = X0+(X1-X0)*(hi-e)/(hi-lo); d.line((X0, 1016, c, 1016), fill=int(200*al), width=2); d.ellipse((c-4, 1012, c+4, 1020), fill=int(235*al))
    m = np.asarray(o, np.float32)[..., None]/255
    if m.max() == 0: return im
    sh = cv2.GaussianBlur(m, (0, 0), 7)[..., None]*1.3; return im*(1-np.clip(sh, 0, .55))*(1-m)+m*np.float32([1, .985, .96])
CR = [("", "Created with Blender Cycles and custom HDR ray-marching in Python"), ("Imagery", "Toitū Te Whenua LINZ, CC BY 4.0  ·  ESA WorldCover / Copernicus Sentinel-2 2021  ·  Copernicus GLO-30 DEM  ·  NASA Blue Marble, LROC"),
      ("Sky and planets", "Milky Way panorama by Kevinmloch from ESA/Gaia/DPAC, CC BY-SA 4.0  ·  Solar System Scope, CC BY 4.0  ·  d3-celestial star data"), ("Artistic licence", "Distances between planets and the emptiness inside the atom are compressed. Colours below the size of light waves are symbolic.")]
def card(k):
    o = Image.new("L", (1920, 1080), 0); d = ImageDraw.Draw(o); y = 372
    for h, s in CR:
        if h: d.text((960, y), h, font=F(500, 22), fill=150, anchor="mm"); y += 36
        d.text((960, y), s, font=F(300, 25 if h else 32), fill=225, anchor="mm"); y += 74
    return np.asarray(o, np.float32)[..., None]/255*float(smooth(0, 14, k)*smooth(CARD, CARD-14, k))*np.float32([1, .985, .96])
def frame(t, clean=False):
    cv2.setNumThreads(1)
    if t >= TOTAL: v = card(t-TOTAL)
    else: v = finish(hdr(t), 1., t); v = v if clean else titles(v, t)
    return (np.clip(v, 0, 1)*255+np.random.default_rng(t).random(v.shape[:2]+(1,))).clip(0, 255).astype(np.uint8)
def _j(a): return frame(*a).tobytes()
if __name__ == "__main__":
    if sys.argv[1] == "still":
        T = [int(x) for x in sys.argv[2].split(',')]; ims = []
        for t in T:
            try: im = frame(t)
            except FileNotFoundError as e: print(e); im = np.zeros((1080, 1920, 3), np.uint8)
            ims.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)[..., ::-1])
        if len(ims) % 2: ims.append(ims[0]*0)
        cv2.imwrite(sys.argv[3], np.vstack([np.hstack(ims[i:i+2]) for i in range(0, len(ims), 2)]))
    else:
        clean = "clean" in sys.argv; out = f"{ROOT}/v_{'clean' if clean else 'titled'}.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "24", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-maxrate", "16M", "-bufsize", "28M", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        with ProcessPoolExecutor(4) as ex:
            for b in ex.map(_j, [(t, clean) for t in range(TOTAL+CARD)], chunksize=4): p.stdin.write(b)
        p.stdin.close(); p.wait(); print(out, (TOTAL+CARD)/24)
