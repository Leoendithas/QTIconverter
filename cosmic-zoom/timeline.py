"""Edit decision list shared by the picture and the score, plus the true physical scale at every frame."""
import numpy as np, math
XF = [16, 16, 14, 12, 12, 12]
SHOTS = [("cosmos", 0, 552), ("planets", 0, 184), ("earth", 0, 432), ("leaf", 0, 168), ("cell", 0, 144), ("dna", 0, 156), ("quantum", 0, 312)]
START = [0]
for (n, a, b), x in zip(SHOTS[:-1], XF): START.append(START[-1]+b-a-x)
TOTAL = START[-1]+312; CARD = 84
T0 = {s[0]: t for s, t in zip(SHOTS, START)}
L = math.log
def metres(name, f):
    """Camera-to-subject distance in metres."""
    u = lambda n: f/(n-1)
    if name == "cosmos":
        from scipy.interpolate import PchipInterpolator as PI
        return math.exp(float(PI([0, .16, .34, .47, .60, .74, .88, 1.], np.log([150e3, 34e3, 2.6e3, 210., 34., 1.3, 4e-3, 1.2e-5]))(u(552))))*3.086e19
    if name == "planets": return math.exp(L(3.7e14)+(L(3.6e8)-L(3.7e14))*min(1, f/184))
    if name == "earth": s = u(432); return math.exp(L(3.4e8)+(L(38.)-L(3.4e8))*(s+.05*(s*s-s)))
    if name == "leaf": return .01*math.exp(np.interp(u(168), [0, .30, .52, .80, 1.], [L(250), L(24), L(4.2), L(.055), L(.0042)]))
    if name == "cell": return 1e-6*math.exp(np.interp(u(144), [0, .14, .45, .72, 1], [L(44), L(35), L(13), L(2.6), L(.07)]))
    if name == "dna": return 1e-9*math.exp(np.interp(u(156), [0, .22, .55, .82, 1], [L(44), L(22), L(6.2), L(1.25), L(.285)]))
    return math.exp(np.interp(u(312), [0, .14, .40, .52, .62, .74, .84, 1.], np.log([1.6e-10, 7e-11, 2.2e-14, 8e-15, 3.4e-15, 2e-15, 1.6e-15, 9e-17])))
_m = {n: np.array([metres(n, f) for f in range(b)]) for n, a, b in SHOTS}
SC = np.empty(TOTAL)
for (n, a, b), t in zip(SHOTS, START): SC[t:t+b-a] = np.log10(_m[n][a:b])
from scipy.ndimage import gaussian_filter1d
SC = gaussian_filter1d(np.minimum.accumulate(SC), 5, mode='nearest')
# (shot, first frame, last frame, title, subtitle)
LABELS = [("cosmos", 14, 128, "The Cosmic Web", "N-body simulation of dark matter, 16.8 million particles"), ("cosmos", 150, 236, "A Field of Galaxies", "each one holding billions of stars"),
  ("cosmos", 262, 372, "The Milky Way", "100,000 light-years across"), ("cosmos", 412, 500, "The Solar Neighbourhood", "the real sky, mapped by ESA’s Gaia"), ("cosmos", 512, 545, "The Sun", ""),
  ("planets", 22, 98, "Saturn", "rings of ice, tens of metres thick"), ("planets", 108, 160, "Jupiter", ""), ("earth", 16, 52, "The Moon", ""), ("earth", 62, 116, "Earth", ""), ("earth", 128, 196, "New Zealand", "Sentinel-2 satellite imagery"),
  ("earth", 206, 312, "Queenstown, Lake Wakatipu", "aerial photography and LiDAR terrain"), ("earth", 322, 418, "Queenstown Gardens", ""), ("leaf", 24, 78, "A Leaf", ""), ("leaf", 96, 158, "Stoma", "the pore through which a leaf breathes"),
  ("cell", 10, 66, "Inside a Plant Cell", "chloroplasts, mitochondria, nucleus"), ("cell", 80, 136, "Nuclear Pore", "gateway to the genome"), ("dna", 14, 104, "DNA", "2 nanometres wide, true atomic positions"), ("dna", 116, 150, "Carbon Atom", ""),
  ("quantum", 14, 82, "Electron Cloud", "a probability, not a surface"), ("quantum", 112, 176, "The Nucleus", "6 protons, 6 neutrons"), ("quantum", 190, 236, "Inside a Proton", "gluon fields in a restless vacuum"), ("quantum", 244, 296, "Quarks", "no known smaller structure")]
