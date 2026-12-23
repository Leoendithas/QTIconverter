"""Through the outer Solar System: Sun ahead, Saturn's rings, Jupiter, then on to the blue dot.
Bodies are physically shaped and lit; the distances between them are compressed. Unit: 1000 km."""
from common import *
from numba import njit, prange
from sky import draw_stars, splat
NF = 216
RS, RJ = 60.27, 71.49
def ringtex(n=4096):
    r = np.linspace(66., 142., n); rng = np.random.default_rng(3)
    b = lambda a, c, s=.25: smooth(a-s, a+s, r)*smooth(c+s, c-s, r)
    def noise(k, seed):
        x = np.random.default_rng(seed).standard_normal(n); f = np.fft.rfft(x); q = np.arange(len(f))+1.; f *= q**-.55*(q < k); y = np.fft.irfft(f, n); return y/y.std()
    n1, n2 = noise(900, 1), noise(250, 2)
    tau = .06*b(67, 74.5)+(.13+.05*n2)*b(74.6, 92, .4)+np.clip(1.5+.55*n1, .5, 4)*b(92, 117.5)+(.10+.03*n1)*b(117.6, 122.1)+np.clip(.55+.07*n1, .3, 1)*b(122.1, 136.7)
    tau *= 1-.97*b(133.4, 133.8, .06)-.6*b(136.4, 136.5, .03); tau[(r > 139.9) & (r < 140.3)] = .05
    alb = np.stack([.74+.05*n1, .63+.05*n1, .48+.045*n1], 1)*np.where(r < 92, .55, 1)[:, None]*np.where(r > 122, .86, 1)[:, None]
    return np.concatenate([np.clip(tau, 0, 5)[:, None], np.clip(alb, 0, 1)], 1).astype(np.float32)
@njit(fastmath=True, inline='always', cache=True)
def hit(o, d, c, r, ob, ax):
    # oblate spheroid: squash along ax
    s = 1/(1-ob)-1; p0, p1, p2 = o[0]-c[0], o[1]-c[1], o[2]-c[2]; a = (p0*ax[0]+p1*ax[1]+p2*ax[2])*s; b = (d[0]*ax[0]+d[1]*ax[1]+d[2]*ax[2])*s
    p0 += a*ax[0]; p1 += a*ax[1]; p2 += a*ax[2]; d0, d1, d2 = d[0]+b*ax[0], d[1]+b*ax[1], d[2]+b*ax[2]
    A = d0*d0+d1*d1+d2*d2; B = p0*d0+p1*d1+p2*d2; q0, q1, q2 = p0-B/A*d0, p1-B/A*d1, p2-B/A*d2; D = r*r-(q0*q0+q1*q1+q2*q2)
    if D < 0: return -1., 0., 0., 0., math.sqrt(q0*q0+q1*q1+q2*q2)/r
    t = -B/A-math.sqrt(D/A); return t, (p0+t*d0)/r, (p1+t*d1)/r, (p2+t*d2)/r, 0.
@njit(fastmath=True, inline='always', cache=True)
def smo(a, b, x):
    t = min(1., max(0., (x-a)/(b-a))); return t*t*(3-2*t)
@njit(fastmath=True, inline='always', cache=True)
def ring(RT, r, fp):
    x = (r-66)/76*4095
    if x < 0 or x > 4094: return 0., 0., 0., 0.
    n = min(20, int(fp/76*4095)+1); a = b = c = e = 0.
    for k in range(n):
        q = min(4095, max(0, int(x+(k-(n-1)/2)*fp/76*4095/n))); a += RT[q, 0]; b += RT[q, 1]; c += RT[q, 2]; e += RT[q, 3]
    return a/n, b/n, c/n, e/n
@njit(parallel=True, fastmath=True, cache=True)
def render(W, H, o, M, foc, SP, TX, AX, sunp, RT, jx, jy, spin):
    img = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32)
    for j in prange(H):
        d = np.empty(3); p = np.empty(3); l = np.empty(3)
        for i in range(W):
            x, y = (i+.5+jx-W/2)/foc, (H/2-j-.5-jy)/foc; il = 1/math.sqrt(1+x*x+y*y)
            for c in range(3): d[c] = (M[0, c]*x+M[1, c]*y+M[2, c])*il
            best = 1e30; bk = -1; bn = (0., 0., 0.)
            for k in range(2):
                t, a, b, c, m = hit(o, d, SP[k, :3], SP[k, 3], SP[k, 4], AX[k])
                if 0 < t < best: best = t; bk = k; bn = (a, b, c)
            if bk >= 0:
                k = bk; ax = AX[k]; n0, n1, n2 = bn; z = n0*ax[0]+n1*ax[1]+n2*ax[2]
                for c in range(3): p[c] = o[c]+d[c]*best; l[c] = sunp[c]-p[c]
                q = 1/math.sqrt(l[0]**2+l[1]**2+l[2]**2); l *= q
                e1 = np.array([ax[1], -ax[0], 0.]); q = 1/math.hypot(ax[0], ax[1]); e1 *= q; e2 = np.array([ax[1]*e1[2]-ax[2]*e1[1], ax[2]*e1[0]-ax[0]*e1[2], ax[0]*e1[1]-ax[1]*e1[0]])
                lon = math.atan2(n0*e2[0]+n1*e2[1]+n2*e2[2], n0*e1[0]+n1*e1[1])/(2*math.pi)+spin*(1 if k else 1.2); lat = math.asin(max(-1., min(1., z)))/math.pi
                T = TX[k]; h, w = T.shape[:2]; u = (lon % 1.)*w; v = min(h-1.001, max(0., (.5-lat)*h-.5)); i0, j0 = int(v), int(u) % w; f, g = v-i0, u-int(u); j1 = (j0+1) % w
                nl = n0*l[0]+n1*l[1]+n2*l[2]; nv = max(.02, -(n0*d[0]+n1*d[1]+n2*d[2])); s = max(0., nl)**.9*(nv**.18)*smo(-.03, .12, nl)
                if k == 0:   # ring shadow on the globe
                    dn = l[0]*ax[0]+l[1]*ax[1]+l[2]*ax[2]; hh = (p[0]-SP[0, 0])*ax[0]+(p[1]-SP[0, 1])*ax[1]+(p[2]-SP[0, 2])*ax[2]; t = -hh/dn
                    if t > 0:
                        r = math.sqrt((p[0]+l[0]*t-SP[0, 0])**2+(p[1]+l[1]*t-SP[0, 1])**2+(p[2]+l[2]*t-SP[0, 2])**2); ta = ring(RT, r, .5)[0]; s *= math.exp(-ta/max(.05, abs(dn)))*.96+.04
                for c in range(3): img[j, i, c] = ((T[i0, j0, c]*(1-g)+T[i0, j1, c]*g)*(1-f)+(T[i0+1, j0, c]*(1-g)+T[i0+1, j1, c]*g)*f)*s*1.5+.0006
                al[j, i] = 1.
            # rings
            ax = AX[0]; dn = d[0]*ax[0]+d[1]*ax[1]+d[2]*ax[2]; t = ((SP[0, 0]-o[0])*ax[0]+(SP[0, 1]-o[1])*ax[1]+(SP[0, 2]-o[2])*ax[2])/dn
            if 0 < t < best:
                for c in range(3): p[c] = o[c]+d[c]*t; l[c] = sunp[c]-p[c]
                r = math.sqrt((p[0]-SP[0, 0])**2+(p[1]-SP[0, 1])**2+(p[2]-SP[0, 2])**2)
                if 66 < r < 142:
                    ta, a, b, cc = ring(RT, r, t/foc/max(.05, abs(dn)))
                    q = 1/math.sqrt(l[0]**2+l[1]**2+l[2]**2); l *= q; sn = l[0]*ax[0]+l[1]*ax[1]+l[2]*ax[2]; mu = abs(dn); m0 = abs(sn)
                    op = 1-math.exp(-ta/max(.03, mu)); same = sn*(-dn) > 0
                    fw = d[0]*l[0]+d[1]*l[1]+d[2]*l[2]; ph = .75+.9*max(0., fw)**6
                    if same: br = m0/(m0+mu)*(1-math.exp(-ta*(1/m0+1/mu)))*1.5+.25*op*m0
                    else:
                        br = (m0/(abs(m0-mu)+1e-3)*abs(math.exp(-ta/m0)-math.exp(-ta/mu)))*1.7+.05*op
                    h0 = hit(p, l, SP[0, :3], SP[0, 3], SP[0, 4], ax); sh = 1.
                    if h0[0] > 0: sh = .02
                    elif h0[4] > 0 and h0[4] < 1.012 and (l[0]*(p[0]-SP[0, 0])+l[1]*(p[1]-SP[0, 1])+l[2]*(p[2]-SP[0, 2])) < 0: sh = smo(1., 1.012, h0[4])
                    kk = br*ph*sh*1.6
                    img[j, i, 0] = img[j, i, 0]*(1-op)+a*kk; img[j, i, 1] = img[j, i, 1]*(1-op)+b*kk; img[j, i, 2] = img[j, i, 2]*(1-op)+cc*kk
                    al[j, i] = 1-(1-al[j, i])*(1-op)
    return img, al
# geometry --------------------------------------------------------------------
SAT, JUP = np.array([0., 60, 0]), np.array([1120., -190, -35]); EAR = np.array([9000., 20., 60.]); SUNP = np.array([-9000., -7600., 3300.])
AXS = norm([-.16, -.40, .90]); AXJ = norm([-.05, .05, 1.])
from scipy.interpolate import CubicSpline
KT = np.array([0, .18, .34, .48, .60, .72, .86, 1.])
KP = CubicSpline(KT, np.array([[-1900, -420, 330], [-850, -270, 185], [-330, -165, 92], [-40, -112, 52], [330, -60, 30], [760, 10, 18], [1190, 40, 14], [2100, 30, 30.]]))
def aim(p, q, w): return norm(norm(q-p)*w+norm(EAR-p)*(1-w))
_kl = [aim(KP(t), q, w) for t, q, w in zip(KT, (SAT, SAT, SAT, SAT+[120, -40, 0], JUP, JUP, EAR, EAR), (1, .92, .72, .55, .55, .62, 0, 0))]
KL = CubicSpline(KT, np.array(_kl))
def cam(f):
    s = f/(NF-1); p = KP(s); return p, look(p, p+norm(KL(s))*100, (0, 0, 1), .20*math.sin(s*6.3)*(1-s))
if __name__ == "__main__":
    A = f"{NPM}/astraeus/package/src/assets/textures/"; TX = (tex(A+"saturn-2k.jpg")*np.float32([1, .93, .80]), tex(A+"jupiter-2k.jpg")); RT = ringtex()
    SP = np.array([[*SAT, RS, .098], [*JUP, RJ, .065]]); AX = np.array([AXS, AXJ]); foc = W/2/math.tan(math.radians(29)); sc = W/1920
    from r_earth import E2G
    for f in ([float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else frames("planets", NF)):
        acc = 0; al = 0; S = 4 if SCALE == 1 else 1
        for k in range(S):
            o, M = cam(min(NF-1, max(0, f+(k/S-.4)*.5*(S > 1)))); jx, jy = ((k % 2)*.5-.25, (k//2)*.5-.25) if S > 1 else (0, 0)
            im, a = render(W, H, o, M, foc, SP, TX, AX, SUNP, RT, jx, jy, f*.0004); acc = acc+im/S; al = al+a/S
        o, M = cam(f); bg = draw_stars(W, H, foc, M@E2G.T); img = acc+bg*(1-al[..., None])
        for pos, col, rad, fl in ((SUNP, (1., .93, .80), 9., 6e4), (EAR, (.55, .75, 1.), .9, 60*(9000/1500)**2)):
            v = M@(pos-o)
            if v[2] > 0:
                x, y = W/2+foc*v[0]/v[2], H/2-foc*v[1]/v[2]; o2 = 0.
                if 0 <= x < W and 0 <= y < H: o2 = al[int(y), int(x)]
                k = fl*(1-o2)*sc*sc*(1500/v[2])**(2 if rad < 5 else .5)
                X = np.array([x]*4); Y = np.array([y]*4); C = np.array([col]*4, np.float32)
                ss = np.array([1.1, 4, 16, 90.])*sc*(1 if rad > 5 else .8); splat(img, X, Y, k*np.array([.5, .3, .15, .05*(rad > 5)]), C, ss)
        save("planets", int(f), img); print(f, flush=True)
