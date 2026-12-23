"""Volumetric spiral-galaxy model: old disc, bulge/bar, young arms, HII knots and absorbing dust lanes. Unit: kpc."""
from common import *
from numba import njit, prange
R0 = 18.
def maps(seed=1, n=2048, arms=4, pitch=13., bar=1., flocc=.35, dustk=1., tight=.16):
    """Face-on component maps (n,n,4): old light, young light, HII, dust."""
    g = (np.arange(n)+.5)/n*2*R0-R0; X, Y = np.meshgrid(g, g); r = np.hypot(X, Y)+1e-3; th = np.arctan2(Y, X)
    a, b, c, d = (fbm2(n, be, seed*10+k) for k, be in enumerate((3.2, 2.6, 2.3, 3.0)))
    # shear noise along the arms: sample in (theta - winding, log r) space
    wind = np.log(r)/np.tan(np.radians(pitch))
    def shear(N, fa, fr):
        u = ((th-wind)/(2*np.pi)*fa % 1.)*n; v = (np.log(r+.6)*fr % 1.)*n
        return cv2.remap(np.pad(N, ((0, 2), (0, 2)), mode='wrap'), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    s1, s2 = shear(b, 3, .5), shear(c, 7, 1.0)
    ph = th-wind+.34*a+.16*b
    def arm(o, w, k=arms):
        q = np.cos(k*(ph-o)); m = np.cos((k/2)*(ph-o)); return np.exp((q-1)/w)*(.72+.28*m)
    env = np.exp(-r/4.6)*smooth(1.8, 4.2, r)*smooth(17, 11, r)
    old = 1.0*np.exp(-r/2.9)*(1+.30*arm(0, .9))*smooth(18, 13, r)
    barang = .45; xb, yb = X*np.cos(barang)+Y*np.sin(barang), -X*np.sin(barang)+Y*np.cos(barang)
    old += bar*1.5*np.exp(-((np.abs(xb)/2.6)**2.5+(np.abs(yb)/.75)**2)**.8)
    clump = np.exp(.5*s1+.65*c+.3*s2-.5)
    young = env*(arm(.0, tight*2.1)*1.15+arm(.0, tight*.8)*.75+flocc*.75*np.exp(.9*s2-.4))*clump*(.55+.9*np.exp(-np.abs(d)*1.3))
    ridge = np.exp(-np.abs(s2+.4*c)*2.2)
    dust = np.exp(-r/6.5)*smooth(1.2, 3.2, r)*smooth(17, 12, r)*(arm(-.13/arms*4, tight*1.3)*2.6*(.25+1.7*ridge)+1.5*ridge**2*(.6+flocc))*np.exp(.55*s1+.25*c)*dustk
    dust += 1.2*np.exp(-((np.abs(yb-.35*np.sign(xb))/.13)**2))*smooth(2.8, 2.0, np.abs(xb))*bar*dustk*.5
    rng = np.random.default_rng(seed); p = (young*np.exp(1.2*c)).ravel(); p /= p.sum(); hii = np.zeros((n, n), np.float32); k = rng.choice(n*n, 2600, p=p)
    np.add.at(hii.ravel(), k, rng.pareto(1.6, 2600).clip(0, 14).astype(np.float32)+.4); h2 = cv2.GaussianBlur(hii, (0, 0), 2.2*n/2048)*22*(n/2048)**2+cv2.GaussianBlur(hii, (0, 0), 6*n/2048)*70*(n/2048)**2
    return np.stack([old, young, h2*np.exp(-r/14)*.42, np.clip(dust, 0, 12)], -1).astype(np.float32)
@njit(fastmath=True, inline='always', cache=True)
def smp(T, x, y, c):
    n = T.shape[0]; u = (x+R0)/(2*R0)*n-.5; v = (y+R0)/(2*R0)*n-.5
    if u < 0 or v < 0 or u >= n-1 or v >= n-1: return 0.
    j, i = int(u), int(v); a, b = v-i, u-j
    return (T[i, j, c]*(1-b)+T[i, j+1, c]*b)*(1-a)+(T[i+1, j, c]*(1-b)+T[i+1, j+1, c]*b)*a
@njit(fastmath=True, inline='always', cache=True)
def n3(N, x, y, z):
    n = N.shape[0]; x = (x-math.floor(x))*n; y = (y-math.floor(y))*n; z = (z-math.floor(z))*n
    i, j, k = int(x) % n, int(y) % n, int(z) % n; a, b, c = x-int(x), y-int(y), z-int(z); i1, j1, k1 = (i+1) % n, (j+1) % n, (k+1) % n
    return ((N[i, j, k]*(1-c)+N[i, j, k1]*c)*(1-b)+(N[i, j1, k]*(1-c)+N[i, j1, k1]*c)*b)*(1-a)+((N[i1, j, k]*(1-c)+N[i1, j, k1]*c)*(1-b)+(N[i1, j1, k]*(1-c)+N[i1, j1, k1]*c)*b)*a
@njit(parallel=True, fastmath=True, cache=True)
def render(W, H, o, M, foc, T, N, seed, bulge, steps=110, cx=0., cy=0., tmin=0.):
    """Emission-absorption march. Returns HDR colour and transmittance."""
    img = np.zeros((H, W, 3), np.float32); tr = np.ones((H, W), np.float32); Z = 1.1
    for j in prange(H):
        d = np.empty(3); A = np.empty(3); L = np.empty(3)
        for i in range(W):
            x, y = (i+.5-W/2-cx)/foc, (H/2-j-.5+cy)/foc; il = 1/math.sqrt(1+x*x+y*y)
            for c in range(3): d[c] = (M[0, c]*x+M[1, c]*y+M[2, c])*il; A[c] = 0.; L[c] = 0.
            B = o[0]*d[0]+o[1]*d[1]+o[2]*d[2]; q2 = o[0]**2+o[1]**2+o[2]**2-B*B
            # bulge: analytic-ish halo glow
            if q2 > R0*R0: continue
            hs = math.sqrt(R0*R0-q2); t0, t1 = max(tmin, -B-hs), -B+hs
            if t1 <= t0: continue
            if abs(d[2]) > 1e-6:
                a, b = (-Z*2.2-o[2])/d[2], (Z*2.2-o[2])/d[2]
                t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if t1 <= t0: continue
            jit = (math.sin(i*12.9898+j*78.233+seed)*43758.5453) % 1.
            # concentrate samples at the mid-plane crossing
            tc = -o[2]/d[2] if abs(d[2]) > 1e-6 else .5*(t0+t1); tc = min(max(tc, t0), t1); w = max(.12/max(abs(d[2]), .02), .02)
            ga, gb = math.asinh((t0-tc)/w), math.asinh((t1-tc)/w); pt = t0
            for k in range(steps):
                g = ga+(gb-ga)*(k+jit)/steps; t = tc+w*math.sinh(g); dt = w*math.cosh(g)*(gb-ga)/steps
                px, py, pz = o[0]+d[0]*t, o[1]+d[1]*t, o[2]+d[2]*t; r = math.sqrt(px*px+py*py); az = abs(pz)
                fo = math.exp(-az/.32)*1.5; fy = math.exp(-az/.085)*5.5; fd = math.exp(-(pz/.10)**2)*5.
                m = math.sqrt(px*px+py*py+(pz/.62)**2); bl = bulge*2.6*math.exp(-m/.55)+bulge*.30*math.exp(-m/1.5)
                e0 = smp(T, px, py, 0)*fo+bl; e1 = e2 = dd = 0.
                if az < .5:
                    wx = n3(N, px*.35, py*.35, pz*1.1)*.22; wy = n3(N, py*.35+.5, px*.35, pz*1.1+.3)*.22; w3 = math.exp(.55*n3(N, px*.55, py*.55, pz*1.6)-.15)
                    e1 = smp(T, px+wx, py+wy, 1)*fy*w3; e2 = smp(T, px+wx, py+wy, 2)*fy*w3
                    if az < .32:
                        nn = n3(N, px*.16, py*.16, pz*.32); n2 = n3(N, px*.9, py*.9, pz*1.4)
                        dd = smp(T, px, py, 3)*fd*math.exp(.9*nn+.6*n2-.55)
                for c in range(3):
                    kk = (.62, 1.0, 1.42)[c]*dd*1.5; E = e0*(1.0, .72, .43)[c]*.62+e1*(.50, .72, 1.12)[c]*.85+e2*(1.25, .30, .52)[c]*.55+dd*.022*(.30, .28, .34)[c]
                    tt = math.exp(-A[c]); q = kk*dt; L[c] += tt*E*dt*(1-.5*q if q < .02 else (1-math.exp(-q))/q); A[c] += q
                if A[0] > 8: break
            for c in range(3): img[j, i, c] = L[c]
            tr[j, i] = math.exp(-A[1])
    return img, tr
