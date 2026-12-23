"""Carbon atom (hydrogenic |psi|^2 clouds) -> 12-nucleon nucleus -> proton -> three valence quarks bound by gluon
flux tubes in a fluctuating QCD vacuum. Ray-marched emission volumes. Each level has its own local unit."""
from common import *
from numba import njit, prange
NF = 312
N0 = np.ascontiguousarray(fbm3(96, 6.0, 12))
N1, N2 = np.ascontiguousarray(fbm3(96, 3.6, 3)), np.ascontiguousarray(fbm3(96, 2.6, 4))
@njit(fastmath=True, inline='always', cache=True)
def n3(N, x, y, z):
    n = N.shape[0]; x = (x-math.floor(x))*n; y = (y-math.floor(y))*n; z = (z-math.floor(z))*n
    i, j, k = int(x) % n, int(y) % n, int(z) % n; a, b, c = x-int(x), y-int(y), z-int(z); i1, j1, k1 = (i+1) % n, (j+1) % n, (k+1) % n
    return ((N[i, j, k]*(1-c)+N[i, j, k1]*c)*(1-b)+(N[i, j1, k]*(1-c)+N[i, j1, k1]*c)*b)*(1-a)+((N[i1, j, k]*(1-c)+N[i1, j, k1]*c)*(1-b)+(N[i1, j1, k]*(1-c)+N[i1, j1, k1]*c)*b)*a
@njit(fastmath=True, inline='always', cache=True)
def span(o, d, c0, c1, c2, r):
    a, b, c = o[0]-c0, o[1]-c1, o[2]-c2; B = a*d[0]+b*d[1]+c*d[2]; q = a*a+b*b+c*c-B*B
    if q > r*r: return 1., -1.
    s = math.sqrt(r*r-q); return -B-s, -B+s
@njit(fastmath=True, inline='always', cache=True)
def sm(a, b, x):
    t = min(1., max(0., (x-a)/(b-a))); return t*t*(3-2*t)
@njit(parallel=True, fastmath=True, cache=True)
def atom(W, H, o, M, foc, N1, N2, tm, img, gain, seed, bg):
    """1s^2 2s^2 2p^2 probability density, unit = bohr-like radius; cloud fills ~6 units."""
    for j in prange(H):
        d = np.empty(3)
        for i in range(W):
            x, y = (i+.5-W/2)/foc, (H/2-j-.5)/foc; il = 1/math.sqrt(1+x*x+y*y)
            for c in range(3): d[c] = (M[0, c]*x+M[1, c]*y+M[2, c])*il
            t0, t1 = span(o, d, 0, 0, 0, 7.); t0 = max(t0, 0.)
            if t1 <= t0: continue
            jit = (math.sin(i*12.9898+j*78.233+seed)*43758.5453) % 1.; n = 90; r0 = g0 = b0 = 0.
            tc = min(max(-(o[0]*d[0]+o[1]*d[1]+o[2]*d[2]), t0), t1); w = .25+.25*math.sqrt(o[0]**2+o[1]**2+o[2]**2)
            ga, gb = math.asinh((t0-tc)/w), math.asinh((t1-tc)/w)
            for k in range(n):
                g = ga+(gb-ga)*(k+jit)/n; t = tc+w*math.sinh(g); dt = w*math.cosh(g)*(gb-ga)/n
                a, b, c = o[0]+d[0]*t, o[1]+d[1]*t, o[2]+d[2]*t; r = math.sqrt(a*a+b*b+c*c)+1e-6
                s2 = (2-1.62*r)**2*math.exp(-1.62*r)*.20; px = (a*math.cos(tm*.23)+b*math.sin(tm*.23)); pz = c*math.cos(tm*.17)+(b*math.cos(tm*.23)-a*math.sin(tm*.23))*math.sin(tm*.17); e = math.exp(-1.62*r)
                p1, p2 = px*px*e*1.7, pz*pz*e*1.7; s1 = 5*math.exp(-6.5*r)
                q = n3(N1, a*.09+tm*.012, b*.09, c*.09-tm*.01); q2 = n3(N2, a*.35, b*.35+tm*.02, c*.35); f = math.exp(.75*q+.55*q2-.35)*sm(7., 3.5, r)
                r0 += dt*(s2*.30+p1*.16+p2*1.00+s1*.9)*f; g0 += dt*(s2*.52+p1*.62+p2*.42+s1*.85)*f; b0 += dt*(s2*1.1+p1*1.25+p2*.72+s1*1.)*f
            img[j, i, 0] += r0*gain; img[j, i, 1] += g0*gain; img[j, i, 2] += b0*gain
@njit(parallel=True, fastmath=True, cache=True)
def nucleons(W, H, o, M, foc, C, R, N1, N2, tm, img, gain, seed, hero, open_, dim):
    """Soft, glowing nucleons: absorbing shell + inner light, rendered front to back. C: (n,4) xyz + type (1 proton, 0 neutron)."""
    m = len(C)
    for j in prange(H):
        d = np.empty(3); T0 = np.empty(m); T1 = np.empty(m); ix = np.empty(m, np.int64)
        for i in range(W):
            x, y = (i+.5-W/2)/foc, (H/2-j-.5)/foc; il = 1/math.sqrt(1+x*x+y*y)
            for c in range(3): d[c] = (M[0, c]*x+M[1, c]*y+M[2, c])*il
            cnt = 0; halo0 = halo1 = halo2 = 0.
            for k in range(m):
                a, b, c = C[k, 0]-o[0], C[k, 1]-o[1], C[k, 2]-o[2]; B = a*d[0]+b*d[1]+c*d[2]
                if B > 0:
                    q = math.sqrt(max(0., a*a+b*b+c*c-B*B)); h = math.exp(-(max(0., q-R)/(.38*R)))*.10*(1-open_*(k == hero))*sm(0., 2*R, B)
                    if C[k, 3] > .5: halo0 += h; halo1 += h*.30; halo2 += h*.16
                    else: halo0 += h*.20; halo1 += h*.42; halo2 += h
                t0, t1 = span(o, d, C[k, 0], C[k, 1], C[k, 2], R)
                if t1 > max(t0, 0.): 
                    p = cnt
                    while p > 0 and T0[p-1] > t0: T0[p] = T0[p-1]; T1[p] = T1[p-1]; ix[p] = ix[p-1]; p -= 1
                    T0[p] = t0; T1[p] = t1; ix[p] = k; cnt += 1
            tr = 1.; r_ = g_ = b_ = 0.
            for q in range(cnt):
                k = ix[q]; op = open_ if k == hero else 0.
                t0 = T0[q]; inside = t0 < 0; t0 = max(t0, 0.); t1 = T1[q]; pr = C[k, 3] > .5
                a, b, c = (o[0]+d[0]*t0-C[k, 0])/R, (o[1]+d[1]*t0-C[k, 1])/R, (o[2]+d[2]*t0-C[k, 2])/R
                nv = abs(a*d[0]+b*d[1]+c*d[2]); chord = (t1-t0)/(2*R)
                s = .5*(a*.35-b*.45+c*.82)+.5; nn = n3(N1, a*.22+k*.31+tm*.02, b*.22, c*.22+tm*.015); n2 = n3(N2, a*.5+k*.17, b*.5+tm*.03, c*.5)
                rim = (1-nv)**2.6 if not inside else 0.
                body = (.10+.60*s*s)*(1+.38*nn+.25*n2); core = .55*chord**3*(1+.3*nn)
                e = max(0., body)+core; sp = max(0., a*.42-b*.36+c*.83)**60*.5
                if pr: cr, cg, cb = e*1.0+rim*1.15+sp, e*.17+rim*.50+sp, e*.07+rim*.26+sp
                else: cr, cg, cb = e*.13+rim*.42+sp, e*.27+rim*.72+sp, e*.72+rim*1.2+sp
                al = 1-math.exp(-7*chord-1.2); al *= (1-op); vis = tr*al*(1. if k == hero else dim)
                r_ += vis*cr+tr*op*rim*.55; g_ += vis*cg+tr*op*rim*.28; b_ += vis*cb+tr*op*rim*.22; tr *= 1-al
                if tr < .01: break
            img[j, i, 0] = img[j, i, 0]*tr+(r_+halo0*dim)*gain; img[j, i, 1] = img[j, i, 1]*tr+(g_+halo1*dim)*gain; img[j, i, 2] = img[j, i, 2]*tr+(b_+halo2*dim)*gain
@njit(parallel=True, fastmath=True, cache=True)
def proton(W, H, o, M, foc, Q, QC, N0, N1, N2, tm, img, gain, seed, steps, foam):
    """Unit = proton radius. Q quark positions, QC their (colour-charge) hues."""
    for j in prange(H):
        d = np.empty(3)
        for i in range(W):
            x, y = (i+.5-W/2)/foc, (H/2-j-.5)/foc; il = 1/math.sqrt(1+x*x+y*y)
            for c in range(3): d[c] = (M[0, c]*x+M[1, c]*y+M[2, c])*il
            t0, t1 = span(o, d, 0, 0, 0, 1.03); t0 = max(t0, 0.)
            if t1 <= t0: continue
            jit = (math.sin(i*12.9898+j*78.233+seed)*43758.5453) % 1.; dt = (t1-t0)/steps; r0 = g0 = b0 = 0.; tr = 1.
            for k in range(steps):
                t = t0+(k+jit)*dt; a, b, c = o[0]+d[0]*t, o[1]+d[1]*t, o[2]+d[2]*t; r = math.sqrt(a*a+b*b+c*c)
                env = sm(1.03, .80, r)
                if env <= 0: continue
                wx = n3(N1, a*.35+tm*.05, b*.35, c*.35)*.05; wy = n3(N1, b*.35, c*.35+tm*.05, a*.35)*.05; wz = n3(N1, c*.35, a*.35, b*.35-tm*.05)*.05
                # vacuum foam: lumps of topological charge of either sign, constantly rearranging
                f1 = n3(N0, a*1.6+tm*.075, b*1.6-tm*.04, c*1.6+tm*.03); f2 = n3(N0, a*1.6-tm*.07+.5, b*1.6+tm*.05, c*1.6+.3); f = (f1+f2)*.72+.10*n3(N1, a*.9, b*.9+tm*.08, c*.9)
                # Y-shaped flux tubes joining the quarks at the Fermat-like centre
                tube = 0.; q0 = q1 = q2 = 0.; near = 9.; sup = 1.
                for m in range(3):
                    u, v, w = Q[m, 0]-Q[3, 0], Q[m, 1]-Q[3, 1], Q[m, 2]-Q[3, 2]; L2 = u*u+v*v+w*w; e0, e1, e2 = a+wx-Q[3, 0], b+wy-Q[3, 1], c+wz-Q[3, 2]
                    h = min(1., max(0., (e0*u+e1*v+e2*w)/L2)); D = math.sqrt((e0-h*u)**2+(e1-h*v)**2+(e2-h*w)**2)
                    pul = 1+.45*math.sin(h*17-tm*9+m*2.1); g = math.exp(-(D/.050)**2)*pul+.30*math.exp(-(D/.12)**2); tube = max(tube, g); sup = min(sup, 1-.85*math.exp(-(D/.20)**2))
                    q0 += QC[m, 0]*g*h*1.1; q1 += QC[m, 1]*g*h*1.1; q2 += QC[m, 2]*g*h*1.1
                    e0, e1, e2 = a-Q[m, 0], b-Q[m, 1], c-Q[m, 2]; D = math.sqrt(e0*e0+e1*e1+e2*e2); near = min(near, D)
                    g = 34*math.exp(-(D/.030)**2)+3.2*math.exp(-(D/.075)**2)+.42*math.exp(-D/.12); wh = 24*math.exp(-(D/.022)**2)
                    q0 += QC[m, 0]*g+wh; q1 += QC[m, 1]*g+wh; q2 += QC[m, 2]*g+wh
                fil = n3(N2, a*1.1+wx*6, b*1.1+tm*.05, c*1.1+wz*6); fil = math.exp(1.25*fil+.8*n3(N1, a*1.9, b*1.9, c*1.9-tm*.06)-.5)*env*sup*foam
                pos = max(0., f-.80)*fil; neg = max(0., -f-.80)*fil; thin = math.exp(-((abs(f)-.80)/.045)**2)*fil*.75
                r0 += tr*dt*((pos+thin*(f > 0))*1.25*1.0+(neg+thin*(f < 0))*1.25*.10+tube*6.5*.95+q0*1.5)
                g0 += tr*dt*((pos+thin*(f > 0))*1.25*.30+(neg+thin*(f < 0))*1.25*.42+tube*6.5*.72+q1*1.5)
                b0 += tr*dt*((pos+thin*(f > 0))*1.25*.12+(neg+thin*(f < 0))*1.25*1.05+tube*6.5*.42+q2*1.5)
                tr *= math.exp(-dt*((pos+neg)*.95+.25))
            img[j, i, 0] = img[j, i, 0]*(1-gain+gain*tr)+r0*gain; img[j, i, 1] = img[j, i, 1]*(1-gain+gain*tr)+g0*gain; img[j, i, 2] = img[j, i, 2]*(1-gain+gain*tr)+b0*gain
def packing(n=12, seed=2):
    rng = np.random.default_rng(seed); p = rng.normal(size=(n, 3))
    for k in range(4000):
        v = p[:, None]-p[None]; r = np.linalg.norm(v, axis=-1)+np.eye(n); p += .04*((v/r[..., None])*np.clip(1.86-r, 0, None)[..., None]).sum(1)-.004*p
    return p-p.mean(0)
NP = packing(); _v = norm([.35, -.80, .30]); HERO = int(np.argmax(NP@_v)); _D = np.linalg.norm(NP[:, None]-NP[None], axis=-1) < 2.3; _r = np.random.default_rng(1); TY = None; _b = 99
for _ in range(3000):                                            # most evenly mixed 6p + 6n arrangement
    t = _r.permutation(np.repeat([0., 1.], 6)); q = ((t[:, None] == t[None])*_D).sum()+99*(t[HERO] != 1)
    if q < _b: _b, TY = q, t
def cam(f):
    """Log-distance schedule through three nested frames. d_atom: bohr units; nucleus drawn at 1/2600 of the cloud
    (true ratio ~1/20000: emptiness compressed so the shot fits in seconds)."""
    u = f/(NF-1); return u
if __name__ == "__main__":
    rng = np.random.default_rng(3); foc = W/2/math.tan(math.radians(29)); KN = 1/900.             # nucleon radius in atom units
    for f in ([int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else frames("quantum", NF)):
        import time; t0 = time.time(); u = f/(NF-1); tm = f/24
        ld = float(np.interp(u, [0, .10, .26, .40, .52, .62, .74, 1.], np.log([9.5, 6.2, 1.0, .040, .0092, 0.0040, .00262, .00195]))); 
        from scipy.interpolate import PchipInterpolator as PI
        ld = float(PI([0, .10, .26, .40, .52, .62, .74, 1.], np.log([9.5, 6.2, 1.0, .040, .0092, 0.0040, .00262, .00195]))(u)); d = math.exp(ld); dn = d/KN       # distance in nucleon radii
        w = float(smooth(14, 3.2, dn)); jig = np.stack([np.sin(tm*(5+k*.7)+k*np.array([1., 2, 3])) for k in range(12)])*.045; C = np.c_[NP+jig*(1-w*.6*(np.arange(12) == HERO)[:, None]), TY]
        tgt = C[HERO, :3]*w; a = .9*(1-u)+.30*math.sin(tm*.35)*0+ .55*max(0, u-.6)*1.6; v = norm(_v*w+norm([.55, -.75, .35])*(1-w)); ca, sa = math.cos(a-.4), math.sin(a-.4); v = np.array([v[0]*ca-v[1]*sa, v[0]*sa+v[1]*ca, v[2]]) if w <= 0 else norm(np.array([v[0]*ca-v[1]*sa, v[0]*sa+v[1]*ca, v[2]])*(1-w)+w*norm(_v+.35*np.array([math.sin(tm*.28), .2*math.cos(tm*.3), math.cos(tm*.22)])))
        sp = np.array([[math.cos(tm*.7+m*2.094)*.44+.10*math.sin(tm*1.5+m*4), math.sin(tm*.7+m*2.094)*.44+.10*math.cos(tm*1.3+m*3), .20*math.sin(tm*1.1+m*2.1)] for m in range(3)]); R3 = look([0, 0, 0], v, (0, 0, 1)); R3 = R3*np.array([[1.], [1.], [-1.]])*1.; sp = sp@np.array([R3[0], R3[1], R3[2]]); ctr = sp.mean(0)+.06*np.sin(tm*np.array([1.3, 1.7, 2.1])); Q = np.vstack([sp, ctr]); QC = np.array([[1., .07, .05], [.06, .95, .14], [.08, .20, 1.]])
        dv = float(smooth(NF-54, NF-2, f)); fin = tgt+sp[0]*float(smooth(NF-66, NF-30, f)); dq = math.exp(math.log(dn)*(1-dv)+math.log(.24)*dv); pos = fin+v*dq; M = look(pos, fin, (0, 0, 1), .25*math.sin(tm*.2)); img = np.zeros((H, W, 3), np.float32)
        k = 1; w_, h_ = int(W*k), int(H*k); lo = np.zeros((h_, w_, 3), np.float32)
        ag = min(1., d/2.2)**.9*.55
        if d > .01:
            ka = .5 if SCALE == 1 else 1; a0 = np.zeros((int(H*ka), int(W*ka), 3), np.float32); atom(a0.shape[1], a0.shape[0], pos*KN, M, foc*ka, N1, N2, tm, a0, ag, f*3.7, 0); lo += cv2.resize(a0, (W, H), interpolation=cv2.INTER_CUBIC)
        # faint far structure once inside the void
        ng = float(np.interp(math.log(dn), [math.log(30), math.log(500)], [1, 1.6])); op = float(smooth(3.6, 2.5, dn))
        if dn > 2500*0+900: 
            q = M@(-pos); 
            s = foc*k*3.0/dn; yy, xx = np.mgrid[0:h_, 0:w_]; g = np.exp(-((xx+.5-w_/2)**2+(yy+.5-h_/2)**2)/(2*max(1.1, s)**2)); lo += (g*14*float(smooth(9000, 2500, dn)))[..., None]*np.float32([1., .55, .38])
        else: nucleons(w_, h_, pos, M, foc*k, C, 1., N1, N2, tm, lo, ng, f*1.3, HERO, op, 1-.965*op)
        if op > 0:
            # colour charge is exchanged via gluons: hues cycle smoothly between the quarks
            ph = (tm*.42) % 1; ph = float(smooth(.65, 1., ph)); r = int(tm*.42); QC = np.roll(QC, r, 0)*(1-ph)+np.roll(QC, r+1, 0)*ph; hb = float(smooth(NF-62, NF-36, f)); QC[0] = QC[0]*(1-hb)+np.array([.42, .66, 1.])*hb*.8
            kp = .55 if SCALE == 1 else 1; a0 = cv2.resize(lo, (int(W*kp), int(H*kp)), interpolation=cv2.INTER_AREA) if kp < 1 else lo.copy(); a1 = np.ascontiguousarray(a0.copy())
            proton(a1.shape[1], a1.shape[0], pos-tgt, M, foc*kp, Q, QC, N0, N1, N2, tm, a1, op, f*2.9, 90, 1-.8*dv); dl = a1-a0; lo += cv2.resize(dl, (W, H), interpolation=cv2.INTER_CUBIC) if kp < 1 else dl
        img = lo.clip(0)
        save("quantum", f, img); print(f, f"d={d:.3g} dn={dn:.3g} {time.time()-t0:.1f}s", flush=True)
