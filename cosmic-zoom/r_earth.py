"""Moon -> Earth -> Queenstown Gardens. One true-scale ray-marcher: curved heightfield, real imagery,
single-scattering atmosphere, clouds, ocean glint, city lights. Units: metres, target-centred ENU frame."""
from common import *
from numba import njit, prange
NF = 432
R = 6371000.; LAT, LON = math.radians(-45.03817), math.radians(168.65922)
HALF = np.array([1024000., 256000, 64000, 16000, 4000, 1000, 256]); GZ = 312. + 4
SUN = norm([math.sin(math.radians(35))*math.cos(math.radians(40)), math.cos(math.radians(35))*math.cos(math.radians(40)), math.sin(math.radians(40))])
sl, cl, so, co = math.sin(LAT), math.cos(LAT), math.sin(LON), math.cos(LON)
E2G = np.array([[-so, -sl*co, cl*co], [co, -sl*so, cl*so], [0, cl, sl]])     # ENU -> geocentric
MOON_R = 1737400.

@njit(fastmath=True, cache=True, inline='always')
def bil(T, u, v, c):
    h, w = T.shape[0], T.shape[1]; u = min(max(u, 0.), w-1.001); v = min(max(v, 0.), h-1.001); i, j = int(v), int(u); a, b = v-i, u-j
    return (T[i, j, c]*(1-b)+T[i, j+1, c]*b)*(1-a)+(T[i+1, j, c]*(1-b)+T[i+1, j+1, c]*b)*a
@njit(fastmath=True, cache=True, inline='always')
def bil1(T, u, v):
    h, w = T.shape; u = min(max(u, 0.), w-1.001); v = min(max(v, 0.), h-1.001); i, j = int(v), int(u); a, b = v-i, u-j
    return (T[i, j]*(1-b)+T[i, j+1]*b)*(1-a)+(T[i+1, j]*(1-b)+T[i+1, j+1]*b)*a
@njit(fastmath=True, cache=True, inline='always')
def wrap(T, x, y):
    n = T.shape[0]; x = x-math.floor(x); y = y-math.floor(y); x *= n; y *= n; i, j = int(y) % n, int(x) % n; a, b = y-int(y), x-int(x); i1, j1 = (i+1) % n, (j+1) % n
    return (T[i, j]*(1-b)+T[i, j1]*b)*(1-a)+(T[i1, j]*(1-b)+T[i1, j1]*b)*a

@njit(fastmath=True, cache=True)
def pick(x, y, fp):
    """Finest usable clip level (float) for a footprint fp metres; <0: outside coverage."""
    m = max(abs(x), abs(y))
    if m >= 1024000.: return -1.
    j = min(6., math.floor(math.log(1024000./max(m, 1.))/math.log(4.)+1e-9)); q = min(1., max(0., (m*4.**j/1024000.-.70)/.29))
    lc = max(0., j-q*q*(3-2*q))                                         # coverage level: hand over to the coarser map before this one's edge
    lf = math.log(500./max(fp, .01))/math.log(4.)                       # texel == footprint
    return max(min(lc, lf, 6.), 0.)
@njit(fastmath=True, cache=True)
def height(Hm, x, y, fp):
    l = pick(x, y, fp)
    if l < 0: return 0.
    o = 0.; i = int(l); f = l-i
    m = max(abs(x), abs(y)); edge = min(1., (1024000.-m)/200000.)
    for k in range(2):
        j = i+k; w = (1-f) if k == 0 else f
        if w <= 0 or j > 6: continue
        s = 4096/(2*(256. * 4.**(6-j)))
        o += w*bil1(Hm[j], x*s+2047.5, 2047.5-y*s)
    return o*edge
@njit(fastmath=True, cache=True)
def colour(Cm, G, A, x, y, fp, n0, n1, n2, E2G, out):
    l = pick(x, y, fp); eg = 0.
    if l >= 0:
        for c in range(4): out[c] = 0.
        i = int(l); f = l-i
        for k in range(2):
            j = i+k; w = (1-f) if k == 0 else f
            if w <= 0 or j > 6: continue
            m = 1 if fp > .8*2*(256.*4.**(6-j))/4096*1.5 else 0
            s = 4096/(2*(256.*4.**(6-j))) / (2. if m else 1.); T = Cm[m][j]; h = 2047.5 if m == 0 else 1023.5
            for c in range(4): out[c] += w*bil(T, x*s+h, h-y*s, c)/65535.
        m2 = max(abs(x), abs(y)); eg = min(max((m2-700000.)/300000., 0.), 1.)
    else: eg = 1.
    if eg > 0:
        g0 = E2G[0, 0]*n0+E2G[0, 1]*n1+E2G[0, 2]*n2; g1 = E2G[1, 0]*n0+E2G[1, 1]*n1+E2G[1, 2]*n2; g2 = E2G[2, 0]*n0+E2G[2, 1]*n1+E2G[2, 2]*n2
        lat = math.degrees(math.asin(min(1., max(-1., g2)))); lon = math.degrees(math.atan2(g1, g0))
        u, v = (lon+180)/360*8192-.5, (90-lat)/180*4096-.5
        al = 0.
        if 110.1 < lon < 179.9 and -49.9 < lat < -.1: al = bil(A, (lon-110)/.02-.5, -lat/.02-.5, 3)
        for c in range(4):
            q = bil(G, u, v, c)
            if al > 0:
                aa = bil(A, (lon-110)/.02-.5, -lat/.02-.5, c) if c < 3 else 0.
                q = q*(1-al)+aa*(al if c < 3 else 0.)
            out[c] = out[c]*(1-eg)+q*eg if l >= 0 else q

HR, HM = 8500., 1300.
@njit(fastmath=True, cache=True)
def chap(r, mu, H):
    """Optical depth (in density-at-sea-level metres) to space from radius r along cos-zenith mu."""
    x = r/H; c = math.sqrt(math.pi/2*x)
    d = math.exp(-max(r-R, -500.)/H)
    if mu >= 0: return d*H*c/((c-1)*mu+1)
    s = math.sqrt(max(0., 1-mu*mu)); r0 = r*s
    if r0 < R: return 1e9
    x0 = r0/H; return 2*math.exp(-(r0-R)/H)*H*math.sqrt(math.pi/2*x0) - d*H*c/((c-1)*(-mu)+1)
BR = np.array([5.8e-6, 13.0e-6, 30.e-6]); BM = 4.0e-6
@njit(fastmath=True, cache=True)
def suntr(p, sun, out):
    z = p[2]+R; r = math.sqrt(p[0]**2+p[1]**2+z*z); mu = (p[0]*sun[0]+p[1]*sun[1]+z*sun[2])/r
    a, b = chap(r, mu, HR), chap(r, mu, HM)
    for c in range(3): out[c] = math.exp(-(BR[c]*a+BM*1.1*b))
@njit(fastmath=True, cache=True)
def atmos(o, d, t0, t1, sun, L, T, jit):
    n = 14; mu = d[0]*sun[0]+d[1]*sun[1]+d[2]*sun[2]
    pr = .0597*(1+mu*mu); g = .76; pm = .1194*(1-g*g)*(1+mu*mu)/((2+g*g)*max(1e-4, 1+g*g-2*g*mu)**1.5)
    ar = am = 0.; p = np.empty(3); st = np.empty(3)
    L[:] = 0.
    for i in range(n):
        a, b = (i/n)**1.6, ((i+1)/n)**1.6; ds = (t1-t0)*(b-a); t = t0+(t1-t0)*(a+(b-a)*jit)
        for c in range(3): p[c] = o[c]+d[c]*t
        h = max(0., math.sqrt(p[0]**2+p[1]**2+(p[2]+R)**2)-R); dr, dm = math.exp(-h/HR)*ds, math.exp(-h/HM)*ds
        ar += dr; am += dm; suntr(p, sun, st)
        for c in range(3): L[c] += math.exp(-(BR[c]*ar+BM*1.1*am))*st[c]*(BR[c]*dr*(pr+.012)+BM*dm*(pm+.012))
    for c in range(3): T[c] = math.exp(-(BR[c]*ar+BM*1.1*am)); L[c] *= 11.5
@njit(fastmath=True, cache=True, inline='always')
def sph(o, d, cx, cy, cz, r):
    a, b, c = o[0]-cx, o[1]-cy, o[2]-cz; B = a*d[0]+b*d[1]+c*d[2]
    qx, qy, qz = a-B*d[0], b-B*d[1], c-B*d[2]; D = r*r-(qx*qx+qy*qy+qz*qz)
    if D < 0: return 1e30, 1e30
    s = math.sqrt(D); return -B-s, -B+s
@njit(fastmath=True, cache=True)
def cloudat(Cl, Nz, p, E2G, clear):
    z = p[2]+R; r = math.sqrt(p[0]**2+p[1]**2+z*z); n0, n1, n2 = p[0]/r, p[1]/r, z/r
    g0 = E2G[0, 0]*n0+E2G[0, 1]*n1+E2G[0, 2]*n2; g1 = E2G[1, 0]*n0+E2G[1, 1]*n1+E2G[1, 2]*n2; g2 = E2G[2, 0]*n0+E2G[2, 1]*n1+E2G[2, 2]*n2
    lat = math.asin(min(1., max(-1., g2))); lon = math.atan2(g1, g0)
    x, y = p[0], p[1]
    wx = wrap(Nz, x/6e6, y/6e6); wy = wrap(Nz, x/6e6+.37, y/6e6+.71)
    u = (lon/(2*math.pi)+.5+.11)*4096+wx*3.; v = (.5-lat/math.pi)*2048+wy*3.
    c = bil1(Cl, u % 4095., v)
    if abs(x) < 2.5e6 and abs(y) < 2.5e6 and n2 > .3:
        d = wrap(Nz, x/1700e3, y/1700e3)+.42*wrap(Nz, (x*.8+y*.6)/520e3+.3, (y*.8-x*.6)/520e3)
        c = c+d*.62*c*(1-c)
    D = math.sqrt(x*x+y*y); k = min(1., max(0., (D-70e3)/420e3)) if n2 > 0 else 1.; k = k*k*(3-2*k)
    c = (c-.10)/.75*(1-clear*(1-k))*(1-.75*smooths(1.05, 1.2, -lat)); return min(1., max(0., c))

@njit(parallel=True, fastmath=True, cache=True)
def render(W, H, o, M, foc, sun, Hm, Cm, G, A, Cl, Nz, Wv, Wc, Ni, E2G, clear, Mo, mc, Mb, seed, jx, jy, near):
    img = np.zeros((H, W, 3), np.float32); alpha = np.zeros((H, W), np.float32)
    ro = math.sqrt(o[0]**2+o[1]**2+(o[2]+R)**2); alt = ro-R
    for j in prange(H):
        d = np.empty(3); p = np.empty(3); q = np.empty(3); C = np.empty(4); L = np.empty(3); T = np.empty(3); st = np.empty(3); acc = np.zeros(3); nn = np.empty(3)
        for i in range(W):
            x, y = (i+.5+jx-W/2)/foc, (H/2-j-.5-jy)/foc; il = 1/math.sqrt(1+x*x+y*y)
            for c in range(3): d[c] = (M[0, c]*x+M[1, c]*y+M[2, c])*il; acc[c] = 0.
            jit = (math.sin(i*12.9898+j*78.233+seed)*43758.5453) % 1.
            # --- Moon
            m0, m1 = sph(o, d, mc[0], mc[1], mc[2], MOON_R)
            moon = m0 < 1e29 and m0 > 0
            a0, a1 = sph(o, d, 0., 0., -R, R+70000.); tr0 = tr1 = tr2 = 1.
            if moon:
                for c in range(3): p[c] = (o[c]+d[c]*m0-mc[c])/MOON_R
                n = Mb@p; lat = math.asin(max(-1., min(1., n[2]))); lon = math.atan2(n[1], n[0])
                u, v = (lon/(2*math.pi)+.5)*2048-.5, (.5-lat/math.pi)*1024-.5
                b0 = bil(Mo, u, v, 0); du = bil(Mo, u+1, v, 0)-bil(Mo, u-1, v, 0); dv = bil(Mo, u, v+1, 0)-bil(Mo, u, v-1, 0)
                ns = p[0]*sun[0]+p[1]*sun[1]+p[2]*sun[2]
                fine = 1+.10*wrap(Nz, u/90, v/90)+.06*wrap(Nz, u/21, v/21)
                sh = max(0., ns+(du+dv)*.8*max(0., 1-ns))/(.25+.75*max(ns, 0.)+.25*max(1e-3, -(p[0]*d[0]+p[1]*d[1]+p[2]*d[2])))*smooths(-.02, .06, ns)
                for c in range(3): img[j, i, c] = (b0*.35+.65*bil(Mo, u, v, c))*sh*fine*1.7+.0012
                alpha[j, i] = 1.; continue
            if a0 > 1e29 or a1 < 0: continue
            t0 = max(a0, 0.); t1 = a1; hit = False
            # --- terrain march
            s0, s1 = sph(o, d, 0., 0., -R, R+3700.)
            if s0 < 1e29 and s1 > 0:
                t = max(s0, 0.); g0, g1 = sph(o, d, 0., 0., -R, R-20.); tend = g0 if g0 < 1e29 and g0 > 0 else s1
                relief = alt < 1.2e6; last = t; tol = 1/foc
                if not relief:
                    g0, g1 = sph(o, d, 0., 0., -R, R)
                    if g0 < 1e29 and g0 > 0: t = g0; hit = True
                else:
                    for k in range(260):
                        for c in range(3): p[c] = o[c]+d[c]*t
                        hz = math.hypot(p[0], p[1]); z = p[2]+R; r = math.sqrt(hz*hz+z*z); f = R*math.atan2(hz, z)/hz if hz > 1 else 1.
                        e = r-R-height(Hm, p[0]*f, p[1]*f, t*tol)
                        if e < t*tol*.6+.02: hit = True; break
                        last = t; t += max(e*.55, t*tol*.8)
                        if t > tend: 
                            if g0 < 1e29 and g0 > 0: t = tend; hit = True
                            break
                    if hit:
                        a, b = last, t
                        for k in range(5):
                            m = .5*(a+b)
                            for c in range(3): p[c] = o[c]+d[c]*m
                            hz = math.hypot(p[0], p[1]); z = p[2]+R; r = math.sqrt(hz*hz+z*z); f = R*math.atan2(hz, z)/hz if hz > 1 else 1.
                            if r-R-height(Hm, p[0]*f, p[1]*f, t*tol) < 0: b = m
                            else: a = m
                        t = b
            if hit:
                t1 = t
                for c in range(3): p[c] = o[c]+d[c]*t
                hz = math.hypot(p[0], p[1]); z = p[2]+R; r = math.sqrt(hz*hz+z*z); f = R*math.atan2(hz, z)/hz if hz > 1 else 1.
                X, Y = p[0]*f, p[1]*f; fp = t/foc; n0, n1, n2 = p[0]/r, p[1]/r, z/r
                colour(Cm, G, A, X, Y, fp*.8, n0, n1, n2, E2G, C)
                wat = C[3]
                e = max(fp*1.5, .6); nx = ny = 0.
                if abs(X) < 1e6 and abs(Y) < 1e6:
                    nx = -(height(Hm, X+e, Y, fp)-height(Hm, X-e, Y, fp))/(2*e)*(1-wat); ny = -(height(Hm, X, Y+e, fp)-height(Hm, X, Y-e, fp))/(2*e)*(1-wat)
                    # fade photo-baked relief: use gentle slopes at close range
                    k = .55 if fp > 3 else .35; nx *= k; ny *= k
                nn[0], nn[1], nn[2] = n0+nx, n1+ny, n2-(nx*n0+ny*n1); q0 = 1/math.sqrt(nn[0]**2+nn[1]**2+nn[2]**2)
                for c in range(3): nn[c] *= q0
                ns = nn[0]*sun[0]+nn[1]*sun[1]+nn[2]*sun[2]; ng = n0*sun[0]+n1*sun[1]+n2*sun[2]
                sha = 1.
                if alt < 90000 and fp > .05 and ng > 0:       # cast shadows
                    s = fp*3
                    for k in range(26):
                        for c in range(3): q[c] = p[c]+sun[c]*s+(0.6*fp if c == 2 else 0)
                        hz = math.hypot(q[0], q[1]); zz = q[2]+R; rr = math.sqrt(hz*hz+zz*zz); ff = R*math.atan2(hz, zz)/hz if hz > 1 else 1.
                        e = rr-R-height(Hm, q[0]*ff, q[1]*ff, fp)
                        sha = min(sha, max(0., .5+10*e/s))
                        if sha <= 0: break
                        s *= 1.32
                    sha = 1-(1-sha)*(.75 if fp > 2.5 else .3)
                for c in range(3): q[c] = p[c]*(1+8000./R)
                cs = cloudat(Cl, Wc, q, E2G, clear) if alt > 6000 else 0.
                sha *= 1-.65*cs
                q[0], q[1], q[2] = p[0], p[1], p[2]+30; suntr(q, sun, st)
                vx = -(d[0]*n0+d[1]*n1+d[2]*n2); fr = .02+.98*(1-max(vx, 0.))**5
                # sun glint, roughness shrinking with range
                h0, h1, h2 = sun[0]-d[0], sun[1]-d[1], sun[2]-d[2]; hl = 1/math.sqrt(h0*h0+h1*h1+h2*h2)
                wk = .022*min(1., max(0., (40-fp)/30)); w1 = wk*(wrap(Wv, X/911, Y/911)+.5*wrap(Wv, X/3700, Y/3100)); w2 = wk*(wrap(Wv, X/797+.3, Y/797)+.5*wrap(Wv, X/3300, Y/2900+.4))
                nh = max(1e-3, (h0*(n0+w1)+h1*(n1+w2)+h2*n2)*hl); s2 = .018 if fp > 200 else .010
                gl = math.exp((1-1/(nh*nh))/s2)/(4*math.pi*s2*nh**4)*fr*1.3 if ng > 0 else 0.
                dl = max(0., ns)*sha; amb = .10*smooths(-.08, .4, ng); lim = smooths(-.02, .08, ng)
                nl = 0.
                if ng < .1 and fp > 800:
                    g0_ = E2G[0, 0]*n0+E2G[0, 1]*n1+E2G[0, 2]*n2; g1_ = E2G[1, 0]*n0+E2G[1, 1]*n1+E2G[1, 2]*n2; g2_ = E2G[2, 0]*n0+E2G[2, 1]*n1+E2G[2, 2]*n2
                    nl = bil1(Ni, (math.atan2(g1_, g0_)/(2*math.pi)+.5)*4096, (.5-math.asin(g2_)/math.pi)*2048)*smooths(.08, -.08, ng)*(1-cs*.8)
                    nl = max(0., nl-.006)*9
                det = 1.
                if fp < .16 and wat < .5: det = max(.35, 1+min(1., (.16-fp)/.08)*(.20*wrap(Wv, X/83, Y/83)+.13*wrap(Wv, X/31, Y/31+.3)))
                if fp < .9 and wat < .5:      # foliage: an overhead photo smears down steep crowns, so break it up with height-varying leaf clumps
                    zz = r-R; e = max(fp*1.5, .5); gx = height(Hm, X+e, Y, fp)-height(Hm, X-e, Y, fp); gy = height(Hm, X, Y+e, fp)-height(Hm, X, Y-e, fp); sl = math.hypot(gx, gy)/(2*e)
                    kf = smooths(.5, 1.6, sl)*smooths(.9, .35, fp)*smooths(.0, .25, (C[1]-C[2])/(C[1]+C[2]+1e-4))
                    if kf > 0:
                        m = .62*(X-Y); q1 = wrap(Wv, X/37+.13*zz/9, zz/37+Y/90); q2 = wrap(Wv, Y/37-.11*zz/9, zz/37+X/90+.5); w = abs(gx)/(abs(gx)+abs(gy)+1e-6); nz = q2*w+q1*(1-w)
                        nf = wrap(Wv, m/11, zz/11); det *= (1-kf)+kf*max(.18, min(2.6, math.exp(.62*nz+.42*nf*smooths(.35, .1, fp))))*1.05
                sk = (.35, .55, 1.)
                for c in range(3):
                    acc[c] = C[c]*det*(3.1*dl*st[c]*lim+amb*(.8+.35*sk[c]))+wat*gl*st[c]*sha*2.2+wat*fr*amb*sk[c]*2.
                acc[0] += nl*1.; acc[1] += nl*.62; acc[2] += nl*.28
            # --- cloud shell(s)
            ca = 0.
            if alt > 4000:
                for sgn in range(2):
                    k0, k1 = sph(o, d, 0., 0., -R, R+8000.); tc = k0 if sgn == 1 else k1
                    if k0 > 1e29 or tc < 0 or (hit and tc > t1): continue
                    if sgn == 0 and alt > 8000: continue
                    for c in range(3): p[c] = o[c]+d[c]*tc
                    a = cloudat(Cl, Wc, p, E2G, clear)
                    if a <= .003: continue
                    z = p[2]+R; r = math.sqrt(p[0]**2+p[1]**2+z*z); ng = (p[0]*sun[0]+p[1]*sun[1]+z*sun[2])/r
                    for c in range(3): q[c] = p[c]+sun[c]*14000
                    a2 = cloudat(Cl, Wc, q, E2G, clear); lit = (.42+.58*max(0., min(1., .62+(a-a2)*1.5)))*max(0., ng)**.8*smooths(-.03, .1, ng)
                    suntr(p, sun, st); op = 1-math.exp(-3.2*a**1.25)
                    if hit and tc > t1*.0: ca = 1-(1-ca)*(1-op)
                    for c in range(3): acc[c] = acc[c]*(1-op)+op*(1.75*lit*st[c]+.03*smooths(-.1, .3, ng))
            atmos(o, d, t0, t1, sun, L, T, .5)
            for c in range(3): img[j, i, c] = (acc[c]*T[c]+L[c])*near
            alpha[j, i] = max(ca, 1. if hit else 1-T[2])
    return img, alpha
@njit(fastmath=True, cache=True, inline='always')
def smooths(a, b, x):
    t = min(1., max(0., (x-a)/(b-a))); return t*t*(3-2*t)

def camera(f):
    """Camera position / target / fov. d falls exponentially, ~1 e-fold per second."""
    s = f/(NF-1)
    e = np.interp(s, [0, .10, 1], [0, .055, 1]); e = s + .035*math.sin(2*math.pi*s)*0
    d = math.exp(math.log(3.4e8)+(math.log(38.)-math.log(3.4e8))*(s+.05*(s*s-s)))
    ld = math.log10(d)
    el = np.interp(ld, [1.6, 2.2, 3.0, 4.2, 5.2, 6.2, 7.2, 8.5], [74, 48, 34, 31, 42, 58, 47, 40])
    az = np.interp(ld, [1.6, 3.0, 4.2, 5.2, 6.4, 7.2, 8.5], [262, 246, 236, 222, 235, 285, 300])
    return d, math.radians(el), math.radians(az)
_c = np.array([camera(f) for f in range(NF)])
from scipy.ndimage import gaussian_filter1d
_c[:, 1] = gaussian_filter1d(_c[:, 1], 14, mode='nearest'); _c[:, 2] = gaussian_filter1d(_c[:, 2], 14, mode='nearest')
def cam(f):
    f0 = min(int(f), NF-2); d, el, az = _c[f0]+(_c[f0+1]-_c[f0])*(f-f0)
    tgt = np.array([0, 0, GZ]); dr = np.array([math.sin(az)*math.cos(el), math.cos(az)*math.cos(el), math.sin(el)]); pos = tgt+d*dr
    # far away: aim at the globe's centre, then hand over to the target
    w = float(smooth(6.6, 7.7, math.log10(d))); aim = tgt*(1-w)+w*np.array([0, 0, -R])
    return pos, aim, d
if __name__ == "__main__":
    Hm = np.load(f"{DATA}/clip_h.npy")
    C0 = np.load(f"{DATA}/clip_rgb.npy")
    C1 = np.zeros_like(C0)                                  # half-res mip sharing one array shape
    for l in range(7): C1[l, :2048, :2048] = cv2.resize(C0[l], (2048, 2048), interpolation=cv2.INTER_AREA)
    for l in range(7): C1[l, 2048, :] = C1[l, 2047, :]; C1[l, :, 2048] = C1[l, :, 2047]
    Cm = (C0, C1); G = np.load(f"{DATA}/glob.npy"); A = np.load(f"{DATA}/ausr.npy"); Cl = np.load(f"{DATA}/cloud.npy"); Ni = np.load(f"{DATA}/night.npy")
    Nz = fbm2(1024, 3.2, 5); Wv = fbm2(2048, 1.7, 9); Wc = fbm2(2048, 2.75, 21); Mo = tex(f"{NPM}/astraeus/package/src/assets/textures/moon-lroc-2k.jpg")
    # Moon sits beside the early flight path
    p0, a0, _ = cam(8); p1, a1, _ = cam(44); B = look(p1, a1, (0, 0, 1)); mc = p1+B[2]*3.0e6-B[0]*5.2e6-B[1]*.7e6
    mb = look(mc, p0); Mb = np.array([-mb[2], mb[0], mb[1]])@np.eye(3)
    if len(sys.argv) > 4: jobs = [float(x) for x in sys.argv[4].split(',')]
    else: jobs = frames("earth", NF)
    from sky import draw_stars
    for f in jobs:
        t0 = __import__('time').time(); acc = 0; al = 0; S = 32 if 22 <= f <= 48 else 2 if SCALE == 1 else 1      # the Moon rushes past: many shutter samples
        for k in range(S):
            pos, aim, d = cam(f+((k+.5)/S-.5)*.5*(S > 1)); M = look(pos, aim, (0, 0, 1) if d < 3e9 else (0, 1, 0)); foc = W/2/math.tan(math.radians(29))
            clear = 1.
            im, a = render(W, H, pos, M, foc, SUN, Hm, Cm, G, A, Cl, Nz, Wv, Wc, Ni, E2G, clear, Mo, mc, Mb, f*7.1, .25*(-1)**k*(S > 1), (((k*5) % S+.5)/S-.5)*(S > 1), 1+.75*(1-float(smooth(2.7, 4.2, math.log10(d)))))
            acc = acc+im/S; al = al+a/S
        vis = float(smooth(5.0, 6.3, math.log10(d)))
        if vis > 0: acc = acc+draw_stars(W, H, foc, M@E2G.T)*vis*(1-np.clip(al, 0, 1))[..., None]
        save("earth", int(f), acc); print(f, f"{d:.3g} m {__import__('time').time()-t0:.1f}s", flush=True)
