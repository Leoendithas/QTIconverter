"""Chromatin -> the double helix (real B-DNA atomic coordinates) -> a single carbon atom. Units: angstrom /10 (nm)."""
from bl_common import *
NF = 156
s, cam = reset(10); rng = np.random.default_rng(5); world((.03, .07, .22), (.04, .05, .17), (.06, .02, .10), 1.2)
at = [(l[12:16].strip(), l[76:78].strip() or l[12:16].strip()[0], l[21], int(l[22:26]), float(l[30:38]), float(l[38:46]), float(l[46:54])) for l in open(f"{DATA}/dna.pdb") if l[:6] in ("ATOM  ", "HETATM")]
X = np.array([a[4:] for a in at])*.1; ch = np.array([a[2] for a in at]); el = np.array([a[1] for a in at]); nm = np.array([a[0] for a in at]); rs = np.array([a[3] for a in at])
c = X.mean(0); u_, _, vt = np.linalg.svd(X-c, full_matrices=False); ax = vt[0]; ex = vt[1]; ey = np.cross(ax, ex); Y = (X-c)@np.stack([ax, ex, ey]).T          # helix axis -> x
Y[:, 0] -= Y[:, 0].min(); L = Y[:, 0].max()+.02; turn = None
# helical repeat: extend the 38-mer end to end (0.338 nm rise, 36 deg/bp in this fibre model)
nbp = 38; rise = L/nbp
ph = {}
def screw(P, k):
    t = np.radians(tw)*nbp*k; R = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]); return P@R.T+np.array([rise*nbp*k, 0, 0])
pA = Y[(nm == "P") & (ch == ch[0])]; an = np.unwrap(np.arctan2(pA[:, 2], pA[:, 1])); tw = np.degrees(np.polyfit(np.arange(len(an)), an, 1)[0]); rise = abs(np.polyfit(np.arange(len(pA)), pA[:, 0], 1)[0]); tw *= np.sign(np.polyfit(np.arange(len(pA)), pA[:, 0], 1)[0]); print("twist", tw, "rise", rise, "atoms", len(Y))
COL = dict(C=(.10, .11, .13), N=(.05, .14, .75), O=(.78, .05, .04), P=(.95, .42, .04)); RAD = dict(C=.17, N=.155, O=.152, P=.18)
def amat(n_, col):
    m, t, b = mat(n_, col, .28, Coat_Weight=.5, Coat_Roughness=.12); n = NT(t); lw = n.n("LayerWeight", .4); em = n.n("Emission", (*np.minimum(1, np.array(col)*1.3+np.array([.05, .08, .16])), 1), 1.); r = n.n("Math", lw.outputs["Facing"], 2.5, operation='POWER'); k = n.n("Math", r.outputs[0], .9, operation='MULTIPLY'); n.link(k.outputs[0], em.inputs[1]); a = n.n("AddShader", b.outputs[0], em.outputs[0]); n.link(a.outputs[0], t.nodes["Material Output"].inputs[0]); return m
MS = {k: amat(k, v) for k, v in COL.items()}
ball = {k: ico(k, RAD[k]*1.0, 4, MS[k]).data for k in COL}
def cloud(P, E, name, sub=False):
    """One mesh-instancer per element: a point cloud whose vertices carry atom spheres."""
    for k in COL:
        q = P[E == k]
        if not len(q): continue
        d = bpy.data.meshes.new(name+k); d.from_pydata([tuple(p) for p in q], [], []); par = link(bpy.data.objects.new(name+k, d)); par.instance_type = 'VERTS'; o = bpy.data.objects.new("b"+k, ball[k]); o.parent = par; link(o)
full = np.concatenate([screw(Y, k) for k in range(-3, 4)]); fe = np.concatenate([el]*7); cloud(full, fe, "main")
# target: a ring carbon well exposed in the major groove near x = 0..rise*nbp
D = rng.normal(size=(1500, 3)); D /= np.linalg.norm(D, axis=1)[:, None]; bestv = -1
for i in np.where((el == "C") & (abs(Y[:, 0]-L*.5) < 3.5))[0]:
    q = full[(np.linalg.norm(full-Y[i], axis=1) < 3.5) & (np.linalg.norm(full-Y[i], axis=1) > 1e-4)]-Y[i]; t = np.clip(q@D.T, 0, None); dist = np.sqrt(np.maximum((q**2).sum(1)[:, None]-t*t, 0)); clr = np.where(t > 0, dist-.05*t, 9).min(0)
    if clr.max() > bestv: bestv = clr.max(); best = i; DR = Vector(D[np.argmax(clr)])
TG = Vector(Y[best]); print("clear", bestv, nm[best], DR)
# neighbouring duplexes + nucleosomes in the background
pm = amat("bb1", (.10, .30, .75)); pm2 = amat("bb2", (.75, .25, .45)); bpM = amat("bp", (.30, .34, .42)); HIS = [amat("h%d" % k, c_) for k, c_ in enumerate(((.60, .16, .40), (.16, .42, .62), (.70, .46, .14), (.28, .55, .30)))]
from scipy.interpolate import CubicSpline
def duplex(P, r=1.0, tk=.16, step=.17, bps=True):
    """Coarse double helix swept along an arbitrary path."""
    P = np.asarray(P); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; cs = CubicSpline(s_, P); q = np.arange(0, s_[-1], step); p = cs(q); T = cs(q, 1); T /= np.linalg.norm(T, axis=1)[:, None]; n_ = np.cross(T[0], [0, .3, 1.]); n_ /= np.linalg.norm(n_); N = [n_]
    for i in range(1, len(q)): v = N[-1]-T[i]*(N[-1]@T[i]); N.append(v/np.linalg.norm(v))
    N = np.array(N); B = np.cross(T, N); a = q/3.4*2*math.pi; h = lambda o: p+r*(N*np.cos(a+o)[:, None]+B*np.sin(a+o)[:, None]); A1, A2 = h(0), h(2.4); link(tube("s1", A1, tk, pm, 3)); link(tube("s2", A2, tk, pm2, 3))
    if bps:
        V, F = [], []
        for i in range(0, len(q), 2):
            u = A2[i]-A1[i]; w = np.cross(u, T[i]); w /= np.linalg.norm(w); w *= .10; z = T[i]*.09; b0 = len(V)
            for e in (A1[i], A2[i]): V += [e+w+z, e-w+z, e-w-z, e+w-z]
            F += [(b0+k, b0+(k+1) % 4, b0+4+(k+1) % 4, b0+4+k) for k in range(4)]
        link(mesh("bp", V, F, bpM, False))
def nucleosome(c_, R):
    t = np.linspace(0, 1.65*2*math.pi, 120); P = np.c_[4.3*np.cos(t), 4.3*np.sin(t), (t/t[-1]-.5)*4.6]@np.array(R)+c_; duplex(P)
    for k in range(8):
        a = k*math.pi/4; o = ico("his", 1.75, 4, HIS[k % 4]); dd = o.data; co = np.array([v.co for v in dd.vertices]); nn = sum(np.sin(co@rng.normal(0, 1.5, 3)+rng.uniform(0, 6)) for _ in range(9)); dd.vertices.foreach_set("co", (co*(1+.045*nn)[:, None]).ravel()); o.location = Vector(np.array([1.75*math.cos(a), 1.75*math.sin(a), 1.1*(-1)**k])@np.array(R)+c_); link(o)
    return P
CV = TG
DRn = np.array(DR); cnt = 0; used = []
while cnt < 54:
    p = np.array(TG)+rng.uniform(-1, 1, 3)*[64, 60, 60]; rel = p-np.array(TG); al = rel@DRn; perp = np.linalg.norm(rel-al*DRn); axd = math.hypot(p[1], p[2])
    if axd < 9 or (al > 0 and perp < 9+al*.05) or any(np.linalg.norm(p-q) < 13 for q in used): continue
    used.append(p); q, _ = np.linalg.qr(rng.normal(size=(3, 3))); E = nucleosome(p, q); cnt += 1
    if cnt > 1:
        a, b = Eold[-1], E[0]; m = (a+b)/2+rng.normal(0, 4, 3); mr = m-np.array(TG); ma = mr@DRn; mp = mr-ma*DRn
        if np.linalg.norm(mp) > 8 and math.hypot(m[1], m[2]) > 7 and np.linalg.norm(a-b) < 60: tt = np.linspace(0, 1, 30)[:, None]; duplex((1-tt)**2*a+2*tt*(1-tt)*m+tt*tt*b)
    Eold = E
k_ = np.array(DR); light('AREA', tuple(np.array(TG)+k_*18+np.array([-12, 8, 10])), 5200, (1., .90, .78), 9, TG); light('AREA', tuple(np.array(TG)+np.array([14, -16, 6])), 3600, (.35, .55, 1.), 9, TG); light('AREA', tuple(np.array(TG)-k_*14+np.array([5, 9, -9])), 5000, (1., .30, .55), 8, TG)
for q in ((40, 25, 30), (-42, -20, 25), (10, 30, -35)): light('POINT', tuple(np.array(TG)+q), 9000, (.5, .6, 1.) if q[0] > 0 else (1., .5, .7), 3)
cam.data.clip_start = .01; upv = Vector((1, .15, .1)); side = DR.cross(Vector((1, 0, 0))).normalized()
def setup(i):
    u = i/(NF-1); ld = np.interp(u, [0, .22, .55, .82, 1], [math.log(44), math.log(22), math.log(6.2), math.log(1.25), math.log(.285)]); d = math.exp(ld); w = smooth(math.log(.7), math.log(14), ld)
    a = 1.15*w*(1-u*.3); dr = (DR*math.cos(a)+side*math.sin(a)*.55+Vector((1, 0, 0))*math.sin(a)*.5*w).normalized(); p = TG+dr*d; T = TG+(Vector((TG.x, 0, 0))-TG)*smooth(math.log(1.2), math.log(8), ld)
    up = (Vector((.35, 0, 0))+side*.95) if True else upv
    aim(cam, p, T, up=up, focus=max(.10, d-.14), fstop=float(np.interp(ld, [math.log(.28), math.log(1.2), math.log(6), math.log(40)], [9., 5., 2.6, 1.8]))/8, roll=.9*(u-1)*w)
    cam.data.dof.aperture_fstop *= 1.0
if __name__ == "__main__": run("dna", NF, setup)
