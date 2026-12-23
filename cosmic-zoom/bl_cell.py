"""Inside a leaf mesophyll cell: chloroplasts with grana, mitochondria, ER, vesicles -> nuclear pore. Units ~ micrometres."""
from bl_common import *
NF = 144
s, cam = reset(8, res=.52); rng = np.random.default_rng(7); random.seed(2); world((.16, .42, .26), (.10, .30, .22), (.05, .12, .16), 1.5)
def org(name, col, sss=.5, rough=.35, bump=(6, .15), emit=0., rad=(.6, .5, .3), alpha=1.):
    m, t, b = mat(name, col, rough, Subsurface_Weight=0., Coat_Weight=.35, Coat_Roughness=.18, Emission_Strength=emit); b.inputs["Emission Color"].default_value = (*col, 1); n = NT(t)
    g = n.n("TexCoord"); nz = n.n("TexNoise"); n.link(g.outputs["Object"], nz.inputs[0]); nz.inputs["Scale"].default_value = bump[0]; nz.inputs["Detail"].default_value = 2; bp = n.n("Bump"); bp.inputs["Strength"].default_value = bump[1]; bp.inputs["Distance"].default_value = .1; n.link(nz.outputs[0], bp.inputs["Height"]); n.link(bp.outputs[0], b.inputs["Normal"])
    c = n.ramp(nz.outputs[0], [(.3, tuple(np.array(col)*.55)), (.7, tuple(np.minimum(1, np.array(col)*1.35)))]); n.link(c, b.inputs["Base Color"])
    # fresnel rim glow = back-scattered light in a wet, translucent body
    lw = n.n("LayerWeight", .35); em = n.n("Emission", tuple([*np.minimum(1, np.array(col)*1.6+.05), 1]), 1.); r = n.n("Math", lw.outputs["Facing"], 2.2, operation='POWER'); rr = n.n("Math", r.outputs[0], .75, operation='MULTIPLY'); n.link(rr.outputs[0], em.inputs[1]); ad = n.n("AddShader", b.outputs[0], em.outputs[0]); last = ad
    if alpha < 1: tp = n.n("BsdfTransparent"); fc = n.n("MapRange", lw.outputs["Facing"], 0., 1., alpha, 1.); last = n.n("MixShader", fc.outputs[0], tp.outputs[0], ad.outputs[0])
    n.link(last.outputs[0], t.nodes["Material Output"].inputs[0]); return m
CH = org("chl", (.045, .30, .03), bump=(2.2, .25), alpha=.45); GR = org("grana", (.02, .20, .015), bump=(5, .1), emit=.05); MI = org("mito", (.70, .22, .07), bump=(3.5, .5)); VE = org("ves", (.75, .60, .25), bump=(8, .1)); ER = org("er", (.20, .34, .62), bump=(9, .2), alpha=.6); NU = org("nuc", (.42, .24, .66), bump=(9, .5), rough=.45); PO = org("pore", (.92, .50, .62), bump=(3, .8), rough=.45); RI = org("ribo", (.9, .75, .45)); MB = org("wall", (.10, .34, .10), bump=(1.2, .6))
FI = org("fil", (.35, .62, .55), bump=(9, .1))
# bounding cell wall
w = ico("wall", 1, 6, MB); w.scale = (42, 30, 26); w.data.flip_normals(); link(w)
NC, NR = Vector((17, 0, 0)), 7.5
def place(o, p, sc=1., rot=None): o.location = p; o.scale = (sc,)*3 if np.isscalar(sc) else sc; o.rotation_euler = rot if rot is not None else rng.uniform(0, 6.28, 3); return link(o)
# chloroplasts lining the wall (cyclosis) + a few near the flight path
ch = ico("chl", 1, 5, CH); disk = tube("gr", [(0, 0, -.5), (0, 0, .5)], 1, GR); bpy.context.collection.objects.link(disk)
bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=28, radius1=.34, radius2=.34, depth=.10); bmesh.ops.bevel(bm, geom=bm.edges[:], offset=.03, segments=2); me = bpy.data.meshes.new("disc"); bm.to_mesh(me); bm.free(); me.materials.append(GR); me.shade_smooth(); bpy.data.objects.remove(disk)
P = []; path = lambda x: 0*x
while len(P) < 74:
    d = rng.normal(size=3); d /= np.linalg.norm(d); p = d*np.array([36, 24.5, 20.5])*rng.uniform(.86, 1.); near = math.hypot(p[1], p[2]) < 6.5
    if (p[0] < 30 and near) or any(np.linalg.norm(p-q) < 6.2 for q in P): continue
    P.append(p)
P += [np.array(q) for q in ((-15, 5.4, -2.6), (-6, -5.6, 2.2), (2, 5.0, 3.8), (-1, -3.8, -5.2), (-24, -5.8, -2.))]
for k, p in enumerate(P):
    r = rng.uniform(0, 6.28, 3); M = Matrix.Translation(p)@Matrix.Rotation(r[0], 4, 'X')@Matrix.Rotation(r[1], 4, 'Y')@Matrix.Rotation(r[2], 4, 'Z'); o = bpy.data.objects.new("c", ch.data); o.matrix_world = M@Matrix.Diagonal((3.1, 2.3, 1.35, 1)); link(o)
    for q in range(34 if k >= 74 or math.hypot(p[1], p[2]) < 16 else 14):
        a = rng.uniform(0, 6.28); rr = math.sqrt(rng.random())*.80; c = Vector((rr*3.1*math.cos(a), rr*2.3*math.sin(a), 0)); h = int(5*(1-rr*rr)+3)
        for z in range(h):
            g = bpy.data.objects.new("g", me); g.matrix_world = M@Matrix.Translation(c+Vector((0, 0, (z-h/2)*.135))); link(g)
# mitochondria
mt = []
for k in range(46):
    while True:
        p = rng.uniform(-1, 1, 3)*[32, 19, 16]
        if math.hypot(p[1], p[2]) > 3.6 and (Vector(p)-NC).length > 9.5: break
    n = 24; t = np.linspace(-1, 1, n); L = rng.uniform(1., 2.6); a = rng.uniform(0, 6.28, 3); q = np.c_[t*L, .5*np.sin(t*2+a[0]), .4*np.cos(t*2.4+a[1])]; o = tube("m", q, .52, MI, 6); o.data.use_fill_caps = True; o.data.splines[0].points.foreach_set("radius", np.sqrt(np.clip(1-t**4*.98, .02, 1))); o.location = p; o.rotation_euler = a; link(o)
# ER cisternae: closed collars around the nucleus with a wavy, staggered front rim
for k in range(5):
    V, F = [], []; R = NR+1.1+k*.62; nu, nv = 180, 60; a0 = k*.5
    for j in range(nv+1):
        for i in range(nu+1):
            ph = a0+2*math.pi*(i % nu)/nu; t0 = .56+.07*(k % 3)+.11*math.sin(2*ph+k*1.7)+.05*math.sin(5*ph+k*2.9); th = t0+(1.9-t0)*j/nv; r = R+.22*math.sin(ph*7+k)+.18*math.sin(th*11+ph*3+k*2); V.append((NC.x-r*math.cos(th)*1., NC.y+r*math.sin(th)*math.cos(ph), NC.z+r*math.sin(th)*math.sin(ph)))
    for j in range(nv):
        for i in range(nu): a = j*(nu+1)+i; F.append((a, a+1, a+nu+2, a+nu+1))
    o = mesh("er", V, F, ER); link(o)
    rb = ico("rb", .07, 1, RI)
    for q in rng.integers(0, 3731, 260)*len(V)//3731: r = bpy.data.objects.new("r", rb.data); r.location = Vector(V[q])*1.0+(Vector(V[q])-NC).normalized()*.07; link(r)
# vesicles, ribosomes adrift, cytoskeleton
vs, rb = ico("v", 1, 3, VE), ico("r", 1, 1, RI)
for k in range(150):
    p = rng.uniform(-1, 1, 3)*[34, 20, 17]
    if math.hypot(p[1], p[2]) < 1.6 or (Vector(p)-NC).length < 9: continue
    o = bpy.data.objects.new("v", vs.data); place(o, p, float(rng.uniform(.18, .55)))
for k in range(2600):
    p = rng.uniform(-1, 1, 3)*[32, 9, 8]
    if math.hypot(p[1], p[2]) < .5 or (Vector(p)-NC).length < NR+.5: continue
    o = bpy.data.objects.new("r", rb.data); place(o, p, float(rng.uniform(.035, .075)))
for k in range(46):
    a, b = rng.uniform(-1, 1, (2, 3))*[36, 22, 18]; t = np.linspace(0, 1, 40)[:, None]; q = a*(1-t)+b*t; q += np.sin(t*rng.uniform(3, 8)+rng.uniform(0, 6, 3))*.9
    if np.hypot(q[:, 1], q[:, 2]).min() > 1.3 and np.linalg.norm(q-np.array(NC), axis=1).min() > 8.5: link(tube("f", q, .06, FI, 2))
# nucleus with real holes at the pores: sculpt pits into a dense sphere around the target pore
AX = Vector((-1, 0, 0)); n = 260; pd = []
for i in range(900):
    z = 1-2*(i+.5)/900; r = math.sqrt(1-z*z); a = i*2.39996; pd.append((r*math.cos(a), r*math.sin(a), z))
pd = np.array(pd); i0 = np.argmax(pd@np.array(AX)); R3 = Vector(pd[i0]).rotation_difference(AX).to_matrix(); pd = pd@np.array(R3).T
from scipy.spatial import cKDTree
nb = ico("nucleus", 1, 8, NU); co = np.empty(len(nb.data.vertices)*3, np.float32); nb.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3); d, _ = cKDTree(pd).query(co); d *= NR; f = NR+.02*np.exp(-((d-.20)/.05)**2)-.35*smooth(.15, .10, d); nb.data.vertices.foreach_set("co", (co*f[:, None]).ravel()); nb.data.update(); nb.location = NC; link(nb)
sub = ico("sb", .045, 4, PO); _c = np.array([v.co for v in sub.data.vertices])/.045; _n = sum(np.sin(_c@rng.normal(0, 3.2, 3)+rng.uniform(0, 6)) for _ in range(12)); sub.data.vertices.foreach_set("co", (_c*.047*(1+.075*_n)[:, None]).ravel())
for p in pd[(pd@np.array(AX)) > .15]:
    q = Vector(p); t = q.orthogonal().normalized(); b = q.cross(t)
    for ring, (rr, h, sz) in enumerate(((.172, .022, 1.05), (.142, .052, .72), (.122, -.02, .85), (.150, -.05, .9))):
        for k in range(8): a = k*math.pi/4+ring*.39; o = bpy.data.objects.new("s", sub.data); o.location = NC+q*(NR+h)+(t*math.cos(a)+b*math.sin(a))*rr; o.scale = (sz,)*3; o.rotation_euler = (k, ring*2., k*.7); link(o)
light('AREA', (-20, 14, 20), 9000, (1., .95, .75), 14, (0, 0, 0)); light('AREA', (6, -18, 16), 6500, (.45, .9, 1.), 10, (10, 0, 0)); light('AREA', (8, 14, -16), 5000, (1., .45, .75), 9, NC); light('POINT', (24, 0, 0), 60, (1, .6, .9), .1)
hl = light('POINT', (0, 0, 0), 300, (1., .95, .85), .6)
# depth haze via mist-like camera-ray fog: cheap absorption in the compositor stage -> use Z in post
s.view_layers[0].use_pass_mist = False
cam.data.clip_start = .002; tgt = NC+AX*NR
def setup(i):
    u = i/(NF-1); ld = np.interp(u, [0, .14, .45, .72, 1], [math.log(44), math.log(35), math.log(13), math.log(2.6), math.log(.07)]); d = math.exp(ld); x = tgt.x-d
    sw = smooth(math.log(.4), math.log(16), ld); p = Vector((x, .95*math.sin(u*7)*sw, .8*math.cos(u*6)*sw)); T = Vector((tgt.x+2, 1.2*math.sin(u*5+1)*sw, .6*sw*math.sin(u*4)))
    aim(cam, p, T, focus=max(.08, min(d, 9*(1-u)+d*u)), fstop=float(np.interp(ld, [math.log(.07), math.log(1), math.log(9)], [60, 12, 3.2])), roll=.5*(u-.5)); hl.location = p+Vector((-.3*0-.2*min(d, 4), .35*min(d, 4), .5*min(d, 4))); hl.data.energy = 60*min(d, 4)**2+.05*0+30*min(d, .3)**2; hl.data.shadow_soft_size = .15*min(d, 4)
if __name__ == "__main__": run("cell", NF, setup)
