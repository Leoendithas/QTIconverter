"""Garden foliage -> one dew-covered leaf -> its living surface -> into a stoma. Units: 1 = 1 cm."""
from bl_common import *
from scipy.spatial import cKDTree
NF = 168
s, cam = reset(8); rng = np.random.default_rng(3); random.seed(3)
# --- sky + sun
world((.16, .36, .85), (.85, .92, 1.), (.05, .09, .03), 1.5)
light('SUN', (4, 5, 9), 7.5, (1., .93, .82), .012)
# --- leaf blade with procedural venation
def veins(n=2048):
    """Leaf-space vein height/colour map: midrib, curved secondaries, then a Voronoi reticulum."""
    y, x = np.mgrid[0:1:n*1j, -.5:.5:n*1j]; ax = np.abs(x); v = np.exp(-(ax/.006)**2)*1.3*(1-.55*y)
    t = (y-ax*.62-.10*np.sin(ax*3.1))*11; d = np.abs(t-np.round(t))/11; v = np.maximum(v, .85*np.exp(-(d/(.0035*(1.25-ax*1.8).clip(.3)))**2)*(ax < .49))
    out = [v]
    for k, (pts, wd, am) in enumerate(((1500, .0016, .42), (9000, .0008, .24))):
        p = rng.uniform(0, 1, (pts, 2)); q, i = cKDTree(p).query(np.c_[(x+.5).ravel(), y.ravel()], 2, workers=4); out.append(am*np.exp(-((q[:, 1]-q[:, 0])/wd/1.6)**2).reshape(n, n))
    return np.max(out, 0).astype(np.float32)
def image(name, a, color=False):
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, float_buffer=True, is_data=not color); b = np.ones((h, w, 4), np.float32); b[..., :3] = a if a.ndim == 3 else a[..., None]; im.pixels.foreach_set(b.ravel()); im.pack(); return im
import cv2; VN = image("veins", cv2.GaussianBlur(veins(4096), (0, 0), 2.2))
def leafmat(name, hue, trans):
    m, t, b = mat(name, rough=.34, Specular_IOR_Level=.5, Coat_Weight=.25, Coat_Roughness=.2); n = NT(t); uv = n.n("UVMap", uv_map="uv"); tx = n.n("TexImage"); tx.image = VN; n.link(uv.outputs[0], tx.inputs[0]); tx.interpolation = 'Cubic'; oi = n.n("ObjectInfo")
    ns = n.n("TexNoise", uv.outputs[0]); ns.inputs["Scale"].default_value = 7; ns.inputs["Detail"].default_value = 6
    c = n.ramp(ns.outputs[0], [(.3, tuple(np.array(hue)*.65)), (.7, tuple(np.array(hue)*1.25))]); vary = n.n("HueSaturation", None, None, None, None, c); mr = n.n("MapRange", oi.outputs["Random"], 0., 1., .47, .52); n.link(mr.outputs[0], vary.inputs[0]); mv = n.n("MapRange", oi.outputs["Random"], 0., 1., .6, 1.25); n.link(mv.outputs[0], vary.inputs[2])
    mx = n.n("MixRGB", tx.outputs[0], vary.outputs[0], (.36, .52, .14, 1)); n.link(mx.outputs[0], b.inputs["Base Color"])
    bp = n.n("Bump"); bp.inputs["Strength"].default_value = .35; bp.inputs["Distance"].default_value = .02; bp.invert = True; n.link(tx.outputs[0], bp.inputs["Height"]); n.link(bp.outputs[0], b.inputs["Normal"])
    if name == "hero":
        oc = n.n("NewGeometry"); vo = n.n("TexVoronoi", feature='DISTANCE_TO_EDGE'); n.link(oc.outputs[0], vo.inputs["Vector"]); vo.inputs["Scale"].default_value = 215; vk = n.n("Value"); vk.name = "micro"
        e = n.n("MapRange", vo.outputs[0], 0., .12, 0., 1.); b2 = n.n("Bump"); n.link(vk.outputs[0], b2.inputs["Strength"]); b2.inputs["Distance"].default_value = .0016; n.link(e.outputs[0], b2.inputs["Height"]); n.link(bp.outputs[0], b2.inputs["Normal"]); n.link(b2.outputs[0], b.inputs["Normal"])
        dk = n.n("Math", n.n("Math", 1., e.outputs[0], operation='SUBTRACT').outputs[0], vk.outputs[0], operation='MULTIPLY'); m3 = n.n("MixRGB", dk.outputs[0], mx.outputs[0], (.012, .05, .006, 1)); n.link(m3.outputs[0], b.inputs["Base Color"])
    tr = n.n("BsdfTranslucent"); tc = n.n("MixRGB", tx.outputs[0], (*trans, 1), (.10, .16, .02, 1)); n.link(tc.outputs[0], tr.inputs[0]); mix = n.n("MixShader", .36, b.outputs[0], tr.outputs[0]); n.link(mix.outputs[0], t.nodes["Material Output"].inputs[0]); return m
def leaf(name, L, Wd, m, nu=36, nv=60, cup=.25, droop=.35, serr=.012):
    V, F, U = [], [], []
    for j in range(nv+1):
        y = j/nv; hw = Wd*.5*(math.sin(math.pi*y**.80)**.85)*(1-.18*y)+.004
        for i in range(nu+1):
            x = i/nu*2-1; w = hw*(1+serr*abs(x)**6*(abs((y*26) % 1-.35)*2.2)); X = x*w; z = cup*abs(X)**1.4*.55-droop*L*.18*y*y+.02*L*math.sin(y*19+abs(x)*3)*abs(x)*.35; V.append((X, y*L, z)); U.append((.5+X/L*1.0 if False else .5+x*.5*hw/(Wd*.5)*.98, y))
    for j in range(nv):
        for i in range(nu): a = j*(nu+1)+i; F.append((a, a+1, a+nu+2, a+nu+1))
    return mesh(name, V, F, m, uv=U)
G1, G2 = leafmat("leafA", (.055, .125, .012), (.30, .42, .02)), leafmat("leafB", (.085, .155, .014), (.38, .46, .04))
srcs = bpy.data.collections.new("src"); kinds = [leaf(f"k{i}", 6, w, m, 18, 30, cup=c, droop=d) for i, (w, m, c, d) in enumerate(((3.2, G1, .3, .4), (3.6, G2, .2, .7), (2.8, G1, .45, .2)))]
# --- shrub canopy: spiral-phyllotaxis shoots scattered over a rolling surface
def shoot(p, up, n, size):
    up = Vector(up).normalized(); t = up.orthogonal().normalized(); bt = up.cross(t)
    for k in range(n):
        a = k*2.39996+p[0]; el = .15+1.05*(k/n)**1.4; d = (t*math.cos(a)+bt*math.sin(a))*math.cos(el)+up*math.sin(el); o = bpy.data.objects.new("lf", kinds[(k+int(p[0]*7)) % 3].data); sc = size*(1.05-.6*(k/n))*random.uniform(.85, 1.1); z = (up-d*up.dot(d)).normalized(); x = d.cross(z)
        base = Vector(p)+up*(k*.13*size-1); M = Matrix(((x.x, d.x, z.x), (x.y, d.y, z.y), (x.z, d.z, z.z)))@Matrix.Rotation(random.uniform(-.25, .25), 3, 'Y'); o.matrix_world = Matrix.Translation(base)@M.to_4x4()@Matrix.Scale(sc, 4); link(o)
hf = lambda x, y: 9*math.sin(x*.021+.4)*math.cos(y*.017)+5*math.sin(x*.05+y*.043)-.00035*(x*x+y*y)
P = []
while len(P) < 1900:
    q = rng.uniform(-125, 125, 2)*np.array([1.7, 1.05]); r = math.hypot(*q)
    if r < 7.5: continue
    if all((q[0]-a)**2+(q[1]-b)**2 > 13 for a, b in P): P.append(q)
    elif rng.random() < .01: P.append(q)
for q in P: shoot((q[0], q[1], hf(*q)-6), (rng.normal(0, .28), rng.normal(0, .28), 1), 10, rng.uniform(.8, 1.5))
gd, gt, gb = mat("under", (.03, .07, .012), .9); g = mesh("under", [(-400, -400, -26), (400, -400, -26), (400, 400, -26), (-400, 400, -26)], [(0, 1, 2, 3)], gd); link(g)
# --- hero leaf, hi-res, flat-ish at the target point (origin)
def flower(c, r, col):
    pm, t, b = mat("petal", col, .5, Subsurface_Weight=.3, Subsurface_Radius=(.3, .1, .1), Subsurface_Scale=.3)
    for ring, (n, R, el) in enumerate(((9, 1., .25), (8, .78, .6), (6, .52, .95), (4, .3, 1.25))):
        for k in range(n):
            a = k*2*math.pi/n+ring*.4; V, F = [], []
            for j in range(9):
                for i in range(9):
                    u, v = i/4-1, j/8; w = .62*r*R*math.sin(math.pi*min(1, v*.62+.12)); z = .35*r*R*(u*u*.35+v**3*-.25); V.append((u*w, v*r*R, z))
            for j in range(8):
                for i in range(8): q = j*9+i; F.append((q, q+1, q+10, q+9))
            o = mesh("pt", V, F, pm); o.matrix_world = Matrix.Translation(c)@Matrix.Rotation(a, 4, 'Z')@Matrix.Rotation(el, 4, 'X'); link(o)
for c, col in (((-34, 22, 10), (.72, .05, .10)), ((29, 30, 7), (.80, .10, .16)), ((-14, -30, 9), (.75, .07, .12)), ((48, -14, 5), (.78, .3, .32)), ((-62, -8, 6), (.7, .05, .1)), ((12, 52, 8), (.75, .08, .13))): flower(Vector(c), 4.6, col)
HL = leafmat("hero", (.080, .155, .012), (.36, .46, .02)); hero = leaf("hero", 17, 9.5, HL, 90, 150, cup=.10, droop=.0, serr=.02); hero.location = (-1.75, -8.1, 0); hero.rotation_euler = (.0, .0, .03); link(hero)
dg = bpy.context.evaluated_depsgraph_get(); dg.update(); hit = s.ray_cast(dg, (0, 0, 5), (0, 0, -1)); Z0 = hit[1].z; NRM = hit[2]; print("surface", hit[:3])
# --- microscopic epidermis patch: jigsaw cells + stomata (scale: 1 cell ~ 50 um = .005 cm)
def epidermis(n=6000, half=.16, res=1900):
    rg = np.random.default_rng(5); p = [np.zeros(2)]
    while len(p) < n:
        c = rg.uniform(-half*1.05, half*1.05, (4000, 2)); a = np.vstack([p, c]); 
        for _ in range(12):   # Lloyd-like relaxation by nearest-neighbour repulsion
            q, i = cKDTree(a).query(a, 7); v = a[:, None]-a[i[:, 1:]]; a[1:] += (v/np.maximum(q[:, 1:, None], 1e-6)*np.clip(.0052-q[:, 1:, None], 0, None)*.25).sum(1)[1:]
        p = list(a); n = 0
    p = np.array(p); n = len(p); t_ = np.linspace(-1, 1, res); g = half*(.33*t_+.67*t_**3); X, Y = np.meshgrid(g, g); w = 4*math.pi*2/half
    lob = lambda sd: (lambda a: cv2.remap((.00085*a/a.std()).astype(np.float32), ((X/half+1)/2*2399).astype(np.float32), ((Y/half+1)/2*2399).astype(np.float32), cv2.INTER_CUBIC))(cv2.GaussianBlur(np.random.default_rng(sd).standard_normal((2400, 2400)), (0, 0), .00050/(2*half/2400)))
    wx, wy = lob(1), lob(2)
    k = smooth(.0035, .008, np.hypot(X, Y)); st = [np.zeros(2)]+[p[i] for i in rg.permutation(n)[:110] if np.hypot(*p[i]) > .02]
    kk = np.ones_like(X)
    for q in st: kk *= smooth(.003, .007, np.hypot(X-q[0], Y-q[1]))
    d, ix = cKDTree(p).query(np.c_[(X+wx*kk).ravel(), (Y+wy*kk).ravel()], 2); e = (d[:, 1]-d[:, 0]).reshape(X.shape); z = .0016*np.clip(e/.0040, 0, 1)**.42; hue = (np.sin(ix[:, 0]*12.9898)*43758.5 % 1).reshape(X.shape); aa = []
    for n_, q in enumerate(st):
        a = 0. if n_ == 0 else rg.uniform(0, 3.14); aa.append(a); u, v = (X-q[0])*math.cos(a)+(Y-q[1])*math.sin(a), -(X-q[0])*math.sin(a)+(Y-q[1])*math.cos(a); E = np.sqrt((u/.0036)**2+(v/.0026)**2)
        ring = np.exp(-((E-.68)/.26)**2)*.0019; pore = np.sqrt((u/.0021)**2+(v/.00085)**2); m = smooth(1.45, 1.05, E); z = z*(1-m)+m*(ring-.0060*smooth(1.25, .55, pore)); hue = hue*(1-m)+m*(2+smooth(1.2, .8, pore))
    return g, z, hue
g_, z_, hu = epidermis(); nr = len(g_); X, Y = np.meshgrid(g_, g_); Q = np.c_[X.ravel(), Y.ravel(), (z_+.0012).ravel()]
I = np.arange(nr*nr).reshape(nr, nr); FF = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4)
em, t, b = mat("epi", (.1, .3, .04), .4, Subsurface_Weight=.0, Coat_Weight=.4, Coat_Roughness=.15); n = NT(t); at = n.n("Attribute", attribute_name="hue"); c = n.ramp(n.n("Math", at.outputs["Fac"], 3., operation='DIVIDE').outputs[0], [(0, (.07, .25, .025)), (.33, (.16, .42, .05)), (.66, (.24, .50, .08)), (.95, (.02, .06, .01))]); n.link(c, b.inputs["Base Color"])
nz = n.n("TexNoise"); nz.inputs["Scale"].default_value = 1400; nz.inputs["Detail"].default_value = 4; gc = n.n("NewGeometry"); n.link(gc.outputs[0], nz.inputs[0]); bp = n.n("Bump"); bp.inputs["Strength"].default_value = .25; bp.inputs["Distance"].default_value = .0004; n.link(nz.outputs[0], bp.inputs["Height"]); n.link(bp.outputs[0], b.inputs["Normal"])
tr = n.n("BsdfTranslucent"); n.link(c, tr.inputs[0]); mx = n.n("MixShader", .3, b.outputs[0], tr.outputs[0]); fade = n.n("Value"); fade.name = "fade"; tp = n.n("BsdfTransparent"); ra = n.n("Attribute", attribute_name="edge"); al = n.n("Math", ra.outputs["Fac"], fade.outputs[0], operation='MULTIPLY'); m2 = n.n("MixShader", al.outputs[0], tp.outputs[0], mx.outputs[0]); n.link(m2.outputs[0], t.nodes["Material Output"].inputs[0])
epi = mesh("epi", Q, FF, em); a = epi.data.attributes.new("hue", 'FLOAT', 'POINT'); a.data.foreach_set("value", hu.ravel().astype(np.float32)); a = epi.data.attributes.new("edge", 'FLOAT', 'POINT'); a.data.foreach_set("value", smooth(.16, .15, np.maximum(np.abs(X), np.abs(Y))).ravel().astype(np.float32))
R = Vector((0, 0, 1)).rotation_difference(NRM).to_matrix().to_4x4(); epi.matrix_world = Matrix.Translation((0, 0, Z0))@R; link(epi)
# --- dew
wm, t, b = mat("water", (1, 1, 1), .0, Transmission_Weight=1., IOR=1.333); dg.update()
def drop(x, y, r):
    h = s.ray_cast(dg, (x, y, 5), (0, 0, -1))
    if not h[0] or h[4].name != "hero": return
    o = ico("dew", 1, 4 if r > .1 else 3, wm); q = Vector((0, 0, 1)).rotation_difference(h[2]).to_matrix().to_4x4(); o.matrix_world = Matrix.Translation(h[1]+h[2]*r*.42)@q@Matrix.Diagonal((r, r, r*.72, 1)); o.visible_shadow = False; link(o)
used = []
for k in range(420):
    r = float(np.clip(rng.lognormal(-2.9, .75), .018, .46)); q = rng.uniform(-1, 1, 2)*[5.2, 8.5]+[-1.4, .3]
    if math.hypot(*q) < r+.32 or any(math.hypot(q[0]-a, q[1]-b) < r+c+.02 for a, b, c in used): continue
    used.append((*q, r)); drop(q[0], q[1], r)
cam.data.clip_start = 1e-4; cam.data.clip_end = 2000; T = Vector((0, 0, Z0)); UPV = Vector((0, 1, 0))
def setup(i):
    u = i/(NF-1); ld = np.interp(u, [0, .30, .52, .80, 1.], [math.log(250), math.log(24), math.log(4.2), math.log(.055), math.log(.0042)]); d = math.exp(ld)
    el = np.interp(ld, [math.log(.012), math.log(.05), math.log(1), math.log(6), math.log(40), math.log(330)], [89.9, 70, 48, 44, 56, 78]); az = -1.9+.9*(1-u); e = math.radians(el)
    dr = Vector((math.cos(e)*math.cos(az), math.cos(e)*math.sin(az), math.sin(e))); off = Vector((1.2, .9, .1))*smooth(math.log(1.), math.log(20), ld); p = T+dr*d-Vector((0, 0, .003))*smooth(math.log(.02), math.log(.0042), ld)
    aim(cam, p, T+off*.6-NRM*.004*smooth(math.log(.05), math.log(.006), ld), focus=max(d*.995, .0004), fstop=float(np.interp(ld, [math.log(.004), math.log(.05), math.log(1), math.log(6), math.log(60)], [600, 160, 11, 2.2, 1.2])))
    em.node_tree.nodes["fade"].outputs[0].default_value = float(smooth(math.log(.27), math.log(.17), ld)); epi.hide_render = d > .28; hero.hide_render = d < .165
    HL.node_tree.nodes['micro'].outputs[0].default_value = float(smooth(math.log(2.6), math.log(.5), ld))*.8
if __name__ == "__main__": run("leaf", NF, setup)
