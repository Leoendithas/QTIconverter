"""Blender (Cycles) helpers for the micro-world scenes."""
import bpy, bmesh, sys, os, math, random, numpy as np
from mathutils import Vector, Matrix
from common import FR, DATA, SCALE, W, H, smooth, fbm2
def reset(samples=24, dof=True, res=2/3):
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; r = s.render; r.engine = 'CYCLES'; c = s.cycles
    c.device = 'CPU'; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = .07; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'
    c.max_bounces = 4; c.diffuse_bounces = 1; c.glossy_bounces = 2; c.transmission_bounces = 4; c.transparent_max_bounces = 6; c.volume_bounces = 0
    c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 6; c.use_fast_gi = True; c.fast_gi_method = 'REPLACE'; c.ao_bounces_render = 1
    k = res if SCALE == 1 else 1; r.resolution_x, r.resolution_y = int(W*k), int(H*k);   # 720p + OIDN, upsampled in the edit
    r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.color_mode = 'RGB'
    r.use_persistent_data = True; s.view_settings.view_transform = 'Standard'; r.use_motion_blur = False
    w = bpy.data.worlds.new("w"); s.world = w; w.light_settings.ao_factor = 1; w.light_settings.distance = 1e4; w.use_nodes = True
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); s.collection.objects.link(cam); s.camera = cam; cam.data.angle = math.radians(58); cam.data.dof.use_dof = dof
    return s, cam
def world(zen, hor, gnd, k=1.):
    n = NT(bpy.context.scene.world.node_tree); g = n.n("TexCoord"); z = n.n("SeparateXYZ", g.outputs["Generated"]); m = n.n("MapRange", z.outputs[2], -1., 1., 0., 1.)
    c = n.ramp(m.outputs[0], [(0, gnd), (.48, gnd), (.53, hor), (1, zen)]); b = n.t.nodes["Background"]; n.link(c, b.inputs[0]); b.inputs[1].default_value = k
def link(o, coll=None): (coll or bpy.context.scene.collection).objects.link(o); return o
def mat(name, color=(.8, .8, .8), rough=.5, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    for k, v in kw.items(): b.inputs[k.replace("_", " ")].default_value = v
    return m, m.node_tree, b
class NT:
    """Tiny node-graph builder: nt.n('ShaderNodeMath', op, in0, in1, ...)."""
    def __init__(s, t): s.t = t
    def n(s, kind, *ins, out=0, **props):
        x = s.t.nodes.new("ShaderNode"+kind)
        for k, v in props.items(): setattr(x, k, v)
        for i, v in enumerate(ins):
            if v is None: continue
            if hasattr(v, "is_output"): s.t.links.new(v, x.inputs[i])
            else: x.inputs[i].default_value = v
        return x
    def link(s, a, b): s.t.links.new(a, b)
    def ramp(s, fac, stops):
        x = s.t.nodes.new("ShaderNodeValToRGB"); s.t.links.new(fac, x.inputs[0]); e = x.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = (*c, 1) if len(c) == 3 else c
        return x.outputs[0]
def mesh(name, v, f, m=None, smooth_=True, uv=None):
    d = bpy.data.meshes.new(name); d.from_pydata([tuple(map(float, x)) for x in v], [], [tuple(map(int, x)) for x in f]); d.update()
    if smooth_: d.shade_smooth()
    if uv is not None:
        l = d.uv_layers.new(name="uv"); ix = np.empty(len(d.loops), int); d.loops.foreach_get("vertex_index", ix); l.data.foreach_set("uv", np.asarray(uv, np.float32)[ix].ravel())
    if m: d.materials.append(m)
    return bpy.data.objects.new(name, d)
def ico(name, r=1, sub=3, m=None):
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=sub, radius=r); d = bpy.data.meshes.new(name); b.to_mesh(d); b.free(); d.shade_smooth()
    if m: d.materials.append(m)
    return bpy.data.objects.new(name, d)
def tube(name, pts, r, m=None, res=6, cyclic=False):
    c = bpy.data.curves.new(name, 'CURVE'); c.dimensions = '3D'; c.bevel_depth = r; c.bevel_resolution = res; c.resolution_u = 4; s = c.splines.new('POLY'); s.points.add(len(pts)-1)
    s.points.foreach_set("co", np.c_[np.asarray(pts, float), np.ones(len(pts))].ravel()); s.use_cyclic_u = cyclic; s.use_smooth = True
    if m: c.materials.append(m)
    return bpy.data.objects.new(name, c)
def light(kind, loc, energy, color=(1, 1, 1), size=1., target=(0, 0, 0)):
    l = bpy.data.lights.new("l", kind); l.energy = energy; l.color = color
    if kind == 'AREA': l.size = size
    elif kind == 'SUN': l.angle = size
    else: l.shadow_soft_size = size
    o = link(bpy.data.objects.new("l", l)); o.location = loc; o.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return o
def aim(cam, pos, target, up=(0, 0, 1), focus=None, fstop=2.8, roll=0.):
    f = (Vector(target)-Vector(pos)).normalized(); r = f.cross(Vector(up)).normalized(); u = r.cross(f); q = Matrix.Rotation(roll, 3, f); r, u = q@r, q@u
    cam.matrix_world = Matrix((( *(r.x, u.x, -f.x), pos[0]), (r.y, u.y, -f.y, pos[1]), (r.z, u.z, -f.z, pos[2]), (0, 0, 0, 1)))
    if focus: cam.data.dof.focus_distance = focus; cam.data.dof.aperture_fstop = fstop
def run(scene, n, setup):
    """Render frames from argv, skipping ones that already exist."""
    a = [int(x) for x in sys.argv[1:4]] + [0, n, 1][len(sys.argv[1:4]):]; d = f"{FR}/{scene}"+("" if SCALE == 1 else "_p"); os.makedirs(d, exist_ok=True)
    fr = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else range(a[0], min(a[1], n), a[2]); s = bpy.context.scene; import time
    for i in fr:
        p = f"{d}/{i:04d}.exr"
        if SCALE == 1 and os.path.exists(p): continue
        t = time.time(); s.cycles.seed = i; setup(i); s.render.filepath = f"{d}/t{i:04d}.exr"; bpy.ops.render.render(write_still=True); os.replace(f"{d}/t{i:04d}.exr", p); print("FRAME", i, f"{time.time()-t:.1f}s", flush=True)
