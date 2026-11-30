"""Build AirDraft's fish, bird, tree and flower templates as GLB files.

Every part is a smooth "clay" solid: simple shapes (balls, tapered tubes, rounded flat fins)
are blended with a smooth union and meshed with marching cubes. Each part is its own named
node whose origin sits at the joint it turns or stretches around.

Conventions match house-default.glb: Y is up, the front faces +Z (toward the camera),
units are about the same size as the house (3-4 units tall or wide).

Run:  python build_models.py          (writes fish.glb, bird.glb, tree.glb, flower.glb, sailboat.glb next to this file)
      python build_models.py sailboat (only the sail boat)
Needs numpy, scikit-image, trimesh, scipy and fast-simplification.
"""
from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes

OUT = Path(__file__).resolve().parent
CLAY = trimesh.visual.material.PBRMaterial(name="Matte clay", baseColorFactor=[235, 235, 235, 255],
                                           metallicFactor=0.0, roughnessFactor=0.82)


# ---------- signed distance helpers (negative inside, positive outside) ----------

def ellipsoid(p, center, radii):
    q = (p - center) / radii
    return (np.linalg.norm(q, axis=1) - 1) * np.min(radii)


def tube(p, a, b, ra, rb):
    """Tapered capsule from a (radius ra) to b (radius rb)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    t = np.clip(((p - a) @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ba), axis=1) - (ra + (rb - ra) * t)


def polygon_2d(q, points):
    """Exact signed distance from 2D points q (N,2) to a closed polygon (works for concave ones)."""
    v = np.asarray(points, float)
    d = np.sum((q - v[0]) ** 2, axis=1)
    sign = np.ones(len(q))
    for i in range(len(v)):
        a, b = v[i - 1], v[i]
        e, w = a - b, q - b
        t = np.clip((w @ e) / (e @ e), 0, 1)
        d = np.minimum(d, np.sum((w - t[:, None] * e) ** 2, axis=1))
        c1, c2, c3 = q[:, 1] >= b[1], q[:, 1] < a[1], e[0] * w[:, 1] > e[1] * w[:, 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        sign[flip] *= -1
    return sign * np.sqrt(d)  # negative inside


def slab(p, points, half_thickness, rounding, plane="xy"):
    """A flat fin/wing/petal: a polygon in a plane, given thickness, with rounded edges."""
    axes = {"xy": (0, 1, 2), "xz": (0, 2, 1)}[plane]
    d2 = polygon_2d(p[:, axes[:2]], points) + rounding
    dz = np.abs(p[:, axes[2]]) - half_thickness + rounding
    outside = np.linalg.norm(np.stack([np.maximum(d2, 0), np.maximum(dz, 0)], 1), axis=1)
    return outside + np.minimum(np.maximum(d2, dz), 0) - rounding


def smooth_union(*fields, k=0.15):
    d = fields[0]
    for other in fields[1:]:
        h = np.clip(0.5 + 0.5 * (other - d) / k, 0, 1)
        d = other * (1 - h) + d * h - k * h * (1 - h)
    return d


def rotate_z(p, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------- meshing ----------

def mesh_part(sdf, low, high, voxel, max_faces=6000):
    """Mesh the zero surface of sdf inside the box low..high (in the part's own coordinates)."""
    low, high = np.asarray(low, float) - 2 * voxel, np.asarray(high, float) + 2 * voxel
    counts = np.ceil((high - low) / voxel).astype(int) + 1
    axes = [low[i] + voxel * np.arange(counts[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    field = sdf(grid).reshape(counts)
    if field.min() >= 0:
        raise ValueError("part is empty")
    if (field[[0, -1]].min() < 0) or (field[:, [0, -1]].min() < 0) or (field[:, :, [0, -1]].min() < 0):
        raise ValueError("part touches its box edge; enlarge the box")
    vertices, faces, _, _ = marching_cubes(-field, 0.0, spacing=(voxel,) * 3)
    raw = trimesh.Trimesh(vertices + low, faces, process=True)
    # Smooth away the voxel steps. On thin tips smoothing can push points outward,
    # so use fewer passes whenever the part would grow past its original box.
    for passes in (6, 3, 1, 0):
        mesh = raw.copy()
        trimesh.smoothing.filter_taubin(mesh, iterations=passes)
        if np.all(mesh.bounds[0] >= raw.bounds[0] - voxel) and np.all(mesh.bounds[1] <= raw.bounds[1] + voxel):
            break
    # Simplify to keep files small. Simplifying a thin shape can pull a point out into a spike,
    # so check the result stays inside the original shape's box and simplify less if not.
    target = max_faces
    while len(mesh.faces) > target:
        simpler = mesh.simplify_quadric_decimation(face_count=target)
        if np.all(simpler.bounds[0] >= mesh.bounds[0] - voxel) and np.all(simpler.bounds[1] <= mesh.bounds[1] + voxel):
            mesh = simpler
            break
        target *= 2
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-7))  # drop collapsed triangles (bad normals)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()
    normals = mesh.vertex_normals.copy()
    bad = np.linalg.norm(normals, axis=1) < 0.5  # a vertex whose faces point opposite ways
    if bad.any():
        first_face = [faces[0] for faces in mesh.vertex_faces[bad]]
        normals[bad] = mesh.face_normals[first_face]
        mesh.vertex_normals = normals
    mesh.visual = trimesh.visual.TextureVisuals(material=CLAY)
    return mesh


def translate(x, y, z):
    return trimesh.transformations.translation_matrix([x, y, z])


def place(x, y, z, degrees_z=0.0):
    return translate(x, y, z) @ trimesh.transformations.rotation_matrix(np.radians(degrees_z), [0, 0, 1])


class Model:
    def __init__(self, name):
        self.name = name
        self.scene = trimesh.Scene()

    def add(self, node, mesh, transform, parent=None):
        """mesh is in the part's own coordinates (origin = joint); transform places the joint."""
        self.scene.add_geometry(mesh, node_name=node, geom_name=node, transform=transform,
                                parent_node_name=parent or self.scene.graph.base_frame)

    def group(self, node, transform, parent=None):
        self.scene.graph.update(frame_from=parent or self.scene.graph.base_frame, frame_to=node, matrix=transform)

    def save(self):
        path = OUT / f"{self.name}.glb"
        path.write_bytes(trimesh.exchange.gltf.export_glb(self.scene, include_normals=True))
        faces = sum(len(g.faces) for g in self.scene.geometry.values())
        print(f"{path.name}: {len(self.scene.geometry)} parts, {faces} triangles, size {np.round(self.scene.extents, 2)}")


# ---------- the four models ----------

def fish():
    m = Model("fish")
    # Side view, head pointing to -X (left). Body origin = body center.
    body = lambda p: smooth_union(ellipsoid(p, [0, 0, 0], [1.15, 0.64, 0.4]),
                                  tube(p, [0.2, 0, 0], [1.2, 0, 0], 0.42, 0.16), k=0.25)
    m.add("Body", mesh_part(body, [-1.2, -0.7, -0.45], [1.4, 0.7, 0.45], 0.03), translate(0, 0, 0))
    # Tail: origin at the joint with the body, fin fans out to +X.
    tail = lambda p: slab(p, [(-0.1, 0.16), (0.95, 0.72), (0.7, 0), (0.95, -0.72), (-0.1, -0.16)], 0.11, 0.1)
    m.add("Tail", mesh_part(tail, [-0.15, -0.77, -0.13], [1.0, 0.77, 0.13], 0.018), translate(1.15, 0, 0))
    # Top fin: origin where it meets the top of the body.
    dorsal = lambda p: slab(p, [(-0.55, -0.2), (0.45, -0.2), (0.3, 0.1), (-0.1, 0.45)], 0.09, 0.085)
    m.add("TopFin", mesh_part(dorsal, [-0.6, -0.25, -0.11], [0.5, 0.5, 0.11], 0.016, 3000), translate(0.05, 0.58, 0))
    # Side fin, on the side facing the camera.
    eye = lambda p: ellipsoid(p, [0, 0, 0], [0.1, 0.1, 0.06])
    for name, z in (("EyeFront", 0.33), ("EyeBack", -0.33)):
        m.add(name, mesh_part(eye, [-0.12, -0.12, -0.08], [0.12, 0.12, 0.08], 0.01, 400), translate(-0.72, 0.16, z))
    m.save()


def bird():
    m = Model("bird")
    # Flying bird seen from the front: head toward the camera (+Z), wings spread along X.
    body = lambda p: smooth_union(ellipsoid(p, [0, 0, 0], [0.42, 0.4, 0.85]),
                                  ellipsoid(p, [0, 0.28, 0.75], [0.3, 0.3, 0.3]), k=0.2)
    m.add("Body", mesh_part(body, [-0.45, -0.42, -0.88], [0.45, 0.6, 1.08], 0.025), translate(0, 0, 0))
    beak = lambda p: tube(p, [0, 0, 0], [0, -0.05, 0.38], 0.11, 0.015)
    m.add("Beak", mesh_part(beak, [-0.13, -0.15, -0.13], [0.13, 0.13, 0.42], 0.01, 800), translate(0, 0.3, 1.0))
    tail = lambda p: slab(p, [(-0.14, 0.05), (0.14, 0.05), (0.42, -0.75), (0, -0.6), (-0.42, -0.75)], 0.08, 0.07, "xz")
    # In "xz" slabs the 2D points are (x, z); -z points backward.
    m.add("Tail", mesh_part(tail, [-0.47, -0.1, -0.8], [0.47, 0.1, 0.1], 0.015, 3000), translate(0, 0.05, -0.75))
    inner = [(0, 0.5), (0, -0.42), (-1.05, -0.3), (-1.05, 0.4)]
    outer = [(0, 0.4), (0, -0.3), (-0.9, -0.12), (-1.25, 0.12), (-0.8, 0.32)]
    for side, sign in (("L", -1), ("R", 1)):
        mirror = np.array([sign * -1, 1, 1])  # the shapes above are drawn for the left wing (-X)
        inner_sdf = lambda p, mirror=mirror: slab(p * mirror, inner, 0.11, 0.1, "xz")
        outer_sdf = lambda p, mirror=mirror: slab(p * mirror, outer, 0.09, 0.085, "xz")
        lo, hi = (np.array([-1.1, -0.14, -0.47]), np.array([0.05, 0.14, 0.55]))
        box = (lo, hi) if sign < 0 else (hi * [-1, 0, 0] + lo * [0, 1, 1], -lo * [1, 0, 0] + hi * [0, 1, 1])
        # Inner wing: origin at the shoulder. Default pose: raised 25 degrees (seagull "M" shape).
        m.add(f"Wing{side}_Inner", mesh_part(inner_sdf, *box, 0.015), place(sign * 0.36, 0.12, 0.05, sign * 25))
        lo2, hi2 = np.array([-1.3, -0.12, -0.35]), np.array([0.05, 0.12, 0.45])
        box2 = (lo2, hi2) if sign < 0 else (hi2 * [-1, 0, 0] + lo2 * [0, 1, 1], -lo2 * [1, 0, 0] + hi2 * [0, 1, 1])
        # Outer wing: child of the inner wing, origin at the wing's elbow. Default: angled 45 degrees down.
        m.add(f"Wing{side}_Outer", mesh_part(outer_sdf, *box2, 0.015), place(sign * 1.02, 0, 0, -sign * 45),
              parent=f"Wing{side}_Inner")
    m.save()


def tree():
    m = Model("tree")
    trunk = lambda p: np.maximum(smooth_union(tube(p, [0, 0, 0], [0, 1.7, 0], 0.3, 0.17),
                                              ellipsoid(p, [0, 0.05, 0], [0.48, 0.16, 0.48]), k=0.2), -p[:, 1])
    m.add("Trunk", mesh_part(trunk, [-0.6, -0.05, -0.6], [0.6, 1.9, 0.6], 0.025), translate(0, 0, 0))
    puffs = [((0, 1.0, 0), 0.95), ((-0.8, 0.75, 0.1), 0.62), ((0.8, 0.8, -0.05), 0.64), ((-0.38, 1.6, 0.05), 0.62),
             ((0.42, 1.62, 0.1), 0.58), ((0, 0.42, 0.3), 0.55), ((0, 0.95, -0.5), 0.62), ((0.1, 1.15, 0.55), 0.55)]
    crown = lambda p: smooth_union(*[ellipsoid(p, c, np.array([r, r, r])) for c, r in puffs], k=0.22)
    # Crown: origin at its bottom-center, which sits on the top part of the trunk.
    m.add("Crown", mesh_part(crown, [-1.5, -0.25, -1.2], [1.5, 2.3, 1.2], 0.03, 14000), translate(0, 1.4, 0))
    m.save()


def flower():
    m = Model("flower")
    stem = lambda p: np.maximum(smooth_union(tube(p, [0, 0, 0], [0.04, 1.2, 0], 0.075, 0.07),
                                             tube(p, [0.04, 1.2, 0], [0, 2.35, 0], 0.07, 0.065), k=0.05), -p[:, 1])
    m.add("Stem", mesh_part(stem, [-0.12, -0.05, -0.1], [0.15, 2.45, 0.1], 0.015), translate(0, 0, 0))
    leaf = [(0, 0), (-0.25, 0.2), (-0.62, 0.3), (-0.85, 0.22), (-0.55, 0.06), (-0.25, -0.02)]
    for side, sign, height in (("L", 1, 0.75), ("R", -1, 1.2)):
        sdf = lambda p, sign=sign: slab(p * [sign, 1, 1], leaf, 0.06, 0.055)
        low, high = np.array([-0.92, -0.1, -0.08]), np.array([0.07, 0.38, 0.08])
        box = (low, high) if sign > 0 else (high * [-1, 0, 0] + low * [0, 1, 1], -low * [1, 0, 0] + high * [0, 1, 1])
        # Leaf: origin where it joins the stem.
        m.add(f"Leaf{side}", mesh_part(sdf, *box, 0.012, 1500), translate(0.03 * sign, height, 0))
    # Head: an empty group at the top of the stem; scale it to resize the whole bloom.
    m.group("Head", translate(0, 2.4, 0))
    center = lambda p: ellipsoid(p, [0, 0, 0.05], [0.32, 0.32, 0.2])
    m.add("Center", mesh_part(center, [-0.35, -0.35, -0.2], [0.35, 0.35, 0.3], 0.015, 2000), translate(0, 0, 0), "Head")
    petal = lambda p: ellipsoid(p, [0.56, 0, 0], [0.36, 0.19, 0.07])
    petal_mesh = mesh_part(petal, [0.15, -0.22, -0.1], [0.97, 0.22, 0.1], 0.012, 900)
    for i in range(8):
        # Each petal's origin is the bloom's center; it points along +X before its rotation.
        m.add(f"Petal_{i + 1}", petal_mesh.copy(), place(0, 0, -0.02, 90 + 45 * i), "Head")
    m.save()


def sailboat():
    m = Model("sailboat")
    # Side view, bow (front) toward +X. Hull origin = deck center; the deck is at y = 0.
    profile = [(-1.7, 0.05), (1.9, 0.05), (1.25, -0.7), (-1.25, -0.7)]
    # Side profile (trapezoid) blended with a pointed plan view, so the hull narrows toward bow and stern.
    hull = lambda p: -smooth_union(-slab(p, profile, 0.62, 0.15),
                                   -ellipsoid(p * [1, 0, 1], [0.1, 0, 0], [2.0, 1.0, 0.62]), k=0.18)
    m.add("Hull", mesh_part(hull, [-1.8, -0.75, -0.65], [1.95, 0.1, 0.65], 0.018, 5000), translate(0, 0, 0))
    # Mast: origin at its foot on the deck. The sails are its children, so they follow it.
    mast = lambda p: tube(p, [0, 0, 0], [0, 2.7, 0], 0.075, 0.055)
    m.add("Mast", mesh_part(mast, [-0.1, -0.1, -0.1], [0.1, 2.8, 0.1], 0.012, 900), translate(0, 0, 0))
    front = lambda p: slab(p, [(0.1, 0.25), (0.1, 2.5), (1.45, 0.3)], 0.045, 0.04)
    m.add("SailFront", mesh_part(front, [0.0, 0.18, -0.07], [1.52, 2.56, 0.07], 0.012, 1500), translate(0, 0, 0), "Mast")
    back = lambda p: slab(p, [(-0.1, 0.3), (-0.1, 2.1), (-1.15, 0.35)], 0.045, 0.04)
    m.add("SailBack", mesh_part(back, [-1.22, 0.23, -0.07], [0.0, 2.17, 0.07], 0.012, 1500), translate(0, 0, 0), "Mast")
    m.save()


if __name__ == "__main__":
    import sys
    builders = {"fish": fish, "bird": bird, "tree": tree, "flower": flower, "sailboat": sailboat}
    for name in sys.argv[1:] or builders:
        builders[name]()
