"""Convert the downloaded RoboCasa fork/spoon into standalone CustomBenchmark assets.

Run with a Python environment containing numpy, trimesh, Pillow and usd-core.
Example: python tools/build_tableware_assets.py --assets spoon --output /path/to/new/Assets/Object/CustomBenchmark
This writes only the named output asset folders; it does not change installed assets.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import uuid
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from custom_benchmark.asset_metadata import load_object_metadata
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=Path("/data2/skylar/custom-benchmark/sources/initial-assets-20261207/tableware"))
parser.add_argument("--output", type=Path, required=True, help="New generated bundle Object/CustomBenchmark directory on 63")
parser.add_argument("--deps", type=Path, help="Optional isolated dependency directory")
parser.add_argument("--assets", choices=("fork", "spoon"), nargs="+", default=["fork", "spoon"])
parser.add_argument("--spoon-support-frame", action=argparse.BooleanOptionalAction, default=True,
                    help="Use a stable upward-facing support frame (default); --no-spoon-support-frame reproduces the legacy axes")
args = parser.parse_args()
if args.deps:
    sys.path.insert(0, str(args.deps.resolve()))

import numpy as np
from PIL import Image, ImageDraw
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(text, default):
    return np.array([float(x) for x in text.split()] if text else default, dtype=float)


def quat_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def read_obj(path, mesh_config):
    """Keep face-varying UV/normal indices while triangulating OBJ polygons."""
    vertices, uvs, normals, triangles = [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(v) for v in parts[1:4]])
        elif parts[0] == "vt":
            uvs.append([float(v) for v in parts[1:3]])
        elif parts[0] == "vn":
            normals.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            corners = []
            for item in parts[1:]:
                idx = item.split("/")
                corner = []
                for i, size in enumerate([len(vertices), len(uvs), len(normals)]):
                    raw = int(idx[i]) if i < len(idx) and idx[i] else 0
                    corner.append(raw-1 if raw > 0 else size+raw if raw < 0 else None)
                corners.append(corner)
            triangles.extend([[corners[0], corners[j], corners[j+1]] for j in range(1, len(corners)-1)])
    if not vertices or not triangles:
        raise ValueError(f"Empty geometry: {path}")
    scale = vector(mesh_config.get("scale"), [1, 1, 1])
    refpos = vector(mesh_config.get("refpos"), [0, 0, 0])
    refquat = vector(mesh_config.get("refquat"), [1, 0, 0, 0])
    rotation = quat_matrix(refquat).T  # MJCF uses the conjugate of refquat.
    # These selected assets have uniform scale and zero refpos. Keep explicit
    # transforms rather than discarding the MJCF coordinate convention.
    if not np.allclose(scale, scale[0]) or not np.allclose(refpos, 0):
        raise ValueError("This converter requires uniform scale and zero refpos")
    points = (np.asarray(vertices) - refpos) * scale
    points = points @ rotation.T
    faces = np.asarray([[c[0] for c in tri] for tri in triangles], dtype=int)
    st, transformed_normals = [], []
    for face, corners in zip(faces, triangles):
        fallback = np.cross(points[face[1]]-points[face[0]], points[face[2]]-points[face[0]])
        fallback /= max(np.linalg.norm(fallback), 1e-15)
        for corner in corners:
            st.append(uvs[corner[1]] if corner[1] is not None else [0, 0])
            normal = np.asarray(normals[corner[2]]) @ rotation.T if corner[2] is not None else fallback
            transformed_normals.append(normal / max(np.linalg.norm(normal), 1e-15))
    return {"points": points, "faces": faces, "uv": np.asarray(st), "normals": np.asarray(transformed_normals)}


def create_mesh(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])
    return mesh


def material(stage, index, texture_name):
    path = f"/Object/Looks/Surface{index}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.65, .67, .70))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.45)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.3)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.)
    if texture_name:
        reader = UsdShade.Shader.Define(stage, path + "/UVReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(stage, path + "/Texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("textures/" + texture_name))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def preview(path, name, visuals, bounds):
    """Deterministic top/side orthographic geometry preview, no simulator needed."""
    image = Image.new("RGB", (1000, 760), "#edf2f5")
    draw = ImageDraw.Draw(image)
    views = [(0, 1, 2, 250, 390, "Top: +Y points toward functional end"),
             (1, 2, 0, 740, 390, "Side: +Z upward")]
    for a, b, depth, cx, cy, caption in views:
        scale = 480 / max(bounds[1] - bounds[0])
        polygons = [triangle for p, f in visuals for triangle in p[f]]
        for tri in sorted(polygons, key=lambda t: float(t[:, depth].mean())):
            normal = np.cross(tri[1]-tri[0], tri[2]-tri[0])
            normal /= max(np.linalg.norm(normal), 1e-15)
            value = int(120 + 100*abs(normal[depth]))
            xy = [(cx+float(v[a])*scale, cy-float(v[b])*scale) for v in tri]
            draw.polygon(xy, fill=(value, min(value+3,255), min(value+8,255)))
        draw.text((cx-215, 680), caption, fill="#233b50")
    draw.text((35, 35), name + "  |  USD geometry in metres", fill="#233b50")
    draw.text((35, 65), "XYZ extent (mm): " + ", ".join(f"{v*1000:.2f}" for v in bounds[1]-bounds[0]), fill="#233b50")
    image.save(path)


def compound_properties(records, mass=.05):
    """The same compound-volume mass model used by the original conversion."""
    properties = []
    for record in records:
        if record["visual"]:
            continue
        geometry = record["geometry"]
        mesh = trimesh.Trimesh(vertices=geometry["points"], faces=geometry["faces"], process=False)
        if not mesh.is_watertight or mesh.volume <= 0 or not np.isfinite(mesh.mass_properties.inertia).all():
            raise ValueError("Invalid collision component: " + record["config"]["file"])
        properties.append(mesh.mass_properties)
    volume = sum(p.volume for p in properties)
    com = sum(p.center_mass * p.volume for p in properties) / volume
    inertia = np.zeros((3, 3))
    for prop in properties:
        delta = prop.center_mass - com
        inertia += prop.inertia + prop.volume * (np.dot(delta, delta)*np.eye(3)-np.outer(delta, delta))
    return properties, com, inertia * mass / volume


def support_frame(records):
    """Find an upward-facing supporting facet, with the COM over its triangle.

    Search only within 25 degrees of the MJCF +Z axis, so an inverted spoon
    cannot be chosen. A deterministic grid locates the low-energy region;
    exact candidate planes then certify support and static balance.
    """
    _, com, inertia = compound_properties(records)
    points = np.unique(np.concatenate([r["geometry"]["points"] for r in records if not r["visual"]]), axis=0)
    max_tilt_degrees = 25.
    minimum_up = np.cos(np.deg2rad(max_tilt_degrees))
    uv = np.zeros(2)
    delta = np.tan(np.deg2rad(max_tilt_degrees))
    for _ in range(5):
        u, v = np.meshgrid(np.linspace(uv[0]-delta, uv[0]+delta, 101),
                           np.linspace(uv[1]-delta, uv[1]+delta, 101))
        normals = np.c_[u.ravel(), v.ravel(), np.ones(u.size)]
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        heights = []
        for start in range(0, len(normals), 128):
            batch = normals[start:start+128]
            value = batch @ com - (points @ batch.T).min(axis=0)
            value[batch[:, 2] < minimum_up] = np.inf
            heights.extend(value.tolist())
        best = int(np.argmin(heights))
        uv = np.array([u.ravel()[best], v.ravel()[best]])
        delta /= 10.
    rough_normal = normals[best]
    nearest = np.argsort(points @ rough_normal, kind="stable")[:36]
    stable = []
    for ids in itertools.combinations(nearest, 3):
        a, b, c = points[list(ids)]
        edge_u, edge_v = b-a, c-a
        normal = np.cross(edge_u, edge_v)
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        if normal[2] < 0:
            normal = -normal
        if normal[2] < minimum_up:
            continue
        separation = (points-a) @ normal
        if separation.min() < -2e-8:
            continue
        height = float((com-a) @ normal)
        projection = com-height*normal
        gram = np.array([[edge_u @ edge_u, edge_u @ edge_v], [edge_u @ edge_v, edge_v @ edge_v]])
        weights = np.linalg.solve(gram, np.array([(projection-a) @ edge_u, (projection-a) @ edge_v]))
        barycentric = np.r_[1-weights.sum(), weights]
        if barycentric.min() < -1e-7 or height <= 0:
            continue
        stable.append((height, tuple(int(i) for i in ids), normal, barycentric, float(separation.min())))
    if not stable:
        raise ValueError("Could not certify an upward-facing stable support triangle")
    height, ids, up, barycentric, separation = min(stable, key=lambda row: (row[0], row[1]))
    forward = np.array([0., 1., 0.])
    forward -= np.dot(forward, up)*up
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    rotation = np.stack([right, forward, up])
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(rotation)-1.) < 1e-12
    assert np.allclose(rotation @ up, [0, 0, 1], atol=1e-12)
    return rotation, {
        "method":"deterministic near-upward energy search plus exact supporting triangle and COM projection check",
        "max_tilt_from_mjcf_up_degrees":max_tilt_degrees,
        "grid_refinement_passes":5,"grid_samples_per_axis":101,"nearest_vertices_for_exact_planes":36,
        "support_normal_in_mjcf_frame":up.tolist(),
        "support_triangle_mjcf_m":points[list(ids)].tolist(),
        "com_projection_barycentric":barycentric.tolist(),
        "minimum_vertex_plane_separation_m":separation,
        "com_height_above_support_m":height,
        "rotation_degrees":float(np.rad2deg(np.arccos(up[2]))),
        "source_to_canonical_rotation":rotation.tolist(),
        "source_center_of_mass_m":com.tolist(),"source_inertia_kg_m2":inertia.tolist(),
        "axes":"new +Z is support normal; new +Y is old +Y projected into support plane; new +X = Y cross Z",
        "preserves":"rigid geometry, scale, mass, collision components, material and functional-end direction",
    }


def convert(source_name, category):
    source = args.source / source_name
    out = args.output / "Rigid" / category / "00000"
    out.mkdir(parents=True, exist_ok=True)
    (out / "textures").mkdir(exist_ok=True)
    xml = ET.parse(source / "model.xml")
    configs = {m.get("name"): m.attrib for m in xml.findall("./asset/mesh")}
    materials = {m.get("name"): m.attrib for m in xml.findall("./asset/material")}
    textures = {t.get("name"): t.attrib for t in xml.findall("./asset/texture")}
    geoms = xml.findall("./worldbody/body/body/geom")
    records = []
    for geom in geoms:
        if geom.get("type") != "mesh":
            continue
        cfg = configs[geom.get("mesh")]
        geometry = read_obj(source / cfg["file"], cfg)
        visual = geom.get("contype") == "0" and geom.get("conaffinity") == "0"
        records.append({"geometry": geometry, "visual": visual, "geom": geom.attrib, "config": cfg})
    calibration = None
    source_points = [r["geometry"]["points"].copy() for r in records]
    if source_name == "spoon_1" and args.spoon_support_frame:
        canonical_rotation, calibration = support_frame(records)
        for record in records:
            record["geometry"]["points"] = record["geometry"]["points"] @ canonical_rotation.T
            record["geometry"]["normals"] = record["geometry"]["normals"] @ canonical_rotation.T
    all_points = np.concatenate([r["geometry"]["points"] for r in records])
    original_bounds = np.array([all_points.min(axis=0), all_points.max(axis=0)])
    origin_shift = original_bounds.mean(axis=0)
    for r in records:
        r["geometry"]["points"] -= origin_shift
    bounds = original_bounds - origin_shift
    extents = bounds[1] - bounds[0]
    if not (0.16 <= extents[1] <= 0.23 and extents[2] < .04):
        raise ValueError(f"Unexpected transformed dimensions for {source_name}: {extents}")

    # Summed convex-component mass properties; overlapping components count
    # twice, as in a compound rigid body. Target total mass is explicit.
    mass = .05  # RoboDojo's supported lower mass bound.
    colliders, com, inertia = compound_properties(records, mass)
    if calibration is not None:
        expected_com = np.array(calibration["source_center_of_mass_m"]) @ canonical_rotation.T - origin_shift
        expected_inertia = canonical_rotation @ np.array(calibration["source_inertia_kg_m2"]) @ canonical_rotation.T
        shape_error = max(float(np.abs((r["geometry"]["points"]+origin_shift) @ canonical_rotation-p).max())
                          for r,p in zip(records,source_points))
        assert shape_error < 1e-12
        assert np.allclose(com, expected_com, atol=1e-12)
        assert np.allclose(inertia, expected_inertia, rtol=1e-10, atol=1e-14)
        for record in records:
            assert np.allclose(np.linalg.norm(record["geometry"]["normals"],axis=1),1.,atol=1e-12)
        support_points = np.array(calibration["support_triangle_mjcf_m"]) @ canonical_rotation.T - origin_shift
        calibration["support_triangle_canonical_m"] = support_points.tolist()
        calibration["canonical_origin_shift_m"] = origin_shift.tolist()
        calibration["validation"] = {"rotation_determinant":float(np.linalg.det(canonical_rotation)),
            "max_inverse_shape_error_m":shape_error,"max_com_error_m":float(np.abs(com-expected_com).max()),
            "max_inertia_error_kg_m2":float(np.abs(inertia-expected_inertia).max()),
            "support_z_span_m":float(np.ptp(support_points[:,2]))}
    eigenvalues, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:,0] *= -1
    rotation = Gf.Matrix3d(*axes.T.ravel().tolist()).ExtractRotation().GetQuat()
    recovered_axes = quat_matrix(np.array([rotation.GetReal(), *rotation.GetImaginary()]))
    assert np.allclose(recovered_axes @ np.diag(eigenvalues) @ recovered_axes.T, inertia, atol=1e-10)

    stage = Usd.Stage.CreateNew(str(out / "object.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    root.SetCustomDataByKey("asset:source", "RoboCasa " + source_name)
    root.SetCustomDataByKey("asset:longAxis", "+Y points toward functional end")
    if calibration is not None:
        root.SetCustomDataByKey("asset:canonicalFrame", "upward-facing stable support plane")
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr(mass)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*eigenvalues))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(rotation))
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    physics_material = UsdShade.Material.Define(stage, "/Object/Looks/Physics")
    physical = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    physical.CreateStaticFrictionAttr(.8)
    physical.CreateDynamicFrictionAttr(.6)
    physical.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(physics_material, materialPurpose="physics")

    # One combined visual mesh ensures RoboDojo's first-mesh bbox accessor sees
    # the complete utensil. Per-part materials are attached through subsets.
    visual_records = [r for r in records if r["visual"]]
    v_points, v_faces, v_uv, v_normals, parts = [], [], [], [], []
    vertex_offset, face_offset = 0, 0
    for index, r in enumerate(visual_records):
        g = r["geometry"]
        v_points.append(g["points"])
        v_faces.append(g["faces"] + vertex_offset)
        v_uv.append(g["uv"])
        v_normals.append(g["normals"])
        texture_id = materials.get(r["geom"].get("material"), {}).get("texture")
        texture_path = textures.get(texture_id, {}).get("file")
        texture_name = None
        if texture_path:
            texture_name = Path(texture_path).name
            shutil.copy2(source / texture_path, out / "textures" / texture_name)
        parts.append((face_offset, len(g["faces"]), material(stage, index, texture_name)))
        face_offset += len(g["faces"])
        vertex_offset += len(g["points"])
    merged_points, merged_faces = np.concatenate(v_points), np.concatenate(v_faces)
    visual = create_mesh(stage, "/Object/Visual", merged_points, merged_faces)
    visual.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate(v_normals).astype(np.float32)))
    visual.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(visual).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy(np.concatenate(v_uv).astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(parts[0][2])
    for i, (start, count, mat) in enumerate(parts):
        subset = UsdGeom.Subset.CreateGeomSubset(visual, f"material_{i}", UsdGeom.Tokens.face,
                                               list(range(start,start+count)), "materialBind", UsdGeom.Tokens.partition)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
    for i, r in enumerate(r for r in records if not r["visual"]):
        g = r["geometry"]
        mesh = create_mesh(stage, f"/Object/Collisions/Part{i:02d}", g["points"], g["faces"])
        mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        mesh.GetPrim().AddAppliedSchema("PhysxConvexHullCollisionAPI")
        mesh.GetPrim().CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(64)
        mesh.GetPrim().CreateAttribute("physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float).Set(.0005)
        mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        mesh.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0005)
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    if not stage.GetRootLayer().Export(str(out / "object.usd"), args={"format":"usdc"}):
        raise RuntimeError("Failed to export USD")

    corners = np.array(list(itertools.product(*zip(bounds[0],bounds[1]))))
    radius = float(np.linalg.norm(corners[:,:2],axis=1).max())
    footprint = {"center":[0.,0.,float(bounds[0,2]),1.,0.,0.,0.], "radius":radius}
    metadata = {
        "uuid":str(uuid.uuid5(uuid.NAMESPACE_URL,"https://robocasa.ai/assets/"+source_name+
                    ("/robodojo-v2-support-frame" if calibration is not None else "/robodojo-v1"))),
        "physics":{"mass":mass,"static_friction":.8,"dynamic_friction":.6,"restitution":0.,"collision":True},
        "geometry":{"faces":len(merged_faces),"vertices":len(merged_points),
                    "aligned_bbox":{"vertices":corners.tolist(),"extents":extents.tolist()},
                    "oriented_bbox":{"vertices":corners.tolist(),"extents":extents.tolist()},
                    "bbox":extents.tolist(),"center":[0.,0.,0.],"radius":radius,
                    "long_axis":[0.,1.,0.],"up_axis":[0.,0.,1.],"bottom_offset":float(-bounds[0,2])},
        "active":{"place":{"up":{"orientation":[1.,0.,0.,0.],"projection_circle":footprint,"contact_circle":footprint}},"functional":{}},
        "passive":{"functional":{},"support":{}},
    }
    (out / "metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    label = "fork" if "fork" in source_name else "spoon"
    (out / "description.json").write_text(json.dumps({"description":[f"a metal {label}"],"caption":f"a metal {label}"},indent=2),encoding="utf-8")
    provenance = {
        "source_asset":source_name,"source_page":"https://github.com/robocasa/robocasa",
        "download_url":"https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/main/objaverse.zip",
        "license":"CC-BY-4.0 (RoboCasa release declaration)",
        "attribution":"RoboCasa Team. Original Objaverse creator IDs were not supplied in the selected release.",
        "changes":"Baked MJCF scale/refquat, recentered bounds, triangulated meshes, authored USD Preview Surface and compound physics. No geometry resizing.",
        "transform":"p_local = (p_obj - refpos) * scale @ rotation(refquat), then subtract bbox midpoint; refquat conjugate is applied to column vectors.",
        "refquat_semantics":"https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh",
        "original_bounds_m":original_bounds.tolist(),"origin_shift_m":origin_shift.tolist(),
        "mass_kg":mass,"mass_basis":"Explicit task tuning at RoboDojo lower supported mass bound; not measured physical utensil mass.",
        "inertia_basis":"Uniform density across source collision components; overlapping volumes count per component.",
        "convex_cooking":{"hull_vertex_limit":64,"min_thickness_m":.0005,"contact_offset_m":.0005,"rest_offset_m":0.},
        "convex_cooking_reference":"https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/schemas/physxschema.html",
        "center_of_mass_m":com.tolist(),"inertia_kg_m2":inertia.tolist(),
        "visual_meshes":len(visual_records),"collision_meshes":len(colliders),
        "source_meshes":[{"file":r["config"]["file"],"sha256":sha256(source/r["config"]["file"]),"mjcf":r["config"]} for r in records],
        "source_xml_sha256":sha256(source/"model.xml"),
        "axis_contract":{"long_axis":[0,1,0],"functional_end":"+Y","up_axis":[0,0,1],"quaternion_order":"wxyz"},
        "integration_warning":"RigidObject overrides material friction. Set physics overrides in the task. Isaac Sim contact/grasp stability must be checked at runtime.",
    }
    if calibration is not None:
        provenance["canonical_support_frame"] = calibration
        provenance["changes"] += " Rigidly rotated the spoon's canonical axes onto a geometry-derived, upward-facing stable support plane; all meshes/normals/COM/inertia transformed consistently."
        provenance["transform"] = "p_mjcf = (p_obj-refpos)*scale @ rotation(refquat); p_local = p_mjcf @ source_to_canonical_rotation.T - canonical_origin_shift_m. Normals use the same rotation without translation."
        provenance["source_bounds_before_canonical_m"] = np.array([
            np.concatenate(source_points).min(axis=0),np.concatenate(source_points).max(axis=0)]).tolist()
        provenance["axis_contract"]["functional_end"] = "+Y projected into the natural support plane"
    for filename in ["CC-BY-4.0.txt","RoboCasa_README.md"]:
        shutil.copy2(args.source / filename, out / filename)
    (out / "provenance.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf-8")
    preview(out / "geometry_preview.png", category, list(zip(v_points,[r["geometry"]["faces"] for r in visual_records])),bounds)
    reloaded = Usd.Stage.Open(str(out/"object.usd"))
    assert reloaded and reloaded.GetDefaultPrim().GetPath() == Sdf.Path("/Object")
    assert UsdGeom.GetStageMetersPerUnit(reloaded) == 1. and UsdGeom.GetStageUpAxis(reloaded) == "Z"
    collision_prims = [p for p in reloaded.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(collision_prims) == len(colliders)
    assert sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in reloaded.Traverse()) == 1
    deps = UsdUtils.ComputeAllDependencies(str(out / "object.usd"))
    assert not deps[2], f"Unresolved USD dependencies: {deps[2]}"
    if calibration is not None:
        # Check the serialized geometry and mass properties, not only arrays.
        for path, expected in [("/Object/Visual",merged_points)] + [
                (f"/Object/Collisions/Part{i:02d}",r["geometry"]["points"])
                for i,r in enumerate(r for r in records if not r["visual"])]:
            actual = np.array(UsdGeom.Mesh(reloaded.GetPrimAtPath(path)).GetPointsAttr().Get(),dtype=float)
            assert np.allclose(actual,expected,atol=1e-8,rtol=0), path
        loaded_mass = UsdPhysics.MassAPI(reloaded.GetDefaultPrim())
        assert abs(float(loaded_mass.GetMassAttr().Get())-mass) < 1e-8
        assert np.allclose(loaded_mass.GetCenterOfMassAttr().Get(),com,atol=1e-8,rtol=0)
        stored_axes = loaded_mass.GetPrincipalAxesAttr().Get()
        stored_rotation = quat_matrix(np.array([stored_axes.GetReal(),*stored_axes.GetImaginary()]))
        stored_inertia = stored_rotation @ np.diag(loaded_mass.GetDiagonalInertiaAttr().Get()) @ stored_rotation.T
        assert np.allclose(stored_inertia,inertia,rtol=1e-5,atol=1e-11)
        stored_normals = UsdGeom.Mesh(reloaded.GetPrimAtPath("/Object/Visual")).GetNormalsAttr().Get()
        assert np.allclose(stored_normals,np.concatenate(v_normals),atol=1e-7,rtol=0)
    loaded = load_object_metadata(out.parent, 0)
    assert loaded and loaded["geometry"] == metadata["geometry"]
    files = [{"path":str(p.relative_to(out)),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in sorted(out.rglob("*")) if p.is_file() and p.name!="conversion_report.json"]
    report = {"category":category,"model_id":0,"output":str(out),"extents_m":extents.tolist(),
              "bottom_offset_m":float(-bounds[0,2]),"axis_contract":provenance["axis_contract"],
              "mass_kg":mass,"visual_faces":len(merged_faces),"collision_meshes":len(colliders),
              "usd_opens":True,"unresolved_usd_dependencies":list(deps[2]),"benchmark_metadata_loader_passed":True,
              "isaac_sim_physics_tested":False,"files":files}
    if calibration is not None:
        report["canonical_support_frame"] = calibration
    (out / "conversion_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return {k:v for k,v in report.items() if k!="files"}


if __name__ == "__main__":
    reports = [convert(name+"_1","tableware_"+name) for name in args.assets]
    print(json.dumps(reports,indent=2))
