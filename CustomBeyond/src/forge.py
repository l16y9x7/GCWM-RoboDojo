"""Original standalone USD solids in the calibrated X5 table coordinate system."""

import math

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics, UsdShade

from suite import body, box

ORIGIN = np.array([0.0, -0.095, 0.765])
ROOT = "/World/Beyond"


def vector(x):
    return Gf.Vec3f(*map(float, x))


def place(obj, pos, rot=None):
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    if rot is not None:
        obj.AddOrientOp().Set(Gf.Quatf(float(rot[0]), vector(rot[1:])))
    return obj


def light(stage):
    ambient = UsdLux.DomeLight.Define(stage, ROOT + "/sky")
    ambient.CreateColorAttr((0.89, 0.94, 1.0))
    ambient.CreateIntensityAttr(950.0)
    sun = UsdLux.DistantLight.Define(stage, ROOT + "/sun")
    sun.CreateIntensityAttr(1750.0)
    sun.CreateAngleAttr(14.0)
    sun.CreateColorAttr((1.0, 0.92, 0.80))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(27.0, -29.0, -18.0))


def tabletop():
    # The physical tabletop has one uninterrupted collision surface.
    parts = [box(1.32, 1.02, 0.045, 0, 0.042, -0.0225, (0.46, 0.52, 0.51))]

    def trim(w, d, h, x, y, z, c):
        parts.append(box(w, d, h, x, y, z, c, False))

    for s in (-1, 1):
        trim(0.022, 1.06, 0.052, s * 0.671, 0.042, -0.026, (0.56, 0.34, 0.16))
        trim(1.32, 0.020, 0.052, 0, 0.042 + s * 0.520, -0.026, (0.58, 0.39, 0.21))
        trim(0.0015, 0.84, 0.0001, s * 0.48, 0.02, 0.00005, (0.68, 0.73, 0.74))
        trim(0.96, 0.0015, 0.0001, 0, 0.02 + s * 0.42, 0.00005, (0.68, 0.73, 0.74))
        for j in range(-9, 10):
            trim(
                0.0016,
                0.008 if j % 2 else 0.016,
                0.0001,
                j * 0.05,
                0.02 + s * 0.435,
                0.00005,
                (0.72, 0.77, 0.79),
            )
    trim(3, 3, 0.04, 0, 0.2, -0.39, (0.085, 0.106, 0.13))
    trim(3, 0.03, 1.4, 0, 0.82, 0.28, (0.16, 0.22, 0.29))
    return body((0, 0, 0), parts, fixed=True)


def phys_material(stage, name, friction):
    mat = UsdShade.Material.Define(stage, ROOT + "/mat_" + name)
    p = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    p.CreateStaticFrictionAttr(friction)
    p.CreateDynamicFrictionAttr(0.88 * friction)
    p.CreateRestitutionAttr(0.0)
    return mat


def mechanism(stage, name, rigid, pos, j):
    kind = j["kind"]
    path = ROOT + "/joint_" + name
    joint = (UsdPhysics.PrismaticJoint if kind == "slide" else UsdPhysics.RevoluteJoint).Define(
        stage, path
    )
    joint.CreateAxisAttr("Z" if kind == "spin" else "Y")
    joint.CreateBody1Rel().SetTargets([rigid.GetPath()])
    joint.CreateLocalPos0Attr(vector(pos))
    joint.CreateLocalPos1Attr(vector((0, 0, 0)))
    joint.CreateCollisionEnabledAttr(False)
    # Constrain each object to the table frame without forming a second robot.
    joint.CreateExcludeFromArticulationAttr(True)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear" if kind == "slide" else "angular")
    drive.CreateTypeAttr("force")
    drive.CreateTargetVelocityAttr(float(j["speed"] if kind == "spin" else 0))
    if kind == "slide":
        joint.CreateLowerLimitAttr(-j["travel"])
        joint.CreateUpperLimitAttr(0.0)
        drive.CreateDampingAttr(2.4)
        drive.CreateMaxForceAttr(2.0)
    elif kind == "spin":
        drive.CreateDampingAttr(0.015)
        drive.CreateMaxForceAttr(0.28)
    elif kind == "weigh":
        joint.CreateLowerLimitAttr(-j["degrees"])
        joint.CreateUpperLimitAttr(j["degrees"])
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(0.76 * math.pi / 180.0)
        drive.CreateDampingAttr(0.068 * math.pi / 180.0)
        drive.CreateMaxForceAttr(0.5)
    else:
        raise ValueError(kind)


def solid(stage, name, p, at, mat):
    if p["type"] == "box":
        shape = UsdGeom.Cube.Define(stage, at)
        shape.CreateSizeAttr(2.0)
        place(shape, p["pos"]).AddScaleOp().Set(vector(p["size"]))
    elif p["type"] == "cylinder":
        shape = UsdGeom.Cylinder.Define(stage, at)
        shape.CreateRadiusAttr(p["size"][0])
        shape.CreateHeightAttr(2 * p["size"][1])
        shape.CreateAxisAttr("Z")
        place(shape, p["pos"])
    else:
        raise ValueError(p["type"])
    color = vector(np.array(p["color"]) ** 1.65)
    shape.CreateDisplayColorAttr([color])
    if p["solid"]:
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(0.0014)
        api.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            mat, UsdShade.Tokens.weakerThanDescendants, "physics"
        )


def populate(stage, spec):
    UsdGeom.Xform.Define(stage, ROOT)
    light(stage)
    materials = {
        k: phys_material(stage, k, v)
        for k, v in [("regular", 0.70), ("smooth", 0.31), ("rubber", 1.25)]
    }
    for name, obj in {"table": tabletop(), **spec.objects}.items():
        path = ROOT + "/" + name
        pos = np.array(obj["position"]) + ORIGIN
        rigid = place(UsdGeom.Xform.Define(stage, path), pos, obj["quaternion"]).GetPrim()
        if obj["dynamic"]:
            UsdPhysics.RigidBodyAPI.Apply(rigid)
            UsdPhysics.MassAPI.Apply(rigid).CreateMassAttr(float(obj["mass"]))
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(rigid)
            api.CreateSolverPositionIterationCountAttr(16)
            api.CreateSolverVelocityIterationCountAttr(4)
            # Side-lying 19 mm cylinders can chatter at a persistent contact.
            # Let PhysX settle only these free particles at low energy. The
            # objects used for continuous contact predicates remain awake.
            api.CreateSleepThresholdAttr(0.00002 if name.startswith("grain_") else 0.0)
            PhysxSchema.PhysxContactReportAPI.Apply(rigid).CreateThresholdAttr(0.0)
        if name == "signal":
            UsdGeom.Imageable(rigid).MakeInvisible()
        for i, p in enumerate(obj["parts"]):
            label = "part_" + str(i)
            if name == "litter" and i in (5, 6):
                label = ("handle_left", "handle_right")[i - 5]
            mat = "smooth" if name == "puck" or name.startswith("grain_") else "regular"
            if name in ("scale", "rotor", "hook", "jug", "litter") or name.startswith("parcel"):
                mat = "rubber"
            solid(stage, name, p, path + "/" + label, materials[mat])
        if "joint" in obj:
            mechanism(stage, name, rigid, pos, obj["joint"])
    return stage


def show_beacon(stage):
    UsdGeom.Imageable(stage.GetPrimAtPath(ROOT + "/signal")).MakeVisible()
