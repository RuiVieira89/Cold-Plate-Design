"""GPU module STEP analyser — extracts features needed to size a cold plate.

Public API
----------
analyze_gpu(shape, debug=False, debug_step_out=None) -> GPUFeatures
                                                      | tuple[GPUFeatures, AnalysisDebug]

All coordinates returned in the INPUT coordinate frame (not the canonical
Z-up working frame used internally).
"""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass
from typing import Union

import numpy as np

# ── OCC imports ───────────────────────────────────────────────────────────────
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepOffset import BRepOffset_Skin
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepTools import breptools
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.Geom import Geom_CylindricalSurface, Geom_Plane
from OCC.Core.GeomAbs import GeomAbs_Arc
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.STEPCAFControl import STEPCAFControl_Writer
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCC.Core.TopAbs import (
    TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID,
)
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Face, TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_ListOfShape
from OCC.Core.XCAFApp import XCAFApp_Application
from OCC.Core.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool
from OCC.Core.gp import (
    gp_Ax1,
    gp_Ax2,
    gp_Dir,
    gp_Lin,
    gp_Pln,
    gp_Pnt,
    gp_Trsf,
    gp_Vec,
)

# ── project root on sys.path so sibling packages resolve ─────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from load_cad.step_reader import read_step_single  # noqa: E402
from cold_plate.tolerances import get_tolerance     # noqa: E402

LOGGER = logging.getLogger(__name__)

# ── tuning constants ──────────────────────────────────────────────────────────
_MAX_FUSE_SOLIDS   = 30    # above this count, skip per-solid fuse and use combined AABB
_MAX_SHAPES_SPLIT  = 50    # if original shape has more sub-shapes, skip BRepAlgoAPI_Splitter
                           # (the splitter inflates N open shells to ~2N solids; for complex
                           # assemblies it is far too slow and the AABB path is preferred)
_PARALLEL_DOT     = 0.99   # |cos θ| threshold for "axis aligned to canonical Z"
_HOLE_GRID_MM     = 0.50   # cylinder-axis grouping grid (mm)
                           # 0.5 mm tolerates axis offsets between bodies in a
                           # STEP assembly; distinct holes are typically 5+ mm apart
_THROUGH_FRAC     = 0.85   # fraction of assembly Z-height → "through hole"
_MIN_FACE_AREA    = 1.0    # mm²; tiny planar faces ignored for die scoring
_MAX_DIE_CANDS    = 5      # number of ranked die candidates to keep
_GAP_THRESHOLD    = 0.3    # mm minimum diameter gap (used for AnalysisDebug clusters)
_MIN_HOLE_RADIUS  = 1.0    # mm; cylinders with r < this are connector pins, not holes
_MIN_HOLE_DEPTH   = 0.5    # mm; shallower cylinders are surface artefacts
_SURFACE_TOL           = 0.5   # mm; axis_z_top within this of the max → "has surface on top"
_STIFFENER_RECESS_DEPTH = 5.0  # mm; Z window below the highest hole; holes deeper
                                # than this are PCB-edge / connector holes irrelevant to the
                                # cold plate, so they are filtered out before sky-view check.
                                # 5 mm accommodates countersunk mounting holes whose bore
                                # starts 2–4 mm below the assembly top (the conical countersink
                                # portion is not a cylindrical surface and is invisible to
                                # find_holes, so axis_z_top is set at the bore start).
_SKY_ABOVE_TOL    = 0.5    # mm; face hit more than this above z_top → blocks sky view
_MIN_ARC_RADIANS  = 1.9 * math.pi  # ~342°; groups with less total U-coverage are partial
                                    # arcs (edge fillets, chamfers) — not full-bore holes


# ══════════════════════════════════════════════════════════════════════════════
#  Data classes
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Hole:
    x: float
    y: float
    diameter: float
    depth: float
    axis_z_top: float   # Z of the opening on the cold-plate side (input frame)
    is_through: bool


@dataclass
class GPUFeatures:
    top_z: float
    die_rect: tuple[float, float, float, float]   # xmin, ymin, xmax, ymax
    die_face: TopoDS_Face
    keep_out_solid: TopoDS_Shape
    screw_holes: list[Hole]
    pin_holes: list[Hole]
    mounting_z: float
    mounting_faces: list[TopoDS_Face]             # +Z planar faces at mounting_z level


@dataclass
class DieCandidate:
    face: TopoDS_Face
    z: float
    area: float
    centroid_xy: tuple[float, float]
    centrality_score: float
    fill_score: float      # area / (face_bbox_w × face_bbox_h); low for ring-shaped faces
    aspect_ratio: float
    score: float


@dataclass
class AnalysisDebug:
    die_candidates: list[DieCandidate]
    all_holes_raw: list[Hole]
    hole_diameter_clusters: list[list[float]]
    assembly_bbox: tuple[float, float, float, float, float, float]
    detected_up_axis_original: tuple[float, float, float]   # input frame
    applied_transform: gp_Trsf                              # input → canonical


class GPUAnalysisError(RuntimeError):
    """Raised when GPU module analysis fails unrecoverably."""


# ══════════════════════════════════════════════════════════════════════════════
#  Step 1 — Detect the "up" axis
# ══════════════════════════════════════════════════════════════════════════════

def detect_up_axis(shape: TopoDS_Shape) -> gp_Dir:
    """Return dominant face-normal direction (the module's physical "up").

    Strategy: bin every planar-face normal into the nearest of the six
    principal-axis buckets (±X, ±Y, ±Z) weighted by face area.  The bucket
    with the highest total area is the up axis — the PCB top + stiffener +
    die all share that normal and dominate.
    """
    principal = [
        gp_Dir(1, 0, 0), gp_Dir(-1, 0, 0),
        gp_Dir(0, 1, 0), gp_Dir(0, -1, 0),
        gp_Dir(0, 0, 1), gp_Dir(0,  0, -1),
    ]
    bucket_area = [0.0] * 6
    had_planar = False

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        surf = BRep_Tool.Surface(face)

        if not surf.IsKind("Geom_Plane"):
            exp.Next()
            continue
        had_planar = True

        pln = Geom_Plane.DownCast(surf)
        n = pln.Axis().Direction()
        if face.Orientation() == TopAbs_REVERSED:
            n = n.Reversed()

        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        area = props.Mass()

        best_i = max(range(6), key=lambda i: n.Dot(principal[i]))
        bucket_area[best_i] += area

        exp.Next()

    if not had_planar:
        raise GPUAnalysisError("No planar faces found — cannot detect up axis")

    best = int(np.argmax(bucket_area))
    up = principal[best]
    LOGGER.info(
        "Detected up axis: (%+.3f, %+.3f, %+.3f) — bucket area=%.1f mm²",
        up.X(), up.Y(), up.Z(), bucket_area[best],
    )
    return up


# ══════════════════════════════════════════════════════════════════════════════
#  Step 2 — Build the canonical (Z-up) transform
# ══════════════════════════════════════════════════════════════════════════════

def canonical_transform(up: gp_Dir) -> gp_Trsf:
    """Return a rotation gp_Trsf that maps *up* → (0, 0, 1).

    Degenerate cases handled:
      * up ≈ +Z  →  identity
      * up ≈ −Z  →  180 ° about X
    """
    trsf = gp_Trsf()
    z = gp_Dir(0, 0, 1)
    dot = up.Dot(z)

    if dot > 0.9999999:
        # Already Z-up — identity (default-constructed gp_Trsf is identity)
        return trsf

    if dot < -0.9999999:
        # Pointing straight down — flip 180° about X
        trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), math.pi)
        return trsf

    # General case: rotate up → Z via the perpendicular axis
    cross = gp_Vec(up).Crossed(gp_Vec(z))
    angle = math.acos(max(-1.0, min(1.0, dot)))
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(cross)), angle)
    return trsf


# ══════════════════════════════════════════════════════════════════════════════
#  Utility: AABB
# ══════════════════════════════════════════════════════════════════════════════

def _aabb(
    shape: TopoDS_Shape,
) -> tuple[float, float, float, float, float, float]:
    bb = Bnd_Box()
    brepbndlib.Add(shape, bb)
    return bb.Get()  # type: ignore[return-value]


# ══════════════════════════════════════════════════════════════════════════════
#  Step 3 — Sanity-check canonical orientation
# ══════════════════════════════════════════════════════════════════════════════

def _check_canonical_orientation(
    aabb: tuple[float, float, float, float, float, float],
) -> None:
    xmin, ymin, zmin, xmax, ymax, zmax = aabb
    extents = sorted([xmax - xmin, ymax - ymin, zmax - zmin])
    z_ext = zmax - zmin
    if abs(z_ext - extents[0]) > 1e-3:   # Z is not the smallest extent
        LOGGER.warning(
            "Canonical AABB: Z-extent (%.2f mm) is NOT the smallest axis "
            "(X=%.2f Y=%.2f Z=%.2f) — up-axis detection may have failed.",
            z_ext, xmax - xmin, ymax - ymin, z_ext,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Step 4 — Find die candidates
# ══════════════════════════════════════════════════════════════════════════════

def find_die_candidates(
    canonical_shape: TopoDS_Shape,
    aabb: tuple[float, float, float, float, float, float],
) -> list[DieCandidate]:
    """Score +Z planar faces as die-top candidates and return up to _MAX_DIE_CANDS.

    Scoring:
      centrality_score = 1 − clamp(dist_from_xy_centre / half_diag_xy, 0, 1)
      z_score          = clamp((z − z_min) / (z_max − z_min), 0, 1)
      fill_score       = clamp(face_area / (face_bbox_w × face_bbox_h), 0, 1)
      score            = 0.3·centrality_score + 0.4·z_score + 0.3·fill_score
    """
    xmin, ymin, zmin, xmax, ymax, zmax = aabb
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    half_diag = math.hypot(xmax - xmin, ymax - ymin) / 2.0 or 1.0

    raw: list[DieCandidate] = []

    exp = TopExp_Explorer(canonical_shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        surf = BRep_Tool.Surface(face)

        if not surf.IsKind("Geom_Plane"):
            exp.Next()
            continue

        pln = Geom_Plane.DownCast(surf)
        n = pln.Axis().Direction()
        n_z = -n.Z() if face.Orientation() == TopAbs_REVERSED else n.Z()

        if n_z < _PARALLEL_DOT:
            exp.Next()
            continue

        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        area = props.Mass()

        if area < _MIN_FACE_AREA:
            exp.Next()
            continue

        cog = props.CentreOfMass()

        # Face XY bounding box for aspect ratio
        fbb = Bnd_Box()
        brepbndlib.Add(face, fbb)
        fxmin, fymin, _, fxmax, fymax, _ = fbb.Get()
        fw = max(fxmax - fxmin, 1e-6)
        fh = max(fymax - fymin, 1e-6)
        aspect = max(fw, fh) / min(fw, fh)

        dist = math.hypot(cog.X() - cx, cog.Y() - cy)
        centrality = 1.0 - min(dist / half_diag, 1.0)

        # fill_score: fraction of the face bounding-box area that is actual
        # face material.  A solid die face ≈ 1.0; a stiffener ring ≈ 0.2–0.4.
        bbox_area = fw * fh
        fill = min(area / max(bbox_area, 1e-6), 1.0)

        raw.append(
            DieCandidate(
                face=face,
                z=cog.Z(),
                area=area,
                centroid_xy=(cog.X(), cog.Y()),
                centrality_score=centrality,
                fill_score=fill,
                aspect_ratio=aspect,
                score=0.0,
            )
        )
        exp.Next()

    if not raw:
        raise GPUAnalysisError(
            "No +Z-facing planar faces found in canonical shape — "
            "cannot identify die top"
        )

    # Compute scores now that we know the full range
    z_vals = [c.z for c in raw]
    z_min_c, z_max_c = min(z_vals), max(z_vals)
    z_range = max(z_max_c - z_min_c, 1e-6)

    for c in raw:
        z_sc    = min((c.z - z_min_c) / z_range, 1.0)
        c.score = 0.3 * c.centrality_score + 0.4 * z_sc + 0.3 * c.fill_score

    raw.sort(key=lambda c: c.score, reverse=True)
    top = raw[:_MAX_DIE_CANDS]

    LOGGER.info(
        "Top die candidate: z=%.3f mm  area=%.1f mm²  score=%.3f  "
        "centrality=%.3f  fill=%.3f  aspect=%.2f",
        top[0].z, top[0].area, top[0].score,
        top[0].centrality_score, top[0].fill_score, top[0].aspect_ratio,
    )
    return top


# ══════════════════════════════════════════════════════════════════════════════
#  Step 5 — Find the stiffener top face
# ══════════════════════════════════════════════════════════════════════════════

def find_stiffener_face(
    canonical_shape: TopoDS_Shape,
    aabb: tuple[float, float, float, float, float, float],
) -> tuple[TopoDS_Face, float]:
    """Identify the top face of the stiffener ring and return (face, canonical_z).

    The stiffener is a ring/frame around the die — it is centred on the module,
    sits high up, and has **low** material density near the centre (its bounding
    box area is much larger than its actual face area).  Scoring:

      centrality_score  0.3  ``1 − dist_from_XY_centre / half_diag_XY``
      z_score           0.4  ``(z − z_min) / (z_max − z_min)``
      inverse_fill      0.3  ``1 − face_area / (bbox_w × bbox_h)``

    A solid face scores 0 on *inverse_fill* (all area is solid → fill≈1 →
    inverse_fill≈0), while a ring/frame scores close to 1.

    Used as a **fallback** source for ``mounting_z`` when no screw holes are
    found.  The primary source is always the top of the classified screw holes.
    """
    xmin, ymin, zmin, xmax, ymax, zmax = aabb
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    half_diag = math.hypot(xmax - xmin, ymax - ymin) / 2.0 or 1.0

    # (face, z, centrality, inv_fill)
    cands: list[tuple[TopoDS_Face, float, float, float]] = []

    exp = TopExp_Explorer(canonical_shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        surf = BRep_Tool.Surface(face)
        if not surf.IsKind("Geom_Plane"):
            exp.Next()
            continue
        pln = Geom_Plane.DownCast(surf)
        n   = pln.Axis().Direction()
        n_z = -n.Z() if face.Orientation() == TopAbs_REVERSED else n.Z()
        if n_z < _PARALLEL_DOT:
            exp.Next()
            continue
        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        area = props.Mass()
        if area < _MIN_FACE_AREA:
            exp.Next()
            continue
        cog = props.CentreOfMass()
        fbb = Bnd_Box()
        brepbndlib.Add(face, fbb)
        fxmin, fymin, _, fxmax, fymax, _ = fbb.Get()
        fw = max(fxmax - fxmin, 1e-6)
        fh = max(fymax - fymin, 1e-6)
        fill     = min(area / max(fw * fh, 1e-6), 1.0)
        inv_fill = 1.0 - fill
        dist       = math.hypot(cog.X() - cx, cog.Y() - cy)
        centrality = 1.0 - min(dist / half_diag, 1.0)
        cands.append((face, cog.Z(), centrality, inv_fill))
        exp.Next()

    if not cands:
        raise GPUAnalysisError(
            "No +Z planar faces found — cannot identify stiffener face"
        )

    z_vals  = [c[1] for c in cands]
    z_min_c = min(z_vals)
    z_range = max(max(z_vals) - z_min_c, 1e-6)

    best_score  = -1.0
    best_face: TopoDS_Face | None = None
    best_z      = 0.0

    for face, z, centrality, inv_fill in cands:
        z_sc  = min((z - z_min_c) / z_range, 1.0)
        score = 0.3 * centrality + 0.4 * z_sc + 0.3 * inv_fill
        if score > best_score:
            best_score = score
            best_face  = face
            best_z     = z

    LOGGER.info(
        "Stiffener face: Z=%.3f mm  score=%.3f  (fallback mounting reference)",
        best_z, best_score,
    )
    return best_face, best_z  # type: ignore[return-value]


# ══════════════════════════════════════════════════════════════════════════════
#  Step 6 — Find vertical holes
# ══════════════════════════════════════════════════════════════════════════════

def _snap(v: float, grid: float = _HOLE_GRID_MM) -> float:
    """Round *v* to the nearest multiple of *grid*."""
    return round(v / grid) * grid


def find_holes(
    canonical_shape: TopoDS_Shape,
    assembly_z_extent: float,
) -> list[Hole]:
    """Detect all vertical cylindrical holes in the canonical shape.

    Cylindrical faces whose axis is NOT parallel to canonical Z (|dot| < 0.99)
    are silently discarded — they are horizontal bores, not bolt/pin holes.

    Faces belonging to the same hole (same XY axis location, snapped to a
    0.05 mm grid) are merged into a single Hole entry.  The representative
    diameter is 2 × min(radius) within the group so that chamfers/countersinks
    do not inflate the reported bore size.
    """
    # groups[key] = [repr_x, repr_y, [radii...], z_min, z_max, u_span_total]
    # u_span_total accumulates the angular coverage of all faces sharing the
    # same axis position.  Full holes reach ≥ 2π; edge fillets stay at ≈ π/2.
    groups: dict[tuple[float, float], list] = {}

    exp = TopExp_Explorer(canonical_shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        surf = BRep_Tool.Surface(face)

        if not surf.IsKind("Geom_CylindricalSurface"):
            exp.Next()
            continue

        cyl   = Geom_CylindricalSurface.DownCast(surf)
        ax    = cyl.Axis()
        d     = ax.Direction()

        if abs(d.Z()) < _PARALLEL_DOT:
            exp.Next()
            continue   # not vertical

        radius = cyl.Radius()
        if radius < _MIN_HOLE_RADIUS:
            exp.Next()
            continue   # connector pin, via, or other tiny cylinder

        loc = ax.Location()
        dir_z   = d.Z()   # ≈ ±1

        umin, umax, vmin, vmax = breptools.UVBounds(face)
        u_span = umax - umin          # angular coverage of this face (rad)
        # Canonical Z of the two extremes of the cylinder face
        z_lo = min(loc.Z() + vmin * dir_z, loc.Z() + vmax * dir_z)
        z_hi = max(loc.Z() + vmin * dir_z, loc.Z() + vmax * dir_z)

        key = (_snap(loc.X()), _snap(loc.Y()))
        if key not in groups:
            groups[key] = [loc.X(), loc.Y(), [radius], z_lo, z_hi, u_span]
        else:
            groups[key][2].append(radius)
            groups[key][3] = min(groups[key][3], z_lo)
            groups[key][4] = max(groups[key][4], z_hi)
            groups[key][5] += u_span

        exp.Next()

    if not groups:
        raise GPUAnalysisError(
            "No vertical cylindrical faces found — cannot detect screw/pin holes"
        )

    holes: list[Hole] = []
    n_partial = 0
    for x, y, radii, z_lo, z_hi, u_total in groups.values():
        if u_total < _MIN_ARC_RADIANS:
            # Partial arc (edge fillet, chamfer, rounded corner) — not a full bore.
            LOGGER.debug(
                "find_holes: skip partial arc @ (%.2f, %.2f)  "
                "u_total=%.2f rad (< %.2f)",
                x, y, u_total, _MIN_ARC_RADIANS,
            )
            n_partial += 1
            continue
        diameter = 2.0 * min(radii)
        depth    = z_hi - z_lo
        if depth < _MIN_HOLE_DEPTH:
            continue   # surface artefact (e.g. chamfer lip)
        is_through = depth >= _THROUGH_FRAC * assembly_z_extent
        holes.append(
            Hole(
                x=x,
                y=y,
                diameter=diameter,
                depth=depth,
                axis_z_top=z_hi,
                is_through=is_through,
            )
        )

    LOGGER.info(
        "find_holes: %d hole group(s) kept, %d partial arc(s) rejected",
        len(holes), n_partial,
    )
    return holes


# ══════════════════════════════════════════════════════════════════════════════
#  Step 7 — Classify holes into screws vs. pins
# ══════════════════════════════════════════════════════════════════════════════

def _gap_split(diameters: list[float]) -> list[list[float]]:
    """Split a sorted diameter list at its largest gap; returns 1 or 2 clusters."""
    if len(diameters) <= 1:
        return [list(diameters)]
    sd = sorted(diameters)
    gaps = [sd[i + 1] - sd[i] for i in range(len(sd) - 1)]
    gi   = int(np.argmax(gaps))
    if gaps[gi] < _GAP_THRESHOLD:
        return [sd]
    return [sd[: gi + 1], sd[gi + 1 :]]


def _has_face_above(
    shape: TopoDS_Shape,
    x: float,
    y: float,
    z_top: float,
    zmax: float,
    tol: float = 1e-3,
) -> bool:
    """Return True if any face in *shape* lies above *z_top* at column (x, y).

    Shoots a vertical ray downward from (x, y, zmax + 1).  Finds the highest
    face intersection.  If that intersection is more than ``_SKY_ABOVE_TOL``
    above *z_top*, some geometry is blocking the sky view → the hole is *not*
    open to sky.

    The test works correctly even when the ray passes through a hole void:
    for an open hole the highest face hit will be *at or below* z_top (the
    bottom of the bore or a face further down), so the hole is correctly
    classified as open.  Only when a connector housing or PCB body sits above
    the hole will the highest hit exceed ``z_top + _SKY_ABOVE_TOL``.
    """
    isector = IntCurvesFace_ShapeIntersector()
    isector.Load(shape, tol)
    z_src = zmax + 1.0
    line  = gp_Lin(gp_Pnt(x, y, z_src), gp_Dir(0.0, 0.0, -1.0))
    # param increases downward; search the full assembly height + margin.
    isector.Perform(line, 0.0, z_src + 1.0)
    n = isector.NbPnt()
    if n == 0:
        return False   # nothing in the path → definitely open
    top_hit = max(isector.Pnt(j).Z() for j in range(1, n + 1))
    return top_hit > z_top + _SKY_ABOVE_TOL


def _has_face_at_bottom(
    shape: TopoDS_Shape,
    x: float,
    y: float,
    z_lo: float,
    zmin: float,
    bore_radius: float = 0.0,
    tol: float = 1e-3,
) -> bool:
    """Return True if a cap face closes the bottom of the hole (→ blind hole).

    Mirrors ``_has_face_above`` for the opposite end of the cylinder.
    Shoots a ray downward from 1 mm above *z_lo*.

    * **Blind hole**: a flat cap face exists at *z_lo*; the ray hits it and
      the highest intersection is within ``_SKY_ABOVE_TOL`` of *z_lo* → True.
    * **Through hole**: no face at *(x, y, z_lo)* — the hole exits the
      assembly at the bottom — so no hit near *z_lo* → False.

    Special case: if *z_lo* is already at or below the assembly bottom
    (``z_lo ≤ zmin + _SKY_ABOVE_TOL``), the hole trivially exits the assembly
    and cannot have a cap → always returns False without ray casting.

    When *bore_radius* > 0 a second probe is fired just outside the bore
    (at *x + 1.5 × bore_radius*).  A genuine blind-hole cap is confined to
    the bore area, so the outer probe misses it.  An adjacent-part surface
    (e.g. the PCB top face sitting directly below a stiffener through-hole)
    extends far beyond the bore and is hit by both probes at the same Z.
    If the outer probe also hits within ``_SKY_ABOVE_TOL`` of *z_lo*, the
    face is classified as an external surface and the function returns False.
    """
    if z_lo <= zmin + _SKY_ABOVE_TOL:
        return False   # hole exits assembly at bottom — no cap possible

    z_src = z_lo + 1.0                          # 1 mm above hole bottom
    p_src = gp_Pnt(x, y, z_src)
    down  = gp_Dir(0.0, 0.0, -1.0)
    param_end = z_src - zmin + 1.0

    isector = IntCurvesFace_ShapeIntersector()
    isector.Load(shape, tol)
    isector.Perform(gp_Lin(p_src, down), 0.0, param_end)
    n = isector.NbPnt()
    if n == 0:
        return False   # nothing below → open bottom
    highest_hit = max(isector.Pnt(j).Z() for j in range(1, n + 1))
    if abs(highest_hit - z_lo) > _SKY_ABOVE_TOL:
        return False   # closest face is well below z_lo → open bottom

    # Primary probe found a face near z_lo.  Verify it is a cap (confined to
    # the bore) and not a large adjacent-part surface that happens to be flush
    # with the hole exit (e.g. the PCB top below a stiffener through-hole).
    if bore_radius > 0.0:
        r_probe = bore_radius * 1.5
        isector2 = IntCurvesFace_ShapeIntersector()
        isector2.Load(shape, tol)
        isector2.Perform(gp_Lin(gp_Pnt(x + r_probe, y, z_src), down), 0.0, param_end)
        n2 = isector2.NbPnt()
        if n2 > 0:
            hit2 = max(isector2.Pnt(j).Z() for j in range(1, n2 + 1))
            if abs(hit2 - z_lo) <= _SKY_ABOVE_TOL:
                # Face extends beyond the bore → external surface, not a cap.
                return False

    return True


def classify_holes(
    holes: list[Hole],
    aabb: tuple[float, float, float, float, float, float],
    canonical_shape: TopoDS_Shape | None = None,
) -> tuple[list[Hole], list[Hole]]:
    """Return ``(screw_holes, pin_holes)``.

    Three-step algorithm
    --------------------
    **Step 1 — Visible from the top** (requires *canonical_shape*)

    *1A — Z proximity.*  Only holes whose ``axis_z_top`` is within
    ``_STIFFENER_RECESS_DEPTH`` (1.5 mm) of the highest top survive.  Deeper
    holes (PCB-edge bores, connector cavities) are excluded entirely.

    *1B — Sky-view check.*  Among the near-top survivors, a downward ray from
    ``(x, y, zmax + 1)`` is fired.  If the highest face intersection is more
    than ``_SKY_ABOVE_TOL`` above ``axis_z_top``, solid material blocks the
    hole → excluded.

    All excluded holes appear in neither output list.

    **Step 2 — Through holes → screw holes**

    For each visible hole, a downward ray is fired from 1 mm above the hole
    bottom ``(x, y, z_lo + 1)``.  If no face is found within
    ``_SKY_ABOVE_TOL`` of *z_lo*, the cylinder axis exits the assembly at
    both ends without touching another CAD surface → **screw hole**.

    Holes whose bottom is already at the assembly floor
    (``z_lo ≤ zmin + _SKY_ABOVE_TOL``) are treated as through unconditionally.

    When *canonical_shape* is not available, ``Hole.is_through`` (depth ≥ 85 %
    of assembly height) is used as a fallback.

    **Step 3 — Remaining visible holes → pin holes**
    """
    if not holes:
        return [], []

    xmin, ymin, zmin, xmax, ymax, zmax = aabb

    # ── Step 1: visible from top ──────────────────────────────────────────────
    excluded: list[Hole] = []
    if canonical_shape is not None:
        # 1A: Z-proximity — keep holes near the top.
        # Through holes (is_through=True) are always kept regardless of Z: they
        # span most of the assembly height and their opening may sit below the
        # highest connector or guide-pin hole by more than _STIFFENER_RECESS_DEPTH.
        top_z_hole = max(h.axis_z_top for h in holes)
        top_cutoff  = top_z_hole - _STIFFENER_RECESS_DEPTH
        near_top    = [h for h in holes if h.axis_z_top >= top_cutoff or h.is_through]
        excluded    = [h for h in holes if h.axis_z_top <  top_cutoff and not h.is_through]
        LOGGER.info(
            "Step-1A Z-proximity: top_z=%.3f  cutoff=%.3f → "
            "%d near-top, %d deep (excluded)",
            top_z_hole, top_cutoff, len(near_top), len(excluded),
        )

        # 1B: sky-view
        open_holes: list[Hole] = []
        n_deep = len(excluded)
        for h in near_top:
            if _has_face_above(canonical_shape, h.x, h.y, h.axis_z_top, zmax):
                excluded.append(h)
            else:
                open_holes.append(h)
        LOGGER.info(
            "Step-1B sky-view: %d open, %d sky-blocked (excluded)",
            len(open_holes), len(excluded) - n_deep,
        )

        if not open_holes:
            LOGGER.warning("No holes visible from top — returning empty")
            return [], []
        holes = open_holes

    # ── Step 2: through (no bottom cap) → screw; else → pin ──────────────────
    screws: list[Hole] = []
    pins:   list[Hole] = []

    if canonical_shape is not None:
        n_through_fast = 0
        for h in holes:
            if h.is_through:
                # Depth already spans ≥85 % of assembly height — no bottom cap
                # is possible, and an adjacent-part surface (e.g. PCB top) must
                # not be mistaken for a cap face.
                screws.append(h)
                n_through_fast += 1
                continue
            z_lo = h.axis_z_top - h.depth
            if _has_face_at_bottom(canonical_shape, h.x, h.y, z_lo, zmin,
                                   bore_radius=h.diameter / 2.0):
                pins.append(h)    # cap face found → blind → pin
            else:
                screws.append(h)  # no cap → axis exits assembly → screw
        LOGGER.info(
            "Step-2 bottom-cap check: %d through (screws, %d via depth-fraction), "
            "%d capped (pins)",
            len(screws), n_through_fast, len(pins),
        )
    else:
        # Fallback: depth fraction (no shape available)
        screws = [h for h in holes if h.is_through]
        pins   = [h for h in holes if not h.is_through]
        LOGGER.info(
            "Step-2 depth-fraction fallback: %d through (screws), %d blind (pins)",
            len(screws), len(pins),
        )

    LOGGER.info(
        "classify_holes: %d screw(s), %d pin(s), %d excluded",
        len(screws), len(pins), len(excluded),
    )
    return screws, pins


# ══════════════════════════════════════════════════════════════════════════════
#  Step 8 — Build keep-out solid
# ══════════════════════════════════════════════════════════════════════════════

def _count_sub_shapes(shape: TopoDS_Shape, stype: int) -> int:
    """Count sub-shapes of the given TopAbs type (non-recursive via TopExp_Explorer)."""
    n = 0
    exp = TopExp_Explorer(shape, stype)
    while exp.More():
        n += 1
        exp.Next()
    return n


def build_keep_out(
    canonical_shape: TopoDS_Shape,
    mounting_z: float,
) -> TopoDS_Shape:
    """Return a keep-out solid above *mounting_z*, offset by the envelope tolerance.

    Preferred path (simple assemblies ≤ _MAX_SHAPES_SPLIT sub-shapes):
      BRepAlgoAPI_Splitter at mounting_z → fuse upper solids →
      BRepOffsetAPI_MakeOffsetShape offset.

    Fast path (complex assemblies or splitter failures):
      Walk existing solids/shells, keep those whose AABB top > mounting_z,
      return their combined AABB inflated by the tolerance.  This is O(n)
      and avoids expensive boolean operations on hundreds of fragments.
    """
    tol = get_tolerance("envelope").worst_case_outward

    # ── helper: single AABB box enclosing all *shapes* + tol ─────────────────
    def _combined_box(shapes: list[TopoDS_Shape]) -> TopoDS_Shape:
        combined = Bnd_Box()
        for s in shapes:
            brepbndlib.Add(s, combined)
        bxmin, bymin, bzmin, bxmax, bymax, bzmax = combined.Get()
        return BRepPrimAPI_MakeBox(
            gp_Pnt(bxmin - tol, bymin - tol, bzmin - tol),
            gp_Pnt(bxmax + tol, bymax + tol, bzmax + tol),
        ).Shape()

    # ── helper: fast upper-shape collection without boolean ops ──────────────
    def _upper_aabb_box() -> TopoDS_Shape:
        """Collect sub-shapes whose AABB intersects the region above mounting_z."""
        upper: list[TopoDS_Shape] = []
        for stype in (TopAbs_SOLID, TopAbs_SHELL):
            exp = TopExp_Explorer(canonical_shape, stype)
            while exp.More():
                sub = exp.Current()
                bb = Bnd_Box()
                brepbndlib.Add(sub, bb)
                _, _, _, _, _, ztop = bb.Get()
                if ztop > mounting_z:
                    upper.append(sub)
                exp.Next()
        if not upper:
            # Last resort: full-shape AABB
            LOGGER.warning("Keep-out: no sub-shapes above mounting_z — using full AABB")
            bxmin, bymin, _, bxmax, bymax, bzmax = _aabb(canonical_shape)
            return BRepPrimAPI_MakeBox(
                gp_Pnt(bxmin - tol, bymin - tol, mounting_z),
                gp_Pnt(bxmax + tol, bymax + tol, bzmax + tol),
            ).Shape()
        return _combined_box(upper)

    # ── pre-check complexity ──────────────────────────────────────────────────
    n_solids = _count_sub_shapes(canonical_shape, TopAbs_SOLID)
    n_shells  = _count_sub_shapes(canonical_shape, TopAbs_SHELL)
    n_total   = n_solids + n_shells

    if n_total > _MAX_SHAPES_SPLIT:
        LOGGER.info(
            "Keep-out: %d sub-shapes (solids=%d shells=%d) > threshold %d — "
            "using AABB fast path (%.3f mm inflation)",
            n_total, n_solids, n_shells, _MAX_SHAPES_SPLIT, tol,
        )
        return _upper_aabb_box()

    # ── split at mounting_z ───────────────────────────────────────────────────
    pln_face = BRepBuilderAPI_MakeFace(
        gp_Pln(gp_Pnt(0, 0, mounting_z), gp_Dir(0, 0, 1)),
        -5000.0, 5000.0, -5000.0, 5000.0,
    ).Shape()

    splitter = BRepAlgoAPI_Splitter()
    args = TopTools_ListOfShape();  args.Append(canonical_shape)
    tools = TopTools_ListOfShape(); tools.Append(pln_face)
    splitter.SetArguments(args)
    splitter.SetTools(tools)
    splitter.Build()

    upper_solids: list[TopoDS_Shape] = []
    if splitter.IsDone():
        exp = TopExp_Explorer(splitter.Shape(), TopAbs_SOLID)
        while exp.More():
            sol = topods.Solid(exp.Current())
            gp = GProp_GProps()
            brepgprop.VolumeProperties(sol, gp)
            if gp.CentreOfMass().Z() > mounting_z:
                upper_solids.append(sol)
            exp.Next()
        LOGGER.info(
            "Keep-out splitter OK — %d upper solid(s) retained", len(upper_solids)
        )
    else:
        LOGGER.warning("BRepAlgoAPI_Splitter failed — using AABB fast path")
        return _upper_aabb_box()

    if not upper_solids:
        LOGGER.warning("Keep-out: splitter produced no upper solids — using AABB fast path")
        return _upper_aabb_box()

    # ── too many pieces from splitter: combined AABB ──────────────────────────
    if len(upper_solids) > _MAX_FUSE_SOLIDS:
        LOGGER.info(
            "Keep-out: %d post-split solid(s) > threshold %d — combined AABB + %.3f mm",
            len(upper_solids), _MAX_FUSE_SOLIDS, tol,
        )
        return _combined_box(upper_solids)

    # ── fuse (few solids) ─────────────────────────────────────────────────────
    upper: TopoDS_Shape = upper_solids[0]
    for part in upper_solids[1:]:
        upper = BRepAlgoAPI_Fuse(upper, part).Shape()

    # ── offset outward ────────────────────────────────────────────────────────
    offsetter = BRepOffsetAPI_MakeOffsetShape()
    try:
        offsetter.PerformByJoin(
            upper, tol, 1e-3, BRepOffset_Skin, False, False, GeomAbs_Arc
        )
        if offsetter.IsDone():
            LOGGER.info("Keep-out: offset %.3f mm via PerformByJoin", tol)
            return offsetter.Shape()
        LOGGER.warning("PerformByJoin IsDone=False — combined AABB fallback")
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("PerformByJoin raised %s — combined AABB fallback", exc)

    return _combined_box(upper_solids)


# ══════════════════════════════════════════════════════════════════════════════
#  Debug STEP export (coloured)
# ══════════════════════════════════════════════════════════════════════════════

def _write_debug_step(
    path: str,
    input_shape: TopoDS_Shape,
    die_face_inp: TopoDS_Face,
    holes_inp: list[Hole],
    keep_out_inp: TopoDS_Shape,
    up_dir_inp: gp_Dir,
) -> None:
    """Write a colour-coded STEP file for visual inspection.

    Colours:
      * original shape   — light gray
      * die face         — red
      * keep-out solid   — green
      * through holes    — blue cylinders
      * blind holes      — orange cylinders
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    app = XCAFApp_Application.GetApplication()
    doc = TDocStd_Document("MDTV-Standard")
    app.NewDocument("MDTV-Standard", doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    surf_type = XCAFDoc_ColorType.XCAFDoc_ColorSurf

    def add_colored(shape: TopoDS_Shape, r: float, g: float, b: float) -> None:
        lbl = shape_tool.AddShape(shape)
        color_tool.SetColor(lbl, Quantity_Color(r, g, b, Quantity_TOC_RGB), surf_type)

    add_colored(input_shape, 0.75, 0.75, 0.75)   # gray
    add_colored(die_face_inp, 1.00, 0.00, 0.00)  # red
    add_colored(keep_out_inp, 0.00, 0.80, 0.20)  # green

    ux, uy, uz = up_dir_inp.X(), up_dir_inp.Y(), up_dir_inp.Z()
    for h in holes_inp:
        # Bottom of hole in 3-D input frame
        bot = gp_Pnt(
            h.x - h.depth * ux,
            h.y - h.depth * uy,
            h.axis_z_top - h.depth * uz,
        )
        try:
            ax2 = gp_Ax2(bot, up_dir_inp)
            cyl = BRepPrimAPI_MakeCylinder(ax2, h.diameter / 2.0, h.depth).Shape()
            if h.is_through:
                add_colored(cyl, 0.0, 0.3, 1.0)   # blue
            else:
                add_colored(cyl, 1.0, 0.6, 0.0)   # orange
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug(
                "Debug cylinder build failed for hole @ (%.2f,%.2f): %s",
                h.x, h.y, exc,
            )

    writer = STEPCAFControl_Writer()
    writer.Transfer(doc)
    status = writer.Write(path)
    if status == IFSelect_RetDone:
        LOGGER.info("Debug STEP written → %s", path)
    else:
        LOGGER.warning("Debug STEP write failed (status=%s) → %s", status, path)


# ══════════════════════════════════════════════════════════════════════════════
#  Inverse-transform helpers
# ══════════════════════════════════════════════════════════════════════════════

def _map_hole(hole: Hole, trsf_inv: gp_Trsf) -> Hole:
    """Transform a Hole from canonical frame back to the input frame."""
    p_top = gp_Pnt(hole.x, hole.y, hole.axis_z_top).Transformed(trsf_inv)
    p_bot = gp_Pnt(
        hole.x, hole.y, hole.axis_z_top - hole.depth
    ).Transformed(trsf_inv)
    new_depth = math.sqrt(
        (p_top.X() - p_bot.X()) ** 2
        + (p_top.Y() - p_bot.Y()) ** 2
        + (p_top.Z() - p_bot.Z()) ** 2
    )
    return Hole(
        x=p_top.X(),
        y=p_top.Y(),
        diameter=hole.diameter,   # invariant under rigid transform
        depth=new_depth,
        axis_z_top=p_top.Z(),
        is_through=hole.is_through,
    )


def _map_face(face: TopoDS_Face, trsf_inv: gp_Trsf) -> TopoDS_Face:
    return topods.Face(
        BRepBuilderAPI_Transform(face, trsf_inv, True).Shape()
    )


def _map_shape(shape: TopoDS_Shape, trsf_inv: gp_Trsf) -> TopoDS_Shape:
    return BRepBuilderAPI_Transform(shape, trsf_inv, True).Shape()


def _find_mounting_faces(
    canonical_shape: TopoDS_Shape,
    mounting_z: float,
    tol: float = _SURFACE_TOL,
) -> list[TopoDS_Face]:
    """Return all significant +Z-facing planar faces at *mounting_z* ± *tol*.

    These are the stiffener top faces that physically contact the cold plate.
    Faces smaller than ``_MIN_FACE_AREA`` are skipped.
    """
    faces: list[TopoDS_Face] = []
    exp = TopExp_Explorer(canonical_shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        surf = BRep_Tool.Surface(face)
        if not surf.IsKind("Geom_Plane"):
            exp.Next()
            continue
        pln = Geom_Plane.DownCast(surf)
        n   = pln.Axis().Direction()
        n_z = -n.Z() if face.Orientation() == TopAbs_REVERSED else n.Z()
        if n_z < _PARALLEL_DOT:
            exp.Next()
            continue
        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        if props.Mass() < _MIN_FACE_AREA:
            exp.Next()
            continue
        if abs(props.CentreOfMass().Z() - mounting_z) <= tol:
            faces.append(face)
        exp.Next()
    LOGGER.info(
        "_find_mounting_faces: %d face(s) at Z=%.3f ± %.3f mm",
        len(faces), mounting_z, tol,
    )
    return faces


# ══════════════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════════════

def analyze_gpu(
    shape: Union[TopoDS_Shape, str],
    debug: bool = False,
    debug_step_out: str | None = None,
) -> Union[GPUFeatures, tuple[GPUFeatures, AnalysisDebug]]:
    """Analyse a GPU module STEP file and extract cold-plate sizing features.

    Parameters
    ----------
    shape:
        A loaded ``TopoDS_Shape`` **or** a filesystem path to a STEP file.
        If a string, the file is loaded via ``read_step_single``.
    debug:
        When ``True`` return ``(GPUFeatures, AnalysisDebug)`` instead of just
        ``GPUFeatures``.
    debug_step_out:
        Optional path for a colour-coded debug STEP file (requires a writable
        directory).  Written after all analysis is complete; failures are
        logged as warnings, not raised.

    Returns
    -------
    GPUFeatures, or (GPUFeatures, AnalysisDebug) when *debug* is True.

    All coordinates in the returned objects are in the **input coordinate frame**
    regardless of the internal canonical Z-up working frame.

    Raises
    ------
    GPUAnalysisError
        On unrecoverable geometry failures (no planar faces, no die candidate,
        no mounting plane, no vertical cylinders).
    FileNotFoundError
        When *shape* is a path that does not exist (re-raised from step_reader).
    """
    # ── load ──────────────────────────────────────────────────────────────────
    if isinstance(shape, str):
        LOGGER.info("Loading STEP from %s", shape)
        input_shape: TopoDS_Shape = read_step_single(shape)
    else:
        input_shape = shape

    # ── detect up axis ────────────────────────────────────────────────────────
    up_dir = detect_up_axis(input_shape)
    up_dir_tuple = (up_dir.X(), up_dir.Y(), up_dir.Z())

    # ── build canonical transform and apply ───────────────────────────────────
    trsf     = canonical_transform(up_dir)
    trsf_inv = trsf.Inverted()
    canonical = BRepBuilderAPI_Transform(input_shape, trsf, True).Shape()

    # ── AABB (canonical) ──────────────────────────────────────────────────────
    aabb = _aabb(canonical)
    xmin, ymin, zmin, xmax, ymax, zmax = aabb
    z_extent = zmax - zmin
    cx_can, cy_can = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0

    _check_canonical_orientation(aabb)
    LOGGER.info(
        "Canonical AABB  X=[%.2f, %.2f]  Y=[%.2f, %.2f]  Z=[%.2f, %.2f]",
        xmin, xmax, ymin, ymax, zmin, zmax,
    )

    # ── die candidates ────────────────────────────────────────────────────────
    die_cands_can = find_die_candidates(canonical, aabb)
    top_die       = die_cands_can[0]
    die_z_can     = top_die.z

    # Die rect in canonical frame (XY bbox of top-die face)
    die_fbb = Bnd_Box()
    brepbndlib.Add(top_die.face, die_fbb)
    dxmin, dymin, _, dxmax, dymax, _ = die_fbb.Get()

    # ── holes ─────────────────────────────────────────────────────────────────
    holes_can = find_holes(canonical, z_extent)

    # ── classify holes ────────────────────────────────────────────────────────
    screw_can, pin_can = classify_holes(holes_can, aabb, canonical)

    # ── mounting plane: top of screw holes = stiffener seating surface ────────
    # The cold plate is screwed into the stiffener.  The top opening of the
    # screw holes IS the stiffener top surface, which is the true mounting
    # reference.  If (unexpectedly) no screws are found we fall back to the
    # stiffener face detector.
    if screw_can:
        mounting_z_can = max(h.axis_z_top for h in screw_can)
        LOGGER.info(
            "Mounting plane: Z=%.3f mm  (top of %d screw hole(s))",
            mounting_z_can, len(screw_can),
        )
    else:
        LOGGER.warning(
            "No screw holes classified — falling back to stiffener face "
            "for mounting_z"
        )
        _, mounting_z_can = find_stiffener_face(canonical, aabb)

    # ── mounting faces: stiffener top faces that contact the cold plate ───────
    mounting_faces_can = _find_mounting_faces(canonical, mounting_z_can)

    # ── keep-out ──────────────────────────────────────────────────────────────
    keep_out_can = build_keep_out(canonical, mounting_z_can)

    # ══════════════════════════════════════════════════════════════════════════
    #  Map everything back to the INPUT frame
    # ══════════════════════════════════════════════════════════════════════════

    # Scalar Z values: take a representative point on the axis and read its
    # input-frame Z component after the inverse rotation.
    top_z_inp      = gp_Pnt(cx_can, cy_can, zmax).Transformed(trsf_inv).Z()
    mounting_z_inp = gp_Pnt(cx_can, cy_can, mounting_z_can).Transformed(trsf_inv).Z()

    # die_rect: project the four canonical corners into input frame
    die_corners_can = [
        gp_Pnt(dxmin, dymin, die_z_can),
        gp_Pnt(dxmax, dymin, die_z_can),
        gp_Pnt(dxmin, dymax, die_z_can),
        gp_Pnt(dxmax, dymax, die_z_can),
    ]
    die_corners_inp = [p.Transformed(trsf_inv) for p in die_corners_can]
    inp_xs = [p.X() for p in die_corners_inp]
    inp_ys = [p.Y() for p in die_corners_inp]
    die_rect_inp: tuple[float, float, float, float] = (
        min(inp_xs), min(inp_ys), max(inp_xs), max(inp_ys)
    )

    # Geometry (faces / shapes) — BRepBuilderAPI_Transform with copy=True
    die_face_inp        = _map_face(top_die.face, trsf_inv)
    keep_out_inp        = _map_shape(keep_out_can, trsf_inv)
    screw_inp           = [_map_hole(h, trsf_inv) for h in screw_can]
    pin_inp             = [_map_hole(h, trsf_inv) for h in pin_can]
    all_holes_inp       = [_map_hole(h, trsf_inv) for h in holes_can]
    mounting_faces_inp  = [_map_face(f, trsf_inv) for f in mounting_faces_can]

    # ── assemble result ───────────────────────────────────────────────────────
    features = GPUFeatures(
        top_z=top_z_inp,
        die_rect=die_rect_inp,
        die_face=die_face_inp,
        keep_out_solid=keep_out_inp,
        screw_holes=screw_inp,
        pin_holes=pin_inp,
        mounting_z=mounting_z_inp,
        mounting_faces=mounting_faces_inp,
    )

    # ── optional debug STEP ───────────────────────────────────────────────────
    if debug_step_out:
        try:
            _write_debug_step(
                debug_step_out,
                input_shape,
                die_face_inp,
                all_holes_inp,
                keep_out_inp,
                up_dir,   # gp_Dir in input frame
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("debug_step_out write raised %s — continuing", exc)

    if not debug:
        return features

    # ── build AnalysisDebug ───────────────────────────────────────────────────
    # Die candidates in input frame
    dbg_cands: list[DieCandidate] = []
    for dc in die_cands_can:
        face_inp = _map_face(dc.face, trsf_inv)
        p_inp    = gp_Pnt(*dc.centroid_xy, dc.z).Transformed(trsf_inv)
        dbg_cands.append(
            DieCandidate(
                face=face_inp,
                z=p_inp.Z(),
                area=dc.area,
                centroid_xy=(p_inp.X(), p_inp.Y()),
                centrality_score=dc.centrality_score,
                fill_score=dc.fill_score,
                aspect_ratio=dc.aspect_ratio,
                score=dc.score,
            )
        )

    # Diameter clusters from canonical holes (before inverse transform;
    # diameter is invariant so this is the same either way)
    all_diams   = sorted({h.diameter for h in holes_can})
    diam_clusters = _gap_split(list(all_diams))

    dbg = AnalysisDebug(
        die_candidates=dbg_cands,
        all_holes_raw=all_holes_inp,
        hole_diameter_clusters=diam_clusters,
        assembly_bbox=aabb,
        detected_up_axis_original=up_dir_tuple,
        applied_transform=trsf,
    )
    return features, dbg


# ══════════════════════════════════════════════════════════════════════════════
#  3-D interactive visualizer  (requires PyVista; optional dependency)
# ══════════════════════════════════════════════════════════════════════════════

def visualize_gpu_features(
    features: GPUFeatures,
    shape: Union[TopoDS_Shape, str, None] = None,
    debug: AnalysisDebug | None = None,
    *,
    up: tuple[float, float, float] | None = None,
    show_keep_out: bool = False,
    deflection: float = 0.5,
    window_size: tuple[int, int] = (1400, 900),
    screenshot: str | None = None,
    off_screen: bool = False,
) -> "pv.Plotter":  # type: ignore[name-defined]
    """Display GPU module features in an interactive 3-D PyVista window.

    The plotter is fully interactive — rotate with left-drag, zoom with scroll,
    pan with middle-drag.  The window title bar shows keyboard shortcuts.

    Parameters
    ----------
    features:
        Result of :func:`analyze_gpu`.
    shape:
        Optional original assembly shape **or** path to the STEP file.
        When supplied the assembly is rendered as a translucent grey
        background mesh providing spatial context.
    debug:
        Optional :class:`AnalysisDebug` returned by
        ``analyze_gpu(debug=True)``.  Used to auto-detect the up-axis
        direction when *up* is not provided explicitly.
    up:
        Override the up-direction unit vector ``(ux, uy, uz)`` expressed in
        the **input coordinate frame**.  Defaults to
        ``debug.detected_up_axis_original`` when *debug* is available,
        otherwise ``(0, 0, 1)`` (Z-up).
    show_keep_out:
        Render the keep-out solid as a semi-transparent green envelope.
        Defaults to ``False`` — the keep-out is hidden by default because
        it can obscure the die face and holes for most inspection tasks.
    deflection:
        Linear deflection in mm for BRep → triangle mesh tessellation.
        Smaller values = finer mesh; 0.2–0.5 is usually sufficient.
    window_size:
        ``(width, height)`` of the render window in pixels.
    screenshot:
        If given, write a PNG screenshot to this path before returning.
    off_screen:
        Render without showing a window.  Useful for batch screenshot
        generation or CI.

    Returns
    -------
    pv.Plotter
        The active plotter (already shown / screenshot saved).

    Raises
    ------
    ImportError
        When PyVista is not installed in the current environment.

    Notes
    -----
    Colour key

    =============  =========  ===========================================
    Feature        Colour     Notes
    =============  =========  ===========================================
    Assembly       light grey semi-transparent background (optional)
    Keep-out zone  green      semi-transparent envelope (opt-in)
    Die face       red        highlighted with dark-red edges
    Screw holes    blue       per-hole cylinder
    Pin holes      orange+    one shade per diameter cluster
    Mounting plane yellow     disc at the lowest hole-bottom level
    =============  =========  ===========================================
    """
    # ── lazy PyVista import ───────────────────────────────────────────────────
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "PyVista is required for visualization:\n"
            "  conda install -c conda-forge pyvista"
        ) from exc

    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopLoc import TopLoc_Location

    # ── up-direction (unit vector in input frame) ─────────────────────────────
    if up is not None:
        up_arr = np.asarray(up, dtype=np.float64)
    elif debug is not None:
        up_arr = np.asarray(debug.detected_up_axis_original, dtype=np.float64)
    else:
        up_arr = np.array([0.0, 0.0, 1.0])
    up_arr = up_arr / np.linalg.norm(up_arr)

    # ── OCC shape → PyVista PolyData ──────────────────────────────────────────
    def _to_pv(
        occ_shape: TopoDS_Shape,
        defl: float = deflection,
    ) -> "pv.PolyData | None":
        BRepMesh_IncrementalMesh(occ_shape, defl, False, 0.5, True).Perform()
        verts: list[list[float]] = []
        face_cells: list[int] = []
        exp = TopExp_Explorer(occ_shape, TopAbs_FACE)
        while exp.More():
            face = topods.Face(exp.Current())
            loc  = TopLoc_Location()
            tri  = BRep_Tool.Triangulation(face, loc)
            if tri is None:
                exp.Next()
                continue
            trsf_loc = loc.Transformation()
            base = len(verts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf_loc)
                verts.append([p.X(), p.Y(), p.Z()])
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                if rev:
                    n2, n3 = n3, n2
                face_cells.extend([3, base + n1 - 1, base + n2 - 1, base + n3 - 1])
            exp.Next()
        if not verts:
            return None
        return pv.PolyData(
            np.array(verts, dtype=np.float32),
            np.array(face_cells, dtype=np.int32),
        )

    # ── Hole → capped cylinder PolyData ──────────────────────────────────────
    def _hole_cyl(hole: Hole) -> "pv.PolyData":
        top_3d = np.array([hole.x, hole.y, hole.axis_z_top])
        bot_3d = top_3d - max(hole.depth, 0.1) * up_arr
        center = (top_3d + bot_3d) * 0.5
        return pv.Cylinder(
            center=center.tolist(),
            direction=up_arr.tolist(),
            radius=hole.diameter * 0.5,
            height=max(hole.depth, 0.1),
            resolution=32,
            capping=True,
        )

    # ── lateral centroid + height range of a list of holes ───────────────────
    def _hole_stats(
        holes: list[Hole],
    ) -> tuple[np.ndarray, float, float]:
        """(lateral_centroid_3d, height_min, height_max) along up_arr."""
        pts     = np.array([[h.x, h.y, h.axis_z_top] for h in holes])
        heights = pts @ up_arr
        lateral = pts - heights[:, None] * up_arr
        return lateral.mean(axis=0), float(heights.min()), float(heights.max())

    # ── mesh bounds helper → centre point ────────────────────────────────────
    def _bounds_center(bounds: tuple) -> list[float]:
        """Convert PyVista bounds (xmin,xmax,ymin,ymax,zmin,zmax) to center."""
        return [
            (bounds[0] + bounds[1]) / 2,
            (bounds[2] + bounds[3]) / 2,
            (bounds[4] + bounds[5]) / 2,
        ]

    # ═════════════════════════════════════════════════════════════════════════
    #  Build scene
    # ═════════════════════════════════════════════════════════════════════════
    pl = pv.Plotter(
        window_size=list(window_size),
        off_screen=off_screen,
        title="GPU Module — Cold-Plate Feature Inspector",
    )
    pl.set_background("white")

    legend_entries: list[list[str]] = []
    label_pts:  list[list[float]] = []
    label_texts: list[str]        = []

    # ── 1. Assembly background (optional) ────────────────────────────────────
    if shape is not None:
        if isinstance(shape, str):
            LOGGER.info("visualize: loading assembly from %s", shape)
            shape = read_step_single(shape)
        LOGGER.info("visualize: tessellating assembly …")
        assy_pv = _to_pv(shape, defl=max(deflection * 2.0, 1.0))
        if assy_pv is not None:
            pl.add_mesh(
                assy_pv,
                color="lightgray",
                opacity=0.12,
                name="assembly",
                show_edges=False,
                smooth_shading=True,
            )

    # ── 2. Keep-out solid (green, semi-transparent, optional) ────────────────
    if show_keep_out:
        LOGGER.info("visualize: tessellating keep-out solid …")
        ko_pv = _to_pv(features.keep_out_solid)
        if ko_pv is not None:
            pl.add_mesh(
                ko_pv,
                color="#22cc44",
                opacity=0.22,
                name="keep_out",
                show_edges=False,
                smooth_shading=True,
            )
            legend_entries.append(["Keep-out zone", "#22cc44"])
            label_pts.append(_bounds_center(ko_pv.bounds))
            label_texts.append("Keep-out")

    # ── 3. Die face (red, with darker wire-frame edges) ───────────────────────
    LOGGER.info("visualize: tessellating die face …")
    die_pv = _to_pv(features.die_face, defl=max(deflection * 0.3, 0.05))
    if die_pv is not None:
        pl.add_mesh(
            die_pv,
            color="#dd2222",
            opacity=0.95,
            name="die_face",
            show_edges=True,
            edge_color="#660000",
            line_width=1.5,
            smooth_shading=True,
        )
        legend_entries.append(["Die face", "#dd2222"])
        # Size label: two largest extents of the die mesh AABB
        b = die_pv.bounds
        extents = sorted([b[1]-b[0], b[3]-b[2], b[5]-b[4]])
        die_label = f"Die  {extents[-1]:.1f} × {extents[-2]:.1f} mm"
        label_pts.append(_bounds_center(b))
        label_texts.append(die_label)
    else:
        LOGGER.warning("visualize: die face tessellation produced no triangles")

    # ── 4. Screw holes (blue cylinders) ──────────────────────────────────────
    if features.screw_holes:
        LOGGER.info(
            "visualize: rendering %d screw-hole cylinders …",
            len(features.screw_holes),
        )
        for i, h in enumerate(features.screw_holes):
            pl.add_mesh(
                _hole_cyl(h),
                color="#2255dd",
                opacity=0.80,
                name=f"screw_{i}",
                smooth_shading=True,
                show_edges=False,
            )
        d_scr = features.screw_holes[0].diameter
        legend_entries.append([f"Screw holes  ∅{d_scr:.1f} mm", "#2255dd"])
        lat_c, h_lo, h_hi = _hole_stats(features.screw_holes)
        sc_ctr = (lat_c + (h_lo + h_hi) * 0.5 * up_arr).tolist()
        label_pts.append(sc_ctr)
        label_texts.append(
            f"{len(features.screw_holes)} screws\n∅{d_scr:.1f} mm"
        )

    # ── 5. Pin holes (uniform orange) ─────────────────────────────────────────
    _PIN_COLOR = "#ff8800"
    if features.pin_holes:
        LOGGER.info(
            "visualize: rendering %d pin-hole cylinders …",
            len(features.pin_holes),
        )
        for i, h in enumerate(features.pin_holes):
            pl.add_mesh(
                _hole_cyl(h),
                color=_PIN_COLOR,
                opacity=0.70,
                name=f"pin_{i}",
                smooth_shading=True,
                show_edges=False,
            )
        legend_entries.append(["Pin holes", _PIN_COLOR])
        lat_c, h_lo, h_hi = _hole_stats(features.pin_holes)
        pin_ctr = (lat_c + (h_lo + h_hi) * 0.5 * up_arr).tolist()
        label_pts.append(pin_ctr)
        label_texts.append(f"{len(features.pin_holes)} pin holes")

    # ── 6. Mounting faces (yellow, highlighted) ───────────────────────────────
    if features.mounting_faces:
        LOGGER.info(
            "visualize: rendering %d mounting face(s) …",
            len(features.mounting_faces),
        )
        mount_pvs: list["pv.PolyData"] = []
        for i, mf in enumerate(features.mounting_faces):
            mf_pv = _to_pv(mf, defl=max(deflection * 0.5, 0.1))
            if mf_pv is None:
                continue
            pl.add_mesh(
                mf_pv,
                color="#ddcc00",
                opacity=0.85,
                name=f"mount_face_{i}",
                show_edges=True,
                edge_color="#aa7700",
                line_width=2.0,
                smooth_shading=True,
            )
            mount_pvs.append(mf_pv)

        if mount_pvs:
            legend_entries.append([
                f"Mounting faces ({len(mount_pvs)})", "#ddcc00"
            ])
            # Label at average centre of all mounting face bounding boxes
            centres = [_bounds_center(m.bounds) for m in mount_pvs]
            avg_centre = [
                sum(c[k] for c in centres) / len(centres) for k in range(3)
            ]
            label_pts.append(avg_centre)
            label_texts.append(
                f"Mounting\n({len(mount_pvs)} face"
                f"{'s' if len(mount_pvs) != 1 else ''})"
            )

    # ── 7. Point labels ────────────────────────────────────────────────────────
    if label_pts:
        pl.add_point_labels(
            label_pts,
            label_texts,
            font_size=11,
            point_size=5,
            text_color="black",
            point_color="black",
            shape="rounded_rect",
            shape_color="white",
            shape_opacity=0.75,
            always_visible=True,
            render_points_as_spheres=True,
        )

    # ── 8. Legend ──────────────────────────────────────────────────────────────
    if legend_entries:
        pl.add_legend(
            legend_entries,
            bcolor="white",
            border=True,
            size=(0.25, 0.30),
            loc="lower right",
        )

    # ── 9. Axes widget ─────────────────────────────────────────────────────────
    # PyVista 0.48.x has an internal bug where label_color is passed twice when
    # certain kwargs are combined — avoid that by using minimal arguments.
    try:
        pl.add_axes(line_width=3, xlabel="X", ylabel="Y", zlabel="Z")
    except TypeError:
        try:
            pl.add_axes()
        except Exception:
            pass

    # ── 10. Camera: isometric-ish view from above ──────────────────────────────
    pl.reset_camera()
    _view_dir = up_arr + 0.45 * np.array([0.60, 0.35, 0.25])
    _view_dir /= np.linalg.norm(_view_dir)
    _focal = np.array(pl.camera.focal_point)
    _dist  = pl.camera.distance
    pl.camera.position = (_focal + _view_dir * _dist).tolist()
    pl.camera.up       = up_arr.tolist()
    pl.reset_camera()

    # ── 11. Screenshot / show ──────────────────────────────────────────────────
    if screenshot:
        LOGGER.info("visualize: saving screenshot → %s", screenshot)
        pl.screenshot(screenshot, return_img=False)

    if not off_screen:
        pl.show()

    return pl


# ══════════════════════════════════════════════════════════════════════════════
#  __main__ — quick smoke-test on the OAM R2V1 8 mm module
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys as _sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-8s  %(name)s  %(message)s",
        stream=_sys.stdout,
    )

    _STP = "OAM_R2.0V1.0_ME_20230928/3D/OAM_R2V1_8MM.stp"
    _DBG = "data/debug/gpu_analysis_debug.stp"
    _VIS = "--vis" in _sys.argv           # pass --vis to open the 3-D viewer

    result = analyze_gpu(_STP, debug=True, debug_step_out=_DBG)
    feat, dbg = result  # type: ignore[misc]

    # Keep-out volume
    _kp = GProp_GProps()
    brepgprop.VolumeProperties(feat.keep_out_solid, _kp)
    kp_vol = _kp.Mass()

    print()
    print("══════════════════  GPU Analysis Summary  ══════════════════")
    print(f"  Input STEP              : {_STP}")
    print(f"  Detected up axis        : ({dbg.detected_up_axis_original[0]:+.3f},"
          f" {dbg.detected_up_axis_original[1]:+.3f},"
          f" {dbg.detected_up_axis_original[2]:+.3f})")
    print(f"  Assembly AABB (canon.)  : "
          + "  ".join(f"{v:.2f}" for v in dbg.assembly_bbox) + " mm")
    print(f"  top_z                   : {feat.top_z:.3f} mm")
    print(f"  mounting_z              : {feat.mounting_z:.3f} mm")
    print(f"  die_rect                : "
          + "  ".join(f"{v:.3f}" for v in feat.die_rect) + " mm")
    print(f"  Screw holes ({len(feat.screw_holes):2d}):")
    for h in feat.screw_holes:
        print(f"    ∅{h.diameter:.2f} mm  @ ({h.x:7.2f}, {h.y:7.2f})  "
              f"depth={h.depth:.2f}  through={h.is_through}")
    print(f"  Pin holes   ({len(feat.pin_holes):2d}):")
    for h in feat.pin_holes:
        print(f"    ∅{h.diameter:.2f} mm  @ ({h.x:7.2f}, {h.y:7.2f})  "
              f"depth={h.depth:.2f}  through={h.is_through}")
    print(f"  Diameter clusters       : {dbg.hole_diameter_clusters}")
    print(f"  Die candidates (top {len(dbg.die_candidates)}):")
    for i, dc in enumerate(dbg.die_candidates):
        print(f"    [{i}] score={dc.score:.3f}  z={dc.z:.3f}  "
              f"area={dc.area:.1f} mm²  centrality={dc.centrality_score:.3f}")
    print(f"  keep_out_solid volume   : {kp_vol:.1f} mm³")
    print(f"  Debug STEP              : {_DBG}")
    print("════════════════════════════════════════════════════════════")

    if _VIS:
        print()
        print("Launching interactive 3-D visualizer …")
        print("  • Left-drag   : rotate")
        print("  • Scroll      : zoom")
        print("  • Middle-drag : pan")
        print("  • Q / Esc     : close window")
        visualize_gpu_features(
            feat,
            shape=_STP,      # render assembly as translucent background
            debug=dbg,
        )
    else:
        print()
        print("Tip: run with --vis to open the interactive 3-D visualizer.")
