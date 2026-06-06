# `cold_plate/gpu_analysis.py`

Analyses a GPU module STEP file and extracts every geometric feature needed to
size and place a parametric cold plate — die footprint, mounting plane, fastener
holes, and a keep-out envelope — all returned in the **input coordinate frame**
of the STEP file.

---

## Table of contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Project layout](#project-layout)
4. [Quick start](#quick-start)
5. [Public API](#public-api)
   - [`analyze_gpu`](#analyze_gpu)
   - [Data classes](#data-classes)
   - [Standalone functions](#standalone-functions)
   - [Exceptions](#exceptions)
6. [Algorithm walkthrough](#algorithm-walkthrough)
   - [Step 1 — Up-axis detection](#step-1--up-axis-detection)
   - [Step 2 — Canonical transform](#step-2--canonical-transform)
   - [Step 3 — Sanity check](#step-3--sanity-check)
   - [Step 4 — Die candidates](#step-4--die-candidates)
   - [Step 5 — Mounting plane](#step-5--mounting-plane)
   - [Step 6 — Hole detection](#step-6--hole-detection)
   - [Step 7 — Hole classification](#step-7--hole-classification)
   - [Step 8 — Keep-out solid](#step-8--keep-out-solid)
   - [Step 9 — Inverse mapping](#step-9--inverse-mapping)
7. [Tuning constants](#tuning-constants)
8. [Debug STEP output](#debug-step-output)
9. [Coordinate-frame contract](#coordinate-frame-contract)
10. [Known limitations and edge cases](#known-limitations-and-edge-cases)
11. [Logging](#logging)

---

## Overview

```
cold_plate/
├── gpu_analysis.py   ← this module
├── tolerances.py     ← ±0.1 mm envelope tolerance (placeholder)
├── footprint.py      ← sizes the cold-plate footprint   (downstream)
├── generator.py      ← parametric cold-plate generator  (downstream)
├── topshape.py       ← top-surface shape logic           (downstream)
├── verify.py         ← geometric verification            (downstream)
└── pipeline.py       ← orchestration                     (downstream)

load_cad/
└── step_reader.py    ← STEP loader (read_step_single)
```

`gpu_analysis.py` is the **first stage** in the pipeline. Its output
(`GPUFeatures`) is consumed by `footprint.py` to produce the cold-plate
footprint, which is then handed to `generator.py`.

---

## Requirements

| Dependency | Version tested | Notes |
|---|---|---|
| **Python** | 3.13 | 3.10+ should work |
| **pythonocc-core** | 7.9.3 | conda-forge package |
| **NumPy** | 2.4+ | only used for `argmax` and `median` |

### Conda environment (recommended)

The `dfxCooler` environment at `/home/rui/miniforge3/envs/dfxCooler` already
has everything installed.

```bash
# activate
conda activate dfxCooler

# or run without activating
/home/rui/miniforge3/envs/dfxCooler/bin/python cold_plate/gpu_analysis.py
```

To create a fresh environment from scratch:

```bash
conda create -n my_env python=3.13
conda activate my_env
conda install -c conda-forge pythonocc-core numpy
```

---

## Project layout

All commands below assume the **project root** as the working directory:

```
/home/rui/dev/Cold-Plate-Design/
```

The `cold_plate/` and `load_cad/` directories must both be importable from
there. `gpu_analysis.py` inserts the project root into `sys.path` at import
time so no `PYTHONPATH` manipulation is needed when running directly.

---

## Quick start

### Smoke test (built-in `__main__`)

Runs the full analysis on the OAM R2V1 8 mm module and writes a coloured debug
STEP file:

```bash
cd /home/rui/dev/Cold-Plate-Design
conda activate dfxCooler

python cold_plate/gpu_analysis.py
```

Expected output (abridged):

```
INFO      detect up axis : (+0.000, +1.000, +0.000) — bucket area=46709.8 mm²
INFO      canonical AABB : X=[-51.01, 51.01]  Y=[-85.01, 85.01]  Z=[-13.21, 6.98]
INFO      top die        : z=1.570 mm  area=17208.6 mm²  score=0.894
INFO      mounting plane : Z=-0.200 mm  (face area=6746.7 mm²)
INFO      holes found    : 64 groups
INFO      hole class.    : diameter gap-split → 4 screw(s), 60 pin(s)
INFO      keep-out       : 384 sub-shapes > threshold 50 — AABB fast path

══════════════════  GPU Analysis Summary  ══════════════════
  Detected up axis        : (+0.000, +1.000, +0.000)
  top_z                   : 0.000 mm
  mounting_z              : -0.000 mm
  die_rect                : -51.000  1.570  51.000  1.570 mm
  Screw holes ( 4):
    ∅10.00 mm  @ (  47.50,   3.37)  depth=1.80  through=False
    ...
  keep_out_solid volume   : 354655.0 mm³
  Debug STEP              : data/debug/gpu_analysis_debug.stp
════════════════════════════════════════════════════════════
```

The debug STEP is written to `data/debug/gpu_analysis_debug.stp` and can be
opened in FreeCAD, CATIA, or any AP214-capable viewer.

### In code

```python
from cold_plate.gpu_analysis import analyze_gpu, GPUFeatures

# ── minimal usage ──────────────────────────────────────────────────────────
feat: GPUFeatures = analyze_gpu("path/to/module.stp")

print(f"die rect  : {feat.die_rect}")        # (xmin, ymin, xmax, ymax) mm
print(f"top_z     : {feat.top_z:.3f} mm")
print(f"mount_z   : {feat.mounting_z:.3f} mm")
print(f"screws    : {len(feat.screw_holes)}")
print(f"pins      : {len(feat.pin_holes)}")

# ── with debug info ────────────────────────────────────────────────────────
from cold_plate.gpu_analysis import AnalysisDebug

feat, dbg = analyze_gpu(
    "path/to/module.stp",
    debug=True,
    debug_step_out="out/debug.stp",   # coloured STEP; directory is created
)

print(f"up axis   : {dbg.detected_up_axis_original}")
print(f"top candidate score: {dbg.die_candidates[0].score:.3f}")

# ── pass a pre-loaded shape ────────────────────────────────────────────────
from load_cad.step_reader import read_step_single

shape = read_step_single("module.stp")
feat  = analyze_gpu(shape)
```

---

## Public API

### `analyze_gpu`

```python
def analyze_gpu(
    shape: TopoDS_Shape | str,
    debug: bool = False,
    debug_step_out: str | None = None,
) -> GPUFeatures | tuple[GPUFeatures, AnalysisDebug]:
```

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `shape` | `TopoDS_Shape` or `str` | Loaded OCC shape **or** filesystem path to a STEP file. Strings are loaded via `read_step_single`. |
| `debug` | `bool` | When `True`, returns `(GPUFeatures, AnalysisDebug)` instead of just `GPUFeatures`. |
| `debug_step_out` | `str \| None` | Optional path for a colour-coded STEP file. The parent directory is created if absent. Write failures are logged as warnings and do not abort the analysis. |

**Returns** `GPUFeatures`, or `(GPUFeatures, AnalysisDebug)` when `debug=True`.

All coordinates in the returned structures are in the **input coordinate
frame** of the STEP file, regardless of how the file is oriented internally.

**Raises**

| Exception | When |
|---|---|
| `GPUAnalysisError` | Fatal geometry failure: no planar faces, no die candidate, no mounting plane, no vertical cylinders. |
| `FileNotFoundError` | `shape` is a string path that does not exist. |
| `StepReadError` | STEP file is malformed or empty. |

---

### Data classes

#### `Hole`

One detected bolt or pin hole. All coordinates are in the input frame.

```python
@dataclass
class Hole:
    x: float          # X of the hole axis (mm)
    y: float          # Y of the hole axis (mm)
    diameter: float   # bore diameter = 2 × min(radius) across all cylinder faces (mm)
    depth: float      # axial length of the hole (mm)
    axis_z_top: float # Z of the opening on the cold-plate side (mm)
    is_through: bool  # True when depth ≥ 85 % of the assembly height
```

The **3-D position** of the hole opening is `(x, y, axis_z_top)`.  
The **bottom** of the hole is `(x − depth·ux, y − depth·uy, axis_z_top − depth·uz)`,
where `(ux, uy, uz)` is the detected up-axis direction in the input frame.

#### `GPUFeatures`

The primary result returned by `analyze_gpu`.

```python
@dataclass
class GPUFeatures:
    top_z: float                                  # Z of assembly top (input frame)
    die_rect: tuple[float, float, float, float]   # (xmin, ymin, xmax, ymax) mm
    die_face: TopoDS_Face                         # exact OCC face geometry
    keep_out_solid: TopoDS_Shape                  # keep-out volume above mounting_z
    screw_holes: list[Hole]                       # cold-plate attachment screws
    pin_holes: list[Hole]                         # alignment/guide pins
    mounting_z: float                             # Z of screw-hole tops = stiffener seating surface (input frame)
```

**`die_rect`** is the axis-aligned bounding rectangle of the die thermal
contact face projected onto the input XY plane.  For STEP files whose up-axis
is not Z, the rectangle may be degenerate in the Y direction; use `die_face`
directly for exact geometry.

**`keep_out_solid`** is a conservative envelope of everything above
`mounting_z`, inflated by the envelope tolerance (default ±0.1 mm). The cold
plate must not penetrate this solid.

#### `DieCandidate`

One entry in the ranked list of candidate die-top faces returned in
`AnalysisDebug`.

```python
@dataclass
class DieCandidate:
    face: TopoDS_Face
    z: float                         # Z of face centroid (input frame)
    area: float                      # face area (mm²)
    centroid_xy: tuple[float, float] # (X, Y) of centroid (input frame)
    centrality_score: float          # 0–1; 1 = perfectly centred
    fill_score: float                # area / (bbox_w × bbox_h); 1 = solid face, ~0.2 = ring/frame
    aspect_ratio: float              # long / short side of face bounding box
    score: float                     # composite score (higher = more likely die)
```

`score = 0.3 × centrality_score + 0.4 × z_score + 0.3 × fill_score`

Rank 0 (`die_candidates[0]`) is the face selected as the die top.

#### `AnalysisDebug`

Extra diagnostic data returned when `debug=True`.

```python
@dataclass
class AnalysisDebug:
    die_candidates: list[DieCandidate]          # top-5 scored faces (input frame)
    all_holes_raw: list[Hole]                   # all holes before classification
    hole_diameter_clusters: list[list[float]]   # 1 or 2 diameter groups
    assembly_bbox: tuple[float,float,float,float,float,float]  # canonical AABB
    detected_up_axis_original: tuple[float,float,float]        # input frame
    applied_transform: gp_Trsf                 # rotation: input → canonical Z-up
```

`assembly_bbox` is always in the **canonical** (Z-up) frame, not the input
frame, because it is used internally by the algorithm.

---

### Standalone functions

These are the individual analysis steps. They can be called directly for
testing or for building custom pipelines.

```python
detect_up_axis(shape: TopoDS_Shape) -> gp_Dir
```
Returns the dominant planar-face-normal direction (the module's physical "up")
as a `gp_Dir` in the input frame.

```python
canonical_transform(up: gp_Dir) -> gp_Trsf
```
Returns a rigid-body rotation that maps `up` → `(0, 0, 1)`.

```python
find_die_candidates(
    canonical_shape: TopoDS_Shape,
    aabb: tuple[float,float,float,float,float,float],
) -> list[DieCandidate]
```
Scores all +Z-facing planar faces and returns the top `_MAX_DIE_CANDS` (5) in
descending score order. **Operates in canonical frame.**

```python
find_stiffener_face(
    canonical_shape: TopoDS_Shape,
    aabb: tuple[float, float, float, float, float, float],
) -> tuple[TopoDS_Face, float]
```
Identifies the stiffener ring top face and returns `(face, canonical_z)`.
Used as a fallback source for `mounting_z` when no screw holes are found.

```python
find_holes(
    canonical_shape: TopoDS_Shape,
    assembly_z_extent: float,
) -> list[Hole]
```
Detects all vertical cylindrical holes with radius ≥ 1 mm and depth ≥ 0.5 mm.
**Returns holes in canonical frame.**

```python
classify_holes(
    holes: list[Hole],
    die_rect_can: tuple[float,float,float,float],
    aabb: tuple[float,float,float,float,float,float],
) -> tuple[list[Hole], list[Hole]]
```
Returns `(screw_holes, pin_holes)`.

```python
build_keep_out(
    canonical_shape: TopoDS_Shape,
    mounting_z: float,
) -> TopoDS_Shape
```
Returns the keep-out solid in canonical frame.

---

### Exceptions

```python
class GPUAnalysisError(RuntimeError): ...
```

Raised for unrecoverable geometry failures. Wraps a descriptive message
identifying which step failed and why.

---

## Algorithm walkthrough

### Step 1 — Up-axis detection

**Function:** `detect_up_axis(shape)`

STEP files from different CAD tools use different "up" axes (Z-up in most
mechanical CAD; Y-up in many electronic assembly tools). This step detects
the real up axis from geometry instead of relying on file metadata.

**Method:** Bin every planar face's outward normal into the nearest of the six
principal-axis buckets (±X, ±Y, ±Z) weighted by face area. The bucket with the
highest total area wins. The PCB top surface, stiffener top, and die lid all
share the same normal and collectively dominate the total.

```
bucket areas (OAM R2V1 8 mm):
  +Y  →  46 709 mm²  ← winner (Y-up file)
  −Y  →   1 231 mm²
  +X  →     ...
```

### Step 2 — Canonical transform

**Function:** `canonical_transform(up)`

Computes a `gp_Trsf` rotation that maps the detected up-axis to `(0, 0, 1)`
(canonical Z-up). This lets all subsequent geometry steps assume a fixed
orientation without special-casing Y-up or X-up files.

Degenerate cases:
- `up ≈ +Z` → identity
- `up ≈ −Z` → 180° rotation about X
- General case → `gp_Trsf.SetRotation(up × Z, acos(up · Z))`

The inverse transform `trsf.Inverted()` is stored and applied to all results
before returning (Step 9).

### Step 3 — Sanity check

**Function:** `_check_canonical_orientation(aabb)`

After rotation, the assembly Z-extent should be the thinnest of the three
dimensions (OAM modules are flat PCBs). If it is not, a `WARNING` is logged —
the up-axis detection may have chosen a wrong axis — but analysis continues.

```
OAM R2V1 8 mm canonical extents:
  X  102.0 mm   Y  170.0 mm   Z  20.2 mm  ← thinnest ✓
```

### Step 4 — Die candidates

**Function:** `find_die_candidates(canonical_shape, aabb)`

Finds the thermal contact face (IHS lid top, die top, or equivalent). Only
faces with:
- Normal aligned to `+Z` (`dot > 0.99`)
- Area ≥ 1 mm²

…are considered. Each is scored:

| Component | Weight | Meaning |
|---|---|---|
| `centrality_score` | 0.3 | `1 − dist_from_XY_centre / half_diag_XY` — favours faces near the centre of the module footprint |
| `z_score` | 0.4 | `(z − z_min) / (z_max − z_min)` — favours faces higher up |
| `fill_score` | 0.3 | `face_area / (bbox_w × bbox_h)` — favours solid faces; penalises stiffener rings whose hollow centre inflates the bounding box |

The top 5 are returned; rank 0 is used as the die face.

### Step 5 — Stiffener top / mounting plane

**Primary:** top opening of classified screw holes (`max(h.axis_z_top for h in screw_holes)`)

**Fallback function:** `find_stiffener_face(canonical_shape, aabb)` → `(face, z)`

The cold plate contacts the die face directly (via TIM).  The cold plate is
**screwed into the stiffener ring** that surrounds the die.  The top opening of
the screw bores sits flush with the stiffener top surface — that surface is the
true mounting reference for standoff and thickness calculations.

The primary source for `mounting_z` is therefore the top of the classified
screw holes, which is cheap and geometrically exact.  If the screw classifier
finds nothing, `find_stiffener_face` is called as a fallback:

| Score term | Weight | Formula |
|---|---|---|
| `centrality_score` | 0.3 | face centroid near module centre |
| `z_score` | 0.4 | higher faces preferred |
| `inverse_fill` | 0.3 | `1 − area/(bbox_w × bbox_h)` — ring/frame shapes score high; solid faces score low |

### Step 6 — Hole detection

**Function:** `find_holes(canonical_shape, assembly_z_extent)`

**Filters:**
1. Surface type must be `Geom_CylindricalSurface`
2. Axis must be parallel to canonical Z (`|axis · Z| > 0.99`)
3. Radius ≥ `_MIN_HOLE_RADIUS` (1.0 mm) — eliminates BGA/connector pins
4. Computed depth ≥ `_MIN_HOLE_DEPTH` (0.5 mm) — eliminates chamfer lips

The OAM R2V1 8 mm STEP contains ~1990 tiny cylinders (r = 0.17–0.8 mm) from
edge-connector pins that would otherwise flood the results. After filtering, 64
meaningful fastener holes remain.

**Grouping:** Cylinder faces belonging to the same bore share the same axis XY
position. Faces are grouped by `(round(x/0.05)×0.05, round(y/0.05)×0.05)`.
Within each group:
- `diameter = 2 × min(radius)` — the smallest radius is the bore (larger ones
  are chamfers or counterbores)
- `depth = z_max − z_min` across all faces in the group
- `is_through = depth ≥ 0.85 × assembly_z_extent`

### Step 7 — Hole classification

**Function:** `classify_holes(holes, die_rect_can, aabb, canonical_shape)`

Three-stage, purely geometric classifier — no diameter assumptions.

**Stage 0 — Open to sky (two sub-steps)**

*Step A — Z proximity.*

```
top_z_hole = max(h.axis_z_top for h in holes)
top_cutoff  = top_z_hole − _STIFFENER_RECESS_DEPTH   # default 1.5 mm
```

Only holes with `axis_z_top ≥ top_cutoff` survive.  All others — PCB-edge bores,
chassis holes, connector cavities — are immediately classified as **pin holes**.
This step needs no ray casting and is immune to the open-shell gaps typical in
PCB/connector geometry.

*Step B — Solid occlusion check.*

For each surviving near-top hole, a vertical ray is shot downward from
`(x, y, zmax + 1)` using `IntCurvesFace_ShapeIntersector` (works on both
closed solids and open shells).  The **highest** face intersection is found.
If `highest_hit_z > axis_z_top + _SKY_ABOVE_TOL` (0.5 mm), solid material
blocks the view from above → **pin hole**.

> **Why two steps?**  GPU module PCB and connector bodies are typically modelled
> as *open shells* with geometry gaps, so a ray passing through a PCB-level hole
> may miss the open-shell "roof" entirely.  Step A rejects those holes on Z level
> alone.  Step B catches the (rare) case where a solid cover plate sits over a
> stiffener hole.

**Stage 1 — Has a flat surface on top**

```
max_z_top  = max(h.axis_z_top for h in open_holes)
surface_z  = max_z_top − _SURFACE_TOL          # default 0.5 mm
```

Holes with `axis_z_top ≥ surface_z` open flush with the stiffener face.
All others → **pin holes**.

**Stage 2 — Radial split of surface holes**

Among the surface holes, rank by Euclidean distance from the module XY centre.
Find the largest gap in the radial-score list.  If gap ≥ `_RADIAL_GAP_MIN` (0.02):

- Outermost group → **screw holes**
- Inner surface holes → pin holes (alignment pins, guide holes, etc.)

For the OAM R2V1 module:
- Stage 0A: `top_z = 6.570 mm`, `cutoff = 5.070 mm` → 12 near-top, 52 deep
- Stage 0B: 0 solid-blocked → **12 open-to-sky holes**
- Stage 1: 8 at `z_top = 6.570 mm` (stiffener top), 4 below (stiffener recess)
- Stage 2 (gap = 0.040): 4 outermost ∅4 mm → **screws**; 4 ∅2.5 mm → pins
- Result: **4 screw holes, 60 pin holes**

### Step 8 — Keep-out solid

**Function:** `build_keep_out(canonical_shape, mounting_z)`

Produces a conservative solid bounding everything above `mounting_z`, inflated
by the envelope tolerance (`get_tolerance("envelope").worst_case_outward`,
default 0.1 mm). The cold plate must not intersect this volume.

**Three-tier strategy:**

```
n_shapes = n_solids + n_shells in the input shape

if n_shapes > 50  (complex assembly — e.g. OAM with 384 sub-shapes)
    ── AABB fast path ──────────────────────────────────────────────
    Walk all solids + shells. Keep those whose AABB top > mounting_z.
    Return combined AABB + tolerance.  O(n), no boolean ops.

elif splitter yields ≤ 30 upper solids
    ── Preferred path ──────────────────────────────────────────────
    BRepAlgoAPI_Splitter at mounting_z
    → fuse upper solids (BRepAlgoAPI_Fuse chain)
    → BRepOffsetAPI_MakeOffsetShape.PerformByJoin

    Fallback on exception or IsDone=False:
    → combined AABB of upper solids + tolerance

else (splitter yields > 30 upper solids)
    ── Post-split AABB ─────────────────────────────────────────────
    combined AABB of upper solids + tolerance
```

The threshold of 50 sub-shapes guards against a specific OCC behaviour: the
`BRepAlgoAPI_Splitter` converts each of N open shells into ~2 closed solids at
the cut plane, so a 363-shell assembly inflates to ~700 result solids, making
the splitter take several minutes. Counting sub-shapes first costs only O(n)
topology traversal.

### Step 9 — Inverse mapping

All canonical-frame results are rotated back to the input frame using
`trsf.Inverted()`:

| Feature | Method |
|---|---|
| `die_face`, `keep_out_solid` | `BRepBuilderAPI_Transform(shape, trsf_inv, copy=True)` |
| `top_z`, `mounting_z` | `gp_Pnt(cx_can, cy_can, z_can).Transformed(trsf_inv).Z()` |
| `die_rect` | Four canonical corners transformed; input-frame X and Y min/max taken |
| Each `Hole` | Top and bottom axis points transformed; depth recomputed as 3-D distance (invariant under rotation) |

---

## Tuning constants

All tuning constants are module-level variables and can be overridden at
runtime:

```python
import cold_plate.gpu_analysis as ga

ga._MIN_HOLE_RADIUS = 0.75   # include smaller alignment pins
ga._SURFACE_TOL     = 1.0    # widen the stiffener-surface band to 1 mm
```

| Constant | Default | Effect |
|---|---|---|
| `_PARALLEL_DOT` | `0.99` | `\|cos θ\|` threshold for "axis parallel to canonical Z". Raise to reject slightly tilted holes/faces. |
| `_HOLE_GRID_MM` | `0.05` | Grid resolution (mm) for grouping cylinder axes. Lower values merge fewer faces per hole. |
| `_THROUGH_FRAC` | `0.85` | Minimum ratio of hole depth to assembly height to count as "through". |
| `_MIN_FACE_AREA` | `1.0` | mm². Planar faces smaller than this are skipped for die scoring. |
| `_MAX_DIE_CANDS` | `5` | Number of die candidates retained and returned in `AnalysisDebug`. |
| `_GAP_THRESHOLD` | `0.3` | mm. Minimum diameter gap for `_gap_split` (used by `AnalysisDebug.hole_diameter_clusters`). |
| `_MIN_HOLE_RADIUS` | `1.0` | mm. Cylinders smaller than this are connector pins, not fastener holes. |
| `_MIN_HOLE_DEPTH` | `0.5` | mm. Shallower cylinders are surface artefacts (chamfer lips). |
| `_STIFFENER_RECESS_DEPTH` | `1.5` | mm. Stage-0A threshold: holes more than this below the highest hole `z_top` are discarded as PCB-edge / connector holes before any ray casting. Increase if the stiffener has a recess deeper than 1.5 mm. |
| `_SKY_ABOVE_TOL` | `0.5` | mm. Stage-0B: a solid face hit more than this above `axis_z_top` means the hole is blocked from above. |
| `_SURFACE_TOL` | `0.5` | mm. Open-to-sky holes within this of the max `axis_z_top` are "at the stiffener face". |
| `_RADIAL_GAP_MIN` | `0.02` | Minimum radial-score gap to split surface holes into screws vs alignment holes. |
| `_MAX_SHAPES_SPLIT` | `50` | Sub-shape count above which the splitter is skipped and the AABB fast path is used. |
| `_MAX_FUSE_SOLIDS` | `30` | Post-splitter solid count above which per-solid fuse is skipped. |

---

## Debug STEP output

When `debug_step_out` is supplied to `analyze_gpu`, a colour-coded STEP file
is written (AP214 with XDE colour attributes, readable by FreeCAD, CATIA,
SOLIDWORKS, etc.):

| Shape | Colour |
|---|---|
| Original assembly | Light gray |
| Die / thermal contact face | **Red** |
| Keep-out solid | **Green** |
| Through-holes (cylinders) | **Blue** |
| Blind holes (cylinders) | **Orange** |

The file is written in the **input coordinate frame**. Cylinders are
constructed from the `Hole` data (centre `(x, y, axis_z_top)`, axis along the
detected up direction, radius = `diameter / 2`).

Example output size: ~160 MB for the OAM R2V1 8 mm module (the original
assembly geometry dominates).

---

## Coordinate-frame contract

> **All public outputs are in the input coordinate frame.**

This means:

- If the STEP file is **Z-up** (most mechanical CAD tools), then `top_z` is the
  physical height of the assembly top, `Hole.x` and `Hole.y` are the 2-D plan
  position, and `die_rect` is a standard XY bounding rectangle.

- If the STEP file is **Y-up** (as with the OAM reference file), then `top_z`
  is the **Z** coordinate of the assembly top in the Y-up frame (typically
  near zero for a centred model), and the meaningful height is encoded in the
  Y coordinates of hole centroids and die candidates. The `die_face`
  `TopoDS_Face` object always carries the exact geometry regardless of
  orientation.

`AnalysisDebug.assembly_bbox` is the **only** field in the canonical (Z-up)
frame; it is included for diagnostic purposes.

---

## Known limitations and edge cases

**`die_rect` for non-Z-up files**  
When the input up-axis is not Z (e.g. Y-up), the die face lies in a plane of
constant Y, so the four canonical die corners all map to the same Y value in
the input frame. The resulting `die_rect` has `ymin == ymax`. Downstream code
should use `die_face` (exact OCC geometry) rather than `die_rect` for
geometric operations when the up-axis is not known to be Z.

**Hole count vs classification**  
The analysis detects all vertical cylindrical features with r ≥ 1 mm. For a
full module assembly this includes PCB standoffs, connector mounting pillars,
and other fastener holes in addition to cold-plate attachment features. The
classifier identifies the cold-plate attachment points by diameter cluster
(typically the largest holes, e.g. ∅10 mm on OAM R2V1). Downstream code
should use `screw_holes` (cold-plate attachment) and ignore `pin_holes` for
sizing purposes, or filter further by expected diameter range.

**Keep-out conservatism**  
For complex assemblies (> 50 sub-shapes), the keep-out solid is the AABB of
all components above the mounting plane, inflated by the tolerance. This is
axis-aligned and rectangular — more conservative than the true convex hull but
guaranteed to be computed in under a second regardless of assembly complexity.

**Single-component STEP files**  
If the STEP file contains only one solid with no internal shells (e.g. a
simplified representation), `find_holes` may return an empty list and raise
`GPUAnalysisError`. In that case, load the detailed model.

---

## Logging

The module uses Python's standard `logging` facility under the logger name
`cold_plate.gpu_analysis`.

Every heuristic decision is logged at `INFO`:

```
INFO  detect up axis  (+0.000, +1.000, +0.000) — bucket area=46709.8 mm²
INFO  top die         z=1.570  area=17208.6 mm²  score=0.894  centrality=0.998
INFO  mounting plane  Z=-0.200 mm  (face area=6746.7 mm²)
INFO  find_holes      64 group(s) from cylindrical faces
INFO  hole class.     diameter gap-split (large cluster ∅=[10.0] → screws)
                      → 4 screw(s), 60 pin(s)
INFO  keep-out        384 sub-shapes > threshold 50 — AABB fast path
```

To enable in your application:

```python
import logging
logging.basicConfig(level=logging.INFO)

# or just for this module:
logging.getLogger("cold_plate.gpu_analysis").setLevel(logging.INFO)
```

The `__main__` entry point configures `basicConfig(level=INFO)` automatically.
