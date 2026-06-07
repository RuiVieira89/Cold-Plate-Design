"""Parametric fin-array heat-sink / cold-plate solid generator (pythonocc-core).

Pure geometry — no GUI/display, no rendering. Builds a rectangular fin-array
base, a surrounding filleted "tray" wall, and through-cut screw holes, then
exports the result to STEP.

Coordinate convention (fixed)
-----------------------------
- The base footprint lies in the XY plane; the part extrudes in +Z.
- The origin (0, 0, 0) is at the left-bottom corner of the *original*
  fin-field base footprint, on its bottom face (so the bottom of the part
  sits at Z = 0).
- Fin length runs along Y ("fin direction").
- Fin thickness runs along X; fins are arrayed/spaced along X.
- Fin height runs along +Z.

All dimensions are in millimetres.
"""

from __future__ import annotations

import math
import os
import sys
from typing import List, Optional, Tuple

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

# Tray fillet radius (fins are explicitly excluded — see cold_plate_wall).
_TRAY_FILLET_RADIUS_MM = 0.5

# Boolean cuts/fuses on exactly-coincident faces are numerically fragile in
# OCC, so cutter/frame solids are extended slightly past the faces they must
# cleanly pierce (through-holes, the wall's inner cutout).
_BOOLEAN_OVERSHOOT_MM = 1.0


def _box(x: float, y: float, z: float, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    """Axis-aligned box with one corner at (x, y, z), extending by (dx, dy, dz)."""
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


class FinArrayColdPlate:
    """Builds a parametric fin-array cold-plate solid as a `TopoDS_Shape`.

    The composed result is kept on the public attribute `shape`, which is
    updated in place as each build method runs. Build methods return `self`
    so calls can be chained, e.g.::

        plate = FinArrayColdPlate()
        plate.build_fin_field_base().populate_fins().cold_plate_wall()
        plate.screw_holes(3.2, [(10, 10), (50, 70)])
        plate.save_step("data/CAD_generated", "cold_plate")
    """

    def __init__(
        self,
        base_thickness: float = 3.0,
        fin_field_width: float = 60.0,
        fin_length: float = 80.0,
        fin_height: float = 25.0,
        fin_thickness: float = 1.5,
        fin_spacing: float = 2.5,
        wall_thickness: float = 4.0,
        wall_margin_x_neg: float = 8.0,
        wall_margin_x_pos: float = 8.0,
        wall_margin_y_neg: float = 8.0,
        wall_margin_y_pos: float = 8.0,
    ) -> None:
        """Store geometry inputs (mm) and validate them.

        Raises:
            ValueError: if any dimension is not strictly positive.
        """
        dimensions = {
            "base_thickness": base_thickness,
            "fin_field_width": fin_field_width,
            "fin_length": fin_length,
            "fin_height": fin_height,
            "fin_thickness": fin_thickness,
            "fin_spacing": fin_spacing,
            "wall_thickness": wall_thickness,
            "wall_margin_x_neg": wall_margin_x_neg,
            "wall_margin_x_pos": wall_margin_x_pos,
            "wall_margin_y_neg": wall_margin_y_neg,
            "wall_margin_y_pos": wall_margin_y_pos,
        }
        for name, value in dimensions.items():
            if value <= 0.0:
                raise ValueError(f"{name} must be a positive dimension, got {value!r}")

        self.base_thickness = base_thickness
        self.fin_field_width = fin_field_width
        self.fin_length = fin_length
        self.fin_height = fin_height
        self.fin_thickness = fin_thickness
        self.fin_spacing = fin_spacing
        self.wall_thickness = wall_thickness
        self.wall_margin_x_neg = wall_margin_x_neg
        self.wall_margin_x_pos = wall_margin_x_pos
        self.wall_margin_y_neg = wall_margin_y_neg
        self.wall_margin_y_pos = wall_margin_y_pos

        self.shape: Optional[TopoDS_Shape] = None

        # Private component solids, kept around so cold_plate_wall can fillet
        # the tray (base + wall) before fusing in the un-filleted fins.
        self._base_solid: Optional[TopoDS_Shape] = None
        self._fin_solid: Optional[TopoDS_Shape] = None
        self._tray_solid: Optional[TopoDS_Shape] = None

    # ------------------------------------------------------------------
    # Build steps
    # ------------------------------------------------------------------
    def build_fin_field_base(self) -> "FinArrayColdPlate":
        """Create the fin-field base slab and set it as `self.shape`.

        Footprint is `fin_field_width` (X) by `fin_length` (Y), thickness
        `base_thickness`, with its left-bottom corner at the origin and its
        bottom face at Z = 0.
        """
        self._base_solid = _box(
            0.0, 0.0, 0.0,
            self.fin_field_width, self.fin_length, self.base_thickness,
        )
        self.shape = self._base_solid
        return self

    def populate_fins(self) -> "FinArrayColdPlate":
        """Add a centred linear array of plate fins on top of the base.

        Each fin is `fin_thickness` (X) by `fin_length` (Y) by `fin_height`
        (Z), standing on the base top (Z = base_thickness) and spanning the
        full base depth in Y. The fin count is deduced from the base width:

            n = floor((fin_field_width + fin_spacing) / (fin_thickness + fin_spacing))

        and the resulting array (occupied width = n*fin_thickness +
        (n-1)*fin_spacing) is centred on the base in X.

        Raises:
            ValueError: if the deduced fin count is less than 1.
        """
        pitch = self.fin_thickness + self.fin_spacing
        fin_count = math.floor((self.fin_field_width + self.fin_spacing) / pitch)
        if fin_count < 1:
            raise ValueError(
                "Deduced fin count is less than 1 "
                f"(fin_field_width={self.fin_field_width}, "
                f"fin_thickness={self.fin_thickness}, fin_spacing={self.fin_spacing})"
            )

        occupied_width = fin_count * self.fin_thickness + (fin_count - 1) * self.fin_spacing
        leading_offset = (self.fin_field_width - occupied_width) / 2.0
        fin_z = self.base_thickness

        fin_solid: Optional[TopoDS_Shape] = None
        for index in range(fin_count):
            x0 = leading_offset + index * pitch
            fin = _box(x0, 0.0, fin_z, self.fin_thickness, self.fin_length, self.fin_height)
            fin_solid = fin if fin_solid is None else BRepAlgoAPI_Fuse(fin_solid, fin).Shape()

        self._fin_solid = fin_solid
        self.shape = (
            self._fin_solid
            if self._base_solid is None
            else BRepAlgoAPI_Fuse(self._base_solid, self._fin_solid).Shape()
        )
        return self

    def cold_plate_wall(self) -> "FinArrayColdPlate":
        """Build the surrounding cold-plate body using the tray model.

        1. Augmented floor: the base footprint enlarged outward by the four
           wall margins (floor thickness stays `base_thickness`, bottom at
           Z = 0).
        2. Perimeter wall: a closed rectangular frame of width
           `wall_thickness` around the outer edge of the augmented floor,
           rising from the base top (Z = base_thickness) to the fin tops
           (Z = base_thickness + fin_height) — flush with the fins so a
           cover/lid seals against both.
        3. The base + wall ("tray") are fused and every edge of that fused
           solid is filleted with R 0.5 mm; the (un-filleted) fin solid is
           then fused into the filleted tray. `self.shape` becomes that
           fused result.
        """
        outer_x0 = -self.wall_margin_x_neg
        outer_y0 = -self.wall_margin_y_neg
        outer_dx = self.fin_field_width + self.wall_margin_x_neg + self.wall_margin_x_pos
        outer_dy = self.fin_length + self.wall_margin_y_neg + self.wall_margin_y_pos

        floor = _box(outer_x0, outer_y0, 0.0, outer_dx, outer_dy, self.base_thickness)

        wall_z0 = self.base_thickness
        wall_outer = _box(outer_x0, outer_y0, wall_z0, outer_dx, outer_dy, self.fin_height)

        inner_x0 = outer_x0 + self.wall_thickness
        inner_y0 = outer_y0 + self.wall_thickness
        inner_dx = outer_dx - 2.0 * self.wall_thickness
        inner_dy = outer_dy - 2.0 * self.wall_thickness
        wall_cutter = _box(
            inner_x0, inner_y0, wall_z0 - _BOOLEAN_OVERSHOOT_MM,
            inner_dx, inner_dy, self.fin_height + 2.0 * _BOOLEAN_OVERSHOOT_MM,
        )
        wall = BRepAlgoAPI_Cut(wall_outer, wall_cutter).Shape()

        tray_raw = BRepAlgoAPI_Fuse(floor, wall).Shape()

        fillet = BRepFilletAPI_MakeFillet(tray_raw)
        edge_explorer = TopExp_Explorer(tray_raw, TopAbs_EDGE)
        while edge_explorer.More():
            fillet.Add(_TRAY_FILLET_RADIUS_MM, topods.Edge(edge_explorer.Current()))
            edge_explorer.Next()
        self._tray_solid = fillet.Shape()

        self.shape = BRepAlgoAPI_Fuse(self._tray_solid, self._fin_solid).Shape()
        return self

    def screw_holes(self, diameter: float, positions: List[Tuple[float, float]]) -> "FinArrayColdPlate":
        """Cut through-holes at the given (x, y) positions and update `self.shape`.

        Each position is in the same frame used throughout this class — the
        origin at the left-bottom corner of the original fin-field base
        footprint. Every hole is cut as a cylinder spanning the full Z extent
        of the part (extended slightly below Z = 0 and above the top so the
        cut is clean through both faces).

        Designed to be called multiple times for different hole sets, e.g.
        spring-screw holes (cover -> fin field) and base-to-chip-stiffener
        holes.

        Args:
            diameter: hole diameter in mm (must be positive).
            positions: list of (x, y) hole centres in mm.

        Raises:
            ValueError: if `self.shape` is None or `diameter` is not positive.
        """
        if self.shape is None:
            raise ValueError("self.shape is None; build the part before cutting holes")
        if diameter <= 0.0:
            raise ValueError(f"diameter must be positive, got {diameter!r}")

        radius = diameter / 2.0
        part_height = self.base_thickness + self.fin_height
        z_start = -_BOOLEAN_OVERSHOOT_MM
        cylinder_height = part_height + 2.0 * _BOOLEAN_OVERSHOOT_MM

        for x, y in positions:
            axis = gp_Ax2(gp_Pnt(x, y, z_start), gp_Dir(0.0, 0.0, 1.0))
            cylinder = BRepPrimAPI_MakeCylinder(axis, radius, cylinder_height).Shape()
            self.shape = BRepAlgoAPI_Cut(self.shape, cylinder).Shape()
        return self

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def save_step(self, folder_path: str, part_name: str) -> str:
        """Export `self.shape` as a STEP file (units set to millimetres).

        Creates `folder_path` if it does not exist, joins it with
        `part_name`, and ensures the resulting filename ends in `.step`.

        Returns:
            The full path the STEP file was written to.

        Raises:
            ValueError: if `self.shape` is None.
            RuntimeError: if the STEP writer fails.
        """
        if self.shape is None:
            raise ValueError("self.shape is None; nothing to export")

        os.makedirs(folder_path, exist_ok=True)
        if not part_name.lower().endswith(".step"):
            part_name = f"{part_name}.step"
        full_path = os.path.join(folder_path, part_name)

        Interface_Static.SetCVal("write.step.unit", "MM")
        writer = STEPControl_Writer()
        writer.Transfer(self.shape, STEPControl_AsIs)
        status = writer.Write(full_path)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"Failed to write STEP file: {full_path}")
        return full_path


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "CAD_generated")

    plate = FinArrayColdPlate()
    plate.build_fin_field_base()
    plate.populate_fins()
    plate.cold_plate_wall()

    # Spring-screw holes (cover -> fin field), near the four corners of the base.
    plate.screw_holes(
        diameter=3.2,
        positions=[
            (10.0, 10.0),
            (plate.fin_field_width - 10.0, 10.0),
            (10.0, plate.fin_length - 10.0),
            (plate.fin_field_width - 10.0, plate.fin_length - 10.0),
        ],
    )
    # Base-to-chip-stiffener holes, on the X centreline.
    plate.screw_holes(
        diameter=2.5,
        positions=[
            (plate.fin_field_width / 2.0, 15.0),
            (plate.fin_field_width / 2.0, plate.fin_length - 15.0),
        ],
    )

    written_to = plate.save_step(out_dir, "fin_array_cold_plate")
    print(f"STEP written to {written_to}")
