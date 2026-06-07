"""3D plotting helpers for TopoDS_Shape geometry, built on load_cad tessellation."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from OCC.Core.TopoDS import TopoDS_Shape

from load_cad.step_reader import tessellate_shape


def plot_shape3d(
    shape: TopoDS_Shape,
    ax: Optional[Axes3D] = None,
    *,
    deflection: float = 0.5,
    angle: float = 0.3,
    facecolor: str = "lightsteelblue",
    edgecolor: str = "black",
    linewidth: float = 0.1,
    alpha: float = 1.0,
    title: Optional[str] = None,
) -> Axes3D:
    """Tessellate `shape` and render it as a triangle mesh on a 3D axes.

    Args:
        shape: the shape to plot (e.g. `plate.shape` from `FinArrayColdPlate`).
        ax: an existing 3D axes to draw on; a new figure/axes is created if None.
        deflection: tessellation linear deflection in mm (mesh resolution).
        angle: tessellation angular deflection in radians (mesh resolution).
        facecolor, edgecolor, linewidth, alpha: triangle-mesh styling.
        title: optional axes title.

    Returns:
        The `Axes3D` the mesh was drawn on (for further customisation or `plt.show()`).

    Raises:
        ValueError: if `shape` is None or tessellation yields no geometry.
    """
    if shape is None:
        raise ValueError("shape is None; nothing to plot")

    vertices, faces = tessellate_shape(shape, deflection=deflection, angle=angle)
    if not vertices or not faces:
        raise ValueError("tessellation produced no geometry for the given shape")

    vertices_arr = np.asarray(vertices, dtype=float)
    triangles = vertices_arr[np.asarray(faces, dtype=np.int64)]

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

    mesh = Poly3DCollection(
        triangles,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
    )
    ax.add_collection3d(mesh)

    # Equal-aspect bounding cube so the geometry isn't visually distorted.
    mins = vertices_arr.min(axis=0)
    maxs = vertices_arr.max(axis=0)
    centers = (mins + maxs) / 2.0
    half_span = float(np.max(maxs - mins)) / 2.0
    ax.set_xlim(centers[0] - half_span, centers[0] + half_span)
    ax.set_ylim(centers[1] - half_span, centers[1] + half_span)
    ax.set_zlim(centers[2] - half_span, centers[2] + half_span)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    if title:
        ax.set_title(title)

    return ax


if __name__ == "__main__":
    from cold_plate.fin_array_cold_plate import FinArrayColdPlate

    plate = FinArrayColdPlate()
    plate.build_fin_field_base()
    plate.populate_fins()
    plate.cold_plate_wall()
    plate.screw_holes(3.2, [(10.0, 10.0), (50.0, 10.0), (10.0, 70.0), (50.0, 70.0)])

    plot_shape3d(plate.shape, title="Fin-array cold plate")
    plt.show()
