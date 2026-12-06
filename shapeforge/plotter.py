"""
Microstructure cell plotting and Matplotlib rendering engine.
=============================================================

Extends ``gbox.ShapesPlotter`` to support both native geometric shapes
(:class:`gbox.Circle`, :class:`gbox.Ellipse`, :class:`gbox.CirclesArray`) and
user-defined custom subclasses of :class:`gbox.Shape2D`.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

import gbox as gb
import numpy as np
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as MplPolygon


def _to_rgb(color: Any) -> tuple[int, int, int]:
    """
    Convert a flexible color specification into an integer (R, G, B) tuple.

    Supports named colors (e.g. ``'white'``, ``'red'``), hex codes (e.g. ``'#ffffff'``),
    integer grayscale values in [0, 255], or 3-element float/int tuples.

    Parameters
    ----------
    color : Any
        Color specification in string, integer, or tuple format.

    Returns
    -------
    tuple of int
        3-tuple ``(R, G, B)`` with values in $[0, 255]$.
    """
    try:
        from gbox.plots.render import _to_rgb as gbox_to_rgb

        return gbox_to_rgb(color)
    except (ImportError, ValueError, AttributeError):
        import matplotlib.colors as mcolors

        r, g, b = mcolors.to_rgb(color)
        return (round(r * 255), round(g * 255), round(b * 255))


class CellPlotter(gb.ShapesPlotter):
    """
    Plotter supporting both native gbox shapes and user-defined custom shapes.

    Renders collections of 2D geometric inclusions into Matplotlib figures
    or directly into rasterized NumPy image arrays.

    For custom shapes (subclasses of :class:`gbox.Shape2D`), rendering priority is:

    1. If the shape defines :meth:`to_patch` or :meth:`as_patch`, it uses the returned
       Matplotlib :class:`matplotlib.patches.Patch` (or sequence of patches) directly.
    2. If the shape defines :meth:`boundary_points` or :meth:`get_boundary_points`,
       it renders the boundary coordinates as a closed :class:`matplotlib.patches.Polygon`.
    3. If the shape defines :meth:`body_boundary_points` or :meth:`local_boundary_points`,
       it transforms the body-frame coordinates using the shape's pose into world
       coordinates and renders as a closed polygon.
    4. If none of these are defined, a descriptive :exc:`TypeError` is raised.

    Parameters
    ----------
    **kwargs : Any
        Keyword arguments forwarded to ``gbox.ShapesPlotter`` (e.g. ``size``,
        ``background``, ``foreground``, ``dpi``).

    Examples
    --------
    >>> import gbox as gb
    >>> from shapeforge.plotter import CellPlotter
    >>> plotter = CellPlotter(background='black', foreground='white', size=(256, 256))
    >>> circles = [gb.Circle(1.0, centre=[2, 2]), gb.Circle(1.0, centre=[5, 5])]
    >>> arr = plotter.plot(circles, bounds=gb.Bounds2DRectangular(0, 0, 10, 10))
    >>> arr.shape
    (256, 256, 3)
    """

    def _normalize(
        self, shapes: Any
    ) -> list[tuple[Any, tuple[int, int, int]]]:
        """
        Normalize input shapes into a sequence of ``(shape, rgb_color)`` tuples.

        Parameters
        ----------
        shapes : Any
            Single shape, list of shapes, or list of ``(shape, color)`` tuples.

        Returns
        -------
        list of tuple
            List of ``(shape_instance, (r, g, b))`` pairs.
        """
        if not isinstance(shapes, Sequence) or isinstance(
            shapes, (str, bytes, np.ndarray)
        ):
            shapes = [shapes]

        items: list[tuple[Any, tuple[int, int, int]]] = []
        for item in shapes:
            if isinstance(item, tuple) and len(item) == 2:
                items.append((item[0], _to_rgb(item[1])))
            else:
                items.append((item, self._foreground))
        return items

    def _to_patches(self, shape: Any) -> list[Patch]:
        """
        Convert a shape instance into a list of Matplotlib Patch objects.

        Parameters
        ----------
        shape : gb.Shape2D
            Shape instance to convert.

        Returns
        -------
        list of Patch
            One or more Matplotlib patch objects representing the shape geometry.

        Raises
        ------
        TypeError
            If the shape cannot be converted to patches via built-in handlers,
            ``to_patch()``, or ``boundary_points()``.
        """
        # Built-in native gbox shapes
        if isinstance(shape, (gb.Circle, gb.Ellipse, gb.CirclesArray)):
            return super()._to_patches(shape)

        # 1. Custom shape defines to_patch() or as_patch()
        for method_name in ("to_patch", "as_patch"):
            if hasattr(shape, method_name) and callable(
                getattr(shape, method_name)
            ):
                res = getattr(shape, method_name)()
                if isinstance(res, Patch):
                    return [res]
                elif isinstance(res, (list, tuple)):
                    return list(res)

        # 2. Custom shape defines boundary_points() or get_boundary_points()
        for method_name in ("boundary_points", "get_boundary_points"):
            if hasattr(shape, method_name):
                attr = getattr(shape, method_name)
                pts = attr() if callable(attr) else attr
                if pts is not None:
                    arr = np.asarray(pts, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
                        return [MplPolygon(arr, closed=True)]

        # 3. Custom shape defines body_boundary_points() or local_boundary_points()
        for method_name in ("body_boundary_points", "local_boundary_points"):
            if hasattr(shape, method_name):
                attr = getattr(shape, method_name)
                pts = attr() if callable(attr) else attr
                if pts is not None:
                    arr = np.asarray(pts, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
                        x = float(shape.position.x)
                        y = float(shape.position.y)
                        th = float(shape.position.orientation.radians)
                        c, s = np.cos(th), np.sin(th)
                        xs = x + c * arr[:, 0] - s * arr[:, 1]
                        ys = y + s * arr[:, 0] + c * arr[:, 1]
                        world_pts = np.column_stack([xs, ys])
                        return [MplPolygon(world_pts, closed=True)]

        raise TypeError(
            f"Custom shape '{type(shape).__name__}' cannot be plotted: "
            "it must implement either 'to_patch()' returning a matplotlib Patch, "
            "or 'boundary_points()' returning an (N, 2) array of boundary coordinates."
        )


def _require_pyvista() -> Any:
    """Lazily import ``pyvista`` with an informative optional-dependency error."""
    try:
        import pyvista as pv
    except ModuleNotFoundError as exc:
        raise ImportError(
            "3D visualization requires PyVista. "
            'Install it with: pip install "shapeforge[viz3d]"'
        ) from exc
    return pv


def _to_unit_rgb(color: Any) -> tuple[float, float, float]:
    """Convert grayscale int/string/tuple into normalized RGB floats in [0, 1]."""
    if isinstance(color, (int, float)) and not isinstance(color, bool):
        val = max(0.0, min(1.0, float(color) / 255.0))
        return (val, val, val)
    r, g, b = _to_rgb(color)
    return (r / 255.0, g / 255.0, b / 255.0)


class CellPlotter3D:
    """
    PyVista-based 3D visualization and mesh exporter for 3D and extruded 2D unit cells.

    Supports native spherical inclusions (:class:`~shapeforge.shapes_3d.Sphere`),
    future non-spherical :class:`~shapeforge.shapes_3d.Shape3D` subclasses
    implementing either ``to_mesh()`` or ``union_of_spheres()``, and 2D
    :class:`gbox.Shape2D` inclusions extruded along $+Z$ by a prescribed
    thickness.

    Parameters
    ----------
    size : tuple of (int, int), optional
        Viewport pixel resolution ``(width, height)`` (default: ``(512, 512)``).
    background : Any, optional
        Background color as grayscale integer in [0, 255] or named color (default: 0).
    foreground : Any, optional
        Default inclusion mesh color (default: 255).
    dpi : int, optional
        DPI metadata when saving raster figures (default: 100).
    resolution : int, optional
        Tessellation resolution for spherical surfaces and extruded curves (default: 24).
    """

    def __init__(
        self,
        size: Sequence[int] = (512, 512),
        background: Any = 0,
        foreground: Any = 255,
        dpi: int = 100,
        resolution: int = 24,
    ) -> None:
        self._size: tuple[int, int] = (int(size[0]), int(size[1]))
        self._background = background
        self._foreground = foreground
        self._dpi: int = int(dpi)
        self._resolution: int = int(resolution)

    def _shape_2d_boundary_loops(
        self, shape: Any, *, resolution: int | None = None
    ) -> list[np.ndarray]:
        """Extract closed 2D polygon boundary loops ``(N, 2)`` for a 2D shape."""
        n_pts = max(32, int(resolution or self._resolution) * 2)
        theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)

        if isinstance(shape, gb.Circle):
            cx = float(shape.position.x)
            cy = float(shape.position.y)
            r = float(shape.radius)
            return [np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)])]

        if isinstance(shape, gb.Ellipse):
            cx = float(shape.position.x)
            cy = float(shape.position.y)
            a = float(shape.semi_major_length)
            b = float(shape.semi_minor_length)
            ang = float(shape.position.orientation.radians)
            ca, sa = np.cos(ang), np.sin(ang)
            lx = a * np.cos(theta)
            ly = b * np.sin(theta)
            wx = cx + ca * lx - sa * ly
            wy = cy + sa * lx + ca * ly
            return [np.column_stack([wx, wy])]

        plotter2d = CellPlotter()
        loops: list[np.ndarray] = []
        for patch in plotter2d._to_patches(shape):
            path = patch.get_path().interpolated(4).transformed(patch.get_patch_transform())
            for poly in path.to_polygons():
                pts = np.asarray(poly, dtype=float)
                if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                    pts = pts[:-1]
                if len(pts) >= 3:
                    loops.append(pts)
        return loops

    def _shape_2d_extruded_polydata(
        self,
        shape: Any,
        *,
        thickness: float,
        z_min: float = 0.0,
        resolution: int | None = None,
    ) -> Any:
        """Extrude a 2D inclusion along ``+Z`` into a capped 3D PyVista ``PolyData``."""
        pv = _require_pyvista()
        t_val = float(thickness)
        if t_val <= 0.0:
            raise ValueError(f"Extrusion thickness must be > 0, got {thickness!r}.")

        loops = self._shape_2d_boundary_loops(shape, resolution=resolution)
        if not loops:
            return pv.PolyData()

        meshes: list[Any] = []
        for pts2d in loops:
            pts3d = np.column_stack([pts2d, np.full(len(pts2d), float(z_min))])
            n = len(pts3d)
            poly = pv.PolyData(pts3d, faces=np.hstack([[n], np.arange(n)]))
            tri = poly.triangulate()
            ext = tri.extrude((0.0, 0.0, t_val), capping=True)
            meshes.append(ext)

        return pv.merge(meshes) if len(meshes) > 1 else meshes[0]

    def _shape_to_polydata(
        self,
        shape: Any,
        *,
        resolution: int | None = None,
        extrude_thickness: float | None = None,
    ) -> Any:
        """Convert a 3D shape (or extruded 2D shape) into a PyVista ``PolyData`` mesh."""
        if extrude_thickness is not None and not hasattr(shape, "union_of_spheres"):
            return self._shape_2d_extruded_polydata(
                shape, thickness=float(extrude_thickness), resolution=resolution
            )

        pv = _require_pyvista()
        res = resolution or self._resolution

        for method_name in ("to_mesh", "as_mesh"):
            if hasattr(shape, method_name) and callable(getattr(shape, method_name)):
                return getattr(shape, method_name)()

        spheres = shape.union_of_spheres()
        if len(spheres) == 1:
            cx, cy, cz, r = spheres[0]
            return pv.Sphere(
                radius=float(r),
                center=(float(cx), float(cy), float(cz)),
                theta_resolution=res,
                phi_resolution=res,
            )

        merged = pv.PolyData()
        for cx, cy, cz, r in spheres:
            s_mesh = pv.Sphere(
                radius=float(r),
                center=(float(cx), float(cy), float(cz)),
                theta_resolution=res,
                phi_resolution=res,
            )
            merged = merged.merge(s_mesh) if merged.n_points > 0 else s_mesh
        return merged

    def build_multiblock(
        self,
        shapes: Sequence[Any],
        *,
        resolution: int | None = None,
        extrude_thickness: float | None = None,
    ) -> Any:
        """
        Convert a sequence of 3D (or extruded 2D) inclusions into a ``pyvista.MultiBlock`` dataset.

        Parameters
        ----------
        shapes : Sequence of Shape3D or Shape2D
            3D inclusion shapes (or 2D inclusions when ``extrude_thickness`` is given).
        resolution : int, optional
            Surface tessellation resolution override.
        extrude_thickness : float or None, optional
            If provided, extrude 2D inclusions along ``+Z`` by this thickness.

        Returns
        -------
        pyvista.MultiBlock
            Multi-block container holding one PolyData mesh per inclusion.
        """
        pv = _require_pyvista()
        blocks = pv.MultiBlock()
        for idx, shape in enumerate(shapes):
            blocks[f"inclusion_{idx}_{type(shape).__name__}"] = self._shape_to_polydata(
                shape,
                resolution=resolution,
                extrude_thickness=extrude_thickness,
            )
        return blocks

    def populate_plotter(
        self,
        plotter: Any,
        shapes: Sequence[Any],
        *,
        bounds: Any = None,
        show_domain_box: bool = True,
        opacity: float = 1.0,
        periodic_tile: bool = False,
        show_axes: bool = True,
        extrude_thickness: float | None = None,
    ) -> Any:
        """
        Populate an existing ``pyvista.Plotter`` with inclusion meshes and bounds.

        Used identically by off-screen screenshot rendering and Trame's
        interactive ``plotter_ui`` viewport. Supports both native 3D cells and
        2D cells extruded along ``+Z`` via ``extrude_thickness``.
        """
        pv = _require_pyvista()
        plotter.clear()
        plotter.set_background(_to_unit_rgb(self._background))
        fg_rgb = _to_unit_rgb(self._foreground)
        ghost_rgb = (0.35, 0.78, 0.95)

        b_dict = bounds.bounds if (bounds is not None and hasattr(bounds, "bounds")) else None
        if b_dict is None and bounds is not None and hasattr(bounds, "x_min"):
            b_dict = {
                "x_min": float(bounds.x_min),
                "x_max": float(bounds.x_max),
                "y_min": float(bounds.y_min),
                "y_max": float(bounds.y_max),
                "z_min": 0.0,
                "z_max": float(extrude_thickness or 1.0),
            }
        elif b_dict is not None and "z_min" not in b_dict and extrude_thickness is not None:
            b_dict = {
                **b_dict,
                "z_min": 0.0,
                "z_max": float(extrude_thickness),
            }

        shifts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        if periodic_tile and b_dict is not None:
            lx = b_dict["x_max"] - b_dict["x_min"]
            ly = b_dict["y_max"] - b_dict["y_min"]
            if extrude_thickness is not None:
                # 2D periodic cells tile in X and Y only when extruded along Z
                shifts = list(product((0.0, lx), (0.0, ly), (0.0,)))
            else:
                lz = b_dict["z_max"] - b_dict["z_min"]
                shifts = list(product((0.0, lx), (0.0, ly), (0.0, lz)))

        primary_meshes: list[Any] = []
        ghost_meshes: list[Any] = []
        for shape in shapes:
            is_copy = bool(getattr(shape, "is_periodic_copy", False))
            base_mesh = self._shape_to_polydata(
                shape, extrude_thickness=extrude_thickness
            )
            for sx, sy, sz in shifts:
                if is_copy and (sx != 0.0 or sy != 0.0 or sz != 0.0):
                    continue
                m = base_mesh if (sx == 0.0 and sy == 0.0 and sz == 0.0) else base_mesh.translate(
                    (sx, sy, sz), inplace=False
                )
                if is_copy or (sx != 0.0 or sy != 0.0 or sz != 0.0):
                    ghost_meshes.append(m)
                else:
                    primary_meshes.append(m)

        smooth = extrude_thickness is None
        if primary_meshes:
            combined_primary = (
                pv.merge(primary_meshes) if len(primary_meshes) > 1 else primary_meshes[0]
            )
            plotter.add_mesh(
                combined_primary,
                color=fg_rgb,
                smooth_shading=smooth,
                opacity=float(opacity),
            )

        if ghost_meshes:
            combined_ghost = (
                pv.merge(ghost_meshes) if len(ghost_meshes) > 1 else ghost_meshes[0]
            )
            plotter.add_mesh(
                combined_ghost,
                color=ghost_rgb if b_dict is not None else fg_rgb,
                smooth_shading=smooth,
                opacity=min(1.0, float(opacity) * 0.75),
            )

        if show_domain_box and b_dict is not None:
            box = pv.Box(
                bounds=(
                    b_dict["x_min"],
                    b_dict["x_max"],
                    b_dict["y_min"],
                    b_dict["y_max"],
                    b_dict["z_min"],
                    b_dict["z_max"],
                )
            )
            plotter.add_mesh(box.outline(), color=(0.95, 0.65, 0.15), line_width=2.0)

        if show_axes:
            plotter.show_axes()

        plotter.reset_camera()
        return plotter

    def plot(
        self,
        shapes: Sequence[Any],
        *,
        bounds: Any = None,
        path: str | Path | None = None,
        extrude_thickness: float | None = None,
    ) -> np.ndarray:
        """
        Render 3D (or extruded 2D) inclusions off-screen via PyVista and return an RGB array.

        Parameters
        ----------
        shapes : Sequence of Shape3D or Shape2D
            Inclusion shapes to render.
        bounds : Bounds3DCuboid or Bounds2DRectangular or None, optional
            Domain bounding box rendered as a wireframe outline.
        path : str or Path or None, optional
            Optional output path (``.png``, ``.jpg``, ``.jpeg``, or ``.pdf``).
        extrude_thickness : float or None, optional
            Optional extrusion thickness along ``+Z`` for 2D inclusions.

        Returns
        -------
        np.ndarray
            RGB ``uint8`` image array of shape ``(height, width, 3)``.
        """
        pv = _require_pyvista()
        pl = pv.Plotter(off_screen=True, window_size=self._size)
        try:
            self.populate_plotter(
                pl,
                shapes,
                bounds=bounds,
                extrude_thickness=extrude_thickness,
            )
            img = np.asarray(pl.screenshot(return_img=True), dtype=np.uint8)
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[..., :3].copy()
        finally:
            pl.close()

        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix.lower() == ".pdf":
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                fig = Figure(
                    figsize=(self._size[0] / self._dpi, self._size[1] / self._dpi),
                    dpi=self._dpi,
                )
                FigureCanvasAgg(fig)
                ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
                ax.imshow(img)
                ax.axis("off")
                fig.savefig(out_path, format="pdf", dpi=self._dpi)
            else:
                import matplotlib.image as mpimg

                mpimg.imsave(out_path, img)
        return img

    def save_mesh(
        self,
        cell: Any,
        f_path: str | Path,
        *,
        extrude_thickness: float | None = None,
    ) -> Path:
        """
        Export a 3D or extruded 2D cell's inclusions as a mesh file (``.vtk``, ``.vtu``, ``.stl``).
        """
        pv = _require_pyvista()
        if cell.dimension == 2 and extrude_thickness is None:
            raise ValueError(
                "Mesh export for a 2D cell requires a positive extrude_thickness."
            )
        out = Path(f_path)
        ext = out.suffix.lower()
        meshes = [
            self._shape_to_polydata(s, extrude_thickness=extrude_thickness)
            for s in cell.shapes
        ]
        merged = pv.merge(meshes) if meshes else pv.PolyData()
        if ext in (".stl", ".vtk"):
            merged.save(str(out))
        else:
            # .vtu (UnstructuredGrid XML)
            ug = merged.cast_to_unstructured_grid()
            ug.save(str(out))
        return out
