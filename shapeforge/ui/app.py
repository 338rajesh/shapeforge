"""
Trame Vuetify 3 Web Application for ShapeForge.
=================================================

Provides the interactive browser-based UI with three coordinated views:

1. **Home**: Concise feature guide (Generation, Visualisation, Export),
   registered shape inventory, documentation links, and one-click presets.
2. **Generate Studio**: YAML configuration editor (with upload/download and live
   validation), custom shape Python source support, fast initial previews,
   asynchronous NM-SPG optimization with live progress & cancellation,
   multi-cell inspection, and single/batch exports.
3. **Cell Inspector**: Standalone loader/visualizer/exporter for previously
   saved cell artifacts (``.json``, ``.yaml``, ``.pkl``, ``.npz``).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

from trame.app import TrameApp, get_server
from trame.app.file_upload import ClientFile
from trame.decorators import change, trigger
from trame.ui.vuetify3 import SinglePageLayout
from trame.widgets import html
from trame.widgets import vuetify3 as v3

from ..cell import Cell
from ..main import CellGenerationRecord
from ..registry import ShapeRegistry
from .backend import (
    bytes_to_data_url,
    compute_cell_metrics,
    export_batch_zip_bytes,
    export_cell_bytes,
    load_cell_from_bytes,
    preview_initial_cells,
    render_cell_png_bytes,
    render_convergence_png_bytes,
    run_generation_in_memory,
    validate_yaml_text,
)
from .presets import DOCS_URL, PRESETS, REPO_URL
from .viewport import build_2d_viewport, build_3d_viewport_placeholder


def _unwrap_client_file(value: Any) -> ClientFile | None:
    """Safely convert a VFileInput v_model value into a ClientFile."""
    if value is None:
        return None
    item = value[0] if isinstance(value, (list, tuple)) and value else value
    if not isinstance(item, dict):
        return None
    cf = ClientFile(item)
    return None if cf.is_empty else cf


class ShapeForgeApp(TrameApp):
    """
    Main Trame Vuetify 3 application controller for ShapeForge.

    Parameters
    ----------
    server : trame_server.core.Server or None, optional
        Existing Trame server instance. If None, uses ``get_server(client_type='vue3')``.
    """

    def __init__(self, server: Any = None) -> None:
        super().__init__(server or get_server(client_type="vue3"))

        self._records: list[CellGenerationRecord] = []
        self._preview_cells: list[Cell] = []
        self._inspector_cell: Cell | None = None
        self._cancel_event = threading.Event()
        self._last_ui_refresh = 0.0

        self._init_state()
        self._validate_current_config()
        self.ui = self._build_ui()

    # ------------------------------------------------------------------
    # State initialisation
    # ------------------------------------------------------------------

    def _init_state(self) -> None:
        default_preset = PRESETS["polydisperse_circles"]
        self.state.update(
            {
                # Navigation & global
                "active_page": "home",
                "dimension_mode": "2D",
                "docs_url": DOCS_URL,
                "repo_url": REPO_URL,
                "available_shapes": sorted(ShapeRegistry.available_shapes()),
                # Generate Studio - config & custom shapes
                "selected_preset": default_preset.id,
                "preset_options": [
                    {"title": p.title, "value": p.id} for p in PRESETS.values()
                ],
                "yaml_text": default_preset.yaml_text,
                "yaml_download_name": "config.yaml",
                "yaml_upload": None,
                "custom_shape_filename": default_preset.custom_shape_filename
                or "",
                "custom_shape_code": default_preset.custom_shape_code or "",
                "custom_shape_upload": None,
                "config_valid": True,
                "config_status_msg": "",
                "config_summary": {},
                # Generate Studio - execution & multi-cell state
                "is_running": False,
                "progress_pct": 0.0,
                "progress_text": "Ready",
                "run_error": "",
                "studio_subtab": "viewport",
                "cell_items": [],
                "selected_cell_idx": 0,
                "has_records": False,
                "has_initial": False,
                "studio_view_mode": "final",
                "studio_periodic_tile": False,
                "studio_contact_circles": False,
                "studio_image_url": "",
                "convergence_image_url": "",
                "studio_metrics": {},
                # Cell Inspector
                "inspector_cell_upload": None,
                "inspector_custom_upload": None,
                "inspector_custom_filename": "",
                "inspector_custom_code": "",
                "inspector_filename": "",
                "inspector_error": "",
                "inspector_periodic_tile": False,
                "inspector_contact_circles": False,
                "inspector_bg": "0",
                "inspector_fg": "255",
                "inspector_size": 512,
                "inspector_image_url": "",
                "inspector_metrics": {},
                "has_inspector_cell": False,
            }
        )

    # ------------------------------------------------------------------
    # Validation & Preset Helpers
    # ------------------------------------------------------------------

    def _validate_current_config(self) -> None:
        res = validate_yaml_text(
            self.state.yaml_text,
            custom_shape_filename=self.state.custom_shape_filename,
            custom_shape_code=self.state.custom_shape_code,
        )
        self.state.config_valid = res.valid
        self.state.config_status_msg = res.message
        self.state.config_summary = res.summary
        self.state.available_shapes = sorted(ShapeRegistry.available_shapes())

    @change("yaml_text", "custom_shape_filename", "custom_shape_code")
    def _on_config_edited(self, **_kwargs: Any) -> None:
        self._validate_current_config()

    def load_preset(
        self, preset_id: str, *, go_to_studio: bool = False
    ) -> None:
        """
        Load a built-in YAML and optional custom-shape preset into Generate Studio.

        Parameters
        ----------
        preset_id : str
            Identifier key in :data:`~shapeforge.ui.presets.PRESETS`.
        go_to_studio : bool, optional
            If True, switches the active navigation tab to ``'studio'``
            (default: False).
        """
        preset = PRESETS.get(preset_id)
        if preset is None:
            return
        self.state.selected_preset = preset.id
        self.state.yaml_text = preset.yaml_text
        self.state.custom_shape_filename = preset.custom_shape_filename or ""
        self.state.custom_shape_code = preset.custom_shape_code or ""
        self.state.run_error = ""
        if go_to_studio:
            self.state.active_page = "studio"
        self._validate_current_config()

    @change("selected_preset")
    def _on_preset_changed(self, selected_preset: str, **_kwargs: Any) -> None:
        # Only reset editor automatically if triggered explicitly via selector
        if selected_preset in PRESETS:
            preset = PRESETS[selected_preset]
            if self.state.yaml_text != preset.yaml_text:
                self.load_preset(selected_preset, go_to_studio=False)

    @change("yaml_upload")
    def _on_yaml_uploaded(self, yaml_upload: Any, **_kwargs: Any) -> None:
        cf = _unwrap_client_file(yaml_upload)
        if cf is None:
            return
        try:
            self.state.yaml_text = cf.content.decode("utf-8")
            self.state.yaml_download_name = cf.name or "config.yaml"
            self.state.run_error = ""
        except Exception as exc:
            self.state.run_error = f"Failed to read uploaded YAML: {exc}"
        finally:
            self.state.yaml_upload = None

    @change("custom_shape_upload")
    def _on_custom_shape_uploaded(
        self, custom_shape_upload: Any, **_kwargs: Any
    ) -> None:
        cf = _unwrap_client_file(custom_shape_upload)
        if cf is None:
            return
        try:
            self.state.custom_shape_filename = cf.name or "custom_shapes.py"
            self.state.custom_shape_code = cf.content.decode("utf-8")
            self.state.run_error = ""
        except Exception as exc:
            self.state.run_error = (
                f"Failed to read uploaded Python file: {exc}"
            )
        finally:
            self.state.custom_shape_upload = None

    # ------------------------------------------------------------------
    # Studio Rendering & Multi-Cell Selection
    # ------------------------------------------------------------------

    def _current_plot_style(self) -> dict[str, Any]:
        summary = self.state.config_summary or {}
        try:
            import yaml

            raw = yaml.safe_load(self.state.yaml_text) or {}
            exp = raw.get("export") or {}
            dims = exp.get("image_dimensions") or [512, 512]
            return {
                "background": exp.get("background", 0),
                "foreground": exp.get("facecolor", 255),
                "size": (int(dims[0]), int(dims[1])),
                "dpi": int(exp.get("dpi", 120)),
            }
        except Exception:
            _ = summary
            return {
                "background": 0,
                "foreground": 255,
                "size": (512, 512),
                "dpi": 120,
            }

    def refresh_studio_view(self) -> None:
        """
        Re-render the active Generate Studio cell viewport, convergence plot, and metrics.

        Reads the currently selected cell from completed optimization records or
        initial previews and updates reactive Trame state images and metrics.
        """
        idx = int(self.state.selected_cell_idx or 0)
        style = self._current_plot_style()

        if self._records:
            if idx >= len(self._records):
                idx = 0
                self.state.selected_cell_idx = 0
            rec = self._records[idx]
            mode = self.state.studio_view_mode or "final"
            png = render_cell_png_bytes(
                rec.final_cell,
                mode=mode,
                initial_cell=rec.initial_cell,
                periodic_tile=bool(self.state.studio_periodic_tile),
                show_contact_circles=bool(self.state.studio_contact_circles),
                **style,
            )
            self.state.studio_image_url = bytes_to_data_url(png)
            conv_png = render_convergence_png_bytes(rec.optimisation_result)
            self.state.convergence_image_url = bytes_to_data_url(conv_png)
            self.state.studio_metrics = compute_cell_metrics(
                rec.final_cell, rec
            )
            self.state.has_initial = True
            self.state.has_records = True
            return

        if self._preview_cells:
            if idx >= len(self._preview_cells):
                idx = 0
                self.state.selected_cell_idx = 0
            cell = self._preview_cells[idx]
            png = render_cell_png_bytes(
                cell,
                mode="final",
                periodic_tile=bool(self.state.studio_periodic_tile),
                show_contact_circles=bool(self.state.studio_contact_circles),
                **style,
            )
            self.state.studio_image_url = bytes_to_data_url(png)
            self.state.convergence_image_url = ""
            self.state.studio_metrics = compute_cell_metrics(cell)
            self.state.has_initial = False
            self.state.has_records = False
            return

        self.state.studio_image_url = ""
        self.state.convergence_image_url = ""
        self.state.studio_metrics = {}
        self.state.has_initial = False
        self.state.has_records = False

    @change(
        "selected_cell_idx",
        "studio_view_mode",
        "studio_periodic_tile",
        "studio_contact_circles",
    )
    def _on_studio_view_changed(self, **_kwargs: Any) -> None:
        self.refresh_studio_view()

    def preview_initial(self) -> None:
        """
        Generate a fast, unrelaxed initial packing preview in memory.

        Samples inclusion positions and sizes according to the current YAML
        configuration without running NM-SPG optimization, updating the
        multi-cell selector and viewport immediately.
        """
        if self.state.is_running:
            return
        self.state.run_error = ""
        try:
            cells = preview_initial_cells(
                self.state.yaml_text,
                custom_shape_filename=self.state.custom_shape_filename,
                custom_shape_code=self.state.custom_shape_code,
            )
        except Exception as exc:
            self.state.run_error = f"Preview failed: {exc}"
            return

        self._records = []
        self._preview_cells = cells
        self.state.studio_view_mode = "final"
        self.state.selected_cell_idx = 0
        self.state.cell_items = [
            {
                "index": i,
                "label": f"Cell {i} (Initial)",
                "status": "preview",
            }
            for i in range(len(cells))
        ]
        self.state.progress_pct = 0.0
        self.state.progress_text = (
            f"Initial preview ready ({len(cells)} cell(s))"
        )
        self.refresh_studio_view()

    async def run_optimisation(self) -> None:
        """
        Execute full 2D cell generation and NM-SPG relaxation asynchronously.

        Runs the solver inside a worker thread via ``asyncio.to_thread`` while
        throttling iteration progress updates onto the Trame event loop, enabling
        live progress tracking, progressive multi-cell rendering, and early
        cancellation.
        """
        if self.state.is_running:
            return

        self._validate_current_config()
        if not self.state.config_valid:
            self.state.run_error = self.state.config_status_msg
            return

        self._cancel_event.clear()
        self._records = []
        self._preview_cells = []
        self.state.is_running = True
        self.state.run_error = ""
        self.state.cell_items = []
        self.state.selected_cell_idx = 0
        self.state.studio_view_mode = "final"
        self.state.progress_pct = 0.0
        self.state.progress_text = "Starting generation..."
        self.state.flush()

        loop = asyncio.get_running_loop()

        def _update_progress_on_loop(
            cell_idx: int,
            num_cells: int,
            it: int,
            it_max: int,
            f_val: float,
            d_norm: float,
        ) -> None:
            pct = (
                (cell_idx + (it / max(it_max, 1))) / max(num_cells, 1)
            ) * 100.0
            self.state.progress_pct = min(99.0, round(pct, 1))
            self.state.progress_text = (
                f"Cell {cell_idx + 1}/{num_cells} | "
                f"Iter {it}/{it_max} | f={f_val:.3e} | ||d||={d_norm:.3e}"
            )
            self.state.flush()

        def _progress_cb(
            cell_idx: int,
            num_cells: int,
            it: int,
            it_max: int,
            f_val: float,
            d_norm: float,
        ) -> bool | None:
            if self._cancel_event.is_set():
                return False
            now = time.monotonic()
            if it == 1 or (now - self._last_ui_refresh) >= 0.15:
                self._last_ui_refresh = now
                loop.call_soon_threadsafe(
                    _update_progress_on_loop,
                    cell_idx,
                    num_cells,
                    it,
                    it_max,
                    f_val,
                    d_norm,
                )
            return True

        def _on_cell_done_on_loop(rec: CellGenerationRecord) -> None:
            self._records.append(rec)
            self.state.cell_items = [
                {
                    "index": r.index,
                    "label": f"Cell {r.index} (seed {r.seed})",
                    "status": r.optimisation_result.status,
                }
                for r in self._records
            ]
            # Automatically display the first finished cell right away,
            # and keep user selection intact for subsequent cells.
            if len(self._records) == 1:
                self.state.selected_cell_idx = 0
                self.refresh_studio_view()
            self.state.flush()

        def _cell_done_cb(rec: CellGenerationRecord) -> None:
            loop.call_soon_threadsafe(_on_cell_done_on_loop, rec)

        try:
            records = await asyncio.to_thread(
                run_generation_in_memory,
                self.state.yaml_text,
                self.state.custom_shape_filename,
                self.state.custom_shape_code,
                _progress_cb,
                _cell_done_cb,
            )
            self._records = records
            self.state.cell_items = [
                {
                    "index": r.index,
                    "label": f"Cell {r.index} (seed {r.seed})",
                    "status": r.optimisation_result.status,
                }
                for r in records
            ]
            if self._cancel_event.is_set():
                self.state.progress_text = (
                    f"Cancelled ({len(records)} cell(s) captured)."
                )
            else:
                self.state.progress_pct = 100.0
                total_t = sum(r.elapsed_seconds for r in records)
                self.state.progress_text = (
                    f"Completed {len(records)} cell(s) in {total_t:.2f}s"
                )
            self.refresh_studio_view()
        except Exception as exc:
            self.state.run_error = f"Generation failed: {exc}"
            self.state.progress_text = "Error"
        finally:
            self.state.is_running = False
            self.state.flush()

    def cancel_optimisation(self) -> None:
        """
        Signal the running background optimization worker to stop cleanly.

        Sets an internal threading event checked at the start of each NM-SPG
        iteration; completed cells remain accessible in Generate Studio.
        """
        if self.state.is_running:
            self._cancel_event.set()
            self.state.progress_text = "Cancelling after current iteration..."

    # ------------------------------------------------------------------
    # Studio Exports (via Trame RPC triggers -> utils.download)
    # ------------------------------------------------------------------

    @trigger("export_studio_cell")
    def export_studio_cell(self, cell_idx: int, fmt: str) -> bytes:
        """
        Return downloadable bytes for the selected Generate Studio cell.

        Parameters
        ----------
        cell_idx : int
            Zero-based cell index within the active batch.
        fmt : str
            Target export extension (e.g. ``'png'``, ``'pdf'``, ``'json'``,
            ``'yaml'``, ``'npz'``).

        Returns
        -------
        bytes
            Serialized file or rendered image payload (empty bytes if unavailable).
        """
        idx = int(cell_idx)
        cell: Cell | None = None
        if self._records and 0 <= idx < len(self._records):
            rec = self._records[idx]
            cell = (
                rec.initial_cell
                if self.state.studio_view_mode == "initial"
                else rec.final_cell
            )
        elif self._preview_cells and 0 <= idx < len(self._preview_cells):
            cell = self._preview_cells[idx]

        if cell is None:
            return b""
        data, _ = export_cell_bytes(
            cell, fmt, plot_kwargs=self._current_plot_style()
        )
        return data

    @trigger("export_studio_zip")
    def export_studio_zip(self) -> bytes:
        """
        Package the active YAML config, all generated cells, and plots into a ZIP archive.

        Returns
        -------
        bytes
            ZIP archive payload (empty bytes if no optimization records exist).
        """
        if not self._records:
            return b""
        return export_batch_zip_bytes(
            self._records,
            self.state.yaml_text,
            formats=["png", "json"],
            plot_kwargs=self._current_plot_style(),
        )

    # ------------------------------------------------------------------
    # Cell Inspector Logic
    # ------------------------------------------------------------------

    @change("inspector_custom_upload")
    def _on_inspector_custom_uploaded(
        self, inspector_custom_upload: Any, **_kwargs: Any
    ) -> None:
        cf = _unwrap_client_file(inspector_custom_upload)
        if cf is None:
            return
        try:
            self.state.inspector_custom_filename = (
                cf.name or "custom_shapes.py"
            )
            self.state.inspector_custom_code = cf.content.decode("utf-8")
            self.state.inspector_error = ""
            self.state.available_shapes = sorted(
                ShapeRegistry.available_shapes()
            )
        except Exception as exc:
            self.state.inspector_error = (
                f"Failed to read custom shape file: {exc}"
            )
        finally:
            self.state.inspector_custom_upload = None

    @change("inspector_cell_upload")
    def _on_inspector_cell_uploaded(
        self, inspector_cell_upload: Any, **_kwargs: Any
    ) -> None:
        cf = _unwrap_client_file(inspector_cell_upload)
        if cf is None:
            return
        try:
            cell = load_cell_from_bytes(
                cf.name or "cell.json",
                cf.content,
                custom_shape_filename=(
                    self.state.inspector_custom_filename
                    or self.state.custom_shape_filename
                ),
                custom_shape_code=(
                    self.state.inspector_custom_code
                    or self.state.custom_shape_code
                ),
            )
            self._inspector_cell = cell
            self.state.inspector_filename = cf.name or "cell.json"
            self.state.inspector_error = ""
            self.state.has_inspector_cell = True
            self.refresh_inspector_view()
        except Exception as exc:
            self.state.inspector_error = f"Failed to load cell: {exc}"
        finally:
            self.state.inspector_cell_upload = None

    def _inspector_plot_kwargs(self) -> dict[str, Any]:
        def _parse_color(raw: Any, default: int) -> Any:
            s = str(raw).strip()
            if not s:
                return default
            try:
                return int(s)
            except ValueError:
                return s

        sz = int(self.state.inspector_size or 512)
        return {
            "background": _parse_color(self.state.inspector_bg, 0),
            "foreground": _parse_color(self.state.inspector_fg, 255),
            "size": (sz, sz),
            "dpi": 120,
        }

    def refresh_inspector_view(self) -> None:
        """
        Re-render the uploaded cell and summary metrics in Cell Inspector.

        Applies the active styling options (background, foreground, pixel size,
        2x2 periodic tiling, and contact-circle overlays).
        """
        if self._inspector_cell is None:
            self.state.inspector_image_url = ""
            self.state.inspector_metrics = {}
            self.state.has_inspector_cell = False
            return

        png = render_cell_png_bytes(
            self._inspector_cell,
            mode="final",
            periodic_tile=bool(self.state.inspector_periodic_tile),
            show_contact_circles=bool(self.state.inspector_contact_circles),
            **self._inspector_plot_kwargs(),
        )
        self.state.inspector_image_url = bytes_to_data_url(png)
        self.state.inspector_metrics = compute_cell_metrics(
            self._inspector_cell
        )
        self.state.has_inspector_cell = True

    @change(
        "inspector_periodic_tile",
        "inspector_contact_circles",
        "inspector_bg",
        "inspector_fg",
        "inspector_size",
    )
    def _on_inspector_style_changed(self, **_kwargs: Any) -> None:
        self.refresh_inspector_view()

    @trigger("export_inspector_cell")
    def export_inspector_cell(self, fmt: str) -> bytes:
        """
        Return downloadable bytes for the Cell Inspector cell in the requested format.

        Parameters
        ----------
        fmt : str
            Target export extension (e.g. ``'png'``, ``'pdf'``, ``'json'``,
            ``'yaml'``, ``'npz'``).

        Returns
        -------
        bytes
            Serialized cell or rendered image bytes (empty bytes if no cell is loaded).
        """
        if self._inspector_cell is None:
            return b""
        data, _ = export_cell_bytes(
            self._inspector_cell,
            fmt,
            plot_kwargs=self._inspector_plot_kwargs(),
        )
        return data

    # ------------------------------------------------------------------
    # Vuetify 3 Layout Builders
    # ------------------------------------------------------------------

    @staticmethod
    def _external_link_btn(
        label: str,
        *,
        href: Any,
        prepend_icon: str,
        variant: str = "text",
        size: str | None = None,
    ) -> None:
        """Render a Vuetify button opening an external URL safely in a new tab."""
        kwargs: dict[str, Any] = {
            "href": href,
            "target": "_blank",
            "rel": "noopener noreferrer",
            "__properties": ["target", "rel"],
            "prepend_icon": prepend_icon,
            "variant": variant,
        }
        if size is not None:
            kwargs["size"] = size
        v3.VBtn(label, **kwargs)

    def _build_ui(self) -> SinglePageLayout:
        with SinglePageLayout(self.server) as layout:
            layout.title.set_text("ShapeForge")

            with layout.toolbar:
                with v3.VTabs(
                    v_model=("active_page", "home"),
                    color="primary",
                    classes="ml-4",
                ):
                    v3.VTab(
                        "Home", value="home", prepend_icon="mdi-home-outline"
                    )
                    v3.VTab(
                        "Generate Studio",
                        value="studio",
                        prepend_icon="mdi-shape-plus-outline",
                    )
                    v3.VTab(
                        "Cell Inspector",
                        value="inspector",
                        prepend_icon="mdi-eye-outline",
                    )

                v3.VSpacer()

                with v3.VBtnToggle(
                    v_model=("dimension_mode", "2D"),
                    mandatory=True,
                    density="compact",
                    variant="outlined",
                    color="primary",
                    classes="mr-3",
                ):
                    v3.VBtn("2D", value="2D", size="small")
                    v3.VBtn("3D (PyVista)", value="3D", size="small")

                self._external_link_btn(
                    "Docs",
                    href=("docs_url",),
                    prepend_icon="mdi-book-open-variant",
                    size="small",
                )
                self._external_link_btn(
                    "GitHub",
                    href=("repo_url",),
                    prepend_icon="mdi-github",
                    size="small",
                )

            with layout.content:
                with v3.VContainer(fluid=True, classes="pa-4 pa-md-6"):
                    self._build_home_page()
                    self._build_studio_page()
                    self._build_inspector_page()

            return layout

    def _build_home_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'home'",
            style="max-width: 1180px;",
            classes="pa-0",
        ):
            # Hero header
            with v3.VCard(
                variant="tonal", color="primary", classes="mb-6 pa-2"
            ):
                with v3.VCardText():
                    html.Div(
                        "ShapeForge Studio",
                        classes="text-h4 font-weight-bold mb-2",
                    )
                    html.Div(
                        "Interactive Representative Volume Element (RVE) and periodic unit-cell "
                        "generation powered by Sobol/LHS spatial initialisation, NM-SPG overlap "
                        "relaxation, and extensible geometric shape plugins.",
                        classes="text-body-1 mb-4",
                    )
                    with v3.VRow(dense=True, align="center"):
                        with v3.VCol(cols="auto"):
                            v3.VBtn(
                                "Open Generate Studio",
                                color="primary",
                                variant="flat",
                                prepend_icon="mdi-play",
                                click="active_page = 'studio'",
                            )
                        with v3.VCol(cols="auto"):
                            v3.VBtn(
                                "Inspect Saved Cell",
                                variant="outlined",
                                prepend_icon="mdi-file-upload-outline",
                                click="active_page = 'inspector'",
                            )
                        with v3.VCol(cols="auto"):
                            self._external_link_btn(
                                "Read Documentation",
                                href=("docs_url",),
                                prepend_icon="mdi-open-in-new",
                            )

            # Core workflow feature cards
            html.Div(
                "Core Capabilities", classes="text-h6 font-weight-medium mb-3"
            )
            with v3.VRow(classes="mb-6"):
                features = [
                    (
                        "mdi-scatter-plot",
                        "1. RVE / Cell Generation",
                        "Load or write YAML configs with scipy.stats size distributions, "
                        "custom Python shapes (@register_shape), periodicity, and NM-SPG relaxation.",
                        "studio",
                        "Open Studio",
                    ),
                    (
                        "mdi-grid",
                        "2. RVE / Cell Visualisation",
                        "Preview initial vs. optimised packings, inspect 2x2 periodic seam continuity, "
                        "overlay contact-circle approximations, and track f / ||g|| convergence.",
                        "inspector",
                        "Open Inspector",
                    ),
                    (
                        "mdi-export",
                        "3. RVE / Cell Export",
                        "Download reproducible YAML configs, high-DPI PNG/PDF plots, JSON/YAML/NPZ "
                        "cell geometry, or complete multi-cell ZIP archives.",
                        "studio",
                        "Try Exports",
                    ),
                ]
                for icon, title, desc, target_page, btn_label in features:
                    with v3.VCol(cols="12", md="4"):
                        with v3.VCard(
                            variant="outlined",
                            classes="fill-height d-flex flex-column",
                        ):
                            with v3.VCardTitle(
                                classes="d-flex align-center ga-2"
                            ):
                                v3.VIcon(icon, color="primary")
                                html.Span(
                                    title,
                                    classes="text-subtitle-1 font-weight-bold",
                                )
                            with v3.VCardText(
                                classes="text-body-2 flex-grow-1"
                            ):
                                html.Div(desc)
                            with v3.VCardActions():
                                v3.VBtn(
                                    btn_label,
                                    variant="text",
                                    color="primary",
                                    click=f"active_page = '{target_page}'",
                                )

            # Quick-start presets
            html.Div(
                "Quick-Start Presets",
                classes="text-h6 font-weight-medium mb-3",
            )
            with v3.VRow(classes="mb-6"):
                for preset in PRESETS.values():
                    with v3.VCol(cols="12", md="4"):
                        with v3.VCard(
                            variant="outlined",
                            classes="fill-height d-flex flex-column",
                        ):
                            with v3.VCardTitle(
                                classes="d-flex align-center justify-space-between"
                            ):
                                html.Span(
                                    preset.title,
                                    classes="text-subtitle-1 font-weight-bold",
                                )
                                v3.VChip(
                                    preset.badge,
                                    size="x-small",
                                    color="secondary",
                                    variant="tonal",
                                )
                            with v3.VCardText(
                                classes="text-body-2 flex-grow-1"
                            ):
                                html.Div(preset.subtitle)
                            with v3.VCardActions():
                                v3.VBtn(
                                    "Load Preset in Studio",
                                    color="primary",
                                    variant="tonal",
                                    size="small",
                                    prepend_icon="mdi-rocket-launch-outline",
                                    click=(
                                        self.load_preset,
                                        f"['{preset.id}']",
                                        {"go_to_studio": True},
                                    ),
                                )

            # Registered shape inventory & links
            with v3.VCard(variant="outlined"):
                with v3.VCardText(
                    classes="d-flex flex-wrap align-center ga-2"
                ):
                    html.Span(
                        "Registered 2D Shapes:",
                        classes="text-subtitle-2 font-weight-bold mr-2",
                    )
                    v3.VChip(
                        "{{ shape_name }}",
                        v_for="shape_name in available_shapes",
                        key=("shape_name",),
                        size="small",
                        variant="outlined",
                        color="primary",
                    )

    def _build_studio_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'studio'", fluid=True, classes="pa-0"
        ):
            with v3.VRow():
                # ---------------- LEFT COLUMN: YAML & Solver Controls ----------------
                with v3.VCol(cols="12", lg="5"):
                    with v3.VCard(variant="outlined", classes="mb-3"):
                        with v3.VCardTitle(
                            classes="d-flex align-center justify-space-between"
                        ):
                            html.Span(
                                "YAML Configuration",
                                classes="text-subtitle-1 font-weight-bold",
                            )
                            with html.Div(classes="d-flex ga-2"):
                                v3.VBtn(
                                    "Download YAML",
                                    size="small",
                                    variant="tonal",
                                    prepend_icon="mdi-download",
                                    click="utils.download(yaml_download_name || 'config.yaml', yaml_text, 'text/yaml')",
                                )

                        with v3.VCardText():
                            with v3.VRow(
                                dense=True, align="center", classes="mb-2"
                            ):
                                with v3.VCol(cols="12", sm="6"):
                                    v3.VSelect(
                                        v_model=("selected_preset",),
                                        items=("preset_options",),
                                        item_title="title",
                                        item_value="value",
                                        label="Preset",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="12", sm="6"):
                                    v3.VFileInput(
                                        v_model=("yaml_upload", None),
                                        label="Upload YAML/JSON",
                                        accept=".yaml,.yml,.json",
                                        variant="outlined",
                                        density="compact",
                                        prepend_icon="",
                                        prepend_inner_icon="mdi-upload",
                                        hide_details=True,
                                    )

                            v3.VTextarea(
                                v_model=("yaml_text",),
                                label="Configuration YAML",
                                variant="outlined",
                                rows=15,
                                auto_grow=False,
                                no_resize=False,
                                classes="mt-2 font-monospace",
                                style="font-family: monospace; font-size: 12.5px;",
                                hide_details=True,
                            )

                            # Custom shape optional module panel
                            with v3.VExpansionPanels(
                                classes="mt-3", variant="accordion"
                            ):
                                with v3.VExpansionPanel():
                                    v3.VExpansionPanelTitle(
                                        "Custom Shapes (.py) — Optional"
                                    )
                                    with v3.VExpansionPanelText():
                                        with v3.VRow(
                                            dense=True, classes="mb-2"
                                        ):
                                            with v3.VCol(cols="6"):
                                                v3.VTextField(
                                                    v_model=(
                                                        "custom_shape_filename",
                                                        "",
                                                    ),
                                                    label="Filename (e.g. cshape.py)",
                                                    variant="outlined",
                                                    density="compact",
                                                    hide_details=True,
                                                )
                                            with v3.VCol(cols="6"):
                                                v3.VFileInput(
                                                    v_model=(
                                                        "custom_shape_upload",
                                                        None,
                                                    ),
                                                    label="Upload .py",
                                                    accept=".py",
                                                    variant="outlined",
                                                    density="compact",
                                                    prepend_icon="",
                                                    prepend_inner_icon="mdi-upload",
                                                    hide_details=True,
                                                )
                                        v3.VTextarea(
                                            v_model=("custom_shape_code", ""),
                                            label="Python custom shape implementation",
                                            variant="outlined",
                                            rows=8,
                                            style="font-family: monospace; font-size: 12px;",
                                            hide_details=True,
                                        )

                            # Validation banner
                            v3.VAlert(
                                v_if="config_valid",
                                type="success",
                                variant="tonal",
                                density="compact",
                                text=("config_status_msg",),
                                classes="mt-3",
                            )
                            v3.VAlert(
                                v_else=True,
                                type="error",
                                variant="tonal",
                                density="compact",
                                text=("config_status_msg",),
                                classes="mt-3",
                            )

                            v3.VAlert(
                                v_if="run_error",
                                type="error",
                                variant="outlined",
                                density="compact",
                                text=("run_error",),
                                classes="mt-2",
                            )

                            # Action buttons
                            with v3.VRow(dense=True, classes="mt-3"):
                                with v3.VCol(cols="6"):
                                    v3.VBtn(
                                        "Preview Initial",
                                        block=True,
                                        variant="outlined",
                                        color="secondary",
                                        prepend_icon="mdi-eye-outline",
                                        disabled=(
                                            "!config_valid || is_running",
                                        ),
                                        click=self.preview_initial,
                                    )
                                with v3.VCol(cols="6"):
                                    v3.VBtn(
                                        "Run Optimise",
                                        v_if="!is_running",
                                        block=True,
                                        variant="flat",
                                        color="primary",
                                        prepend_icon="mdi-play",
                                        disabled=("!config_valid",),
                                        click=self.run_optimisation,
                                    )
                                    v3.VBtn(
                                        "Cancel",
                                        v_else=True,
                                        block=True,
                                        variant="flat",
                                        color="error",
                                        prepend_icon="mdi-stop",
                                        click=self.cancel_optimisation,
                                    )

                            # Progress readout
                            with html.Div(classes="mt-3"):
                                v3.VProgressLinear(
                                    model_value=("progress_pct", 0),
                                    indeterminate=(
                                        "is_running && progress_pct === 0",
                                    ),
                                    color="primary",
                                    height=8,
                                    rounded=True,
                                    classes="mb-1",
                                )
                                html.Div(
                                    "{{ progress_text }}",
                                    classes="text-caption text-medium-emphasis",
                                )

                # ---------------- RIGHT COLUMN: Multi-Cell Viewer & Export ----------------
                with v3.VCol(cols="12", lg="7"):
                    with html.Div(v_show="dimension_mode === '3D'"):
                        build_3d_viewport_placeholder()

                    with html.Div(v_show="dimension_mode === '2D'"):
                        # Multi-cell selector bar
                        with v3.VCard(
                            v_if="cell_items.length > 0",
                            variant="outlined",
                            classes="mb-3",
                        ):
                            with v3.VCardText(
                                classes="py-2 px-3 d-flex flex-wrap align-center ga-2"
                            ):
                                html.Span(
                                    "Cells:",
                                    classes="text-caption font-weight-bold text-medium-emphasis mr-1",
                                )
                                with v3.VChipGroup(
                                    v_model=("selected_cell_idx", 0),
                                    mandatory=True,
                                    selected_class="text-primary",
                                ):
                                    v3.VChip(
                                        "{{ item.label }}",
                                        v_for="item in cell_items",
                                        key=("item.index",),
                                        value=("item.index",),
                                        size="small",
                                        variant="outlined",
                                        filter=True,
                                    )

                        # Viewer tabs
                        with v3.VTabs(
                            v_model=("studio_subtab", "viewport"),
                            density="compact",
                            color="primary",
                            classes="mb-2",
                        ):
                            v3.VTab("Cell View", value="viewport")
                            v3.VTab(
                                "Convergence",
                                value="convergence",
                                disabled=("!has_records",),
                            )
                            v3.VTab(
                                "Metrics",
                                value="metrics",
                                disabled=("!studio_image_url",),
                            )

                        with html.Div(v_show="studio_subtab === 'viewport'"):
                            build_2d_viewport(
                                image_state_key="studio_image_url",
                                mode_state_key="studio_view_mode",
                                has_initial_key="has_initial",
                                tile_state_key="studio_periodic_tile",
                                circles_state_key="studio_contact_circles",
                                on_render_refresh=self.refresh_studio_view,
                            )

                        with html.Div(
                            v_show="studio_subtab === 'convergence'"
                        ):
                            with v3.VCard(variant="outlined", classes="mb-3"):
                                with v3.VCardText(
                                    classes="d-flex align-center justify-center pa-4",
                                    style="min-height: 440px; background-color: #f8fafc;",
                                ):
                                    html.Img(
                                        v_if="convergence_image_url",
                                        src=("convergence_image_url",),
                                        style="max-width: 100%; max-height: 500px; object-fit: contain;",
                                    )

                        with html.Div(v_show="studio_subtab === 'metrics'"):
                            self._build_metrics_card(
                                metrics_key="studio_metrics",
                                has_solver_key="has_records",
                            )

                        # Export bar
                        with v3.VCard(variant="outlined"):
                            with v3.VCardText(
                                classes="py-2 px-3 d-flex flex-wrap align-center ga-2"
                            ):
                                html.Span(
                                    "Export Selected Cell:",
                                    classes="text-subtitle-2 font-weight-bold mr-2",
                                )
                                for label, fmt, mime in [
                                    ("PNG", "png", "image/png"),
                                    ("PDF", "pdf", "application/pdf"),
                                    ("JSON", "json", "application/json"),
                                    ("YAML", "yaml", "text/yaml"),
                                    ("NPZ", "npz", "application/octet-stream"),
                                ]:
                                    v3.VBtn(
                                        label,
                                        size="small",
                                        variant="tonal",
                                        disabled=("!studio_image_url",),
                                        click=(
                                            f"utils.download('cell_' + selected_cell_idx + '.{fmt}', "
                                            f"trigger('export_studio_cell', [selected_cell_idx, '{fmt}']), '{mime}')"
                                        ),
                                    )
                                v3.VSpacer()
                                v3.VBtn(
                                    "Download All (.zip)",
                                    size="small",
                                    color="primary",
                                    variant="flat",
                                    prepend_icon="mdi-folder-zip-outline",
                                    disabled=("!has_records",),
                                    click=(
                                        "utils.download('shapeforge_batch.zip', "
                                        "trigger('export_studio_zip', []), 'application/zip')"
                                    ),
                                )

    def _build_inspector_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'inspector'", fluid=True, classes="pa-0"
        ):
            with v3.VRow():
                with v3.VCol(cols="12", lg="4"):
                    with v3.VCard(variant="outlined", classes="mb-3"):
                        v3.VCardTitle(
                            "Load Saved Cell",
                            classes="text-subtitle-1 font-weight-bold",
                        )
                        with v3.VCardText():
                            v3.VFileInput(
                                v_model=("inspector_custom_upload", None),
                                label="Optional: Custom Shapes (.py)",
                                accept=".py",
                                variant="outlined",
                                density="compact",
                                prepend_icon="",
                                prepend_inner_icon="mdi-code-braces",
                                classes="mb-3",
                                hide_details=True,
                            )
                            v3.VFileInput(
                                v_model=("inspector_cell_upload", None),
                                label="Upload Cell (.json, .yaml, .pkl, .npz)",
                                accept=".json,.yaml,.yml,.pkl,.pickle,.npz",
                                variant="outlined",
                                density="compact",
                                prepend_icon="",
                                prepend_inner_icon="mdi-file-upload-outline",
                                hide_details=True,
                            )
                            v3.VAlert(
                                v_if="inspector_filename",
                                type="info",
                                variant="tonal",
                                density="compact",
                                text=("'Loaded: ' + inspector_filename",),
                                classes="mt-3",
                            )
                            v3.VAlert(
                                v_if="inspector_error",
                                type="error",
                                variant="tonal",
                                density="compact",
                                text=("inspector_error",),
                                classes="mt-2",
                            )

                            v3.VDivider(classes="my-4")
                            html.Div(
                                "Plot Styling",
                                classes="text-subtitle-2 font-weight-bold mb-2",
                            )
                            with v3.VRow(dense=True):
                                with v3.VCol(cols="4"):
                                    v3.VTextField(
                                        v_model=("inspector_bg", "0"),
                                        label="Background",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="4"):
                                    v3.VTextField(
                                        v_model=("inspector_fg", "255"),
                                        label="Foreground",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="4"):
                                    v3.VTextField(
                                        v_model=("inspector_size", 512),
                                        label="Size (px)",
                                        type="number",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )

                    self._build_metrics_card(
                        metrics_key="inspector_metrics",
                        has_solver_key="false",
                    )

                with v3.VCol(cols="12", lg="8"):
                    with html.Div(v_show="dimension_mode === '3D'"):
                        build_3d_viewport_placeholder()

                    with html.Div(v_show="dimension_mode === '2D'"):
                        build_2d_viewport(
                            image_state_key="inspector_image_url",
                            tile_state_key="inspector_periodic_tile",
                            circles_state_key="inspector_contact_circles",
                            empty_message="Upload a saved .json, .yaml, .pkl, or .npz cell file on the left to inspect and re-export it.",
                            on_render_refresh=self.refresh_inspector_view,
                        )
                        with v3.VCard(variant="outlined"):
                            with v3.VCardText(
                                classes="py-2 px-3 d-flex flex-wrap align-center ga-2"
                            ):
                                html.Span(
                                    "Re-Export Loaded Cell:",
                                    classes="text-subtitle-2 font-weight-bold mr-2",
                                )
                                for label, fmt, mime in [
                                    ("PNG", "png", "image/png"),
                                    ("PDF", "pdf", "application/pdf"),
                                    ("JSON", "json", "application/json"),
                                    ("YAML", "yaml", "text/yaml"),
                                    ("NPZ", "npz", "application/octet-stream"),
                                ]:
                                    v3.VBtn(
                                        label,
                                        size="small",
                                        variant="tonal",
                                        disabled=("!has_inspector_cell",),
                                        click=(
                                            f"utils.download('inspected_cell.{fmt}', "
                                            f"trigger('export_inspector_cell', ['{fmt}']), '{mime}')"
                                        ),
                                    )

    def _build_metrics_card(
        self, *, metrics_key: str, has_solver_key: str
    ) -> None:
        with v3.VCard(variant="outlined", classes="mb-3"):
            v3.VCardTitle(
                "Cell Summary & Metrics",
                classes="text-subtitle-1 font-weight-bold",
            )
            with v3.VCardText():
                with v3.VTable(density="compact"):
                    with html.Tbody():
                        rows = [
                            ("Domain Bounds", f"{metrics_key}.bounds"),
                            ("Domain Area", f"{metrics_key}.domain_area"),
                            (
                                "Total Inclusions",
                                f"{metrics_key}.total_inclusions",
                            ),
                            (
                                "Primary Inclusions",
                                f"{metrics_key}.primary_inclusions",
                            ),
                            (
                                "Periodic Copies",
                                f"{metrics_key}.periodic_copies",
                            ),
                            (
                                "Realized Volume Fraction",
                                f"{metrics_key}.realized_vf",
                            ),
                            (
                                "BBox Overlap Pairs",
                                f"{metrics_key}.bbox_overlaps",
                            ),
                        ]
                        for label, expr in rows:
                            with html.Tr():
                                html.Td(label, classes="font-weight-medium")
                                html.Td("{{ " + expr + " }}")

                        solver_rows = [
                            ("Seed", f"{metrics_key}.seed"),
                            ("Solver Status", f"{metrics_key}.status"),
                            ("Iterations", f"{metrics_key}.iter_count"),
                            ("Final f(x)", f"{metrics_key}.final_f"),
                            (
                                "Elapsed Time (s)",
                                f"{metrics_key}.elapsed_seconds",
                            ),
                        ]
                        for label, expr in solver_rows:
                            with html.Tr(v_if=has_solver_key):
                                html.Td(label, classes="font-weight-medium")
                                html.Td("{{ " + expr + " }}")

                with html.Div(
                    v_if=f"{metrics_key}.phase_counts",
                    classes="mt-3 d-flex flex-wrap align-center ga-2",
                ):
                    html.Span(
                        "Phase Counts:",
                        classes="text-caption font-weight-bold text-medium-emphasis",
                    )
                    v3.VChip(
                        "{{ pname }}: {{ pcount }}",
                        v_for=f"(pcount, pname) in {metrics_key}.phase_counts",
                        key=("pname",),
                        size="small",
                        color="primary",
                        variant="tonal",
                    )


def create_app(server: Any = None) -> ShapeForgeApp:
    """
    Instantiate and initialize the ShapeForge Trame application.

    Parameters
    ----------
    server : trame_server.core.Server or None, optional
        Optional Trame server instance.

    Returns
    -------
    ShapeForgeApp
        Configured Trame application ready to serve.
    """
    logging.getLogger("trame_client").setLevel(logging.WARNING)
    logging.getLogger("trame_server").setLevel(logging.WARNING)
    return ShapeForgeApp(server=server)


def main(**kwargs: Any) -> None:
    """
    CLI entry point for launching the ``shapeforge-ui`` web application.

    Parameters
    ----------
    **kwargs : Any
        Keyword arguments forwarded directly to ``server.start`` (in addition to
        standard Trame CLI flags such as ``--port``, ``--host``, and ``--server``).
    """
    app = create_app()
    app.server.start(**kwargs)
