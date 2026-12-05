"""
Reusable Viewport Panel Components for the ShapeForge Trame UI.
===============================================================

Provides the 2D Matplotlib/rasterized viewport panel shared across Generate
Studio and Cell Inspector, structured with a dimension-agnostic interface so a
future 3D PyVista (``trame-pyvista``) viewport can plug into the same slot.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from trame.widgets import html
from trame.widgets import vuetify3 as v3


def build_2d_viewport(
    *,
    image_state_key: str,
    mode_state_key: str | None = None,
    has_initial_key: str | None = None,
    tile_state_key: str = "view_periodic_tile",
    circles_state_key: str = "view_contact_circles",
    empty_message: str = "Load a configuration and click 'Preview Initial' or 'Run Optimise' to render a unit cell.",
    on_render_refresh: Callable[[], None] | None = None,
) -> None:
    """
    Build the 2D unit-cell visualization viewport inside the current Vuetify context.

    Parameters
    ----------
    image_state_key : str
        Trame state key holding the base64 PNG ``data:image/png;base64,...`` URL.
    mode_state_key : str or None, optional
        Optional Trame state key controlling view mode
        (``'final'``, ``'initial'``, or ``'side_by_side'``).
    has_initial_key : str or None, optional
        Optional state key indicating whether an initial cell snapshot exists.
    tile_state_key : str, optional
        State key toggling 2x2 periodic seam tiling (default: ``'view_periodic_tile'``).
    circles_state_key : str, optional
        State key toggling contact-circle overlay rendering
        (default: ``'view_contact_circles'``).
    empty_message : str, optional
        Placeholder message displayed before any cell has been rendered.
    on_render_refresh : callable, optional
        Optional refresh button callback.
    """
    with v3.VCard(variant="outlined", classes="mb-3"):
        # Viewport control strip
        with v3.VCardText(classes="py-2 px-3"):
            with v3.VRow(align="center", dense=True):
                if mode_state_key is not None:
                    with v3.VCol(cols="auto"):
                        with v3.VBtnToggle(
                            v_model=(mode_state_key, "final"),
                            mandatory=True,
                            density="compact",
                            color="primary",
                            variant="outlined",
                        ):
                            v3.VBtn("Final", value="final", size="small")
                            v3.VBtn(
                                "Initial",
                                value="initial",
                                size="small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )
                            v3.VBtn(
                                "Side-by-Side",
                                value="side_by_side",
                                size="small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )

                with v3.VCol(cols="auto", classes="d-flex align-center ga-4 ml-2"):
                    v3.VSwitch(
                        v_model=(tile_state_key, False),
                        label="2x2 Periodic Tile",
                        density="compact",
                        color="primary",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        v_model=(circles_state_key, False),
                        label="Contact Circles",
                        density="compact",
                        color="secondary",
                        hide_details=True,
                    )

                v3.VSpacer()
                if on_render_refresh is not None:
                    with v3.VCol(cols="auto"):
                        v3.VBtn(
                            icon="mdi-refresh",
                            size="small",
                            variant="text",
                            click=on_render_refresh,
                            title="Re-render viewport",
                        )

        v3.VDivider()

        # Image canvas / placeholder
        with v3.VCardText(
            classes="d-flex align-center justify-center pa-4",
            style="min-height: 440px; background-color: #f8fafc;",
        ):
            html.Img(
                v_if=image_state_key,
                src=(image_state_key,),
                style=(
                    "max-width: 100%; max-height: 540px; "
                    "object-fit: contain; border-radius: 6px; "
                    "box-shadow: 0 2px 10px rgba(0,0,0,0.08);"
                ),
            )
            with v3.VSheet(
                v_else=True,
                color="transparent",
                classes="text-center pa-8 text-medium-emphasis",
            ):
                v3.VIcon("mdi-cube-outline", size="48", classes="mb-3")
                html.Div(empty_message, classes="text-body-2")


def build_3d_viewport_placeholder() -> None:
    """
    Placeholder card marking the planned 3D PyVista (``trame-pyvista``) viewport slot.

    When 3D RVE generation is added to ShapeForge, this slot will embed
    ``pyvista.trame.ui.plotter_ui(pv_plotter)`` with interactive slicing planes,
    per-phase opacity controls, and 2x2x2 periodic tiling.
    """
    with v3.VAlert(
        type="info",
        variant="tonal",
        title="3D PyVista Workbench (Roadmap)",
        classes="my-2",
    ):
        html.Div(
            "3D RVE generation and interactive VTK/PyVista rendering via "
            "trame-pyvista will plug directly into this viewport slot without "
            "changing the workflow or YAML configuration pipeline.",
            classes="text-body-2",
        )
