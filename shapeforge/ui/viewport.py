"""
Reusable Viewport Panel Components for the ShapeForge Trame UI.
===============================================================

Provides both the 2D Matplotlib/rasterized viewport panel and the interactive
3D PyVista (``trame-pyvista``) viewport panel shared across Generate Studio and
Cell Inspector.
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
    show_extrude_btn: bool = True,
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
    show_extrude_btn : bool, optional
        Whether to show a quick ``3D Extrude`` shortcut button (default: True).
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
                if show_extrude_btn:
                    with v3.VCol(cols="auto"):
                        v3.VBtn(
                            "Extrude 3D",
                            size="small",
                            variant="tonal",
                            color="primary",
                            prepend_icon="mdi-cube-scan",
                            disabled=(f"!{image_state_key}",),
                            click="dimension_mode = '3D'",
                            title="Extrude this 2D cell along Z in 3D PyVista view",
                        )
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


def build_3d_viewport(
    *,
    plotter: Any | None,
    mode_state_key: str | None = None,
    has_initial_key: str | None = None,
    tile_state_key: str = "view_periodic_tile_3d",
    box_state_key: str = "view_domain_box_3d",
    opacity_state_key: str = "view_opacity_3d",
    has_scene_key: str = "has_3d_scene",
    extrude_thickness_key: str | None = None,
    is_extruded_key: str | None = None,
    on_render_refresh: Callable[[], None] | None = None,
) -> dict[str, Callable[..., Any]] | None:
    """
    Build the interactive 3D PyVista viewport inside the current Vuetify context.

    Falls back cleanly to an informational placeholder if ``pyvista`` or
    ``trame-pyvista`` is not installed.

    Parameters
    ----------
    plotter : pyvista.Plotter or None
        Off-screen PyVista plotter instance bound to the Trame scene.
    mode_state_key : str or None, optional
        Optional state key switching between ``'final'`` and ``'initial'`` 3D cells.
    has_initial_key : str or None, optional
        Optional state key indicating whether an initial 3D cell exists.
    tile_state_key : str, optional
        State key toggling 2x2x2 (3D) or 2x2 (extruded 2D) periodic tiling.
    box_state_key : str, optional
        State key toggling the bounding cuboid wireframe.
    opacity_state_key : str, optional
        State key controlling inclusion opacity.
    has_scene_key : str, optional
        State key indicating whether a 3D scene has been populated.
    extrude_thickness_key : str or None, optional
        Optional state key specifying extrusion thickness along ``+Z`` when
        viewing a 2D cell in 3D mode.
    is_extruded_key : str or None, optional
        Optional boolean state key indicating the active 3D scene is an
        extruded 2D cell.
    on_render_refresh : callable, optional
        Optional refresh callback.

    Returns
    -------
    dict or None
        Dictionary containing ``'update'`` and ``'reset_camera'`` callbacks
        if ``trame_pyvista`` is available, otherwise None.
    """
    try:
        from trame_pyvista.ui import plotter_ui
    except ModuleNotFoundError:
        build_3d_viewport_placeholder()
        return None

    if plotter is None:
        build_3d_viewport_placeholder()
        return None

    with v3.VCard(variant="outlined", classes="mb-3"):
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

                with v3.VCol(cols="auto", classes="d-flex align-center ga-4 ml-2"):
                    v3.VSwitch(
                        v_model=(tile_state_key, False),
                        label="Periodic Tile",
                        density="compact",
                        color="primary",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        v_model=(box_state_key, True),
                        label="Domain Box",
                        density="compact",
                        color="secondary",
                        hide_details=True,
                    )

                with v3.VCol(cols="12", sm="3", classes="ml-2"):
                    v3.VSlider(
                        v_model=(opacity_state_key, 1.0),
                        min=0.15,
                        max=1.0,
                        step=0.05,
                        label="Opacity",
                        density="compact",
                        hide_details=True,
                    )

                if extrude_thickness_key is not None and is_extruded_key is not None:
                    with v3.VCol(
                        v_if=is_extruded_key,
                        cols="auto",
                        classes="ml-2",
                    ):
                        v3.VTextField(
                            v_model=(extrude_thickness_key, 1.0),
                            label="Thickness (Z)",
                            type="number",
                            min=0.05,
                            step=0.25,
                            variant="outlined",
                            density="compact",
                            hide_details=True,
                            style="width: 135px;",
                        )

                v3.VSpacer()
                view_hooks: dict[str, Any] = {}
                with v3.VCol(cols="auto", classes="d-flex ga-1"):
                    if is_extruded_key is not None:
                        v3.VBtn(
                            "2D View",
                            v_if=is_extruded_key,
                            size="small",
                            variant="tonal",
                            prepend_icon="mdi-vector-square",
                            click="dimension_mode = '2D'",
                        )
                    if on_render_refresh is not None:
                        v3.VBtn(
                            icon="mdi-refresh",
                            size="small",
                            variant="text",
                            click=on_render_refresh,
                            title="Re-render 3D scene",
                        )

        v3.VDivider()

        with v3.VCardText(classes="pa-0", style="height: 500px; position: relative;"):
            view = plotter_ui(
                plotter,
                mode="trame",
                default_server_rendering=False,
                add_menu=True,
                collapse_menu=True,
            )
            view_hooks["update"] = view.update
            view_hooks["reset_camera"] = view.reset_camera

        with v3.VCardActions(v_if=has_scene_key, classes="px-3 py-1"):
            v3.VBtn(
                "Reset Camera",
                size="x-small",
                variant="text",
                prepend_icon="mdi-camera-retake-outline",
                click=view.reset_camera,
            )

    return view_hooks


def build_3d_viewport_placeholder() -> None:
    """
    Placeholder card shown when 3D PyVista dependencies are not installed.
    """
    with v3.VAlert(
        type="info",
        variant="tonal",
        title="3D PyVista Workbench",
        classes="my-2",
    ):
        html.Div(
            "Install optional PyVista dependencies (`pip install \"shapeforge[viz3d]\" "
            "trame-pyvista`) to enable interactive 3D RVE rendering.",
            classes="text-body-2",
        )
