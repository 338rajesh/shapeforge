import asyncio
import io
import zipfile

import numpy as np
import pytest

from shapeforge.main import generate_cell_2d_detailed
from shapeforge.optim import OptimisationProblem, nmspg
from shapeforge.ui.backend import (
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
from shapeforge.ui.presets import PRESETS


def test_nmspg_callback_and_cancel():
    class SimpleQuad(OptimisationProblem):
        def f(self, x):
            return float(0.5 * np.sum(x**2))

        def grad_f(self, x):
            return x.copy()

        def projection(self, x):
            return x

    seen = []

    def cb(iteration, f_val, d_norm):
        seen.append((iteration, f_val, d_norm))
        return iteration < 2

    res = nmspg(SimpleQuad(), np.array([10.0, -5.0]), iter_max=50, callback=cb)
    assert res.status == "failure"
    assert res.failure_message is not None
    assert "cancelled" in res.failure_message.lower()
    assert len(seen) == 2


def test_generate_cell_2d_detailed_in_memory_and_callbacks(tmp_path):
    out_dir = tmp_path / "should_not_exist"
    cfg_dict = {
        "num_cells": 2,
        "metadata": {"title": "detailed-test", "rng_seed": 7, "log_level": "warning"},
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 16.0, "y_max": 16.0},
        },
        "shapes": [
            {"name": "Circle", "volume_fraction": 0.15, "params": {"radius": 1.0}}
        ],
        "packing": {
            "periodicity": False,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 2.0,
            "adjust_bounds_to_exact_vf": False,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {"name": "nmspg", "iter_max": 50},
        },
        "export": {
            "output_dir": str(out_dir),
            "as_array": False,
            "formats": ["png", "json"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }

    progress_events = []
    completed = []

    records = generate_cell_2d_detailed(
        cfg_dict,
        export_files=False,
        p_bar=False,
        progress_callback=lambda ci, nc, it, itm, fv, dn: progress_events.append(
            (ci, nc, it)
        )
        or True,
        on_cell_complete=completed.append,
    )

    assert len(records) == 2
    assert len(completed) == 2
    assert not any(out_dir.iterdir())
    assert progress_events[0][1] == 2
    assert records[0].seed == 7
    assert records[1].seed == 8


def test_validate_yaml_text_builtin_and_custom():
    res = validate_yaml_text(PRESETS["polydisperse_circles"].yaml_text)
    assert res.valid
    assert res.summary["num_cells"] == 1
    assert res.summary["periodicity"] is True

    cshape_preset = PRESETS["custom_cshape"]
    res_c = validate_yaml_text(
        cshape_preset.yaml_text,
        custom_shape_filename=cshape_preset.custom_shape_filename,
        custom_shape_code=cshape_preset.custom_shape_code,
    )
    assert res_c.valid
    assert "cshape" in res_c.summary["phase_names"]

    bad_syntax = validate_yaml_text(":\n  - [unclosed")
    assert not bad_syntax.valid

    empty_cfg = validate_yaml_text("")
    assert not empty_cfg.valid


def test_ui_backend_render_metrics_and_exports():
    preset = PRESETS["periodic_multiphase"]
    previews = preview_initial_cells(preset.yaml_text)
    assert len(previews) == 2

    records = run_generation_in_memory(preset.yaml_text)
    assert len(records) == 2
    rec0 = records[0]

    # Single, side-by-side, periodic 2x2, and contact circles renders
    png_final = render_cell_png_bytes(rec0.final_cell, size=(128, 128), dpi=72)
    assert png_final.startswith(b"\x89PNG")
    assert bytes_to_data_url(png_final).startswith("data:image/png;base64,")

    png_sbs = render_cell_png_bytes(
        rec0.final_cell,
        mode="side_by_side",
        initial_cell=rec0.initial_cell,
        show_contact_circles=True,
        size=(128, 128),
        dpi=72,
    )
    assert png_sbs.startswith(b"\x89PNG")

    png_tile = render_cell_png_bytes(
        rec0.final_cell,
        periodic_tile=True,
        show_contact_circles=True,
        size=(128, 128),
        dpi=72,
    )
    assert png_tile.startswith(b"\x89PNG")

    conv_png = render_convergence_png_bytes(rec0.optimisation_result, dpi=72)
    assert conv_png.startswith(b"\x89PNG")

    metrics = compute_cell_metrics(rec0.final_cell, rec0)
    assert metrics["total_inclusions"] >= metrics["primary_inclusions"]
    assert metrics["seed"] == 5

    # Export and reload round-trip
    for ext in ("json", "yaml", "npz"):
        payload, _ = export_cell_bytes(rec0.final_cell, ext)
        reloaded = load_cell_from_bytes(f"cell.{ext}", payload)
        assert len(reloaded.shapes) == len(rec0.final_cell.shapes)

    zip_bytes = export_batch_zip_bytes(
        records, preset.yaml_text, formats=["json"], plot_kwargs={"size": (64, 64), "background": 0, "foreground": 255, "dpi": 72}
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "config.yaml" in names
        assert "final_0.json" in names
        assert "final_1.json" in names
        assert "fg_variation_0.png" in names
        assert "fg_variation_1.png" in names


def test_trame_app_end_to_end():
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from shapeforge.ui.app import create_app

    server = get_server(name="test_shapeforge_ui", client_type="vue3")
    app = create_app(server=server)
    html_str = app.ui.html
    assert "html-error" not in html_str
    assert app.state.config_valid is True

    import re

    href_btns = re.findall(r"<VBtn[^>]*href[^>]*>", html_str)
    assert len(href_btns) >= 3
    for tag in href_btns:
        assert 'target="_blank"' in tag
        assert 'rel="noopener noreferrer"' in tag

    app.load_preset("periodic_multiphase", go_to_studio=True)
    assert app.state.active_page == "studio"

    app.preview_initial()
    assert len(app.state.cell_items) == 2
    assert app.state.studio_image_url.startswith("data:image/png;base64,")

    asyncio.run(app.run_optimisation())
    assert len(app._records) == 2
    assert app.state.has_records is True
    assert app.state.convergence_image_url.startswith("data:image/png;base64,")

    # Switch multi-cell selection
    app.state.selected_cell_idx = 1
    app.refresh_studio_view()
    assert app.state.studio_metrics["seed"] == 6

    # Export triggers and Cell Inspector upload handler
    json_bytes = app.export_studio_cell(0, "json")
    zip_bytes = app.export_studio_zip()
    assert len(json_bytes) > 0
    assert len(zip_bytes) > 0

    app._on_inspector_cell_uploaded(
        {"name": "final_0.json", "content": json_bytes}
    )
    assert app.state.has_inspector_cell is True
    assert app.state.inspector_image_url.startswith("data:image/png;base64,")
    assert len(app.export_inspector_cell("png")) > 0
