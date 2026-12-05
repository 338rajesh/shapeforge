"""
Interactive Web UI Subpackage for ShapeForge.
=============================================

Provides a Trame + Vuetify 3 browser interface launched via ``shapeforge-ui``.
Install UI dependencies via ``pip install "shapeforge[ui]"``.
"""

from __future__ import annotations

from typing import Any


def main(**kwargs: Any) -> None:
    """
    Launch the ShapeForge Trame web interface.

    Raises
    ------
    ImportError
        If optional UI dependencies (``trame``, ``trame-vuetify``) are not installed.
    """
    try:
        from .app import main as _run_app
    except ModuleNotFoundError as exc:
        raise ImportError(
            "ShapeForge UI dependencies are not installed. "
            'Install them with: pip install "shapeforge[ui]"'
        ) from exc
    _run_app(**kwargs)


__all__ = ["main"]
