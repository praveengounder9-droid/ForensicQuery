"""UI smoke tests verifying all 6 Streamlit pages render cleanly without exceptions."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_all_six_pages_render_without_exceptions() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"

    for page_name in (
        "Case Documents",
        "Ask ForensicQuery",
        "Contextual Evidence Discovery",
        "Timeline",
        "Evaluation",
        "Dashboard",
    ):
        at.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"
