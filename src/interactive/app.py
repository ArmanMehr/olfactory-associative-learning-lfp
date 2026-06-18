import sys
import traceback
from pathlib import Path
from pprint import pformat
from typing import Any

import streamlit as st

from interactive.pages import PAGES
from interactive.widgets import build_config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _dump_config(config: Any) -> str:
    """Recursively convert slice objects to [start, stop] for display."""

    def convert(v: Any) -> Any:
        if isinstance(v, slice):
            return [v.start, v.stop]
        if isinstance(v, tuple):
            return tuple(convert(x) for x in v)
        if isinstance(v, list):
            return [convert(x) for x in v]
        if isinstance(v, dict):
            return {k: convert(val) for k, val in v.items()}
        return v

    return pformat(convert(config.model_dump()), indent=2, sort_dicts=False)


def main() -> None:
    st.set_page_config(layout="wide", page_title="Neural Data Figures")

    page = _select_page()

    with st.sidebar:
        st.title("Settings")
        config = _render_config_form(page)

    _display_figure(page, config)


def _select_page():
    page_names = [p.label for p in PAGES]
    with st.sidebar:
        st.title("Navigation")
        selected = st.radio(
            "Figures",
            options=page_names,
            index=_get_initial_index(page_names),
            key="page_selector",
            label_visibility="collapsed",
        )
    for p in PAGES:
        if p.label == selected:
            return p
    return PAGES[0]


def _get_initial_index(page_names: list[str]) -> int:
    if "page_selector" in st.session_state:
        try:
            return page_names.index(st.session_state.page_selector)
        except ValueError:
            pass
    return 0


def _render_config_form(page):
    st.header(page.label.split(" — ")[0])
    st.caption(page.label)

    config_class = page.config_class
    overrides = page.default_config.model_dump() if page.default_config else {}

    if "base_path" in config_class.model_fields and "base_path" not in overrides:
        default_path = config_class.model_fields["base_path"].default
        if default_path and not Path(default_path).is_absolute():
            overrides["base_path"] = str(PROJECT_ROOT / default_path)

    with st.expander("⚙️ Configuration", expanded=True):
        try:
            return build_config(
                config_class, prefix=f"cfg_{page.name}", overrides=overrides
            )
        except Exception as e:
            st.error(f"Failed to build config: {e}")
            st.stop()


def _display_figure(page, config) -> None:
    with st.spinner("Generating figure ..."):
        try:
            fig = page.generate(config=config, open_in_system=False, save=False)
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Figure generation failed: {e}")
            st.code(traceback.format_exc(), language="python")
            return

        with st.expander("📋 Current configuration", expanded=False):
            try:
                st.code(config.model_dump_json(indent=2), language="json")
            except Exception:
                st.code(_dump_config(config), language="python")


if __name__ == "__main__":
    main()
