import types
from abc import ABC, abstractmethod
from typing import Any, Callable, Literal, get_args, get_origin

import streamlit as st
from pydantic_core import PydanticUndefined


def _friendly(name: str) -> str:
    return name.replace("_", " ").title()


def _unwrap_optional(typ: Any) -> Any:
    origin = get_origin(typ)
    if origin is types.UnionType:
        non_none = [a for a in get_args(typ) if a is not type(None)]
        return non_none[0] if non_none else typ
    return typ


class TypeMatcher(ABC):
    @abstractmethod
    def match(self, typ: Any) -> bool: ...

    @abstractmethod
    def render(self, name: str, typ: Any, default: Any, key: str) -> Any: ...


class MatchSimple(TypeMatcher):
    def __init__(self, pytype: type, widget: Callable, **extra):
        self._pytype = pytype
        self._widget = widget
        self._extra = extra

    def match(self, typ: Any) -> bool:
        return typ is self._pytype

    def render(self, name: str, typ: Any, default: Any, key: str) -> Any:
        kwargs = {"label": _friendly(name), "value": default, "key": key, **self._extra}
        return self._widget(**kwargs)


class MatchLiteral(TypeMatcher):
    def match(self, typ: Any) -> bool:
        return get_origin(typ) is Literal

    def render(self, name: str, typ: Any, default: Any, key: str) -> Any:
        options = list(get_args(typ))
        idx = options.index(default) if default in options else 0
        return st.selectbox(_friendly(name), options=options, index=idx, key=key)


class MatchTupleOfLists(TypeMatcher):
    def match(self, typ: Any) -> bool:
        origin = get_origin(typ)
        if origin is not tuple:
            return False
        args = get_args(typ)
        if not args:
            return False
        return all(get_origin(a) is list for a in args)

    def render(self, name: str, typ: Any, default: Any, key: str) -> Any:
        args = get_args(typ)
        values = []
        for i, (arg, d) in enumerate(zip(args, default)):
            inner_args = get_args(arg)
            if inner_args and inner_args[0] is str:
                val = st.text_area(
                    f"{_friendly(name)} [{i + 1}]",
                    value="\n".join(d) if isinstance(d, (list, tuple)) else str(d),
                    key=f"{key}_{i}",
                )
                values.append([x.strip() for x in val.split("\n") if x.strip()])
            else:
                values.append(d)
        return tuple(values)


class MatchTuple(TypeMatcher):
    def match(self, typ: Any) -> bool:
        return get_origin(typ) is tuple

    def render(self, name: str, typ: Any, default: Any, key: str) -> Any:
        args = get_args(typ)
        if not args:
            return default

        flat = self._flatten(args)
        if flat is not None:
            return self._render_flat(name, flat, default, key)

        if all(get_origin(a) is tuple for a in args):
            return self._render_nested(name, args, default, key)

        if all(a is slice for a in args):
            return self._render_slices(name, default, key)

        return default

    def _flatten(self, args: tuple) -> list[tuple[type, bool]] | None:
        flat: list[tuple[type, bool]] = []
        for a in args:
            origin = get_origin(a)
            if origin is types.UnionType:
                inner = _unwrap_optional(a)
                is_optional = type(None) in get_args(a)
                if inner is float:
                    flat.append((float, is_optional))
                elif inner is int:
                    flat.append((int, is_optional))
                else:
                    return None
            elif origin is tuple:
                sub = self._flatten(get_args(a))
                if sub is None:
                    return None
                flat.extend(sub)
            elif a in (float, int, str, bool):
                flat.append((a, False))
            else:
                return None
        return flat

    def _render_flat(
        self, name: str, flat: list[tuple[type, bool]], default: Any, key: str
    ) -> Any:
        flat_default = self._flatten_default(default, flat)
        n = len(flat)
        if name:
            st.markdown(f"**{_friendly(name)}**")
        cols = st.columns(n * 2 - 1, vertical_alignment="center")
        values = []
        for i, ((ftype, is_optional), fdefault) in enumerate(zip(flat, flat_default)):
            col_idx = i * 2
            with cols[col_idx]:
                if is_optional:
                    inner = st.columns([2, 8])
                    with inner[0]:
                        is_none = st.checkbox(
                            "∞",
                            value=(fdefault is None),
                            key=f"{key}_{i}_none",
                        )
                    with inner[1]:
                        display_val = (
                            0
                            if fdefault is None
                            else (int(fdefault) if ftype is int else float(fdefault))
                        )
                        v = st.number_input(
                            label=f"{_friendly(name)} [{i + 1}]",
                            label_visibility="collapsed",
                            value=display_val,
                            disabled=is_none,
                            key=f"{key}_{i}",
                            step=1 if ftype is int else None,
                        )
                    values.append(None if is_none else v)
                else:
                    cast_val = int(fdefault) if ftype is int else float(fdefault)
                    kwargs: dict = {
                        "label": f"{_friendly(name)} [{i + 1}]",
                        "label_visibility": "collapsed",
                        "value": cast_val,
                        "key": f"{key}_{i}",
                    }
                    if ftype is int:
                        kwargs["step"] = 1
                    v = st.number_input(**kwargs)
                    values.append(v)
            if i < len(flat) - 1:
                with cols[col_idx + 1]:
                    st.markdown(
                        "<div style='height:38px;display:flex;align-items:center;justify-content:center'>–</div>",
                        unsafe_allow_html=True,
                    )
        return self._reconstruct(values, default, flat)

    def _flatten_default(self, default: Any, flat: list[tuple[type, bool]]) -> list:
        result: list = []
        self._flatten_default_recursive(default, result)
        return result

    def _flatten_default_recursive(self, val: Any, result: list) -> None:
        if isinstance(val, tuple):
            for item in val:
                self._flatten_default_recursive(item, result)
        elif isinstance(val, slice):
            result.append(val.start)
            result.append(val.stop)
        else:
            result.append(val)

    def _reconstruct(
        self, values: list, default: Any, flat: list[tuple[type, bool]]
    ) -> Any:
        it = iter(values)
        return self._reconstruct_from_iter(it, default)

    def _reconstruct_from_iter(self, it: Any, template: Any) -> Any:
        if isinstance(template, tuple):
            result = []
            for item in template:
                if isinstance(item, tuple):
                    result.append(self._reconstruct_from_iter(it, item))
                elif isinstance(item, slice):
                    result.append(slice(int(next(it)), int(next(it))))
                else:
                    v = next(it)
                    if item is not None and v is not None:
                        result.append(type(item)(v))
                    else:
                        result.append(v)
            return tuple(result)
        return next(it)

    def _render_nested(self, name: str, args: tuple, default: Any, key: str) -> Any:
        values = []
        for i, (arg, d) in enumerate(zip(args, default)):
            sub_key = f"{key}_{i}"
            st.markdown(f"**{_friendly(name)} [{i + 1}]**")
            flat = self._flatten(get_args(arg))
            if flat is not None:
                v = self._render_flat("", flat, d, sub_key)
            elif all(a is slice for a in get_args(arg)):
                v = self._render_slices("", d, sub_key)
            else:
                v = self.render("", arg, d, sub_key)
            values.append(v)
        return tuple(values)

    def _render_slices(self, name: str, default: Any, key: str) -> Any:
        label = _friendly(name)
        parts = []
        for i in range(2):
            d = default[i] if i < len(default) else slice(0, 0)
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            with c1:
                s = st.number_input(
                    f"{label} [{i + 1}] Start" if label else f"[{i + 1}] Start",
                    value=d.start,
                    step=1,
                    key=f"{key}_s{i}",
                )
            with c2:
                e = st.number_input(
                    f"{label} [{i + 1}] Stop" if label else f"[{i + 1}] Stop",
                    value=d.stop,
                    step=1,
                    key=f"{key}_e{i}",
                )
            parts.append(slice(s, e))
        return tuple(parts)


class MatchList(TypeMatcher):
    def match(self, typ: Any) -> bool:
        return get_origin(typ) is list

    def render(self, name: str, typ: Any, default: Any, key: str) -> Any:
        args = get_args(typ)
        if not args:
            return default

        elem_type = args[0]
        if get_origin(elem_type) is tuple:
            return self._render_list_of_tuples(name, elem_type, default, key)

        return default

    def _render_list_of_tuples(
        self, name: str, elem_type: Any, default: Any, key: str
    ) -> Any:
        inner_args = get_args(elem_type)
        n_fields = len(inner_args)
        labels = (
            ["Phase Ch", "Amp Ch"]
            if n_fields == 2
            else [f"Field {i}" for i in range(n_fields)]
        )

        with st.container():
            st.markdown(f"**{_friendly(name)}**")
            items = list(default)

            remove_idx = None
            for i in range(len(items)):
                cols = st.columns(
                    [2, 2, 1] if n_fields == 2 else [3, 1], vertical_alignment="bottom"
                )
                vals = []
                for j in range(n_fields):
                    with cols[j]:
                        raw = items[i][j] if isinstance(items[i], (list, tuple)) else 0
                        step = 1 if inner_args[j] is int else None
                        val = int(raw) if inner_args[j] is int else float(raw)
                        v = st.number_input(
                            labels[j] if n_fields > 1 else "",
                            value=val,
                            step=step,
                            key=f"{key}_{i}_{j}",
                        )
                        vals.append(v)
                if n_fields == 2:
                    with cols[2]:
                        if st.button("✕", key=f"{key}_del_{i}"):
                            remove_idx = i
                items[i] = tuple(vals)

            if remove_idx is not None:
                items.pop(remove_idx)
                st.rerun()

            if st.button("+ Add", key=f"{key}_add"):
                items.append(tuple(int() if a is int else float() for a in inner_args))
                st.rerun()

            return items


RENDERERS: list[TypeMatcher] = [
    MatchSimple(bool, st.checkbox),
    MatchSimple(int, st.number_input, step=1),
    MatchSimple(float, st.number_input),
    MatchSimple(str, st.text_input),
    MatchLiteral(),
    MatchTupleOfLists(),
    MatchTuple(),
    MatchList(),
]


def _empty_default(typ: Any) -> Any:
    origin = get_origin(typ)
    if origin is list:
        return []
    if origin is tuple:
        args = get_args(typ)
        if all(get_origin(a) is list for a in args):
            return tuple([] for _ in args)
        return tuple(_empty_default(a) for a in args)
    return None


def render_field(name: str, typ: Any, default: Any, key: str) -> Any:
    for matcher in RENDERERS:
        if matcher.match(typ):
            return matcher.render(name, typ, default, key)
    return default


def build_config(
    config_class: type, prefix: str = "cfg", overrides: dict | None = None
) -> Any:
    fields = {}
    overrides = overrides or {}
    for fname, finfo in config_class.model_fields.items():
        ftype = finfo.annotation
        fdefault = overrides.get(fname, finfo.default)
        if fdefault is PydanticUndefined:
            if finfo.default_factory is not None:
                fdefault = finfo.default_factory()
            else:
                fdefault = _empty_default(ftype)
        full_key = f"{prefix}_{fname}"
        fields[fname] = render_field(fname, ftype, fdefault, full_key)
    return config_class(**fields)
