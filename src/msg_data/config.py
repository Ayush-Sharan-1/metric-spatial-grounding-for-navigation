"""Generic TOML -> dataclass config helpers (from the tabletop repo, unchanged in behaviour).

Unknown keys are an error. ``section.key=value`` overrides are parsed as TOML and applied on
top of the file. The navigation data config will be built on these in Phase 1.
"""

from __future__ import annotations

import dataclasses


class ConfigError(ValueError):
    pass


def _toml():
    import tomllib

    return tomllib


def _field_names(cls) -> dict:
    return {f.name: f for f in dataclasses.fields(cls)}


def _coerce(value, current, where: str):
    """Light type check against the default value's type."""
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected a boolean, got {value!r}")
        return value
    if isinstance(current, int) and not isinstance(current, bool):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if isinstance(current, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    if isinstance(current, list):
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if current and len(value) != len(current) and all(isinstance(c, (int, float)) for c in current):
            raise ConfigError(f"{where}: expected {len(current)} values, got {len(value)}")
        return list(value)
    if isinstance(current, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a table, got {value!r}")
        return dict(value)
    return value


def _build(cls, data: dict, where: str):
    names = _field_names(cls)
    obj = cls()
    for k, v in data.items():
        if k not in names:
            raise ConfigError(f"unknown key {where}.{k}" if where else f"unknown section [{k}]")
        current = getattr(obj, k)
        if dataclasses.is_dataclass(current):
            if not isinstance(v, dict):
                raise ConfigError(f"{where}.{k}: expected a table")
            setattr(obj, k, _build(type(current), v, f"{where}.{k}" if where else k))
        else:
            setattr(obj, k, _coerce(v, current, f"{where}.{k}" if where else k))
    return obj


def parse_override(text: str):
    """'section.key=value' -> (['section', 'key'], value). The value is parsed as TOML."""
    if "=" not in text:
        raise ConfigError(f"override {text!r} is not of the form section.key=value")
    key, raw = text.split("=", 1)
    tomllib = _toml()
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw.strip()
    return key.strip().split("."), value


def apply_override(data: dict, path: list, value) -> None:
    node = data
    for part in path[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ConfigError(f"override path {'.'.join(path)} crosses a non-table value")
    node[path[-1]] = value


def load_toml(path) -> dict:
    with open(path, "rb") as f:
        return _toml().load(f)
