from __future__ import annotations

import dataclasses
import enum
import time
import typing
import uuid

SCHEMA_VERSION = 1


def new_id(prefix: str) -> str:
    """Sortable-enough unique id with a readable prefix, e.g. ``ses_1f3a...``."""
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def now() -> float:
    """Wall-clock time in seconds (UTC epoch). All timestamps in the contracts use this."""
    return time.time()


def to_dict(obj: typing.Any) -> typing.Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def from_dict(cls: type, data: typing.Any) -> typing.Any:
    """Inverse of ``to_dict`` for the contract dataclasses. Unknown keys are ignored so that
    older readers can read newer records."""
    if data is None:
        return None
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        kwargs[f.name] = _coerce(hints[f.name], data[f.name])
    return cls(**kwargs)


def _coerce(tp: typing.Any, value: typing.Any) -> typing.Any:
    if value is None:
        return None
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Union or (origin is not None and str(origin) == "<class 'types.UnionType'>"):
        non_none = [a for a in args if a is not type(None)]
        return _coerce(non_none[0], value) if len(non_none) == 1 else value
    if origin in (list, tuple):
        return [_coerce(args[0], v) for v in value] if args else list(value)
    if origin is dict:
        return {k: _coerce(args[1], v) for k, v in value.items()} if args else dict(value)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return tp(value)
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return from_dict(tp, value)
    return value
