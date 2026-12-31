import msgspec
import dataclasses
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)


class NS(msgspec.Struct, frozen=True):
    """Per-field namespace marker for records spanning multiple namespaces.

    Example: ``field: A[int, "help", NS("parallel")] = 1``.
    ServerArgs instead collects each namespace class's ``_NS_PATH``.
    """

    path: str


def is_record(cls) -> bool:
    """Whether ``cls`` declares fields the way a record does."""
    target = cls if isinstance(cls, type) else type(cls)
    return issubclass(target, msgspec.Struct) or dataclasses.is_dataclass(cls)


def record_fields(cls):
    """Return Struct or dataclass fields, or an empty tuple for other types."""
    if isinstance(cls, type) and issubclass(cls, msgspec.Struct):
        return msgspec.structs.fields(cls)
    if dataclasses.is_dataclass(cls):
        return dataclasses.fields(cls)
    return ()


def namespace_of(cls) -> dict:
    """Return ``{field: namespace}`` from collected metadata, class paths, or NS markers.

    Unmarked fields are omitted; non-record types yield an empty map.
    """
    if not is_record(cls):
        return {}
    out = dict(getattr(cls, "_NS_BY_FIELD", None) or {})
    # Nearest namespace declaration wins.
    for base in cls.__mro__:
        path = base.__dict__.get("_NS_PATH")
        if path is None:
            continue
        for name in getattr(base, "__annotations__", {}):
            out.setdefault(name, path)
    if len(out) == len(record_fields(cls)):
        return out
    hints = get_type_hints(cls, include_extras=True)
    for field in record_fields(cls):
        if field.name in out:
            continue
        tp = hints.get(field.name, field.type)
        if get_origin(tp) is Annotated:
            for a in get_args(tp)[1:]:
                if isinstance(a, NS):
                    out[field.name] = a.path
                    break
    return out


class Dog:

    def __init__(self, name, age):
        self.name = name
        self.age = age

print(namespace_of(Dog.__class__))