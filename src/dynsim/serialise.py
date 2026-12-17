"""
Save and load a system's ground-truth record as JSON.

A `RandomisedSystem` is its baseline (`kind`, `ndof`, `m`, `k`, `c`) plus the ordered list of
features that were applied. That is all that is stored. The matrices are not saved: `load_system`
rebuilds them with `build_system`, so a loaded system equals the original exactly, whatever
numpy version or sampler version is installed.

>>> from dynsim import sample_system, save_system, load_system
>>> rs = sample_system(42, "tower", 6)
>>> save_system(rs, "tower_42.json", seed=42)
>>> same = load_system("tower_42.json")

The file has a top-level `schema_version`. It changes only if the layout of existing data
changes, not when a new feature type is added. `seed` is optional provenance metadata and is
never used to rebuild anything.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from .randomise import (
    AddAppendage,
    AddGroundDamper,
    AddGroundSpring,
    RandomisedSystem,
    ScaleConnection,
    ScaleMass,
    build_system,
)

SCHEMA_VERSION = 1

_FEATURE_TYPES = {
    cls.__name__: cls
    for cls in (ScaleConnection, AddGroundSpring, AddGroundDamper, ScaleMass, AddAppendage)
}


def _plain(x: Any) -> Any:
    """A numpy scalar as the equivalent Python number (json cannot write numpy integers)."""
    return x.item() if hasattr(x, "item") else x


def _feature_to_dict(f) -> dict[str, Any]:
    name = type(f).__name__
    if _FEATURE_TYPES.get(name) is not type(f):
        raise TypeError(f"cannot save a feature of type {name}: only the built-in types are supported")
    return {"type": name, **{fld.name: _plain(getattr(f, fld.name)) for fld in fields(f)}}


def _feature_from_dict(d: Any):
    if not isinstance(d, dict) or "type" not in d:
        raise ValueError(f"each feature must be an object with a 'type', got {d!r}")
    name = d["type"]
    cls = _FEATURE_TYPES.get(name)
    if cls is None:
        raise ValueError(f"unknown feature type {name!r} (known: {', '.join(_FEATURE_TYPES)})")
    args = {key: value for key, value in d.items() if key != "type"}
    try:
        return cls(**args)
    except TypeError as e:
        raise ValueError(f"bad fields for feature {name!r}: {e}") from e


def system_to_dict(rs: RandomisedSystem, seed: int | None = None) -> dict[str, Any]:
    """The JSON-ready record of `rs`: baseline, ordered features, and optional `seed`."""
    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": rs.kind,
        "ndof": int(rs.ndof),
        "m": [_plain(x) for x in rs.m],
        "k": _plain(rs.k),
        "c": _plain(rs.c),
        "features": [_feature_to_dict(f) for f in rs.features],
    }
    if seed is not None:
        out["seed"] = int(seed)
    return out


def system_from_dict(d: dict[str, Any]) -> RandomisedSystem:
    """Rebuild a system from the record made by `system_to_dict`."""
    if not isinstance(d, dict):
        raise ValueError("a saved system must be a JSON object")
    version = d.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("missing or invalid 'schema_version': not a dynsim system file")
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"this file is schema version {version}, but this dynsim only reads up to "
            f"version {SCHEMA_VERSION}; upgrade dynsim to load it"
        )
    if version < 1:
        raise ValueError(f"unsupported schema version {version}")
    missing = [key for key in ("kind", "ndof", "m", "k", "c", "features") if key not in d]
    if missing:
        raise ValueError(f"saved system is missing: {', '.join(missing)}")
    features = [_feature_from_dict(f) for f in d["features"]]
    return build_system(d["kind"], d["ndof"], d["m"], d["k"], d["c"], features=features)


def save_system(rs: RandomisedSystem, path: str | Path, seed: int | None = None) -> Path:
    """
    Write the ground-truth record of `rs` to `path` as JSON and return the path.

    Only the baseline and the ordered features are stored. `seed` is optional provenance
    metadata (where the sample came from), not used when loading.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(system_to_dict(rs, seed), indent=2) + "\n", encoding="utf-8")
    return path


def load_system(path: str | Path) -> RandomisedSystem:
    """Read a file written by `save_system` and rebuild the system with `build_system`."""
    return system_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
