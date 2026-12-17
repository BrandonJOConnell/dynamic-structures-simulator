import json
from dataclasses import dataclass

import numpy as np
import pytest

from dynsim import (
    AddAppendage,
    AddGroundDamper,
    AddGroundSpring,
    ScaleConnection,
    ScaleMass,
    build_system,
    load_system,
    sample_system,
    save_system,
)
from dynsim.serialise import SCHEMA_VERSION, system_from_dict, system_to_dict

ALL_FEATURES = [
    ScaleConnection(1, 0.5, 1.5),
    ScaleConnection(1, 2.0),  # same connection scaled twice
    AddGroundSpring(0, 800.0, 0.6),
    AddGroundSpring(0, 300.0),  # a second ground spring on the same floor
    AddGroundDamper(2, 0.4),
    ScaleMass(3, 1.5),
    ScaleMass(3, 0.8),
    AddAppendage(1, 1.2, 600.0, 0.5),
    AddAppendage(2, 0.7, 400.0),
]
ALL_TYPES = ["scale", "ground", "ground_damper", "mass", "appendage"]


def assert_same(a, b):
    assert b.kind == a.kind
    assert b.ndof == a.ndof
    assert b.m == a.m and b.k == a.k and b.c == a.c
    assert b.features == a.features
    assert b.connections == a.connections
    for x, y in zip(a.system, b.system):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("kind", ["tower", "chain"])
def test_round_trip_with_every_feature_type(tmp_path, kind):
    rs = build_system(kind, 5, m=[4, 5, 6, 7, 8], k=3000, c=3, features=ALL_FEATURES)
    path = save_system(rs, tmp_path / "rs.json")
    assert_same(rs, load_system(path))


def test_round_trip_of_the_unmodified_baseline(tmp_path):
    rs = build_system("tower", 4)
    assert rs.features == ()
    assert_same(rs, load_system(save_system(rs, tmp_path / "base.json")))


@pytest.mark.parametrize("kind", ["tower", "chain"])
@pytest.mark.parametrize("seed", range(5))
def test_round_trip_of_sampled_systems(tmp_path, kind, seed):
    # sampled features can hold numpy numbers, which must still be saved
    rs = sample_system(seed, kind, 5, m=10, k=4000, c=5, feature_types=ALL_TYPES)
    assert_same(rs, load_system(save_system(rs, tmp_path / "rs.json")))


def test_loaded_system_can_be_layered_and_described(tmp_path):
    rs = sample_system(3, "tower", 5, feature_types=ALL_TYPES)
    loaded = load_system(save_system(rs, tmp_path / "rs.json"))
    assert loaded.describe() == rs.describe()


def test_the_file_holds_the_baseline_and_ordered_features_but_no_matrices(tmp_path):
    rs = build_system("chain", 3, m=2, k=100, c=1, features=[ScaleMass(1, 2.0), AddGroundDamper(0, 0.3)])
    data = json.loads(save_system(rs, tmp_path / "rs.json").read_text(encoding="utf-8"))
    assert data == {
        "schema_version": SCHEMA_VERSION,
        "kind": "chain",
        "ndof": 3,
        "m": [2.0, 2.0, 2.0],
        "k": 100,
        "c": 1,
        "features": [
            {"type": "ScaleMass", "dof": 1, "factor": 2.0},
            {"type": "AddGroundDamper", "dof": 0, "c": 0.3},
        ],
    }


def test_seed_is_stored_as_metadata_only(tmp_path):
    rs = sample_system(7, "tower", 4)
    path = save_system(rs, tmp_path / "rs.json", seed=7)
    assert json.loads(path.read_text(encoding="utf-8"))["seed"] == 7
    assert "seed" not in system_to_dict(rs)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["seed"] = 999  # changing it changes nothing about the loaded system
    assert_same(rs, system_from_dict(data))


def test_save_makes_missing_folders_and_returns_the_path(tmp_path):
    rs = build_system("tower", 3)
    path = save_system(rs, tmp_path / "a" / "b" / "rs.json")
    assert path.exists() and path.name == "rs.json"


def test_newer_schema_version_is_refused_with_a_clear_message():
    data = system_to_dict(build_system("tower", 3))
    data["schema_version"] = SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="only reads up to"):
        system_from_dict(data)


@pytest.mark.parametrize("bad", [None, 0, "1", True])
def test_missing_or_invalid_schema_version_is_refused(bad):
    data = system_to_dict(build_system("tower", 3))
    if bad is None:
        del data["schema_version"]
    else:
        data["schema_version"] = bad
    with pytest.raises(ValueError, match="schema"):
        system_from_dict(data)


def test_unknown_feature_type_is_refused():
    data = system_to_dict(build_system("tower", 3, features=[ScaleMass(0, 2.0)]))
    data["features"][0]["type"] = "Teleport"
    with pytest.raises(ValueError, match="unknown feature type 'Teleport'"):
        system_from_dict(data)


def test_feature_with_wrong_fields_is_refused():
    data = system_to_dict(build_system("tower", 3, features=[ScaleMass(0, 2.0)]))
    del data["features"][0]["factor"]
    with pytest.raises(ValueError, match="bad fields"):
        system_from_dict(data)


def test_feature_without_a_type_is_refused():
    data = system_to_dict(build_system("tower", 3))
    data["features"] = [{"dof": 0, "factor": 2.0}]
    with pytest.raises(ValueError, match="'type'"):
        system_from_dict(data)


@pytest.mark.parametrize("key", ["kind", "ndof", "m", "k", "c", "features"])
def test_missing_baseline_fields_are_named(key):
    data = system_to_dict(build_system("tower", 3))
    del data[key]
    with pytest.raises(ValueError, match=key):
        system_from_dict(data)


def test_a_file_that_is_not_a_system_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_system(path)


def test_out_of_range_feature_in_a_file_gets_the_usual_error():
    data = system_to_dict(build_system("tower", 3))
    data["features"] = [{"type": "ScaleMass", "dof": 9, "factor": 2.0}]
    with pytest.raises(IndexError):
        system_from_dict(data)


def test_custom_feature_types_cannot_be_saved(tmp_path):
    @dataclass(frozen=True)
    class Custom:
        def apply(self, conns, masses):
            pass

        def describe(self):
            return "custom"

    rs = build_system("tower", 3, features=[Custom()])
    with pytest.raises(TypeError, match="Custom"):
        save_system(rs, tmp_path / "rs.json")
