"""Tests of the benchmark suites."""

from pathlib import Path

import pytest

from tslm_eval.core.evaluation import load_suite
from tslm_eval.core.metrics import scoring

VALID_SUITE = """
name: tiny
benchmarks:
  - {name: anomaly, dataset: synth/anomaly@1.0.0, limit: 20}
  - {name: shapes, dataset: synth/shapes@1.0.0, shard_size: 5, split: validation}
"""
"""A suite file that sets some fields and leaves the others to their defaults."""


def _write(tmp_path: Path, content: str) -> str:
    """Writes a suite file and returns its path."""
    path = tmp_path / "suite.yaml"
    path.write_text(content)
    return str(path)


def test_load_suite_by_name_finds_the_suites_of_the_repository() -> None:
    """Tests that the two suites that ship with the repository can be loaded by name."""
    smoke, full = load_suite("smoke"), load_suite("full")
    assert [benchmark.name for benchmark in smoke.benchmarks] == [
        benchmark.name for benchmark in full.benchmarks
    ]
    assert all(benchmark.limit == 100 for benchmark in smoke.benchmarks)
    assert all(benchmark.limit is None for benchmark in full.benchmarks)


def test_load_suite_from_a_path_applies_the_defaults(tmp_path: Path) -> None:
    """Tests that a benchmark inherits what it does not set."""
    suite = load_suite(_write(tmp_path, VALID_SUITE))
    anomaly, shapes = suite.benchmarks
    assert (suite.name, suite.shard_size) == ("tiny", 50)
    assert (anomaly.split, anomaly.limit, anomaly.shard_size) == ("test", 20, None)
    assert (shapes.split, shapes.limit, shapes.shard_size) == ("validation", None, 5)


def test_load_suite_with_an_unknown_name_raises_and_says_where_it_looked() -> None:
    """Tests that the error of a missing suite lists the places that were searched."""
    with pytest.raises(FileNotFoundError, match="looked in"):
        load_suite("no-such-suite")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("name: broken", "list of benchmarks"),
        ("name: broken\nbenchmarks: [anomaly]", "list of benchmarks"),
        ("- name: broken", "list of benchmarks"),
        ("name: two--dashes\nbenchmarks:\n  - {name: a, dataset: d@1}", "suite's name"),
        ("name: 5\nbenchmarks:\n  - {name: a, dataset: d@1}", "suite's name"),
        ("name: broken\nshard_size: 0\nbenchmarks:\n  - {name: a, dataset: d@1}", "shard_size"),
        ("name: broken\nshard_size:\nbenchmarks:\n  - {name: a, dataset: d@1}", "shard_size"),
        ("name: broken\nbenchmarks:\n  - {dataset: d@1}", "needs a name"),
        ("name: broken\nbenchmarks:\n  - {name: 5, dataset: d@1}", "needs a name"),
        ("name: broken\nbenchmarks:\n  - {name: a}", "dataset of the benchmark 'a' must be text"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: [d@1]}", "must be text"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: synth/anomaly}", "needs a version"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, split: 3}", "split of the"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limit: 0}", "at least 1"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limit: [1]}", "limit must be"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limit: 2.5}", "limit must be"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limit: '3'}", "limit must be"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limit: true}", "limit must be"),
        ("name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, shard_size: x}", "shard_size"),
        (
            "name: broken\nbenchmarks:\n  - {name: a, dataset: d@1}\n  - {name: a, dataset: d@2}",
            "different from each other",
        ),
        ("name: [broken", "not valid YAML"),
        (
            "name: broken\nlimit: 5\nbenchmarks:\n  - {name: a, dataset: d@1}",
            "the suite has the unknown key 'limit'",
        ),
        (
            "name: broken\nbenchmarks:\n  - {name: a, dataset: d@1, limt: 10}",
            "the benchmark 'a' has the unknown key 'limt'",
        ),
    ],
)
def test_load_suite_with_an_invalid_file_raises_and_says_why(
    tmp_path: Path, content: str, message: str
) -> None:
    """Tests that a suite that could not run is refused with a reason."""
    with pytest.raises(ValueError, match=message):
        load_suite(_write(tmp_path, content))


def test_load_suite_keeps_the_content_of_the_file_and_only_adds_the_default_shard_size(
    tmp_path: Path,
) -> None:
    """Tests that checking a suite does not change what its identifier is a hash of."""
    suite = load_suite(_write(tmp_path, VALID_SUITE))
    assert suite.content == {
        "name": "tiny",
        "shard_size": 50,
        "benchmarks": [
            {"name": "anomaly", "dataset": "synth/anomaly@1.0.0", "limit": 20},
            {
                "name": "shapes",
                "dataset": "synth/shapes@1.0.0",
                "shard_size": 5,
                "split": "validation",
            },
        ],
    }


def test_identifier_changes_with_the_content_and_with_the_scorer_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that an edited suite and a changed scoring code both give a new suite."""
    path = _write(tmp_path, VALID_SUITE)
    identifier = load_suite(path).identifier
    assert identifier.startswith("tiny-")
    assert load_suite(path).identifier == identifier

    edited = load_suite(_write(tmp_path, VALID_SUITE.replace("limit: 20", "limit: 30")))
    assert edited.identifier != identifier

    monkeypatch.setattr(scoring, "SCORER_VERSION", "2")
    assert load_suite(_write(tmp_path, VALID_SUITE)).identifier != identifier
