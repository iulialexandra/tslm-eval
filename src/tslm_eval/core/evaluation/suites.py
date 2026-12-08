"""Benchmark suites: which benchmarks to run and how much of each."""

import dataclasses
import os
import re
from pathlib import Path
from typing import Any

import yaml

from tslm_eval.core.data.datasets import stored
from tslm_eval.core.metrics import scoring
from tslm_eval.core.utils import paths
from tslm_eval.core.utils.hashing import digest

SUITES_ENVIRONMENT_VARIABLE = "TSLM_EVAL_SUITES"
"""The environment variable that names the folder to look for suites in."""

DEFAULT_SUITES_DIR = "suites"
"""The folder to look for suites in, relative to the working directory."""

DEFAULT_SHARD_SIZE = 50
"""The number of samples of a unit unless the suite says otherwise."""

SUITE_NAME_PATTERN = r"[A-Za-z0-9_.]+(-[A-Za-z0-9_.]+)*"
"""What the name of a suite may look like, so that run identifiers stay parseable."""

BENCHMARK_NAME_PATTERN = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
"""What the name of a benchmark may look like, because it names the file of its records."""

SUITE_ID_LENGTH = 8
"""The number of hexadecimal characters of the hash in a suite identifier."""

SUITE_KEYS = ("name", "shard_size", "benchmarks")
"""The keys a suite file can have."""

BENCHMARK_KEYS = ("name", "dataset", "split", "limit", "shard_size")
"""The keys a benchmark of a suite file can have."""


@dataclasses.dataclass(frozen=True)
class Benchmark:
    """One benchmark of a suite: a dataset version and how much of it to use."""

    name: str
    """The name of the benchmark, which is unique within its suite."""

    dataset: str
    """The reference of the dataset version, written as `org/name@version`."""

    split: str = stored.DEFAULT_SPLIT
    """The split of the dataset to evaluate on."""

    limit: int | None = None
    """The number of samples to use, counted from the first. Defaults to all."""

    shard_size: int | None = None
    """The number of samples of a unit. Defaults to the shard size of the suite."""


@dataclasses.dataclass(frozen=True)
class Suite:
    """A named list of benchmarks."""

    name: str
    """The name of the suite."""

    shard_size: int
    """The number of samples of a unit, for the benchmarks that do not set their own."""

    benchmarks: tuple[Benchmark, ...]
    """The benchmarks of the suite."""

    content: dict[str, Any]
    """The checked content of the suite file, which the identifier is a hash of."""

    @property
    def identifier(self) -> str:
        """The name plus a hash of the content and of the version of the scoring code.

        An edited suite is a different suite, and so is the same suite scored
        by changed code. Runs, and with them `best`, never mix the two. The
        units of a run do not depend on the scoring code, so a run of the same
        suite under changed scoring reuses every stored prediction.
        """
        fingerprint = digest(
            {"suite": self.content, "scorer": scoring.SCORER_VERSION}, SUITE_ID_LENGTH
        )
        return f"{self.name}-{fingerprint}"


def load_suite(name_or_path: str) -> Suite:
    """Reads and checks a suite file.

    Args:
        name_or_path: The path of a suite file, or the name of a suite such as
            `smoke`, which is looked for in the suites folders.

    Returns:
        The suite.

    Raises:
        FileNotFoundError: If no suite file is found.
        ValueError: If the suite file could not run.
    """
    folders = [
        Path(os.environ.get(SUITES_ENVIRONMENT_VARIABLE, DEFAULT_SUITES_DIR)),
        paths.SUITES_DIR,
    ]
    candidates = [Path(name_or_path)] + [folder / f"{name_or_path}.yaml" for folder in folders]
    for path in candidates:
        if path.is_file():
            return _parse(_read_yaml(path), path)

    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"no suite {name_or_path!r} (looked in {searched})")


def _read_yaml(path: Path) -> Any:
    """Reads a YAML file, reporting a syntax error as an invalid suite."""
    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: not valid YAML: {error}") from error


def _parse(content: Any, path: Path) -> Suite:
    """Refuses a suite that could not run, and says what is wrong with it."""
    if not isinstance(content, dict) or not _is_list_of_mappings(content.get("benchmarks")):
        raise ValueError(f"{path}: a suite needs a name and a list of benchmarks")
    _refuse_unknown_keys(content, SUITE_KEYS, "the suite", path)
    name = content.get("name")
    if not isinstance(name, str) or not re.fullmatch(SUITE_NAME_PATTERN, name):
        raise ValueError(
            f"{path}: the suite's name must be text that holds only letters, digits, '_', '.' "
            f"and single '-', not {name!r}"
        )

    content.setdefault("shard_size", DEFAULT_SHARD_SIZE)
    shard_size = _whole_number(content["shard_size"], "shard_size", path)
    benchmarks = tuple(_parse_benchmark(entry, path) for entry in content["benchmarks"])
    if len({benchmark.name for benchmark in benchmarks}) != len(benchmarks):
        raise ValueError(f"{path}: benchmark names must be different from each other")

    return Suite(name=name, shard_size=shard_size, benchmarks=benchmarks, content=content)


def _parse_benchmark(entry: dict[str, Any], path: Path) -> Benchmark:
    """Checks one benchmark entry of a suite file."""
    name = entry.get("name")
    if not isinstance(name, str) or not re.fullmatch(BENCHMARK_NAME_PATTERN, name):
        raise ValueError(
            f"{path}: every benchmark needs a name, written as text that holds only letters, "
            f"digits, '_', '.' and '-', not {name!r}"
        )

    _refuse_unknown_keys(entry, BENCHMARK_KEYS, f"the benchmark '{name}'", path)
    dataset = _text(entry.get("dataset"), f"the dataset of the benchmark '{name}'", path)
    stored.parse_reference(dataset)
    split = entry.get("split", stored.DEFAULT_SPLIT)
    return Benchmark(
        name=name,
        dataset=dataset,
        split=_text(split, f"the split of the benchmark '{name}'", path),
        limit=_optional_whole_number(entry, "limit", path),
        shard_size=_optional_whole_number(entry, "shard_size", path),
    )


def _refuse_unknown_keys(
    entry: dict[Any, Any], allowed: tuple[str, ...], what: str, path: Path
) -> None:
    """Refuses a key that means nothing, which is most often a known key with a typing error.

    A misspelt `limit` would otherwise be ignored without a word, and the
    benchmark would run on all of its samples.
    """
    unknown = [key for key in entry if key not in allowed]
    if unknown:
        raise ValueError(
            f"{path}: {what} has the unknown key {unknown[0]!r}; it can have: {', '.join(allowed)}"
        )


def _text(value: Any, what: str, path: Path) -> str:
    """Checks that a value of a suite file is text that is not empty."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: {what} must be text, not {value!r}")
    return value


def _whole_number(value: Any, what: str, path: Path) -> int:
    """Checks that a value of a suite file is a whole number of at least 1.

    `true` is refused as well, although Python counts it as the number 1.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path}: {what} must be a whole number of at least 1, not {value!r}")
    return value


def _optional_whole_number(entry: dict[str, Any], key: str, path: Path) -> int | None:
    """Reads a field of a benchmark entry that may be left out."""
    if entry.get(key) is None:
        return None
    return _whole_number(entry[key], key, path)


def _is_list_of_mappings(value: Any) -> bool:
    """Checks that a value is a non-empty list of mappings."""
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)
