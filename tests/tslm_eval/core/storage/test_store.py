"""Tests of the artifact store."""

from pathlib import Path

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core.storage import Store, layout
from tslm_eval.core.storage.store import STORE_ENVIRONMENT_VARIABLE


def test_store_without_a_root_uses_the_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that the environment names the store when no path is given."""
    monkeypatch.setenv(STORE_ENVIRONMENT_VARIABLE, str(tmp_path))
    assert Store().root == Store(tmp_path).root


def test_write_json_then_read_json_returns_the_object(empty_store: Store) -> None:
    """Tests the round trip of a JSON file, in folders that did not exist."""
    empty_store.write_json({"b": 1, "a": [1, 2]}, "folder", "sub", "file.json")
    assert empty_store.read_json("folder", "sub", "file.json") == {"a": [1, 2], "b": 1}


def test_write_bytes_then_read_bytes_returns_the_data(empty_store: Store) -> None:
    """Tests the round trip of a file that is not JSON."""
    empty_store.write_bytes(b"\x00 not text", "folder", "file.bin")
    assert empty_store.read_bytes("folder", "file.bin") == b"\x00 not text"


def test_write_bytes_leaves_no_temporary_file_in_the_listing(empty_store: Store) -> None:
    """Tests that a folder lists the written file and nothing else."""
    empty_store.write_bytes(b"data", "folder", "file.bin")
    empty_store.path("folder", f"{layout.TEMPORARY_PREFIX}crashed-writer").write_bytes(b"half")
    assert empty_store.names("folder") == ["file.bin"]


def test_names_leaves_out_the_files_that_a_file_manager_adds(empty_store: Store) -> None:
    """Tests that a hidden file such as `.DS_Store` is never listed as a run or a unit."""
    empty_store.write_json({}, "runs", "a-run", "plan.json")
    empty_store.path("runs", ".DS_Store").write_bytes(b"added by the Finder")
    assert empty_store.names("runs") == ["a-run"]


def test_names_with_a_missing_folder_returns_an_empty_list(empty_store: Store) -> None:
    """Tests that a folder that was never written to simply has no entries."""
    assert empty_store.names("nowhere") == []


def test_read_jsonl_with_a_range_returns_only_those_rows(empty_store: Store) -> None:
    """Tests that a range of rows is read without the rows around it."""
    empty_store.write_jsonl([{"row": index} for index in range(10)], "rows.jsonl")
    assert empty_store.read_jsonl("rows.jsonl", start=3, stop=5) == [{"row": 3}, {"row": 4}]
    assert len(empty_store.read_jsonl("rows.jsonl")) == 10


def test_append_jsonl_adds_one_line_per_call(empty_store: Store) -> None:
    """Tests that a log grows by one row per call."""
    empty_store.append_jsonl({"n": 1}, "log.jsonl")
    empty_store.append_jsonl({"n": 2}, "log.jsonl")
    assert empty_store.read_jsonl("log.jsonl") == [{"n": 1}, {"n": 2}]


def test_create_exclusive_when_the_file_exists_fails_and_keeps_it(empty_store: Store) -> None:
    """Tests that only the first caller creates a file."""
    assert empty_store.create_exclusive({"owner": "first"}, "claims", "claim.json")
    assert not empty_store.create_exclusive({"owner": "second"}, "claims", "claim.json")
    assert empty_store.read_json("claims", "claim.json") == {"owner": "first"}


def test_age_follows_touch_and_expire(empty_store: Store) -> None:
    """Tests that a file looks old after it expired and fresh after it was touched."""
    empty_store.write_json({}, "file.json")
    _utils.age_file(empty_store, 120, "file.json")
    age = empty_store.age("file.json")
    assert age is not None and age > 100

    empty_store.touch("file.json")
    age = empty_store.age("file.json")
    assert age is not None and age < 5

    empty_store.expire("file.json")
    age = empty_store.age("file.json")
    assert age is not None and age > 1e9


def test_operations_on_a_missing_file_do_not_raise(empty_store: Store) -> None:
    """Tests that a missing file has no age and can be touched, expired and removed."""
    assert empty_store.age("missing.json") is None
    empty_store.touch("missing.json")
    empty_store.expire("missing.json")
    empty_store.remove("missing.json")


def test_remove_folder_deletes_everything_in_it_and_ignores_a_missing_folder(
    empty_store: Store,
) -> None:
    """Tests that a folder goes with its content, and that deleting it twice is not an error."""
    empty_store.write_json({}, "folder", "sub", "file.json")
    empty_store.write_json({}, "other", "file.json")

    empty_store.remove_folder("folder")
    empty_store.remove_folder("folder")
    assert empty_store.names() == ["other"]


def test_claim_name_and_claim_attempt_are_inverse() -> None:
    """Tests that the number of an attempt can be read back from the name of its claim."""
    assert layout.claim_name(2) == "claim-002.json"
    assert layout.claim_attempt(layout.claim_name(7)) == 7
