"""The artifact store: one directory tree that every process shares."""

import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

from tslm_eval.core.storage import layout

STORE_ENVIRONMENT_VARIABLE = "TSLM_EVAL_STORE"
"""The environment variable that names the store when no path is given."""

DEFAULT_STORE = "store"
"""The store that is used when neither a path nor the environment names one."""


class Store:
    """A directory tree that the trainer, the watcher and the workers share.

    On a real cluster the store is a bucket or a shared volume. Here it is a
    folder that is mounted into every pod. Every shared file is read and
    written through this class, the weights of a checkpoint included, so
    replacing the folder by an object store means rewriting this class.

    Two properties carry the rest of the design:

    - The `write_*` methods replace a file in one step, so a reader never sees
      half a file.
    - :meth:`create_exclusive` succeeds for exactly one caller. This is how a
      worker claims a unit of work without asking a coordinator.
    """

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        """Initializes the store.

        Args:
            root: The folder of the store. Defaults to the value of the
                environment variable `TSLM_EVAL_STORE`, and to `./store` if
                that is not set.
        """
        self.root = Path(
            root or os.environ.get(STORE_ENVIRONMENT_VARIABLE, DEFAULT_STORE)
        ).resolve()

    def path(self, *parts: str) -> Path:
        """Builds the full path of a file or folder in the store.

        Args:
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The full path.
        """
        return self.root.joinpath(*parts)

    def exists(self, *parts: str) -> bool:
        """Checks whether a file or folder exists.

        Args:
            parts: The names of the folders and of the file, from the root down.

        Returns:
            Whether it exists.
        """
        return self.path(*parts).exists()

    def names(self, *parts: str) -> list[str]:
        """Lists the entries of a folder.

        Args:
            parts: The names of the folders, from the root down.

        Returns:
            The sorted names in the folder, without hidden entries: files
            that are still being written, and files that a file manager
            leaves behind. An empty list if the folder is missing.
        """
        try:
            entries = os.listdir(self.path(*parts))
        except FileNotFoundError:
            return []
        return sorted(name for name in entries if not name.startswith(layout.HIDDEN_PREFIX))

    def write_bytes(self, data: bytes, *parts: str) -> Path:
        """Writes a file in one step.

        The data goes to a temporary file first, which is then renamed. A
        rename is atomic on POSIX file systems, so a reader sees either the
        old file or the new one. A writer that crashes leaves at most a
        temporary file behind, which :meth:`names` ignores.

        Args:
            data: The content of the file.
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The path of the written file.
        """
        target = self.path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(
            f"{layout.TEMPORARY_PREFIX}{secrets.token_hex(4)}-{target.name}"
        )
        temporary.write_bytes(data)
        os.replace(temporary, target)
        return target

    def write_json(self, obj: Any, *parts: str) -> Path:
        """Writes an object as a JSON file in one step.

        Args:
            obj: The JSON-serialisable object to write.
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The path of the written file.
        """
        return self.write_bytes(json.dumps(obj, indent=2, sort_keys=True).encode(), *parts)

    def write_jsonl(self, rows: Iterable[Any], *parts: str) -> Path:
        """Writes objects as a JSON-lines file in one step.

        Args:
            rows: The JSON-serialisable objects, one per line.
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The path of the written file.
        """
        body = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        return self.write_bytes(body.encode(), *parts)

    def append_jsonl(self, row: Any, *parts: str) -> None:
        """Adds one line to a JSON-lines log.

        Args:
            row: The JSON-serialisable object to append.
            parts: The names of the folders and of the file, from the root down.
        """
        target = self.path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a") as file:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")

    def read_bytes(self, *parts: str) -> bytes:
        """Reads a file as it is.

        Args:
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The content of the file.
        """
        return self.path(*parts).read_bytes()

    def read_json(self, *parts: str) -> Any:
        """Reads a JSON file.

        Args:
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The content of the file.
        """
        return json.loads(self.path(*parts).read_text())

    def read_jsonl(self, *parts: str, start: int = 0, stop: int | None = None) -> list[Any]:
        """Reads a range of rows of a JSON-lines file.

        Args:
            parts: The names of the folders and of the file, from the root down.
            start: The index of the first row to read.
            stop: The index after the last row to read. Defaults to the end of the file.

        Returns:
            The rows from `start` up to, but not including, `stop`.
        """
        rows = []
        with open(self.path(*parts)) as file:
            for index, line in enumerate(file):
                if stop is not None and index >= stop:
                    break
                if index >= start:
                    rows.append(json.loads(line))
        return rows

    def create_exclusive(self, obj: Any, *parts: str) -> bool:
        """Creates a JSON file only if it does not exist yet.

        Of all the callers that try to create the same file, exactly one
        succeeds. On an object store the same guarantee comes from a
        conditional write ("put if absent"), which S3, GCS and Azure Blob
        Storage all offer.

        Args:
            obj: The JSON-serialisable object to write.
            parts: The names of the folders and of the file, from the root down.

        Returns:
            Whether this caller created the file.
        """
        target = self.path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            return False
        with os.fdopen(descriptor, "w") as file:
            json.dump(obj, file)
        return True

    def touch(self, *parts: str) -> None:
        """Marks a file as just written, which is how a worker says it is alive.

        Args:
            parts: The names of the folders and of the file, from the root down.
        """
        try:
            os.utime(self.path(*parts))
        except FileNotFoundError:
            pass

    def expire(self, *parts: str) -> None:
        """Makes a file look very old, so that any lease on it has run out.

        Args:
            parts: The names of the folders and of the file, from the root down.
        """
        try:
            os.utime(self.path(*parts), (0, 0))
        except FileNotFoundError:
            pass

    def age(self, *parts: str) -> float | None:
        """Measures how long ago a file was last written.

        Args:
            parts: The names of the folders and of the file, from the root down.

        Returns:
            The seconds since the last write, or `None` if the file is missing.
        """
        try:
            return time.time() - self.path(*parts).stat().st_mtime
        except FileNotFoundError:
            return None

    def remove(self, *parts: str) -> None:
        """Deletes a file. A missing file is not an error.

        Args:
            parts: The names of the folders and of the file, from the root down.
        """
        try:
            self.path(*parts).unlink()
        except FileNotFoundError:
            pass

    def remove_folder(self, *parts: str) -> None:
        """Deletes a folder and everything in it. A missing folder is not an error.

        Args:
            parts: The names of the folders, from the root down.
        """
        try:
            shutil.rmtree(self.path(*parts))
        except FileNotFoundError:
            pass
