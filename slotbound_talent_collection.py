"""Read and update the local catalog of observed Slotbound talents."""

from collections import Counter
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
from threading import Lock
import time
import unicodedata

if os.name == "nt":
    import msvcrt
else:
    import fcntl


TALENT_COLLECTION_FILE = Path(__file__).with_name("talent_collection.json")
LOCK_TIMEOUT_SECONDS = 3


class TalentCollectionError(RuntimeError):
    """The talent catalog could not be updated."""


def normalize_text(value):
    """Normalize OCR output and user-entered talent names for comparison."""
    return "".join(
        character
        for character in unicodedata.normalize("NFKC", value)
        if not character.isspace() and character not in ":：,，。.!！?？"
    )


def _file_lock(stream, *, acquire):
    if os.name == "nt":
        stream.seek(0)
        operation = msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK
        msvcrt.locking(stream.fileno(), operation, 1)
    else:
        operation = fcntl.LOCK_EX | fcntl.LOCK_NB if acquire else fcntl.LOCK_UN
        fcntl.flock(stream.fileno(), operation)


@contextmanager
def _locked_file(path):
    # Keep the lock on a separate file so replacing the JSON does not release it.
    with path.with_name(path.name + ".lock").open("a+b") as stream:
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        while True:
            try:
                _file_lock(stream, acquire=True)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TalentCollectionError(f"暂时无法锁定天赋收集文件 {path.name}，请稍后重试。") from error
                time.sleep(0.025)
        try:
            yield
        finally:
            _file_lock(stream, acquire=False)


class TalentCollection:
    """Persist names and observation counts across local assistant processes."""

    def __init__(self, path=TALENT_COLLECTION_FILE):
        self.path = Path(path).resolve()
        self.lock = Lock()
        self._names = ()
        self.names()

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"talents": {}}
        except ValueError as error:
            raise self._invalid_catalog() from error
        if not isinstance(data, dict) or not isinstance(data.get("talents"), dict):
            raise self._invalid_catalog()
        return data

    def _invalid_catalog(self):
        return TalentCollectionError(
            f"无法读取天赋收集文件 {self.path.name}。请备份并修复该文件后重试。"
        )

    def _save(self, data):
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)

    def record(self, name):
        """Persist a single observation."""
        self.record_many((name,))

    def record_many(self, names):
        """Persist a batch of observations in one read and replace."""
        observations = Counter(filter(None, map(normalize_text, names)))
        if not observations:
            return
        try:
            with self.lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with _locked_file(self.path):
                    data = self._read()
                    items = data["talents"]
                    last_seen = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    for name, added in observations.items():
                        entry = items.get(name)
                        if not isinstance(entry, dict):
                            entry = {}
                        try:
                            count = max(0, int(entry.get("count", 0)))
                        except (TypeError, ValueError, OverflowError):
                            count = 0
                        items[name] = {**entry, "count": count + added, "last_seen": last_seen}
                    self._save(data)
                    self._names = self._catalog_names(items)
        except (OSError, UnicodeError) as error:
            raise TalentCollectionError(f"无法保存天赋收集文件 {self.path.name}，请检查目录权限。") from error

    @staticmethod
    def _catalog_names(items):
        return tuple(sorted(name for name in items if name))

    def names(self):
        """Return the latest readable catalog names."""
        with self.lock:
            try:
                if not self.path.exists():
                    self._names = ()
                else:
                    with _locked_file(self.path):
                        self._names = self._catalog_names(self._read()["talents"])
            except (OSError, TalentCollectionError):
                # Keep the controls usable. An update will report the read error.
                pass
            return self._names
