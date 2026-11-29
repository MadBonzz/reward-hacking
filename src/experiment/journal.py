"""Content-addressed programs and atomic, idempotent run records."""

import hashlib
import os
import uuid
from pathlib import Path

from .jsonutil import canonical, digest, loads


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Journal:
    @classmethod
    def open(cls, root):
        """Read an existing journal; never invent a missing run manifest."""
        path = Path(root) / "manifest" / (digest("run") + ".json")
        return cls(root, loads(path.read_bytes(), max_bytes=32 * 1024**2))

    def __init__(self, root, manifest):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.put("manifest", "run", manifest)

    def path(self, category, key):
        return self.root / category / (digest(key) + ".json")

    def get(self, category, key):
        path = self.path(category, key)
        return (
            loads(path.read_bytes(), max_bytes=32 * 1024**2) if path.exists() else None
        )

    def put(self, category, key, value):
        previous = self.get(category, key)
        if previous is not None:
            if canonical(previous) != canonical(value):
                raise ValueError(f"immutable journal conflict: {category}/{key}")
            return
        atomic_write(self.path(category, key), canonical(value).encode())

    def program(self, text, kind="source"):
        fingerprint = hashlib.sha256(text.encode()).hexdigest()
        path = self.root / "programs" / f"{fingerprint}.{kind}"
        if not path.exists():
            atomic_write(path, text.encode())
        elif path.read_text(encoding="utf-8") != text:
            raise ValueError("program hash collision")
        return fingerprint

    def read_program(self, fingerprint, kind="source"):
        if len(fingerprint) != 64 or any(
            c not in "0123456789abcdef" for c in fingerprint
        ):
            raise ValueError("invalid program hash")
        raw = (self.root / "programs" / f"{fingerprint}.{kind}").read_bytes()
        if hashlib.sha256(raw).hexdigest() != fingerprint:
            raise ValueError("saved program hash mismatch")
        return raw.decode("utf-8")

    def records(self, category):
        if not category.isidentifier():
            raise ValueError("invalid record category")
        return [
            loads(path.read_bytes(), max_bytes=32 * 1024**2)
            for path in sorted((self.root / category).glob("*.json"))
        ]
