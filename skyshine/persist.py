"""Keep the data directory in a MySQL-compatible database (TiDB) between runs.

Sky Shine stores everything as files: shows, users, fleet, flight logs, the
audit trail, uploaded artwork and audio, and the signing keys. That is right
on a ground station laptop and wrong on a cloud host whose disk is wiped on
every restart (Render's free plan).

Rather than rewrite every reader and writer, this module mirrors the files:

* ``restore()`` at startup writes every stored file back onto disk, before
  anything reads it;
* ``sync()`` uploads whatever changed since the last call and deletes rows for
  files that are gone. The server calls it after every state-changing request
  and from a background sweep, and once more on shutdown.

It is off unless ``DATABASE_URL`` is set, so a local install is unchanged.
Large files are split across rows, because TiDB limits a single row to 6 MB.

One server instance per database: two instances mirroring the same rows
would overwrite each other's files.
"""

from __future__ import annotations

import hashlib
import os
import ssl
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

CHUNK = 4 * 1024 * 1024
TABLE = "skyshine_files"

# What is mirrored, relative to the data root. Directories are walked.
TRACKED = ("shows", "logs", "assets", "users.json", "fleet.json",
           "mission.key", "link.key", "claude.key")
SKIP_SUFFIXES = (".tmp", ".part")


def enabled() -> bool:
    return bool(os.environ.get("DATABASE_URL"))


def _connect():
    import pymysql

    url = urlparse(os.environ["DATABASE_URL"])
    query = parse_qs(url.query)
    kwargs = dict(
        host=url.hostname,
        port=url.port or 4000,
        user=unquote(url.username or ""),
        password=unquote(url.password or ""),
        database=(url.path or "/").lstrip("/") or "skyshine",
        autocommit=False,
        connect_timeout=15,
        read_timeout=60,
        write_timeout=60,
    )
    # TiDB Cloud requires TLS. Verify against the system CA bundle unless
    # the URL explicitly opts out (ssl=false, for a local MySQL).
    if query.get("ssl", ["true"])[0].lower() not in ("false", "0", "disabled"):
        kwargs["ssl"] = ssl.create_default_context()
    return pymysql.connect(**kwargs)


class Mirror:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._known: dict[str, tuple[float, int, str]] = {}  # path -> (mtime, size, sha)
        self._lock = threading.Lock()

    # -- helpers -------------------------------------------------------------

    def _files(self) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for name in TRACKED:
            p = self.root / name
            if p.is_file():
                out[name] = p
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and not f.name.endswith(SKIP_SUFFIXES):
                        out[f.relative_to(self.root).as_posix()] = f
        return out

    def _ensure_table(self, cur) -> None:
        cur.execute(
            f"CREATE TABLE IF NOT EXISTS {TABLE} ("
            " path VARCHAR(512) NOT NULL,"
            " chunk INT NOT NULL,"
            " data LONGBLOB NOT NULL,"
            " sha CHAR(64) NOT NULL,"
            " updated DOUBLE NOT NULL,"
            " PRIMARY KEY (path, chunk))"
        )

    # -- public --------------------------------------------------------------

    def restore(self) -> int:
        """Write every stored file onto disk. Returns how many."""
        with self._lock:
            conn = _connect()
            try:
                with conn.cursor() as cur:
                    self._ensure_table(cur)
                    conn.commit()
                    cur.execute(f"SELECT path, chunk, data, sha FROM {TABLE} "
                                "ORDER BY path, chunk")
                    files: dict[str, tuple[list[bytes], str]] = {}
                    for path, _chunk, data, sha in cur.fetchall():
                        parts, _ = files.setdefault(path, ([], sha))
                        parts.append(bytes(data))
            finally:
                conn.close()
            for rel, (parts, sha) in files.items():
                target = (self.root / rel).resolve()
                if self.root.resolve() not in target.parents:
                    continue    # never write outside the data root
                target.parent.mkdir(parents=True, exist_ok=True)
                body = b"".join(parts)
                target.write_bytes(body)
                st = target.stat()
                self._known[rel] = (st.st_mtime, st.st_size, sha)
            return len(files)

    def sync(self) -> int:
        """Upload changed files and drop deleted ones. Returns rows touched."""
        with self._lock:
            current = self._files()
            changed: list[tuple[str, bytes, str, os.stat_result]] = []
            for rel, p in current.items():
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                known = self._known.get(rel)
                if known and known[0] == st.st_mtime and known[1] == st.st_size:
                    continue
                body = p.read_bytes()
                sha = hashlib.sha256(body).hexdigest()
                if known and known[2] == sha:
                    self._known[rel] = (st.st_mtime, st.st_size, sha)
                    continue
                changed.append((rel, body, sha, st))
            removed = [rel for rel in self._known if rel not in current]
            if not changed and not removed:
                return 0

            conn = _connect()
            try:
                with conn.cursor() as cur:
                    self._ensure_table(cur)
                    now = time.time()
                    for rel, body, sha, _st in changed:
                        cur.execute(f"DELETE FROM {TABLE} WHERE path=%s", (rel,))
                        for i in range(0, max(len(body), 1), CHUNK):
                            cur.execute(
                                f"INSERT INTO {TABLE} (path, chunk, data, sha, updated)"
                                " VALUES (%s, %s, %s, %s, %s)",
                                (rel, i // CHUNK, body[i:i + CHUNK], sha, now))
                    for rel in removed:
                        cur.execute(f"DELETE FROM {TABLE} WHERE path=%s", (rel,))
                conn.commit()
            finally:
                conn.close()
            for rel, _body, sha, st in changed:
                # The stat taken before reading: a write that landed while
                # uploading shows up as a change on the next sync.
                self._known[rel] = (st.st_mtime, st.st_size, sha)
            for rel in removed:
                self._known.pop(rel, None)
            return len(changed) + len(removed)
