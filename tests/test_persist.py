"""The database mirror: files survive a wiped disk, deletions propagate,
large files split across rows. SQLite stands in for TiDB."""

import sqlite3

import pytest

from skyshine import persist


class _Cursor:
    def __init__(self, cur):
        self._cur = cur

    def execute(self, sql, args=()):
        return self._cur.execute(sql.replace("%s", "?"), args)

    def fetchall(self):
        return self._cur.fetchall()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Conn:
    def __init__(self, db):
        self._db = db

    def cursor(self):
        return _Cursor(self._db.cursor())

    def commit(self):
        self._db.commit()

    def close(self):
        pass


@pytest.fixture
def db(monkeypatch):
    conn = sqlite3.connect(":memory:")
    monkeypatch.setattr(persist, "_connect", lambda: _Conn(conn))
    monkeypatch.setattr(persist, "CHUNK", 10)     # force multi-row files
    return conn


def test_round_trip_through_a_wiped_disk(tmp_path, db):
    a = tmp_path / "a"
    (a / "shows").mkdir(parents=True)
    (a / "shows" / "x.show.json").write_text('{"name": "x"}')
    (a / "users.json").write_text('{"users": []}')
    (a / "assets").mkdir()
    (a / "assets" / "logo.png").write_bytes(bytes(range(256)) * 3)
    (a / "shows" / "half.tmp").write_text("partial")     # never mirrored
    (a / "other.txt").write_text("not tracked")

    assert persist.Mirror(a).sync() == 3

    b = tmp_path / "b"          # a fresh, empty disk
    b.mkdir()
    assert persist.Mirror(b).restore() == 3
    assert (b / "shows" / "x.show.json").read_text() == '{"name": "x"}'
    assert (b / "assets" / "logo.png").read_bytes() == bytes(range(256)) * 3
    assert not (b / "shows" / "half.tmp").exists()
    assert not (b / "other.txt").exists()


def test_only_changes_are_sent_and_deletions_propagate(tmp_path, db):
    root = tmp_path / "r"
    (root / "shows").mkdir(parents=True)
    f = root / "shows" / "x.show.json"
    f.write_text("one")
    m = persist.Mirror(root)
    assert m.sync() == 1
    assert m.sync() == 0                  # nothing changed

    f.write_text("two, longer")
    assert m.sync() == 1
    f.unlink()
    assert m.sync() == 1

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert persist.Mirror(fresh).restore() == 0


def test_restore_never_writes_outside_the_root(tmp_path, db):
    m = persist.Mirror(tmp_path / "r")
    (tmp_path / "r").mkdir()
    m.restore()     # creates the table
    db.execute("INSERT INTO skyshine_files VALUES ('../escape.txt', 0, x'00', 'x', 0)")
    m.restore()
    assert not (tmp_path / "escape.txt").exists()


def test_off_without_a_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert not persist.enabled()


# -- cloud deployment wiring --------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from skyshine import server  # noqa: E402


def test_first_admin_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("SKYSHINE_ADMIN_USER", "boss")
    monkeypatch.setenv("SKYSHINE_ADMIN_PASSWORD", "a long admin password")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(server.app):
        assert server._auth().configured
    # Only while no account exists: a second start changes nothing.
    monkeypatch.setenv("SKYSHINE_ADMIN_USER", "intruder")
    with TestClient(server.app):
        assert set(server._auth().users) == {"boss"}


def test_cloud_mode_drops_local_trust(monkeypatch):
    monkeypatch.setenv("SKYSHINE_CLOUD", "1")
    with TestClient(server.app) as c:
        assert c.get("/api/design/shows").status_code == 403


def test_websocket_ticket_is_single_use(monkeypatch):
    server._auth().add_user("olive", "pass for ops 1", "operator")
    with TestClient(server.app) as c:
        assert c.get("/config.js").status_code == 200
        c.post("/api/auth/login", json={"username": "olive", "password": "pass for ops 1"})
        ticket = c.get("/api/auth/ws-ticket").json()["ticket"]
        c.cookies.clear()       # as a page on another origin would connect
        with c.websocket_connect(f"/ws?ticket={ticket}") as ws:
            assert "phase" in ws.receive_json()
        with pytest.raises(Exception):
            with c.websocket_connect(f"/ws?ticket={ticket}") as ws:
                ws.receive_json()
        assert c.get("/api/auth/ws-ticket").status_code == 401
