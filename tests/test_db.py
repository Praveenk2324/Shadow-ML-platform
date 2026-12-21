import json

from src.serving import db


class FakeConn:
    def __init__(self) -> None:
        self.executed: list[tuple[str, dict | None]] = []

    def execute(self, statement, params=None) -> None:
        self.executed.append((str(statement), params))


class FakeEngine:
    def __init__(self) -> None:
        self.conn = FakeConn()

    def begin(self):
        conn = self.conn

        class _Ctx:
            def __enter__(self):
                return conn

            def __exit__(self, exc_type, exc, tb):
                return False

        return _Ctx()


def test_init_db_creates_expected_tables(monkeypatch) -> None:
    fake_engine = FakeEngine()
    monkeypatch.setattr(db, "engine", fake_engine)

    db.init_db()

    assert len(fake_engine.conn.executed) == 2
    assert "CREATE TABLE IF NOT EXISTS prediction_logs" in fake_engine.conn.executed[0][0]
    assert "CREATE TABLE IF NOT EXISTS drift_reports" in fake_engine.conn.executed[1][0]


def test_insert_prediction_log_serializes_features_and_params(monkeypatch) -> None:
    fake_engine = FakeEngine()
    monkeypatch.setattr(db, "engine", fake_engine)

    features = {"I1": 1.0, "C1": "abc"}
    db.insert_prediction_log(
        request_id="req-1",
        features=features,
        champion_version="1",
        champion_prob=0.25,
        champion_latency_ms=10.5,
        challenger_version="2",
        challenger_prob=0.35,
        challenger_latency_ms=20.0,
        challenger_status="ok",
    )

    assert len(fake_engine.conn.executed) == 1
    sql_text, params = fake_engine.conn.executed[0]
    assert "INSERT INTO prediction_logs" in sql_text
    assert params is not None
    assert params["request_id"] == "req-1"
    assert json.loads(params["features"]) == features
    assert params["champion_version"] == "1"
    assert params["challenger_version"] == "2"
    assert params["challenger_status"] == "ok"


def test_insert_prediction_log_allows_none_challenger_fields(monkeypatch) -> None:
    fake_engine = FakeEngine()
    monkeypatch.setattr(db, "engine", fake_engine)

    db.insert_prediction_log(
        request_id="req-2",
        features={"I1": None},
        champion_version="1",
        champion_prob=0.1,
        champion_latency_ms=5.0,
        challenger_version=None,
        challenger_prob=None,
        challenger_latency_ms=None,
        challenger_status="unavailable",
    )

    _, params = fake_engine.conn.executed[0]
    assert params is not None
    assert params["challenger_version"] is None
    assert params["challenger_prob"] is None
    assert params["challenger_latency_ms"] is None
    assert params["challenger_status"] == "unavailable"
