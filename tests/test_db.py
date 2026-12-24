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


def test_update_actual_labels_skips_empty_and_returns_rowcount(monkeypatch) -> None:
    fake_engine = FakeEngine()
    monkeypatch.setattr(db, "engine", fake_engine)

    assert db.update_actual_labels([]) == 0
    assert fake_engine.conn.executed == []

    class Result:
        rowcount = 3

    fake_engine.conn.execute = lambda stmt, params=None: (
        fake_engine.conn.executed.append((str(stmt), params)) or Result()
    )
    records = [{"request_id": f"r{i}", "actual_label": i % 2} for i in range(3)]
    assert db.update_actual_labels(records) == 3
    assert "UPDATE prediction_logs" in fake_engine.conn.executed[0][0]


def test_insert_and_fetch_drift_report_and_predictions(monkeypatch) -> None:
    class RichConn:
        def __init__(self) -> None:
            self.executed: list[tuple[str, dict | None]] = []

        def execute(self, statement, params=None):
            sql = str(statement)
            self.executed.append((sql, params))

            class _Res:
                def scalar_one(self):
                    return 42

                def mappings(self):
                    class _Map:
                        def all(self):
                            return [{"request_id": "r1", "actual_label": 1}]

                        def first(self):
                            return {"id": 42, "drift_detected": True} if "drift_reports" in sql else None

                    return _Map()

            return _Res()

    class RichEngine:
        def __init__(self) -> None:
            self.conn = RichConn()

        def _ctx(self):
            conn = self.conn

            class _Ctx:
                def __enter__(self):
                    return conn

                def __exit__(self, exc_type, exc, tb):
                    return False

            return _Ctx()

        begin = _ctx
        connect = _ctx

    fake_engine = RichEngine()
    monkeypatch.setattr(db, "engine", fake_engine)

    report_id = db.insert_drift_report(
        window_size=500,
        max_psi=0.45,
        drifted_features=4,
        disagreement_rate=0.22,
        drift_detected=True,
        report_payload={"max_psi": 0.45},
    )
    assert report_id == 42
    sql_text, params = fake_engine.conn.executed[0]
    assert "INSERT INTO drift_reports" in sql_text
    assert json.loads(params["report_payload"]) == {"max_psi": 0.45}

    latest = db.fetch_latest_drift_report()
    assert latest == {"id": 42, "drift_detected": True}

    recent = db.fetch_recent_predictions(limit=10)
    assert len(recent) == 1
    assert recent[0]["request_id"] == "r1"

    labeled = db.fetch_labeled_predictions(limit=10)
    assert len(labeled) == 1
    assert "WHERE actual_label IS NOT NULL" in fake_engine.conn.executed[-1][0]
