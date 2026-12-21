from types import SimpleNamespace

import pytest
import yaml

from src.serving.model_loader import ModelRegistryManager


class DummyTorchModel:
    def __init__(self) -> None:
        self.eval_called = False

    def eval(self) -> None:
        self.eval_called = True


def _write_config(tmp_path) -> str:
    cfg_path = tmp_path / "params.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "mlflow": {
                    "tracking_uri": "sqlite:///test_mlflow.db",
                    "registered_model_name": "criteo-ctr-model",
                }
            }
        ),
        encoding="utf-8",
    )
    return str(cfg_path)


def test_bundle_raises_before_loading(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    manager = ModelRegistryManager(config_path=_write_config(tmp_path))

    with pytest.raises(RuntimeError, match="Models have not been loaded yet"):
        _ = manager.bundle


def test_load_models_loads_champion_and_challenger(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    cfg_path = _write_config(tmp_path)

    alias_calls: list[tuple[str, str]] = []
    fake_champ = object()
    fake_chall = DummyTorchModel()
    fake_prep = object()

    class FakeClient:
        def __init__(self, tracking_uri: str) -> None:
            assert tracking_uri == "http://127.0.0.1:5000"

        def get_model_version_by_alias(self, name: str, alias: str):
            alias_calls.append((name, alias))
            if alias == "champion":
                return SimpleNamespace(version=1, run_id="run-champ")
            if alias == "challenger":
                return SimpleNamespace(version=2, run_id="run-chall")
            raise KeyError(alias)

    monkeypatch.setattr("src.serving.model_loader.mlflow.set_tracking_uri", lambda uri: None)
    monkeypatch.setattr("src.serving.model_loader.MlflowClient", FakeClient)
    monkeypatch.setattr(
        "src.serving.model_loader.mlflow.xgboost.load_model",
        lambda uri: fake_champ,
    )
    monkeypatch.setattr(
        "src.serving.model_loader.mlflow.artifacts.download_artifacts",
        lambda run_id, artifact_path: str(tmp_path / "preprocessor.joblib"),
    )
    monkeypatch.setattr(
        "src.serving.model_loader.CriteoPreprocessor.load",
        lambda path: fake_prep,
    )
    monkeypatch.setattr(
        "src.serving.model_loader.mlflow.pytorch.load_model",
        lambda uri, map_location: fake_chall,
    )

    manager = ModelRegistryManager(config_path=cfg_path)
    bundle = manager.load_models()

    assert alias_calls == [
        ("criteo-ctr-model", "champion"),
        ("criteo-ctr-model", "challenger"),
    ]
    assert bundle.champion_model is fake_champ
    assert bundle.champion_version == "1"
    assert bundle.challenger_model is fake_chall
    assert bundle.challenger_version == "2"
    assert fake_chall.eval_called
    assert manager.bundle is bundle


def test_load_models_handles_missing_challenger(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg_path = _write_config(tmp_path)
    fake_champ = object()
    fake_prep = object()

    class FakeClient:
        def __init__(self, tracking_uri: str) -> None:
            pass

        def get_model_version_by_alias(self, name: str, alias: str):
            if alias == "champion":
                return SimpleNamespace(version=1, run_id="run-champ")
            raise RuntimeError("No challenger alias")

    monkeypatch.setattr("src.serving.model_loader.mlflow.set_tracking_uri", lambda uri: None)
    monkeypatch.setattr("src.serving.model_loader.MlflowClient", FakeClient)
    monkeypatch.setattr(
        "src.serving.model_loader.mlflow.xgboost.load_model",
        lambda uri: fake_champ,
    )
    monkeypatch.setattr(
        "src.serving.model_loader.mlflow.artifacts.download_artifacts",
        lambda run_id, artifact_path: str(tmp_path / "preprocessor.joblib"),
    )
    monkeypatch.setattr(
        "src.serving.model_loader.CriteoPreprocessor.load",
        lambda path: fake_prep,
    )

    manager = ModelRegistryManager(config_path=cfg_path)
    bundle = manager.load_models()

    assert bundle.champion_model is fake_champ
    assert bundle.champion_version == "1"
    assert bundle.challenger_model is None
    assert bundle.challenger_version is None
