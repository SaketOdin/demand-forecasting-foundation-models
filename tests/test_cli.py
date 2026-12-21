import json

from dff.cli import main


def test_generate_train_forecast_roundtrip(tmp_path, capsys):
    wd = str(tmp_path)
    assert main(["--work-dir", wd, "generate", "--stores", "1", "--skus", "2", "--days", "300"]) == 0
    capsys.readouterr()
    assert main(["--work-dir", wd, "train", "--horizon", "14"]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["version"] == "v0001" and meta["dataset"] == "synthetic" and meta["n_train_rows"] > 0


def test_gate_passes(capsys):
    assert main(["gate"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] and out["mase"]["lightgbm"] < out["mase"]["seasonal_naive"]
