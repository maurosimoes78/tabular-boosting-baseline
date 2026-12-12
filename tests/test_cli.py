import json

from tabboost.cli import main


def test_run_writes_report_and_figures(tmp_path, capsys):
    out = tmp_path / "results"
    code = main(
        ["run", "--dataset", "synthetic", "--trials", "3", "--folds", "3", "--out", str(out)]
    )
    assert code == 0
    payload = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["name"] == "synthetic"
    models = [(r["model"], r["tuned"]) for r in payload["reports"]]
    assert models == [
        ("logreg", False),
        ("lightgbm", False),
        ("xgboost", False),
        ("lightgbm", True),
        ("xgboost", True),
    ]
    for report in payload["reports"]:
        assert 0.5 < report["test"]["roc_auc"] <= 1.0
    for name in (
        "cv_comparison",
        "test_curves",
        "lightgbm_optuna_history",
        "xgboost_shap_summary",
        "lightgbm_gain_importance",
    ):
        assert (out / f"{name}.png").stat().st_size > 0
    assert "| logreg | default |" in capsys.readouterr().out


def test_compare_only_skips_tuning(tmp_path):
    out = tmp_path / "results"
    assert (
        main(
            [
                "compare",
                "--dataset",
                "synthetic",
                "--models",
                "logreg",
                "--folds",
                "3",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    payload = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert [r["tuned"] for r in payload["reports"]] == [False]
    assert not list(out.glob("*optuna*"))
