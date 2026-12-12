import matplotlib.pyplot as plt
import optuna

from tabboost import plots


def test_optuna_figures_do_not_leak_their_style(tmp_path):
    study = optuna.create_study()
    study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=3)
    paths = plots.plot_optuna(study, tmp_path, "toy")
    assert [p.name for p in paths] == ["toy_optuna_history.png", "toy_optuna_param_importance.png"]
    assert plt.rcParams["axes.facecolor"] == plots.SURFACE
