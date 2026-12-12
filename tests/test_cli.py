"""meta-trainer console script."""

import os
import subprocess
import sys
from pathlib import Path

from self_healing_trainer.cli import main


def _script_env():
    """PATH that includes the installed console script, including user installs."""
    extra = [
        str(Path(sys.executable).resolve().parent),
        str(Path.home() / ".local" / "bin"),
    ]
    return {**os.environ, "PATH": os.pathsep.join(extra + [os.environ.get("PATH", "")])}


def test_help_lists_commands(capsys):
    sys.argv = ["meta-trainer"]
    main()
    captured = capsys.readouterr()
    assert "train" in captured.out
    assert "simulate" in captured.out


def test_installed_script_help():
    result = subprocess.run(
        ["meta-trainer", "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=_script_env(),
    )
    assert result.returncode == 0
    assert "train" in result.stdout
    assert "dashboard" in result.stdout


def test_train_writes_a_model_and_simulate_uses_it(tmp_path, capsys, monkeypatch):
    model = tmp_path / "meta_trainer_model.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["meta-trainer", "train", "--output", str(model), "--variations", "1", "--seed", "1"],
    )
    main()
    assert model.exists()
    assert "self_healing_trainer import MetaTrainer" in capsys.readouterr().out

    monkeypatch.setattr(
        sys,
        "argv",
        ["meta-trainer", "simulate", "--scenario", "plateau", "--model", str(model), "--seed", "2"],
    )
    main()
    simulated = capsys.readouterr().out
    assert "SIMULATING: plateau" in simulated

    monkeypatch.setattr(
        sys,
        "argv",
        ["meta-trainer", "test", "--model", str(model)],
    )
    main()
    tested = capsys.readouterr().out
    assert "overfitting" in tested
    assert "->" in tested


def test_dashboard_command_is_wired(monkeypatch):
    called = {}

    def fake_dashboard(model, port):
        called["model"] = model
        called["port"] = port

    monkeypatch.setattr("self_healing_trainer.dashboard.run_dashboard", fake_dashboard)
    monkeypatch.setattr(sys, "argv", ["meta-trainer", "dashboard", "--port", "9001"])
    main()
    assert called == {"model": None, "port": 9001}


def test_dashboard_reports_missing_rich(monkeypatch):
    def missing(*_args, **_kwargs):
        raise ImportError("rich is required")

    monkeypatch.setattr("self_healing_trainer.dashboard.run_dashboard", missing)
    monkeypatch.setattr(sys, "argv", ["meta-trainer", "dashboard"])
    try:
        main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("dashboard should exit when rich cannot be imported")
