"""Selection must finish before the test stage. Testing reuses the same checkpoint."""

import sys
from pathlib import Path

import pytest

import run
from select_model import save


@pytest.mark.parametrize("dataset", ["baby", "sports", "clothing", "microlens"])
def test_dataset_profiles_are_independent(dataset):
    profiles = run.profiles_for(dataset)
    assert profiles[:2] == ["default", "wide"]
    assert ("dim192" in profiles) == (dataset in ("baby", "clothing"))


def test_validation_schedule_for_wider_embeddings():
    from argparse import Namespace
    from select_model import training_schedule

    spec = run.read(run.ROOT / "configs/backbones.json")
    args = Namespace(epochs=None, eval_start=None, eval_every=None, patience=None)
    schedules = spec["schedules"]
    assert training_schedule(schedules, "wide", args) == schedules["default"]
    assert training_schedule(schedules, "dim192", args)["eval_start"] == 14
    args.epochs = 2
    assert training_schedule(schedules, "dim192", args)["eval_start"] == 2
    assert schedules["dim192"]["eval_start"] == 14


def test_validation_then_test(tmp_path, monkeypatch):
    calls = []
    folder = tmp_path / "999/baby"
    best = folder / "backbones/wide"
    cal = folder / "calibration"
    selection = {
        "source": {"query_visible_splits": [0]},
        "selected": {"name": "chosen"},
        "search": "joint",
    }

    def stub(script, *args):
        calls.append(script)
        if script == "select_model.py":
            save(cal / "selection.json", selection)
        elif script == "calibrate.py":
            assert args[args.index("--stage") + 1] == "test"
            assert Path(args[args.index("--checkpoint") + 1]) == best / "best.pt"
            assert Path(args[args.index("--output") + 1]) == cal
            save(
                cal / "test.json",
                {
                    "protocol": "train_only",
                    "dataset": "baby",
                    "source": selection["source"],
                    "selection_sha256": run.hashlib.sha256(
                        (cal / "selection.json").read_bytes()
                    ).hexdigest(),
                    "selected": selection["selected"],
                    "backbone_training_splits": [0],
                    "test_mask_splits": [0, 1],
                    "test_used_for_selection": False,
                    "selected_result": {"metrics": {}},
                },
            )
        else:
            raise AssertionError(script)

    monkeypatch.setattr(run, "run", stub)
    monkeypatch.setattr(run, "prepare", lambda *args: None)
    monkeypatch.setattr(run, "check_selection", lambda *args: (best, selection))
    cmd = ["run.py", "--device", "cpu", "--dataset", "baby", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", cmd + ["--validation-only"])
    run.main()
    assert calls == ["select_model.py"] and not (cal / "test.json").exists()
    monkeypatch.setattr(sys, "argv", cmd + ["--from-selection"])
    run.main()
    monkeypatch.setattr(sys, "argv", cmd + ["--from-selection", "--resume"])
    run.main()
    assert calls == ["select_model.py", "calibrate.py"]


def test_cannot_bypass_missing_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--device", "cpu", "--output", str(tmp_path), "--from-selection"],
    )
    with pytest.raises(SystemExit):
        run.main()
