"""Argument precedence and validation scheduling for the backbone entry point."""

import pytest

from train import parse_args, resolve_training_options, should_validate


def options(*extra):
    return parse_args(["--dataset", "baby", "--data-root", "data", "--output", "out", *extra])


def defaults():
    return {"seed": 127, "train_batch_size": 64, "eval_batch_size": 32, "prfd_gain": 0.015}


def test_config_defaults_and_cli_overrides():
    config = defaults()
    args = options()
    resolve_training_options(args, config)
    assert (args.seed, args.batch_size, args.eval_batch_size, args.gains) == (127, 64, 32, [0.015])
    assert args.validation_only is False

    args = options(
        "--seed",
        "0",
        "--batch-size",
        "128",
        "--eval-batch-size",
        "8",
        "--gains",
        "0",
        "0.025",
        "--validation-only",
    )
    resolve_training_options(args, config)
    assert args.validation_only and args.gains == [0.0, 0.025]
    assert config == {"seed": 0, "train_batch_size": 128, "eval_batch_size": 8, "prfd_gain": 0.0}


def test_validation_start_preserves_epoch_grid_and_includes_last_epoch():
    args = options("--epochs", "31", "--eval-start", "12", "--eval-every", "10")
    resolve_training_options(args, defaults())
    assert [epoch for epoch in range(1, 32) if should_validate(epoch, args)] == [20, 30, 31]
    args = options("--epochs", "0")
    resolve_training_options(args, defaults())
    assert should_validate(0, args)


@pytest.mark.parametrize(
    "extra",
    [
        ["--epochs", "10", "--eval-start", "11"],
        ["--eval-start", "0"],
        ["--batch-size", "0"],
        ["--gains", "-0.01"],
    ],
)
def test_reject_invalid_training_options(extra):
    with pytest.raises(ValueError):
        resolve_training_options(options(*extra), defaults())
