"""Tests of the command line."""

import inspect
from pathlib import Path

import pytest

from tests.tslm_eval import _cli
from tslm_eval.cli.cli import PROCESS_COMMANDS, parse_arguments
from tslm_eval.core.backends import LocalBackend
from tslm_eval.core.data.dataloaders import DataLoader
from tslm_eval.core.utils import paths
from tslm_eval.interface import Interface
from tslm_eval.timeseries import SYNTHETIC_DATASETS, Baseline, ToyTrainer, ToyTSLM

CONFIGS = paths.REPOSITORY_ROOT / "configs"
"""The folder with the configuration files that ship with the repository."""

DATA_CONFIG = str(CONFIGS / "data" / "synthetic.yaml")
"""The configuration file of the benchmark datasets."""

BASELINE_CONFIG = str(CONFIGS / "models" / "baseline.yaml")
"""The configuration file of the reference model."""

TOY_CONFIG = str(CONFIGS / "models" / "toy.yaml")
"""The configuration file of a toy model whose weights come from a file."""

TRAINING_CONFIG = str(CONFIGS / "training" / "toy.yaml")
"""The configuration file of the toy training job."""

LOCAL_CONFIG = str(CONFIGS / "watch" / "local.yaml")
"""The configuration file of the watcher with local workers."""

SKYPILOT_CONFIG = str(CONFIGS / "watch" / "skypilot.yaml")
"""The configuration file of the watcher with workers on a SkyPilot cluster."""

COMMAND_LINES = [
    ["prepare", "--config", DATA_CONFIG],
    ["register", "--config", BASELINE_CONFIG],
    ["register", "--config", TOY_CONFIG, "--step", "3", "--checkpoint", "w.pt"],
    ["register", "tslm_eval.timeseries.models.networks.Baseline", "r"],
    ["train"],
    ["train", "--config", TRAINING_CONFIG],
    ["train", "--trainer.run", "r", "--trainer.epochs", "2", "--trainer.suite", "full"],
    ["train", "--trainer.epoch_seconds", "0.5", "--trainer.fault_from", "2", "--model.lags", "24"],
    ["submit", "demo@best", "full"],
    ["submit", "demo@best", "full", "--promote", "true", "--wait", "true"],
    ["watch"],
    ["watch", "--config", LOCAL_CONFIG, "--workers", "2", "--until_idle", "3", "--prune", "true"],
    ["watch", "--backend", "LocalBackend", "--backend.sim_ms", "5", "--backend.lease", "2"],
    ["worker"],
    ["worker", "--dataloader.batch_size", "8", "--device", "cpu", "--idle_exit", "1"],
    ["worker", "--lease", "2", "--sim_ms", "3", "--crash_after", "1"],
    ["status"],
    ["models"],
    ["models", "--run", "demo"],
    ["scores"],
    ["scores", "--run", "demo", "--suite", "full"],
    ["trace", "demo@best"],
    ["trace", "demo@best", "--suite", "full", "--benchmark", "anomaly", "--by", "kind"],
    ["trace", "demo@best", "--worst", "3"],
    ["sample", "demo@best", "anomaly", "anomaly-000001"],
    ["sample", "demo@best", "anomaly", "anomaly-000001", "--suite", "full"],
    ["diff", "demo@step-1", "demo@step-2", "anomaly"],
    ["diff", "demo@step-1", "demo@step-2", "anomaly", "--suite", "full"],
    ["pin", "demo@best", "keep"],
    ["reset"],
    ["reset", "--yes", "true"],
]
"""Command lines that together use every sub-command and every option."""


@pytest.fixture
def store_arguments(tmp_path: Path) -> list[str]:
    """Provides the command-line arguments that select a store of the test."""
    return ["--store", str(tmp_path / "store")]


def _interface_commands() -> list[str]:
    """Lists the public methods of the interface."""
    return [name for name, _ in inspect.getmembers(Interface, inspect.isfunction) if name[0] != "_"]


def test_command_lines_use_every_method_of_the_interface() -> None:
    """Tests that the command lines below leave no command out."""
    assert {command_line[0] for command_line in COMMAND_LINES} == set(_interface_commands())


@pytest.mark.parametrize("command_line", COMMAND_LINES, ids=" ".join)
def test_parse_arguments_gives_what_the_method_of_the_command_takes(
    command_line: list[str],
) -> None:
    """Tests that every sub-command is a method, and every parsed option one of its parameters."""
    interface_arguments, name, arguments = parse_arguments(command_line)
    assert interface_arguments == {"store": None}
    inspect.signature(getattr(Interface(store=None), name)).bind(**arguments)


def test_parse_arguments_takes_the_defaults_from_the_signature_of_the_method() -> None:
    """Tests that a default is written in one place only."""
    _, name, arguments = parse_arguments(["trace", "demo@best", "--by", "kind=dip"])
    assert name == "trace"
    assert arguments == {
        "model": "demo@best",
        "suite": "smoke",
        "benchmark": None,
        "by": "kind=dip",
        "worst": 5,
    }

    _, _, arguments = parse_arguments(["worker"])
    assert arguments["dataloader"] == DataLoader()
    assert (
        arguments["idle_exit"]
        == inspect.signature(Interface.worker).parameters["idle_exit"].default
    )


def test_parse_arguments_reads_the_store_before_the_sub_command() -> None:
    """Tests that the argument of the interface is given once, for every command."""
    interface_arguments, name, _ = parse_arguments(["--store", "/somewhere", "status"])
    assert (interface_arguments, name) == ({"store": "/somewhere"}, "status")


def test_parse_arguments_builds_the_objects_that_a_configuration_file_describes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that class paths become objects, with values that the environment can set."""
    _, _, arguments = parse_arguments(["prepare", "--config", DATA_CONFIG])
    assert [type(dataset) for dataset in arguments["datasets"]] == list(SYNTHETIC_DATASETS)
    assert arguments["datasets"][0].reference == "synth/forecast@1.0.0"

    monkeypatch.setenv("VERSION", "1.1.0")
    _, _, arguments = parse_arguments(["prepare", "--config", DATA_CONFIG])
    assert arguments["datasets"][-1].reference == "synth/signal-qa@1.1.0"

    _, _, arguments = parse_arguments(["register", "--config", BASELINE_CONFIG])
    assert isinstance(arguments["model"], Baseline)
    assert (arguments["run"], arguments["step"], arguments["checkpoint"]) == ("baseline", 0, None)

    _, _, arguments = parse_arguments(["watch", "--config", LOCAL_CONFIG])
    assert isinstance(arguments["backend"], LocalBackend)


def test_parse_arguments_of_the_training_job_reads_its_settings_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests the way the SkyPilot task hands its settings to the training job."""
    for name, value in {"RUN": "nightly", "EPOCHS": "3", "FAULT_FROM": "2"}.items():
        monkeypatch.setenv(name, value)
    _, _, arguments = parse_arguments(["train", "--config", TRAINING_CONFIG])

    trainer = arguments["trainer"]
    assert isinstance(trainer, ToyTrainer)
    assert isinstance(arguments["model"], ToyTSLM)
    assert (trainer._run, trainer._epochs, trainer._fault_from) == ("nightly", 3, 2)
    assert trainer._epoch_seconds == 0.0


def test_parse_arguments_builds_the_skypilot_backend_only_when_it_is_named() -> None:
    """Tests that the configuration file of the cluster names the backend that needs SkyPilot."""
    skypilot = pytest.importorskip("tslm_eval.core.backends.skypilot")
    _, _, arguments = parse_arguments(["watch", "--config", SKYPILOT_CONFIG, "--prune", "true"])
    assert isinstance(arguments["backend"], skypilot.SkyPilotBackend)
    assert arguments["prune"] is True


def test_cli_runs_prepare_register_and_then_status(
    store_arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Tests three commands end to end through `__main__`."""
    monkeypatch.setenv("N_SAMPLES", "20")
    _cli.run_cli_from_main([*store_arguments, "prepare", "--config", DATA_CONFIG], monkeypatch)
    assert "dataset  synth/forecast@1.0.0 (test): 20 samples" in capsys.readouterr().out

    _cli.run_cli_from_main([*store_arguments, "register", "--config", BASELINE_CONFIG], monkeypatch)
    assert capsys.readouterr().out.startswith("baseline-step000-")

    _cli.run_cli_from_main([*store_arguments, "status"], monkeypatch)
    assert "0 waiting to be planned, 0 rejected" in capsys.readouterr().out


def test_cli_with_an_error_of_a_typed_command_exits_with_its_message(
    store_arguments: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a mistake of the user is reported in one line and not as a traceback.

    The first mistake is a store that does not exist, the second a model that
    is not registered.
    """
    with pytest.raises(SystemExit) as raised:
        _cli.run_cli_from_main([*store_arguments, "trace", "nope@best"], monkeypatch)
    assert str(raised.value.code).startswith("there is no store at ")

    Path(store_arguments[1]).mkdir()
    with pytest.raises(SystemExit) as raised:
        _cli.run_cli_from_main([*store_arguments, "trace", "nope@best"], monkeypatch)
    assert raised.value.code == "run 'nope' has no name 'best'"


def test_cli_with_an_error_of_a_process_command_keeps_the_error(
    store_arguments: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests that a command that runs as a process of the system fails with its traceback."""
    assert "train" in PROCESS_COMMANDS
    options = ["--trainer.run", "bad--name", "--trainer.epochs", "1", "--trainer.n_train", "10"]
    with pytest.raises(ValueError, match="run name"):
        _cli.run_cli_from_main([*store_arguments, "train", *options], monkeypatch)


def test_cli_without_a_sub_command_exits_with_a_usage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that the command line asks for a sub-command."""
    with pytest.raises(SystemExit) as raised:
        _cli.run_cli_from_main([], monkeypatch)
    assert raised.value.code == 2


def test_cli_with_a_flag_that_is_given_without_a_value_exits_with_a_usage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that a yes-or-no option is written with its value, as in `--wait true`."""
    with pytest.raises(SystemExit) as raised:
        _cli.run_cli_from_main(["submit", "demo@best", "full", "--wait"], monkeypatch)
    assert raised.value.code == 2
