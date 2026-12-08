"""CLI test and helper utilities."""

import sys

import pytest

from tslm_eval import __main__


def run_cli_from_main(cli_args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the CLI from `__main__` with arguments like they were passed on the command-line.

    Args:
        cli_args: The arguments that are passed on the command-line.
        monkeypatch: The fixture that restores `sys.argv` after the test.
    """
    monkeypatch.setattr(sys, "argv", ["tslm-eval", *cli_args])
    __main__.main()
