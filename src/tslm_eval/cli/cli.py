"""tslm-eval's main cli manager."""

from typing import Any

import jsonargparse

from tslm_eval.__version__ import __version__
from tslm_eval.cli import setup
from tslm_eval.interface import Interface

DESCRIPTION = (
    "Distributed evaluation of time-series language models. There is one watcher. Every "
    "other command only reads the store or leaves a request in it. The objects a command "
    "works with, such as the datasets, the model or the backend, can be described in a "
    "file that is given with --config."
)
"""The text that `tslm-eval --help` starts with."""

PROCESS_COMMANDS = ("train", "watch", "worker")
"""The commands that run as processes of the system and are read in a log afterwards.

An error of theirs keeps its traceback, because nobody is at the terminal to
change an argument and try again.
"""

USER_ERRORS = (LookupError, OSError, ValueError)
"""What the other commands raise when the user has to change something.

Something that is not registered or not finished, such as a model, a benchmark
or a run, raises a `LookupError`. A file or a folder that cannot be read, such
as a suite file that does not exist, raises an `OSError`. An input that is not
valid, such as the content of a suite file, raises a `ValueError`.
"""

PARSER_KEYS = ("config", "__path__")
"""The entries of the parsed arguments that belong to the parser and not to a command."""


def cli() -> None:
    """Main CLI factory.

    It parses the command line and calls the method of the interface that has
    the name of the sub-command, with the arguments of the command line.

    Raises:
        SystemExit: With the message of the error, if a command that a person
            types failed for a reason that person can act on.
    """
    setup.setup()
    interface_arguments, name, arguments = parse_arguments()
    command = getattr(Interface(**interface_arguments), name)
    if name in PROCESS_COMMANDS:
        command(**arguments)
        return

    try:
        command(**arguments)
    except USER_ERRORS as error:
        raise SystemExit(str(error)) from None


def parse_arguments(
    command_line: list[str] | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Parses a command line into a call of a method of the interface.

    The parser is built from the interface. Its sub-commands are the methods
    of the interface, and their options are the parameters of the methods,
    with the defaults of the signatures and the help texts of the docstrings.
    An argument that is an object is created from its class path and its
    arguments, which can also come from a configuration file.

    Args:
        command_line: The arguments of the command line. Defaults to `sys.argv`.

    Returns:
        The arguments of the interface, the name of the method to call, and
        the arguments of that method.
    """
    parser = jsonargparse.auto_parser(
        Interface,
        parser_mode="omegaconf",
        fail_untyped=False,
        version=f"version {__version__}",
        description=DESCRIPTION,
    )
    parsed = _without_parser_keys(parser.instantiate(parser.parse_args(command_line)))
    name = parsed.pop("subcommand")
    arguments = _without_parser_keys(parsed.pop(name))
    return parsed, name, arguments


def _without_parser_keys(namespace: jsonargparse.Namespace) -> dict[str, Any]:
    """Converts parsed arguments into keyword arguments, without the entries of the parser."""
    return {key: value for key, value in vars(namespace).items() if key not in PARSER_KEYS}
