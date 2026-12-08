"""Operations which are executed when the CLI is triggered."""

import os
import sys

import jsonargparse
import torch
from loguru import logger

LOG_FORMAT = "<blue>{time:HH:mm:ss}</blue>  {message}"
"""The format of a log line: the time of day and the message."""

THREADS_ENVIRONMENT_VARIABLE = "TSLM_EVAL_THREADS"
"""The environment variable that sets the number of CPU threads of PyTorch."""

DEFAULT_THREADS = 1
"""The number of CPU threads of PyTorch unless the environment says otherwise."""


def setup() -> None:
    """Prepares the process for a command."""
    _configure_jsonargparse()
    _initialize_logger()
    _configure_threads()


def _configure_jsonargparse() -> None:
    """Lets the help of the command line describe the fields of a dataclass.

    The description of a field is the docstring under it, which the parser
    only reads when it is told to.
    """
    jsonargparse.set_parsing_settings(docstring_parse_attribute_docstrings=True)


def _initialize_logger() -> None:
    """Initializes the logger that the watcher, the workers and the training job write to.

    The logger can be used from everywhere by importing it:
    >>> from loguru import logger
    >>> logger.info(...)
    """
    logger.remove()
    logger.add(sys.stderr, format=LOG_FORMAT, level=os.getenv("LOGURU_LEVEL", "INFO"))


def _configure_threads() -> None:
    """Limits the CPU threads that PyTorch uses in this process.

    A backend starts one worker per CPU, and the training task asks for one
    CPU. PyTorch would otherwise start one thread per core of the machine in
    every one of these processes, and they would get in each other's way.
    """
    torch.set_num_threads(int(os.getenv(THREADS_ENVIRONMENT_VARIABLE, DEFAULT_THREADS)))
