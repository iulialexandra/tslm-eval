"""Code quality and test automation.

The automation is built with `nox` (https://nox.thea.codes/en/stable/).

Quick guide:

To run all the sessions:
>>> nox

To run only the code-quality sessions:
>>> nox -t quality

To run one session (fmt, lint, check, test):
>>> nox -s {fmt,lint,check,test}

To run a session and pass extra arguments:
>>> nox -s test -- tests/tslm_eval/core/storage/test_store.py
"""

import nox

PYTHON_VERSIONS = ["3.10"]
"""The python versions to test on. It is the version the SkyPilot pods run."""

LOCATIONS = "src", "tests", "noxfile.py"
"""The locations the quality sessions look at."""

nox.options.sessions = "fmt", "lint", "check", "test"
"""The sessions that run by default."""

nox.options.default_venv_backend = "uv|virtualenv"
"""Prefers `uv`, which also fetches a missing python version."""

nox.options.reuse_existing_virtualenvs = True
"""Whether to re-use the virtualenvs between runs."""

nox.options.stop_on_first_error = True
"""Whether to abort as soon as the first session fails."""


@nox.session(tags=["fmt", "format", "quality"])
def fmt(session: nox.Session) -> None:
    """Formats the source code and sorts the imports."""
    args = session.posargs or LOCATIONS
    session.install("-e", ".[lint]")
    session.run("ruff", "format", *args)
    session.run("ruff", "check", "--fix-only", *args)


@nox.session(tags=["lint", "quality"])
def lint(session: nox.Session) -> None:
    """Checks the source code for format, style and programming errors."""
    args = session.posargs or LOCATIONS
    session.install("-e", ".[lint]")
    session.run("ruff", "format", "--check", *args)
    session.run("ruff", "check", *args)


@nox.session(python=PYTHON_VERSIONS, tags=["check", "quality"])
def check(session: nox.Session) -> None:
    """Performs static type checking of the source code.

    SkyPilot is installed as well, so that the backend that uses it is checked
    against the real package.
    """
    args = session.posargs or LOCATIONS
    session.install("-e", ".[typecheck,sky]", "nox")
    session.run("pyright", *args)


@nox.session(python=PYTHON_VERSIONS, tags=["unit-tests", "tests"])
def test(session: nox.Session) -> None:
    """Runs the tests and the code coverage analysis."""
    args = session.posargs or ["--cov"]
    session.install("-e", ".[test]")
    session.run("pytest", *args)
