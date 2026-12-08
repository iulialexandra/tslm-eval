"""Fetches the version of the library."""

from importlib import metadata


def _fetch_version(package_name: str) -> str:
    """Fetches the version of an installed package.

    Args:
        package_name: The name of the package to fetch the version of.

    Returns:
        The version of the package, or `"*"` if the package is not installed.
    """
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "*"


__version__ = _fetch_version("tslm-eval")
"""The version of the library."""
