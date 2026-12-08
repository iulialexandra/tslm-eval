"""Main entry-point module."""

from tslm_eval.cli import cli


def main() -> None:
    """Main entry-point.

    The CLI fetches the input arguments from `sys.argv`.

    For usage information, execute:
        $ tslm-eval --help
    """
    cli()


if __name__ == "__main__":
    main()
