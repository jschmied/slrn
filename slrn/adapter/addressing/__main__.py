"""Keep spawn targets importable when running the package with python -m."""

from .runner import main

if __name__ == "__main__":
    main()
