"""Allow ``python -m raytracer demo|benchmark``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
