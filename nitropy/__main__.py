"""Allow running the compiler with ``python -m nitropy``."""

import sys

from .main import main


if __name__ == "__main__":
    sys.exit(main())
