"""Run the packaged backend comparison from the historical experiment path."""

import sys

from diy_automl.cli import main


if __name__ == "__main__":
    sys.argv.insert(1, "compare-dl-backends")
    main()
