"""Public entry point for strict IEMOCAP training and evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driftmer.v1 import main


if __name__ == "__main__":
    main()
