"""Verify deterministic and weight-sensitive P1 records for the paddleocr_vl decoder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_p1_decoder():
    from families import cases
    return cases.check("paddleocr_vl")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
