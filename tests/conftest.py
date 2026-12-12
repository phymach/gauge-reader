import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

C = (100.0, 100.0)


def pt(angle_deg, r=50.0, c=C):
    """Point at image-coordinate angle (y down, clockwise positive, 0 deg = right)."""
    a = math.radians(angle_deg)
    return (c[0] + r * math.cos(a), c[1] + r * math.sin(a))
