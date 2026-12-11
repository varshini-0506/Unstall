"""Moved to unstall.bandit; this alias keeps the research code working."""
import sys

from unstall import bandit as _m

sys.modules[__name__] = _m
