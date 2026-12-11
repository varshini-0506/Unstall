"""Moved to unstall.outcome; this alias keeps the research code working."""
import sys

from unstall import outcome as _m

sys.modules[__name__] = _m
