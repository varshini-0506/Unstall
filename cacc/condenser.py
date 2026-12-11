"""Moved to unstall.condenser; this alias keeps the research code working."""
import sys

from unstall import condenser as _m

sys.modules[__name__] = _m
