"""
Pytest configuration: make the backend package importable.

All test modules import top-level packages (``app``, ``reid``, ``tracking``,
``config``) that live in ``backend/``. This inserts that directory on
``sys.path`` once for the whole suite.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
