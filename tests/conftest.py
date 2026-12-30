"""Shared pytest configuration: Hypothesis profiles (at least 100 examples per property)."""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

MIN_EXAMPLES = 100

_COMMON = {
    "max_examples": MIN_EXAMPLES,
    "deadline": None,
    "suppress_health_check": [
        HealthCheck.too_slow,
        HealthCheck.data_too_large,
        HealthCheck.large_base_example,
        HealthCheck.function_scoped_fixture,
    ],
}

settings.register_profile("default", **_COMMON)
settings.register_profile("ci", derandomize=True, print_blob=True, **_COMMON)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
