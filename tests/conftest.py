"""Fixtures for the hand-written lq/cl functions.

A test that uses one skips only while that function's file does not exist. Once
it does, any import error or wrong function name fails. Deciding by file
existence rather than by catching ImportError is what keeps a typo from looking
like "not written yet". Importing here, not at the top of a test file, means a
half-written lq/cl file fails its own tests without stopping the rest of the run.
"""

import importlib
from pathlib import Path

import pytest

import lq.cl


def load_cl_function(module: str, function: str):
    if not (Path(lq.cl.__file__).parent / f"{module}.py").is_file():
        pytest.skip(f"lq/cl/{module}.py not written yet")
    return getattr(importlib.import_module(f"lq.cl.{module}"), function)


@pytest.fixture
def per_class_thresholds():
    return load_cl_function("thresholds", "per_class_thresholds")


@pytest.fixture
def confident_joint():
    return load_cl_function("confident_joint", "confident_joint")
