"""
Tests for the GMSL functions in io.py. If you copy this file, change the imports
to your package's name.
"""

import numpy as np
import pytest
import xarray as xr

from module_template import io
from module_template.facts_gmsl import GMSLFormatError, make_gmsl_ds, validate_gmsl


@pytest.fixture
def gmsl_ds():
    return make_gmsl_ds(
        np.ones((3, 2)),
        [2020, 2030],
        scenario="ssp245",
        baseyear=2005,
        budget_term="icesheets",
        source_region="wais",
        module_name="example-module",
        module_version="0.1.0",
    )


def test_gmsl_round_trip(gmsl_ds, tmp_path):
    path = tmp_path / "gmsl.nc"
    io.write_gmsl_projections(gmsl_ds, path)
    with io.read_gmsl_projections(path) as reread:
        validate_gmsl(reread)
        xr.testing.assert_identical(reread.load(), gmsl_ds)


def test_invalid_gmsl_is_not_written(gmsl_ds, tmp_path):
    del gmsl_ds.attrs["scenario"]
    path = tmp_path / "gmsl.nc"
    with pytest.raises(GMSLFormatError, match="scenario"):
        io.write_gmsl_projections(gmsl_ds, path)
    assert not path.exists()
