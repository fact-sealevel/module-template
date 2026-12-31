"""
Tests for facts_gmsl.py. Copy this file with facts_gmsl.py. Change the import
below to your package's name (for example `from my_module.facts_gmsl import
...`), add any imports your own test needs, and replace the skipped
test_your_module_output at the end with a test that runs validate_gmsl on your
module's GMSL output.

To update to a later version of the format, replace facts_gmsl.py with the new
one, but don't replace this file: bring over the changes and keep your imports
and your own output test.
"""

from importlib.metadata import version

import numpy as np
import pytest
import xarray as xr

from module_template.facts_gmsl import (
    BUDGET_TERMS,
    GMSL_DIMS,
    GMSL_LAYOUT_VERSION,
    LAYOUT_VERSION_ATTR,
    REQUIRED_ATTRS,
    GMSLFormatError,
    gmsl_problems,
    make_gmsl_ds,
    validate_gmsl,
    write_gmsl,
)

NSAMPS = 5
YEARS = np.arange(2020, 2101, 10)


def build(**overrides):
    kwargs = {
        "samples": np.ones((NSAMPS, YEARS.size)),
        "years": YEARS,
        "scenario": "ssp245",
        "baseyear": 2005,
        "budget_term": "icesheets",
        "source_region": "wais",
        "module_name": "example-module",
        "module_version": "0.1.0",
    }
    kwargs.update(overrides)
    return make_gmsl_ds(**kwargs)


# --- make_gmsl_ds --------------------------------------------------------------


def test_single_region():
    ds = build()
    slc = ds["sea_level_change"]
    assert slc.dims == GMSL_DIMS
    assert slc.dtype == np.float64
    assert slc.attrs["units"] == "mm"
    assert ds.sizes == {
        "sample": NSAMPS,
        "year": YEARS.size,
        "budget_term": 1,
        "source_region": 1,
    }
    assert ds["sample"].values.tolist() == list(range(NSAMPS))
    assert ds.attrs["module"] == "example-module"
    assert ds.attrs["scenario"] == "ssp245"
    assert ds.attrs["baseyear"] == 2005
    assert ds.attrs[LAYOUT_VERSION_ATTR] == GMSL_LAYOUT_VERSION
    assert ds.attrs["source"] == "FACTS2 example-module 0.1.0"


def test_several_regions_keep_their_order():
    samples = np.stack(
        [np.full((NSAMPS, YEARS.size), v) for v in (1.0, 2.0, 3.0)], axis=-1
    )
    ds = build(samples=samples, source_region=["wais", "eais", "pen"])
    assert ds["source_region"].values.tolist() == ["wais", "eais", "pen"]
    assert ds["sea_level_change"].sel(source_region="eais").values.max() == 2.0


def test_integer_samples_become_float64():
    ds = build(samples=np.ones((NSAMPS, YEARS.size), dtype=np.int32))
    assert ds["sea_level_change"].dtype == np.float64


def test_budget_terms():
    # Written out so that adding, removing or renaming a term is deliberate.
    assert BUDGET_TERMS == (
        "icesheets",
        "glaciers",
        "landwaterstorage",
        "sterodynamics",
        "thermalexpansion",
        "oceandynamics",
        "verticallandmotion",
    )


def test_module_chooses_its_own_region_labels():
    # Any non-empty, unique strings are accepted; they only have to match the
    # module's fingerprint map.
    build(source_region="AIS")
    build(source_region="Region-7_b")


def test_region_names_attribute():
    ds = build(
        source_region=["wais", "eais"],
        samples=np.ones((NSAMPS, YEARS.size, 2)),
        region_names=["West Antarctica", "East Antarctica"],
    )
    assert ds["source_region"].attrs["region_names"] == (
        "wais: West Antarctica, eais: East Antarctica"
    )


def test_module_version_is_read_from_the_installed_package():
    ds = build(module_name="numpy", module_version=None)
    assert ds.attrs["source"] == f"FACTS2 numpy {version('numpy')}"


def test_unknown_module_version_is_left_out():
    ds = build(module_name="not-an-installed-package", module_version=None)
    assert ds.attrs["source"] == "FACTS2 not-an-installed-package"


@pytest.mark.parametrize(
    "overrides, message",
    [
        # 3-D for one region
        ({"samples": np.ones((NSAMPS, YEARS.size, 1))}, "for a single source_region"),
        # 2-D for a list of regions
        ({"source_region": ["a", "b"]}, "with 2 regions"),
        # three regions of data for two labels
        (
            {
                "samples": np.ones((NSAMPS, YEARS.size, 3)),
                "source_region": ["a", "b"],
            },
            "with 2 regions",
        ),
        # wrong number of years
        ({"samples": np.ones((NSAMPS, YEARS.size + 1))}, "years but years has"),
        # two names for one region
        ({"region_names": ["one", "two"]}, "2 names for 1 regions"),
    ],
)
def test_wrong_shapes_raise_value_error(overrides, message):
    with pytest.raises(ValueError, match=message):
        build(**overrides)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"budget_term": "thermal_expansion"}, "unknown budget_term"),
        ({"samples": np.full((NSAMPS, YEARS.size), np.nan)}, "NaN or infinite"),
        ({"samples": np.full((NSAMPS, YEARS.size), np.inf)}, "NaN or infinite"),
        ({"years": YEARS[::-1]}, "increasing"),
        ({"years": YEARS.astype(float)}, "year must be integers"),
        ({"module_name": ""}, "'module' must be"),
        ({"scenario": ""}, "scenario"),
        ({"baseyear": 2005.0}, "baseyear"),
        ({"baseyear": True}, "baseyear"),
        (
            {
                "source_region": ["wais", "wais"],
                "samples": np.ones((NSAMPS, YEARS.size, 2)),
            },
            "repeated",
        ),
        ({"source_region": ""}, "non-empty strings"),
        (
            {"source_region": [], "samples": np.ones((NSAMPS, YEARS.size, 0))},
            "source_region is empty",
        ),
    ],
)
def test_invalid_input_raises_format_error(overrides, message):
    with pytest.raises(GMSLFormatError, match=message):
        build(**overrides)


# --- validate_gmsl on datasets built by hand -----------------------------------


def test_lists_every_problem():
    ds = build()
    ds["sea_level_change"] = ds["sea_level_change"].astype("float32")
    ds["sea_level_change"].attrs["units"] = "m"
    del ds.attrs["scenario"]
    problems = gmsl_problems(ds)
    assert len(problems) == 3, problems
    with pytest.raises(GMSLFormatError) as err:
        validate_gmsl(ds)
    for text in ("float32", "units", "scenario"):
        assert text in str(err.value)


def test_legacy_layout_is_rejected():
    legacy = xr.Dataset(
        {
            "sea_level_change": (
                ("samples", "years", "locations"),
                np.ones((NSAMPS, YEARS.size, 1)),
                {"units": "mm"},
            )
        },
        coords={"samples": np.arange(NSAMPS), "years": YEARS, "locations": [-1]},
        attrs={"scenario": "ssp245", "baseyear": 2005},
    )
    problems = gmsl_problems(legacy)
    assert any("dimensions" in p for p in problems)
    assert any(LAYOUT_VERSION_ATTR in p for p in problems)


def test_missing_variable():
    assert gmsl_problems(xr.Dataset())[0] == "no 'sea_level_change' data variable"


@pytest.mark.parametrize("dim", GMSL_DIMS)
def test_missing_coordinate(dim):
    problems = gmsl_problems(build().drop_vars(dim))
    assert problems == [f"no coordinate values for dimension(s) ['{dim}']"]


def test_two_budget_terms_in_one_file():
    one = build()
    two = xr.concat(
        [one, one.assign_coords(budget_term=["glaciers"])], dim="budget_term"
    )
    assert any("one budget term per file" in p for p in gmsl_problems(two))


def test_renumbered_samples():
    ds = build().assign_coords(sample=np.arange(NSAMPS) + 100)
    assert any("sample must be" in p for p in gmsl_problems(ds))


@pytest.mark.parametrize("attr", REQUIRED_ATTRS)
def test_missing_required_attribute(attr):
    ds = build()
    del ds.attrs[attr]
    assert gmsl_problems(ds) == [f"missing global attribute '{attr}'"]


def test_layout_version():
    ds = build()
    ds.attrs[LAYOUT_VERSION_ATTR] = "1.7"  # same major version: accepted
    assert gmsl_problems(ds) == []
    ds.attrs[LAYOUT_VERSION_ATTR] = "2.0"
    assert any(LAYOUT_VERSION_ATTR in p for p in gmsl_problems(ds))


def test_dimension_order_does_not_matter():
    ds = build()
    ds["sea_level_change"] = ds["sea_level_change"].transpose(
        "source_region", "year", "sample", "budget_term"
    )
    assert gmsl_problems(ds) == []


# --- write_gmsl ----------------------------------------------------------------


def test_round_trip(tmp_path):
    path = tmp_path / "gmsl.nc"
    ds = build(source_region=["wais", "eais"], samples=np.ones((NSAMPS, YEARS.size, 2)))
    write_gmsl(ds, path)
    with xr.open_dataset(path) as reread:
        validate_gmsl(reread)
        xr.testing.assert_identical(reread.load(), ds)
        assert reread["sea_level_change"].encoding["zlib"]  # compressed


def test_invalid_dataset_is_not_written(tmp_path):
    ds = build()
    ds["sea_level_change"].attrs["units"] = "m"
    path = tmp_path / "gmsl.nc"
    with pytest.raises(GMSLFormatError):
        write_gmsl(ds, path)
    assert not path.exists()


# --- your module ---------------------------------------------------------------


@pytest.mark.skip(reason="Example: replace with a run of your module")
def test_your_module_output(tmp_path):
    # Run your module, writing its output into tmp_path (for example through
    # its CLI with click's CliRunner), then check every GMSL file it writes:
    #
    #     for path in tmp_path.glob("*gslr*.nc"):
    #         with xr.open_dataset(path) as ds:
    #             validate_gmsl(ds)
    ...
