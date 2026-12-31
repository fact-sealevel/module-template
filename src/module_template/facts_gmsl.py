"""
Build, check and write FACTS global mean sea-level (GMSL) projections.

This file is the executable version of the GMSL format described at
https://fact-sealevel.github.io/module_contributor_docs/facts_projection_objects/

This file is maintained in fact-sealevel/module-template. To use it, copy it
into your module's package (for example src/my_module/facts_gmsl.py) and import
its functions from your own code. Avoid editing the functions in this script.
They are meant to be generic, anything specific to your module is passed as an argument.
When module-template publishes a new version, replace your file with the new one.
If you need a change, or the file disagrees with the docs page,
please open an issue in module-template.

Use `make_gmsl_ds` to build a dataset and `write_gmsl` to write it.
`validate_gmsl` checks any dataset against the format, and is what your
module's tests should call on its output.
"""

from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import xarray as xr

# Version of the GMSL layout this file implements. Every GMSL file records it in
# the LAYOUT_VERSION_ATTR global attribute. The major number changes when the
# layout changes in a way readers must handle (names, dimensions, dtype); the
# minor number changes for additions that don't break readers, such as a new
# budget term. Code that reads files from other modules should accept any file
# with a major version it knows, and shouldn't call validate_gmsl on them: an
# older copy of this file rejects budget terms added in a later minor version.
GMSL_LAYOUT_VERSION = "1.0"
LAYOUT_VERSION_ATTR = "facts_gmsl_layout_version"

GMSL_VARIABLE = "sea_level_change"
GMSL_DIMS = ("sample", "year", "budget_term", "source_region")
GMSL_DTYPE = np.dtype("float64")
GMSL_UNITS = "mm"

# Allowed values of the budget_term coordinate. "sterodynamics" is the sum of
# "thermalexpansion" and "oceandynamics": a module writes either the sum or one
# or both of its parts, never both.
BUDGET_TERMS = (
    "icesheets",
    "glaciers",
    "landwaterstorage",
    "sterodynamics",
    "thermalexpansion",
    "oceandynamics",
    "verticallandmotion",
)

# Global attributes every GMSL file must have.
REQUIRED_ATTRS = ("module", "scenario", "baseyear", LAYOUT_VERSION_ATTR)


class GMSLFormatError(ValueError):
    """A dataset doesn't follow the GMSL format. The message lists every problem."""


def make_gmsl_ds(
    samples,
    years,
    *,
    scenario: str,
    baseyear: int,
    budget_term: str,
    source_region: str | list[str],
    module_name: str,
    module_version: str | None = None,
    region_names: list[str] | None = None,
) -> xr.Dataset:
    """
    Build a GMSL dataset and check it against the format.

    Parameters
    ----------
    samples : array-like
        Sea-level change in mm, relative to `baseyear`. Shaped (sample, year)
        when `source_region` is a single string, or (sample, year, region) when
        it is a list, with regions in the order of the list. If your data is a
        DataArray, transpose it by dimension name first: swapped axes can't be
        detected when there are as many samples as years.
    years : array-like of int
        Projection years, in increasing order.
    scenario : str
        Emissions scenario, for example "ssp585".
    baseyear : int
        Year the projections are relative to.
    budget_term : str
        Part of the sea-level budget the projections belong to. One of
        BUDGET_TERMS.
    source_region : str or list of str
        Region (or regions) the contribution comes from. Your module chooses
        these labels; each must be a key in your module's fingerprint map. Use
        "global" for a contribution that isn't split into regions.
    module_name : str
        Your module's name, as in its pyproject.toml. Stored as the `module`
        attribute.
    module_version : str, optional
        Your module's version. By default it is read from the installed
        package; if that fails, it is left out of the `source` attribute.
    region_names : list of str, optional
        Readable names for each source_region, stored as an attribute.

    Returns
    -------
    xarray.Dataset
        `sea_level_change` over (sample, year, budget_term, source_region).

    Raises
    ------
    GMSLFormatError
        If the result doesn't follow the format, for example because of an
        unknown budget term or non-finite values.
    ValueError
        If `samples` doesn't have the shape described above.
    """
    regions = [source_region] if isinstance(source_region, str) else list(source_region)
    data = np.asarray(samples, dtype=GMSL_DTYPE)
    years = np.asarray(years)
    if isinstance(source_region, str):
        if data.ndim != 2:
            raise ValueError(
                "samples must be shaped (sample, year) for a single source_region, "
                f"got {data.shape}"
            )
        data = data[:, :, np.newaxis]
    elif data.ndim != 3 or data.shape[2] != len(regions):
        raise ValueError(
            f"samples must be shaped (sample, year, region) with {len(regions)} "
            f"regions, got {data.shape}"
        )
    if data.shape[1] != years.size:
        raise ValueError(
            f"samples has {data.shape[1]} years but years has {years.size} values"
        )
    if region_names is not None and len(region_names) != len(regions):
        raise ValueError(
            f"region_names has {len(region_names)} names for {len(regions)} regions"
        )

    if module_version is None:
        try:
            module_version = version(module_name)
        except PackageNotFoundError:
            module_version = None
    source = f"FACTS2 {module_name}"
    if module_version:
        source += f" {module_version}"
    created = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    ds = xr.Dataset(
        {
            GMSL_VARIABLE: (
                GMSL_DIMS,
                data[:, :, np.newaxis, :],
                {
                    "long_name": f"global mean sea-level change relative to {baseyear}",
                    "units": GMSL_UNITS,
                },
            )
        },
        coords={
            "sample": (
                "sample",
                np.arange(data.shape[0]),
                {"long_name": "sample index"},
            ),
            "year": ("year", years, {"long_name": "calendar year"}),
            "budget_term": (
                "budget_term",
                [budget_term],
                {"long_name": "sea-level budget term"},
            ),
            "source_region": (
                "source_region",
                regions,
                {"long_name": "source region of the sea-level contribution"},
            ),
        },
        attrs={
            "title": f"Global mean sea-level contribution from {module_name}",
            "source": source,
            "history": f"{created}: created by {module_name}",
            "module": module_name,
            "scenario": scenario,
            "baseyear": baseyear,
            LAYOUT_VERSION_ATTR: GMSL_LAYOUT_VERSION,
        },
    )
    if region_names is not None:
        # An attribute rather than a coordinate, so files from different modules
        # can still be combined along source_region.
        ds["source_region"].attrs["region_names"] = ", ".join(
            f"{key}: {name}" for key, name in zip(regions, region_names)
        )
    validate_gmsl(ds)
    return ds


def gmsl_problems(ds: xr.Dataset) -> list[str]:
    """
    Check a dataset against the GMSL format.

    Returns
    -------
    list of str
        One message per problem found; empty if the dataset follows the format.
    """
    if GMSL_VARIABLE not in ds.data_vars:
        return [f"no '{GMSL_VARIABLE}' data variable"] + _attr_problems(ds)
    problems = []
    slc = ds[GMSL_VARIABLE]

    if set(slc.dims) != set(GMSL_DIMS) or len(slc.dims) != len(GMSL_DIMS):
        problems.append(
            f"'{GMSL_VARIABLE}' has dimensions {slc.dims}; expected {GMSL_DIMS}, "
            "in any order"
        )
        # The checks below need the dimensions.
        return problems + _attr_problems(ds)

    if slc.dtype != GMSL_DTYPE:
        problems.append(f"'{GMSL_VARIABLE}' is {slc.dtype}; expected {GMSL_DTYPE}")
    units = slc.attrs.get("units")
    if units != GMSL_UNITS:
        problems.append(
            f"'{GMSL_VARIABLE}' has units {units!r}; expected {GMSL_UNITS!r}"
        )
    if np.issubdtype(slc.dtype, np.number) and not np.isfinite(slc.values).all():
        problems.append(f"'{GMSL_VARIABLE}' has NaN or infinite values")

    missing = [d for d in GMSL_DIMS if d not in ds.coords]
    if missing:
        problems.append(f"no coordinate values for dimension(s) {missing}")
        # The checks below need the coordinates; without them xarray returns
        # 0, 1, 2, ... for each dimension.
        return problems + _attr_problems(ds)

    budget_terms = [str(v) for v in ds["budget_term"].values.tolist()]
    if len(budget_terms) != 1:
        problems.append(
            f"budget_term has {len(budget_terms)} values {budget_terms}; write one "
            "budget term per file"
        )
    unknown = [t for t in budget_terms if t not in BUDGET_TERMS]
    if unknown:
        problems.append(
            f"unknown budget_term {unknown}; expected one of {BUDGET_TERMS}"
        )

    regions = ds["source_region"].values.tolist()
    if not regions:
        problems.append("source_region is empty")
    elif not all(isinstance(r, str) and r for r in regions):
        problems.append(f"source_region values must be non-empty strings: {regions}")
    elif len(set(regions)) != len(regions):
        problems.append(f"source_region has repeated values: {regions}")

    sample = ds["sample"].values
    if not np.issubdtype(sample.dtype, np.integer) or not np.array_equal(
        sample, np.arange(sample.size)
    ):
        problems.append(
            f"sample must be the integers 0 to {sample.size - 1} in order; got "
            f"{_preview(sample)}"
        )

    year = ds["year"].values
    if not np.issubdtype(year.dtype, np.integer):
        problems.append(f"year must be integers; got {year.dtype}")
    elif year.size > 1 and not (np.diff(year) > 0).all():
        problems.append(f"year must be unique and increasing; got {_preview(year)}")

    return problems + _attr_problems(ds)


def validate_gmsl(ds: xr.Dataset) -> None:
    """
    Raise GMSLFormatError, listing every problem, if `ds` doesn't follow the
    GMSL format. Call it in your module's tests on each GMSL output. It is meant
    for your own output, not for files read from other modules, which may use a
    later minor version of the format.
    """
    problems = gmsl_problems(ds)
    if problems:
        raise GMSLFormatError(
            "Dataset doesn't follow the FACTS GMSL format:\n- " + "\n- ".join(problems)
        )


def write_gmsl(ds: xr.Dataset, path: str | Path) -> None:
    """
    Check `ds` against the GMSL format, then write it to a NetCDF4 file as
    float64 with compression. An existing file is overwritten.

    Raises
    ------
    GMSLFormatError
        If `ds` doesn't follow the format. Nothing is written.
    """
    validate_gmsl(ds)
    ds.to_netcdf(
        path,
        engine="netcdf4",
        encoding={GMSL_VARIABLE: {"dtype": "f8", "zlib": True, "complevel": 4}},
    )


def _attr_problems(ds: xr.Dataset) -> list[str]:
    problems = [
        f"missing global attribute '{a}'" for a in REQUIRED_ATTRS if a not in ds.attrs
    ]
    for name in ("module", "scenario"):
        if name in ds.attrs and not (
            isinstance(ds.attrs[name], str) and ds.attrs[name]
        ):
            problems.append(
                f"'{name}' must be a non-empty string; got {ds.attrs[name]!r}"
            )
    if "baseyear" in ds.attrs and not _is_integer(ds.attrs["baseyear"]):
        problems.append(f"'baseyear' must be an integer; got {ds.attrs['baseyear']!r}")
    if LAYOUT_VERSION_ATTR in ds.attrs:
        found = str(ds.attrs[LAYOUT_VERSION_ATTR])
        if _major(found) != _major(GMSL_LAYOUT_VERSION):
            problems.append(
                f"'{LAYOUT_VERSION_ATTR}' is {found!r}; this file checks version "
                f"{GMSL_LAYOUT_VERSION} (major version {_major(GMSL_LAYOUT_VERSION)})"
            )
    return problems


def _is_integer(value) -> bool:
    # NetCDF returns integer attributes as numpy scalars; a bool is not a year.
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _major(layout_version: str) -> str:
    return layout_version.split(".")[0]


def _preview(values: np.ndarray) -> str:
    values = values.tolist()
    return (
        str(values)
        if len(values) <= 6
        else f"[{values[0]}, {values[1]}, ..., {values[-1]}]"
    )
