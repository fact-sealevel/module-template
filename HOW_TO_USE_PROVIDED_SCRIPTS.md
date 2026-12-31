# How to use the provided scripts

This template comes with a few Python scripts so that every FACTS2 module reads and writes projections the same way. This page explains what each one is for, which ones to edit, and how to use them together in your own module.

**In short: add your own code to `io.py`. Don't edit `facts_gmsl.py`.**

| Script | What it does | Edit it? |
|---|---|---|
| [`io.py`](src/module_template/io.py) | Reads and writes files | **Yes.** Add functions for your module's own data |
| [`facts_gmsl.py`](src/module_template/facts_gmsl.py) | Defines the FACTS format for global mean sea-level (GMSL) projections: builds and checks datasets | **No.** Replace it when a new version is released |
| [`core.py`](src/module_template/core.py) | Empty starting point for your module's science: data preparation, calculations and sampling | **Yes** |
| [`service.py`](src/module_template/service.py) | Empty starting point for the steps that connect everything: read inputs, run your model, write outputs | **Yes** |
| [`cli.py`](src/module_template/cli.py) | Empty starting point for your command line interface | **Yes.** Define a `main` function here; `pyproject.toml` runs it |

`facts_gmsl.py` is the same in every module, which is what lets FACTS combine their results. Anything specific to your module, such as its name or regions, is passed in as an argument. If the format doesn't fit your module, please [open an issue](https://github.com/fact-sealevel/module-template/issues) instead of changing your copy.

## Set up your copy

1. Rename `src/module_template/` to your package's name, for example `src/my_module/`.
2. In `pyproject.toml`, update the project name and the `[project.scripts]` entry.
3. In `tests/`, change `module_template` to your package's name in the import lines.

## Write GMSL projections

Your model produces an array that represents a distribution of projected sea-level change, `make_gmsl_ds` puts the projections into an `xr.Dataset` that follows the FACTS format, and `io.py` writes the file.

This code belongs in `service.py`. Your model itself goes in `core.py`, and `main` in `cli.py` reads the command line options and calls `run_projections`.

```python
# service.py
from . import io
from .core import run_my_model  # your code
from .facts_gmsl import make_gmsl_ds


def run_projections(climate_file, scenario, output_gslr_file):
    climate = io.read_climate(climate_file)
    result = run_my_model(climate)  # a DataArray of sea-level change in mm

    # Put the dimensions in the order make_gmsl_ds expects: sample, then year
    result = result.transpose("samples", "years")

    ds = make_gmsl_ds(
        result.values,
        result["years"].values,
        scenario=scenario,
        baseyear=2005,
        budget_term="icesheets",
        source_region="wais",
        module_name="my-module",
    )
    io.write_gmsl_projections(ds, output_gslr_file)
```

Things to know:

- **Units are mm**, relative to `baseyear`. Convert before calling `make_gmsl_ds`.
- **Dimension names differ.** Climate files use `samples` and `years`; GMSL files use `sample` and `year`. `make_gmsl_ds` sets the GMSL names for you. Climate dimension names will be updated in a future release.
- **Check the dimension order.** `make_gmsl_ds` can't detect swapped dimensions if you have as many samples as years, so transpose by name as above.
- **Pass `module_name` exactly as `name` in `pyproject.toml`**, for example `"my-module"`, not the package folder name `my_module`. It becomes the `module` attribute, and `make_gmsl_ds` uses it to look up your module's version for the `source` attribute. If the name doesn't match an installed package, the version is left out without a warning.
- **One budget term per file.** The allowed values are listed in `BUDGET_TERMS` in `facts_gmsl.py`.
- **For several regions**, pass a list as `source_region` and an array shaped (sample, year, region). You choose the region names, but they must match the keys in your module's fingerprint map.
- **Invalid data isn't written.** You get a `GMSLFormatError` listing everything to fix.
- **Always write GMSL files with `io.write_gmsl_projections`**, not xarray's `to_netcdf`, which skips the check.

## Test your output

In `tests/test_facts_gmsl.py`, replace the skipped `test_your_module_output` with a test that runs your module and checks each GMSL file it writes:

```python
ds = io.read_gmsl_projections(path)
validate_gmsl(ds)
```

Reading a file doesn't check it, so the `validate_gmsl` call matters. Only use `validate_gmsl` on your own module's output: files from other modules may use a newer version of the format.

A complete test that runs a module with a Click CLI:

```python
from click.testing import CliRunner

from my_module import io
from my_module.cli import main


def test_your_module_output(tmp_path):
    out = tmp_path / "gslr.nc"
    result = CliRunner().invoke(
        main,
        [
            "--nsamps=10",
            "--rng-seed=1234",
            # add your module's other options here
            f"--output-gslr-file={out}",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    ds = io.read_gmsl_projections(out)
    validate_gmsl(ds)
```

Add the imports your test needs at the top of the file, next to the `facts_gmsl` import. If your module doesn't use the template's `io.py`, open the file with `xr.open_dataset(out)` instead.

The template's GitHub workflow runs `uv run pytest` on every push and pull request to `main`, once the workflows are moved into `.github/workflows/`.

## Check that your results didn't change

Switching to `facts_gmsl.py` should change your output files, not your projections. To check:

1. **Before changing any code**, run your module with fixed inputs and a fixed seed, using a few samples but every region and year. Run it twice: if the values differ between runs, a comparison won't mean anything, so fix that first.
2. Save the output in `tests/snapshots/`, with a note of the command, seed and git commit. Never regenerate it from the new code to make a test pass.
3. Add a test that runs the new code with the same inputs and seed. The files themselves will differ (layout, attributes, dtype, timestamp), so compare only the years and values:

```python
from pathlib import Path

import numpy as np
import xarray as xr

SNAPSHOT = Path(__file__).parent / "snapshots" / "gslr.nc"


def test_results_match_snapshot(tmp_path):
    new_path = tmp_path / "gslr.nc"
    # Run your module here, writing to new_path, as in test_your_module_output

    old = xr.open_dataset(SNAPSHOT)["sea_level_change"]
    new = xr.open_dataset(new_path)["sea_level_change"]

    # This snapshot uses the legacy layout (samples, years, locations)
    old = old.squeeze("locations").transpose("samples", "years")
    # If it was in metres: old = old * 1000

    # One region. For several, pick each with new.sel(source_region=...)
    new = new.squeeze(["budget_term", "source_region"]).transpose("sample", "year")

    np.testing.assert_array_equal(new["year"].values, old["years"].values)
    np.testing.assert_array_equal(new.values.astype(old.dtype), old.values)
```

Samples are compared in order, and the test fails if the number of samples or years differs.

Require exact equality: don't add a tolerance. If a difference appears, find its cause before accepting it. Rounding from a unit conversion is a possible harmless cause.

## What changes in your output files

Compared with a file your module wrote before, a GMSL file written by `facts_gmsl.py`:

- has dimensions `(sample, year, budget_term, source_region)` and stores `sea_level_change` as float64, compressed;
- gains the global attributes `module` and `facts_gmsl_layout_version`;
- keeps only the global attributes `make_gmsl_ds` sets (`title`, `source`, `history`, `module`, `scenario`, `baseyear`, `facts_gmsl_layout_version`). Any others your module wrote, such as `Conventions`, are dropped.

Tell anyone who reads your module's files directly. In a FACTS experiment, files are read by grd-fingerprint, which reads this format and not the older one.

## Add your own functions to `io.py`

Put functions that read your module's input data, or write any extra outputs, at the end of `io.py`:

```python
def read_ice_sheet_parameters(path: str | Path) -> xr.Dataset:
    """Read the fitted ice sheet parameters."""
    return xr.open_dataset(path)
```

Keep the science in `core.py`, and leave GMSL units, attributes and compression to `facts_gmsl.py`.

`io.py` also has functions for relative sea-level (RSL) projections. They read and write files without checking them.

> **Known issue:** `write_climate_step_projections` currently fails with a `TypeError`. If you are writing a climate module, please check with the FACTS team before relying on it.

## Update to a new version of the format

When changes are made to the central `facts_gmsl.py` that is maintained by the FACTS team, it will be broadcast in various channels such as GitHub and Slack. It is then the responsibility of module authors to replace the older version of `facts_gmsl.py` in their module repositories with the new one stored here in module-template. Here are the steps for updating the `facts_gmsl.py` used in your module: 

Copy the files from the `main` branch of [module-template](https://github.com/fact-sealevel/module-template). To see which version of the format a copy implements, look at `GMSL_LAYOUT_VERSION` near the top of `facts_gmsl.py`.

1. Replace your `facts_gmsl.py` with the new one.
2. Bring the changes in `tests/test_facts_gmsl.py` into your copy, keeping your imports and your own output test.
3. Run `uv run pytest`.

## Already have a module?

These steps switch an existing module's GMSL output to the FACTS format without changing its results.

Copy the files from the `main` branch of [module-template](https://github.com/fact-sealevel/module-template). To see which version of the format a copy implements, look at `GMSL_LAYOUT_VERSION` near the top of `facts_gmsl.py`.

1. **Find your GMSL code.** Note where your module builds GMSL datasets, where it writes them, and anything that reads them back, such as an RSL or fingerprinting step. Note the current units, dtype and dimension order: you'll need them in steps 6 and 9.
2. **Choose your labels.** Pick a `budget_term` from `BUDGET_TERMS`, and `source_region` labels for your regions. If your module has no fingerprint map yet, use `"global"` for a contribution that isn't split into regions, and match the labels to the map's keys when you add one.
3. **Take a snapshot of your current output**, before changing any code. See [Check that your results didn't change](#check-that-your-results-didnt-change).
4. **Copy the files.** Copy `facts_gmsl.py` into your package unchanged, and `tests/test_facts_gmsl.py` into a `tests/` folder (create it if you don't have one). In the test file, change `module_template` to your package's name in the import line.
5. **Add dependencies.** `facts_gmsl.py` needs `numpy`, `xarray` and `netcdf4`, and Python 3.11 or later; the tests need `pytest`. Add any that are missing:

   ```shell
   uv add numpy xarray netcdf4
   uv add --dev pytest
   ```

   Then check `git diff uv.lock` for version changes to packages you already had: an upgrade could change your results.
6. **Build each output with `make_gmsl_ds`**, as in [Write GMSL projections](#write-gmsl-projections). Convert to mm and transpose by dimension name first. Write one budget term per file.
7. **Write with `write_gmsl`.** If your module has its own `io.py`, keep it and call `write_gmsl` from its GMSL writer. Otherwise call `write_gmsl` directly. Don't write GMSL files with `to_netcdf`.
8. **Remove what's no longer used**, such as your old function that built the GMSL dataset, and update any code that reads your GMSL files in the old layout.
9. **Test.** Replace the skipped test in `tests/test_facts_gmsl.py` (see [Test your output](#test-your-output)), add a snapshot test, then run `uv run pytest`.
10. **Record it in your changelog**, including the changes to your output files listed in [What changes in your output files](#what-changes-in-your-output-files).

For full details of the file formats, see [FACTS Output Types](https://fact-sealevel.github.io/module_contributor_docs/facts_projection_objects/).
