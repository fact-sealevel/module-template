# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `facts_gmsl.py`: builds, checks and writes GMSL projections in the FACTS GMSL format, layout version 1.0 (`make_gmsl_ds`, `validate_gmsl`, `write_gmsl`). Modules copy it unchanged.
- `tests/test_facts_gmsl.py`, with an example test for checking a module's own GMSL output.
- `HOW_TO_USE_PROVIDED_SCRIPTS.md`: how to use `io.py` and `facts_gmsl.py` in a new module, how to adapt an existing module and check that its results are unchanged, and what changes in its output files.
- `tests/test_io.py`, covering the GMSL functions in `io.py`.
- `just test`, also run by `just validate`.

### Changed
- `io.write_gmsl_projections` checks the dataset against the GMSL format and writes float64 with compression, instead of writing it unchanged.
- `io.py` imports `facts_gmsl` relatively, so the import still works when the package is renamed.
- Declare the `numpy`, `xarray` and `netcdf4` dependencies, which `io.py` already needed, and `pytest` and `ruff` as dev dependencies.
- The Python package workflow (inactive by default) runs `pytest`.
