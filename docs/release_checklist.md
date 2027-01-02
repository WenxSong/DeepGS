# Release checklist

Go through this list before publishing a version. The commands are in [updating GitHub and PyPI](github_update.md).

## Before building

- [ ] All tests pass locally, and the CPU tests pass on the repository's Actions page.
- [ ] The version number is the same in `src/soilwadi/__init__.py` and `CITATION.cff`.
- [ ] The documents describe the new version, and the checks are recorded in the [project history](history.md#checks-by-version).
- [ ] New data have a confirmed license and a `metadata.yaml` that passes `soilwadi validate-data`.

## What the packages may contain

| Include | Leave out |
|---|---|
| Code, tests, templates and example configurations | Research simulations (`th.txt`, `.npy`) |
| Documents, license and citation file | The six soil-column records |
| `heat_demo` and `scenario_demo` with their generators | Papers, logs, caches, trained models and local analyses |

## After building

- [ ] `python -m twine check --strict` passes for both files.
- [ ] The wheel works in a new environment outside the repository: `methods`, `init`, a demo run, loading a model and predicting.
- [ ] The tests pass with the installed wheel; tests that need research data are skipped.
- [ ] After uploading, `pip install soilwadi` gives the new version.

What still needs scientific testing is listed in [what has been verified](release_validation.md#not-yet-tested).
