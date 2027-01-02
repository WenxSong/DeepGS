# Release checklist

Complete this checklist before publishing a version. The commands are described in [updating GitHub and PyPI](github_update.md).

## Before building

- [ ] All tests pass locally, and the CPU tests pass on the repository's Actions page.
- [ ] The version number is the same in `src/soilwadi/__init__.py` and `CITATION.cff`.
- [ ] The documentation describes the new version, and the verification results are recorded in the [project history](history.md#checks-by-version).
- [ ] New data have a confirmed license and a `metadata.yaml` that passes `soilwadi validate-data`.

## Contents of the packages

| Included | Excluded |
|---|---|
| Code, tests, templates and example configurations | Research simulations (`th.txt`, `.npy`) |
| Documentation, license and citation file | The six soil-column records |
| `heat_demo` and `scenario_demo` with their generators | Papers, logs, caches, trained models and local analyses |

## After building

- [ ] `python -m twine check --strict` passes for both files.
- [ ] The wheel functions in a new environment outside the repository: `methods`, `init`, a demonstration run, loading of a model and prediction.
- [ ] The tests pass with the installed wheel; tests that require research data are skipped.
- [ ] After the upload, `pip install soilwadi` installs the new version.

Open questions of scientific validation are listed in [verification and validation](release_validation.md#not-yet-tested).
