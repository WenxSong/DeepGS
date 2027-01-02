# Directory layout

```text
SoilWaDi/
├── src/soilwadi/        # Package code and configuration templates
├── configs/             # Example configurations
├── examples/            # Generators of the demonstration datasets, converter for soil-column records
├── data/
│   ├── synthetic/       # Demonstration datasets
│   └── real/            # Measured datasets: instructions and template; local cases are excluded from Git
├── benchmarks/          # Diagnostic and evaluation scripts
├── tests/
├── docs/                # Documentation; figures in docs/images/
└── intermediate/        # Local files; excluded from Git and from the packages
    ├── data/            # Research simulations
    ├── data_imports/    # Original files of imported measurements
    ├── runs/            # Run outputs
    ├── releases/        # Built packages; the newest in current/
    ├── doc_figures/     # Scripts that draw the figures in docs/images/
    ├── references/      # Original code and papers
    ├── planning/        # Design notes
    └── history/         # Earlier reports
```

**Outputs.** Results are written to `intermediate/runs/<configuration name>/` unless another folder is specified with `--output`.

**Packages.** `python -m build --outdir intermediate/releases/current` builds the wheel and the source distribution. The source distribution contains the code, tests, documentation, example configurations and the two demonstration datasets.

**Research data.** Some configurations and tests require [data that are not distributed](data_provenance.md). Tests that depend on these data are skipped when the data are absent.
