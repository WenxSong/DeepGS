# Folders

```text
SoilWaDi/
├── src/soilwadi/        # Package code and configuration templates
├── configs/             # Example configurations
├── examples/            # Generators of the demonstration data, soil-column converter
├── data/
│   ├── synthetic/       # Demonstration datasets
│   └── real/            # Observations: instructions and template; local cases are ignored by Git
├── benchmarks/          # Diagnostic and evaluation scripts
├── tests/
├── docs/                # Documents; figures in docs/images/
└── intermediate/        # Everything local; never in Git or in the packages
    ├── data/            # Research simulations
    ├── data_imports/    # Original files of imported observations
    ├── runs/            # Run outputs
    ├── releases/        # Built packages; the newest in current/
    ├── doc_figures/     # Scripts that draw the figures in docs/images/
    ├── references/      # Original code and papers
    ├── planning/        # Design notes
    └── history/         # Earlier reports
```

**Outputs.** Runs are written to `intermediate/runs/<configuration name>/` unless `--output` says otherwise.

**Packages.** Build them with `python -m build --outdir intermediate/releases/current`. The source package contains the code, tests, documents, example configurations and the two demonstration datasets.

**Research data.** Some configurations and tests need [data that are not distributed](data_provenance.md). Without them, these tests are skipped and the others still run.
