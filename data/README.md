# Datasets

```text
data/
├── synthetic/
│   ├── heat_demo/          # one profile: metadata.yaml, observations.npz, observations.csv
│   └── scenario_demo/      # rainfall scenarios of one column: metadata.yaml, scenarios.npz
└── real/                   # instructions and metadata template for measured datasets
```

Each dataset is a folder with `metadata.yaml` and one observations file. Time is given in **days**, depth in **metres, positive downward**, and volumetric water content as a **fraction** (m³ m⁻³). The [data format](../docs/data_format.md) describes all fields.

Validate a dataset, then set `data.path` in the configuration to the observations **file** inside it:

```bash
soilwadi validate-data data/synthetic/heat_demo
```

- [Synthetic datasets](synthetic/README.md)
- [Measured datasets](real/README.md)

Validation checks the format and does not assess the quality of the data. The category (synthetic or real) has no influence on the method, the soil type or the equation.
