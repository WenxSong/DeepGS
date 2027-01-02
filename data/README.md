# Datasets

```text
data/
├── synthetic/
│   ├── heat_demo/          # one profile: metadata.yaml, observations.npz, observations.csv
│   └── scenario_demo/      # rainfall scenarios of one column: metadata.yaml, scenarios.npz
└── real/                   # instructions and template for observations
```

Each dataset is a folder with `metadata.yaml` and one observations file. Time is in **days**, depth in **metres, positive downward**, and water content is a **volume fraction**. The [data format](../docs/data_format.md) describes all fields.

Check a dataset, then point `data.path` in your configuration to the observations **file** inside it:

```bash
soilwadi validate-data data/synthetic/heat_demo
```

- [Synthetic datasets](synthetic/README.md)
- [Real observations](real/README.md)

Validation checks the format, not the quality of the data. The category (synthetic or real) does not influence the method, the soil type or the equation.
