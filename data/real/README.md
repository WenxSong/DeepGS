# Measured datasets

## Adding a dataset

1. Create a folder with your observations file, `observations.npz` or `observations.csv`, in the [common format](../../docs/data_format.md).
2. Copy [metadata.example.yaml](metadata.example.yaml) into it as `metadata.yaml` and replace every placeholder, including the license.
3. Validate the folder:

   ```bash
   soilwadi validate-data data/real/your_dataset
   ```

- Convert dates to elapsed days, and record the actual start and its time zone in the metadata.
- Resolve duplicate times, missing values and incomplete sensor records before the import, because SoilWaDi neither interpolates nor imputes missing values. Document all excluded, averaged or imputed values in `details`, and keep the original files.
- All datasets in this folder are excluded from Git, which prevents accidental publication.

A sensor table without a time column can be converted if its sampling interval is known:

```bash
python examples/convert_soil_column.py RAW.csv --output-dir data/real/your_dataset --minutes-per-row 1
```

## Soil-column records on the author's computer

Six measured records are available locally. They are not distributed because their license has not been specified.

| Case | Soil texture | Process |
|---|---|---|
| `loamy_sand_drying` | Loamy sand | Drying |
| `loamy_sand_wetting` | Loamy sand | Wetting |
| `loamy_sand_wetting_and_drying` | Loamy sand | Wetting and drying |
| `sand_drying` | Sand | Drying |
| `sand_wetting` | Sand | Wetting |
| `sand_wetting_and_drying` | Sand | Wetting and drying |

Each record contains 251 measurements at intervals of one minute from five sensors at depths of 0.05, 0.25, 0.45, 0.65 and 0.85 m. Elapsed time starts at the first measurement, because the absolute time is unknown. The water contents are identical to those in the original files, whose hashes are given in the metadata. `configs/real_column.yaml` processes one record as a functional test and does not assess accuracy.
