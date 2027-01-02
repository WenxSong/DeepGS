# Real observations

## Add your own observations

1. Create a folder with your observations file, `observations.npz` or `observations.csv`, in the [common format](../../docs/data_format.md).
2. Copy [metadata.example.yaml](metadata.example.yaml) into it as `metadata.yaml` and replace every placeholder, including the license.
3. Check the folder:

   ```bash
   soilwadi validate-data data/real/your_dataset
   ```

- Convert dates to elapsed days, and record the actual start and timezone in the metadata.
- Deal with duplicate times, missing values and incomplete sensors before importing. The tool neither interpolates nor fills with zeros. Record what you excluded, averaged or filled in `details`, and keep the original files.
- Git ignores all datasets in this folder, so nothing is published by accident.

A sensor table without a time column can be converted if you know its sampling interval:

```bash
python examples/convert_soil_column.py RAW.csv --output-dir data/real/your_dataset --minutes-per-row 1
```

## Soil-column records on the author's computer

Six records are available locally. They are not distributed because their license has not been set.

| Case | Material | Process |
|---|---|---|
| `loamy_sand_drying` | Loamy sand | Drying |
| `loamy_sand_wetting` | Loamy sand | Wetting |
| `loamy_sand_wetting_and_drying` | Loamy sand | Wetting and drying |
| `sand_drying` | Sand | Drying |
| `sand_wetting` | Sand | Wetting |
| `sand_wetting_and_drying` | Sand | Wetting and drying |

Each record has 251 rows, one per minute, and five sensors at 0.05, 0.25, 0.45, 0.65 and 0.85 m. Time starts at the first row, because the clock time is unknown. The water contents are unchanged from the original files, whose hashes are in the metadata. `configs/real_column.yaml` runs one of them as a short check, not as an accuracy test.
