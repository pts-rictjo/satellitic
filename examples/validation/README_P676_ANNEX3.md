# Reduced Stockholm P.676 / Annex 3 campaign

## 1. Extract a regional field tile

With the official P.835-7 Part 13 annual maps extracted and `pyitu` installed,
run from the pyitu checkout:

```bash
python tools/extract_p835_annex3_region.py \
  --source-dir /path/to/Part13 \
  --output-dir /path/to/stockholm-annex3-tile \
  --latitude 50 70 --longitude 0 35 --margin 1.0 \
  --period annual \
  --zip-output /path/to/stockholm-annex3-tile.zip
```

The extraction utility memory-maps the global source files and writes only the
regional tile. The suggested bounds deliberately include a broad margin around
Stockholm to accommodate low-elevation ray footprints and regional interpolation.

## 2. Run the reduced campaign from satellitic

With both `satellitic` and `pyitu` installed in the same environment:

```bash
python examples/validation/run_p676_clear_sky_campaign.py \
  --config examples/validation/p676_stockholm_reduced.json \
  --atmosphere-tile /path/to/stockholm-annex3-tile \
  --output results/p676-stockholm-annex3.json \
  --backend numpy
```

Alternatively, pass `--atmosphere-dir` and the official global Part directory.
The two source options are mutually exclusive. The prepared-tile loader checks
that the tile covers the requested campaign footprint and fails explicitly if
it does not.

## 3. Campaign matrix

- Station: Stockholm (59.33 N, 18.07 E)
- Azimuths: 0, 90, 180, 270 degrees
- Elevations: 10, 30, 90 degrees
- Frequencies: 10, 22.235, 60 GHz
- Segment counts: 16, 32, 64, 128, 256, 512

This gives 12 geometry paths and 3 frequency cases. The campaign reports the
resolved common vertical coverage of the regional field; it does not extrapolate
above the highest common Annex 3 altitude.
