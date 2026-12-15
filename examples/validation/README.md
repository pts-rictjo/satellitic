# Validation examples

## Running the P.676 clear-sky campaign

The runner resolves its default campaign JSON relative to the satellitic source
checkout, not the current working directory. It can also explicitly select the
package tree to test (source checkout, package directory, or site-packages):

```bash
python /path/to/satellitic/examples/validation/run_p676_clear_sky_campaign.py \
  --satellitic-dir /path/to/satellitic \
  --atmosphere-dir /data/p835-annex3/annual \
  --period annual --output results/p676-clear-sky.json --backend numpy
```

`--satellitic-dir` can also be supplied through `SATELLITIC_DIR`. If omitted,
the runner selects the checkout containing the script. `--config` can override
the bundled `p676_clear_sky_campaign.json`; an explicitly supplied relative
config path is interpreted relative to the current working directory.

The atmospheric coverage error reports the first uncovered ray coordinates and
altitudes plus the loaded tile's coordinate/altitude bounds. If the altitude is
inside the tile but some vertical levels are missing, use a pyitu release whose
interpolator filters missing altitude/value pairs rather than rejecting an
entire column. Do not mask the failed ray segments or silently extrapolate.
