"""Run the clear-sky P.676 campaign against P.835-7 Annex 3 ERA5 maps.

Example:
  python examples/validation/run_p676_clear_sky_campaign.py \
      --atmosphere-dir /data/p835-annex3/annual \
      --output results/p676-clear-sky.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from pyitu.atmosphere import ERA5Annex3Source
from pyitu.atmosphere.cache import load_tile
from satellitic.analysis import (P676CampaignConfig, run_p676_clear_sky_campaign,
                                 run_p835_standard_profile_reference_suite)


class PreparedTileSource:
    """Expose a prepared pyitu field tile through the regional source contract."""
    def __init__(self, path):
        self.field = load_tile(path)

    def metadata(self):
        return self.field.metadata

    def load_region(self, latitude_bounds, longitude_bounds, *, margin_deg=0.25):
        lat0, lat1 = latitude_bounds[0] - margin_deg, latitude_bounds[1] + margin_deg
        lon0, lon1 = longitude_bounds[0] - margin_deg, longitude_bounds[1] + margin_deg
        eps = 1e-9
        if (lat0 < float(self.field.latitudes_deg[0]) - eps or
                lat1 > float(self.field.latitudes_deg[-1]) + eps or
                lon0 < float(self.field.longitudes_deg[0]) - eps or
                lon1 > float(self.field.longitudes_deg[-1]) + eps):
            raise ValueError(
                "Prepared atmosphere tile does not cover requested campaign footprint "
                f"(lat {lat0:.3f}..{lat1:.3f}, lon {lon0:.3f}..{lon1:.3f}); "
                "extract a larger tile with tools/extract_p835_annex3_region.py"
            )
        return self.field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="examples/validation/p676_clear_sky_campaign.json")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--atmosphere-dir", help="Official global Part directory containing P.bin, T.bin, WV.bin and Z.bin")
    source_group.add_argument("--atmosphere-tile", help="Prepared pyitu regional tile directory (from extraction utility)")
    parser.add_argument("--period", default="annual")
    parser.add_argument("--output", default="results/p676-clear-sky-campaign.json")
    parser.add_argument("--backend", choices=("numpy", "jax"), default="numpy")
    parser.add_argument("--independent-reference", action="store_true",
                        help="also run matched P.835-7 Annex 1 vs ITU-Rpy P.676-13 cases (requires itur)")
    args = parser.parse_args()
    config = P676CampaignConfig.from_json(args.config)
    source = (ERA5Annex3Source(args.atmosphere_dir, period=args.period) if args.atmosphere_dir
              else PreparedTileSource(args.atmosphere_tile))
    report = run_p676_clear_sky_campaign(config, source, output_path=args.output, backend=args.backend)
    if args.independent_reference:
        reference = run_p835_standard_profile_reference_suite()
        report["independent_reference"] = reference
        report["summary"]["overall_passed"] = (
            report["summary"]["engineering_checks_passed"] and reference["all_passed"]
        )
        report["summary"]["overall_status"] = (
            "complete_passed" if report["summary"]["overall_passed"] else "complete_failed"
        )
        Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Report: {Path(args.output).resolve()}")
    print(f"Geometry passed: {report['summary']['geometry_passed']}")
    print(f"Converged: {report['summary']['converged_frequency_cases']}/{report['summary']['total_frequency_cases']}")
    print(f"Engineering checks passed: {report['summary']['engineering_checks_passed']}")
    print(f"Overall status: {report['summary']['overall_status']}")
    return 0 if report["summary"].get("overall_passed", report["summary"]["engineering_checks_passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
