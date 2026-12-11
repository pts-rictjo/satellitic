from satellitic_local import (
    load_solar_system,
    validate_solar_system,
)

epoch_tdb_jd = 2460000.5

solar = load_solar_system(
    epoch_tdb_jd=epoch_tdb_jd,
)

report = validate_solar_system(
    solar,
    output_dir="solar_system_validation_100",
    duration_days=100,
    output_interval_days=1,
    timestep_seconds=(300, 150, 75),
)


print(report["report_path"])
