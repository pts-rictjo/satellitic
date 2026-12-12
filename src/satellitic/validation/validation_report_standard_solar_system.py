from satellitic import (
    load_solar_system,
    validate_solar_system,
)

epoch_tdb_jd = 2460000.5

solar = load_solar_system(
    epoch_tdb_jd=epoch_tdb_jd,
)

report = validate_solar_system(
    solar,
    output_dir="solar_system_validation_1000",
    duration_days=1000,
    output_interval_days=2,
    timestep_seconds=(300, 150, 75),
)


print(report["report_path"])
