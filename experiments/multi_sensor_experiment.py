"""Validate frozen detector configurations across unseen sensors."""

from pathlib import Path

import pandas as pd

from experiments.combined_detector_experiment import (
    run_sensor_experiment,
)


def main() -> None:

    pth_ProjectRoot: Path = Path(__file__).resolve().parent.parent

    pth_Dataset: Path = (
        pth_ProjectRoot / "data" / "Synthetic_Data_Generation.xlsx"
    )

    (Path(__file__).resolve().parents[1] / "results/multi_sensor_validation").mkdir(parents=True, exist_ok=True)
    pth_Results: Path = (
        Path(__file__).resolve().parents[1] / "results/multi_sensor_validation"
    )

    pth_Results.mkdir(parents=True, exist_ok=True)

    lst_Metrics: list[pd.DataFrame] = []
    lst_Events: list[pd.DataFrame] = []
    lst_Failures: list[dict[str, str]] = []

    # Sensor 1 was used for parameter selection.
    for int_Sensor in range(2, 101):

        str_SensorName: str = f"Sensor {int_Sensor}"

        print(f"\nValidating {str_SensorName} ({int_Sensor - 1}/99)")

        try:
            df_Metrics, df_Events = run_sensor_experiment(
                pth_Dataset,
                str_SensorName,
                bol_Export=False,
            )

        except Exception as obj_Error:

            lst_Failures.append({
                "sensor": str_SensorName,
                "error": repr(obj_Error),
            })

            print(f"FAILED: {str_SensorName}: {obj_Error}")

        else:
            lst_Metrics.append(df_Metrics)
            lst_Events.append(df_Events)

        # Save accumulated results after each sensor.
        if lst_Metrics:

            pd.concat(
                lst_Metrics, ignore_index=True
            ).to_csv(
                pth_Results / "validation_metrics.csv",
                index=False,
            )

            pd.concat(
                lst_Events, ignore_index=True
            ).to_csv(
                pth_Results / "validation_events.csv",
                index=False,
            )

        pd.DataFrame(
            lst_Failures,
            columns=["sensor", "error"],
        ).to_csv(
            pth_Results / "validation_failures.csv",
            index=False,
        )

    print("\n========== VALIDATION SUMMARY ==========")
    print("Expected sensors: 99")
    print(f"Successful sensors: {len(lst_Metrics)}")
    print(f"Failed sensors: {len(lst_Failures)}")

    if lst_Failures:
        raise RuntimeError(
            "Validation incomplete: inspect failure log."
        )


if __name__ == "__main__":
    main()