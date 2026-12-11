import pandas as pd
from pathlib import Path

from analytics.threshold_detector import (
    detect_threshold_breaches,
    identify_breach_events
)


def run_threshold_experiment(
    str_FilePath: str,
    str_SensorName: str
) -> None:

    # Load synthetic sensor data
    df_SensorData: pd.DataFrame = pd.read_excel(
        str_FilePath,
        sheet_name="Sensor_Data"
    )

    # Establish timestamps as the index
    df_SensorData["DateTime"] = pd.to_datetime(
        df_SensorData["DateTime"]
    )

    df_SensorData = df_SensorData.set_index("DateTime")

    ser_Temperatures: pd.Series = df_SensorData[str_SensorName]

    lst_Thresholds: list[float] = [
        32.0, 35.0, 38.0, 40.0
    ]

    print("========== OPERATIONAL THRESHOLD ANALYSIS ==========")
    print(f"Sensor: {str_SensorName}")
    print(f"Total readings: {len(ser_Temperatures)}")
    print(f"Maximum temperature: {ser_Temperatures.max():.3f}°C")

    for flt_Threshold in lst_Thresholds:

        df_Events: pd.DataFrame = identify_breach_events(
            ser_Temperatures,
            flt_Threshold
        )

        ser_Breaches: pd.Series = detect_threshold_breaches(
            ser_Temperatures,
            flt_Threshold
        )

        int_FlaggedReadings: int = int(ser_Breaches.sum())
        int_EventCount: int = len(df_Events)

        print(f"\nThreshold: {flt_Threshold}°C")
        print(f"Flagged readings: {int_FlaggedReadings}")
        print(f"Breach events: {int_EventCount}")

        if not df_Events.empty:
            print(df_Events.to_string(index=False))


if __name__ == "__main__":

    run_threshold_experiment(
        str(Path(__file__).resolve().parent.parent
                    / "data"
                    / "Synthetic_Data_Generation.xlsx"),
        "Sensor 1"
    )