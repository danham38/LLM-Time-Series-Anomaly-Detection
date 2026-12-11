from pathlib import Path
from typing import Optional

import pandas as pd

from analytics.cusum_sensor_detection_method import (
    estimate_baseline,
    calculate_upper_cusum,
    extract_alarm_intervals,
    evaluate_cusum_events
)

def calculate_rolling_cusum(
    ser_Temperatures: pd.Series,
    int_WindowSize: int,
    flt_ReferenceValue: float
) -> pd.Series:

    if int_WindowSize < 2 or len(ser_Temperatures) <= int_WindowSize:
        raise ValueError("Invalid rolling window size.")

    if ser_Temperatures.isna().any():
        raise ValueError("Missing temperatures are not supported.")

    # Calculate baseline using previous readings only
    ser_RollingMean: pd.Series = (
        ser_Temperatures.shift(1)
        .rolling(window=int_WindowSize)
        .mean()
    )

    ser_RollingStd: pd.Series = (
        ser_Temperatures.shift(1)
        .rolling(window=int_WindowSize)
        .std(ddof=1)
    )

    lst_CusumScores: list[float] = []
    flt_CurrentScore: float = 0.0

    for int_Position in range(
        int_WindowSize,
        len(ser_Temperatures)
    ):

        flt_Temperature: float = float(
            ser_Temperatures.iloc[int_Position]
        )

        flt_BaselineMean: float = float(
            ser_RollingMean.iloc[int_Position]
        )

        flt_BaselineStd: float = float(
            ser_RollingStd.iloc[int_Position]
        )

        if pd.isna(flt_BaselineStd) or flt_BaselineStd <= 0:
            raise ValueError("Invalid rolling standard deviation.")

        flt_StandardisedDeviation: float = (
            flt_Temperature - flt_BaselineMean
        ) / flt_BaselineStd

        flt_CurrentScore = max(
            0.0,
            flt_CurrentScore
            + flt_StandardisedDeviation
            - flt_ReferenceValue
        )

        lst_CusumScores.append(flt_CurrentScore)

    return pd.Series(
        lst_CusumScores,
        index=ser_Temperatures.index[int_WindowSize:],
        dtype="float64",
        name="rolling_cusum_score"
    )

def calculate_bounded_cusum(
    ser_Temperatures: pd.Series,
    flt_BaselineMean: float,
    flt_BaselineStd: float,
    flt_ReferenceValue: float,
    flt_ScoreCap: float
) -> pd.Series:

    if flt_BaselineStd <= 0:
        raise ValueError("Invalid baseline standard deviation.")

    if flt_ScoreCap <= 0:
        raise ValueError("Score cap must be positive.")

    lst_CusumScores: list[float] = []
    flt_CurrentScore: float = 0.0

    for flt_Temperature in ser_Temperatures:

        flt_StandardisedDeviation: float = (
            flt_Temperature - flt_BaselineMean
        ) / flt_BaselineStd

        flt_CurrentScore = min(
            flt_ScoreCap,
            max(
                0.0,
                flt_CurrentScore
                + flt_StandardisedDeviation
                - flt_ReferenceValue
            )
        )

        lst_CusumScores.append(flt_CurrentScore)

    return pd.Series(
        lst_CusumScores,
        index=ser_Temperatures.index,
        dtype="float64",
        name="bounded_cusum_score"
    )

def run_cusum_experiment() -> None:

    pth_Dataset: Path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "Synthetic_Data_Generation.xlsx"
    )

    df_SensorData: pd.DataFrame = pd.read_excel(
        pth_Dataset,
        sheet_name="Sensor_Data"
    )

    ser_Temperatures: pd.Series = df_SensorData["Sensor 1"]

    ser_Timestamps: pd.Series = pd.to_datetime(
        df_SensorData["DateTime"]
    )

    df_GroundTruth: pd.DataFrame = pd.read_excel(
        pth_Dataset,
        sheet_name="Ground_Truth_Spikes"
    )

    df_SensorEvents: pd.DataFrame = df_GroundTruth.loc[
        df_GroundTruth["sensor"] == "Sensor 1"
    ].copy()

    df_SensorEvents["start"] = pd.to_datetime(
        df_SensorEvents["start"]
    )

    df_SensorEvents["end"] = pd.to_datetime(
        df_SensorEvents["end"]
    )

    lst_Configurations: list[
        tuple[str, int, Optional[float], float]
    ] = [
        ("Bounded", 864, 10.0, 0.5),
        ("Bounded", 864, 10.0, 0.75),
        ("Bounded", 864, 10.0, 1.0),
        ("Bounded", 864, 10.0, 1.5)
    ]

    #flt_ReferenceValue: float = 0.5
    flt_DecisionThreshold: float = 5.0

    # Common evaluation period for both configurations
    ts_EvaluationStart: pd.Timestamp = ser_Timestamps.iloc[864]

    for (
            str_BaselineType,
            int_BaselineReadings,
            flt_ScoreCap,
            flt_ReferenceValue
    ) in lst_Configurations:
        # Validate baseline against injected anomaly labels
        ts_BaselineEnd: pd.Timestamp = ser_Timestamps.iloc[
            int_BaselineReadings - 1
        ]

        ser_Overlaps: pd.Series = (
            (df_SensorEvents["start"] <= ts_BaselineEnd)
            & (df_SensorEvents["end"] >= ser_Timestamps.iloc[0])
        )

        if ser_Overlaps.any():
            raise ValueError("Baseline contains injected anomalies.")

        # Estimate baseline
        flt_BaselineMean, flt_BaselineStd = estimate_baseline(
            ser_Temperatures,
            int_BaselineReadings
        )

        if str_BaselineType == "Fixed":

            ser_CusumScores: pd.Series = calculate_upper_cusum(
                ser_Temperatures.iloc[int_BaselineReadings:],
                flt_BaselineMean,
                flt_BaselineStd,
                flt_ReferenceValue
            )

        elif str_BaselineType == "Rolling":

            ser_CusumScores: pd.Series = calculate_rolling_cusum(
                ser_Temperatures,
                int_BaselineReadings,
                flt_ReferenceValue
            )

        elif str_BaselineType == "Bounded":

            if flt_ScoreCap is None or flt_ScoreCap <= flt_DecisionThreshold:
                raise ValueError("Score cap must exceed decision threshold.")

            ser_CusumScores: pd.Series = calculate_bounded_cusum(
                ser_Temperatures.iloc[int_BaselineReadings:],
                flt_BaselineMean,
                flt_BaselineStd,
                flt_ReferenceValue,
                flt_ScoreCap
            )

        else:
            raise ValueError("Unknown baseline type.")

        lst_AlarmIntervals: list[tuple[int, int]] = (
            extract_alarm_intervals(
                ser_CusumScores,
                flt_DecisionThreshold
            )
        )

        df_Evaluation: pd.DataFrame = evaluate_cusum_events(
            df_SensorEvents,
            ser_Timestamps,
            lst_AlarmIntervals,
            int_BaselineReadings
        )

        # Align scores with timestamps
        ser_CusumScores.index = pd.DatetimeIndex(
            ser_Timestamps.iloc[int_BaselineReadings:]
        )
        if flt_ReferenceValue == 1.5:

            print("\n========== ALARM INTERVALS ==========")

            for int_Start, int_End in lst_AlarmIntervals:
                ts_AlarmStart: pd.Timestamp = (
                    ser_CusumScores.index[int_Start]
                )

                ts_AlarmEnd: pd.Timestamp = (
                    ser_CusumScores.index[int_End]
                )

                flt_DurationMinutes: float = (
                                                     ts_AlarmEnd - ts_AlarmStart
                                             ).total_seconds() / 60

                print(
                    f"Start: {ts_AlarmStart} | "
                    f"End: {ts_AlarmEnd} | "
                    f"Duration: {flt_DurationMinutes:.0f} min"
                )

        ser_EvaluationScores: pd.Series = ser_CusumScores.loc[
            ser_CusumScores.index >= ts_EvaluationStart
        ]

        # Calculate active alarm occupancy
        flt_AlarmOccupancy: float = (
            ser_EvaluationScores.gt(flt_DecisionThreshold).mean()
            * 100
        )
        # Construct ground-truth labels for the evaluation period
        ser_GroundTruthFlags: pd.Series = pd.Series(
            False,
            index=ser_EvaluationScores.index,
            dtype=bool
        )

        for _, ser_Event in df_SensorEvents.iterrows():
            ser_EventMask: pd.Series = (
                    (ser_EvaluationScores.index >= ser_Event["start"])
                    & (ser_EvaluationScores.index <= ser_Event["end"])
            )

            ser_GroundTruthFlags.loc[ser_EventMask] = True

        # Establish predicted alarm states
        ser_PredictedFlags: pd.Series = (
            ser_EvaluationScores.gt(flt_DecisionThreshold)
        )

        # Calculate confusion matrix
        int_TP: int = int(
            (ser_PredictedFlags & ser_GroundTruthFlags).sum()
        )

        int_FP: int = int(
            (ser_PredictedFlags & ~ser_GroundTruthFlags).sum()
        )

        int_TN: int = int(
            (~ser_PredictedFlags & ~ser_GroundTruthFlags).sum()
        )

        int_FN: int = int(
            (~ser_PredictedFlags & ser_GroundTruthFlags).sum()
        )

        # Calculate reading-level evaluation metrics
        flt_Precision: float = (
            int_TP / (int_TP + int_FP)
            if int_TP + int_FP > 0 else float("nan")
        )

        flt_Recall: float = (
            int_TP / (int_TP + int_FN)
            if int_TP + int_FN > 0 else float("nan")
        )

        flt_FalsePositiveRate: float = (
            int_FP / (int_FP + int_TN)
            if int_FP + int_TN > 0 else float("nan")
        )

        flt_F1Score: float = (
            2 * int_TP / (2 * int_TP + int_FP + int_FN)
            if 2 * int_TP + int_FP + int_FN > 0
            else float("nan")
        )

        print("\n========== CUSUM EXPERIMENT ==========")
        print(f"Baseline readings: {int_BaselineReadings}")
        print(f"Baseline mean: {flt_BaselineMean:.3f}°C")
        print(f"Baseline standard deviation: {flt_BaselineStd:.3f}°C")
        print(f"Total alarm intervals: {len(lst_AlarmIntervals)}")
        print(f"Maximum score: {ser_CusumScores.max():.2f}")
        print(f"Evaluation start: {ts_EvaluationStart}")
        print(f"Alarm occupancy: {flt_AlarmOccupancy:.2f}%")

        print("\nEvent evaluation:")
        print(df_Evaluation.to_string(index=False))
        print(f"Baseline type: {str_BaselineType}")

        print("\nReading-level evaluation:")
        print(f"True positives: {int_TP}")
        print(f"False positives: {int_FP}")
        print(f"True negatives: {int_TN}")
        print(f"False negatives: {int_FN}")
        print(f"Precision: {flt_Precision:.2%}")
        print(f"Recall: {flt_Recall:.2%}")
        print(f"False positive rate: {flt_FalsePositiveRate:.2%}")
        print(f"F1 score: {flt_F1Score:.4f}")

        print(f"Score cap: {flt_ScoreCap}")

        print(f"Reference value (k): {flt_ReferenceValue}")


if __name__ == "__main__":
    run_cusum_experiment()