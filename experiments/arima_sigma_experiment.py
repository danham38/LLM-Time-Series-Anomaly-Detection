from pathlib import Path
from typing import Optional

import pandas as pd

from analytics.arima_sensor_detection_method import (
    load_sensor_data,
    fit_arima_model,
    estimate_error_threshold,
    forecast_one_step_ahead,
    load_sensor_events,
    evaluate_arima_events
)


def run_arima_experiment() -> None:

    # ==========================================
    # EXPERIMENT CONFIGURATION
    # ==========================================

    pth_Dataset: Path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "Synthetic_Data_Generation.xlsx"
    )

    str_SensorName: str = "Sensor 1"

    int_TrainingReadings: int = 288

    lst_ThresholdConfigurations: list[
        tuple[str, Optional[int], float]
    ] = [
        ("Fixed", None, 3.0),
        ("Fixed", None, 2.5),
        ("Fixed", None, 2.0),
        ("Rolling", 864, 3.0),
        ("Rolling", 864, 2.5),
        ("Rolling", 864, 2.0)
    ]

    tpl_ArimaOrder: tuple[int, int, int] = (1, 1, 0)

    int_WarmupReadings: int = 20
    #flt_SigmaMultiplier: float = 3.0

    # ==========================================
    # LOAD SENSOR DATA AND GROUND TRUTH
    # ==========================================

    df_SensorData: pd.DataFrame = load_sensor_data(
        pth_Dataset,
        str_SensorName
    )

    ser_Temperatures: pd.Series = (
        df_SensorData[str_SensorName]
    )

    ser_Timestamps: pd.Series = df_SensorData["DateTime"]

    df_SensorEvents: pd.DataFrame = load_sensor_events(
        pth_Dataset,
        str_SensorName
    )

    if ser_Temperatures.isna().any():
        raise ValueError("Missing readings are not supported.")

    # Allow the longest rolling window to accumulate past test residuals.
    int_MaxWindow: int = 864
    int_EvaluationStartPosition: int = (
        int_TrainingReadings + int_MaxWindow
    )

    if int_EvaluationStartPosition >= len(ser_Temperatures):
        raise ValueError("Insufficient evaluation data.")

    ts_EvaluationStart: pd.Timestamp = (
        ser_Timestamps.iloc[int_EvaluationStartPosition]
    )

    # ==========================================
    # RUN EACH EXPERIMENTAL CONFIGURATION
    # ==========================================

    for (
            str_ThresholdType,
            int_ThresholdWindow,
            flt_SigmaMultiplier
    ) in lst_ThresholdConfigurations:

        ser_TrainingTemperatures: pd.Series = (
            ser_Temperatures.iloc[:int_TrainingReadings]
        )

        ser_TestTemperatures: pd.Series = (
            ser_Temperatures.iloc[int_TrainingReadings:]
        )

        # Verify that training contains no injected anomalies
        ser_Overlaps: pd.Series = (
            (
                df_SensorEvents["start"]
                <= ser_Timestamps.iloc[int_TrainingReadings - 1]
            )
            & (
                df_SensorEvents["end"]
                >= ser_Timestamps.iloc[0]
            )
        )

        if ser_Overlaps.any():
            raise ValueError(
                "Training contains injected anomalies."
            )

        # ==========================================
        # FIT ARIMA MODEL
        # ==========================================

        obj_FittedModel = fit_arima_model(
            ser_TrainingTemperatures,
            tpl_ArimaOrder
        )

        # Estimate forecast-error threshold
        (
            flt_ErrorMean,
            flt_ErrorStd,
            flt_ErrorThreshold
        ) = estimate_error_threshold(
            ser_TrainingTemperatures,
            obj_FittedModel,
            int_WarmupReadings,
            flt_SigmaMultiplier
        )

        # ==========================================
        # GENERATE ONE-STEP-AHEAD FORECASTS
        # ==========================================

        ser_Forecasts: pd.Series = forecast_one_step_ahead(
            obj_FittedModel,
            ser_TestTemperatures
        )

        if not ser_Forecasts.index.equals(
            ser_TestTemperatures.index
        ):
            raise ValueError("Forecast indices are misaligned.")

        # Calculate actual-minus-forecast errors
        ser_ForecastErrors: pd.Series = (
            ser_TestTemperatures - ser_Forecasts
        )

        if ser_ForecastErrors.isna().any():
            raise ValueError("Missing forecast errors.")

        # Calculate fixed or causal rolling residual thresholds.
        if str_ThresholdType == "Fixed":
            ser_ErrorThresholds: pd.Series = pd.Series(
                flt_ErrorThreshold,
                index=ser_ForecastErrors.index,
                dtype="float64"
            )

        elif str_ThresholdType == "Rolling":
            if int_ThresholdWindow is None or int_ThresholdWindow < 2:
                raise ValueError("A valid rolling window is required.")

            ser_PreviousErrors: pd.Series = ser_ForecastErrors.shift(1)

            ser_RollingErrorMean: pd.Series = (
                ser_PreviousErrors.rolling(window=int_ThresholdWindow).mean()
            )

            ser_RollingErrorStd: pd.Series = (
                ser_PreviousErrors.rolling(window=int_ThresholdWindow).std(ddof=1)
            )

            ser_ErrorThresholds = (
                ser_RollingErrorMean
                + flt_SigmaMultiplier * ser_RollingErrorStd
            )

        else:
            raise ValueError("Unknown threshold type.")

        # Only flag positive errors with an available threshold.
        ser_PositiveFlags: pd.Series = (
            ser_ForecastErrors.gt(ser_ErrorThresholds)
            & ser_ForecastErrors.gt(0)
            & ser_ErrorThresholds.notna()
        )

        # Identify transitions from normal to alarm state
        ser_NewAlarmFlags: pd.Series = (
            ser_PositiveFlags
            & ~ser_PositiveFlags.shift(fill_value=False)
        )

        # ==========================================
        # CONSTRUCT RESULTS DATAFRAME
        # ==========================================

        df_Results: pd.DataFrame = pd.DataFrame({
            "DateTime": ser_Timestamps.iloc[
                int_TrainingReadings:
            ],
            "Actual_Temperature_C": ser_TestTemperatures,
            "Forecast_Temperature_C": ser_Forecasts,
            "Forecast_Error_C": ser_ForecastErrors,
            "Positive_Anomaly_Flag": ser_PositiveFlags,
            "New_Alarm_Flag": ser_NewAlarmFlags,
            "Forecast_Error_Threshold_C": ser_ErrorThresholds
        })

        # Restrict all configurations to the same period
        df_EvaluationData: pd.DataFrame = df_Results.loc[
            df_Results["DateTime"] >= ts_EvaluationStart
        ].copy()

        if df_EvaluationData["Forecast_Error_Threshold_C"].isna().any():
            raise ValueError("Missing thresholds in evaluation period.")

        # ==========================================
        # CONSTRUCT GROUND-TRUTH LABELS
        # ==========================================

        ser_GroundTruthFlags: pd.Series = pd.Series(
            False,
            index=df_EvaluationData.index,
            dtype=bool
        )

        for _, ser_Event in df_SensorEvents.iterrows():

            ser_EventMask: pd.Series = (
                df_EvaluationData["DateTime"].between(
                    ser_Event["start"],
                    ser_Event["end"],
                    inclusive="both"
                )
            )

            ser_GroundTruthFlags.loc[ser_EventMask] = True

        ser_PredictedFlags: pd.Series = (
            df_EvaluationData["Positive_Anomaly_Flag"]
        )

        # ==========================================
        # CONFUSION MATRIX
        # ==========================================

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

        # ==========================================
        # PERFORMANCE METRICS
        # ==========================================

        flt_Precision: float = (
            int_TP / (int_TP + int_FP)
            if int_TP + int_FP > 0
            else float("nan")
        )

        flt_Recall: float = (
            int_TP / (int_TP + int_FN)
            if int_TP + int_FN > 0
            else float("nan")
        )

        flt_FalsePositiveRate: float = (
            int_FP / (int_FP + int_TN)
            if int_FP + int_TN > 0
            else float("nan")
        )

        flt_F1Score: float = (
            2 * int_TP / (2 * int_TP + int_FP + int_FN)
            if 2 * int_TP + int_FP + int_FN > 0
            else float("nan")
        )

        flt_AlarmOccupancy: float = (
            ser_PredictedFlags.mean() * 100
        )

        # ==========================================
        # EVENT-LEVEL EVALUATION
        # ==========================================

        # Evaluate events containing any flagged readings
        df_EventEvaluation: pd.DataFrame = (
            evaluate_arima_events(
                df_EvaluationData,
                df_SensorEvents
            )
        )

        # Separately evaluate fresh alarm onsets
        df_FreshAlarmData: pd.DataFrame = (
            df_EvaluationData.copy()
        )

        df_FreshAlarmData["Positive_Anomaly_Flag"] = (
            df_FreshAlarmData["New_Alarm_Flag"]
        )

        df_FreshEventEvaluation: pd.DataFrame = (
            evaluate_arima_events(
                df_FreshAlarmData,
                df_SensorEvents
            )
        )

        int_DetectedEvents: int = int(
            df_EventEvaluation["status"].eq("Detected").sum()
        )

        int_FreshDetectedEvents: int = int(
            df_FreshEventEvaluation["status"].eq("Detected").sum()
        )

        # ==========================================
        # PRINT EXPERIMENTAL RESULTS
        # ==========================================

        print("\n========== ARIMA EXPERIMENT ==========")

        print(f"Sensor: {str_SensorName}")
        print(f"Training readings: {int_TrainingReadings}")
        print(f"ARIMA order: {tpl_ArimaOrder}")
        print(f"Sigma multiplier: {flt_SigmaMultiplier}")
        print(f"Training error mean: {flt_ErrorMean:.4f}°C")
        print(f"Training error std: {flt_ErrorStd:.4f}°C")
        print(f"Threshold type: {str_ThresholdType}")
        print(f"Threshold window: {int_ThresholdWindow}")
        print(
            f"Mean error threshold: "
            f"{df_EvaluationData['Forecast_Error_Threshold_C'].mean():.4f}°C"
        )
        print(
            f"Minimum error threshold: "
            f"{df_EvaluationData['Forecast_Error_Threshold_C'].min():.4f}°C"
        )
        print(
            f"Maximum error threshold: "
            f"{df_EvaluationData['Forecast_Error_Threshold_C'].max():.4f}°C"
        )
        print(f"Evaluation start: {ts_EvaluationStart}")
        print(f"Evaluation readings: {len(df_EvaluationData)}")

        print(
            f"Flagged readings: "
            f"{int(ser_PredictedFlags.sum())}"
        )

        print(
            f"New flag episodes: "
            f"{int(df_EvaluationData['New_Alarm_Flag'].sum())}"
        )

        print(f"Alarm occupancy: {flt_AlarmOccupancy:.2f}%")

        print("\nReading-level evaluation:")

        print(f"True positives: {int_TP}")
        print(f"False positives: {int_FP}")
        print(f"True negatives: {int_TN}")
        print(f"False negatives: {int_FN}")

        print(f"Precision: {flt_Precision:.2%}")
        print(f"Recall: {flt_Recall:.2%}")
        print(f"False positive rate: {flt_FalsePositiveRate:.2%}")
        print(f"F1 score: {flt_F1Score:.4f}")

        print("\nEvent evaluation:")
        print(df_EventEvaluation.to_string(index=False))

        print(
            f"\nEvents detected: "
            f"{int_DetectedEvents}/{len(df_SensorEvents)}"
        )

        print("\nFresh alarm evaluation:")
        print(df_FreshEventEvaluation.to_string(index=False))

        print(
            f"\nFresh events detected: "
            f"{int_FreshDetectedEvents}/{len(df_SensorEvents)}"
        )


if __name__ == "__main__":
    run_arima_experiment()
