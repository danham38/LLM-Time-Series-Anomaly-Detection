"""Compare frozen ARIMA and bounded CUSUM settings on a common time horizon."""
from pathlib import Path

import pandas as pd

from analytics.arima_sensor_detection_method import (
    load_sensor_data,
    load_sensor_events,
    fit_arima_model,
    estimate_error_threshold,
    forecast_one_step_ahead,
)
from analytics.cusum_sensor_detection_method import estimate_baseline


def calculate_bounded_cusum(
    ser_Temperatures: pd.Series,
    flt_BaselineMean: float,
    flt_BaselineStd: float,
    flt_ReferenceValue: float,
    flt_ScoreCap: float,
) -> pd.Series:
    """Reproduce the selected bounded upper-sided CUSUM recurrence."""
    lst_Scores: list[float] = []
    flt_Score: float = 0.0
    for flt_Temperature in ser_Temperatures:
        flt_Z: float = (float(flt_Temperature) - flt_BaselineMean) / flt_BaselineStd
        flt_Score = min(flt_ScoreCap, max(0.0, flt_Score + flt_Z - flt_ReferenceValue))
        lst_Scores.append(flt_Score)
    return pd.Series(lst_Scores, index=ser_Temperatures.index, dtype="float64")


def find_new_alarms(ser_Flags: pd.Series) -> pd.Series:
    """Identify false-to-true transitions, not all active readings."""
    return ser_Flags & ~ser_Flags.shift(1, fill_value=False)


def safe_ratio(int_Numerator: int, int_Denominator: int) -> float:
    return int_Numerator / int_Denominator if int_Denominator else float("nan")


def evaluate_strategy(
    df_Evaluation: pd.DataFrame,
    df_Events: pd.DataFrame,
    str_FlagColumn: str,
    str_NewAlarmColumn: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Compute reading metrics and distinguish event coverage from fresh alarms."""
    ser_Flags: pd.Series = df_Evaluation[str_FlagColumn]
    ser_Truth: pd.Series = df_Evaluation["Ground_Truth_Anomaly"]
    int_TP: int = int((ser_Flags & ser_Truth).sum())
    int_FP: int = int((ser_Flags & ~ser_Truth).sum())
    int_TN: int = int((~ser_Flags & ~ser_Truth).sum())
    int_FN: int = int((~ser_Flags & ser_Truth).sum())
    if int_TP + int_FP + int_TN + int_FN != len(df_Evaluation):
        raise ValueError("Confusion matrix does not cover every evaluation reading.")

    lst_EventResults: list[dict[str, object]] = []
    for _, ser_Event in df_Events.iterrows():
        tms_Start: pd.Timestamp = ser_Event["start"]
        tms_End: pd.Timestamp = ser_Event["end"]
        ser_InEvent: pd.Series = df_Evaluation["DateTime"].between(tms_Start, tms_End, inclusive="both")
        ser_Active: pd.Series = ser_InEvent & ser_Flags
        ser_Fresh: pd.Series = ser_InEvent & df_Evaluation[str_NewAlarmColumn]
        tms_FirstFlag = df_Evaluation.loc[ser_Active, "DateTime"].min()
        tms_FirstFresh = df_Evaluation.loc[ser_Fresh, "DateTime"].min()
        bol_ActiveAtStart: bool = bool((ser_Flags & df_Evaluation["DateTime"].eq(tms_Start)).any())
        bol_FreshAtStart: bool = bool((df_Evaluation[str_NewAlarmColumn] & df_Evaluation["DateTime"].eq(tms_Start)).any())
        bol_AlreadyActive: bool = bol_ActiveAtStart and not bol_FreshAtStart
        flt_FirstDelay: float = (tms_FirstFlag - tms_Start).total_seconds() / 60 if pd.notna(tms_FirstFlag) else float("nan")
        flt_FreshDelay: float = (tms_FirstFresh - tms_Start).total_seconds() / 60 if pd.notna(tms_FirstFresh) else float("nan")
        lst_EventResults.append({
            "strategy": str_FlagColumn,
            "event_id": ser_Event["event_id"],
            "any_flag": bool(ser_Active.any()),
            "fresh_alarm": bool(ser_Fresh.any()),
            "already_active_at_start": bol_AlreadyActive,
            "first_flag_delay_min": flt_FirstDelay,
            "fresh_delay_min": flt_FreshDelay,
        })

    df_EventResults: pd.DataFrame = pd.DataFrame(
        lst_EventResults,
        columns=[
            "strategy",
            "event_id",
            "any_flag",
            "fresh_alarm",
            "already_active_at_start",
            "first_flag_delay_min",
            "fresh_delay_min",
        ]
    )
    dict_Metrics: dict[str, object] = {
        "strategy": str_FlagColumn,
        "TP": int_TP, "FP": int_FP, "TN": int_TN, "FN": int_FN,
        "precision": safe_ratio(int_TP, int_TP + int_FP),
        "recall": safe_ratio(int_TP, int_TP + int_FN),
        "FPR": safe_ratio(int_FP, int_FP + int_TN),
        "F1": safe_ratio(2 * int_TP, 2 * int_TP + int_FP + int_FN),
        "alarm_occupancy": float(ser_Flags.mean()),
        "new_episodes": int(df_Evaluation[str_NewAlarmColumn].sum()),
        "outside_label_onsets": int((df_Evaluation[str_NewAlarmColumn] & ~ser_Truth).sum()),
        "events_covered": int(df_EventResults["any_flag"].sum()),
        "fresh_events": int(df_EventResults["fresh_alarm"].sum()),
        "mean_fresh_delay_min": float(df_EventResults["fresh_delay_min"].mean()),
    }
    return dict_Metrics, df_EventResults


def run_sensor_experiment(
    pth_Dataset: Path,
    str_SensorName: str,
    bol_Export: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    int_ArimaTraining: int = 288
    tpl_ArimaOrder: tuple[int, int, int] = (1, 1, 0)
    int_WarmupReadings: int = 20
    flt_SigmaMultiplier: float = 2.5
    int_CusumBaseline: int = 864
    flt_ReferenceValue: float = 1.5
    flt_DecisionThreshold: float = 5.0
    flt_ScoreCap: float = 10.0
    # Retain the final ARIMA experiment's evaluation horizon for comparability.
    int_EvaluationStart: int = 1152

    df_SensorData: pd.DataFrame = load_sensor_data(pth_Dataset, str_SensorName)
    df_Events: pd.DataFrame = load_sensor_events(pth_Dataset, str_SensorName)
    ser_Temperatures: pd.Series = df_SensorData[str_SensorName]
    ser_Timestamps: pd.Series = df_SensorData["DateTime"]
    if ser_Temperatures.isna().any():
        raise ValueError("Missing readings are outside this experiment's scope.")
    if len(df_SensorData) <= int_EvaluationStart:
        raise ValueError("Insufficient data for the common evaluation period.")
    if df_Events.empty:
        raise ValueError("No labelled events for selected sensor.")
    tms_EvaluationStart: pd.Timestamp = ser_Timestamps.iloc[int_EvaluationStart]
    tms_EvaluationEnd: pd.Timestamp = ser_Timestamps.iloc[-1]

    # Identify events that fall entirely within evaluation.
    ser_EligibleEvents: pd.Series = (
            df_Events["start"].ge(tms_EvaluationStart)
            & df_Events["end"].le(tms_EvaluationEnd)
    )

    # Identify events that overlap the evaluation period.
    ser_OverlappingEvents: pd.Series = (
            df_Events["end"].ge(tms_EvaluationStart)
            & df_Events["start"].le(tms_EvaluationEnd)
    )

    df_EvaluationEvents: pd.DataFrame = (
        df_Events.loc[ser_EligibleEvents].copy()
    )

    int_OutsideEvents: int = int(
        (~ser_OverlappingEvents).sum()
    )

    int_BoundaryEvents: int = int(
        (ser_OverlappingEvents & ~ser_EligibleEvents).sum()
    )

    tms_DataStart: pd.Timestamp = ser_Timestamps.iloc[0]
    tms_ArimaCalibrationEnd: pd.Timestamp = (
        ser_Timestamps.iloc[int_ArimaTraining - 1]
    )
    tms_CusumCalibrationEnd: pd.Timestamp = (
        ser_Timestamps.iloc[int_CusumBaseline - 1]
    )

    int_ArimaCalibrationEvents: int = int(
        (
                df_Events["start"].le(tms_ArimaCalibrationEnd)
                & df_Events["end"].ge(tms_DataStart)
        ).sum()
    )

    int_CusumCalibrationEvents: int = int(
        (
                df_Events["start"].le(tms_CusumCalibrationEnd)
                & df_Events["end"].ge(tms_DataStart)
        ).sum()
    )

    # 1. Selected ARIMA: fixed parameters, causal one-step forecasts.
    ser_Training: pd.Series = ser_Temperatures.iloc[:int_ArimaTraining]
    ser_ArimaTest: pd.Series = ser_Temperatures.iloc[int_ArimaTraining:]
    obj_Model = fit_arima_model(ser_Training, tpl_ArimaOrder)
    flt_ErrorMean, flt_ErrorStd, flt_ErrorThreshold = estimate_error_threshold(
        ser_Training, obj_Model, int_WarmupReadings, flt_SigmaMultiplier
    )
    ser_Forecasts: pd.Series = forecast_one_step_ahead(obj_Model, ser_ArimaTest)
    if not ser_Forecasts.index.equals(ser_ArimaTest.index):
        raise ValueError("ARIMA forecast indices are misaligned.")
    ser_Errors: pd.Series = ser_ArimaTest - ser_Forecasts
    if ser_Errors.isna().any():
        raise ValueError("Missing forecast errors.")
    ser_ArimaFlags: pd.Series = ser_Errors.gt(flt_ErrorThreshold) & ser_Errors.gt(0)
    df_Arima: pd.DataFrame = pd.DataFrame({
        "DateTime": ser_Timestamps.iloc[int_ArimaTraining:],
        "Actual_Temperature_C": ser_ArimaTest,
        "Forecast_Temperature_C": ser_Forecasts,
        "Forecast_Error_C": ser_Errors,
        "Forecast_Error_Threshold_C": flt_ErrorThreshold,
        "ARIMA_Order": str(tpl_ArimaOrder),
        "ARIMA_Flag": ser_ArimaFlags,
        "ARIMA_New_Alarm": find_new_alarms(ser_ArimaFlags),
    })

    # 2. Selected CUSUM: cap applied at each recurrence, not after calculation.
    flt_BaselineMean, flt_BaselineStd = estimate_baseline(ser_Temperatures, int_CusumBaseline)
    ser_CusumTest: pd.Series = ser_Temperatures.iloc[int_CusumBaseline:]
    ser_CusumScores: pd.Series = calculate_bounded_cusum(
        ser_CusumTest, flt_BaselineMean, flt_BaselineStd, flt_ReferenceValue, flt_ScoreCap
    )
    ser_CusumFlags: pd.Series = ser_CusumScores.gt(flt_DecisionThreshold)
    df_Cusum: pd.DataFrame = pd.DataFrame({
        "DateTime": ser_Timestamps.iloc[int_CusumBaseline:],
        "Actual_Temperature_C": ser_CusumTest,
        "CUSUM_Score": ser_CusumScores,
        "CUSUM_Threshold": flt_DecisionThreshold,
        "CUSUM_Flag": ser_CusumFlags,
        "CUSUM_New_Alarm": find_new_alarms(ser_CusumFlags),
    })

    # 3. Align by timestamp before constructing combined flags.
    df_Aligned: pd.DataFrame = df_Arima.merge(
        df_Cusum, on="DateTime", how="inner", validate="one_to_one", suffixes=("", "_CUSUM")
    ).sort_values("DateTime").reset_index(drop=True)
    if not df_Aligned["DateTime"].equals(ser_Timestamps.iloc[int_CusumBaseline:].reset_index(drop=True)):
        raise ValueError("Aligned timestamps do not match expected CUSUM horizon.")
    if not df_Aligned["Actual_Temperature_C"].eq(df_Aligned["Actual_Temperature_C_CUSUM"]).all():
        raise ValueError("Detector temperatures are inconsistent.")
    df_Aligned.drop(columns="Actual_Temperature_C_CUSUM", inplace=True)

    #KEY LOGIC

    df_Aligned["OR_Flag"] = df_Aligned["ARIMA_Flag"] | df_Aligned["CUSUM_Flag"]
    df_Aligned["AND_Flag"] = df_Aligned["ARIMA_Flag"] & df_Aligned["CUSUM_Flag"]


    # Calculate transitions before trimming the evaluation period.
    df_Aligned["OR_New_Alarm"] = find_new_alarms(df_Aligned["OR_Flag"])
    df_Aligned["AND_New_Alarm"] = find_new_alarms(df_Aligned["AND_Flag"])
    df_Evaluation: pd.DataFrame = df_Aligned.loc[df_Aligned["DateTime"].ge(tms_EvaluationStart)].copy()
    df_Evaluation["Ground_Truth_Anomaly"] = False
    for _, ser_Event in df_Events.iterrows():
        ser_Mask: pd.Series = df_Evaluation["DateTime"].between(ser_Event["start"], ser_Event["end"], inclusive="both")
        df_Evaluation.loc[ser_Mask, "Ground_Truth_Anomaly"] = True

    # 4. Evaluate all four strategies against identical labels.
    lst_Metrics: list[dict[str, object]] = []
    lst_EventTables: list[pd.DataFrame] = []
    for str_Strategy in ["ARIMA", "CUSUM", "OR", "AND"]:
        dict_Metrics, df_EventResults = evaluate_strategy(
            df_Evaluation,
            df_EvaluationEvents,
            f"{str_Strategy}_Flag",
            f"{str_Strategy}_New_Alarm"
        )
        dict_Metrics["sensor"] = str_SensorName
        dict_Metrics["total_labelled_events"] = len(df_Events)
        dict_Metrics["eligible_events"] = len(df_EvaluationEvents)
        dict_Metrics["outside_events"] = int_OutsideEvents
        dict_Metrics["boundary_events"] = int_BoundaryEvents
        dict_Metrics["arima_calibration_events"] = int_ArimaCalibrationEvents
        dict_Metrics["cusum_calibration_events"] = int_CusumCalibrationEvents

        df_EventResults["sensor"] = str_SensorName
        lst_Metrics.append(dict_Metrics)
        lst_EventTables.append(df_EventResults)
    df_Metrics: pd.DataFrame = pd.DataFrame(lst_Metrics)
    df_AllEvents: pd.DataFrame = pd.concat(lst_EventTables, ignore_index=True)
    print("\n========== COMBINED DETECTOR EXPERIMENT ==========")
    print(f"Sensor: {str_SensorName}")
    print(f"ARIMA threshold: {flt_ErrorThreshold:.4f}°C")
    print(f"CUSUM baseline: {flt_BaselineMean:.3f}°C, SD: {flt_BaselineStd:.3f}°C")
    print(f"Evaluation start: {tms_EvaluationStart}")
    print(f"Evaluation readings: {len(df_Evaluation)}")
    print(f"Labelled positive readings: {int(df_Evaluation['Ground_Truth_Anomaly'].sum())}")
    print(f"Labelled events: {len(df_Events)}")
    print(f"Eligible events: {len(df_EvaluationEvents)}")
    print(f"Outside evaluation events: {int_OutsideEvents}")
    print(f"Boundary-crossing events: {int_BoundaryEvents}")
    print(f"ARIMA calibration events: {int_ArimaCalibrationEvents}")
    print(f"CUSUM calibration events: {int_CusumCalibrationEvents}")
    print("\nReading and event metrics (rates expressed as fractions):")
    print(df_Metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nEvent details:")
    print(df_AllEvents.to_string(index=False))

    # 5. Export separately from the original detector outputs.
    if bol_Export:
        str_SensorId: str = str_SensorName.lower().replace(" ", "_")

        for str_FileName, df_Output in [
            ("arima_selected", df_Arima),
            ("cusum_selected", df_Cusum),
            ("combined_detector_readings", df_Evaluation),
            ("combined_detector_metrics", df_Metrics),
            ("combined_detector_events", df_AllEvents),
        ]:
            (Path(__file__).resolve().parents[1] / "results/combined").mkdir(parents=True, exist_ok=True)
            pth_Output: Path = (
                    Path(__file__).resolve().parents[1] / "results/combined" / f"{str_FileName}_{str_SensorId}.csv"
            )

            df_Output.to_csv(pth_Output, index=False)
            print(f"Saved: {pth_Output}")

    return df_Metrics, df_AllEvents

def main() -> None:
    pth_Dataset: Path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "Synthetic_Data_Generation.xlsx"
    )

    run_sensor_experiment(pth_Dataset, "Sensor 1")

if __name__ == "__main__":
    main()
