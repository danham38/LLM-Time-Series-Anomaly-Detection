
from pathlib import Path
from typing import Optional

import pandas as pd
import json


def load_arima_window(
    pth_Results: Path,
    tms_Start: pd.Timestamp,
    tms_End: pd.Timestamp,
) -> pd.DataFrame:
    """Load ARIMA results for a specified time window."""

    df_Results: pd.DataFrame = pd.read_csv(
        pth_Results,
        parse_dates=["DateTime"],
        dtype={"Positive_Anomaly_Flag": "boolean"},
    )

    # Include readings from start, exclude readings at end
    ser_InWindow: pd.Series = (
        (df_Results["DateTime"] >= tms_Start)
        & (df_Results["DateTime"] < tms_End)
    )

    df_Window: pd.DataFrame = df_Results.loc[
        ser_InWindow
    ].copy()

    if df_Window.empty:
        raise ValueError(
            "No ARIMA readings found in the requested window."
        )

    return df_Window


def build_arima_evidence(
    df_Window: pd.DataFrame,
    str_SensorName: str,
) -> dict[str, object]:
    """Generate structured ARIMA evidence for a selected time window."""

    if df_Window.empty:
        raise ValueError(
            "Cannot generate evidence from an empty DataFrame."
        )

    # Identify readings flagged by ARIMA
    ser_AnomalyFlags: pd.Series = (
        df_Window["Positive_Anomaly_Flag"]
        .fillna(False)
        .astype(bool)
    )

    # Count readings and anomaly flags
    int_ReadingCount: int = len(df_Window)
    int_FlaggedReadings: int = int(ser_AnomalyFlags.sum())

    # Find the maximum actual-minus-forecast error
    flt_MaximumForecastError: float = float(
        df_Window["Forecast_Error_C"].max()
    )

    if pd.isna(flt_MaximumForecastError):
        raise ValueError(
            "No valid forecast errors in the selected window."
        )

    # Find the earliest flagged reading, if one exists
    str_FirstFlagTimestamp: Optional[str] = None

    if int_FlaggedReadings > 0:
        df_FlaggedRows: pd.DataFrame = df_Window.loc[
            ser_AnomalyFlags
        ]

        tms_FirstFlag: pd.Timestamp = pd.Timestamp(
            df_FlaggedRows["DateTime"].min()
        )

        str_FirstFlagTimestamp = tms_FirstFlag.isoformat()

    # Construct the evidence record
    dict_Evidence: dict[str, object] = {
        "sensor": str_SensorName,
        "reading_count": int_ReadingCount,
        "flagged_readings": int_FlaggedReadings,
        "maximum_forecast_error_c": flt_MaximumForecastError,
        "first_flag_timestamp": str_FirstFlagTimestamp,
    }

    return dict_Evidence


def main() -> None:
    """Load ARIMA results and generate evidence."""

    # File configuration
    pth_Results: Path = (
        Path(__file__).resolve().parents[1] / "results/detectors" / "arima_sensor_results.csv"
    )

    str_SensorName: str = "Sensor 1"

    # Analysis window
    tms_Start: pd.Timestamp = pd.Timestamp(
        "2026-06-18 00:00:00"
    )
    tms_End: pd.Timestamp = pd.Timestamp(
        "2026-06-22 00:00:00"
    )

    # Step 1: Load readings within the selected window
    df_Window: pd.DataFrame = load_arima_window(
        pth_Results,
        tms_Start,
        tms_End,
    )

    # Step 2: Calculate evidence
    dict_Evidence: dict[str, object] = build_arima_evidence(
        df_Window,
        str_SensorName,
    )

    # Validate that the selected window has consistent model metadata
    for str_Column in (
        "Forecast_Error_Threshold_C",
        "ARIMA_Order",
    ):
        if (
            df_Window[str_Column].isna().any()
            or df_Window[str_Column].nunique() != 1
        ):
            raise ValueError(
                f"Inconsistent model metadata: {str_Column}"
            )

    # Add context needed to interpret the evidence
    dict_Evidence.update({
        "window_start": tms_Start.isoformat(),
        "window_end_exclusive": tms_End.isoformat(),
        "method": "ARIMA",
        "arima_order": str(df_Window["ARIMA_Order"].iloc[0]),
        "forecast_error_threshold_c": float(
            df_Window["Forecast_Error_Threshold_C"].iloc[0]
        ),
    })

    # Generate daily temporal evidence
    dict_DailyEvidence: dict[str, object] = build_daily_arima_evidence(
        df_Window,
        dict_Evidence,
    )

    print("\n========== DAILY ARIMA EVIDENCE ==========")

    for dict_Day in dict_DailyEvidence["daily_breakdown"]:
        print(dict_Day)

    # Save a separate daily evidence file
    (Path(__file__).resolve().parents[1] / "outputs/evidence").mkdir(parents=True, exist_ok=True)
    pth_DailyOutput: Path = (
        Path(__file__).resolve().parents[1] / "outputs/evidence" / "arima_daily_evidence.json"
    )

    pth_DailyOutput.write_text(
        json.dumps(
            dict_DailyEvidence,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nDaily evidence saved: {pth_DailyOutput}")

    dict_ReferenceAnswers: dict[str, object] = build_reference_answers(
        dict_Evidence
    )

    print("\n========== BENCHMARK REFERENCE ANSWERS ==========")

    for str_Question, obj_Answer in dict_ReferenceAnswers.items():
        print(f"{str_Question}: {obj_Answer}")


    # Step 3: Display results
    print("\n========== ANALYSIS WINDOW ==========")
    print(f"Sensor: {str_SensorName}")
    print(f"Window: {tms_Start} to {tms_End}")
    print(f"Readings: {len(df_Window)}")

    print("\n========== ARIMA EVIDENCE ==========")

    for str_Key, obj_Value in dict_Evidence.items():
        print(f"{str_Key}: {obj_Value}")


    # Convert the evidence dictionary into JSON
    str_EvidenceJson: str = json.dumps(
        dict_Evidence,
        indent=2,
        allow_nan=False,
    )

    print("\n========== JSON EVIDENCE ==========")
    print(str_EvidenceJson)

    # Save the evidence for later LLM experiments
    (Path(__file__).resolve().parents[1] / "outputs/evidence").mkdir(parents=True, exist_ok=True)
    pth_OutputJson: Path = (
        Path(__file__).resolve().parents[1] / "outputs/evidence" / "arima_evidence.json"
    )

    pth_OutputJson.write_text(
        str_EvidenceJson,
        encoding="utf-8",
    )

    print(f"\nEvidence saved: {pth_OutputJson}")

    str_NaturalLanguageEvidence: str = render_natural_language_evidence(
        dict_Evidence
    )

    print("\n========== NATURAL LANGUAGE EVIDENCE ==========")
    print(str_NaturalLanguageEvidence)




def render_natural_language_evidence(
    dict_Evidence: dict[str, object],
) -> str:
    """Render ARIMA evidence using natural language."""

    return (
        f"The analysis concerns {dict_Evidence['sensor']}, "
        f"from {dict_Evidence['window_start']} (inclusive) "
        f"to {dict_Evidence['window_end_exclusive']} (exclusive). "
        f"The detection method was ARIMA with order "
        f"{dict_Evidence['arima_order']}. "
        f"A reading was flagged when its positive actual-minus-forecast "
        f"error exceeded {dict_Evidence['forecast_error_threshold_c']}°C. "
        f"A total of {dict_Evidence['reading_count']} readings "
        f"were analysed, of which {dict_Evidence['flagged_readings']} "
        f"were flagged. "
        f"The maximum actual-minus-forecast error was "
        f"{dict_Evidence['maximum_forecast_error_c']}°C. "
        f"The first flagged reading occurred at "
        f"{dict_Evidence['first_flag_timestamp']}."
    )




def build_reference_answers(
    dict_Evidence: dict[str, object],
) -> dict[str, object]:
    """Calculate reference answers for the LLM benchmark."""

    int_ReadingCount: int = int(dict_Evidence["reading_count"])
    int_FlaggedReadings: int = int(dict_Evidence["flagged_readings"])

    flt_MaximumError: float = float(
        dict_Evidence["maximum_forecast_error_c"]
    )

    flt_Threshold: float = float(
        dict_Evidence["forecast_error_threshold_c"]
    )

    if int_ReadingCount <= 0:
        raise ValueError("Reading count must be positive.")

    # Q1: Number of flagged readings
    int_Q1: int = int_FlaggedReadings

    # Q2: Percentage of readings flagged
    flt_Q2: float = round(
        (int_FlaggedReadings / int_ReadingCount) * 100,
        2,
    )

    # Q3: Maximum error exceeding the detection threshold
    flt_Q3: float = round(
        flt_MaximumError - flt_Threshold,
        4,
    )

    return {
        "Q1": int_Q1,
        "Q2": flt_Q2,
        "Q3": flt_Q3,
    }




def build_daily_arima_evidence(
    df_Window: pd.DataFrame,
    dict_Evidence: dict[str, object],
) -> dict[str, object]:
    """Generate a daily breakdown of ARIMA evidence."""

    lst_DailyRecords: list[dict[str, object]] = []

    # Ensure readings are in chronological order
    df_Sorted: pd.DataFrame = df_Window.sort_values(
        by="DateTime"
    )

    # Group readings by calendar day
    for dat_Day, df_Day in df_Sorted.groupby(
        df_Sorted["DateTime"].dt.date,
        sort=True,
    ):

        ser_Flags: pd.Series = (
            df_Day["Positive_Anomaly_Flag"]
            .fillna(False)
            .astype(bool)
        )

        int_FlaggedReadings: int = int(ser_Flags.sum())

        flt_MaximumError: float = float(
            df_Day["Forecast_Error_C"].max()
        )

        str_FirstFlag: Optional[str] = None

        if int_FlaggedReadings > 0:
            tms_FirstFlag: pd.Timestamp = pd.Timestamp(
                df_Day.loc[ser_Flags, "DateTime"].min()
            )
            str_FirstFlag = tms_FirstFlag.isoformat()

        lst_DailyRecords.append({
            "date": dat_Day.isoformat(),
            "reading_count": len(df_Day),
            "flagged_readings": int_FlaggedReadings,
            "maximum_forecast_error_c": flt_MaximumError,
            "first_flag_timestamp": str_FirstFlag,
        })

    # Extend the existing canonical evidence record
    dict_DailyEvidence: dict[str, object] = {
        **dict_Evidence,
        "daily_breakdown": lst_DailyRecords,
    }

    return dict_DailyEvidence




if __name__ == "__main__":
    main()
