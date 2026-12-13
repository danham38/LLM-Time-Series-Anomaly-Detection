from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from analytics.threshold_detector import detect_threshold_breaches


pth_Project: Path = Path(__file__).resolve().parent.parent
pth_Data: Path = pth_Project / "data"

pth_Dataset: Path = pth_Data / "Synthetic_Data_Generation.xlsx"
pth_ARIMA: Path = Path(__file__).resolve().parents[1] / "results/detectors" / "arima_sensor_results.csv"
pth_CUSUM: Path = Path(__file__).resolve().parents[1] / "results/detectors" / "cusum_sensor_results.csv"

str_SensorName: str = "Sensor 1"

flt_OperationalThreshold: float = 32.0
flt_ARIMAThreshold: float = 0.4257432022845405
flt_CUSUMThreshold: float = 5.0

def load_comparison_data():

    # Load original temperature readings
    df_SensorData: pd.DataFrame = pd.read_excel(
        pth_Dataset,
        sheet_name="Sensor_Data"
    )

    df_SensorData["DateTime"] = pd.to_datetime(
        df_SensorData["DateTime"]
    )

    df_SensorData = df_SensorData.set_index("DateTime")

    ser_Temperatures: pd.Series = df_SensorData[str_SensorName]

    # Load ground-truth anomalies
    df_GroundTruth: pd.DataFrame = pd.read_excel(
        pth_Dataset,
        sheet_name="Ground_Truth_Spikes"
    )

    df_GroundTruth = df_GroundTruth.loc[
        df_GroundTruth["sensor"] == str_SensorName
    ].copy()

    for str_Column in ["start", "peak", "end"]:
        df_GroundTruth[str_Column] = pd.to_datetime(
            df_GroundTruth[str_Column]
        )

    df_GroundTruth = df_GroundTruth.sort_values("start")

    # Load existing ARIMA results
    df_ARIMA: pd.DataFrame = pd.read_csv(
        pth_ARIMA,
        parse_dates=["DateTime"]
    )

    df_ARIMA = df_ARIMA.set_index("DateTime")
    df_CUSUM: pd.DataFrame = pd.read_csv(
        pth_CUSUM,
        parse_dates=["DateTime"]
    )

    df_CUSUM = df_CUSUM.set_index("DateTime")

    return ser_Temperatures, df_GroundTruth, df_ARIMA, df_CUSUM

def plot_detector_comparison(
    ser_Temperatures: pd.Series,
    df_GroundTruth: pd.DataFrame,
    df_ARIMA: pd.DataFrame,
    df_CUSUM: pd.DataFrame,
    ts_Start: pd.Timestamp,
    ts_End: pd.Timestamp
) -> None:

    # Select the analysis window
    ser_Window: pd.Series = ser_Temperatures.loc[
        (ser_Temperatures.index >= ts_Start)
        & (ser_Temperatures.index < ts_End)
    ]

    df_ARIMAWindow: pd.DataFrame = df_ARIMA.loc[
        (df_ARIMA.index >= ts_Start)
        & (df_ARIMA.index < ts_End)
    ].copy()
    df_CUSUMWindow: pd.DataFrame = df_CUSUM.loc[
        (df_CUSUM.index >= ts_Start)
        & (df_CUSUM.index < ts_End)
        ].copy()

    # Verify timestamp alignment
    if not ser_Window.index.equals(df_CUSUMWindow.index):
        raise ValueError("CUSUM timestamps do not align.")

    # Verify temperature consistency
    if not (
            ser_Window - df_CUSUMWindow["Actual_Temperature_C"]
    ).abs().le(1e-6).all():
        raise ValueError("CUSUM and original temperatures differ.")

    # Verify timestamp alignment
    if not ser_Window.index.equals(df_ARIMAWindow.index):
        raise ValueError("Detector timestamps do not align.")

    # Verify temperature consistency
    if not (
        ser_Window - df_ARIMAWindow["Actual_Temperature_C"]
    ).abs().le(1e-6).all():
        raise ValueError("ARIMA and original temperatures differ.")

    # Detect operational breaches
    ser_OperationalBreaches: pd.Series = detect_threshold_breaches(
        ser_Window,
        flt_OperationalThreshold
    )

    ser_ARIMAFlags: pd.Series = df_ARIMAWindow[
        "Positive_Anomaly_Flag"
    ].astype(str).str.lower().map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })

    if ser_ARIMAFlags.isna().any():
        raise ValueError("Unexpected ARIMA flag values.")

    # Create shared time-axis plots
    fig_Figure, arr_Axes = plt.subplots(
        3,
        1,
        figsize=(15, 11),
        sharex=True
    )

    # PANEL 1: Actual temperature and operational threshold
    arr_Axes[0].plot(
        ser_Window.index,
        ser_Window,
        label="Actual temperature",
        color="steelblue"
    )

    arr_Axes[0].axhline(
        flt_OperationalThreshold,
        color="red",
        linestyle="--",
        label="Operational threshold"
    )

    arr_Axes[0].scatter(
        ser_Window.index[ser_OperationalBreaches],
        ser_Window[ser_OperationalBreaches],
        color="red",
        s=20,
        label="Operational breach",
        zorder=5
    )

    arr_Axes[0].set_ylabel("Temperature (°C)")
    arr_Axes[0].set_title("Operational threshold detection")

    # PANEL 2: ARIMA forecast errors
    arr_Axes[1].plot(
        df_ARIMAWindow.index,
        df_ARIMAWindow["Forecast_Error_C"],
        color="steelblue",
        label="Forecast error"
    )

    arr_Axes[1].plot(
        df_ARIMAWindow.index,
        df_ARIMAWindow["Forecast_Error_Threshold_C"],
        color="red",
        linestyle="--",
        label="ARIMA error threshold"
    )

    arr_Axes[1].scatter(
        df_ARIMAWindow.index[ser_ARIMAFlags],
        df_ARIMAWindow.loc[
            ser_ARIMAFlags, "Forecast_Error_C"
        ],
        color="red",
        s=20,
        label="ARIMA flag",
        zorder=5
    )

    arr_Axes[1].set_ylabel("Forecast error (°C)")
    arr_Axes[1].set_title("ARIMA statistical anomaly detection")

    # PANEL 3: CUSUM statistical anomaly detection
    arr_Axes[2].plot(
        df_CUSUMWindow.index,
        df_CUSUMWindow["CUSUM_Score"],
        color="steelblue",
        label="Upper CUSUM score"
    )

    arr_Axes[2].plot(
        df_CUSUMWindow.index,
        df_CUSUMWindow["CUSUM_Threshold"],
        color="red",
        linestyle="--",
        label="CUSUM decision threshold"
    )

    # Identify active alarm states
    ser_CUSUMAlarms: pd.Series = df_CUSUMWindow[
        "CUSUM_Alarm"
    ].astype(str).str.lower().map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })

    if ser_CUSUMAlarms.isna().any():
        raise ValueError("Unexpected or missing CUSUM alarm values.")

    # Highlight periods where the alarm is active
    arr_Axes[2].fill_between(
        df_CUSUMWindow.index,
        0,
        1,
        where=ser_CUSUMAlarms.to_numpy(dtype=bool),
        transform=arr_Axes[2].get_xaxis_transform(),
        step="post",
        color="red",
        alpha=0.08,
        label="Active CUSUM alarm"
    )

    arr_Axes[2].set_ylabel("Upper CUSUM score")
    arr_Axes[2].set_title("CUSUM statistical anomaly detection")
    arr_Axes[2].set_xlabel("DateTime")

    # Shade ground-truth anomaly intervals
    for _, ser_Event in df_GroundTruth.iterrows():

        if (
            ser_Event["end"] < ts_Start
            or ser_Event["start"] >= ts_End
        ):
            continue

        for ax_Plot in arr_Axes:

            ax_Plot.axvspan(
                ser_Event["start"],
                ser_Event["end"],
                color="orange",
                alpha=0.15
            )

        arr_Axes[0].text(
            ser_Event["start"],
            0.95,
            ser_Event["event_id"],
            transform=arr_Axes[0].get_xaxis_transform(),
            verticalalignment="top"
        )

    for ax_Plot in arr_Axes:
        ax_Plot.legend(loc="upper right")
        ax_Plot.grid(alpha=0.2)
        ax_Plot.set_xlim(ts_Start, ts_End)

    fig_Figure.suptitle(
        f"Detector Comparison — {str_SensorName}"
    )

    fig_Figure.autofmt_xdate()
    fig_Figure.tight_layout()

    (Path(__file__).resolve().parents[1] / "results/figures").mkdir(parents=True, exist_ok=True)
    fig_Figure.savefig(
        Path(__file__).resolve().parents[1] / "results/figures" / "detector_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":

    ser_Temperatures, df_GroundTruth, df_ARIMA, df_CUSUM = (
        load_comparison_data()
    )

    plot_detector_comparison(
        ser_Temperatures,
        df_GroundTruth,
        df_ARIMA,
        df_CUSUM,
        pd.Timestamp("2026-06-18 00:00:00"),
        pd.Timestamp("2026-06-22 00:00:00")
    )