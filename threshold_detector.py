import pandas as pd


def detect_threshold_breaches(
    ser_Temperatures: pd.Series,
    flt_TemperatureThreshold: float
) -> pd.Series:

    ser_ThresholdBreaches: pd.Series = (
        ser_Temperatures > flt_TemperatureThreshold
    )

    return ser_ThresholdBreaches

def identify_breach_events(
    ser_Temperatures: pd.Series,
    flt_TemperatureThreshold: float
) -> pd.DataFrame:

    # Validate the input
    if not isinstance(ser_Temperatures.index, pd.DatetimeIndex):
        raise ValueError("Temperature readings must have a DatetimeIndex.")

    if (
        not ser_Temperatures.index.is_monotonic_increasing
        or not ser_Temperatures.index.is_unique
        or ser_Temperatures.index.hasnans
    ):
        raise ValueError("Timestamps must be valid, unique and ordered.")

    if ser_Temperatures.isna().any():
        raise ValueError("Missing temperatures are not supported yet.")

    ser_TimeGaps: pd.Series = (
        ser_Temperatures.index.to_series().diff()
    )

    if (ser_TimeGaps.iloc[1:] != pd.Timedelta(minutes=5)).any():
        raise ValueError("Expected readings at five-minute intervals.")

    # Detect individual threshold breaches
    ser_Breaches: pd.Series = detect_threshold_breaches(
        ser_Temperatures,
        flt_TemperatureThreshold
    )

    # Identify the beginning of each event
    ser_EventStarts: pd.Series = (
        ser_Breaches
        & ~ser_Breaches.shift(1, fill_value=False)
    )

    # Assign each event a unique ID
    ser_EventIDs: pd.Series = ser_EventStarts.cumsum()

    lst_Events: list = []

    # Group consecutive flagged readings
    for int_EventID, ser_Event in ser_Temperatures[
        ser_Breaches
    ].groupby(ser_EventIDs[ser_Breaches]):

        ts_Start: pd.Timestamp = ser_Event.index[0]
        ts_End: pd.Timestamp = ser_Event.index[-1]

        flt_MaxTemperature: float = float(ser_Event.max())

        lst_Events.append({
            "event_id": int(int_EventID),
            "start_time": ts_Start,
            "end_time": ts_End,
            "flagged_readings": len(ser_Event),
            "observed_duration_minutes": (
                (ts_End - ts_Start).total_seconds() / 60
            ),
            "max_temperature": flt_MaxTemperature,
            "max_exceedance": (
                flt_MaxTemperature - flt_TemperatureThreshold
            )
        })

    return pd.DataFrame(
        lst_Events,
        columns=[
            "event_id",
            "start_time",
            "end_time",
            "flagged_readings",
            "observed_duration_minutes",
            "max_temperature",
            "max_exceedance"
        ]
    )

if __name__ == "__main__":

    idx_Timestamps: pd.DatetimeIndex = pd.date_range(
        start="2026-06-01 00:00:00",
        periods=8,
        freq="5min"
    )

    ser_TestTemperatures: pd.Series = pd.Series(
        [26.0, 28.0, 34.0, 36.0, 32.0, 27.0, 37.0, 30.0],
        index=idx_Timestamps
    )

    flt_Threshold: float = 32.0

    df_Events: pd.DataFrame = identify_breach_events(
        ser_TestTemperatures,
        flt_Threshold
    )

    print(df_Events.to_string(index=False))