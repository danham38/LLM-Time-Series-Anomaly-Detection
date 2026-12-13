"""Run from the project root with python -m pytest -q tests/arima_test_sensor.py."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.arima.model import ARIMAResultsWrapper

from analytics import arima_sensor_detection_method as arima


def test_short_training_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="At least 30"):
        arima.fit_arima_model(pd.Series([26.0] * 29), (1, 1, 0))


def test_missing_training_reading_is_rejected() -> None:
    ser_Training: pd.Series = pd.Series([26.0] * 29 + [np.nan])
    with pytest.raises(ValueError, match="missing readings"):
        arima.fit_arima_model(ser_Training, (1, 1, 0))


def test_threshold_matches_hand_calculation_after_warmup() -> None:
    """Discard the first error. Remaining errors 0, 1, 2 have sample SD 1."""
    ser_Training: pd.Series = pd.Series([50.0, 25.0, 26.0, 27.0])
    obj_Model: Mock = Mock(fittedvalues=pd.Series([25.0] * 4))
    tpl_Result: tuple[float, float, float] = arima.estimate_error_threshold(
        ser_Training, obj_Model, int_WarmupReadings=1, flt_SigmaMultiplier=2.5
    )
    assert tpl_Result == pytest.approx((1.0, 1.0, 3.5))


@pytest.mark.parametrize("flt_Sigma", [0.0, -1.0, np.inf, np.nan])
def test_invalid_sigma_is_rejected(flt_Sigma: float) -> None:
    with pytest.raises(ValueError, match="Sigma multiplier"):
        arima.estimate_error_threshold(pd.Series([25., 26., 27.]), Mock(), 0, flt_Sigma)


@pytest.mark.parametrize("int_Warmup", [-1, 2])
def test_invalid_warmup_is_rejected(int_Warmup: int) -> None:
    with pytest.raises(ValueError, match="Warmup"):
        arima.estimate_error_threshold(pd.Series([25., 26., 27., 28.]), Mock(), int_Warmup, 3.0)


def test_constant_errors_are_rejected() -> None:
    obj_Model: Mock = Mock(fittedvalues=pd.Series([24., 25., 26.]))
    with pytest.raises(ValueError, match="positive variability"):
        arima.estimate_error_threshold(pd.Series([25., 26., 27.]), obj_Model, 0, 3.0)


def test_empty_forecast_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="No test readings"):
        arima.forecast_one_step_ahead(Mock(), pd.Series(dtype="float64"))


@pytest.fixture(scope="module")
def fitted_model() -> ARIMAResultsWrapper:
    """Fit once on a reproducible series, independently of the test readings."""
    obj_Rng: np.random.Generator = np.random.default_rng(42)
    ser_Training: pd.Series = pd.Series(26.0 + obj_Rng.normal(0, 0.1, 80).cumsum())
    return arima.fit_arima_model(ser_Training, (1, 1, 0))


def test_forecasts_match_step_by_step_predictions(fitted_model: ARIMAResultsWrapper) -> None:
    """Predict before showing each observation to the model."""
    ser_Test: pd.Series = pd.Series([26.1, 26.3, 26.2, 27.0], index=pd.RangeIndex(80, 84))
    ser_Actual: pd.Series = arima.forecast_one_step_ahead(fitted_model, ser_Test)
    obj_State: ARIMAResultsWrapper = fitted_model
    lst_Expected: list[float] = []
    for int_Row in range(len(ser_Test)):
        lst_Expected.append(float(obj_State.forecast(steps=1).iloc[0]))
        obj_State = obj_State.append(ser_Test.iloc[int_Row:int_Row + 1], refit=False)
    assert ser_Actual.index.equals(ser_Test.index)
    assert ser_Actual.tolist() == pytest.approx(lst_Expected, abs=1e-7)


def test_current_and_future_values_cannot_change_forecast(fitted_model: ARIMAResultsWrapper) -> None:
    ser_Test: pd.Series = pd.Series([26.1, 26.3, 26.2, 26.0], index=pd.RangeIndex(80, 84))
    ser_Changed: pd.Series = ser_Test.copy()
    ser_Changed.iloc[2] += 10.0
    ser_Before: pd.Series = arima.forecast_one_step_ahead(fitted_model, ser_Test)
    ser_After: pd.Series = arima.forecast_one_step_ahead(fitted_model, ser_Changed)
    pd.testing.assert_series_equal(ser_Before.iloc[:3], ser_After.iloc[:3])
    # Positive control: the next forecast should respond to the observed spike.
    assert ser_Before.iloc[3] != pytest.approx(ser_After.iloc[3])


def test_main_training_split_errors_and_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exercise the script's actual flag logic without reading or overwriting project files."""
    lst_Test: list[float] = [24.0, 26.5, 27.0, 27.5, np.nan]
    df_Data: pd.DataFrame = pd.DataFrame({
        "DateTime": pd.date_range("2026-06-01", periods=288 + len(lst_Test), freq="5min"),
        "Sensor 1": [26.0] * 288 + lst_Test,
    })
    obj_Fit: Mock = Mock()
    obj_Calibrate: Mock = Mock(return_value=(0.0, 1.0 / 3.0, 1.0))
    obj_Forecast: Mock = Mock(return_value=pd.Series(26.0, index=df_Data.index[288:]))
    df_Events: pd.DataFrame = pd.DataFrame([{
        "event_id": "A", "type": "local", "start": df_Data.DateTime.iloc[288],
        "end": df_Data.DateTime.iloc[-1],
    }])
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(arima, "__file__", str(tmp_path / "analytics" / "detector.py"))
    monkeypatch.setattr(arima, "load_sensor_data", Mock(return_value=df_Data))
    monkeypatch.setattr(arima, "load_sensor_events", Mock(return_value=df_Events))
    monkeypatch.setattr(arima, "fit_arima_model", obj_Fit)
    monkeypatch.setattr(arima, "estimate_error_threshold", obj_Calibrate)
    monkeypatch.setattr(arima, "forecast_one_step_ahead", obj_Forecast)
    monkeypatch.setattr(arima, "plot_results", Mock())
    arima.main()

    for obj_Call in (obj_Fit, obj_Calibrate):
        pd.testing.assert_series_equal(obj_Call.call_args.args[0], df_Data["Sensor 1"].iloc[:288])
    pd.testing.assert_series_equal(obj_Forecast.call_args.args[1], df_Data["Sensor 1"].iloc[288:])
    df_Output: pd.DataFrame = pd.read_csv(
        tmp_path / "results/detectors" / "arima_sensor_results.csv", parse_dates=["DateTime"]
    )
    assert df_Output["DateTime"].tolist() == df_Data["DateTime"].iloc[288:].tolist()
    assert df_Output["Forecast_Error_C"].iloc[:4].tolist() == pytest.approx([-2., 0.5, 1., 1.5])
    assert pd.isna(df_Output["Forecast_Error_C"].iloc[4])
    assert df_Output["Positive_Anomaly_Flag"].tolist() == [False, False, False, True, False]


def test_event_boundaries_first_flag_and_missed_event() -> None:
    """The standalone evaluator counts any flagged reading within inclusive bounds."""
    idx_Time: pd.DatetimeIndex = pd.date_range("2026-06-01", periods=6, freq="5min")
    df_Results: pd.DataFrame = pd.DataFrame({
        "DateTime": idx_Time, "Positive_Anomaly_Flag": [True, True, False, True, False, False]
    })
    df_Events: pd.DataFrame = pd.DataFrame({
        "event_id": ["A", "B", "C"], "type": ["local"] * 3,
        "start": idx_Time[[0, 2, 4]], "end": idx_Time[[1, 3, 5]],
    })
    df_Summary: pd.DataFrame = arima.evaluate_arima_events(df_Results, df_Events)
    assert df_Summary["status"].tolist() == ["Detected", "Detected", "Not detected"]
    assert df_Summary["delay_minutes"].iloc[:2].tolist() == [0.0, 5.0]
    assert pd.isna(df_Summary["delay_minutes"].iloc[2])
