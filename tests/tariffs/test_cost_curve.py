import math
import pandas
import pytest

from asf_home_electrification.tariffs.cost_curve import (
    DistributionCostCurve,
    TransmissionCostCurve,
    NetworkCostCurve
)
from asf_home_electrification.tariffs.schedule import SimplePeakSchedule, MultiBandSchedule, BandWindow

from asf_home_electrification.tariffs.presets import get_dno_preset

# Applies 'schedule' to every test function in this module
pytestmark = pytest.mark.cost_curve

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def peak_schedule() -> SimplePeakSchedule:
    """Schedule defining peak periods from 16:00 to 19:00 daily."""
    return SimplePeakSchedule(peak_start_time="16:00", peak_end_time="19:00")

@pytest.fixture
def single_day_consumption() -> pandas.Series:
    """A full 48-period day (2023-01-01) with flat 1.0 kWh consumption per HH."""
    index = pandas.date_range(
        "2023-01-01 00:00:00",
        "2023-01-01 23:30:00",
        freq="30min",
        tz="Europe/London",
    )
    return pandas.Series(1.0, index=index, name="consumption_kwh")

@pytest.fixture
def curve() -> TransmissionCostCurve:
    """Curve with alpha=1.0 (residual only) so validation can be tested without a schedule."""
    return TransmissionCostCurve(revenue=1000.0, alpha=1.0, beta=0.5)

@pytest.fixture
def valid_consumption() -> pandas.Series:
    index = pandas.date_range("2025-01-01", periods=48, freq="30min", tz="Europe/London")
    return pandas.Series(1.5, index=index)

# ---------------------------------------------------------------------------
# 1. Initialization and Parameter Validation
# ---------------------------------------------------------------------------

def test_valid_revenue_splits(peak_schedule):
    # £1,000 revenue: 40% locational (£400), 60% residual (£600)
    # Residual: 70% standing (£420), 30% volumetric (£180)
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.6, beta=0.7, schedule=peak_schedule
    )

    assert math.isclose(curve.locational_revenue, 400.0)
    assert math.isclose(curve.residual_revenue, 600.0)
    assert math.isclose(curve.residual_standing_revenue, 420.0)
    assert math.isclose(curve.residual_volumetric_revenue, 180.0)


@pytest.mark.parametrize("invalid_alpha", [-0.1, 1.05, 2.0])
def test_invalid_alpha_raises_value_error(invalid_alpha):
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        TransmissionCostCurve(revenue=1000.0, alpha=invalid_alpha, beta=0.5)


@pytest.mark.parametrize("invalid_beta", [-0.1, 1.05, 2.0])
def test_invalid_beta_raises_value_error(invalid_beta):
    with pytest.raises(ValueError, match="beta must be between 0 and 1"):
        TransmissionCostCurve(revenue=1000.0, alpha=0.5, beta=invalid_beta)


@pytest.mark.parametrize("bad_revenue", [-1.0, -0.01, True, False, "1000", None])
def test_invalid_revenue_raises_value_error(bad_revenue):
    with pytest.raises(ValueError, match="revenue must be a non-negative number"):
        TransmissionCostCurve(revenue=bad_revenue, alpha=0.5, beta=0.5)


@pytest.mark.parametrize("bad_bool", [True, False])
def test_boolean_alpha_or_beta_raises_value_error(bad_bool):
    # bool is a subclass of int in Python; verify explicit rejection
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        TransmissionCostCurve(revenue=1000.0, alpha=bad_bool, beta=0.5)
    with pytest.raises(ValueError, match="beta must be between 0 and 1"):
        TransmissionCostCurve(revenue=1000.0, alpha=0.5, beta=bad_bool)


@pytest.mark.parametrize("bad_dno", ["", "   ", 123, True])
def test_invalid_dno_raises_value_error(bad_dno):
    with pytest.raises(ValueError, match="dno must be None or a non-empty string"):
        DistributionCostCurve(revenue=1000.0, alpha=0.5, beta=0.5, dno=bad_dno)


def test_dno_whitespace_is_stripped():
    curve = DistributionCostCurve(
        revenue=1000.0, alpha=0.5, beta=0.5, dno="  NGED-EMID  "
    )
    assert curve.dno == "NGED-EMID"

# ---------------------------------------------------------------------------
# Standing and Volumetric Residual Charges
# ---------------------------------------------------------------------------

def test_calculate_standing_charge():
    # £36,500 standing revenue over 100 meters across 365 days
    # Rate: 36,500 * 100p / 100 meters / 365 days = 100 p/meter/day
    curve = TransmissionCostCurve(revenue=36500.0, alpha=1.0, beta=1.0)
    rate = curve.calculate_standing_charge(number_of_meters=100, days=365)
    assert math.isclose(rate, 100.0)


@pytest.mark.parametrize("meters, days", [(0, 365), (-10, 365), (100, 0), (100, -30)])
def test_calculate_standing_charge_invalid_inputs(meters, days):
    curve = TransmissionCostCurve(revenue=1000.0, alpha=1.0, beta=1.0)
    with pytest.raises(ValueError):
        curve.calculate_standing_charge(number_of_meters=meters, days=days)


def test_calculate_residual_volumetric_charge():
    # £50 residual volumetric revenue over 1,000 kWh
    # Rate: 50 * 100p / 1000 kWh = 5.0 p/kWh
    curve = TransmissionCostCurve(revenue=100.0, alpha=1.0, beta=0.5)
    rate = curve.calculate_residual_volumetric_charge(total_consumption_kwh=1000.0)
    assert math.isclose(rate, 5.0)


@pytest.mark.parametrize("invalid_kwh", [0.0, -100.0])
def test_calculate_residual_volumetric_charge_invalid_kwh(invalid_kwh):
    curve = TransmissionCostCurve(revenue=100.0, alpha=1.0, beta=0.5)
    with pytest.raises(ValueError, match="Total consumption must be a positive number"):
        curve.calculate_residual_volumetric_charge(total_consumption_kwh=invalid_kwh)


def test_pure_standing_residual_has_zero_volumetric_residual(
    peak_schedule, single_day_consumption
):
    # beta=1.0 puts 100% of residual into standing charges, so residual_p_per_kwh == 0
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.5, beta=1.0, schedule=peak_schedule
    )
    df = curve.calculate_cost_curve(single_day_consumption)
    assert (df["residual_p_per_kwh"] == 0.0).all()

# ---------------------------------------------------------------------------
# Peak Locational Rate Calculations
# ---------------------------------------------------------------------------

def test_calculate_peak_locational_rate(peak_schedule, single_day_consumption):
    # 16:00 to 19:00 has 6 half-hour periods (16:00, 16:30, 17:00, 17:30, 18:00, 18:30)
    # 1.0 kWh per period = 6.0 kWh peak consumption
    # Locational revenue = £600 (alpha=0.4 on £1,000)
    # Unit rate = (600 * 100) / 6.0 = 10,000 p/kWh
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.4, beta=0.5, schedule=peak_schedule
    )
    rate = curve.calculate_peak_locational_rate(single_day_consumption)
    assert math.isclose(rate, 10000.0)


def test_zero_locational_revenue_returns_zero_rate(single_day_consumption):
    # alpha=1.0 means no locational charge, no schedule required
    curve = TransmissionCostCurve(revenue=1000.0, alpha=1.0, beta=0.5, schedule=None)
    rate = curve.calculate_peak_locational_rate(single_day_consumption)
    assert rate == 0.0


def test_precomputed_weights_avoid_recomputing(peak_schedule, single_day_consumption):
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.5, beta=0.5, schedule=peak_schedule
    )
    weights = curve.get_weights("2023-01-01", "2023-01-01")
    rate = curve.calculate_peak_locational_rate(single_day_consumption, weights=weights)
    assert rate > 0.0


def test_missing_schedule_raises_value_error_when_needed(single_day_consumption):
    curve = TransmissionCostCurve(revenue=1000.0, alpha=0.5, beta=0.5, schedule=None)
    with pytest.raises(ValueError, match="You have not specified a WeightingSchedule"):
        curve.calculate_peak_locational_rate(single_day_consumption)


def test_empty_consumption_raises_value_error(peak_schedule):
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.5, beta=0.5, schedule=peak_schedule
    )
    with pytest.raises(ValueError, match="consumption_kwh cannot be empty"):
        curve.calculate_peak_locational_rate(pandas.Series(dtype=float))


def test_zero_peak_consumption_raises_value_error(peak_schedule, single_day_consumption):
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.5, beta=0.5, schedule=peak_schedule
    )
    # Zero out only the peak hours (16:00 to 19:00)
    consumption = single_day_consumption.copy()
    consumption.loc["2023-01-01 16:00:00":"2023-01-01 18:30:00"] = 0.0

    with pytest.raises(ValueError, match="Total consumption during weighted periods must be > 0"):
        curve.calculate_peak_locational_rate(consumption)


def test_zero_revenue_produces_all_zero_rates(peak_schedule, single_day_consumption):
    curve = TransmissionCostCurve(
        revenue=0.0, alpha=0.5, beta=0.5, schedule=peak_schedule
    )
    assert curve.calculate_peak_locational_rate(single_day_consumption) == 0.0
    assert curve.calculate_standing_charge(number_of_meters=100) == 0.0
    assert curve.calculate_residual_volumetric_charge(total_consumption_kwh=1000.0) == 0.0

    df = curve.calculate_cost_curve(single_day_consumption)
    assert (df["total_p_per_kwh"] == 0.0).all()

# ---------------------------------------------------------------------------
# Full Cost Curve Generation
# ---------------------------------------------------------------------------

def test_cost_curve_structure_and_additions(peak_schedule, single_day_consumption):
    curve_model = TransmissionCostCurve(
        revenue=1000.0, alpha=0.4, beta=0.5, schedule=peak_schedule
    )
    df = curve_model.calculate_cost_curve(single_day_consumption)

    assert list(df.columns) == ["locational_p_per_kwh", "residual_p_per_kwh", "total_p_per_kwh"]
    assert len(df) == 48
    # Mathematical check: total == locational + residual across all rows
    pandas.testing.assert_series_equal(
        df["total_p_per_kwh"], df["locational_p_per_kwh"] + df["residual_p_per_kwh"], check_names=False
    )


def test_peak_vs_off_peak_rates(peak_schedule, single_day_consumption):
    curve_model = TransmissionCostCurve(
        revenue=1000.0, alpha=0.4, beta=0.5, schedule=peak_schedule
    )
    df = curve_model.calculate_cost_curve(single_day_consumption)

    # Expected: Peak locational rate is 10,000 p/kWh; Residual is 20,000 / 48 p/kWh
    peak_period = "2023-01-01 17:00:00"
    off_peak_period = "2023-01-01 12:00:00"

    assert math.isclose(df.loc[peak_period, "locational_p_per_kwh"], 10000.0)
    assert df.loc[off_peak_period, "locational_p_per_kwh"] == 0.0

    # Residual rate is volumetric flat across all settlement periods
    expected_residual = (400.0 * 0.5 * 100) / 48.0
    assert math.isclose(df.loc[peak_period, "residual_p_per_kwh"], expected_residual)
    assert math.isclose(df.loc[off_peak_period, "residual_p_per_kwh"], expected_residual)


def test_override_residual_consumption_kwh(peak_schedule, single_day_consumption):
    # Scale residual charge by an external system-level baseline volume
    curve_model = TransmissionCostCurve(
        revenue=1000.0, alpha=0.5, beta=0.5, schedule=peak_schedule
    )
    # Residual revenue = £250. Baseline = 25,000 kWh -> 1.0 p/kWh
    df = curve_model.calculate_cost_curve(
        single_day_consumption, residual_consumption_kwh=25000.0
    )
    assert math.isclose(df["residual_p_per_kwh"].iloc[0], 1.0)


def test_pure_residual_regime_without_schedule(single_day_consumption):
    # When alpha=1.0, no schedule is supplied; locational should be 0.0 everywhere
    curve_model = TransmissionCostCurve(
        revenue=500.0, alpha=1.0, beta=0.0, schedule=None
    )
    df = curve_model.calculate_cost_curve(single_day_consumption)

    assert (df["locational_p_per_kwh"] == 0.0).all()
    # All revenue (£500) recovered volumetrically over 48 kWh
    expected_rate = (500.0 * 100) / 48.0
    assert math.isclose(df["residual_p_per_kwh"].iloc[0], expected_rate)


def test_mismatched_precomputed_weights_index_raises(
    peak_schedule, single_day_consumption
):
    curve = TransmissionCostCurve(
        revenue=1000.0, alpha=0.5, beta=0.5, schedule=peak_schedule
    )
    wrong_weights = curve.get_weights("2023-01-02", "2023-01-02")
    with pytest.raises(ValueError, match="schedule index and consumption index do not match"):
        curve.calculate_cost_curve(single_day_consumption, weights=wrong_weights)

# ---------------------------------------------------------------------------
# Validate consumption_kwh Object Usage
# ---------------------------------------------------------------------------

INVALID_TYPES = [
    pytest.param([1.0, 2.0, 3.0], id="list"),
    pytest.param({"2025-01-01": 1.5}, id="dict"),
    pytest.param(100.0, id="float"),
    pytest.param(None, id="none"),
    pytest.param(
        pandas.DataFrame(
            {"kwh": [1.5]},
            index=pandas.date_range("2025-01-01", periods=1, freq="30min"),
        ),
        id="dataframe",
    ),
]

INVALID_INDEXES = [
    pytest.param(pandas.Series([1.0, 2.0]), id="range_index"),
    pytest.param(pandas.Series([1.0, 2.0], index=["2025-01-01", "2025-01-02"]), id="string_index"),
    pytest.param(
        pandas.Series([1.0, 2.0], index=pandas.period_range("2025-01-01", periods=2, freq="30min")),
        id="period_index",
    ),
]

EMPTY_SERIES = [
    pytest.param(pandas.Series(dtype=float), id="empty_default_index"),
    pytest.param(
        pandas.Series(dtype=float, index=pandas.DatetimeIndex([], tz="Europe/London")),
        id="empty_datetime_index",
    ),
]

@pytest.mark.parametrize("method_name", ["calculate_peak_locational_rate", "calculate_cost_curve"])
@pytest.mark.parametrize("bad_input", INVALID_TYPES)
def test_non_series_raises_type_error(
    curve: TransmissionCostCurve, method_name: str, bad_input: object
) -> None:
    method = getattr(curve, method_name)
    with pytest.raises(TypeError, match="consumption_kwh must be a pandas Series"):
        method(bad_input)

@pytest.mark.parametrize("method_name", ["calculate_peak_locational_rate", "calculate_cost_curve"])
@pytest.mark.parametrize("empty_series", EMPTY_SERIES)
def test_empty_series_raises_value_error(
    curve: TransmissionCostCurve, method_name: str, empty_series: pandas.Series
) -> None:
    method = getattr(curve, method_name)
    with pytest.raises(ValueError, match="consumption_kwh cannot be empty"):
        method(empty_series)

@pytest.mark.parametrize("method_name", ["calculate_peak_locational_rate", "calculate_cost_curve"])
@pytest.mark.parametrize("bad_index_series", INVALID_INDEXES)
def test_non_datetime_index_raises_type_error(
    curve: TransmissionCostCurve, method_name: str, bad_index_series: pandas.Series
) -> None:
    method = getattr(curve, method_name)
    with pytest.raises(TypeError, match="consumption_kwh must have a DatetimeIndex"):
        method(bad_index_series)

def test_valid_series_passes_validation(
    curve: TransmissionCostCurve, valid_consumption: pandas.Series
) -> None:
    assert curve.calculate_peak_locational_rate(valid_consumption) == 0.0
    result = curve.calculate_cost_curve(valid_consumption)
    assert len(result) == len(valid_consumption)

# ---------------------------------------------------------------------------
# Validate str and repr formatting
# ---------------------------------------------------------------------------

def test_str_and_repr_formatting(peak_schedule):
    curve = DistributionCostCurve(
        revenue=1000.0, alpha=0.6, beta=0.25, schedule=peak_schedule, dno="NGED-EMID"
    )
    r = repr(curve)
    assert r.startswith("DistributionCostCurve(")
    assert "revenue=1000.0" in r
    assert "dno='NGED-EMID'" in r

    s = str(curve)
    assert "DistributionCostCurve [NGED-EMID]" in s
    assert "£1,000.00" in s
    assert "40% Forward-looking ToU (£400.00)" in s
    assert "60% Residual (£600.00)" in s
    assert "75% Volumetric (£450.00)" in s
    assert "25% Standing (£150.00)" in s
    assert "Schedule: SimplePeakSchedule" in s

    # When dno is None, omit bracketed tag
    tx_curve = TransmissionCostCurve(revenue=500.0, alpha=1.0, beta=0.5)
    assert str(tx_curve).splitlines()[0] == "TransmissionCostCurve"
    assert "dno=" not in repr(tx_curve)

# ---------------------------------------------------------------------------
# Distribution specific tests
# ---------------------------------------------------------------------------

@pytest.fixture
def multiband_schedule() -> MultiBandSchedule:
    """Red (16:00-19:00, weight 1.0), Amber (07:00-16:00 & 19:00-23:00, weight 0.2), Green (default, 0.05)."""
    return MultiBandSchedule(
        windows=[
            BandWindow(name="Red", start_time="16:00", end_time="19:00", weight=1.0),
            BandWindow(name="Amber", start_time="07:00", end_time="16:00", weight=0.2),
            BandWindow(name="Amber", start_time="19:00", end_time="23:00", weight=0.2),
        ],
        default_band_name="Green",
        default_weight=0.05,
    )


def test_distribution_cost_curve_columns_and_band_ratios(
    multiband_schedule, single_day_consumption
):
    # Flat 1.0 kWh across 48 periods:
    # Red: 6 periods * 1.0 = 6.0
    # Amber: (18 + 8) = 26 periods * 0.2 = 5.2
    # Green: 16 periods * 0.05 = 0.8
    # Total weighted consumption = 12.0 kWh-eq
    # Forward-looking revenue = £600 (alpha=0.4 on £1,000) -> base_rate = 60,000p / 12.0 = 5,000 p/kWh
    curve = DistributionCostCurve(
        revenue=1000.0,
        alpha=0.4,
        beta=0.5,
        schedule=multiband_schedule,
        dno="NGED-EMID",
    )
    df = curve.calculate_cost_curve(single_day_consumption)

    assert list(df.columns) == ["tou_p_per_kwh", "residual_p_per_kwh", "total_p_per_kwh"]
    assert math.isclose(df.loc["2023-01-01 17:00:00", "tou_p_per_kwh"], 5000.0)   # Red (1.0x)
    assert math.isclose(df.loc["2023-01-01 12:00:00", "tou_p_per_kwh"], 1000.0)   # Amber (0.2x)
    assert math.isclose(df.loc["2023-01-01 02:00:00", "tou_p_per_kwh"], 250.0)    # Green (0.05x)


def test_calculate_band_rates_matches_curve_periods(
    multiband_schedule, single_day_consumption
):
    curve = DistributionCostCurve(
        revenue=1000.0, alpha=0.4, beta=0.5, schedule=multiband_schedule
    )
    bands = curve.calculate_band_rates(single_day_consumption)
    df = curve.calculate_cost_curve(single_day_consumption)

    assert set(bands.keys()) == {"Red", "Amber", "Green"}
    expected_residual = (400.0 * 0.5 * 100) / 48.0

    assert math.isclose(bands["Red"]["forward_looking_p_per_kwh"], 5000.0)
    assert math.isclose(bands["Red"]["residual_p_per_kwh"], expected_residual)
    assert math.isclose(
        bands["Red"]["total_p_per_kwh"], df.loc["2023-01-01 17:00:00", "total_p_per_kwh"]
    )
    assert math.isclose(
        bands["Amber"]["total_p_per_kwh"], df.loc["2023-01-01 12:00:00", "total_p_per_kwh"]
    )
    assert math.isclose(
        bands["Green"]["total_p_per_kwh"], df.loc["2023-01-01 02:00:00", "total_p_per_kwh"]
    )


def test_calculate_band_rates_requires_multiband_schedule(
    peak_schedule, single_day_consumption
):
    curve = DistributionCostCurve(
        revenue=1000.0, alpha=0.4, beta=0.5, schedule=peak_schedule
    )
    with pytest.raises(TypeError, match="MultiBandSchedule"):
        curve.calculate_band_rates(single_day_consumption)


def test_calculate_band_rates_conflicting_window_weights_raises(
    single_day_consumption,
):
    bad_schedule = MultiBandSchedule(
        windows=[
            BandWindow(name="Amber", start_time="07:00", end_time="12:00", weight=0.2),
            BandWindow(name="Amber", start_time="12:00", end_time="16:00", weight=0.3),
        ],
        default_band_name="Green",
        default_weight=0.05,
    )
    curve = DistributionCostCurve(
        revenue=1000.0, alpha=0.4, beta=0.5, schedule=bad_schedule
    )
    with pytest.raises(ValueError, match="Conflicting weights defined for band 'Amber'"):
        curve.calculate_band_rates(single_day_consumption)


def test_from_dno_preset_uses_defaults_and_allows_overrides():
    expected_preset = get_dno_preset(dno="NGED-EMID", charging_year=2026)

    # 1. Pure preset defaults
    c1 = DistributionCostCurve.from_dno_preset("NGED-EMID", charging_year=2026)
    assert c1.revenue == expected_preset.default_revenue
    assert c1.alpha == expected_preset.alpha
    assert c1.beta == expected_preset.beta
    assert c1.dno == expected_preset.dno
    assert c1.schedule == expected_preset.schedule

    # 2. Counterfactual overrides
    c2 = DistributionCostCurve.from_dno_preset(
        "NGED-EMID", charging_year=2026, revenue=100.0, alpha=0.0, beta=1.0
    )
    assert c2.revenue == 100.0
    assert c2.alpha == 0.0
    assert c2.beta == 1.0
    assert c2.schedule == expected_preset.schedule
