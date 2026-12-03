from abc import ABC, abstractmethod
from typing import Optional

import pandas

from asf_home_electrification.tariffs.schedule import WeightingSchedule, MultiBandSchedule
from asf_home_electrification.tariffs.presets import get_dno_preset


class NetworkCostCurve(ABC):
    """Abstract base class for network tariff cost curves (transmission / distribution).

    Splits allowed revenue between a forward-looking/locational time-of-use component
    (weighted by `schedule`) and a residual component (split between volumetric and
    daily standing charges).

    Attributes:
        revenue: Total domestic network revenue in £.
        alpha: Balancing factor directing cost recovery proportionately to the
            time-of-use/locational signal (alpha=0) or the residual (alpha=1).
        beta: Balancing factor directing the residual to either a volumetric (beta=0)
            or standing (beta=1) charge.
        schedule: Optional WeightingSchedule defining half-hourly rate weights.
    """
    _tou_label: str = "ToU"  # Overridden in subclasses for clearer __str__
    def __init__(
        self,
        revenue: float,
        alpha: float,
        beta: float,
        schedule: Optional[WeightingSchedule] = None,
        dno: Optional[str] = None,
    ) -> None:
        self.revenue = revenue
        self.alpha = alpha
        self.beta = beta
        self.schedule = schedule
        self.dno = dno

    @property
    def revenue(self) -> float:
        return self._revenue

    @revenue.setter
    def revenue(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"revenue must be a non-negative number, got {value!r}")
        self._revenue = float(value)

    @property
    def alpha(self) -> float:
        return self._alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 <= value <= 1.0):
            raise ValueError(f"alpha must be between 0 and 1, got {value}")
        self._alpha = float(value)

    @property
    def beta(self) -> float:
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 <= value <= 1.0):
            raise ValueError(f"beta must be between 0 and 1, got {value}")
        self._beta = float(value)

    @property
    def dno(self) -> Optional[str]:
        return self._dno

    @dno.setter
    def dno(self, value: Optional[str]) -> None:
        if value is None:
            self._dno = None
            return
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"dno must be None or a non-empty string, got {value!r}")
        self._dno = value.strip()

    @property
    def _tou_revenue(self) -> float:
        """Revenue (£) recovered via the forward-looking / locational signal."""
        return self.revenue * (1.0 - self.alpha)

    @property
    def residual_revenue(self) -> float:
        """Revenue (£) recovered via residual charges."""
        return self.revenue * self.alpha

    @property
    def residual_standing_revenue(self) -> float:
        """Total residual revenue (£) recovered via daily standing charges."""
        return self.residual_revenue * self.beta

    @property
    def residual_volumetric_revenue(self) -> float:
        """Total residual revenue (£) recovered via flat volumetric charges."""
        return self.residual_revenue * (1.0 - self.beta)

    def calculate_standing_charge(self, number_of_meters: int, days: int = 365) -> float:
            """Calculates the standing charge in p/meter/day.
            
            Args:
                number_of_meters: Number of meters over which to spread the standing charge.
                days: Denominator for daily charges (default: 365)
            """
            if number_of_meters <= 0:
                raise ValueError("Number of meters must be a positive integer.")
    
            if days <= 0:
                raise ValueError("days must be a positive integer.")
    
            return self.residual_standing_revenue * 100 / number_of_meters / days

    def calculate_residual_volumetric_charge(self, total_consumption_kwh: float) -> float:
            """Calculates the flat volumetric charge from the residual in p/kWh.
            
            Args:
                total_consumption_kwh: total consumption over which to spread the residual (kWh).
            """
            if total_consumption_kwh <= 0:
                raise ValueError("Total consumption must be a positive number.")
    
            return self.residual_volumetric_revenue * 100 / total_consumption_kwh

    @staticmethod
    def _validate_consumption_series(consumption_kwh: pandas.Series) -> None:
        """Validate that consumption data is a non-empty Series with a DatetimeIndex.

        Args:
            consumption_kwh: Time-series of energy consumption values in kWh.

        Raises:
            TypeError: If `consumption_kwh` is not a pandas Series or lacks a DatetimeIndex.
            ValueError: If `consumption_kwh` is empty.
        """
        if not isinstance(consumption_kwh, pandas.Series):
            raise TypeError(
                f"consumption_kwh must be a pandas Series, got {type(consumption_kwh).__name__}."
                )

        if consumption_kwh.empty:
            raise ValueError("consumption_kwh cannot be empty.")

        if not isinstance(consumption_kwh.index, pandas.DatetimeIndex):
            raise TypeError(
                f"consumption_kwh must have a DatetimeIndex, got {type(consumption_kwh.index).__name__}."
                )

    def get_weights(self, start_date: str, end_date: str) -> pandas.Series:
        """Generates weights from schedule defining peak periods."""
        if not self.schedule:
            raise ValueError(
                "You have not specified a WeightingSchedule, pass one to 'schedule' on object creation."
                )
        return self.schedule.generate_weights(start_date, end_date)

    def _resolve_weights(
        self,
        consumption_kwh: pandas.Series,
        weights: Optional[pandas.Series] = None,
    ) -> pandas.Series:
        """Get or validate precomputed weights aligned with `consumption_kwh`."""
        if weights is None:
            weights = self.get_weights(
                consumption_kwh.index.min().strftime("%Y-%m-%d"),
                consumption_kwh.index.max().strftime("%Y-%m-%d"),
            )
        if not consumption_kwh.index.equals(weights.index):
            raise ValueError("schedule index and consumption index do not match.")
        return weights

    def _calculate_weighted_base_rate(
        self,
        consumption_kwh: pandas.Series,
        weights: Optional[pandas.Series] = None,
    ) -> float:
        """Calculates the base unit rate (p/kWh per unit of weight) for the tou revenue."""
        self._validate_consumption_series(consumption_kwh)

        if self._tou_revenue <= 0.0:
            return 0.0

        resolved_weights = self._resolve_weights(consumption_kwh, weights)
        weighted_consumption = (consumption_kwh * resolved_weights).sum()

        if weighted_consumption <= 0:
            raise ValueError("Total consumption during weighted periods must be > 0.")

        return (self._tou_revenue * 100) / weighted_consumption

    @abstractmethod
    def calculate_cost_curve(
        self,
        consumption_kwh: pandas.Series,
        residual_consumption_kwh: Optional[float] = None,
        weights: Optional[pandas.Series] = None,
    ) -> pandas.DataFrame:
        """Returns the unit rate (p/kWh) for every settlement period."""
        pass

    def __repr__(self) -> str:
        parts = [
            f"revenue={self.revenue!r}",
            f"alpha={self.alpha!r}",
            f"beta={self.beta!r}",
        ]
        if self.schedule is not None:
            parts.append(f"schedule={self.schedule!r}")
        if self.dno is not None:
            parts.append(f"dno={self.dno!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def __str__(self) -> str:
        header = f"{type(self).__name__}"
        if self.dno:
            header += f" [{self.dno}]"

        tou_pct = (1.0 - self.alpha) * 100
        res_pct = self.alpha * 100
        vol_pct = (1.0 - self.beta) * 100
        std_pct = self.beta * 100

        schedule_desc = type(self.schedule).__name__ if self.schedule is not None else "None"

        return (
            f"{header}\n"
            f"  Total revenue: £{self.revenue:,.2f}\n"
            f"  Recovery split (alpha={self.alpha:.2f}): "
            f"{tou_pct:.0f}% {self._tou_label} (£{self._tou_revenue:,.2f}) | "
            f"{res_pct:.0f}% Residual (£{self.residual_revenue:,.2f})\n"
            f"  Residual split (beta={self.beta:.2f}): "
            f"{vol_pct:.0f}% Volumetric (£{self.residual_volumetric_revenue:,.2f}) | "
            f"{std_pct:.0f}% Standing (£{self.residual_standing_revenue:,.2f})\n"
            f"  Schedule: {schedule_desc}"
        )
        

class TransmissionCostCurve(NetworkCostCurve):
    """Define a transmission cost curve.
    
    A transmission cost curve must be defined with a schedule is there is any locational demand revenue,
    (e.g. if alpha < 1). If there is only residual revenue a schedule is not required.

    Attributes:
        revenue: Total domestic transmission revenue in £.
        alpha: Balancing factor that directs cost recovery proportionately to the locational demand (alpha=0) or the residual (alpha=1).
        beta: Balancing factor that directs the residual to either a volumetric (0) or standing (1) charge.
        schedule: Optional WeightingSchedule that defines when peak periods occur.
    """
    _tou_label = "Locational"

    @property
    def locational_revenue(self) -> float:
        """Transmission-specific name from abstract class."""
        return self._tou_revenue

    def calculate_peak_locational_rate(
        self,
        consumption_kwh: pandas.Series,
        weights: Optional[pandas.Series] = None,
    ) -> float:
        """Calculates the unit rate applied to active settlement periods in p/kWh.
        
        The consumption_kwh argument should be a pandas Series with a datetime index of settlement periods.

        The consumption_kwh index min and max are used to create the weights and so must not have gaps.

        Args:
            consumption_kwh: Half-hourly consumption volumes as a pandas Series.
            weights: Optionally provide precomputed weights.
        """
        return self._calculate_weighted_base_rate(consumption_kwh, weights)

    def calculate_cost_curve(
        self,
        consumption_kwh: pandas.Series,
        residual_consumption_kwh: Optional[float] = None,
        weights: Optional[pandas.Series] = None,
    ) -> pandas.DataFrame:
        """Returns the unit rate (p/kWh) for every settlement period.
                
        The consumption_kwh argument should be a pandas Series with a datetime index of settlement periods.
        
        The consumption_kwh index min and max are used to create the weights and so must not have gaps.

        If residual_consumption_kwh is None, volumetric residual uses consumption_kwh if needed.

        Args:
            consumption_kwh: Half-hourly consumption volumes as a pandas Series.
            residual_consumption_kwh: optional total consumption value used for volumetric residual.
            weights: optionally provide pre-computed weights.
        """
        self._validate_consumption_series(consumption_kwh)

        if self.locational_revenue > 0:
            resolved_weights = self._resolve_weights(consumption_kwh, weights)
            peak_rate = self.calculate_peak_locational_rate(consumption_kwh, resolved_weights)
            locational_series = resolved_weights * peak_rate
        else:
            locational_series = 0.0

        if (residual_consumption_kwh is not None) and (self.residual_volumetric_revenue > 0):
            residual_rate = self.calculate_residual_volumetric_charge(residual_consumption_kwh)
        elif self.residual_volumetric_revenue > 0:
            residual_rate = self.calculate_residual_volumetric_charge(consumption_kwh.sum())
        else:
            residual_rate = 0.0

        curve = pandas.DataFrame(
            {
                "locational_p_per_kwh": locational_series,
                "residual_p_per_kwh": residual_rate,
            },
            index=consumption_kwh.index,
        )
        curve["total_p_per_kwh"] = curve["locational_p_per_kwh"] + curve["residual_p_per_kwh"]
        return curve


class DistributionCostCurve(NetworkCostCurve):
    """Define a distribution cost curve (DUoS / CDCM).

    Splits DNO domestic distribution revenue between a forward-looking time-of-use
    component (e.g. Red/Amber/Green bands via MultiBandSchedule, when alpha < 1) and
    a residual component (split via beta between volumetric and standing charges).

    Attributes:
        revenue: Total domestic distribution revenue in £ (for the DNO / region).
        alpha: Balancing factor directing cost recovery proportionately to the
            forward-looking ToU signal (alpha=0) or the residual (alpha=1).
        beta: Balancing factor directing the residual to either a volumetric (beta=0)
            or standing (beta=1) charge.
        schedule: Optional WeightingSchedule (typically MultiBandSchedule) defining
            relative rate weights across settlement periods.
        dno: Optional DNO region identifier (e.g. 'UKPN-EPN', 'ENWL').
    """
    _tou_label = "Forward-looking ToU"
    
    @property
    def forward_looking_revenue(self) -> float:
        """Revenue (£) recovered via forward-looking time-of-use unit rates."""
        return self._tou_revenue

    def calculate_base_tou_rate(
        self,
        consumption_kwh: pandas.Series,
        weights: Optional[pandas.Series] = None,
    ) -> float:
        """Calculates the base scalar rate (p/kWh per unit of weight) for forward-looking ToU charges.

        For a schedule where Red has weight 1.0, this equals the Red forward-looking unit rate.
        """
        return self._calculate_weighted_base_rate(consumption_kwh, weights)

    def calculate_band_rates(
        self,
        consumption_kwh: pandas.Series,
        residual_consumption_kwh: Optional[float] = None,
        weights: Optional[pandas.Series] = None,
    ) -> dict[str, dict[str, float]]:
        """Summarises forward-looking, residual, and total unit rates (p/kWh) per band.

        Requires `self.schedule` to be a `MultiBandSchedule` so band names and weights
        can be inspected.
        """
        if not isinstance(self.schedule, MultiBandSchedule):
            raise TypeError(
                "calculate_band_rates requires schedule to be a MultiBandSchedule instance."
            )

        self._validate_consumption_series(consumption_kwh)
        base_rate = self.calculate_base_tou_rate(consumption_kwh, weights)

        if self.residual_volumetric_revenue > 0:
            denom = (
                residual_consumption_kwh
                if residual_consumption_kwh is not None
                else consumption_kwh.sum()
            )
            residual_rate = self.calculate_residual_volumetric_charge(denom)
        else:
            residual_rate = 0.0

        band_weights: dict[str, float] = {
            self.schedule.default_band_name: self.schedule.default_weight
        }
        for window in self.schedule.windows:
            if window.name in band_weights and band_weights[window.name] != window.weight:
                raise ValueError(
                    f"Conflicting weights defined for band '{window.name}': "
                    f"{band_weights[window.name]} vs {window.weight}."
                )
            band_weights[window.name] = window.weight

        return {
            band_name: {
                "forward_looking_p_per_kwh": base_rate * weight,
                "residual_p_per_kwh": residual_rate,
                "total_p_per_kwh": (base_rate * weight) + residual_rate,
            }
            for band_name, weight in band_weights.items()
        }

    def calculate_cost_curve(
        self,
        consumption_kwh: pandas.Series,
        residual_consumption_kwh: Optional[float] = None,
        weights: Optional[pandas.Series] = None,
    ) -> pandas.DataFrame:
        """Returns the unit rate (p/kWh) for every settlement period.
                        
        The consumption_kwh argument should be a pandas Series with a datetime index of settlement periods.
        
        The consumption_kwh index min and max are used to create the weights and so must not have gaps.

        If residual_consumption_kwh is None, volumetric residual uses consumption_kwh if needed.

        Args:
            consumption_kwh: Half-hourly consumption volumes as a pandas Series.
            residual_consumption_kwh: optional total consumption value used for volumetric residual.
            weights: optionally provide pre-computed weights."""
        self._validate_consumption_series(consumption_kwh)

        if self.forward_looking_revenue > 0:
            resolved_weights = self._resolve_weights(consumption_kwh, weights)
            base_rate = self.calculate_base_tou_rate(consumption_kwh, resolved_weights)
            tou_series = resolved_weights * base_rate
        else:
            tou_series = 0.0

        if (residual_consumption_kwh is not None) and (self.residual_volumetric_revenue > 0):
            residual_rate = self.calculate_residual_volumetric_charge(residual_consumption_kwh)
        elif self.residual_volumetric_revenue > 0:
            residual_rate = self.calculate_residual_volumetric_charge(consumption_kwh.sum())
        else:
            residual_rate = 0.0

        curve = pandas.DataFrame(
            {
                "tou_p_per_kwh": tou_series,
                "residual_p_per_kwh": residual_rate,
            },
            index=consumption_kwh.index,
        )
        curve["total_p_per_kwh"] = curve["tou_p_per_kwh"] + curve["residual_p_per_kwh"]
        return curve

    @classmethod
    def from_dno_preset(
        cls,
        dno: str,
        charging_year: int = 2026,
        revenue: Optional[float] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> "DistributionCostCurve":
        """Instantiate a DistributionCostCurve from a registered DNO preset.

        Any explicit `revenue`, `alpha`, or `beta` argument overrides the preset default,
        allowing counterfactual tariff designs to reuse the DNO's time-of-use schedule.

        Args:
            dno: name of DNO of interest
            charging_year: charging year of interest
            revenue: override preset revenue with new revenue
            alpha: override preset alpha with new alpha
            beta: override preset beta with new beta
        """
        preset = get_dno_preset(dno=dno, charging_year=charging_year)

        resolved_revenue = preset.default_revenue if revenue is None else revenue
        if resolved_revenue is None:
            raise ValueError(
                f"Preset ({preset.dno}, {preset.charging_year}) has no default_revenue; "
                "you must pass `revenue` explicitly."
            )

        return cls(
            revenue=resolved_revenue,
            alpha=preset.alpha if alpha is None else alpha,
            beta=preset.beta if beta is None else beta,
            schedule=preset.schedule,
            dno=preset.dno,
        )
