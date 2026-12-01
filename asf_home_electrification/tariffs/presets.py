from typing import Optional, Iterable

from asf_home_electrification.tariffs.schedule import BandWindow, MultiBandSchedule

def _normalize_dno_key(identifier: str) -> str:
    """Normalize DNO / GSP identifiers so '_C', 'c', and 'C' map identically."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("DNO identifier must be a non-empty string.")
    return identifier.strip().lstrip("_").upper()

class DNOPreset:
    """Stores baseline parameters and schedule for a DNO in a given charging year.

    Args:
        dno: Canonical DNO identifier (e.g. 'LOND', 'EELC').
        charging_year: Start year of the GB charging year (e.g. 2026 for 2026/27).
        schedule: MultiBandSchedule defining Red/Amber/Green windows and relative weights.
        alpha: Default balancing factor between forward-looking ToU (0) and residual (1).
        beta: Default residual balancing factor between volumetric (0) and standing charge (1).
        aliases: Optional alternative identifiers (e.g. GSP group letters like '_C' or 'C',
            or full licensee codes like 'UKPN-LPN').
        default_revenue: Optional baseline domestic allowed revenue in £.
        default_meters: Optional baseline domestic meter count.
    """

    def __init__(
        self,
        dno: str,
        charging_year: int,
        schedule: MultiBandSchedule,
        alpha: float,
        beta: float,
        aliases: Iterable[str] = (),
        default_revenue: Optional[float] = None,
        default_meters: Optional[int] = None,
    ) -> None:
        if not isinstance(dno, str) or not dno.strip():
            raise ValueError("dno must be a non-empty string.")
        if isinstance(charging_year, bool) or not isinstance(charging_year, int):
            raise ValueError(f"charging_year must be an integer, got {charging_year!r}.")
        if not isinstance(schedule, MultiBandSchedule):
            raise TypeError("schedule must be a MultiBandSchedule instance.")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be between 0 and 1, got {beta}.")
        if default_revenue is not None and default_revenue < 0:
            raise ValueError(f"default_revenue must be non-negative, got {default_revenue}.")
        if default_meters is not None and default_meters <= 0:
            raise ValueError(f"default_meters must be positive, got {default_meters}.")

        self.dno = dno.strip()
        self.charging_year = charging_year
        self.schedule = schedule
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.aliases = tuple(
            dict.fromkeys(
                a.strip().upper()
                for a in aliases
                if _normalize_dno_key(a) != _normalize_dno_key(self.dno)
            )
        )
        self.default_revenue = float(default_revenue) if default_revenue is not None else None
        self.default_meters = default_meters

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"dno={self.dno!r}, charging_year={self.charging_year!r}, "
            f"alpha={self.alpha!r}, beta={self.beta!r})"
        )


# Canonical presets stored once per (canonical_dno, charging_year)
_PRESET_LIST: tuple[DNOPreset, ...] = (
    DNOPreset(
        dno="LOND",
        aliases=("_C", "UKPN-LPN"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.0,
            windows=[
                BandWindow("Red", "11:00", "14:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "23:00", weight=0.489/10.892, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.0,
        beta=1.0,
        default_revenue=177_806_391,
        default_meters=2_251_976,
    ),
    DNOPreset(
        dno="LOND",
        aliases=("_C", "UKPN-LPN"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.0,
            windows=[
                BandWindow("Red", "11:00", "14:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "23:00", weight=1.243/12.197, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.0,
        beta=1.0,
        default_revenue=215_349_520,
        default_meters=2_251_976,
    ),
    DNOPreset(
        dno="EELC",
        aliases=("_A", "UKPN-EPN"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.244/15.491,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "23:00", weight=1.907/15.491, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.2520349623655431,
        beta=1.0,
        default_revenue=476_169_916,
        default_meters=3_633_133,
    ),
    DNOPreset(
        dno="EELC",
        aliases=("_A", "UKPN-EPN"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.333/15.087,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "23:00", weight=2.472/15.087, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.2881259983549076,
        beta=1.0,
        default_revenue=542_171_904,
        default_meters=3_633_133,
    ),
    DNOPreset(
        dno="SEEB",
        aliases=("_J", "UKPN-SPN"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.238/21.230,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "23:00", weight=0.768/21.230, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.24934555187079122,
        beta=1.0,
        default_revenue=315_778_112,
        default_meters=2_256_487,
    ),
    DNOPreset(
        dno="SEEB",
        aliases=("_J", "UKPN-SPN"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.336/21.462,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "23:00", weight=0.980/21.462, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.3147191540026022,
        beta=1.0,
        default_revenue=364_808_841,
        default_meters=2_256_487,
    ),
    DNOPreset(
        dno="EMEB",
        aliases=("_B", "NGED-EMID"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.092/11.880,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "21:00", weight=1.538/11.880, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.3225077839649432,
        beta=1.0,
        default_revenue=259_012_748,
        default_meters=2_689_298,
    ),
    DNOPreset(
        dno="EMEB",
        aliases=("_B", "NGED-EMID"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.125/12.755,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "21:00", weight=1.521/12.755, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.393516674295893,
        beta=1.0,
        default_revenue=306_314_114,
        default_meters=2_689_298,
    ),
    DNOPreset(
        dno="MIDE",
        aliases=("_E", "NGED-WMID"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.194/11.064,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "21:00", weight=1.418/11.064, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.4370896925278004,
        beta=1.0,
        default_revenue=282_083_924,
        default_meters=2_440_731,
    ),
    DNOPreset(
        dno="MIDE",
        aliases=("_E", "NGED-WMID"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.188/12.080,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "21:00", weight=1.519/12.080, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.4657294273651984,
        beta=1.0,
        default_revenue=320_974_911,
        default_meters=2_440_731,
    ),
    DNOPreset(
        dno="SWAE",
        aliases=("_K", "NGED-SWAL"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.294/18.538,
            windows=[
                BandWindow("Red", "17:00", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "22:00", weight=1.530/18.538, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "12:00", "13:00", weight=1.530/18.538, days_of_week=(5, 6)),
                BandWindow("Amber", "16:00", "21:00", weight=1.530/18.538, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.3338135063990273,
        beta=1.0,
        default_revenue=140_984_474,
        default_meters=1_073_592,
    ),
    DNOPreset(
        dno="SWAE",
        aliases=("_K", "NGED-SWAL"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.344/19.172,
            windows=[
                BandWindow("Red", "17:00", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "22:00", weight=1.769/19.172, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "12:00", "13:00", weight=1.769/19.172, days_of_week=(5, 6)),
                BandWindow("Amber", "16:00", "21:00", weight=1.769/19.172, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.3870969027585658,
        beta=1.0,
        default_revenue=164_297_521,
        default_meters=1_073_592,
    ),
    DNOPreset(
        dno="SWEB",
        aliases=("_L", "NGED-SWES"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.198/22.754,
            windows=[
                BandWindow("Red", "17:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "21:30", weight=1.814/22.754, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:30", "19:30", weight=1.814/22.754, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.3172909177531621,
        beta=1.0,
        default_revenue=224_879_504,
        default_meters=1_555_175,
    ),
    DNOPreset(
        dno="SWEB",
        aliases=("_L", "NGED-SWES"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.200/25.395,
            windows=[
                BandWindow("Red", "17:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:30", "21:30", weight=2.026/25.395, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:30", "19:30", weight=2.026/25.395, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.372023778014554,
        beta=1.0,
        default_revenue=272_052_601,
        default_meters=1_555_175,
    ),
    DNOPreset(
        dno="YELG",
        aliases=("_M", "NPG-YORK"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.212/6.786,
            windows=[
                BandWindow("Red", "16:00", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:00", weight=1.819/6.786, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.5566707248878051,
        beta=1.0,
        default_revenue=262_621_310,
        default_meters=2_221_466,
    ),
    DNOPreset(
        dno="YELG",
        aliases=("_M", "NPG-YORK"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.249/7.705,
            windows=[
                BandWindow("Red", "16:00", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:00", weight=1.886/7.705, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.5526741396068822,
        beta=1.0,
        default_revenue=286_673_821,
        default_meters=2_221_466,
    ),
    DNOPreset(
        dno="NEEB",
        aliases=("_F", "NPG-NORT"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.240/11.239,
            windows=[
                BandWindow("Red", "16:00", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:00", weight=1.702/11.239, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.48964010292444315,
        beta=1.0,
        default_revenue=209_267_571,
        default_meters=1_562_205,
    ),
    DNOPreset(
        dno="NEEB",
        aliases=("_F", "NPG-NORT"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.314/11.471,
            windows=[
                BandWindow("Red", "16:00", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:00", weight=1.853/11.471, days_of_week=(0, 1, 2, 3, 4)),
            ],
        ),
        alpha=0.5277932069012816,
        beta=1.0,
        default_revenue=238_218_582,
        default_meters=1_562_205,
    ),
    DNOPreset(
        dno="SPOW",
        aliases=("_N", "SPEN-SPD"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.036/13.091,
            windows=[
                BandWindow("Red", "16:30", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:30", weight=1.423/13.091, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:00", "20:00", weight=1.423/13.091, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.49170467073840307,
        beta=1.0,
        default_revenue=263_593_574,
        default_meters=2_016_448,
    ),
    DNOPreset(
        dno="SPOW",
        aliases=("_N", "SPEN-SPD"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.032/12.718,
            windows=[
                BandWindow("Red", "16:30", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:30", weight=1.354/12.718, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:00", "20:00", weight=1.354/12.718, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.5474537676188338,
        beta=1.0,
        default_revenue=285_821_969,
        default_meters=2_016_448,
    ),
    DNOPreset(
        dno="MANW",
        aliases=("_D", "SPEN-SPM"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.484/15.389,
            windows=[
                BandWindow("Red", "16:30", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:30", weight=3.360/15.389, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:00", "20:00", weight=3.360/15.389, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.4267879314037598,
        beta=1.0,
        default_revenue=293_756_985,
        default_meters=1_461_637,
    ),
    DNOPreset(
        dno="MANW",
        aliases=("_D", "SPEN-SPM"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.464/15.969,
            windows=[
                BandWindow("Red", "16:30", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "08:00", "22:30", weight=3.454/15.969, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:00", "20:00", weight=3.454/15.969, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.43500906207838985,
        beta=1.0,
        default_revenue=306_724_070,
        default_meters=1_461_637,
    ),
    DNOPreset(
        dno="HYDE",
        aliases=("_P", "SSEN-SHEPD"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.857/11.447,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "21:00", weight=3.993/11.447, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "12:00", "20:00", weight=3.993/11.447, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.24514854210151893,
        beta=1.0,
        default_revenue=138_948_026,
        default_meters=792_889,
    ),
    DNOPreset(
        dno="HYDE",
        aliases=("_P", "SSEN-SHEPD"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=1.073/13.849,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "21:00", weight=5.036/13.849, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "12:00", "20:00", weight=5.036/13.849, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.2644600568299622,
        beta=1.0,
        default_revenue=176_951_874,
        default_meters=792_889,
    ),
    DNOPreset(
        dno="SOUT",
        aliases=("_H", "SSEN-SEPD"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.095/14.017,
            windows=[
                BandWindow("Red", "16:30", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "22:00", weight=1.866/14.017, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "09:30", "21:30", weight=1.866/14.017, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.15836706115181176,
        beta=1.0,
        default_revenue=369_311_872,
        default_meters=3_034_809,
    ),
    DNOPreset(
        dno="SOUT",
        aliases=("_H", "SSEN-SEPD"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.155/12.981,
            windows=[
                BandWindow("Red", "16:30", "19:30", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "07:00", "22:00", weight=2.124/12.981, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "09:30", "21:30", weight=2.124/12.981, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.2797764899117595,
        beta=1.0,
        default_revenue=437_101_261,
        default_meters=3_034_809,
    ),
    DNOPreset(
        dno="NORW",
        aliases=("_G", "ENWL"),
        charging_year=2026,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.150/16.206,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "09:00", "20:30", weight=2.565/16.206, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:00", "19:00", weight=2.565/16.206, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.10193396872607707,
        beta=1.0,
        default_revenue=240_936_673,
        default_meters=2_336_342,
    ),
    DNOPreset(
        dno="NORW",
        aliases=("_G", "ENWL"),
        charging_year=2027,
        schedule=MultiBandSchedule(
            default_band_name="Green",
            default_weight=0.169/20.135,
            windows=[
                BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "09:00", "20:30", weight=3.064/20.135, days_of_week=(0, 1, 2, 3, 4)),
                BandWindow("Amber", "16:00", "19:00", weight=3.064/20.135, days_of_week=(5, 6)),
            ],
        ),
        alpha=0.24247013131136586,
        beta=1.0,
        default_revenue=349_940_483,
        default_meters=2_336_342,
    ),
)

# Build lookup tables at import time and guard against accidental alias collisions
DNO_PRESETS: dict[tuple[str, int], DNOPreset] = {}
_DNO_ALIASES: dict[str, str] = {}

for _preset in _PRESET_LIST:
    _key = (_preset.dno, _preset.charging_year)
    if _key in DNO_PRESETS:
        raise ValueError(f"Duplicate preset registered for {_key}.")
    DNO_PRESETS[_key] = _preset

    for _identifier in (_preset.dno, *_preset.aliases):
        _norm = _normalize_dno_key(_identifier)
        if _norm in _DNO_ALIASES and _DNO_ALIASES[_norm] != _preset.dno:
            raise ValueError(
                f"Alias '{_identifier}' conflicts between '{_DNO_ALIASES[_norm]}' and '{_preset.dno}'."
            )
        _DNO_ALIASES[_norm] = _preset.dno

def resolve_dno_code(identifier: str) -> str:
    """Resolve any DNO name or GSP group code (e.g. '_C', 'C', 'lond') to its canonical DNO code."""
    norm = _normalize_dno_key(identifier)
    if norm not in _DNO_ALIASES:
        supported = ", ".join(
            f"{p.dno} ({'/'.join(p.aliases)})" if p.aliases else p.dno
            for p in {p.dno: p for p in DNO_PRESETS.values()}.values()
        )
        raise KeyError(f"Unknown DNO identifier '{identifier}'. Supported DNOs: [{supported}].")
    return _DNO_ALIASES[norm]


def get_dno_preset(dno: str, charging_year: int) -> DNOPreset:
    """Retrieve a registered DNOPreset by canonical code or alias."""
    canonical_dno = resolve_dno_code(dno)
    key = (canonical_dno, charging_year)
    if key not in DNO_PRESETS:
        available_years = sorted(y for d, y in DNO_PRESETS if d == canonical_dno)
        raise KeyError(
            f"No preset found for DNO '{canonical_dno}' (from '{dno}') in charging year {charging_year}. "
            f"Available years for {canonical_dno}: {available_years}."
        )
    return DNO_PRESETS[key]
