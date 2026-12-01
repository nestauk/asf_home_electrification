# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: asf-home-electrification (3.13.16)
#     language: python
#     name: python3
# ---

# %%
import pandas

from asf_home_electrification.tariffs.schedule import BandWindow, MultiBandSchedule
from asf_home_electrification.tariffs.cost_curve import DistributionCostCurve

# %% [markdown]
# ## UK Power Networks London Power Networks example
#
# London has no standing charge component in the 2026 tariff, so the revenue is entirely forward-looking.
#
# Unit green charge is 0p/kWh; amber is 0.489p/kWh; red is 10.892p/kWh. Weights are therefore 0, 0.0448953360..., and 1.
#
# Unit charges only apply on weekdays.

# %%
# First, create the schedule
schedule = MultiBandSchedule(
        default_band_name="Green",
        default_weight=0.0,
        windows=[
            BandWindow("Red", "11:00", "14:00", weight=10.892, days_of_week=(0, 1, 2, 3, 4)),
            BandWindow("Red", "16:00", "19:00", weight=10.892, days_of_week=(0, 1, 2, 3, 4)),
            BandWindow("Amber", "07:00", "23:00", weight=0.489, days_of_week=(0, 1, 2, 3, 4)),
        ],
    )

# %%
# plot schedule
schedule.generate_weights("2026-11-27", "2026-11-28").plot()

# %%
# Now let's figure out what the London Power Networks DUoS revenue is.
gsp_stats = pandas.read_csv("../../../outputs/GSP_Group_consumption_estimates.csv", index_col=0)

# %%
# Get profiles 1 and 2 which cover
# duos years are financial year.
profile1 = (pandas.read_csv("../../../inputs/Default_Period_Profile_Class_Coefficient_380.csv", parse_dates=['Settlement Date'], date_format='%d/%m/%Y')
            .loc[lambda df: (df['Profile Class ID'] == 1) & (df['Settlement Date'] >= '2026-04-01'), :].reset_index(drop=True))

profile2 = (pandas.read_csv("../../../inputs/Default_Period_Profile_Class_Coefficient_380.csv", parse_dates=['Settlement Date'], date_format='%d/%m/%Y')
            .loc[lambda df: (df['Profile Class ID'] == 2) & (df['Settlement Date'] >= '2026-04-01'), :].reset_index(drop=True))

# %%
# Equivalent time period for weights
weights = schedule.generate_weights("2026-04-01", "2027-03-31")

# %%
profiles = pandas.concat([(profile1.drop(columns=['Profile Class ID'])
 .rename(columns={'Default Period Profile Class Coefficient': 'Profile 1 coefficient'})
 .merge(
     profile2.drop(columns=['Profile Class ID']).rename(columns={'Default Period Profile Class Coefficient': 'Profile 2 coefficient'}),
     on=['Settlement Date', 'Settlement Period ID']
     )), weights.to_frame().reset_index()], axis=1)

# %%
# Calculate London-wide Profile consumption
profiles['Profile 1 consumption'] = profiles['Profile 1 coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_C', 'domestic_standard_consumption_GWh'].values[0] * 1_000_000
profiles['Profile 2 consumption'] = profiles['Profile 2 coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_C', 'domestic_e7_consumption_GWh'].values[0] * 1_000_000

# %%
# Calculate domestic revenue estimate
profiles['revenue_£'] = ((profiles['Profile 1 consumption'] * profiles['weight']) + (profiles['Profile 2 consumption'] * profiles['weight'])) / 100

# %%
# Compute domestic revenue ~£178m
revenue = profiles['revenue_£'].sum()
revenue

# %%
## Now setup the distribution cost curve for this DNO license area
cc = DistributionCostCurve(revenue=revenue,
                           alpha=0,
                           beta=1,
                           schedule=MultiBandSchedule(
                               default_band_name="Green",
                               default_weight=0.0,
                               windows=[
                                   BandWindow("Red", "11:00", "14:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                                   BandWindow("Red", "16:00", "19:00", weight=1, days_of_week=(0, 1, 2, 3, 4)),
                                   BandWindow("Amber", "07:00", "23:00", weight=0.489/10.892, days_of_week=(0, 1, 2, 3, 4)),
                                   ],
                              ),
                      dno='_C')


# %%
# Consumption accounting for profile 1 and 2 sources.
def settlement_datetime_from_ids(df: pandas.DataFrame, date_col: str='Settlement Date', settlement_id_col: str='Settlement Period ID') -> pandas.Series:
    """Helper to generate datetime series from date and settlement period IDs."""
    # Create Europe/London midnights as starting points to allow for GMT/BST
    midnights = df[date_col].dt.tz_localize('Europe/London')
    # Workout time deltas to add to midnights
    offset = pandas.to_timedelta((df[settlement_id_col] - 1) * 30, unit='min')
    timestamps = (midnights.dt.tz_convert('UTC') + offset).dt.tz_convert("Europe/London")
    return pandas.Series(timestamps)


consumption = (
    profile1
    .assign(datetime = settlement_datetime_from_ids(profile1))
    .set_index('datetime')
    .loc[:, 'Default Period Profile Class Coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_C', 'domestic_standard_consumption_GWh'].values[0] * 1_000_000
    + profile2
    .assign(datetime = settlement_datetime_from_ids(profile2)).set_index('datetime')
    .loc[:, 'Default Period Profile Class Coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_C', 'domestic_e7_consumption_GWh'].values[0] * 1_000_000
    )

# %%
cost_curve_C_2627 = cc.calculate_cost_curve(consumption)

# %%
# This is a DUOS week in London.
cost_curve_C_2627.groupby([cost_curve_C_2627.index.day_of_week, cost_curve_C_2627.index.hour, cost_curve_C_2627.index.minute])['total_p_per_kwh'].mean().plot()


# %% [markdown]
# ### A better way
#
# As this is clear very fiddly, I've implemented 'presets' as a starting point.
#
# We still need consumption information for the DNO license area though to be able to estimate distribution costs by band.

# %%
# Consumption accounting for profile 1 and 2 sources.
def settlement_datetime_from_ids(df: pandas.DataFrame, date_col: str='Settlement Date', settlement_id_col: str='Settlement Period ID') -> pandas.Series:
    """Helper to generate datetime series from date and settlement period IDs."""
    # Create Europe/London midnights as starting points to allow for GMT/BST
    midnights = df[date_col].dt.tz_localize('Europe/London')
    # Workout time deltas to add to midnights
    offset = pandas.to_timedelta((df[settlement_id_col] - 1) * 30, unit='min')
    timestamps = (midnights.dt.tz_convert('UTC') + offset).dt.tz_convert("Europe/London")
    return pandas.Series(timestamps)


consumption = (
    profile1
    .assign(datetime = settlement_datetime_from_ids(profile1))
    .set_index('datetime')
    .loc[:, 'Default Period Profile Class Coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_C', 'domestic_standard_consumption_GWh'].values[0] * 1_000_000
    + profile2
    .assign(datetime = settlement_datetime_from_ids(profile2)).set_index('datetime')
    .loc[:, 'Default Period Profile Class Coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_C', 'domestic_e7_consumption_GWh'].values[0] * 1_000_000
    )

# %%
dno = DistributionCostCurve.from_dno_preset(dno='c', charging_year=2026)

# %%
dno.calculate_band_rates(consumption)

# %%
# No standing charge
dno.calculate_standing_charge(2_251_976)

# %% [markdown]
# ### Lets look at a DNO that has a different profile

# %%
consumption = (
    profile1
    .assign(datetime = settlement_datetime_from_ids(profile1))
    .set_index('datetime')
    .loc[:, 'Default Period Profile Class Coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_D', 'domestic_standard_consumption_GWh'].values[0] * 1_000_000
    + profile2
    .assign(datetime = settlement_datetime_from_ids(profile2)).set_index('datetime')
    .loc[:, 'Default Period Profile Class Coefficient'] * gsp_stats.loc[lambda df: df['gsp_group'] == '_D', 'domestic_e7_consumption_GWh'].values[0] * 1_000_000
    )

# %%
dno = DistributionCostCurve.from_dno_preset(dno='d', charging_year=2026)

# %%
dno.calculate_band_rates(consumption)

# %%
# standing charge
dno.calculate_standing_charge(1_461_637)

# %%
# Cost curve for 26/27 North Wales, Merseyside
cost_curve_D_2627 = dno.calculate_cost_curve(consumption)

# %%
# This is a DUOS week in North Wales, Merseyside.
cost_curve_D_2627.groupby([cost_curve_D_2627.index.day_of_week, cost_curve_D_2627.index.hour, cost_curve_D_2627.index.minute])['total_p_per_kwh'].mean().plot()
