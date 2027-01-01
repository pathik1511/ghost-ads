# Changelog

## 0.1.0 (2027-01-01)

First release.

- Lift estimators: `itt`, `psa`, `ghost_ads` and `predicted_ghost_ads`, each with absolute and relative lift and 95% intervals. `naive` is included to show its bias, and always warns.
- `check` finds uneven groups, prediction errors and control users who saw the ad.
- `users_needed` gives the sample size for ghost ads and for ITT.
- BigQuery SQL that turns customer-level tables into the totals the estimators need.
- A simulator with known true lift, and four release gates that every version must pass.
- No dependencies. Requires Python 3.11 or later.

Known limit: with very few purchases, the relative interval from `predicted_ghost_ads` is too wide. See the limits in the README.
