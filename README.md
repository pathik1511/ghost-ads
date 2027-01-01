# ghost-ads

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pathik1511/ghost-ads/blob/main/examples/quickstart.ipynb)

**Did the ads create sales, or did they reach people who were going to buy anyway?**

Ads are shown to people who look likely to buy. Compare the people who saw an ad with the people who did not, and the ad takes credit for sales it did not cause.

![The naive comparison reports 66% lift when the true lift is 10%](https://raw.githubusercontent.com/pathik1511/ghost-ads/main/docs/lift.svg)

In this simulated test, ads really raise purchases by 10%. The naive comparison reports 66%. Run the same campaign with ads that do nothing, and it still reports 51%.

The fix is a holdout test. Put a random group of users in control, show them no ads, and log who *would have* seen one (a "ghost ad"). Then compare like with like. `ghost-ads` does that calculation from ten columns of totals, using only built-in Python.

**Status: alpha.** Names may still change in later versions.

## Example

Requires Python 3.11 or later and Git. The package is not on PyPI yet, so install it from GitHub:

```
python -m pip install git+https://github.com/pathik1511/ghost-ads@v0.1.0
```

```python
from ghost_ads.estimators import Row, ghost_ads

# treated, predicted, ghost, stratum, n, sum_y, sum_y2, n_exposed, sum_xy, sum_xy2
ads = Row(True, True, False, 0, 499_376, 10_341, 10_341, 99_899, 3_038, 3_038)
no_ads = Row(False, True, True, 0, 100_001, 2_817, 2_817, 0, 0, 0)
lift = ghost_ads([ads, no_ads]).relative
print(f"Lift {lift.value:.1%}, 95% interval {lift.low:.1%} to {lift.high:.1%}")
```

```text
Lift 8.0%, 95% interval 2.6% to 13.6%
```

These are the totals behind the chart. Of 99,899 treatment users who saw the ad, 3,038 bought. Of 100,001 control users who would have seen it, 2,817 bought.

The [quickstart notebook](https://github.com/pathik1511/ghost-ads/blob/main/examples/quickstart.ipynb) runs a whole test from start to finish on made-up customers.

## Which method to use

| Function | Compares | Use it when |
|---|---|---|
| `ghost_ads` | Treatment users who saw the ad, and control users who would have | You control which ad is finally shown, so the ghost log is exact |
| `psa` | Treatment users who saw the ad, and control users shown a charity ad instead | You run charity ads (PSAs), and both ads are delivered the same way |
| `predicted_ghost_ads` | Everyone predicted to see the ad in each group, scaled up by how many really did | Someone else, such as the website, can still reject the ad. Log the prediction the same way in both groups |
| `itt` | Everyone in treatment, and everyone in control | You have no exposure log for control |
| `naive` | Users who did and did not see the ad | Never for a decision. It shows how large the bias is, and always warns |

Each returns `absolute` lift, `relative` lift and `warnings`. Each lift has a `value`, `se`, `low` and `high`.

- `itt` answers a different question. It averages over everyone, including users who never saw an ad, so its lift is smaller.
- `ghost_ads` is biased when a website can reject your ad. Treatment then counts only the ads that were really shown, but control counts every ad that was chosen.
- `predicted_ghost_ads` covers only exposed users who were predicted to be exposed. It misses any effect on the others, and warns when there are some.
- `psa` fails when the ad platform optimizes delivery, because the two ads then reach different people.

## Your own data

[`sql/bigquery.sql`](https://github.com/pathik1511/ghost-ads/blob/main/sql/bigquery.sql) turns customer-level tables into these totals. It counts each customer once, and keeps customers who bought nothing. Pass each row of the result to `Row(...)`, in the same column order.

Before you trust a lift, call `check(rows, treat_share=0.5)` from `ghost_ads.checks` with every row of the test and the share of users you planned to put in treatment. It warns when the groups are not the planned sizes, when the ghost log looks wrong and when control users saw the ad.

Before you run a test, find out how many users it needs:

```python
from ghost_ads.power import purchase_rate, users_needed

exposed, unexposed = purchase_rate(0.028), purchase_rate(0.018)  # without ads
print(users_needed(exposed, unexposed, exposure_rate=0.2, relative_lift=0.1))
```

```text
SampleSizes(itt=1989115, ghost_ads=571320)
```

Here, ghost ads find a 10% lift with less than a third of the users that `itt` needs.

## How it is tested

`python -m simulator.validate` simulates thousands of tests whose true lift is known. No version is released until all four gates pass.

| Gate | Latest result |
|---|---|
| `predicted_ghost_ads` matches the instrumental variables estimator in [linearmodels](https://github.com/bashtage/linearmodels) | Equal to at least 12 digits |
| 95% intervals contain the true lift about 95% of the time | 94.4% to 95.5%, over 4,000 tests per case |
| With zero true lift, about 5% of results look significant | 4.6% to 5.5% |
| The naive comparison shows visible bias | At least 4.4 times the true lift |

## Limits

- **Few purchases.** With 200,000 users and a 0.1% purchase rate, the relative interval from `predicted_ghost_ads` is too wide. It contains the true lift 96.5% of the time, and finds a false effect 3.3% of the time. `ghost_ads` and `itt` do not have this problem there.
- **Peeking.** The intervals are for one look at the end of the test. Checking every day and stopping at the first good result gives far more than 5% false positives.
- **Randomization by user only.** Tests that assign households, stores or regions need different intervals.
- **Accurate logs.** If the ghost log misses likely buyers more often than others, `ghost_ads` is biased. `check` only notices when the group sizes change.
- **SQL.** It uses one campaign window for all users. Its tests run on SQLite, and its logic was run on BigQuery with five made-up customers, not on large tables.

## Roadmap

- **Next:** PyPI, and SQL for Snowflake, Databricks and Redshift.
- **v0.2:** a simulation study of when a published method for narrower intervals ([Deng et al., 2021](https://arxiv.org/abs/2112.13299)) fails in ad tests. It is a study, not a new recommended estimator.

## Method

The approach comes from Johnson, Lewis and Nubbemeyer, "Ghost Ads: Improving the Economics of Measuring Online Ad Effectiveness", *Journal of Marketing Research* 54(6), 2017, [doi:10.1509/jmr.15.0297](https://doi.org/10.1509/jmr.15.0297).

The absolute lift formulas were checked against the authors' [January 2017 version](https://ssrn.com/abstract=2620078), not the typeset journal article: PSA is equation 1, ITT is 2, ghost ads is 4 and predicted ghost ads is 5. Equation 5 assumes control users never see the ad. This package also handles control users who did.

Intervals are this package's own choice: the delta method for standard errors, and Fieller's method for relative lift. The evidence for them is the gates above.

All data in this repository is simulated. To contribute, see [CONTRIBUTING.md](https://github.com/pathik1511/ghost-ads/blob/main/CONTRIBUTING.md).

## License

MIT
