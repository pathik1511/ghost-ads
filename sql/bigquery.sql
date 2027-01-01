-- Turns customer-level tables into the input for ghost_ads: one row per arm, P, G and stratum.
-- The output columns are in the same order as ghost_ads.estimators.Row.
--
-- Parameters: @campaign_start and @campaign_end (TIMESTAMP). The start is included and the end is not.
--
-- Replace these table names with your own:
--   assignments          user_id, treated (BOOL), stratum (INT64, known before the campaign, or NULL)
--   predicted_exposures  user_id, event_at    predicted exposures, logged the same way in both arms
--   ad_exposures         user_id, event_at    the advertiser's ad actually shown, never the PSA
--   ghost_exposures      user_id, event_at    control only: ad would have been shown, or PSA was shown
--   purchases            user_id, event_at, amount
--
-- To measure purchase rate instead of spend, replace SUM(amount) with 1.

WITH assigned AS (
  SELECT
    user_id,
    CASE
      WHEN COUNT(DISTINCT treated) <> 1 THEN ERROR('a user has no arm or is in both arms')
      ELSE MAX(treated)
    END AS treated,
    CASE
      WHEN COUNT(DISTINCT stratum) > 1 THEN ERROR('a user is in two strata')
      ELSE COALESCE(MAX(stratum), 0)
    END AS stratum
  FROM assignments
  GROUP BY user_id
),

-- One row per user in each event table, so the joins below never repeat a user.
predicted AS (
  SELECT DISTINCT user_id FROM predicted_exposures WHERE event_at >= @campaign_start AND event_at < @campaign_end
),
exposed AS (
  SELECT DISTINCT user_id FROM ad_exposures WHERE event_at >= @campaign_start AND event_at < @campaign_end
),
ghosts AS (
  SELECT DISTINCT user_id FROM ghost_exposures WHERE event_at >= @campaign_start AND event_at < @campaign_end
),
outcomes AS (
  SELECT user_id, CAST(SUM(amount) AS FLOAT64) AS y
  FROM purchases
  WHERE event_at >= @campaign_start AND event_at < @campaign_end
  GROUP BY user_id
),

-- Every assigned user stays, including those who saw nothing and bought nothing (y = 0).
user_totals AS (
  SELECT
    assigned.treated,
    predicted.user_id IS NOT NULL AS predicted,
    NOT assigned.treated AND ghosts.user_id IS NOT NULL AS ghost,
    assigned.stratum,
    CASE WHEN exposed.user_id IS NOT NULL THEN 1 ELSE 0 END AS x,
    COALESCE(outcomes.y, 0) AS y
  FROM assigned
  LEFT JOIN predicted ON predicted.user_id = assigned.user_id
  LEFT JOIN exposed ON exposed.user_id = assigned.user_id
  LEFT JOIN ghosts ON ghosts.user_id = assigned.user_id
  LEFT JOIN outcomes ON outcomes.user_id = assigned.user_id
)

SELECT
  treated,
  predicted,
  ghost,
  stratum,
  COUNT(*) AS n,
  SUM(y) AS sum_y,
  SUM(y * y) AS sum_y2,
  SUM(x) AS n_exposed,
  SUM(x * y) AS sum_xy,
  SUM(x * y * y) AS sum_xy2
FROM user_totals
GROUP BY treated, predicted, ghost, stratum
ORDER BY treated, predicted, ghost, stratum
