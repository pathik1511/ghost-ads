"""Run sql/bigquery.sql on SQLite, which accepts the same syntax here. This checks the logic, not BigQuery itself."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ghost_ads.estimators import Row
from simulator import Config, aggregate, simulate

QUERY = (Path(__file__).parents[1] / "sql" / "bigquery.sql").read_text(encoding="utf-8")
WINDOW = {"campaign_start": "2026-03-01", "campaign_end": "2026-04-01"}
DURING, BEFORE = "2026-03-10", "2026-02-10"


def fail(message: str) -> None:
    raise ValueError(message)


@pytest.fixture
def db() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(":memory:")
    connection.create_function("ERROR", 1, fail)
    connection.execute("CREATE TABLE assignments (user_id, treated, stratum)")
    for table in ("predicted_exposures", "ad_exposures", "ghost_exposures"):
        connection.execute(f"CREATE TABLE {table} (user_id, event_at)")
    connection.execute("CREATE TABLE purchases (user_id, event_at, amount)")
    yield connection
    connection.close()


def insert(db: sqlite3.Connection, table: str, *rows: tuple[Any, ...]) -> None:
    db.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)


def run(db: sqlite3.Connection, query: str = QUERY) -> list[Row]:
    return [Row(*row) for row in db.execute(query, WINDOW)]


def test_columns_match_row(db: sqlite3.Connection) -> None:
    assert tuple(column[0] for column in db.execute(QUERY, WINDOW).description) == Row._fields


def test_customers_by_hand(db: sqlite3.Connection) -> None:
    insert(db, "assignments", ("ann", True, 1), ("bob", True, 1), ("cat", True, 1))
    insert(db, "assignments", ("dan", False, 1), ("eve", False, 1))
    insert(db, "ad_exposures", ("ann", DURING), ("ann", DURING), ("bob", DURING), ("zed", DURING))  # Ann saw it twice
    insert(db, "ghost_exposures", ("dan", DURING), ("ann", DURING))  # G is for control only, so Ann's is ignored
    insert(db, "purchases", ("ann", DURING, 4), ("ann", DURING, 6), ("bob", DURING, 20), ("cat", DURING, 30))
    insert(db, "purchases", ("dan", DURING, 5), ("zed", DURING, 99))  # Eve bought nothing, and Zed is not in the test
    assert run(db) == [
        Row(False, False, False, 1, 1, 0, 0, 0, 0, 0),  # Eve
        Row(False, False, True, 1, 1, 5, 25, 0, 0, 0),  # Dan
        Row(True, False, False, 1, 3, 60, 1400, 2, 30, 500),  # Ann 10 and Bob 20 saw the ad, Cat 30 did not
    ]


def test_purchase_rate_option_counts_each_buyer_once(db: sqlite3.Connection) -> None:
    insert(db, "assignments", ("ann", True, 1), ("bob", True, 1))
    insert(db, "purchases", ("ann", DURING, 4), ("ann", DURING, 6))
    query = QUERY.replace("CAST(SUM(amount)", "CAST(1")
    assert query != QUERY
    assert run(db, query) == [Row(True, False, False, 1, 2, 1, 1, 0, 0, 0)]


def test_only_events_inside_the_campaign_count(db: sqlite3.Connection) -> None:
    insert(db, "assignments", ("ann", True, None))
    end = WINDOW["campaign_end"]
    for table in ("predicted_exposures", "ad_exposures"):
        insert(db, table, ("ann", BEFORE), ("ann", end))
    insert(db, "purchases", ("ann", BEFORE, 10), ("ann", WINDOW["campaign_start"], 7), ("ann", end, 20))
    assert run(db) == [Row(True, False, False, 0, 1, 7, 49, 0, 0, 0)]


@pytest.mark.parametrize("second", [("ann", False, 1), ("ann", True, 2)], ids=["both arms", "two strata"])
def test_conflicting_assignments_stop_the_query(db: sqlite3.Connection, second: tuple[Any, ...]) -> None:
    insert(db, "assignments", ("ann", True, 1), second)
    with pytest.raises(sqlite3.OperationalError):
        run(db)


def test_missing_arm_stops_the_query_but_repeated_rows_do_not(db: sqlite3.Connection) -> None:
    insert(db, "assignments", ("ann", True, 1), ("ann", True, 1))
    assert [row.n for row in run(db)] == [1]
    insert(db, "assignments", ("bob", None, 1))
    with pytest.raises(sqlite3.OperationalError):
        run(db)


@pytest.mark.parametrize("mean_spend", [None, 40.0])
def test_matches_the_simulator(db: sqlite3.Connection, mean_spend: float | None) -> None:
    users = simulate(Config(n=20_000, baseline_rate=0.1, mean_spend=mean_spend, ghost_false=(0.02, 0.02)), seed=1)
    ids = range(users.y.size)
    insert(db, "assignments", *zip(ids, users.treated.tolist(), users.stratum.tolist(), strict=True))
    logs = {"predicted_exposures": users.predicted, "ad_exposures": users.exposed, "ghost_exposures": users.ghost}
    for table, flags in logs.items():
        insert(db, table, *((i, DURING) for i in ids if flags[i] for _ in range(1 + i % 3)))  # 1 to 3 events each
    halves = ((i, DURING, float(users.y[i]) / 2) for i in ids if users.y[i] for _ in range(2))  # two purchases each
    insert(db, "purchases", *halves)
    rows, expected = run(db), aggregate(users)
    assert [row[:5] for row in rows] == [row[:5] for row in expected]
    for row, want in zip(rows, expected, strict=True):
        assert row[5:] == pytest.approx(want[5:])
