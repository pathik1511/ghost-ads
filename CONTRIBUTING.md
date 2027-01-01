# Contributing

Requires Python 3.11 or later.

```
python -m venv .venv
```

Activate it with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere, then:

```
python -m pip install -e ".[dev]"
python -m pytest
python -m mypy
python -m simulator.validate
```

The last command runs the release gates. No version is released until all four pass.

The tests also check every output shown in the README, its chart and the notebook. If you change a result on purpose, redraw the chart with `python -m simulator.chart` and run the notebook again.

## Rules

- `src/ghost_ads/` uses only the Python standard library. NumPy and linearmodels are for the simulator and tests; mypy only checks types.
- Use only synthetic data and published papers. Never contribute an employer's code, data, table names or internal methods.
- Add type hints, and tests for any change in behavior.
