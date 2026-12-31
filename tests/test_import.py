from importlib import import_module

import pytest


@pytest.mark.parametrize("module", ["ghost_ads.estimators", "ghost_ads.power", "ghost_ads.checks", "simulator"])
def test_import(module: str) -> None:
    import_module(module)
