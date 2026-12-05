"""A retired ranking key must fail loudly, never fall through to a default.

`parsimony` is a PySR key that the Flash-ANSR adapter does not read, and the penalty's key is
`node_penalty`, not `length_penalty`. Either one left in a config would be ignored and the run would
rank at whatever the default happens to be. These tests pin the loud failure.
"""
from __future__ import annotations

import pytest

from srbf.config import (
    _RETIRED_FLASH_ANSR_RANKING_KEYS,
    ranking_block_of,
    reject_retired_ranking_keys,
)


@pytest.mark.parametrize("dead", ["length_penalty", "parsimony"])
def test_retired_key_raises_and_names_the_replacement(dead: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        reject_retired_ranking_keys({dead: 0.05}, where="unit test")
    message = str(excinfo.value)
    assert dead in message
    assert "node_penalty" in message, "the error must say what to rename it to"
    assert "unit test" in message, "the error must say which layer carried the key"


def test_a_clean_baseline_config_passes() -> None:
    reject_retired_ranking_keys({"node_penalty": 0.05, "constants_penalty": 0.0}, where="unit test")


@pytest.mark.parametrize("dead", sorted(_RETIRED_FLASH_ANSR_RANKING_KEYS))
def test_every_loose_penalty_is_retired_on_a_flash_ansr_adapter(dead: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        reject_retired_ranking_keys({dead: 0.05}, where="unit test", retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    assert "ranking." in str(excinfo.value), "the replacement must point into the ranking block"


def test_historical_doctrine_config_now_raises() -> None:
    """A verbatim historical evaluation block: `parsimony: 0.05` nested under the evaluation config,
    which the adapter never read (every such run ranked at 0.0)."""
    historical = {"n_restarts": 8, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
                  "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 5}, "parsimony": 0.05,
                  "generation_config": {"method": "softmax_sampling", "kwargs": {"choices": 1024}}}
    with pytest.raises(ValueError, match="parsimony"):
        reject_retired_ranking_keys(historical, where="model_adapter.evaluation_config (flash_ansr_worker)",
                                    retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)


def test_the_ranking_block_passes_through_as_written() -> None:
    """srbf checks the block's keys and hands it to the worker unchanged; the worker's flash-ansr resolves it, so there
    is no second copy of flash-ansr's ranking in srbf. The block names the layer it came from."""
    block, where = ranking_block_of({"ranking": {"mode": "weighted", "weights": {"n_nodes": 0.05}}}, {})
    assert block == {"mode": "weighted", "weights": {"n_nodes": 0.05}} and where == "model_adapter.ranking"
    block, where = ranking_block_of({}, {"ranking": {"mode": "pareto", "metrics": ["n_nodes"]}})
    assert block == {"mode": "pareto", "metrics": ["n_nodes"]} and where == "model_adapter.evaluation_config.ranking"


def test_a_zero_value_still_raises() -> None:
    """Presence is what matters, not the value: `length_penalty: 0.0` is still a silent no-op."""
    with pytest.raises(ValueError):
        reject_retired_ranking_keys({"length_penalty": 0.0}, where="unit test")


def test_the_flash_ansr_builder_checks_both_layers() -> None:
    """The adapter config and the nested evaluation config are both checked.

    The historical defect lived in the NESTED layer: the doctrine configs set `parsimony: 0.05`
    inside the evaluation config while the adapter read `length_penalty` from it.
    """
    import inspect

    from srbf import config as config_module

    # The worker type resolves its block through flash_ansr_settings.
    assert "flash_ansr_settings(config)" in inspect.getsource(config_module._build_flash_ansr_worker_adapter)
    source = inspect.getsource(config_module.flash_ansr_settings)
    assert source.count("reject_retired_ranking_keys") == 2, (
        "both the adapter config and the resolved evaluation config must be checked"
    )
    assert "eval_cfg" in source.split("reject_retired_ranking_keys")[2], (
        "the nested evaluation config is the layer the historical defect lived in"
    )
