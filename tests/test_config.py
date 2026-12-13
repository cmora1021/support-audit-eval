import pytest

from evals.config import ConfigError, ModelPrice, load_config, model_from_env

MINIMAL = """
[thresholds]
min_weighted_kappa = 0.5
min_evidence_pass_rate = 0.9

[runner]
concurrency = 2
max_retries = 3
timeout_seconds = 30
max_tokens = 1000

[paths]
cases = "data/cases.jsonl"
prompts_dir = "prompts"
results_dir = "results"
cache_dir = ".cache"

[pricing."model-a"]
input = 2.0
output = 10.0
"""


def write_config(tmp_path, text=MINIMAL):
    path = tmp_path / "eval.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_repo_config_loads(repo_root):
    config = load_config(repo_root / "eval.toml")
    assert 0 < config.thresholds.min_weighted_kappa <= 1
    assert 0 < config.thresholds.min_evidence_pass_rate <= 1
    assert config.runner.concurrency >= 1
    assert config.paths.cases == repo_root / "data" / "cases.jsonl"


def test_paths_resolve_relative_to_config_file(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.paths.results_dir == tmp_path / "results"
    assert config.kappa_weights == "quadratic"
    assert config.runner.effort is None


def test_pricing_defaults_cache_rates_from_input_price(tmp_path):
    price = load_config(write_config(tmp_path)).price_for("model-a")
    assert price == ModelPrice(input=2.0, output=10.0, cache_read=0.2, cache_write=2.5)


def test_unknown_model_has_no_price(tmp_path):
    assert load_config(write_config(tmp_path)).price_for("model-b") is None


def test_cost_is_computed_per_million_tokens():
    price = ModelPrice(input=2.0, output=10.0, cache_read=0.2, cache_write=2.5)
    cost = price.cost(
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    assert cost == pytest.approx(2.0 + 5.0 + 0.2 + 2.5)


def test_missing_section_is_reported(tmp_path):
    path = write_config(tmp_path, MINIMAL.replace("[thresholds]", "[limits]"))
    with pytest.raises(ConfigError, match="thresholds"):
        load_config(path)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_invalid_kappa_weights_rejected(tmp_path):
    path = write_config(tmp_path, MINIMAL + '\n[metrics]\nkappa_weights = "cubic"\n')
    with pytest.raises(ConfigError, match="kappa_weights"):
        load_config(path)


def test_model_comes_from_env(monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", "some-model")
    assert model_from_env() == "some-model"


def test_missing_model_env_is_an_error():
    with pytest.raises(ConfigError, match="EVAL_MODEL"):
        model_from_env()
