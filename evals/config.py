"""Load eval.toml and the environment-provided model name."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG_PATH = "eval.toml"
MODEL_ENV_VAR = "EVAL_MODEL"
API_KEY_ENV_VAR = "ANTHROPIC_API_KEY"
KAPPA_WEIGHTS = ("quadratic", "linear")


class ConfigError(Exception):
    """eval.toml or the environment is missing something the run needs."""


@dataclass(frozen=True)
class Thresholds:
    min_weighted_kappa: float
    min_evidence_pass_rate: float


@dataclass(frozen=True)
class RunnerConfig:
    concurrency: int
    max_retries: int
    timeout_seconds: float
    max_tokens: int
    effort: str | None = None


@dataclass(frozen=True)
class Paths:
    cases: Path
    prompts_dir: Path
    results_dir: Path
    cache_dir: Path


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float

    def cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_input_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> float:
        total = (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_read_input_tokens * self.cache_read
            + cache_creation_input_tokens * self.cache_write
        )
        return total / 1_000_000


@dataclass(frozen=True)
class Config:
    thresholds: Thresholds
    runner: RunnerConfig
    paths: Paths
    kappa_weights: str
    pricing: dict[str, ModelPrice]

    def price_for(self, model: str) -> ModelPrice | None:
        return self.pricing.get(model)


def _section(data: dict, name: str) -> dict:
    section = data.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"eval.toml is missing the [{name}] section")
    return section


def _require(section: dict, section_name: str, key: str):
    if key not in section:
        raise ConfigError(f"eval.toml is missing {section_name}.{key}")
    return section[key]


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    path = Path(path)
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc

    thresholds = _section(data, "thresholds")
    runner = _section(data, "runner")
    paths = _section(data, "paths")
    base = path.resolve().parent

    kappa_weights = data.get("metrics", {}).get("kappa_weights", "quadratic")
    if kappa_weights not in KAPPA_WEIGHTS:
        raise ConfigError(f"metrics.kappa_weights must be one of {KAPPA_WEIGHTS}")

    concurrency = int(_require(runner, "runner", "concurrency"))
    if concurrency < 1:
        raise ConfigError("runner.concurrency must be at least 1")

    pricing = {}
    for model, price in data.get("pricing", {}).items():
        input_price = float(_require(price, f'pricing."{model}"', "input"))
        pricing[model] = ModelPrice(
            input=input_price,
            output=float(_require(price, f'pricing."{model}"', "output")),
            cache_read=float(price.get("cache_read", input_price * 0.1)),
            cache_write=float(price.get("cache_write", input_price * 1.25)),
        )

    return Config(
        thresholds=Thresholds(
            min_weighted_kappa=float(_require(thresholds, "thresholds", "min_weighted_kappa")),
            min_evidence_pass_rate=float(
                _require(thresholds, "thresholds", "min_evidence_pass_rate")
            ),
        ),
        runner=RunnerConfig(
            concurrency=concurrency,
            max_retries=int(_require(runner, "runner", "max_retries")),
            timeout_seconds=float(_require(runner, "runner", "timeout_seconds")),
            max_tokens=int(_require(runner, "runner", "max_tokens")),
            effort=runner.get("effort"),
        ),
        paths=Paths(
            cases=base / _require(paths, "paths", "cases"),
            prompts_dir=base / _require(paths, "paths", "prompts_dir"),
            results_dir=base / _require(paths, "paths", "results_dir"),
            cache_dir=base / _require(paths, "paths", "cache_dir"),
        ),
        kappa_weights=kappa_weights,
        pricing=pricing,
    )


def model_from_env() -> str:
    """The model under test. Never hardcoded: it always comes from EVAL_MODEL."""
    model = os.environ.get(MODEL_ENV_VAR, "").strip()
    if not model:
        raise ConfigError(f"set the {MODEL_ENV_VAR} environment variable to the model to evaluate")
    return model
