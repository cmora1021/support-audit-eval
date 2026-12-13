import pytest

from evals.cache import DiskCache
from judge.client import JudgeResponse

RESPONSE = JudgeResponse(
    raw_text='{"evidence": "¿Dónde está mi pedido?"}',
    stop_reason="end_turn",
    served_model="test-model",
    input_tokens=100,
    output_tokens=50,
    cache_read_input_tokens=0,
    cache_creation_input_tokens=0,
    latency_s=1.25,
)


@pytest.fixture
def cache(tmp_path):
    return DiskCache(tmp_path / "cache")


def test_miss_on_empty_cache(cache):
    assert cache.get("model", "hash", "case-001") is None


def test_roundtrip_preserves_the_response_exactly(cache):
    cache.put("model", "hash", "case-001", RESPONSE)
    assert cache.get("model", "hash", "case-001") == RESPONSE


def test_survives_a_new_cache_object_on_the_same_directory(cache):
    cache.put("model", "hash", "case-001", RESPONSE)
    assert DiskCache(cache.root).get("model", "hash", "case-001") == RESPONSE


@pytest.mark.parametrize(
    "lookup",
    [
        ("other-model", "hash", "case-001", 0),
        ("model", "other-hash", "case-001", 0),
        ("model", "hash", "case-002", 0),
        ("model", "hash", "case-001", 1),
    ],
)
def test_every_part_of_the_key_matters(cache, lookup):
    cache.put("model", "hash", "case-001", RESPONSE)
    model, prompt_hash, case_id, rep = lookup
    assert cache.get(model, prompt_hash, case_id, rep) is None


def test_put_overwrites(cache):
    cache.put("model", "hash", "case-001", RESPONSE)
    newer = JudgeResponse(**{**RESPONSE.__dict__, "raw_text": "newer"})
    cache.put("model", "hash", "case-001", newer)
    assert cache.get("model", "hash", "case-001").raw_text == "newer"


def test_corrupt_entry_is_a_miss_not_a_crash(cache):
    cache.put("model", "hash", "case-001", RESPONSE)
    (entry,) = cache.root.glob("*.json")
    entry.write_text("{ truncated", encoding="utf-8")
    assert cache.get("model", "hash", "case-001") is None


def test_no_temporary_files_left_behind(cache):
    cache.put("model", "hash", "case-001", RESPONSE)
    assert [path.suffix for path in cache.root.iterdir()] == [".json"]
