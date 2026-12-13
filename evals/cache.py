"""Disk cache for judge responses, keyed by (model, prompt hash, case id, rep).

The prompt hash is `judge.client.request_hash`: it covers the system prompt, the
rendered case and the generation settings. `rep` separates repeated samples of the same
request (`--reps`); with the default single rep the key is the (model, prompt hash,
case id) triple.
"""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from judge.client import JudgeResponse


class DiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, model: str, prompt_hash: str, case_id: str, rep: int) -> Path:
        key = json.dumps([model, prompt_hash, case_id, rep])
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        # The case id keeps the file findable by hand; the digest carries the key.
        return self.root / f"{case_id}.r{rep}.{digest}.json"

    def get(self, model: str, prompt_hash: str, case_id: str, rep: int = 0) -> JudgeResponse | None:
        path = self._path(model, prompt_hash, case_id, rep)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            # The file name holds a shortened digest, so confirm the full key.
            if entry["key"] != [model, prompt_hash, case_id, rep]:
                return None
            return JudgeResponse(**entry["response"])
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
            # Missing, half-written or from an older format: treat as a miss.
            return None

    def put(
        self, model: str, prompt_hash: str, case_id: str, response: JudgeResponse, rep: int = 0
    ) -> None:
        path = self._path(model, prompt_hash, case_id, rep)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"key": [model, prompt_hash, case_id, rep], "response": asdict(response)}
        # Write then rename, so a crash mid-write never leaves a truncated entry behind.
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
