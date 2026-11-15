"""Identity checks for offline DFlash teacher caches."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as reader:
        for chunk in iter(lambda: reader.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cache_contract(root, expected):
    root = Path(root)
    if not (root / "teacher_cache_complete.json").is_file():
        raise ValueError(f"teacher cache is incomplete: {root}")
    contract_path = root / "teacher_cache_contract.json"
    if not contract_path.is_file():
        raise ValueError(f"teacher cache contract missing: {root}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"teacher cache {key} mismatch at {root}")
    source = Path(contract["source"])
    for filename, key in (("cache_contract.json", "source_contract_sha256"),
                          ("hidden_state_metadata.json", "source_metadata_sha256")):
        actual = sha256_file(source / filename) if (source / filename).is_file() else None
        if contract.get(key) != actual:
            raise ValueError(f"teacher cache {key} mismatch at {root}")
    return contract
