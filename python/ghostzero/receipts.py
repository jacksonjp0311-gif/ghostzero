"""Canonical SHA-256 receipt verifier (bit-exact parity with src/receipts.rs)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Union


def canonical_json_sha256(payload: Dict[str, Any]) -> str:
    """Compute SHA-256 over recursively key-sorted compact JSON excluding 'sha256'."""
    cleaned = {k: v for k, v in payload.items() if k != "sha256"}
    blob = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_receipt_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Verify a GhostZero benchmark receipt JSON offline."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    recorded = str(data.get("sha256", ""))
    computed = canonical_json_sha256(data)
    valid = bool(recorded) and recorded == computed
    return {
        "valid": valid,
        "schema_version": str(data.get("schema_version", "unknown")),
        "recorded_sha256": recorded,
        "computed_sha256": computed,
        "path": str(p),
    }
