"""Audit a captured reversible transport session, one JSONL record per edge and step."""
import json
from pathlib import Path

from .config import fields, positive, require, unique


def audit(path: Path):
    seen = set()
    total = sent = changed = compressed = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=unique)
            fields(row, "case edge step original restored payload_bytes codec")
            key = row["case"], row["edge"], row["step"]
            require(key not in seen, f"Duplicate packet {key}")
            seen.add(key)
            before, after = [(path.parent / row[k]).read_bytes() for k in ("original", "restored")]
            require(before, f"Empty packet {key}")
            positive(row["payload_bytes"])
            total += len(before)
            sent += row["payload_bytes"]
            if row["codec"] != "raw":
                compressed += 1
            if before != after:
                changed += 1
                print(f"Mismatched packet {key}")
    require(seen, "No packets captured")
    print(json.dumps(dict(packets=len(seen), compressed=compressed, mismatches=changed,
                          original_bytes=total, payload_bytes=sent, savings=1-sent/total)))
    require(not changed, "Lossless transport changed bytes")
    require(compressed, "No compressed packets captured")
