"""Audit a captured reversible transport session, one JSONL record per edge and step."""
from collections import defaultdict
import json
from pathlib import Path

from .config import fields, positive, require, unique


def audit(path: Path, expected_packets: int | None = None):
    seen = set()
    total = sent = changed = compressed = 0
    per_edge = defaultdict(lambda: {"packets": 0, "compressed": 0, "mismatches": 0,
                                    "original_bytes": 0, "payload_bytes": 0})
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=unique)
            fields(row, "case edge step original restored payload_bytes codec")
            key = row["case"], row["edge"], row["step"]
            require(key not in seen, f"Duplicate packet {key}")
            seen.add(key)
            orig_path = Path(row["original"])
            rest_path = Path(row["restored"])
            if not orig_path.is_absolute():
                orig_path = path.parent / orig_path
            if not rest_path.is_absolute():
                rest_path = path.parent / rest_path
            before, after = orig_path.read_bytes(), rest_path.read_bytes()
            require(before, f"Empty packet {key}")
            positive(row["payload_bytes"])
            total += len(before)
            sent += row["payload_bytes"]
            edge_stat = per_edge[row["edge"]]
            edge_stat["packets"] += 1
            edge_stat["original_bytes"] += len(before)
            edge_stat["payload_bytes"] += row["payload_bytes"]
            if row["codec"] != "raw":
                compressed += 1
                edge_stat["compressed"] += 1
            if before != after:
                changed += 1
                edge_stat["mismatches"] += 1
                print(f"Mismatched packet {key}")
    require(seen, "No packets captured")
    if expected_packets is not None:
        require(len(seen) >= expected_packets,
                f"Incomplete packet coverage: captured {len(seen)} < expected {expected_packets}")
    summary = dict(
        packets=len(seen),
        expected_packets=expected_packets,
        compressed=compressed,
        raw_fallbacks=len(seen) - compressed,
        mismatches=changed,
        original_bytes=total,
        payload_bytes=sent,
        savings=1.0 - sent / total,
        compression_ratio=(total / sent) if sent else 0.0,
        per_edge=dict(per_edge),
    )
    print(json.dumps(summary, indent=2))
    require(not changed, "Lossless transport changed bytes")
    require(compressed, "No compressed packets captured")
    return summary
