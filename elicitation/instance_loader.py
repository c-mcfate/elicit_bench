"""Load benchmark instances from disk."""

from __future__ import annotations

import json
from pathlib import Path

from elicitation.schema import FaultSpec, FaultType, GroundTruth, Instance, InstanceMeta

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "instances"


def load_instance(instance_id: str, data_root: Path | None = None) -> Instance:
    root = data_root or DEFAULT_DATA_ROOT
    path = root / instance_id
    if not path.is_dir():
        raise FileNotFoundError(f"instance not found: {path}")

    meta = InstanceMeta.model_validate_json((path / "meta.json").read_text())
    brief = (path / "brief.md").read_text().strip()
    data = json.loads((path / "data.json").read_text())
    ground_truth = GroundTruth.model_validate_json(
        (path / "ground_truth.json").read_text()
    )

    faults: dict[FaultType, FaultSpec] = {}
    faults_dir = path / "faults"
    for fault_path in sorted(faults_dir.glob("*.json")):
        spec = FaultSpec.model_validate_json(fault_path.read_text())
        faults[spec.fault_type] = spec

    missing = set(FaultType) - set(faults)
    if missing:
        raise ValueError(f"{instance_id} missing fault specs: {sorted(m.value for m in missing)}")

    return Instance(
        meta=meta,
        brief=brief,
        data=data,
        ground_truth=ground_truth,
        faults=faults,
    )


def list_instances(data_root: Path | None = None) -> list[str]:
    root = data_root or DEFAULT_DATA_ROOT
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists())
