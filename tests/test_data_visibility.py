"""Public vs private data visibility for eliciting agent vs user simulator."""

from __future__ import annotations

from pathlib import Path

from elicitation.instance_loader import load_instance

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "instances"


def test_knapsack_hides_private_fields_from_public_catalog() -> None:
    instance = load_instance("knapsack_01", data_root=DATA_ROOT)
    public = instance.public_data()
    private = instance.private_data()
    stakeholder = instance.stakeholder_data()

    assert "items" in public
    assert "crate_capacity_kg" not in public
    assert "required_item_ids" not in public
    assert "dependencies" not in public

    assert private["crate_capacity_kg"] == 22
    assert set(private["required_item_ids"]) == {
        "water_filter",
        "medkit",
        "rations",
    }
    assert private["dependencies"]

    assert "items" in stakeholder
    assert stakeholder["crate_capacity_kg"] == 22


def test_scheduling_hides_horizon() -> None:
    instance = load_instance("scheduling_01", data_root=DATA_ROOT)
    assert "horizon" not in instance.public_data()
    assert instance.private_data()["horizon"] == 20
