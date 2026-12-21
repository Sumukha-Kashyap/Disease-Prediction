import json
from pathlib import Path


def test_diseases_file_exists_and_valid():
    path = Path(__file__).resolve().parents[1] / "app" / "data" / "diseases.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))

    required_diseases = ["Pneumonia", "Heart Disease", "Kidney Disease", "Brain Disease", "Liver Disease"]
    required_fields = [
        "name",
        "plain_title",
        "description",
        "specialty",
        "symptoms",
        "risk_factors",
        "recommended_next_steps",
        "treatment_and_management",
        "recovery_or_management",
        "lifestyle_recommendations",
        "warning_signs",
        "follow_up",
        "medical_disclaimer",
    ]

    for d in required_diseases:
        assert d in data, f"Missing {d} in diseases.json"
        meta = data[d]
        for field in required_fields:
            assert field in meta, f"Missing field '{field}' in disease '{d}'"
            assert meta[field], f"Field '{field}' in disease '{d}' should not be empty"

        assert isinstance(meta["symptoms"], list) and len(meta["symptoms"]) >= 3
        assert isinstance(meta["risk_factors"], list) and len(meta["risk_factors"]) >= 3
        assert isinstance(meta["recommended_next_steps"], list) and len(meta["recommended_next_steps"]) >= 3
        assert isinstance(meta["warning_signs"], list) and len(meta["warning_signs"]) >= 3
