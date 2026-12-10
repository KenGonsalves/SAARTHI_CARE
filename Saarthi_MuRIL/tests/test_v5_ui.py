"""The UI identifies the actual release and makes no care-service action call."""
from types import SimpleNamespace

from serve_ui import reader_status


def test_v4_ui_is_not_mislabeled_v3_by_its_compatible_architecture_version():
    reader = SimpleNamespace(config={"version": 3, "model_release": 4})
    status = reader_status(reader)
    assert status["model_release"] == 4
    assert status["calibrated"] is False
    assert status["preview_only"] is True


def test_v5_status_calibration_requires_loaded_artifact():
    reader = SimpleNamespace(config={"version": 5, "model_release": 5})
    assert reader_status(reader)["calibrated"] is False
    reader.calibration = {"temperatures": {"intent": 1.2}}
    assert reader_status(reader)["calibrated"] is True
