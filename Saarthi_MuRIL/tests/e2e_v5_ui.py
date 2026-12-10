"""Isolated deterministic HTTP fixture for the v5 browser journeys.

Run from the project root: python tests/e2e_v5_ui.py --port 8767
This fixture tests UI behavior, never model accuracy or emergency dispatch.
"""
import argparse
import json
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve_ui import Handler, LocalServer  # noqa: E402

OUTPUT = ROOT / "reports/v5_ui"
RELEASE = threading.Event()


class MockReader:
    config = {"version": 5, "model_release": 5}
    calibration = {"temperatures": {"intent": 1.2}}

    def predict_many(self, texts):
        result = []
        for text in texts:
            if text == "backend error":
                raise ValueError("Controlled validation error for the browser test.")
            if text == "slow normal":
                RELEASE.clear()
                if not RELEASE.wait(30):
                    raise ValueError("Browser fixture release timed out.")
            route = "CONFIRM_SOS" if text.startswith("confirm") else (
                "IMMEDIATE_SOS" if text.startswith("immediate") else "NORMAL_FLOW")
            probability = {"CONFIRM_SOS": .5, "IMMEDIATE_SOS": .9, "NORMAL_FLOW": .1}[route]
            next_step = {"CONFIRM_SOS": "confirm_sos_one_tap",
                         "IMMEDIATE_SOS": "show_immediate_sos_and_direct_control",
                         "NORMAL_FLOW": "validate_read_with_care_service"}[route]
            result.append({
                "text": text, "intent": "SOS_REQUEST" if route == "IMMEDIATE_SOS" else "APPOINTMENT_LOOKUP",
                "intent_score": .9, "entities": [], "status": "interpretation_proposal",
                "development_next_step": next_step, "model_release": 5,
                "safety_route": route, "sos_probability": probability,
                "requires_user_confirmation": route != "NORMAL_FLOW",
                "clarification": None if route == "NORMAL_FLOW" else {
                    "reason_codes": ["SOS_MODEL_CONFIDENCE"], "question": "Do you need urgent help now?", "spans": []},
                "red_flags": [], "verification_spans": [], "normalized_details": [],
                "calibration": {"applied": True, "artifact_sha256": "controlled-fixture-not-a-checkpoint"},
            })
        return result


class FixtureHandler(Handler):
    def log_request(self, code="-", size="-"):
        record = {"method": self.command, "path": self.path, "status": code}
        with (OUTPUT / "http_requests.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        super().log_request(code, size)

    def do_POST(self):
        if urlsplit(self.path).path == "/test/release":
            if not self.permitted():
                return
            RELEASE.set()
            self.json_response(200, {"released": True})
        else:
            super().do_POST()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "http_requests.jsonl").write_text("")
    server = LocalServer(("127.0.0.1", args.port), MockReader())
    server.RequestHandlerClass = FixtureHandler
    print(f"Controlled v5 UI fixture: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
