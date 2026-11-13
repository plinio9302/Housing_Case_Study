"""Flask API (Application Programming Interface) that serves the trained model.

Run from the repository root:

    python -m api.app            # http://127.0.0.1:5001

Endpoints:
    GET  /api/health    is the service up and which model is loaded
    GET  /api/schema    the form definition (features, ranges, choices, example)
    POST /api/predict   JSON body with one value per feature -> price estimate
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

from ml.train import to_model_frame

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "ml" / "artifacts"


def validate(payload: object, features: list[dict]) -> tuple[dict, dict]:
    """Return (clean_values, errors). Errors are keyed by feature name."""
    if not isinstance(payload, dict):
        return {}, {"_body": "Send a JSON object with one key per feature."}

    clean, errors = {}, {}
    known = {f["name"] for f in features}
    for extra in sorted(set(payload) - known):
        errors[extra] = "Unknown field."

    for spec in features:
        name, value = spec["name"], payload.get(spec["name"])
        if value is None or value == "":
            errors[name] = "Required."
        elif spec["type"] == "number":
            # bool is a subclass of int in Python, so reject it explicitly.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors[name] = "Must be a number."
            elif value != value or value in (float("inf"), float("-inf")):
                errors[name] = "Must be a finite number."
            elif spec.get("integer") and float(value) != int(value):
                errors[name] = "Must be a whole number."
            elif not spec["min"] <= value <= spec["max"]:
                errors[name] = f"Must be between {spec['min']} and {spec['max']} (the range the model was trained on)."
            else:
                clean[name] = float(value)
        else:
            allowed = [c["value"] for c in spec["choices"]]
            if value not in allowed:
                errors[name] = f"Must be one of: {', '.join(allowed)}."
            else:
                clean[name] = value

    # Cross field rule: a house cannot be remodeled before it was built.
    if "YearBuilt" in clean and "YearRemodAdd" in clean and clean["YearRemodAdd"] < clean["YearBuilt"]:
        errors["YearRemodAdd"] = "Remodel year cannot be earlier than the year built."
    return clean, errors


def create_app(artifact_dir: Path = ARTIFACT_DIR) -> Flask:
    model_path, meta_path = artifact_dir / "model.joblib", artifact_dir / "model_meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise RuntimeError(f"No trained model in {artifact_dir}. Run: python -m ml.train")

    # Loaded once at startup, not on every request.
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text())
    features, interval = meta["features"], meta["interval"]

    app = Flask(__name__)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model=meta["model"], trained_at=meta["trained_at"])

    @app.get("/api/schema")
    def schema():
        return jsonify(
            features=features,
            example={"name": "Morty's house", "inputs": meta["morty"]["inputs"], "actual_price": meta["morty"]["actual"]},
            model={"name": meta["model"], "test_metrics": meta["metrics"]["test"], "interval_level": interval["level"]},
        )

    @app.post("/api/predict")
    def predict():
        clean, errors = validate(request.get_json(silent=True), features)
        if errors:
            return jsonify(error="Invalid input.", fields=errors), 400
        price = float(model.predict(to_model_frame([clean]))[0])
        return jsonify(
            predicted_price=round(price),
            interval={
                "level": interval["level"],
                "low": round(price * interval["low_factor"]),
                "high": round(price * interval["high_factor"]),
            },
            model=meta["model"],
        )

    @app.errorhandler(404)
    def not_found(_):
        return jsonify(error="Not found."), 404

    @app.errorhandler(405)
    def wrong_method(_):
        return jsonify(error="Method not allowed."), 405

    @app.errorhandler(500)
    def server_error(_):
        return jsonify(error="Internal server error."), 500

    return app


if __name__ == "__main__":
    # Port 5001 because macOS AirPlay Receiver already listens on 5000.
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)),
                     debug=os.environ.get("FLASK_DEBUG") == "1")
