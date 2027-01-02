"""Download car_price_rf_model.joblib from the project's GitHub Release if missing."""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_rf_model.joblib"
DEFAULT_MODEL_URL = (
    "https://github.com/arjunk66549-source/car-price-estimator/"
    "releases/download/v1.0.0/car_price_rf_model.joblib"
)


def main() -> None:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        print(
            f"Model already exists: {MODEL_PATH.name} "
            f"({MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB)"
        )
        return

    model_url = os.environ.get("MODEL_URL", DEFAULT_MODEL_URL).strip()
    if not model_url:
        raise RuntimeError("MODEL_URL is empty and local model file is missing.")

    tmp_path = MODEL_PATH.with_suffix(".joblib.part")
    print(f"Downloading model from: {model_url}")
    req = urllib.request.Request(
        model_url,
        headers={"User-Agent": "car-price-estimator-deploy/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    tmp_path.replace(MODEL_PATH)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved model: {MODEL_PATH.name} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
