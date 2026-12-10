"""Integration tests for the local DSGE HTTP preview server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from dsge_compiler.server import create_server

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def _request_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_server_endpoints_end_to_end() -> None:
    server = create_server(host="127.0.0.1", port=0, models_dir=MODELS_DIR)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _, port = server.server_address
    base_url = f"http://127.0.0.1:{port}"

    try:
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "DSGE Model Compiler" in html
            assert "<svg" in html

        status, models_data = _request_json(f"{base_url}/api/models")
        assert status == 200
        names = {item["name"] for item in models_data["models"]}
        assert {"rbc.dsge", "nk3.dsge"}.issubset(names)

        rbc_source = (MODELS_DIR / "rbc.dsge").read_text(encoding="utf-8")
        status, ok_data = _request_json(
            f"{base_url}/api/analyze",
            method="POST",
            payload={"source": rbc_source, "shock": "e_a", "horizon": 16, "shock_size": 0.01},
        )
        assert status == 200
        assert ok_data["steady_state"]["passed"] is True
        assert ok_data["steady_state"]["max_abs_residual"] < 1e-10
        assert ok_data["irf"]["is_baseline_preview"] is True
        assert len(ok_data["irf"]["series"]["y"]) == 17

        status, err_data = _request_json(
            f"{base_url}/api/analyze",
            method="POST",
            payload={"source": "var x;\nmodel;\n  x = missing_var;\nend;\n"},
        )
        assert status == 400
        assert "missing_var" in err_data["error"]
        assert err_data["line"] == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
