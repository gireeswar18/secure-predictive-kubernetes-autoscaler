"""Unit tests for the bounded GET /compute endpoint on workload_engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import time
import unittest
import urllib.error
import urllib.request

from src.workload_engine.workload_engine import StatusState, start_http_server


class TestWorkloadEngineComputeEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.status = StatusState("primary")
        with self.status.lock:
            self.status.phase = "idle_baseline"
        self.server = start_http_server(0, status=self.status)
        self.port = int(self.server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _get_json(self, path: str, timeout: float = 3.0) -> tuple[int, dict]:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_compute_defaults_and_clamping(self) -> None:
        code, body = self._get_json("/compute")
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["duration_ms"], 250)
        self.assertEqual(body["intensity"], 1.0)
        self.assertGreater(body["iterations"], 0)
        self.assertGreaterEqual(body["elapsed_ms"], 200.0)

        code_low, body_low = self._get_json("/compute?duration_ms=1&intensity=0.01")
        self.assertEqual(code_low, 200)
        self.assertEqual(body_low["duration_ms"], 10)
        self.assertEqual(body_low["intensity"], 0.1)

        code_high, body_high = self._get_json("/compute?duration_ms=5000&intensity=9.5")
        self.assertEqual(code_high, 200)
        self.assertEqual(body_high["duration_ms"], 1000)
        self.assertEqual(body_high["intensity"], 1.0)

        code_bad, body_bad = self._get_json("/compute?duration_ms=abc&intensity=nan")
        self.assertEqual(code_bad, 200)
        self.assertEqual(body_bad["duration_ms"], 250)
        self.assertEqual(body_bad["intensity"], 1.0)

    def test_compute_concurrency_limit_and_healthz_responsiveness(self) -> None:
        def call_compute() -> int:
            code, _ = self._get_json("/compute?duration_ms=400&intensity=0.5", timeout=4.0)
            return code

        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [pool.submit(call_compute) for _ in range(4)]
            time.sleep(0.08)
            t0 = time.perf_counter()
            h_code, h_body = self._get_json("/healthz", timeout=1.0)
            h_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(h_code, 200)
            self.assertEqual(h_body["status"], "ok")
            self.assertLess(h_ms, 500.0)

            codes = sorted(f.result() for f in futs)
        self.assertEqual(codes, [200, 200, 429, 429])

    def test_existing_endpoints_preserved(self) -> None:
        h_code, h_body = self._get_json("/healthz")
        self.assertEqual(h_code, 200)
        self.assertEqual(h_body["status"], "ok")

        s_code, s_body = self._get_json("/status")
        self.assertEqual(s_code, 200)
        self.assertEqual(s_body["schedule"], "primary")
        self.assertEqual(s_body["phase"], "idle_baseline")

        with urllib.request.urlopen(f"{self.base_url}/download?bytes=128", timeout=2.0) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(len(resp.read()), 128)

        req = urllib.request.Request(
            f"{self.base_url}/upload",
            data=b"hello-world",
            method="POST",
            headers={"Content-Length": "11"},
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(json.loads(resp.read().decode("utf-8"))["received"], True)


if __name__ == "__main__":
    unittest.main()
