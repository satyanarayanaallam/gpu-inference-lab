import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from serving_concurrency_lab import MODEL, metrics, percentile, request_stream, run_level


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        body = "\n".join(
            f'{name}{{model_name="{MODEL}",engine="0"}} {value}'
            for name, value in {
                "vllm:num_requests_running": 1,
                "vllm:num_requests_waiting": 0,
                "vllm:kv_cache_usage_perc": 0.1,
                "vllm:prefix_cache_queries_total": 10,
                "vllm:prefix_cache_hits_total": 0,
                "vllm:request_queue_time_seconds_count": 1,
                "vllm:request_queue_time_seconds_sum": 0.01,
                "vllm:time_to_first_token_seconds_count": 1,
                "vllm:time_to_first_token_seconds_sum": 0.1,
                "vllm:iteration_tokens_total_count": 1,
                "vllm:iteration_tokens_total_sum": 2,
            }.items()
        ).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
        ]
        for event in events:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        if payload["messages"][-1]["content"] != "incomplete":
            self.wfile.write(b"data: [DONE]\n\n")


class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_stream_requires_complete_usage_and_ignores_empty_role_chunk(self):
        response = request_stream(self.url, MODEL, "hello", "marker", 5, 8)
        self.assertEqual(response["response"], "Hello")
        self.assertEqual(response["completion_tokens"], 2)
        self.assertIsNotNone(response["first_text_ms"])
        with self.assertRaisesRegex(ValueError, "Incomplete stream"):
            request_stream(self.url, MODEL, "incomplete", "marker", 5, 8)

    def test_concurrency_run_reports_errors_and_metrics(self):
        self.assertEqual(metrics(self.url, MODEL, 5)["vllm:prefix_cache_queries_total"], 10)
        result = run_level(self.url, MODEL, 2, ["hello", "incomplete"], "test", 5, 8, 0.01)
        self.assertEqual((result["successes"], result["errors"]), (1, 1))
        self.assertIn("Incomplete stream", result["results"][1]["error"])
        self.assertGreaterEqual(result["server_sample_count"], 1)

    def test_percentiles(self):
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(percentile([1, 3], 0.5), 2)


if __name__ == "__main__":
    unittest.main()
