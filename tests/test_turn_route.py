"""Micro-turn route contract tests: python3 tests/test_turn_route.py (with the built Strata runtime)."""

import json
import math
import os
import sys
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.environ.get("STRATA_TEST_RUNTIME", ROOT / "build/runtime"))
sys.path[:0] = [str(RUNTIME), str(RUNTIME / "strata"), str(RUNTIME / "pylib"), str(ROOT / "runtime")]

import pom_strata_server as B  # noqa: E402
from serve import server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402


def chat_chunk(text, top, prompt_tokens=10, completion_tokens=2, cached_tokens=4, prompt_ms=2, decode_ms=3):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "delta": {"content": text},
            "finish_reason": "stop",
            "logprobs": {"content": [{"token": text[:1], "logprob": -0.1, "top_logprobs": top}]},
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
        "timings": {"prompt_ms": prompt_ms, "predicted_ms": decode_ms},
    }


class FakeService:
    def __init__(self, *, bias_supported=True, batch=0):
        self.engine = SimpleNamespace(split_engine=False, batch=batch,
                                      info={"logit_bias": 1} if bias_supported else {})
        self.tok = SimpleNamespace(tokens=list(range(256)), encode=lambda text, **_kwargs: [ord(c) for c in text])
        self.model = "test-model"
        self.reserved = 0
        self.released = 0
        self.prepared = []
        self.records = []

    def check_model(self, _req):
        return None

    def reserve_inference(self):
        self.reserved += 1
        return True

    def release_inference(self):
        self.released += 1

    def load(self):
        pass

    def prepare(self, messages, tools, kwargs, max_new, **_kwargs):
        self.prepared.append((messages, tools, kwargs, max_new))
        return [1, 2, 3], False, max_new

    def begin_request(self, path, req):
        record = {"path": path, "request": req}
        self.records.append(record)
        return record


class FakeHandler:
    record = None

    def _watch_client(self, _cancel):
        pass

    def _capture(self, chunks, _api):
        return chunks


class PlainTokenizer:
    """A byte tokenizer without the production PromptEncoder's optional regex dependency."""

    def __init__(self):
        self.inner = S.ByteTokenizer()
        self.special_ids = getattr(self.inner, "special_ids", None)
        self.control_tokens = getattr(self.inner, "control_tokens", ())

    def encode(self, text, parse_special=False):
        return self.inner.encode(text, parse_special=parse_special)

    def decode(self, ids):
        return self.inner.decode(ids)

    def token_bytes(self, token):
        return self.inner.decode([token]).encode("utf-8")


class TurnMockEngine(S.MockEngine):
    """Replay a low-confidence listen, then a spoken retry, with LP lines like Strata's engine."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer, ["<listen>", "Hello"])
        self.info = {"logit_bias": 1}
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, **kwargs):
        sampling = dict(sampling or {})
        self.calls.append(sampling)
        output = "Hello" if sampling.get("logit_bias") else "<listen>"
        tokens = self.tok.encode(output, parse_special=True) + self.tok.encode(S.IM_END, parse_special=True)
        self.lp_lines = S.LPLines(cancel)
        for index, token in enumerate(tokens[:max_new]):
            if cancel.is_set():
                return
            self.lp_lines.append((token, f"LP {-0.1 - index / 100:.6f} 60:-2.302585 72:-0.223144\n"))
            yield token


class RouteHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        S.make_handler = B.make_handler(S.make_handler)
        cls.tok = PlainTokenizer()
        template = ChatTemplate(RUNTIME / "strata" / "serve" / "chat_template.jinja")
        cls.engine = TurnMockEngine(cls.tok)
        cls.svc = S.Service(cls.engine, cls.tok, template, model_name="test-model")
        cls.svc.load = lambda: None
        cls.httpd = S.serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_micro_turn_http_route_runs_retry_and_returns_contract_shape(self):
        body = {"model": "test-model", "prompt": "<no voice>", "max_tokens": 16,
                "listen_threshold": 0.3, "session_id": "jarvis-test"}
        request = urllib.request.Request(self.base + "/pom/route/turn", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                answer = json.loads(response.read())
        except urllib.error.HTTPError as error:
            self.fail(f"turn route returned HTTP {error.code}: {error.read().decode()}")
        self.assertEqual(answer["text"], "Hello")
        self.assertFalse(answer["listen"])
        self.assertAlmostEqual(answer["p_listen"], math.exp(-2.302585))
        self.assertEqual(answer["attempts"], 2)
        self.assertEqual(answer["top"][0]["token"], "<")
        self.assertEqual(answer["x_pom"]["usage"]["tokens"],
                         answer["prompt_tokens"] + answer["completion_tokens"])
        self.assertEqual(self.engine.calls[-1]["logit_bias"], {"60": -100})


class TurnRouteTests(unittest.TestCase):
    def test_retry_bans_prefix_candidates_and_reports_aggregate_usage(self):
        svc, handler = FakeService(), FakeHandler()
        calls = []
        initial_top = [
            {"token": "<", "logprob": math.log(0.1)},
            {"token": "hello", "logprob": math.log(0.8)},
        ]
        retried_top = [{"token": "H", "logprob": -0.1}]

        def fake_chunks(_svc, request, *_args, **_kwargs):
            calls.append(request)
            if request.get("logit_bias"):
                self.assertEqual(request["logit_bias"], {"60": -100})
                return [chat_chunk("Hello", retried_top, cached_tokens=8, prompt_ms=5, decode_ms=7)]
            self.assertEqual(request["temperature"], 0)
            self.assertEqual(request["top_logprobs"], 20)
            self.assertFalse(request["chat_template_kwargs"]["enable_thinking"])
            return [chat_chunk("<listen>", initial_top, cached_tokens=4, prompt_ms=2, decode_ms=3)]

        with patch.object(S, "openai_chunks", fake_chunks):
            answer = B.run_turn(handler, svc, {
                "model": "test-model",
                "messages": [{"role": "system", "content": "Micro-turn instructions"},
                            {"role": "user", "content": "<no voice>"}],
                "max_tokens": 16,
                "temperature": 0.7,
                "session_id": "jarvis-call-1",
                "listen_threshold": 0.3,
            })

        self.assertEqual(len(calls), 2)
        self.assertEqual(answer["text"], "Hello")
        self.assertFalse(answer["listen"])
        self.assertAlmostEqual(answer["p_listen"], 0.1)
        self.assertEqual(answer["attempts"], 2)
        self.assertEqual(answer["top"][0]["token"], "<")
        self.assertEqual((answer["prompt_tokens"], answer["cached_tokens"], answer["completion_tokens"]),
                         (20, 12, 4))
        self.assertEqual(answer["x_pom"]["usage"]["tokens"], 24)
        self.assertGreaterEqual(answer["timings"]["total_ms"], 0)
        self.assertEqual((answer["timings"]["prompt_ms"], answer["timings"]["decode_ms"]), (7.0, 10.0))
        self.assertEqual(svc.reserved, 1)
        self.assertEqual(svc.released, 1)
        self.assertEqual(svc.prepared[0][2]["enable_thinking"], False)

    def test_no_threshold_means_one_attempt_and_probability_uses_exact_prefix(self):
        svc, handler = FakeService(), FakeHandler()
        seen = []
        top = [{"token": " <", "logprob": math.log(0.7)},
               {"token": "word", "logprob": math.log(0.2)}]

        def fake_chunks(_svc, request, *_args, **_kwargs):
            seen.append(request)
            return [chat_chunk("<listen>", top)]

        with patch.object(S, "openai_chunks", fake_chunks):
            answer = B.run_turn(handler, svc, {"model": "test-model", "prompt": "heard speech"})
        self.assertEqual(len(seen), 1)
        self.assertNotIn("logit_bias", seen[0])
        self.assertEqual(answer["attempts"], 1)
        self.assertEqual(answer["p_listen"], 0.0)
        self.assertTrue(answer["listen"])

    def test_unsupported_bias_is_an_explicit_error_when_retry_is_needed(self):
        svc, handler = FakeService(bias_supported=False), FakeHandler()
        top = [{"token": "<", "logprob": math.log(0.01)}]
        with patch.object(S, "openai_chunks", lambda *_args, **_kwargs: [chat_chunk("<listen>", top)]):
            with self.assertRaises(B.TurnRouteError) as error:
                B.run_turn(handler, svc, {
                    "model": "test-model", "prompt": "listen", "listen_threshold": 0.3,
                })
        self.assertEqual(error.exception.status, 422)
        self.assertIn("listen retry unavailable", str(error.exception))
        self.assertEqual(svc.released, 1)

    def test_batch_route_uses_first_position_logs_for_a_multi_token_reply(self):
        svc, handler = FakeService(batch=2), FakeHandler()
        calls = []
        top = [{"token": "<", "logprob": math.log(0.1)}]

        def fake_chunks(_svc, request, *_args, **_kwargs):
            calls.append(request)
            text = "Hello" if request.get("logit_bias") else "<listen>"
            return [chat_chunk(text, top)]

        with patch.object(S, "openai_chunks", fake_chunks):
            answer = B.run_turn(handler, svc, {
                "model": "test-model", "prompt": "hi", "max_tokens": 16, "listen_threshold": 0.3,
            })
        self.assertEqual(answer["attempts"], 2)
        self.assertEqual([request["max_tokens"] for request in calls], [16, 16])
        self.assertEqual(calls[1]["logit_bias"], {"60": -100})

    def test_request_shapes_are_checked(self):
        svc = FakeService()
        for body in (
            {"model": "test-model"},
            {"model": "test-model", "prompt": "x", "messages": []},
            {"model": "test-model", "prompt": "x", "listen_threshold": True},
            {"model": "test-model", "prompt": "x", "max_tokens": True},
        ):
            with self.subTest(body=body), self.assertRaises(B.TurnRouteError):
                B.checked_turn_request(body, svc)


if __name__ == "__main__":
    unittest.main()
