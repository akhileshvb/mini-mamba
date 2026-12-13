"""A small local web server for the demo (standard library only).

    GET  /                  the page (demo/static/index.html)
    GET  /api/info          examples, sample documents, model facts
    POST /api/generate      {prompt, max_tokens, stop_newline, stop_loops, systems, document} -> NDJSON events
    POST /api/document      {name, text} -> both sides read it in chunks (NDJSON: one "document" event)
    POST /api/stop          cancel what is running

MLX GPU streams belong to the thread that made them, so one GPU thread (GpuWorker) owns the models
and runs jobs one at a time; request threads only relay its events to the browser (which also keeps
network writes out of the timed loops). The page shows the optimized run on the naive run's clock,
so the two appear side by side at their real, separately measured speeds.
"""

from __future__ import annotations

import json
import math
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from demo.engine import STOP, Cancelled, Engine

HERE = Path(__file__).resolve().parent
MAX_PROMPT_TOKENS = 4096
MAX_DOCUMENT_TOKENS = 12288
MAX_NEW_TOKENS = 1000

def strong_baseline_ratio() -> float | None:
    """How much faster the bf16 fused-kernel greedy baseline decodes than the naive side (siso-1.5b,
    mean over eval/naive_baseline.py's prompt sets); the page divides its speedup by it."""
    f = HERE.parent / "results/1.5b/naive_baseline/naive_baseline.json"
    try:
        r = [x["ratio"] for x in json.loads(f.read_text())["rows"] if x["model"] == "siso-1.5b" and x["phase"] == "decode"]
        return sum(r) / len(r) if r else None
    except (OSError, ValueError, KeyError):
        return None


LOOP_STOP = 12               # stop_loops: end the output at the first 12-token span it already contains
QUESTIONS = [                # answer mode: the page sends "Question: ...\nAnswer:"
    "Why is the sky blue?",
    "Explain quantum computing simply.",
    "What causes earthquakes?",
    "How do vaccines work?",
    "What is the best way to learn guitar?",
]
EXAMPLES = [                 # continuation mode
    "The history of the Roman Empire",
    "Here is a short story about a robot who learns to paint:\n\n",
    "Recipe for chocolate chip cookies:\n\nIngredients:\n",
    "def quicksort(arr):\n",
    "The three laws of thermodynamics are",
    "Dear hiring manager,\n\nI am writing to apply for",
    "Stanford University is",
]

DEFAULT_SUGGESTION = "\n\nIn one sentence, the text above is about"
SUGGESTIONS = {
    "1933_treasure_coast_hurricane": [
        "\n\nQuestion: How much damage did the storm cause, in 1933 USD?\nAnswer: According to the article,",
        "\n\nThe storm caused $3 million in damage (1933 USD) after",
        "\n\nIn one sentence, the article above is about",
    ],
    "little_gidding_poem": [
        "\n\nQuestion: When was Little Gidding published?\nAnswer: According to the article,",
        "\n\nLittle Gidding is the fourth poem of",
    ],
    "dvorak_technique": [
        "\n\nIn one sentence, the Dvorak technique is",
        "\n\nThe Dvorak technique was developed by",
    ],
    "oxaziridine": ["\n\nIn one sentence, an oxaziridine is"],
}


def sample_documents() -> list[dict]:
    out = []
    for f in sorted((HERE / "samples").glob("*.txt")):
        text = f.read_text()
        out.append({"name": f.stem, "title": text.split("\n", 1)[0], "text": text,
                    "suggestions": SUGGESTIONS.get(f.stem, [DEFAULT_SUGGESTION])})
    return out


# -- the GPU thread -------------------------------------------------------------------------------------

class Busy(Exception):
    pass


class GpuWorker:
    """Owns the Engine; runs one job at a time. A job is fn(engine, emit) and emits event dicts."""

    def __init__(self, log=print):
        self.jobs: queue.Queue = queue.Queue()
        self.busy = threading.Lock()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.engine: Engine | None = None
        threading.Thread(target=self._loop, args=(log,), daemon=True).start()

    def _loop(self, log):
        try:
            self.engine = Engine(log)
        except BaseException as e:          # reported by wait_ready
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        while True:
            fn, out = self.jobs.get()
            try:
                fn(self.engine, out.put)
            except Cancelled:
                out.put({"type": "cancelled"})
            except Exception as e:          # noqa: BLE001  (shown on the page)
                out.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                out.put(None)

    def wait_ready(self):
        self.ready.wait()
        if self.error is not None:
            raise self.error

    def run(self, fn):
        """Yield the events of job fn. Raises Busy if another job is running."""
        if not self.busy.acquire(blocking=False):
            raise Busy
        try:
            self.engine.cancel.clear()
            out: queue.Queue = queue.Queue()
            self.jobs.put((fn, out))
            while (event := out.get()) is not None:
                yield event
        finally:
            self.busy.release()


# -- jobs (run on the GPU thread) ----------------------------------------------------------------------

class TextStream:
    """Turns a growing token list into text deltas; holds back an unfinished multi-byte character."""

    def __init__(self, engine: Engine):
        self.engine, self.ids, self.sent = engine, [], ""

    def add(self, ids) -> str:
        self.ids += ids
        text = self.engine.decode(self.ids)
        if text.endswith("\ufffd"):           # U+FFFD: a multi-byte character not finished yet
            return ""
        delta, self.sent = text[len(self.sent):], text
        return delta


def generate_job(ids, n_new, stop, loop_stop, systems, doc_name):
    def job(engine: Engine, emit):
        doc = engine.documents.get(doc_name) if doc_name else None
        emit({"type": "start", "prompt_tokens": int(len(ids))})
        outputs = {}
        for system in systems:
            text = TextStream(engine)

            def tokens(new, source="target"):
                emit({"type": "tokens", "system": system, "t": time.perf_counter() - t0,
                      "text": text.add(new), "n": len(new), "source": source})

            engine.warm_up(system)
            t0 = time.perf_counter()
            emit({"type": "begin", "system": system})
            if system == "fast":
                stats = engine.fast_generate(ids, n_new, tokens, doc, stop, loop_stop)
            else:
                progress = lambda n, total, t: emit({"type": "progress", "system": system,  # noqa: E731
                                                     "read": n, "total": total, "t": t})
                cache = None if doc is None else doc.naive_cache
                stats = engine.naive_generate(ids, n_new, tokens, progress, cache, stop, loop_stop)
            outputs[system] = stats
            n = len(stats["tokens"])
            emit({"type": "done", "system": system, "tokens": n, "read_s": stats["read_s"], "gen_s": stats["gen_s"],
                  "total_s": stats["total_s"], "tok_per_s": n / max(stats["gen_s"], 1e-9),
                  "tokens_per_pass": stats.get("tokens_per_pass")})
        emit({"type": "quality", **quality(engine, ids, outputs, doc)})
        emit({"type": "end"})
    return job


def document_job(name, text):
    def job(engine: Engine, emit):
        emit({"type": "document", **doc_info(engine.read_document(name, text))})
    return job


def quality(engine: Engine, ids, outputs: dict, doc) -> dict:
    """How the naive fp32 model scores each output, and how long the two outputs agree."""
    cache = None if doc is None else doc.naive_cache
    out = {}
    for s, o in outputs.items():
        nll = engine.reference_nll(ids, o["tokens"], cache)
        out[f"{s}_perplexity"] = None if math.isnan(nll) else math.exp(nll)
    if len(outputs) == 2:
        a, b = outputs["fast"]["tokens"], outputs["naive"]["tokens"]
        out["identical_tokens"] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return out


def doc_info(doc) -> dict:
    return {"name": doc.name, "tokens": doc.tokens, "fast_read_s": doc.fast_read_s, "naive_read_s": doc.naive_read_s,
            "checkpoint_s": doc.checkpoint_s, "checkpoint_mb": len(doc.checkpoint) / 1e6, "state_mb": doc.state_bytes / 1e6}


# -- HTTP ----------------------------------------------------------------------------------------------

def make_handler(worker: GpuWorker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):          # keep the terminal quiet
            pass

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _json(self, obj, status=200):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, job):
            """Run a job on the GPU thread and relay its events as NDJSON."""
            events = worker.run(job)
            try:
                first = next(events)
            except Busy:
                return self._json({"error": "The model is busy with another request: press Stop or wait."}, 409)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for event in _chain(first, events):
                    data = (json.dumps(event) + "\n").encode()
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                worker.engine.cancel.set()      # the page went away: stop the run
                for _ in events:                # let the job finish before the next one starts
                    pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                data = (HERE / "static" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/api/info":
                e = worker.engine
                self._json({"questions": QUESTIONS, "examples": EXAMPLES, "documents": sample_documents(),
                            "default_suggestion": DEFAULT_SUGGESTION, "strong_baseline_ratio": strong_baseline_ratio()})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            req, e = self._body(), worker.engine
            if self.path == "/api/stop":
                e.cancel.set()
                return self._json({"ok": True})
            if self.path == "/api/document":
                text = (req.get("text") or "").strip()
                name = re.sub(r"[^\w.-]+", "_", req.get("name") or "")[:60] or "pasted"
                if not text:
                    return self._json({"error": "The document is empty."}, 400)
                if len(e.encode(text)) > MAX_DOCUMENT_TOKENS:
                    return self._json({"error": f"Documents are limited to {MAX_DOCUMENT_TOKENS:,} tokens here."}, 400)
                return self._stream(document_job(name, text))
            if self.path == "/api/generate":
                doc = req.get("document")
                if doc and doc not in e.documents:
                    return self._json({"error": "Read the document first."}, 400)
                prompt = req.get("prompt") or ("\n" if doc else "")
                ids = e.encode(prompt, bos=not doc)
                if len(ids) > MAX_PROMPT_TOKENS:
                    return self._json({"error": f"Prompts are limited to {MAX_PROMPT_TOKENS:,} tokens here; "
                                                "use the Long document tab for long texts."}, 400)
                n_new = max(1, min(int(req.get("max_tokens") or 200), MAX_NEW_TOKENS))
                stop = STOP + (e.newline_ids if req.get("stop_newline") else ())
                systems = [s for s in ("fast", "naive") if s in (req.get("systems") or ["fast", "naive"])]
                loop_stop = LOOP_STOP if req.get("stop_loops") else 0
                return self._stream(generate_job(ids, n_new, stop, loop_stop, systems, doc))
            self._json({"error": "not found"}, 404)

    return Handler


def _chain(first, rest):
    yield first
    yield from rest


def serve(worker: GpuWorker, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(worker))
