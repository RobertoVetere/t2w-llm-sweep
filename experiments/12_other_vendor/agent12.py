"""Agente mínimo para el exp. 12: Qwen3.8-27B servido con vLLM (API compatible con OpenAI) y cuatro herramientas
dentro del sandbox: list_dir, read_file, write_file, run_python. Ver PROTOCOL.md.

  python agent12.py SANDBOX ITER          (el prompt está en SANDBOX/prompt_iterITER.md)
Variables: QWEN_URL (base .../v1), QWEN_KEY_FILE (archivo con la clave), QWEN_MAX_CALLS (60),
QWEN_LOGDIR (carpeta FUERA del sandbox para la conversación; se copia al sandbox cuando terminan todas las iteraciones).
Se ejecuta copiado fuera del repositorio (el repositorio está oculto mientras trabaja el agente): solo usa la biblioteca
estándar y el Python del sistema para los scripts del agente.
"""
import json, os, subprocess, sys, time, urllib.request, urllib.error

SANDBOX, ITER = os.path.abspath(sys.argv[1]), int(sys.argv[2])
URL = os.environ["QWEN_URL"].rstrip("/") + "/chat/completions"
KEY = open(os.path.expanduser(os.environ.get("QWEN_KEY_FILE", "~/.qwen_key"))).read().strip()
MODEL = "qwen3.8-27b"
MAX_CALLS = int(os.environ.get("QWEN_MAX_CALLS", "60"))
OUT_LIMIT = 8000
LOGDIR = os.path.join(os.environ.get("QWEN_LOGDIR", SANDBOX), os.path.basename(SANDBOX)) if os.environ.get("QWEN_LOGDIR") else SANDBOX
os.makedirs(LOGDIR, exist_ok=True)
LOG = os.path.join(LOGDIR, f"transcript_iter{ITER}.jsonl")

TOOLS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List the files in a directory of the sandbox.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory, relative to the sandbox (default '.')"}}}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file of the sandbox.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a text file in the sandbox.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_python", "description": (
        "Run a Python script inside the sandbox (working directory = sandbox; numpy, scipy and torch are available) "
        f"and return its stdout and stderr (last {OUT_LIMIT} characters). Time limit 300 s."),
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Script to run, relative to the sandbox"}}, "required": ["path"]}}},
]


def inside(p):
    q = os.path.realpath(os.path.join(SANDBOX, p or "."))
    if q != SANDBOX and not q.startswith(SANDBOX + os.sep):
        raise ValueError("path outside the sandbox is not allowed")
    return q


def tool(name, args):
    try:
        if name == "list_dir":
            d = inside(args.get("path", "."))
            return "\n".join(sorted(x + ("/" if os.path.isdir(os.path.join(d, x)) else "") for x in os.listdir(d) if x != "__pycache__"))
        if name == "read_file":
            p = inside(args["path"])
            if p.endswith(".npz"):
                return "Binary file: load it from a Python script with numpy (run_python)."
            s = open(p, encoding="utf-8", errors="replace").read()
            return s if len(s) <= 60000 else s[:60000] + "\n[... truncated ...]"
        if name == "write_file":
            p = inside(args["path"]); os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(args["content"]); return f"written {os.path.relpath(p, SANDBOX)} ({len(args['content'])} chars)"
        if name == "run_python":
            p = inside(args["path"])
            r = subprocess.run([sys.executable, p], cwd=SANDBOX, capture_output=True, text=True, timeout=300)
            out = (r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr else "")).strip()
            return f"[exit {r.returncode}]\n" + (out[-OUT_LIMIT:] if len(out) > OUT_LIMIT else out)
        return f"unknown tool {name}"
    except subprocess.TimeoutExpired:
        return "error: time limit (300 s) exceeded"
    except Exception as e:                                           # noqa: BLE001
        return f"error: {e!r}"[:2000]


def _post_stream(body):
    """Petición en streaming (SSE): la conexión no queda en silencio mientras el modelo razona, así que ni Modal
    redirige (303) ni se corta por inactividad. Devuelve el mismo formato que una respuesta sin streaming."""
    data = json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode()
    hdr = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
    resp = urllib.request.urlopen(urllib.request.Request(URL, data, hdr), timeout=1800)
    msg = {"content": "", "reasoning_content": "", "tool_calls": {}}; model = None; usage = {}; finish = None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        d = json.loads(chunk); model = d.get("model", model); usage = d.get("usage") or usage
        for ch in d.get("choices", []):
            finish = ch.get("finish_reason") or finish; dl = ch.get("delta", {})
            msg["content"] += dl.get("content") or ""
            msg["reasoning_content"] += dl.get("reasoning_content") or dl.get("reasoning") or ""
            for tc in dl.get("tool_calls") or []:
                t = msg["tool_calls"].setdefault(tc["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                t["id"] = tc.get("id") or t["id"]
                f = tc.get("function") or {}
                t["function"]["name"] += f.get("name") or ""; t["function"]["arguments"] += f.get("arguments") or ""
    if finish is None:
        raise ConnectionError("stream ended without finish_reason")
    m = {"content": msg["content"], "reasoning_content": msg["reasoning_content"] or None,
         "tool_calls": [msg["tool_calls"][i] for i in sorted(msg["tool_calls"])] or None}
    return {"model": model, "choices": [{"message": m, "finish_reason": finish}], "usage": usage}


def call(messages):
    body = {"model": MODEL, "messages": messages, "tools": TOOLS, "tool_choice": "auto", "max_tokens": 32768,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    for attempt in range(8):
        try:
            return _post_stream(body)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError) as e:
            wait = 30 * (attempt + 1); print(f"[agent] error {e!r}; retry in {wait}s", flush=True); time.sleep(wait)
    raise RuntimeError("server unreachable")


def log(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    prompt = open(os.path.join(SANDBOX, f"prompt_iter{ITER}.md")).read()
    messages = [{"role": "user", "content": prompt}]; log({"role": "user", "content": prompt, "t": time.time()})
    calls = 0; t0 = time.time()
    while True:
        r = call(messages)
        if r.get("model") != MODEL:
            raise RuntimeError(f"server answered with model {r.get('model')!r}, expected {MODEL!r}")
        m = r["choices"][0]["message"]; u = r.get("usage", {})
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content") or m.get("reasoning"):
            msg["reasoning_content"] = m.get("reasoning_content") or m.get("reasoning")
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        messages.append(msg); log({**msg, "usage": u, "finish": r["choices"][0].get("finish_reason"), "t": time.time()})
        if not m.get("tool_calls"):
            print(f"[agent] finished after {calls} tool calls, {time.time() - t0:.0f}s", flush=True); break
        for tc in m["tool_calls"]:
            calls += 1
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError as e:
                args = None; res = f"error: arguments are not valid JSON ({e})"
            if args is not None:
                res = tool(tc["function"]["name"], args)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
            log({"role": "tool", "name": tc["function"]["name"], "args": args, "content": res, "t": time.time()})
            print(f"[agent] {calls:2d} {tc['function']['name']} {json.dumps(args)[:100] if args else ''}", flush=True)
        if calls >= MAX_CALLS:
            log({"role": "harness", "content": f"stopped: {MAX_CALLS} tool calls reached"})
            print(f"[agent] stopped at the {MAX_CALLS}-call limit", flush=True); break
    json.dump({"iter": ITER, "tool_calls": calls, "seconds": round(time.time() - t0), "model": MODEL},
              open(os.path.join(LOGDIR, f"agent_iter{ITER}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
