# =====================================================================
# MC AI PLE | CELL S2: START THE MODEL SERVER AND TEST IT
# Run after S1 in the same GPU session (it uses S1's paths and helpers).
# Starts llama-server on 127.0.0.1:8090 serving Gemma 4 26B A4B under the
# name "gemma-4-26b" (OpenAI Chat Completions), leaves it running, and
# measures what the harness needs. Every prompt is made here; no PLE
# task data is used.
#
# Server settings tried in order until one starts with every layer on GPU:
#   total context 262144 / 131072 / 65536 / 32768 tokens, shared by
#   2 / 2 / 2 / 1 parallel slots (--kv-unified lets one slot use it all).
#
# PRE-REGISTERED PREDICTIONS (written before the first run):
#   P1  the server starts with all layers on the GPUs and the vision
#       projector loaded, at 262144 total context
#   P2  a plain chat call answers
#   P3  a non-streamed call returns a write_file tool call with JSON
#       arguments containing "path" and "content"
#   P4  a streamed call returns the same tool call, assembled from deltas
#   P5  the model reads the text in a generated PNG (B-12, 6.0, W12x26)
#   P6  ~30k-token prompt: planted fact found; prefill >= 400 tokens/s
#   P7  ~100k-token prompt: planted fact found; the first streamed byte
#       arrives within 125 s (the Cloudflare limit a tunnel would impose)
#   P8  generation >= 20 tokens/s for a single request
#   P9  two requests at once both answer
#   P10 beam moment answer is 54 (w*L^2/8 = 12*6^2/8 kN*m)
# =====================================================================
import io, re, json, time, base64, threading, subprocess, urllib.request, urllib.error

assert "SERVER_BIN" in globals() and server_version(), "run cell S1 first in this session"
assert MODEL_PATH, "S1 did not download the Gemma file"
PORT, ALIAS = 8090, "gemma-4-26b"
URL = "http://127.0.0.1:%d" % PORT
S2 = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "checks": {}, "calls": []}
SERVER = {"proc": None}
LADDER = [(262144, 2), (131072, 2), (65536, 2), (32768, 1)]


def check2(name, ok, detail=""):
    S2["checks"][name] = bool(ok)
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  (" + detail + ")") if detail else ""))
    return ok


def stop_server():
    p = SERVER["proc"]
    if p is not None:
        p.terminate()
        try:
            p.wait(timeout=60)
        except Exception:
            p.kill()
    run(["pkill", "-f", "^" + SERVER_BIN])  # only processes started as this binary
    time.sleep(3)
    SERVER["proc"] = None
    if port_answers():
        run(["fuser", "-k", "%d/tcp" % PORT])  # something else still holds the port
        time.sleep(3)


def port_answers():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3):
            return True
    except Exception:
        return False


def start_server(ctx, slots, vision=True, wait_s=1200):
    """Starts llama-server; returns a dict describing the result (ok, layers, vision, log tail)."""
    stop_server()
    log_path = os.path.join(PLE_DIR, "server_%d_%d.log" % (ctx, slots))
    args = [SERVER_BIN, "-m", MODEL_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--alias", ALIAS,
            "-ngl", "999", "-sm", "layer", "-c", str(ctx), "-np", str(slots), "--kv-unified",
            "-fa", "auto", "--jinja", "--metrics", "--no-ui", "-fit", "off", "--seed", "1"]
    if vision and MMPROJ_PATH:
        args += ["--mmproj", MMPROJ_PATH]
    fh = open(log_path, "w")
    p = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, env=lib_env())
    t0 = time.time()
    while time.time() - t0 < wait_s and p.poll() is None:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        time.sleep(3)
    log = open(log_path, errors="replace").read()
    m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    res = dict(ctx=ctx, slots=slots, vision=bool(vision and MMPROJ_PATH), up=p.poll() is None,
               layers="%s/%s" % m[-1] if m else "?", all_on_gpu=bool(m) and int(m[-1][0]) >= int(m[-1][1]),
               load_s=round(time.time() - t0), log=log_path)
    if res["up"]:
        SERVER["proc"] = p
    else:
        res["tail"] = log.splitlines()[-8:]
    return res


def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chat(label, body, timeout=1800):
    """Non-streamed chat call; returns the response JSON or None, and records wall time."""
    body = dict(body, model=ALIAS)
    t0 = time.time()
    try:
        out = post("/v1/chat/completions", body, timeout)
        S2["calls"].append({"label": label, "ok": True, "wall_s": round(time.time() - t0, 2),
                            "timings": out.get("timings")})
        return out
    except Exception as e:
        err = e.read().decode(errors="replace")[:300] if isinstance(e, urllib.error.HTTPError) else str(e)[:300]
        S2["calls"].append({"label": label, "ok": False, "error": "%s: %s" % (type(e).__name__, err)})
        print("    %s failed: %s: %s" % (label, type(e).__name__, err))
        return None


def chat_stream(label, body, timeout=1800):
    """Streamed chat call; returns first-byte time, text, assembled tool calls and timings, or None."""
    body = dict(body, model=ALIAS, stream=True)
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, text, parts, timings = time.time(), None, [], {}, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                if first is None:
                    first = time.time() - t0
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ev = json.loads(line[5:])
                timings = ev.get("timings") or timings
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        text.append(d["content"])
                    for tc in d.get("tool_calls") or []:
                        p = parts.setdefault(tc.get("index", 0), {"name": "", "args": ""})
                        f = tc.get("function") or {}
                        p["name"] += f.get("name") or ""
                        p["args"] += f.get("arguments") or ""
    except Exception as e:
        S2["calls"].append({"label": label, "ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])})
        print("    %s failed: %s" % (label, type(e).__name__))
        return None
    out = {"first_byte_s": round(first or 0, 2), "wall_s": round(time.time() - t0, 2), "text": "".join(text),
           "calls": [parts[i] for i in sorted(parts)], "timings": timings}
    S2["calls"].append(dict(label=label, ok=True, **{k: out[k] for k in ("first_byte_s", "wall_s", "timings")}))
    return out


def jargs(s):
    try:
        a = json.loads(s or "")
        return a if isinstance(a, dict) else None
    except Exception:
        return None


def n_tokens(text):
    return len(post("/tokenize", {"content": text}).get("tokens", []))


def haystack(target_tokens, fact):
    """Filler paragraphs sized with the server's own tokenizer, with one planted fact at ~70% depth."""
    def para(i):
        return ("Section %d.%d. Building J-%d uses %d mm slab, %d MPa concrete and a %d kPa roof live load; "
                "inspection record %05d was filed on day %d." % (i // 20 + 1, i % 20 + 1, i, 150 + i % 7 * 25,
                                                                  25 + i % 4 * 5, 1 + i % 3, 7 * i + 11, i % 28 + 1))
    per = n_tokens("\n".join(para(i) for i in range(50))) / 50.0
    n = max(10, int(target_tokens / per))
    paras = [para(i) for i in range(n)]
    paras.insert(int(n * 0.7), fact)
    return "\n".join(paras)


def png_uri():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (900, 220), "white")
    d = ImageDraw.Draw(img)
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(path, 40) if os.path.exists(path) else ImageFont.load_default()
    for y, t in ((30, "BEAM B-12"), (90, "SPAN 6.0 m"), (150, "SECTION W12x26")):
        d.text((30, y), t, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


TOOLS = [{"type": "function", "function": {
    "name": "write_file", "description": "Write text to a file in the task workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                   "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "exec", "description": "Run a shell command in the task workspace.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
TOOL_MSG = [{"role": "user", "content": "Create the file notes/beam.txt containing exactly this text: span = 6.0 m\n"
                                        "Use the write_file tool. Do not answer in prose."}]

print("=" * 70)
print("MC AI PLE | CELL S2: START THE MODEL SERVER AND TEST IT")
print("=" * 70)
SRV = None
for ctx, slots in LADDER:
    for vision in ((True, False) if MMPROJ_PATH else (False,)):
        res = start_server(ctx, slots, vision)
        print("  start ctx %d x %d slots, vision %s: %s, layers %s, %d s" % (
            ctx, slots, res["vision"], "up" if res["up"] else "FAILED", res["layers"], res["load_s"]))
        if not res["up"]:
            print("\n".join("      " + l[:150] for l in res.get("tail", [])))
        if res["up"] and res["all_on_gpu"]:
            SRV = res
            break
        stop_server()
    if SRV:
        break
S2["server"] = SRV
S2["vram_mib_loaded"] = [x[3] for x in gpus()]
check2("P1 server up, all layers on GPU, vision, 262144 context",
       bool(SRV) and SRV["vision"] and SRV["ctx"] == 262144,
       ("ctx %d x %d, layers %s, vision %s, VRAM used %s MiB" % (SRV["ctx"], SRV["slots"], SRV["layers"],
                                                                 SRV["vision"], S2["vram_mib_loaded"])) if SRV else "no setting started")
if SRV:
    models = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())
    S2["model_ids"] = [m.get("id") for m in models.get("data", [])]

    r = chat("plain", {"messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 300})
    msg = r["choices"][0]["message"] if r else {}
    S2["plain"] = {"reply": (msg.get("content") or "")[:200], "reasoning_chars": len(msg.get("reasoning_content") or "")}
    check2("P2 plain chat answers", bool(msg.get("content")), repr((msg.get("content") or "")[:40]))

    r = chat("tools_nonstream", {"messages": TOOL_MSG, "tools": TOOLS, "max_tokens": 800})
    tc = (r["choices"][0]["message"].get("tool_calls") or []) if r else []
    a = jargs(tc[0]["function"]["arguments"]) if tc else None
    check2("P3 non-streamed tool call", bool(tc) and tc[0]["function"]["name"] == "write_file" and bool(a)
           and {"path", "content"} <= set(a), json.dumps(a)[:100] if a else "no parseable tool call")

    s = chat_stream("tools_stream", {"messages": TOOL_MSG, "tools": TOOLS, "max_tokens": 800})
    sc = s["calls"] if s else []
    sa = jargs(sc[0]["args"]) if sc else None
    check2("P4 streamed tool call", bool(sc) and sc[0]["name"] == "write_file" and bool(sa)
           and {"path", "content"} <= set(sa), json.dumps(sa)[:100] if sa else "no parseable tool call")

    if SRV["vision"]:
        r = chat("image", {"max_tokens": 300, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Read all the text in this image exactly, one line per label."},
            {"type": "image_url", "image_url": {"url": png_uri()}}]}]})
        t = re.sub(r"\s+", "", (r["choices"][0]["message"].get("content") or "") if r else "").lower()
        found = [k for k in ("b-12", "6.0", "w12x26") if k in t]
        check2("P5 reads the PNG", len(found) == 3, "found %s" % found)
    else:
        check2("P5 reads the PNG", False, "vision projector not loaded")

    for label, target in (("P6", 30000), ("P7", 100000)):
        if target > SRV["ctx"] - 2000:
            check2("%s ~%dk-token prompt" % (label, target // 1000), False, "context too small")
            continue
        doc = haystack(target, "Section 99.1. The design wind speed for building K-7 is 115 mph (Risk Category II).")
        s = chat_stream("long_%d" % target, {"max_tokens": 100, "cache_prompt": False, "messages": [{"role": "user", "content":
                        doc + "\n\nQuestion: What is the design wind speed for building K-7? Answer with the number and unit only."}]})
        tm = (s or {}).get("timings") or {}
        pps = tm.get("prompt_per_second") or 0
        S2[label] = {"prompt_tokens": tm.get("prompt_n"), "prefill_tok_s": round(pps, 1),
                     "first_byte_s": (s or {}).get("first_byte_s"), "reply": ((s or {}).get("text") or "")[:100]}
        ok = bool(s) and "115" in s["text"] and (pps >= 400 if label == "P6" else s["first_byte_s"] <= 125)
        fb = (s or {}).get("first_byte_s")
        check2("%s ~%dk-token prompt" % (label, target // 1000), ok, "%s tokens, prefill %.0f tok/s, first byte %s s" % (
            tm.get("prompt_n"), pps, fb))

    r = chat("gen_speed", {"max_tokens": 400, "messages": [{"role": "user", "content":
             "Write about 300 words describing how a simply supported steel beam is checked for bending."}]})
    gps = ((r or {}).get("timings") or {}).get("predicted_per_second") or 0
    S2["gen_tok_s"] = round(gps, 1)
    check2("P8 generation >= 20 tokens/s", gps >= 20, "%.1f tok/s" % gps)

    outs = [None, None]

    def worker(i):
        outs[i] = chat("parallel_%d" % i, {"max_tokens": 300, "messages": [{"role": "user", "content":
                       "List five checks an engineer makes on a concrete slab. Request %d." % i}]})

    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    toks = sum(((o or {}).get("usage") or {}).get("completion_tokens", 0) for o in outs)
    S2["parallel"] = {"wall_s": round(time.time() - t0, 1), "tokens": toks}
    check2("P9 two requests at once both answer", all(outs), "%d tokens in %.1f s" % (toks, time.time() - t0))

    r = chat("math", {"max_tokens": 3000, "messages": [{"role": "user", "content":
             "A simply supported beam spans 6.0 m and carries a uniform load of 12 kN/m. "
             "What is the maximum bending moment in kN*m? Reply with the number only."}]})
    msg = r["choices"][0]["message"] if r else {}
    nums = re.findall(r"-?\d+(?:\.\d+)?", (msg.get("content") or "").replace(",", ""))
    S2["math"] = {"reply": (msg.get("content") or "")[:100], "reasoning_chars": len(msg.get("reasoning_content") or "")}
    check2("P10 beam moment = 54", bool(nums) and abs(float(nums[-1]) - 54) < 1e-6, repr((msg.get("content") or "")[:40]))

S2["vram_mib_end"] = [x[3] for x in gpus()]
S2["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
with open(os.path.join(PLE_DIR, "s2_server_test.json"), "w") as fh:
    json.dump(S2, fh, indent=1)
print("-" * 70)
print("passed %d of %d | VRAM used now %s MiB" % (sum(S2["checks"].values()), len(S2["checks"]), S2["vram_mib_end"]))
print(json.dumps({k: S2.get(k) for k in ("server", "model_ids", "plain", "P6", "P7", "gen_tok_s", "parallel", "math")},
                 indent=1, default=str)[:3000])
print("server %s at %s/v1, model name %s" % ("RUNNING" if SERVER["proc"] else "NOT running", URL, ALIAS))
print("LAST LINE OF S2")
