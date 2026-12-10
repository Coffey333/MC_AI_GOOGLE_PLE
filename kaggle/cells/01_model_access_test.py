# =====================================================================
# MC AI PLE | MODEL ACCESS TEST v1.0  (CPU notebook, no GPU needed)
# Settings: Accelerator = None, Internet = on.
# Needs the Kaggle secret GEMINI_API_KEY (Add-ons > Secrets, switched on).
# The key's value is never printed or saved.
#
# What it does: calls Gemma 4 26B A4B through Google AI Studio's
# OpenAI-compatible endpoint (the same Chat Completions format the
# competition's google-cloud/gemma-4-26b uses) and checks the features
# the harness needs. No PLE task data is sent; every prompt is made here.
#
# PRE-REGISTERED PREDICTIONS (written before the first run):
#   P1  the model list contains a gemma-4-26b id
#   P2  a plain chat call answers
#   P3  a non-streamed call returns a write_file tool call whose
#       arguments parse as JSON with "path" and "content"
#   P4  a streamed call returns the same tool call, assembled from deltas
#   P5  the model reads the text in a generated PNG (B-12, 6.0, W12x26)
#   P6  a ~15-20k-token prompt is accepted and the planted fact (115 mph)
#       is found
#   P7  reasoning_effort is accepted; the beam moment answer is 54
#       (w*L^2/8 = 12*6^2/8 = 54 kN*m). Prediction: Gemma gets it right.
#   P8  every call that succeeds takes under 60 s
# Free-tier errors (429 quota, 500/503) are expected sometimes; each
# call retries up to 3 times and every error is counted.
# =====================================================================
import os, io, re, json, time, base64, platform

OUT = "/kaggle/working/mcai_ple_model_access.json"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
WANT = "gemma-4-26b-a4b-it"
RESULTS = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "checks": {}, "calls": [],
           "python": platform.python_version()}

TOOLS = [
    {"type": "function", "function": {
        "name": "write_file", "description": "Write text to a file in the task workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace."},
            "content": {"type": "string", "description": "Full file text."}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the task workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "exec", "description": "Run a shell command in the task workspace.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
TOOL_PROMPT = ("Create the file notes/beam.txt containing exactly this text: span = 6.0 m\n"
               "Use the write_file tool. Do not answer in prose.")


def check(name, ok, detail=""):
    RESULTS["checks"][name] = bool(ok)
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  (" + detail + ")") if detail else ""))
    return ok


def get_key():
    try:
        from kaggle_secrets import UserSecretsClient
        k = UserSecretsClient().get_secret("GEMINI_API_KEY")
        return k.strip() if k and k.strip() else None
    except Exception as e:
        print("  cannot read GEMINI_API_KEY (%s): Add-ons > Secrets, label GEMINI_API_KEY, switch it on"
              % type(e).__name__)
        return None


def short_error(e):
    """Error class, HTTP status and the first 300 characters of the message (the key never appears in it)."""
    status = getattr(e, "status_code", None)
    msg = str(getattr(e, "message", "") or e).replace("\n", " ")
    return "%s%s: %s" % (type(e).__name__, " %s" % status if status else "", msg[:300])


def call(label, fn, tries=3):
    """Runs fn() with retries on errors; records wall time and every error."""
    rec = {"label": label, "errors": [], "ok": False}
    for attempt in range(tries):
        t0 = time.time()
        try:
            out = fn()
            rec.update(ok=True, wall_s=round(time.time() - t0, 2), attempts=attempt + 1)
            RESULTS["calls"].append(rec)
            return out
        except Exception as e:
            rec["errors"].append(short_error(e))
            status = getattr(e, "status_code", None)
            if status in (400, 401, 403, 404):
                break  # a request or key problem: retrying will not help
            time.sleep(10 * (attempt + 1))
    RESULTS["calls"].append(rec)
    print("    %s failed: %s" % (label, rec["errors"][-1] if rec["errors"] else "?"))
    return None


def usage_of(resp):
    u = getattr(resp, "usage", None)
    return {"prompt": getattr(u, "prompt_tokens", None), "completion": getattr(u, "completion_tokens", None)} if u else {}


def parse_args(text):
    try:
        a = json.loads(text or "")
        return a if isinstance(a, dict) else None
    except Exception:
        return None


def make_png():
    """A 900x220 PNG with three engineering labels, returned as a data URI."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (900, 220), "white")
    d = ImageDraw.Draw(img)
    font = None
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(path):
            font = ImageFont.truetype(path, 40)
            break
    if font is None:
        try:
            font = ImageFont.load_default(size=40)
        except TypeError:
            font = ImageFont.load_default()
    d.text((30, 30), "BEAM B-12", fill="black", font=font)
    d.text((30, 90), "SPAN 6.0 m", fill="black", font=font)
    d.text((30, 150), "SECTION W12x26", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def long_document(n_paras=420):
    """About 15-20k tokens of filler paragraphs with one planted fact at about 70% depth."""
    paras = []
    for i in range(n_paras):
        paras.append("Section %d.%d. Building J-%d uses %d mm slab, %d MPa concrete, and a %d kPa roof live load; "
                     "inspection record %05d was filed on day %d." % (i // 20 + 1, i % 20 + 1, i, 150 + i % 7 * 25,
                                                                         25 + i % 4 * 5, 1 + i % 3, 7 * i + 11, i % 28 + 1))
    paras.insert(int(n_paras * 0.7), "Section 99.1. The design wind speed for building K-7 is 115 mph (Risk Category II).")
    return "\n".join(paras)


print("=" * 70)
print("MC AI PLE | MODEL ACCESS TEST v1.0")
print("=" * 70)
try:
    import openai
    from openai import OpenAI
    RESULTS["openai_version"] = openai.__version__
except Exception as e:
    raise SystemExit("openai package missing (%s); run: pip install -q openai" % type(e).__name__)
key = get_key()
if not key:
    raise SystemExit("Stopped: no GEMINI_API_KEY secret.")
client = OpenAI(api_key=key, base_url=BASE_URL, timeout=180, max_retries=0)
print("openai %s | endpoint %s" % (openai.__version__, BASE_URL))

# P1: model list
models = call("list_models", lambda: [m.id for m in client.models.list()]) or []
gemma = sorted(m for m in models if "gemma" in m.lower())
MODEL = next((m for m in gemma if m.split("/")[-1] == WANT), None) or next((m for m in gemma if "26b" in m), WANT)
RESULTS.update(models_seen=len(models), gemma_ids=gemma, model=MODEL)
print("gemma ids:", ", ".join(gemma) or "none listed")
check("P1 gemma-4-26b listed", any("gemma-4-26b" in m for m in gemma), MODEL)

# P2: plain chat
r = call("plain", lambda: client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "Reply with the single word OK."}], max_tokens=200))
text = (r.choices[0].message.content or "").strip() if r else ""
RESULTS["plain"] = {"reply": text[:200], "usage": usage_of(r) if r else {}}
check("P2 plain chat answers", bool(text), repr(text[:60]))

# P3: tool call, not streamed
r = call("tools_nonstream", lambda: client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": TOOL_PROMPT}], tools=TOOLS, max_tokens=800))
tc = (r.choices[0].message.tool_calls or []) if r else []
args = parse_args(tc[0].function.arguments) if tc else None
ok3 = bool(tc) and tc[0].function.name == "write_file" and bool(args) and {"path", "content"} <= set(args)
RESULTS["tools_nonstream"] = {"n_calls": len(tc), "name": tc[0].function.name if tc else None, "args": args,
                              "finish": r.choices[0].finish_reason if r else None,
                              "text": ((r.choices[0].message.content or "")[:200] if r else "")}
check("P3 non-streamed tool call", ok3, json.dumps(args)[:120] if args else "no parseable tool call")


# P4: tool call, streamed
def streamed_tool_call():
    t0, first = time.time(), None
    parts, text = {}, []
    stream = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": TOOL_PROMPT}],
                                            tools=TOOLS, max_tokens=800, stream=True)
    for chunk in stream:
        if first is None:
            first = time.time() - t0
        for ch in chunk.choices or []:
            delta = ch.delta
            if delta and delta.content:
                text.append(delta.content)
            for d in (delta.tool_calls or []) if delta else []:
                p = parts.setdefault(d.index or 0, {"name": "", "args": ""})
                if d.function and d.function.name:
                    p["name"] += d.function.name
                if d.function and d.function.arguments:
                    p["args"] += d.function.arguments
    return {"first_chunk_s": round(first or 0, 2), "calls": [parts[i] for i in sorted(parts)], "text": "".join(text)}


s = call("tools_stream", streamed_tool_call)
sc = s["calls"] if s else []
sargs = parse_args(sc[0]["args"]) if sc else None
ok4 = bool(sc) and sc[0]["name"] == "write_file" and bool(sargs) and {"path", "content"} <= set(sargs)
RESULTS["tools_stream"] = {"first_chunk_s": s["first_chunk_s"] if s else None, "calls": sc, "text": (s or {}).get("text", "")[:200]}
check("P4 streamed tool call", ok4, "first chunk %.2f s" % s["first_chunk_s"] if s else "stream failed")

# P5: image input
try:
    uri = make_png()
except Exception as e:
    uri = None
    print("  could not draw the PNG: %s" % type(e).__name__)
r = call("image", lambda: client.chat.completions.create(model=MODEL, max_tokens=300, messages=[{"role": "user", "content": [
    {"type": "text", "text": "Read all the text in this image exactly, one line per label."},
    {"type": "image_url", "image_url": {"url": uri}}]}])) if uri else None
img_text = (r.choices[0].message.content or "") if r else ""
flat = re.sub(r"\s+", "", img_text).lower()
found = [k for k in ("b-12", "6.0", "w12x26") if k in flat]
RESULTS["image"] = {"reply": img_text[:300], "found": found}
check("P5 reads the PNG", len(found) == 3, "found %s" % found)

# P6: long prompt with a planted fact
doc = long_document()
r = call("long_context", lambda: client.chat.completions.create(model=MODEL, max_tokens=200, messages=[
    {"role": "user", "content": doc + "\n\nQuestion: What is the design wind speed for building K-7? "
                                      "Answer with the number and unit only."}]))
lt = (r.choices[0].message.content or "") if r else ""
RESULTS["long_context"] = {"chars": len(doc), "reply": lt[:200], "usage": usage_of(r) if r else {}}
check("P6 long prompt, planted fact found", "115" in lt,
      "prompt tokens %s" % (RESULTS["long_context"]["usage"].get("prompt")))

# P7: reasoning_effort and one exact-math question
Q = ("A simply supported beam spans 6.0 m and carries a uniform load of 12 kN/m. "
     "What is the maximum bending moment in kN*m? Reply with the number only.")
accepted = True
r = call("reasoning_low", lambda: client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": Q}], max_tokens=2000, reasoning_effort="low"), tries=1)
if r is None:
    accepted = False
    r = call("reasoning_default", lambda: client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": Q}], max_tokens=2000))
ans = (r.choices[0].message.content or "") if r else ""
nums = re.findall(r"-?\d+(?:\.\d+)?", ans.replace(",", ""))
RESULTS["math"] = {"reasoning_effort_accepted": accepted, "reply": ans[:200], "usage": usage_of(r) if r else {}}
check("P7a reasoning_effort accepted", accepted)
check("P7b beam moment = 54", bool(nums) and abs(float(nums[-1]) - 54) < 1e-6, repr(ans[:60]))

# P8: speed
walls = [c["wall_s"] for c in RESULTS["calls"] if c.get("ok") and "wall_s" in c]
check("P8 every successful call under 60 s", bool(walls) and max(walls) < 60,
      "max %.1f s over %d calls" % (max(walls), len(walls)) if walls else "no successful calls")

errs = [e for c in RESULTS["calls"] for e in c["errors"]]
RESULTS["error_count"] = len(errs)
RESULTS["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
with open(OUT, "w") as fh:
    json.dump(RESULTS, fh, indent=1)
print("-" * 70)
print("calls: %d ok, %d errors" % (sum(c["ok"] for c in RESULTS["calls"]), len(errs)))
for e in errs[:8]:
    print("  error:", e)
print("passed %d of %d checks -> %s" % (sum(RESULTS["checks"].values()), len(RESULTS["checks"]), OUT))
print(json.dumps({k: RESULTS[k] for k in ("model", "tools_nonstream", "tools_stream", "image", "math")}, indent=1)[:4000])
print("flash ids:", ", ".join(sorted(m for m in models if "flash" in m.lower())) or "none listed")
print("LAST LINE OF MODEL ACCESS TEST")
