# =====================================================================
# MC AI PLE | API KEY CHECK v1.0  (CPU, Internet = on)
# Checks that a Gemini API key is attached as a Kaggle secret and that
# Google accepts it. Prints presence, length and HTTP results only;
# the key itself is never printed or saved.
#
# PRE-REGISTERED PREDICTIONS:
#   K1  the secret GEMINI_API_KEY is found (switched on for this notebook)
#   K2  the key looks like a Google API key ("AIza..." 39 chars, or the newer "AQ." format)
#   K3  Google's model list answers HTTP 200 and includes gemma-4-26b-a4b-it
#   K4  one tiny chat call to gemma-4-26b-a4b-it answers HTTP 200
# =====================================================================
import json, time, urllib.request, urllib.error

LABELS = ["GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_KEY", "GOOGLE_AI_STUDIO_KEY", "gemini_api_key", "API_KEY"]
BASE = "https://generativelanguage.googleapis.com/v1beta"


def secret(label):
    try:
        from kaggle_secrets import UserSecretsClient
        v = UserSecretsClient().get_secret(label)
        return v.strip() if v and v.strip() else None
    except Exception:
        return None


def http(method, url, key, body=None, auth="goog"):
    """Returns (status, parsed JSON or text). The key goes in a header, never in the URL."""
    headers = {"Content-Type": "application/json"}
    headers.update({"x-goog-api-key": key} if auth == "goog" else {"Authorization": "Bearer " + key})
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:400]
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:200])


print("=" * 70)
print("MC AI PLE | API KEY CHECK v1.0")
print("=" * 70)
found = {lab: secret(lab) for lab in LABELS}
for lab, v in found.items():
    print("  secret %-22s %s" % (lab, "FOUND (%d chars)" % len(v) if v else "not found"))
key = found["GEMINI_API_KEY"] or next((v for v in found.values() if v), None)
print("[%s] K1 GEMINI_API_KEY found" % ("PASS" if found["GEMINI_API_KEY"] else "FAIL"))
if not key:
    print("No key under any label. Add-ons > Secrets: add GEMINI_API_KEY and switch it ON for this notebook.")
else:
    if not found["GEMINI_API_KEY"]:
        print("  using the key found under another label; rename that secret to GEMINI_API_KEY")
    shape = "AIza" if key.startswith("AIza") and len(key) == 39 else "AQ." if key.startswith("AQ.") else "unknown"
    print("[%s] K2 looks like a Google API key  (format %s, length %d)" % (
        "PASS" if shape != "unknown" else "WARN", shape, len(key)))
    t0 = time.time()
    st, out = http("GET", BASE + "/models?pageSize=1000", key)
    names = [m.get("name", "") for m in out.get("models", [])] if isinstance(out, dict) else []
    gemma = sorted(n for n in names if "gemma" in n)
    print("[%s] K3 model list: HTTP %s, %d models, %.1f s" % ("PASS" if st == 200 and any("gemma-4-26b" in n for n in names)
                                                            else "FAIL", st, len(names), time.time() - t0))
    if st != 200:
        print("  answer:", out if isinstance(out, str) else json.dumps(out)[:400])
    print("  gemma:", ", ".join(gemma) or "none")
    print("  flash:", ", ".join(sorted(n for n in names if "flash" in n)) or "none")
    t0 = time.time()
    st, out = http("POST", BASE + "/openai/chat/completions", key, auth="bearer", body={
        "model": "gemma-4-26b-a4b-it", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}]})
    reply = out["choices"][0]["message"].get("content") if isinstance(out, dict) and out.get("choices") else None
    print("[%s] K4 chat call: HTTP %s, %.1f s, reply %r" % ("PASS" if st == 200 and reply else "FAIL", st,
                                                          time.time() - t0, (reply or "")[:40]))
    if st != 200:
        print("  answer:", out if isinstance(out, str) else json.dumps(out)[:400])
print("LAST LINE OF API KEY CHECK")
