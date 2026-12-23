"""LiteLLM callback for the side project's runs: counts what every reply costs and refuses further calls at the job's limit.

GUARD_MAX_USD: dollars this job may spend on harness and judge together. GUARD_FILE: where the running total is written
(numbers only: no message, no task text). A price that is not listed is counted at the dearest one.
"""
import json
import os

from litellm.integrations import custom_logger

PRICES = {  # dollars per million tokens: fresh input, cached input, output with thinking (Vertex AI global, Dec 23, 2026)
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-carbon": (4.00, 0.20, 20.00),
    "gpt-oss-120b": (0.15, 0.15, 0.60),
    "gemma-4-26b": (0.15, 0.15, 0.60),
}
DEAREST = (5.00, 5.00, 25.00)
LIMIT = float(os.environ.get("GUARD_MAX_USD", "0.50"))
FILE = os.environ.get("GUARD_FILE", "")


def get(obj, name):
    return (obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)) or 0


class CostGuard(custom_logger.CustomLogger):

    def __init__(self):
        super().__init__()
        self.spent, self.by_model = 0.0, {}

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if self.spent >= LIMIT:
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail={"error": f"the job's spending limit of ${LIMIT:.2f} is reached"})
        return data

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        usage = getattr(response_obj, "usage", None) or (response_obj.get("usage") if isinstance(response_obj, dict) else None)
        if not usage:
            return
        model = str(kwargs.get("model") or "")
        price = next((p for k, p in PRICES.items() if k in model.lower()), DEAREST)
        prompt, done = get(usage, "prompt_tokens"), get(usage, "completion_tokens")
        done = max(done, get(usage, "total_tokens") - prompt)
        cached = min(prompt, get(getattr(usage, "prompt_tokens_details", None) or {}, "cached_tokens"))
        cost = ((prompt - cached) * price[0] + cached * price[1] + done * price[2]) / 1e6
        self.spent += cost
        row = self.by_model.setdefault(model, dict(calls=0, fresh=0, cached=0, output=0, usd=0.0))
        row["calls"] += 1
        row["fresh"] += prompt - cached
        row["cached"] += cached
        row["output"] += done
        row["usd"] = round(row["usd"] + cost, 6)
        if FILE:
            with open(FILE, "w", encoding="utf-8") as f:
                json.dump(dict(spent_usd=round(self.spent, 6), limit_usd=LIMIT, models=self.by_model), f)


instance = CostGuard()
