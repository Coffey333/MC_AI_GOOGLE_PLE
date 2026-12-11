"""Turns the workflow's `tasks` input into a JSON list for the job matrix.

Accepts a comma-separated list of dev task ids, or one preset name:
  checks        the 12 programmatically graded dev tasks (no judge model needed)
  checks-judge  the 3 tasks graded by checks plus a judge model
  rubric        the 14 tasks graded by a judge model against a rubric
  all           all 29 dev tasks
Unknown ids stop the workflow before any machine is started.
Prints `tasks=<json list>` for $GITHUB_OUTPUT.
"""
import json
import sys

CHECKS = ["data-hall-mep-routing", "data-hall-mep-routing-offset", "data-center-site-model",
          "frame-extension-method", "mv-conveyance-study", "data-hall-device-takeoff",
          "division-26-specifications", "heat-rejection-life-cycle-cost", "cooling-water-flush-plan",
          "wind-diaphragm-shear", "seismic-diaphragm-shear", "roof-deck-design"]
CHECKS_JUDGE = ["eor-review-corrections", "foundation-strategy", "lv-cable-sizing"]
RUBRIC = ["fire-test-validation-memo", "landscape-sheet-revision", "engineers-estimate-check",
          "footing-settlement-verification", "solar-supplemental-review", "solar-witness-test-package",
          "fire-solve-convergence", "les-mesh-resolution", "fill-compaction-acceptance",
          "shoring-design-verification", "emergency-spillway-check", "pre-application-capacity-response",
          "permission-to-operate-memo", "backfeed-energization-reply"]
PRESETS = {"checks": CHECKS, "checks-judge": CHECKS_JUDGE, "rubric": RUBRIC,
           "all": CHECKS + CHECKS_JUDGE + RUBRIC}
KNOWN = set(PRESETS["all"])


def plan(arg: str) -> list:
    arg = (arg or "").strip()
    if arg in PRESETS:
        return list(PRESETS[arg])
    tasks = [t.strip() for t in arg.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in KNOWN]
    if unknown or not tasks:
        sys.exit("unknown or empty task list: %s (presets: %s)" % (unknown or arg, ", ".join(PRESETS)))
    return list(dict.fromkeys(tasks))


if __name__ == "__main__":
    print("tasks=" + json.dumps(plan(sys.argv[1] if len(sys.argv) > 1 else "")))
