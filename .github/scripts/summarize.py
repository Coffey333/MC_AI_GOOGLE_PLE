"""Prints a public-safe summary of one run folder: scores and timings only.

This repository is public, so its workflow logs are public. The PLE dev-set
terms forbid reposting task data, so nothing from a task (instruction, files,
model messages, error text) is printed here. Full results go to the private
results repository instead (save_results.sh).

Usage: summarize.py <run dir> <summary json to write>
"""
import json
import pathlib
import sys

SAFE = ("id", "score", "reward", "measured")


def main(run_dir: str, out_path: str) -> None:
    res_path = pathlib.Path(run_dir) / "results.json"
    if not res_path.exists():
        print("no results.json in the run folder (the run did not finish)")
        summary = {"finished": False}
    else:
        res = json.loads(res_path.read_text())
        rows = [{k: t.get(k) for k in SAFE} for t in res.get("tasks", [])]
        summary = {"finished": True, "model": res.get("model"), "submission": res.get("submission"),
                   "score": res.get("score"), "complete": res.get("complete"),
                   "judge_model": res.get("judge_model"), "tasks": rows}
        for r in rows:
            print("TASK %-34s score %-8s reward %-8s measured %s" % (r["id"], r["score"], r["reward"], r["measured"]))
        print("MEAN %s (complete: %s)" % (summary["score"], summary["complete"]))
    pathlib.Path(out_path).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
