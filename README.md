# MC AI × PLE

Mark Coffey's entry, built with Claude, for Google's
[Agent Harness on Physical-Engineering's Last Exam (PLE)](https://ple-bench.com) competition.

**Status: in development (deadline Jan 5, 2027).** Nothing here is a result yet. Predictions are written
down before each test, and results will be reported against them.

## Idea
MC AI is a deterministic layer that works *with* the language model: the model proposes, and MC AI checks
and writes. MC AI reads and indexes every project file, flags superseded or off-project documents, lists
every deliverable up front, and turns the work into small, closed questions for the model. It then checks
each claim before anything is written: the quote must be verbatim in a current document, the units must
be consistent, and every derived number is recomputed. Anything it cannot check is labeled UNVERIFIED.

## Layout
| Path | What it is |
|---|---|
| `entries/baseline-custom-openai/` | Google's `custom-openai` sample harness, unchanged except `submission.yaml`; the plain baseline for ablations |
| `kaggle/cells/` | Notebook cells for Kaggle: API key check, model access test, and a llama.cpp server for Gemma 4 26B on 2× T4 (used for development only) |
| `.github/workflows/ple-run.yml` | Runs Google's kit on GitHub's machines: `kit check`, or `eval/run.py` one task per job |
| `.github/scripts/` | Task presets, the public score summary, and saving full results privately |

## Data rule
The PLE dev set is gated, and its terms forbid reposting it. This repository and its workflow logs are public,
so they hold no task data: the workflow prints only scores and timings, and full run outputs go to a private
repository. The final entry's `artifacts/` are the exception the competition requires.

## License
Apache-2.0 (see `LICENSE`). `entries/baseline-custom-openai/` is © Google LLC, Apache-2.0.
