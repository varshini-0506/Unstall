# Contributing to Unstall

Thanks for helping. Unstall is in alpha, so bug reports, engine compatibility reports and
benchmark results are as valuable as code.

## Ways to help

- **Report a bug**: open an issue with the Unstall version, the engine and its version, the mode
  (`shadow` or `enforce`), and the gateway log around the failure.
- **Report results**: if you ran Unstall on your own agents, share success and cost per success
  with and without it (the output of `unstall report` is ideal). Negative results help too.
- **Engine compatibility**: tell us what works and what doesn't on SGLang, TGI, llama.cpp,
  Ollama and others.
- **Code**: fix a bug, or pick an issue labelled `good first issue`.

## Development setup

```bash
git clone https://github.com/varshini-0506/Unstall && cd Unstall
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

The KV tests need `pip install -e ".[kv]"` (torch and transformers); without them they are
skipped. To exercise the full gateway without a GPU, run the mock engine:

```bash
python -m e2e.mock_engine --port 18100
unstall serve --upstream http://127.0.0.1:18100 --port 9000 --mode enforce
```

## Pull requests

1. Open an issue first for anything bigger than a small fix, so we can agree on the approach.
2. Keep each pull request to one change, and add or update tests for it.
3. `pytest -q` must pass. CI runs it on Linux, Windows and macOS.
4. Behaviour that changes what the model sees (a new policy, a change to an existing one) needs
   evidence: a benchmark run with paired comparisons against `keep`, as in
   [benchmarks/](benchmarks/runpod-2026-12-11/REPORT.md).
5. Update `CHANGELOG.md` under "Unreleased".

## Design rules

- **Fail open.** Any internal error must forward the request unchanged.
- **Keep the task prefix byte-identical**, so the engine's prefix cache keeps hitting.
- **Never trade success for cost.** The guard and the holdout exist for this; don't weaken them.
- **No engine changes required** for the gateway. Engine-specific code belongs in `unstall/kv`.

By contributing, you agree that your contributions are licensed under the Apache License 2.0.
