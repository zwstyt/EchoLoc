# EchoLoc data pipeline and critics

Companion code for *Think Acoustically, Speak Expressively: Agent-Driven Synthetic Supervision for Controllable Speech Dialogue*. The reference pipeline turns situated queries into speech-dialogue training examples. The Spec Critic checks a response plan before synthesis. The Audio Critic compares synthesized speech with that plan and records why each candidate passes or fails.

## Run the offline walkthrough

Run from the repository root with Python 3.10 or newer. The walkthrough uses the Python standard library.

```bash
python3 -m examples.calibrate_fixtures --out-dir build/calibration

python3 -m data_construction.finalize_controls \
  --allowlist examples/allowlist.jsonl \
  --decisions build/calibration/decisions.jsonl \
  --query-audio examples/query_audio.jsonl \
  --allow-fixtures \
  --out-dir build/accepted

python3 -m data_construction.serialize_controls \
  --input build/accepted/response_controls.jsonl \
  --output build/thinker_targets.jsonl

python3 -m data_construction.prepare_sft \
  --allowlist build/accepted/allowlist.jsonl \
  --query-audio build/accepted/query_audio.jsonl \
  --response-controls build/accepted/response_controls.jsonl \
  --thinker-targets build/thinker_targets.jsonl \
  --asset-root examples \
  --allow-fixtures \
  --target-format paper \
  --out-dir build/demo-sft
```

Three hand-written plans and simulated scores illustrate three outcomes. One example passes after resampling. Another passes on the design path after the higher-scoring custom candidate fails the content gate. The third fails the Spec Critic before rendering. The `fixture:` identifiers stand in for candidate response waveforms. The two bundled 16 kHz WAVs are user-query audio rendered from original example text using Flite.

The `--allow-fixtures` flag enables demo exports at both gates. The outputs label the simulated decisions and exported rows with `"fixture_scores": true`. The demo has one train row and one validation row. Read the per-attempt trace in `build/calibration/decisions.jsonl` and the split counts in `build/demo-sft/manifest.json`. Use fresh output paths for another run.

## Use the pipeline with your data

| Component | What it does |
| --- | --- |
| Passage mining and query proposals | Chunks local text by chapter, records source identifiers and hashes, and proposes situated dialogue or spoken instructions. |
| Query quality and Spec Critic | Applies the query gate, then checks the response plan's structure, exact text coverage, contextual fit and acoustic controls. |
| Audio Critic and calibration | Aggregates six delivery and quality scores, enforces hard minima and fault vetoes, and records retries and revisions. |
| Accepted controls and SFT export | Preserves approved split assignments and source metadata, aligns audio by QID, and exports compact `Style`/`Text` or line-oriented `<STYLE>`/`<TEXT>`/`<SPAN>` targets. |

The portable implementation follows the paper's data-construction workflow. Use the callback interfaces to supply the planner, renderer, alignment and audio judgment for your own run. The sample policy includes documented paper parameters and marks where the release uses reference settings. [Passage mining and Critic integration](echoloc_pipeline/PROCESS.md) · [Manifests and SFT export](data_construction/PROCESS.md) · [Flite license and attribution](https://sources.debian.org/src/flite/2.1-release-3/COPYING)

## Tests

```bash
python3 -B -m unittest discover
```
