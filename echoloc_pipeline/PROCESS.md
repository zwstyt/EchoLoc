# Passage preparation and the Spec / Audio Critic loop

Run commands from the repository root with Python 3.10 or newer. The core uses the Python standard library and delegates model inference and synthesis to caller-provided functions.

## 1. Prepare approved local source passages

In a working directory, keep a source manifest with paths relative to that manifest. Use either a self-authored source declaration or an explicit rights reference. A small original scene is bundled under `examples`.

    {"source_id":"garden-01","source_group":"garden-arc","input_path":"texts/garden.txt","self_authored":true}
    {"source_id":"licensed-01","source_group":"licensed-story","input_path":"texts/licensed.txt","rights_ref":"LICENSE.md#text-redistribution"}

    python3 -m echoloc_pipeline.mine_passages \
      --manifest examples/sources.jsonl \
      --output build/passages.jsonl \
      --max-chars 1800 \
      --overlap-chars 120 \
      --max-passages 500

Each passage carries its source-file hash, stable passage ID, source group, line range, and span within the chapter. The `salience_score` describes dialogue and affect cues. The miner emits rows in source order. Set the passage budget and source order before constructing your corpus.

## 2. Generate and review queries

Call `propose_queries(passage, language, planner)` from `echoloc_pipeline.construct` to derive one natural dialogue query and one voice-performance instruction. Each query keeps the passage and source IDs. Review and assign source groups to splits before exporting them, and use the [query quality filter](../data_construction/PROCESS.md) with your scored judgments.

`query_quality_prompt(candidate)` requests the eight scores and the decision fields used by the query filter. Attach the original `qid` and `"status": "scored"` after parsing a successful judgment. Render the query using your TTS backend and record its local waveform path in the query-audio manifest.

## 3. Request and calibrate a response plan

Pass an approved query to `construct_query` with its visible text, intended query delivery, and response goal. The planner returns a transcript and a Global/Control plan. It describes one to four ordered segments with the exact spoken text, emotion, level, VAD, and delivery instruction. Preserve the whitespace at span boundaries to recover the response transcript exactly.

The loop checks the plan locally, requests a text-only Spec score, renders custom and design candidates, and asks the Audio Critic to compare each waveform with the intended plan. The audio callback receives a repeat index and an audio reference. Pass an anonymized waveform to the judge for blinded comparisons. Use an aligner and attribute extractor in the callback if your run needs span timings and realized acoustic attributes.

    from pathlib import Path

    from echoloc_pipeline.calibration import FailureMemory
    from echoloc_pipeline.construct import construct_query
    from echoloc_pipeline.policy import load_policy
    from echoloc_pipeline.prompts import audio_judge_prompt, spec_judge_prompt

    def spec_judge(plan):
        return text_judge(spec_judge_prompt(plan))

    def audio_judge(plan, audio_ref, repeat):
        return audio_backend(audio_judge_prompt(plan, repeat), audio_ref)

    result = construct_query(
        candidate,
        planner=planner_callback,
        spec_judge=spec_judge,
        render=render_callback,
        audio_judge=audio_judge,
        policy=load_policy("echoloc_pipeline/policy.example.json"),
        revise=targeted_revision_callback,
        memory=FailureMemory(path=Path("private-memory/failures.jsonl")),
    )

Replace the callback names with your provider integration. The renderer takes a path name, either custom or design, and a plan. Each invocation returns a distinct waveform reference that remains readable after later draws. The optional revision callback takes the current plan and critic findings, including matching memory records, and returns a revised plan for the same query. Store each result as one JSONL row, then [finalize the accepted controls](../data_construction/PROCESS.md#finalize-critic-decisions).

The optional JSONL failure store is for a single construction worker. It records the language, a voice-description fingerprint, averaged VAD, frequency, and reason codes for terminal failures that reached the Audio Critic. Keep this file and per-attempt traces in your local run directory.

## 4. Keep policy provenance explicit

The audio weights (.40, .15, .15, .10, .10, .10), aggregate threshold (.72), three independent judgments and limit of three plan-fixed resamples are reported in the paper supplement.

The sample policy uses demonstration values for Spec weights, its threshold, audio hard minima, and the revision budget. The reference loop requires every repeated audio judgment to pass and uses their mean to rank passing candidates. The fixed-plan retry budget applies once per query. A revised plan goes through both render paths again. The loop retrieves failure memory for revision by language and voice bucket, then by VAD distance, frequency, and recency. The paper reports a richer store with planned and realized controls and field-level diagnoses. Record the policy used for each run.

Spec schema and coverage scores must each equal one. Severe Audio Critic flags cover content errors, speaker-identity failures, corruption and unintelligibility. The prompts return all required dimensions and surface brief diagnoses to the caller.
