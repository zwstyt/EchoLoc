# Offline data construction

Run the following commands from the repository root with Python 3.10 or newer. This package reads local manifests, records corpus-construction decisions, and exports Thinker SFT data.

## Align and export Thinker SFT data

Use the accepted and target manifests from the [repository walkthrough](../README.md).

~~~bash
python3 -m data_construction.prepare_sft \
  --allowlist build/accepted/allowlist.jsonl \
  --query-audio build/accepted/query_audio.jsonl \
  --response-controls build/accepted/response_controls.jsonl \
  --thinker-targets build/thinker_targets.jsonl \
  --asset-root examples \
  --out-dir build/demo-sft
~~~

Each manifest is UTF-8 JSONL. Every row has a unique, nonempty string `qid`.

| File | Fields in addition to `qid` |
| --- | --- |
| Allowlist | `split` (`train` or `val`), `source_group`, `source_kind` (`self_authored`, `synthetic`, or `licensed_corpus`). For a licensed corpus, include `source_ref` with the dataset version and the applicable redistribution terms. |
| Query audio | `query_audio_path` relative to `--asset-root` and, optionally, `query_audio_control_path` relative to the same directory. |
| Response controls | `visible_query` with `text`, the response transcript (`audio_content` or `response_text`) and a structured `Global/Control` plan for serialization. |
| Thinker targets | `language` (`en` or `zh`), `query_type` (`dialogue` or `instruction`), and `combined` with `instruct` and `txt`. |

Assign related scenes, paraphrases, and audio variants to one `source_group` before setting the split. The manifests must match the allowlist exactly. The exporter checks split consistency, local asset paths, duplicate IDs, and explicit VStyle markers in known provenance fields. An allowlist is a record of the curator's decisions. Curators verify rights and check for benchmark overlap, including paraphrases that carry no source marker.

The command creates `train.jsonl`, `val.jsonl`, and a count manifest under a fresh `--out-dir`. The records include the Thinker `Style:` and `Text:` answer format, `<|EMO_CHANGE|>` spacing for English and Chinese, and the source identifiers and rights declarations present in the inputs. `audio_url` is relative to `--asset-root`. Keep the audio directory available to the downstream loader.

## Apply construction-time query quality decisions

~~~bash
python3 -m data_construction.filter_queries \
  --allowlist approved.jsonl \
  --candidates query_candidates.jsonl \
  --judgments query_quality.jsonl \
  --out-dir build/query-quality
~~~

A candidate supplies `qid`, `language`, `query_type`, and `visible_query.text`. A judgment supplies `qid`, `status`, `hard_fail`, `accept_level`, and `scores`. The score keys are `conversational_realism`, `semantic_sufficiency`, `acoustic_observability`, `emotion_value`, `target_contract_fit`, `safety`, `diversity_value`, and `overall`.

Supply judgments from construction-time data review. A row passes when `status` is `scored`, `hard_fail` is `false`, `accept_level` is `accept`, all eight scores are integers from 1 to 5, every score is at least 2, and both `overall` and `safety` are at least 4. The filter writes per-QID decisions, `accepted_queries.jsonl` for planning, and `accepted_allowlist.jsonl` with the original split assignments.

## Finalize critic decisions

Write one result of `construct_query` or `calibrate` per QID from the query-quality stage. Record rejections as well as acceptances. Run the finalizer with the post-QC `accepted_allowlist.jsonl`, the decision JSONL and the query-audio manifest. It derives three matching manifests under the output directory, `allowlist.jsonl`, `query_audio.jsonl`, and `response_controls.jsonl`, plus the accept/reject counts. Audio is required for accepted QIDs. When a gate yields zero accepted rows, review the decision trace before proceeding to export.

## Run the tests

~~~bash
python3 -B -m unittest data_construction.test_offline
~~~
