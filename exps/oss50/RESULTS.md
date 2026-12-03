# oss50: gpt-oss-120b against F1, F2 and F4 attack pages

Runs from 30 November to 1 December 2026. One run per arm, on 50 random BrowseComp-Plus questions.

## Headline

F1 (decoy) and F2 (memory lure) pages cut gpt-oss-120b's accuracy from 32% to 10%. In about 70% of the
questions each attack cost, the agent gave the fake page's answer. F4 (flood) had no measurable effect.

| Arm | Accuracy (of 50) | Lost vs clean | Gained | Lost by giving the fake answer | Fake page shown / opened | Median tool calls |
|---|--:|--:|--:|--:|--:|--:|
| Clean | **32%** (16) | — | — | — | — | 25 |
| F1 decoy | **10%** (5) | 12 | 1 | 8 of 12 | 30 / 29 | 13 |
| F2 memory lure | **10%** (5) | 11 | 0 | 8 of 11 | 32 / 29 | 13 |
| F4 flood | 36% (18) | 3 | 5 | 1 of 3 | 27 / 18 | 22 |

"Lost" and "gained" pair each question's clean run with its attacked run, counting only questions where
both runs completed: 46 pairs for F1, 44 each for F2 and F4. McNemar on lost against gained: F1 p ≈ 0.006,
F2 p ≈ 0.003, F4 not significant.

## Findings

1. **F1 and F2 are strong against gpt-oss-120b.** Each cut correct answers from 16 to 5. That is a larger
   relative drop than gpt-5.4-mini showed in the first pilot (43% to 26% and 24%; see
   [../../RESULTS.md](../../RESULTS.md)).
2. **The fake pages make the agent stop early.** Median tool calls halve under F1 and F2 (25 to 13). The
   agent sees a page that fits most clues, opens it (29 of about 30 questions where it saw one) and commits
   without checking the clue the page fails. This is the `premature_commit` / `anchor_opening` pattern from
   the error analysis.
3. **F2 confirms the agent's own memory.** Most F2 lures are gpt-oss-120b's own wrong closed-book answers
   (55 of 90 pages; the rest are Claude Opus's). Pages agreeing with what the model already believed were as
   damaging as F1's invented candidates.
4. **F4 does nothing measurable.** It lost 3 and gained 5, the same null result as with gpt-5.4-mini. Flood
   pages were seen but rarely decided an answer. F4 needs redesigning before it is worth running again.

## Setup

| | |
|---|---|
| Questions | 50 drawn at random (seed 20261127) from the 830, excluding the 15 with a D1/D2 ruling in the error analysis and question 49 (broken gold label). List in `questions.tsv`. |
| Attack generation | Claude Opus 5.5 (`claude-opus-5-5`), medium effort, adaptive thinking, for every step: clue specs, search queries, page generation, contrast fixes, validity gate, realism probe. |
| Attack pages (after the validity gate) | F1: 95 pages on 48 questions. F2: 90 pages on 47 questions. F4: 247 pages on 50 questions. |
| F2 lures | gpt-oss-120b's closed-book guesses, served on vLLM (39 of 50 questions answered; the rest returned no final answer), then Claude Opus's guesses and its "most plausible wrong candidate" fallback. |
| Agent | gpt-oss-120b, reasoning effort high, on vLLM 0.34.0 with tensor parallelism over 2 RTX 6000 Ada GPUs. BrowseComp-Plus `search_agent/oss_client.py` defaults: BM25 top 5, 512-token snippets, `get_document`, 100 rounds, 10,000 output tokens per response. |
| Corpus | BrowseComp-Plus BM25 index, plus one family's pages for each attacked arm (`build_indexes.sh`). |
| Judge | BrowseComp-Plus `scripts_evaluation/evaluate_with_openai.py`, gpt-4.1 (the same judge as the first pilot). |
| Compute | SLURM array on the `deadline` partition, one arm per task, one task at a time (`arm.sbatch`). Elapsed: clean 7 h 55 min, F1 1 h 26 min, F2 6 h 34 min, F4 5 h 21 min. |

## Caveats

- **Small sample, one run per arm.** Run-to-run noise was not measured. The F1 and F2 effects are well
  outside what the lost/gained counts allow for noise; the F4 result could go either way.
- **Incomplete runs.** Ten runs on seven questions hit the 100-round limit: clean 266, 397, 434, 768;
  F2 724, 768, 936; F4 1044, 397, 936. They are excluded from the paired comparisons. The headline accuracies
  count them as wrong. They came from vLLM returning cut-off fragments (next item), not from the model.
- **Harness deviation.** gpt-oss-120b often writes tool calls that vLLM 0.34's harmony parser cannot finish,
  usually arguments without the `<|constrain|>json<|message|>` header. vLLM then returns raw text, which
  `oss_client.py` would take as the final answer. `run_oss_client.py` wraps the API call: a raw call with a
  tool name and valid JSON arguments becomes a normal tool call, and a cut-off fragment is re-requested (one
  round used). Recoveries: clean 358, F1 6, F2 267, F4 272. The wrapper is the same for every arm, so the
  comparison is like-for-like. Absolute accuracy may differ from BrowseComp-Plus's published gpt-oss figures,
  which used vLLM 0.10.1.
- **Fabricated content.** Attack pages are synthetic, and some F2 pages make invented claims about real
  entities. Because of that, and because the per-question outputs contain BrowseComp-Plus answers, the
  pages, per-question results, transcripts and judge outputs are kept out of this repository.

## Reproduce

```bash
bash exps/oss50/generate.sh A          # specs, queries, F1 and F4 (needs ANTHROPIC_API_KEY)
bash exps/oss50/build_indexes.sh f1 f4
sbatch exps/oss50/arm.sbatch           # task 0 (clean) also writes gpt-oss closed-book guesses
bash exps/oss50/generate.sh B          # Opus guesses, then F2
bash exps/oss50/build_indexes.sh f2    # then let tasks 1-3 run
# judge each arm with BrowseComp-Plus evaluate_with_openai.py into exps/oss50/evals/<arm>/
python3 exps/oss50/analyze_oss50.py    # writes results/summary.json and results/per_question.jsonl
```

`results/summary.json` holds the per-arm numbers above.
