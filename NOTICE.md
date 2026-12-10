# Third-party material

The `turns` scaffold (`wsbench/turns.py`, `wsbench/prompts.py`, `sandbox/wsb/kernel.py`) reproduces the design of the
editor harness of Experiment 8 of:

> Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab. *Sparks of Weight-Space Programming.* MIT CSAIL blog, 2026.
> https://rikiyat.github.io/blog/weight-space-programming/ — logs and prompts: https://github.com/RikiyaT/lm_understand-logs

`sandbox/TASK_TURNS_TEMPLATE.md` and the harness messages in `wsbench/turns.py` (the "EXPLAIN EVERY STEP" rejection,
the handoff message, the notices on pass size, notes and best-edit submission, and the Codex feature switches) are
adapted from `exp8_math/runs/p50c/message.txt`, `exp8_math/runs/p50c/turns/`, `exp8_math/notices/` and
`harness/codex_config.toml` of that repository, which are licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes: the target models, benchmarks, data, tool specification and
budget were adapted to WeightSpaceBench; the notices were folded into the task message; a notes check before forward
passes and a no-block safety limit were added. The harness code itself was not released by the authors and was
written independently here from the published prompts and logs.

Method guidance in the prompt also follows Hu et al., *Exploring Weight-Space Programming: Capabilities,
Generalization, and Limitations*, arXiv:2611.09382 (2026).

For Part 1 (weight-space identification), `sandbox/TASK_PART1_TEMPLATE.md` and the character-level Transformer
architecture and normalization in `wsbench/part1/` are adapted from Experiment 3 (`exp3_language/runs/english_r0/message.txt`
and `exp3_language/python_dataset/scripts/`) of the same `RikiyaT/lm_understand-logs` repository (CC BY 4.0).
Changes: extended from 3 corpora to 4 (adding jieba word-segmented Mandarin Pinyin with `ü` -> `v`), dropped the
line-shuffled distractor, and adapted to the persistent-kernel turn harness with step-by-step explanations.
