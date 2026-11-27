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
