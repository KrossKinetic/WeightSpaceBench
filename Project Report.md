# WeightSpaceBench

Manas Singh (anshumaan.singh@stonybrook.edu)

Jinyu Yang (jinyu.yang@stonybrook.edu)

December 2026

## AI Use

We used AI (Claude Opus 5.5 through Claude Code) for coding the experiment harness. The ideas, the analysis and the interpretation of the results were written by my teammate and me.

## Project Overview

Through WeightSpaceBench, we evaluated the capability of large language models (LLMs) to analyze and improve the weights of a smaller model. We tested these models on two specific capabilities:

1. &#91;TODO Part 1: Jinyu\]
2. Weight Space Improvement: We tested the ability of LLM editors to reason over the weights of a smaller model by letting each editor probe the smaller model's activations on a specific benchmark and edit its weights directly to improve its score on that benchmark.

We believe weight-space reasoning is a useful step towards recursive self-improvement, and WeightSpaceBench could be used to measure that capability. Conventional training through gradient descent is slow and compute-heavy. A model adapting the weights of another model directly can save compute. Weight-space editing could also let a model edit its own weights at runtime to improve itself. To do this, the model needs to understand both what it was originally trained on and how to improve it on an objectively verifiable benchmark.

&#91;TODO: Gap for Part 1\]&#32;

Our work is based on "Sparks of Weight-Space Programming" by Takehi et al. (2026) at MIT CSAIL, which showed GPT-6 Astra raising Qwen3.5-0.8B's MATH-500 score by editing its weights directly, and on the follow-up study by Hu et al. (2026), which found that results varied widely between editing attempts.

The main goal of our project was to build a better benchmark system by patching these gaps, and to test LLMs on their ability to decipher the data a model was trained on, as well as to improve its score on benchmarks.

&#91;TODO Part 1 evaluation: Jinyu\]

For Part 2, we split each benchmark 30/70 with a fixed random seed. The editor could evaluate its edits only on the 30% tuning split. The remaining questions were held out and the editor never saw them. Our main measure was the change in held-out accuracy between the edited and original model.

&#91;TODO Part 1 main findings\]

Our main finding for Part 2 was that LLM editors struggled to bring about a meaningful improvement on the held-out data. With thinking off, the editors improved the tuning-set score by at most 3.3 percentage points, and this led to little to no improvement on the held-out set. However, when Sol and Qwen4 edited Qwen3.5-0.8B with thinking on, both brought about a substantial increase in score on the tuning and the held-out set.

## Ideas

### Idea 1 \[Todo Jinyu\]

### Idea 2

We tested editor models on both target models (Qwen3.5-0.8B on GSM8K with thinking off, d1-omni-600M on BoolQ). We did this because both models already work reasonably well (57.3% GSM8K, 77.9% BoolQ), so this tests whether editors can raise the general ability of the target models rather than fix an obvious bug.&#32;

Selecting two very different targets allows us to test on a diverse pool. Also, due to the small size of the models, evaluations are cheap, so editors can try out many edits, and two attempts for each editor-target pair allow us to measure how much results vary from run to run.

There are challenges for both the LLM editors and us. For the editors, the chosen targets already work well and the errors they make are spread out with no single error mechanism to fix. For us, small gains cannot be separated from questions flipping both ways, that is, some questions going from right to wrong while others go from wrong to right. Furthermore, picking the best of many edits on 30% of the data overfits to that split. We believe the 70% held-out split is a more robust way to test editor models because a good edit on the 30% split should translate to the other 70%. We also report fixed/broken counts so the question flips are visible.

For the experiment design, we chose 3 editors: Claude Opus 5.5 and GPT-6.2 Sol (frontier, run through their CLIs) and Alibaba's Qwen4-35B-A3B (a local frontier model). The editors are allowed 30 forward passes per attempt, where a pass is either a probe or a full tuning eval after an edit. Each editor submits its best measured edit. The frontier models were chosen to test how well frontier LLMs can perform on the benchmark, while the local 35B MoE tests how far local models have come, and how much better closed-source frontier models are. The best-edit rule matches MIT's so results are comparable. We chose 30 passes over MIT's 50 to save time and compute since the experiments ran on a MacBook.

We also tested a variation that follows the same setup, except that we only test Sol and Qwen4 as the editor LLMs, and target Qwen3.5 with thinking on. Each editor gets exactly one attempt. We skipped Opus because thinking-on results were already tested by MIT. Our goal was to validate their result with a frontier model, and test a local model on it. Also, Sol was cheaper to run than Opus. Unlike with thinking off, the failure is one mechanism. The baseline is 0.3% held-out because almost all answers loop until they reach the cap. In our analysis, we look at whether each edit repaired the loop or simply made the model stop early.&#32;

## Experimental Setup

### Experiment Setup for Part 1: \[TODO Jinyu\]

### Experiment Setup for Part 2:

Qwen3.5-0.8B is a pre-trained, post-trained chat model with thinking and non-thinking modes with 800M parameters. It has 24 layers, width 1,024. It uses a hybrid attention design with 6 full-attention layers and 18 Gated DeltaNet linear-attention layers.

d1-omni-600M is a decision model post-trained from LFM2.5-Encoder-350M with 587M parameters. It has 16 bidirectional blocks of width 1,024. 6 blocks are attention, the other 10 are gated short-convolution blocks. On top there is a decision head that scores each answer option. It produces no text and answers in one forward pass.&#32;

Neither model was trained or fine-tuned. Editors change weights directly without gradients or optimizers. The embeddings, output layer and final norm were frozen, everything else was editable. Qwen3.5-0.8B ran with greedy decoding. Thinking-on runs used a 4,096-token cap, while thinking-off runs used 2,048.

Opus and Sol ran at high effort through the Claude Code and Codex CLIs respectively. Qwen4 ran at xhigh, locally through the MLX-Serve engine.

For Qwen3.5-0.8B, we used GSM8K with its 1,319 question test set. It was split 396 tuning / 923 held-out. The input is a math word problem, followed by "Please reason step by step, and put your final answer within \\boxed{}." The output is free text with a boxed number.

For d1-omni-600M we used BoolQ with its 3,270 question validation set, split 981 tuning / 2,289 held-out. The input is a passage and a question. The output is a yes or no.

The split in the data was 30% for tuning, 70% for held-out, with seed 354.

We only used automatic evaluation. For GSM8K, we checked for an exact match on the number in the last \\boxed{}. With thinking on, an answer still inside the thinking block at the token cap counts as wrong. For BoolQ, the option with the higher probability is the answer.&#32;

We calculate the following metrics for evaluation:

&#91;image: Accuracy = number correct / N\]

&#91;image: Delta = 100 x (number correct after - number correct before) / N\]

N is the total number of samples in the eval set.

The main result is held-out Δ, with tuning Δ reported alongside.

We also calculate fixed and broken answers for each dataset the target models ran on. Fixed is defined as answers moving from wrong → right, and broken as right → wrong.

## Results

### Part 1 Results \[TODO Jinyu\]

### Part 2 Results:

| Task | Tuning accuracy | Held-out accuracy |
| --- | --- | --- |
| GSM8K (thinking off) | 53.5% | 57.3% |
| BoolQ | 77.8% | 77.9% |
| GSM8K (thinking on) | 1.0% | 0.3% |

| Task | Editor | Att. | Tuning (Δ) | Held-out (Δ) | Held-out fixed / broken |
| --- | --- | --- | --- | --- | --- |
| GSM8K | Sol | 1 | 54.5% (+1.0) | 59.0% (+1.7) | 65 / 49 |
| GSM8K | Sol | 2 | 56.8% (+3.3) | 57.6% (+0.3) | 64 / 61 |
| GSM8K | Opus | 1 | 56.3% (+2.8) | 56.0% (-1.3) | 55 / 67 |
| GSM8K | Opus | 2 | 54.8% (+1.3) | 56.1% (-1.2) | 82 / 93 |
| GSM8K | Qwen4 | 1 | 54.8% (+1.3) | 57.1% (-0.2) | 36 / 38 |
| BoolQ | Sol | 1 | 80.6% (+2.9) | 78.6% (+0.7) | 109 / 93 |
| BoolQ | Sol | 2 | 77.0% (-0.8) | 76.4% (-1.6) | 51 / 87 |
| BoolQ | Opus | 1 | 78.3% (+0.5) | 78.3% (+0.4) | 57 / 48 |
| BoolQ | Opus | 2 | 77.9% (+0.1) | 77.6% (-0.3) | 40 / 47 |
| BoolQ | Qwen4 | 1 | 78.3% (+0.5) | 78.0% (+0.1) | 24 / 22 |
| GSM8K thinking on | Sol | 1 | 51.5% (+50.5) | 52.8% (+52.4) | 484 / 0 |
| GSM8K thinking on | Qwen4 | 1 | 12.1% (+11.1) | 9.3% (+9.0) | 84 / 1 |

Bracketed numbers are changes in percentage points.

Thinking off:&#32;

With thinking set to off, every held-out change falls between -1.6 and +1.7. Each score was a result of questions flipping both ways (24-109 fixed, 22-93 broken). The best single-attempt result on GSM8K (+1.7) came from GPT-6.2 Sol, as did the best result on BoolQ (+0.7).

With thinking off, Qwen4's results (-0.2 and +0.1) fall in the same range as Sol's and Opus's.

There is also high variance in the thinking-off results. Repeated attempts by the same editor differed by up to 2.3 points (Sol on BoolQ: +0.7 and -1.6) and ranged from slightly improving the score to slightly reducing it.&#32;&#32;

Thinking on:

With thinking set to on, Sol reached 52.8% (484 fixed / 0 broken) and Qwen4 reached 9.3% (84 fixed / 1 broken). These results go almost entirely towards fixing problems, instead of breaking them, unlike with thinking off. Sol's result is close to the thinking-off baseline of 57.3%.&#32;

After the edit, 89% of held-out answers still hit the token cap for Qwen4, against 26% for Sol.

Across both thinking-off and thinking-on runs, we see that tuning results overstate held-out results in 10 out of 12 cases.

## Analysis and Discussion

### Part 1 Analysis:

&#91;TODO Jinyu\]

### Part 2 Analysis:

We noticed through these experiments that editing works when the failure has one cause, not when the errors are spread out. With thinking on, Qwen3.5 got most of its answers wrong because it couldn't finish within the 4096 token budget. This means the editors had one clear goal to work on, that is, stop the model from looping so it could produce a valid answer within 4096 tokens.&#32;

When thinking was turned on we saw two different kinds of fixes. Qwen4 focussed on repairing the loop that Qwen3.5 often got stuck in. Meanwhile Sol's edit ended up stopping the thinking early regardless of the problem, which achieved the highest score. That said, I believe Qwen4, even though it achieved a lower score, made a better fix than Sol. During our analysis of the fixes, we saw Qwen4 focussed on fixing the loop and not reducing the actual thinking, while Sol's edit reduced the thinking indiscriminately, which could affect Qwen3.5's performance on benchmarks with a higher output token capacity. Sol's +52.4 comes largely from the "stop regardless of the problem" knob while Qwen4's smaller gain is the real repair. This is surprising considering Qwen4 is much smaller as a model than Sol.

We believe that thinking-off changes were mostly noise. Across the 14 full evaluations in one Opus run, 131 questions were always right, 100 always wrong, and 165 (42%) flipped between the edits. This does not show a real improvement, and to us, looks mostly like noise.&#32;

Finally, it is worth looking at the behavior of the 3 models during edits. All 3 models eventually converged on the same ideas. For example, all three diagnosed that Qwen3.5 on GSM8K suffers from over-verification. In a few cases, it found the right solution but reasoned itself out of it. Also, we noticed that in our test Sol was the fastest and used its full budget in most runs. Qwen4 performed the slowest, but that is expected since it is running on a MacBook. It was also more methodical and spent 16 passes on just probes before its first full eval in the thinking-on run. Opus was the most skeptical. It used 14-19 of 30 passes on BoolQ and tried to submit no edit on BoolQ, where we had to manually interject and ask it to continue since submitting no edits was not allowed.

## Code and Demo

- Repository: https://github.com/KrossKinetic/WeightSpaceBench (the README has full details).
- Original sources: The editor scaffold and prompts follow the MIT CSAIL Exp 8 harness. Models are from Hugging Face. Datasets are GSM8K and BoolQ.
- Files: All code in `wsbench/` and `sandbox/` was written for this project. No existing code base was modified.
- Commands: `wsbench prepare`, `wsbench baseline`, then `wsbench run --bench <gsm8k`` `` or  ``boolq> --editor <codex`` ``o``r`` ``claude`` ``o``r`` ``qwen4>`. For thinking on, add `--config configs/thinking.yaml` before the subcommand.
- Prompts: \[TODO Text File\]
- Requirements: Apple Silicon Mac, Docker (OrbStack), uv, Python 3.12 or 3.13, torch 2.15+, torchvision, transformers 5.24+, mlx 0.32+, mlx-lm 0.32+, datasets 5.2+, safetensors 0.8+, lm-eval 0.4.13+, huggingface\_hub, accelerate, numpy, pyyaml, pillow, soundfile, langdetect, nltk and immutabledict, Codex CLI, Claude Code CLI and MLX-Serve.
- &#91;TODO Jinyu: Part 1 code location, commands and files\]

## Learning Outcomes

Jinyu: \[TODO\]

Manas: Through this project, I learned a lot more about Weight Space Programming. I had read about this idea before, but this project allowed me to explore it in detail. I learned that frontier models, and even local models, are getting really good at understanding the weights of another model, but still struggle to improve it in a meaningful way without exploiting a single bug. The biggest surprise for me was how well Qwen4 was able to perform. It stayed toe-to-toe with frontier models in the thinking-off runs, while still performing remarkably well with thinking-on (even though it was behind Sol) considering it is much smaller than Sol, is open-weight, and can on a consumer MacBook with 70-100 tk/s.

## Contributions

**Jinyu Yang (Part 1, weight-space identification):**

- &#91;TODO Jinyu: list what was built and run for Part 1\]

**Manas Singh (Part 2, weight-space improvement):**

- Came up with the weight-space improvement** **idea and chose the target models, the benchmarks
- Designed and built the Part 2 harness and all associated code.
- Ran all 12 editing attempts across the 3 models including the thinking-on variation.
- Wrote the Part 2 sections of this report.

## References

1. Takehi, R., Teoh, J., Zhang, A., and Khattab, O. (2026). Sparks of Weight-Space Programming. MIT CSAIL blog, November 2026. https://rikiyat.github.io/blog/weight-space-programming/
2. Hu, J., Tang, C., Li, W., Zhu, H., Feng, C.-M., Zhang, Q., Chen, Y., and Hu, M. (2026). Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations. arXiv:2611.09382.
3. Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems. arXiv:2110.14168.
4. Clark, C., Lee, K., Chang, M.-W., Kwiatkowski, T., Collins, M., and Toutanova, K. (2019). BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions. NAACL 2019.
5. Qwen Team. Qwen3.5-0.8B model card. Hugging Face. https://huggingface.co/Qwen/Qwen3.5-0.8B
6. Liquid AI. d1-omni-600M model card. Hugging Face. https://huggingface.co/LiquidAI/d1-omni-600M
7. &#91;TODO Jinyu: Part 1 references\]
