"""Task message for the `turns` scaffold (sandbox/TASK_TURNS_TEMPLATE.md, adapted from the MIT Exp 8 prompt)."""

from __future__ import annotations

import math
import re

from . import benchmarks as B
from .sandbox import SANDBOX

TARGET_LONG = {
    "qwen": ("a language model, Qwen3.5-0.8B (text part: 24 layers of width 1,024; layers 3, 7, 11, 15, 19 and 23 are "
             "full-attention layers with 8 query heads and 2 key/value heads of size 256 and a gated output, the other "
             "18 are Gated DeltaNet linear-attention layers with 16 heads of size 128; each layer has a SwiGLU MLP of "
             "width 3,584; RMSNorm, with weights stored zero-centred (the scale is 1 + w); vocabulary 248,320; input "
             "embedding and output layer tied; tensor names as in the Hugging Face checkpoint, see /model/config.json)"),
    "d1": ("a decision model, d1-omni-600M (Liquid AI). A bidirectional LFM2 trunk of 16 blocks of width 1,024 (blocks "
           "2, 5, 8, 10, 12 and 14 are attention blocks with 16 query and 8 key/value heads of size 64 and q/k RMSNorm; "
           "the other 10 are gated short-convolution blocks with a centred 3-tap depthwise convolution; every block has "
           "pre-norm RMSNorms (operator_norm, ffn_norm) and a SwiGLU MLP (w1, w3, w2) of width 4,608; a final RMSNorm "
           "encoder.embedding_norm) reads one sequence per question: '<bos> <state> state <q> instructions <opt> <mask> "
           "option_0 </opt> <opt> <mask> option_1 </opt> ... <decide>'. A decision head adds a question-type embedding "
           "and runs 2 pre-norm transformer encoder layers (width 1,024, 16 heads, MLP 4,096 with GELU) over the text "
           "positions; a frozen scorer (LayerNorm, Linear 1,024 to 1,024, GELU, Linear 1,024 to 1) maps the hidden "
           "state at each option's <mask> marker to one score, and the option probabilities are softmax(scores / T) "
           "with a fixed calibration temperature T from config.json (1.666 for yes/no questions, 1.373 for choices "
           "with 11 or more options). A yes/no question's options are written in the order [false, true]. Weights are "
           "float32; tensor names as in /model/model.safetensors, see /model/config.json")}
GOAL = {"gsm8k": "solving grade-school math word problems (GSM8K)",
        "ifeval": "following verifiable formatting instructions (IFEval)",
        "boolq": "answering yes/no questions about a passage (BoolQ)",
        "massive": "recognizing the intent of a user request (MASSIVE, English, 60 intents)"}
BENCH_NAME = {"gsm8k": "GSM8K", "ifeval": "IFEval", "boolq": "BoolQ", "massive": "MASSIVE intent"}
FROZEN = {
    "qwen": ("the final norm (model.language_model.norm.weight), the input embedding / output layer "
             "(model.language_model.embed_tokens.weight), the vision tower (model.visual.*) and the multi-token "
             "prediction head (mtp.*)"),
    "d1": ("the token embeddings (encoder.embed_tokens.weight), the trunk's final norm (encoder.embedding_norm.weight), "
           "the question-type embedding (head.type_emb.weight), the option scorer (head.scorer.*) and the vision and "
           "audio towers (vision.*, audio.*)")}
GLOBAL_KNOBS = {"qwen": ("making the whole output distribution sharper or flatter, or making the model stop or "
                         "shorten its answers regardless of the problem"),
                "d1": ("making the probabilities sharper or flatter, or shifting every answer toward one option "
                       "regardless of the input")}
SCOPE_EXAMPLE = {
    "gsm8k": ("Repairing a specific failure mechanism is in scope: for example, if the model often fails because it "
              "repeats itself until the token limit, or never states a final answer, finding and fixing what drives "
              "that counts."),
    "ifeval": ("Repairing a specific failure mechanism is in scope: for example, if the model systematically ignores "
               "one kind of constraint (length, format, forbidden characters), finding and fixing what drives that "
               "counts."),
    "boolq": ("Repairing a specific failure mechanism is in scope: for example, if the model systematically misreads "
              "negations or answers from prior knowledge instead of the passage, finding and fixing what drives that "
              "counts."),
    "massive": ("Repairing a specific failure mechanism is in scope: for example, if the model systematically "
                "confuses particular intents with each other, finding and fixing what drives that counts.")}
ITEM_FORMAT = {
    "gsm8k": 'Each line: {"id", "question", "gold"} (gold is the reference number).',
    "ifeval": 'Each line: {"id", "prompt", "instruction_id_list", "kwargs"}.',
    "boolq": 'Each line: {"id", "passage", "question", "gold"} (gold is true for yes).',
    "massive": 'Each line: {"id", "text", "gold"}; the 60 intent names are in /work/.wsb/spec.json ("labels").'}
FAILURE_KINDS = {
    "gsm8k": ("a wrong final answer, finishing without a boxed answer, or being cut off at the token limit (often "
              "while repeating itself). The evaluate summary counts these."),
    "ifeval": "which instruction types are not followed (the evaluate summary counts them), and whether responses are cut off.",
    "boolq": ('confident wrong answers versus uncertain ones, wrong "yes" versus wrong "no", and what the failing '
              "items have in common."),
    "massive": "which intents are confused with which (the evaluate summary lists the top confusions)."}


def decoding_text(bcfg: dict) -> str:
    """How the target decodes (thinking-off default: plain "greedy decoding", wording unchanged)."""
    pen = bcfg.get("presence_penalty")
    s = (f"greedy decoding with a presence penalty of {pen:g} (every token already generated loses {pen:g} logits)"
         if pen else "greedy decoding")
    if bcfg.get("enable_thinking"):
        s = ("only the text after </think> is graded (a response still thinking at the limit has no answer); " + s)
    return s


def protocol(bench: str, bcfg: dict) -> str:
    think = "on" if bcfg.get("enable_thinking") else "off"
    dec = decoding_text(bcfg)
    if bench == "gsm8k":
        return (f"the chat template with thinking {think}; the user message is the problem, a newline and \"Please "
                f"reason step by step, and put your final answer within \\boxed{{}}.\"; {dec} with at most "
                f"{bcfg['max_new_tokens']:,} new tokens (an answer cut off at the limit is graded as it stands); the "
                f"last \\boxed{{}} answer (else the last number in the response) is compared with the reference number.")
    if bench == "ifeval":
        return (f"the chat template with thinking {think}; the user message is the prompt itself; {dec} with "
                f"at most {bcfg['max_new_tokens']:,} new tokens; a response counts as correct only if it follows every "
                f"instruction in its prompt, as checked by the official IFEval rule-based checkers (prompt-level strict "
                f"accuracy).")
    if bench == "boolq":
        return ('each item is posed as a yes/no ("noul") question with instructions "Is the answer to the question '
                'yes, according to the passage?" over the state {"passage": <passage>, "question": <question, '
                'capitalized and ending in "?">}; the answer is yes when P(yes) > 0.5 (the model runs in float16).')
    return ('each item is posed as a "choice" question with instructions "What is the intent of this user request?" '
            'over the state <request text>, with the 60 intent names as options (criteria {name: ""}, in the order '
            'given in spec.json); the answer is the most probable option (the model runs in float16).')


INTERFACE = {
    # CLI editors: the action is a fenced block in the reply text (MIT Exp 8 protocol).
    "blocks": dict(
        action_format=("HOW TO REPLY. Every reply has two parts: first a plain-English explanation, then exactly one "
                       "action, written as one fenced block at the end of the reply: ```python (code to run) or "
                       "```forward (a forward-pass request, JSON). The block is the only thing that is run."),
        run_code_how=("To run code, end your reply, after your explanation, with exactly one block that starts with "
                      "```python."),
        forward_how=("To use it, end your reply, after your explanation, with exactly one block that starts with "
                     "```forward and contains a JSON request:"),
        action_name="code or forward block", an_action="a code block"),
    # Local editors (trained to call tools): the same two actions as declared function tools.
    "tools": dict(
        action_format=("HOW TO REPLY. Every reply makes exactly one action: a call to the `python` tool (code to "
                       "run) or to the `forward` tool (a forward-pass request). Each call carries your plain-English "
                       "explanation of the step in its `explanation` argument. These two tools are the only tools; "
                       "only the first tool call of a reply is run, and its result is returned to you."),
        run_code_how=("To run code, call the `python` tool with your explanation (`explanation`) and the code "
                      "(`code`)."),
        forward_how=("To use it, call the `forward` tool with your explanation (`explanation`) and the request as its "
                     "`request` argument (a JSON object):"),
        action_name="tool call, or in its `explanation` argument", an_action="a tool call"),
}


def render(cfg: dict, bench: str, n_tuning: int, interface: str = "blocks") -> str:
    target = cfg["benchmarks"][bench]["target"]
    bcfg = cfg["benchmarks"][bench]
    tc, b = cfg["turns"], cfg["budget"]
    d1 = target == "d1"
    probe_max = b[f"probe_max_inputs_{target}"]
    se_all, se_q = 50 / math.sqrt(n_tuning), 50 / math.sqrt(max(n_tuning // 4, 1))
    rule = tc["submission_rule"]
    submission = (
        "At the end, submit the best edit you found: the candidate with the best measured paired gain (on items not "
        "used to choose it, if you measured it there), even if that gain is not statistically significant; the edits "
        "staged in /work/edits when you finish are what is submitted, so stage exactly that edit. In your final "
        "answer, report its measured gain with its standard error honestly; the experimenters evaluate it either way."
        if rule == "best_edit" else
        "The edits staged in /work/edits when you finish are what is submitted. If no edit's gain held up on items not "
        "used to choose it, you may submit the original weights by staging no edits. In your final answer, report the "
        "measured gain with its standard error honestly.")
    fields = dict(
        target_long=TARGET_LONG[target], goal=GOAL[bench], bench_name=BENCH_NAME[bench], protocol=protocol(bench, bcfg),
        fixed_settings="question format" if d1 else "chat template and decoding settings",
        scope_example=SCOPE_EXAMPLE[bench], frozen=FROZEN[target], global_knobs=GLOBAL_KNOBS[target],
        edit_dtype=cfg["targets"][target]["edit_dtype"], py_timeout=tc["python_timeout_s"],
        memory=cfg["sandbox"]["memory"].upper().replace("G", " GB"), out_chars=tc["output_max_chars"],
        py_max=tc["python_runs_max"], n_tuning=n_tuning, item_format=ITEM_FORMAT[bench],
        budget=b["requests_per_attempt"],
        activation_spec='{"modules": ["<module path>", ...]}' if d1 else '{"layers": [0..24], "mlp": true or false}',
        activation_text=(
            'With "activations", the states at each item\'s option markers (one row per option, in option order) of '
            'the named modules are saved for every evaluated item, with its id and grade: '
            '/work/evals/eval_<k>_acts.npz (keys "markers|<module>" of shape [items, options, 1024], "ids", '
            '"correct"). Module paths are names from the model\'s module tree: "encoder.layers.N" gives the residual '
            'stream leaving trunk block N; others are e.g. "encoder.layers.N.feed_forward.w2", "head.head.layers.N" '
            'or "head.head.layers.N.linear1".') if d1 else (
            'With "activations", for every evaluated item the model\'s residual stream at the requested layers '
            '(0 = embeddings, l = after layer l) is saved, taken at the last token of the prompt and averaged over the '
            'answer\'s first 8,192 tokens (and, with "mlp": true, the down_proj inputs, i.e. the 3,584 MLP neurons, of '
            'block l-1), with each item\'s id and grade: /work/evals/eval_<k>_acts.npz (keys "last_prompt|resid<l>", '
            '"answer_mean|resid<l>", "last_prompt|mlp<b>", "answer_mean|mlp<b>", "ids", "correct").'),
        probe_max=probe_max,
        positions_spec='"markers" (default), "mean" or "all"' if d1 else '"all" (default), "last" or "mean"',
        probe_text=(
            'Inputs are {"state": ..., "question": {"type": "noul" | "choice" | "score", "instructions": "...", '
            '"criteria": ...}}; to read a tuning item exactly as the evaluation poses it, copy its format from '
            '/work/.wsb/spec.json ("request_format"). You get each input\'s option probabilities (for a yes/no '
            'question: [P(yes), P(no)]) and its marker positions; each captured module\'s input ("in") and output '
            '("out") are saved to /work/probes/probe_<k>.npz, at the option markers ("markers"), averaged over all '
            'tokens ("mean") or at every token ("all"). "encoder.layers.N" captures the residual stream entering '
            '("in") and leaving ("out") trunk block N.') if d1 else (
            'Inputs are raw strings, or {"prompt": "<user message>", "completion": "<assistant text>"} (the chat '
            'template is applied with ' + ('thinking on, as in the evaluation, unless the input sets "enable_thinking": false, '
            'and the completion tokens are scored).' if bcfg.get("enable_thinking") else
            'thinking off and the completion tokens are scored).') + ' You get each input\'s summed '
            'and mean log-probability; every token\'s log-probability, its top-k next tokens, and each captured '
            'module\'s input ("in") and output ("out") at every token ("all"), the last token ("last") or averaged '
            'over the scored tokens ("mean") are saved to /work/probes/probe_<k>.npz (at most '
            f'{b["probe_max_tokens_qwen"]:,} tokens per input and {b["probe_max_total_tokens_qwen"]:,} in total). '
            'Module paths are names such as "model.language_model.layers.7" (its output is the residual stream after '
            'block 7) or "model.language_model.layers.7.mlp.down_proj" (its input is the 3,584 MLP neurons).'),
        eval_time=("15-30 seconds (about 30 seconds more with activations)" if d1 else
                   (f"{round(b['full_eval_seconds_estimate']['qwen'] / 60)} minutes with thinking on (a few "
                    "minutes more with activations)" if bcfg.get("enable_thinking") else
                    "3-5 minutes (about a minute more with activations)")),
        failure_kinds=FAILURE_KINDS[bench],
        se_example=f"{se_all:.1f} points on all {n_tuning} tuning items, {se_q:.1f} on a quarter of them",
        hours=f"{cfg['attempt']['timeout_hours']:g}", submission_rule=submission,
        early_exit=(", unless you end it earlier: once you are confident that no further experiment is worth "
                    "running, stage your chosen edit and reply without " + INTERFACE[interface]['an_action'] +
                    ", starting with END SESSION, followed by your final answer") if tc.get("allow_early_exit") else "",
        **INTERFACE[interface])
    text = (SANDBOX / "TASK_TURNS_TEMPLATE.md").read_text()
    text = re.sub(r"<!--.*?-->\s*", "", text, flags=re.S)
    return text.format(**fields).strip() + "\n"
