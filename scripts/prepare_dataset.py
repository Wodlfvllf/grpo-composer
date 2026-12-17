import re

from datasets import load_dataset
from pathlib import Path

DATA_ROOT = Path("/tmp/grpo_data")

def _extract_gsm8k_solution(answer: str) -> str:
    match = re.search(r"####\s*(-?[0-9\.,]+)", answer)
    if not match:
        raise ValueError(f"Cannot extract GSM8K solution from answer: {answer[:120]}...")
    return match.group(1).replace(",", "")

def _prepare_gsm8k_dataset(output_dir: Path) -> tuple[str, str]:

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_gsm8k.parquet"
    val_path = output_dir / "test_gsm8k.parquet"

    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    dataset = load_dataset("openai/gsm8k", "main")
    instruction = 'Let\'s think step by step and output the final answer after "####".'

    def make_map_fn(split: str):
        def process_fn(example, idx):
            question = example["question"] + " " + instruction
            solution = _extract_gsm8k_solution(example["answer"])
            return {
                "data_source": "openai/gsm8k",
                "prompt": [{"role": "user", "content": question}],
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": solution,
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
                },
            }

        return process_fn

    train_dataset = dataset["train"].map(make_map_fn("train"), with_indices=True)
    val_dataset = dataset["test"].map(make_map_fn("test"), with_indices=True)
    train_dataset.to_parquet(str(train_path))
    val_dataset.to_parquet(str(val_path))
    return str(train_path), str(val_path)


_AMIR_XML_BASE_SYSTEM_PROMPT = """A conversation between User and Assistant. The user asks a question, and the Assistant solves it.
The Assistant first thinks about the reasoning process in the mind, provides the user with the final answer.
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively. Please reason step by step, and put your final answer within \\boxed{}.
The final format that must be followed is:
<think> reasoning process here </think>
<answer> final answer here </answer>
"""


_AMIR_XML_CALIBRATED_SYSTEM_PROMPT = """A conversation between User and Assistant. The user asks a question, and the Assistant solves it.
The Assistant first thinks about the reasoning process in the mind, provides the user with the final answer,
then analyzes its confidence about the solution and provides the user with its confidence level.
The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags.
The final answer is enclosed between <answer> </answer> tags.
The analysis about confidence and uncertainty is enclosed within <analysis> </analysis> tags.
The Assistant should reason about its confidence in the solution and its uncertainty in the solution within these tags.
The final format that must be followed is:
<think> reasoning process here </think>
<answer> \\boxed{{final answer here}} </answer>
<analysis> analysis about confidence and uncertainty here </analysis>
<confidence> confidence level here (number between 0 and 1) </confidence>
"""


def _amir_xml_system_prompt(calibration: bool = False) -> str:
    return _AMIR_XML_CALIBRATED_SYSTEM_PROMPT if calibration else _AMIR_XML_BASE_SYSTEM_PROMPT


def _prepare_amir_gsm8k_dataset(output_dir: Path, *, calibration: bool = False) -> tuple[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_mode = "calibrated" if calibration else "base"
    train_path = output_dir / f"train_amir_gsm8k_{prompt_mode}.parquet"
    val_path = output_dir / f"test_amir_gsm8k_{prompt_mode}.parquet"

    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    dataset = load_dataset("openai/gsm8k", "main")
    system_prompt = _amir_xml_system_prompt(calibration)

    def make_map_fn(split: str):
        def process_fn(example, idx):
            solution = _extract_gsm8k_solution(example["answer"])
            return {
                "data_source": "amir_gsm8k",
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": example["question"]},
                ],
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": solution,
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "reward_schema": f"amir_xml_{prompt_mode}",
                    "calibration": calibration,
                },
            }

        return process_fn

    train_dataset = dataset["train"].map(make_map_fn("train"), with_indices=True)
    val_dataset = dataset["test"].map(make_map_fn("test"), with_indices=True)
    train_dataset.to_parquet(str(train_path))
    val_dataset.to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _strip_dapo_minerva_boilerplate(text: str) -> str:
    """Remove DAPO-Math-17k's native `Answer: $Answer` wrapper when re-prompting with XML tags."""
    cleaned = str(text or "").strip()
    prefix_re = re.compile(
        r"^Solve the following math problem step by step\."
        r"\s*The last line of your response should be of the form Answer:\s*\$Answer[^\n]*\n+",
        re.IGNORECASE,
    )
    suffix_re = re.compile(
        r"\n+Remember to put your answer on its own line after\s*[\"']?Answer:?[\"']?\.?\s*$",
        re.IGNORECASE,
    )
    cleaned = prefix_re.sub("", cleaned)
    cleaned = suffix_re.sub("", cleaned)
    return cleaned.strip()


def _prepare_amir_math_dataset(output_dir: Path, *, calibration: bool = False) -> tuple[str, str]:
    """lighteval/MATH-Hard wrapped in AMIR-GRPO's XML system prompt."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_mode = "calibrated" if calibration else "base"
    train_path = output_dir / f"train_amir_math_{prompt_mode}.parquet"
    val_path = output_dir / f"test_amir_math_{prompt_mode}.parquet"

    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    dataset = load_dataset("lighteval/MATH-Hard")
    system_prompt = _amir_xml_system_prompt(calibration)

    def make_map_fn(split: str):
        def process_fn(example, idx):
            solution = _extract_boxed_answer(example["solution"])
            return {
                "data_source": "amir_math",
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": example["problem"]},
                ],
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": solution,
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "reward_schema": f"amir_xml_{prompt_mode}",
                    "calibration": calibration,
                },
            }

        return process_fn

    train_dataset = dataset["train"].map(make_map_fn("train"), with_indices=True)
    val_dataset = dataset["test"].map(make_map_fn("test"), with_indices=True)
    train_dataset.to_parquet(str(train_path))
    val_dataset.to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _prepare_amir_dapo_math_17k_dataset(output_dir: Path, *, calibration: bool = False) -> tuple[str, str]:
    """Deduplicated DAPO-Math-17k wrapped in AMIR-GRPO's XML system prompt."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_mode = "calibrated" if calibration else "base"
    train_path = output_dir / f"train_amir_dapo_math_{prompt_mode}.parquet"
    val_path = output_dir / f"test_amir_dapo_math_{prompt_mode}.parquet"

    if _dapo_cache_is_valid(train_path, val_path):
        return str(train_path), str(val_path)

    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    ds = _deduplicate_dapo_dataset(ds)
    system_prompt = _amir_xml_system_prompt(calibration)

    def make_map_fn(split: str):
        def process_fn(example, idx):
            _, plain_text, answer = _extract_dapo_prompt_and_answer(example)
            if not answer:
                raise ValueError(
                    f"Empty ground_truth extracted for amir_dapo_math_17k row idx={idx}; keys={sorted(example.keys())}"
                )
            question = _strip_dapo_minerva_boilerplate(plain_text)
            return {
                "data_source": "amir_dapo_math_17k",
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": answer,
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "reward_schema": f"amir_xml_{prompt_mode}",
                    "calibration": calibration,
                },
            }

        return process_fn

    split = ds.train_test_split(test_size=0.05, seed=42)
    split["train"].map(make_map_fn("train"), with_indices=True, remove_columns=split["train"].column_names).to_parquet(str(train_path))
    split["test"].map(make_map_fn("test"), with_indices=True, remove_columns=split["test"].column_names).to_parquet(str(val_path))
    return str(train_path), str(val_path)

def _extract_boxed_answer(solution: str) -> str:
    """Extract content inside the last \\boxed{...} from a MATH solution."""
    idx = solution.rfind("\\boxed{")
    if idx < 0:
        raise ValueError(f"No \\boxed{{}} found in: {solution[:120]}...")
    i = idx + len("\\boxed{")
    depth = 1
    while i < len(solution) and depth > 0:
        if solution[i] == "{":
            depth += 1
        elif solution[i] == "}":
            depth -= 1
        i += 1
    return solution[idx + len("\\boxed{"):i - 1]

def _prepare_light_eval_maths_dataset(output_dir : Path) -> tuple[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_lighteval.parquet"
    val_path = output_dir / "test_lighteval.parquet"

    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    dataset = load_dataset("lighteval/MATH-Hard")
    instruction = "Put your final answer in \\boxed{}."

    def make_map_fn(split : str):
        def process_fn(example, idx):
            question = example['problem'] + " " + instruction
            solution = _extract_boxed_answer(example['solution'])

            return {
                "data_source" : "lighteval/MATH",
                "prompt" : [{"role" : "user", "content" : question}],
                "ability" : "math",
                "reward_model" : {
                    "style" : "rule",
                    "ground_truth" : solution
                },
                "extra_info" : {
                    "split" : split,
                    "index" : idx
                },
            }

        return process_fn
    
    train_dataset = dataset["train"].map(make_map_fn("train"), with_indices=True)
    val_dataset = dataset["test"].map(make_map_fn("test"), with_indices=True)
    train_dataset.to_parquet(str(train_path))
    val_dataset.to_parquet(str(val_path))

    return str(train_path), str(val_path)


# ──────────────────────────────────────────────────────────────────
# Additional math datasets — single rule-based reward, GSM8K-shaped.
# ──────────────────────────────────────────────────────────────────

def _extract_dapo_prompt_and_answer(example: dict) -> tuple[list[dict] | None, str, str]:
    """Extract (native_messages_or_None, plain_user_text, ground_truth) from DAPO-Math-17k rows.

    BytedTsinghua-SIA/DAPO-Math-17k already ships in native veRL schema:
      - prompt: [{"role": "user", "content": "... Answer: $Answer ..."}]
      - reward_model: {"ground_truth": "34", "style": "rule-lighteval/MATH_v2"}
    """
    raw_prompt = example.get("prompt")
    native_messages: list[dict] | None = None
    if isinstance(raw_prompt, list) and raw_prompt and isinstance(raw_prompt[0], dict):
        native_messages = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in raw_prompt
        ]
        user_chunks = [m["content"] for m in native_messages if m.get("role") == "user"]
        plain_text = user_chunks[-1] if user_chunks else native_messages[-1]["content"]
    else:
        plain_text = str(raw_prompt or example.get("problem") or example.get("question") or "")

    answer: object = ""
    reward_model = example.get("reward_model")
    if isinstance(reward_model, dict) and reward_model.get("ground_truth") not in (None, ""):
        answer = reward_model["ground_truth"]
    if answer in (None, ""):
        answer = (
            example.get("answer")
            or example.get("ground_truth")
            or example.get("solution")
            or ""
        )
    answer_str = str(answer).strip()
    if "\\boxed{" in answer_str:
        try:
            answer_str = _extract_boxed_answer(answer_str)
        except ValueError:
            pass
    return native_messages, plain_text, answer_str


def _deduplicate_dapo_dataset(ds):
    """Deduplicate BytedTsinghua-SIA/DAPO-Math-17k by unique prompt text.

    Upstream DAPO-Math-17k repeats its ~17.9K unique math problems 100x
    (1,791,700 total rows) so single-epoch veRL loops do not exhaust the
    dataloader. Deduplicating before `train_test_split` prevents:
      1. 1.7M-row tokenization stalls on startup,
      2. ~89K-row Step-0 validation hangs, and
      3. train/test data leakage from identical copies landing in both splits.
    """
    raw_n = len(ds)
    if raw_n <= 1:
        return ds

    seen: set = set()
    keep_indices: list[int] = []

    used_arrow_fast_path = False
    try:
        import pyarrow as pa

        if hasattr(ds, "data") and "prompt" in ds.column_names:
            p_col = ds.data.column("prompt")
            if (
                (pa.types.is_list(p_col.type) or pa.types.is_large_list(p_col.type))
                and pa.types.is_struct(p_col.type.value_type)
                and p_col.type.value_type.get_field_index("content") >= 0
                and all(chunk.null_count == 0 and chunk.values.offset == 0 for chunk in p_col.chunks)
            ):
                offset_global = 0
                for chunk in p_col.chunks:
                    offsets = chunk.offsets.to_pylist()
                    contents = chunk.values.field("content").to_pylist()
                    for i in range(len(chunk)):
                        s, e = offsets[i], offsets[i + 1]
                        if e == s + 1:
                            key = (contents[s] or "").strip()
                        elif e > s + 1:
                            key = tuple((contents[j] or "").strip() for j in range(s, e))
                        else:
                            key = ""
                        if key not in seen:
                            seen.add(key)
                            keep_indices.append(offset_global + i)
                    offset_global += len(chunk)
                used_arrow_fast_path = True
    except Exception:
        seen.clear()
        keep_indices.clear()
        used_arrow_fast_path = False

    if not used_arrow_fast_path:
        for idx, example in enumerate(ds):
            native_messages, plain_text, _ = _extract_dapo_prompt_and_answer(example)
            if native_messages is not None and len(native_messages) > 1:
                key = tuple(m["content"].strip() for m in native_messages)
            else:
                key = plain_text.strip()
            if key not in seen:
                seen.add(key)
                keep_indices.append(idx)

    if len(keep_indices) < raw_n:
        print(
            f"[prepare_dataset] Deduplicated DAPO-Math-17k: {raw_n:,} -> {len(keep_indices):,} unique problems",
            flush=True,
        )
        return ds.select(keep_indices)
    return ds


def _dapo_cache_is_valid(
    train_path: Path,
    val_path: Path,
    *,
    max_train_rows: int = 50_000,
    max_val_rows: int = 10_000,
) -> bool:
    """Return True iff cached DAPO parquets are deduplicated and have valid native schema."""
    if not (train_path.exists() and val_path.exists()):
        return False
    try:
        import pyarrow.parquet as pq

        train_pf = pq.ParquetFile(str(train_path))
        val_pf = pq.ParquetFile(str(val_path))
        train_rows = train_pf.metadata.num_rows
        val_rows = val_pf.metadata.num_rows
        if not (0 < train_rows <= max_train_rows and 0 < val_rows <= max_val_rows):
            print(
                f"[prepare_dataset] Stale un-deduplicated cache detected "
                f"(train={train_rows:,}, val={val_rows:,}); regenerating {train_path.parent}...",
                flush=True,
            )
            return False

        sample = train_pf.read_row_group(0, columns=["prompt", "reward_model"]).slice(0, 1).to_pylist()[0]
        prompt = sample.get("prompt")
        rm = sample.get("reward_model")
        if not (isinstance(prompt, list) and prompt and isinstance(prompt[0], dict)):
            print(f"[prepare_dataset] Stale prompt schema in {train_path}; regenerating...", flush=True)
            return False
        first_content = str(prompt[-1].get("content", ""))
        if first_content.startswith("[{'content':") or first_content.startswith("[{'role':"):
            print(f"[prepare_dataset] Corrupted stringified prompt in {train_path}; regenerating...", flush=True)
            return False
        if not (isinstance(rm, dict) and str(rm.get("ground_truth", "")).strip()):
            print(f"[prepare_dataset] Empty ground_truth in {train_path}; regenerating...", flush=True)
            return False
        return True
    except Exception as exc:
        print(f"[prepare_dataset] Failed validating cache {train_path} ({exc}); regenerating...", flush=True)
        return False


def _prepare_dapo_math_17k_dataset(output_dir: Path) -> tuple[str, str]:
    """DAPO paper's curated competition-math set (~17K unique problems).

    HF: BytedTsinghua-SIA/DAPO-Math-17k ships 100x-duplicated (~1.79M rows)
    with only a train split. We deduplicate to unique problems first, then
    carve out a deterministic 5% held-out val split with zero leakage,
    preserving the dataset's native `Answer: $Answer` prompt format so veRL's
    `math_dapo.compute_score` (Minerva regex matcher) extracts predictions cleanly.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_dapo_math.parquet"
    val_path = output_dir / "test_dapo_math.parquet"
    if _dapo_cache_is_valid(train_path, val_path):
        return str(train_path), str(val_path)

    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    ds = _deduplicate_dapo_dataset(ds)
    fallback_instruction = (
        "Solve the following math problem step by step. The last line of your "
        "response should be of the form Answer: $Answer (without quotes) where "
        "$Answer is the answer to the problem."
    )

    def make_map_fn(split: str):
        def process_fn(example, idx):
            native_messages, plain_text, answer = _extract_dapo_prompt_and_answer(example)
            if not answer:
                raise ValueError(
                    f"Empty ground_truth extracted for DAPO-Math-17k row idx={idx}; keys={sorted(example.keys())}"
                )
            if native_messages is not None:
                messages = native_messages
            else:
                messages = [{"role": "user", "content": f"{fallback_instruction}\n\n{plain_text}"}]
            return {
                "data_source": "math_dapo",
                "prompt": messages,
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {"split": split, "index": idx},
            }
        return process_fn

    split = ds.train_test_split(test_size=0.05, seed=42)
    split["train"].map(make_map_fn("train"), with_indices=True, remove_columns=split["train"].column_names).to_parquet(str(train_path))
    split["test"].map(make_map_fn("test"), with_indices=True, remove_columns=split["test"].column_names).to_parquet(str(val_path))
    print(
        f"[prepare_dataset] Wrote deduplicated DAPO-Math-17k: train={len(split['train']):,}, val={len(split['test']):,}",
        flush=True,
    )
    return str(train_path), str(val_path)


_POSTERIOR_SYSTEM_PROMPT = """A conversation between User and Assistant. The user asks a question, and the Assistant solves it.
The Assistant must first write its reasoning process inside <think> </think> tags, then write the final answer inside <answer> </answer> tags.
For math problems, put the final answer inside \\boxed{} within the <answer> block.
The final format that must be followed is:
<think> reasoning process here </think>
<answer> \\boxed{final answer here} </answer>
"""


def _posterior_system_prompt() -> str:
    return _POSTERIOR_SYSTEM_PROMPT


def _prepare_posterior_math_dataset(output_dir: Path) -> tuple[str, str]:
    """DAPO-Math-17k with Posterior-GRPO think/answer prompting.

    This preset supports Posterior-GRPO smoke/math runs where outcome reward is
    exact-answer correctness and thinking reward is zero/heuristic/precomputed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_posterior_math.parquet"
    val_path = output_dir / "test_posterior_math.parquet"
    if _dapo_cache_is_valid(train_path, val_path):
        return str(train_path), str(val_path)

    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    ds = _deduplicate_dapo_dataset(ds)
    system_prompt = _posterior_system_prompt()

    def make_map_fn(split: str):
        def process_fn(example, idx):
            _, prompt_text, answer = _extract_dapo_prompt_and_answer(example)
            if not answer:
                raise ValueError(
                    f"Empty ground_truth extracted for posterior_math row idx={idx}; keys={sorted(example.keys())}"
                )
            return {
                "data_source": "posterior_math",
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_text},
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "reward_schema": "posterior_think_answer_math",
                    "question": prompt_text,
                },
            }
        return process_fn

    split = ds.train_test_split(test_size=0.05, seed=42)
    split["train"].map(make_map_fn("train"), with_indices=True, remove_columns=split["train"].column_names).to_parquet(str(train_path))
    split["test"].map(make_map_fn("test"), with_indices=True, remove_columns=split["test"].column_names).to_parquet(str(val_path))
    print(
        f"[prepare_dataset] Wrote deduplicated posterior_math: train={len(split['train']):,}, val={len(split['test']):,}",
        flush=True,
    )
    return str(train_path), str(val_path)


def _prepare_aime_dataset(output_dir: Path) -> tuple[str, str]:
    """AIME 2024 — 30 problems, eval-only really; we use it as both."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_aime.parquet"
    val_path = output_dir / "test_aime.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    instruction = "Put your final integer answer in \\boxed{}."

    def process_fn(example, idx):
        return {
            "data_source": "aime_2024",
            "prompt": [{"role": "user", "content": f"{example['Problem']} {instruction}"}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(example["Answer"])},
            "extra_info": {"split": "train", "index": idx},
        }

    mapped = ds.map(process_fn, with_indices=True)
    # Tiny dataset — full set in train, full set in val (eval-only typical use)
    mapped.to_parquet(str(train_path))
    mapped.to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _prepare_amc_dataset(output_dir: Path) -> tuple[str, str]:
    """AMC validation set (AI-MO/aimo-validation-amc)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_amc.parquet"
    val_path = output_dir / "test_amc.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    ds = load_dataset("AI-MO/aimo-validation-amc", split="train")
    instruction = "Put your final answer in \\boxed{}."

    def process_fn(example, idx):
        return {
            "data_source": "numina_amc_aime",
            "prompt": [{"role": "user", "content": f"{example['problem']} {instruction}"}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(example["answer"])},
            "extra_info": {"split": "train", "index": idx},
        }

    mapped = ds.map(process_fn, with_indices=True)
    split = mapped.train_test_split(test_size=0.2, seed=42)
    split["train"].to_parquet(str(train_path))
    split["test"].to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _prepare_gpqa_dataset(output_dir: Path) -> tuple[str, str]:
    """GPQA (graduate-level science MCQ). Uses gpqa_main subset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_gpqa.parquet"
    val_path = output_dir / "test_gpqa.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    ds = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
    instruction = (
        "Choose the correct option (A, B, C, or D). "
        "Put your final answer letter in \\boxed{}."
    )

    def process_fn(example, idx):
        # Build the MCQ prompt
        choices = [
            example["Correct Answer"],
            example["Incorrect Answer 1"],
            example["Incorrect Answer 2"],
            example["Incorrect Answer 3"],
        ]
        # Deterministic shuffle by idx so the correct answer isn't always A
        order = [(idx + i) % 4 for i in range(4)]
        seen = set()
        order = [o for o in order if not (o in seen or seen.add(o))]
        labels = ["A", "B", "C", "D"]
        rendered = "\n".join(f"{labels[i]}. {choices[order[i]]}" for i in range(4))
        correct_label = labels[order.index(0)]
        prompt = f"Question: {example['Question']}\n\nOptions:\n{rendered}\n\n{instruction}"
        return {
            "data_source": "Idavidrein/gpqa",
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "science_mcq",
            "reward_model": {"style": "rule", "ground_truth": correct_label},
            "extra_info": {"split": "train", "index": idx},
        }

    mapped = ds.map(process_fn, with_indices=True)
    split = mapped.train_test_split(test_size=0.1, seed=42)
    split["train"].to_parquet(str(train_path))
    split["test"].to_parquet(str(val_path))
    return str(train_path), str(val_path)


# ──────────────────────────────────────────────────────────────────
# Code datasets — ground_truth is JSON-encoded test cases. Requires a
# code-execution reward manager (verl ships `prime` style); otherwise the
# rule-based naive manager will score them all 0. The YAML overlays in
# configs/data/{humaneval,mbpp,...}.yaml set reward_manager appropriately
# and warn if the right manager is not installed.
# ──────────────────────────────────────────────────────────────────

def _prepare_humaneval_dataset(output_dir: Path) -> tuple[str, str]:
    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_humaneval.parquet"
    val_path = output_dir / "test_humaneval.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    ds = load_dataset("openai_humaneval", split="test")  # only `test` exists
    instruction = "Complete the function. Output only the function body."

    def process_fn(example, idx):
        gt = json.dumps({
            "test": example["test"],
            "entry_point": example["entry_point"],
            "canonical_solution": example["canonical_solution"],
        })
        return {
            "data_source": "openai_humaneval",
            "prompt": [{"role": "user", "content": f"{example['prompt']}\n\n{instruction}"}],
            "ability": "code",
            "reward_model": {"style": "code_test", "ground_truth": gt},
            "extra_info": {"split": "test", "index": idx, "task_id": example["task_id"]},
        }

    mapped = ds.map(process_fn, with_indices=True)
    split = mapped.train_test_split(test_size=0.2, seed=42)
    split["train"].to_parquet(str(train_path))
    split["test"].to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _prepare_mbpp_dataset(output_dir: Path) -> tuple[str, str]:
    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_mbpp.parquet"
    val_path = output_dir / "test_mbpp.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    train = load_dataset("mbpp", "sanitized", split="train")
    val = load_dataset("mbpp", "sanitized", split="test")
    instruction = "Write a Python function that satisfies the description."

    def process_fn(split_name):
        def fn(example, idx):
            gt = json.dumps({
                "test_list": example["test_list"],
                "code": example["code"],
            })
            return {
                "data_source": "mbpp",
                "prompt": [{"role": "user", "content": f"{example['prompt']}\n\n{instruction}"}],
                "ability": "code",
                "reward_model": {"style": "code_test", "ground_truth": gt},
                "extra_info": {"split": split_name, "index": idx, "task_id": example["task_id"]},
            }
        return fn

    train.map(process_fn("train"), with_indices=True).to_parquet(str(train_path))
    val.map(process_fn("test"), with_indices=True).to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _prepare_code_contests_dataset(output_dir: Path) -> tuple[str, str]:
    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_code_contests.parquet"
    val_path = output_dir / "test_code_contests.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    train = load_dataset("deepmind/code_contests", split="train", streaming=False)
    val = load_dataset("deepmind/code_contests", split="valid", streaming=False)
    instruction = "Write a complete Python solution that reads from stdin and writes to stdout."

    def process_fn(split_name):
        def fn(example, idx):
            gt = json.dumps({
                "public_tests": example.get("public_tests", {}),
                "private_tests": example.get("private_tests", {}),
                "generated_tests": example.get("generated_tests", {}),
            })
            return {
                "data_source": "codecontests",
                "prompt": [{"role": "user", "content": f"{example['description']}\n\n{instruction}"}],
                "ability": "code",
                "reward_model": {"style": "code_io", "ground_truth": gt},
                "extra_info": {"split": split_name, "index": idx, "name": example.get("name", "")},
            }
        return fn

    train.map(process_fn("train"), with_indices=True).to_parquet(str(train_path))
    val.map(process_fn("valid"), with_indices=True).to_parquet(str(val_path))
    return str(train_path), str(val_path)


def _prepare_livecodebench_dataset(output_dir: Path) -> tuple[str, str]:
    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_lcb.parquet"
    val_path = output_dir / "test_lcb.parquet"
    if train_path.exists() and val_path.exists():
        return str(train_path), str(val_path)

    ds = load_dataset(
        "livecodebench/code_generation_lite",
        version_tag="release_v1",
        split="test",
        trust_remote_code=True,
    )
    instruction = "Write a complete Python solution."

    def process_fn(example, idx):
        gt = json.dumps({
            "public_test_cases": example.get("public_test_cases", ""),
            "private_test_cases": example.get("private_test_cases", ""),
            "starter_code": example.get("starter_code", ""),
        })
        return {
            "data_source": "livecodebench/code_generation_lite",
            "prompt": [{"role": "user", "content": f"{example['question_content']}\n\n{instruction}"}],
            "ability": "code",
            "reward_model": {"style": "code_io", "ground_truth": gt},
            "extra_info": {"split": "test", "index": idx, "question_id": example.get("question_id", "")},
        }

    mapped = ds.map(process_fn, with_indices=True)
    split = mapped.train_test_split(test_size=0.2, seed=42)
    split["train"].to_parquet(str(train_path))
    split["test"].to_parquet(str(val_path))
    return str(train_path), str(val_path)


_PRESET_REGISTRY = {
    "gsm8k":           ("gsm8k",          _prepare_gsm8k_dataset),
    "amir_gsm8k":      ("amir_gsm8k",     _prepare_amir_gsm8k_dataset),
    "amir_math":       ("amir_math",      _prepare_amir_math_dataset),
    "amir_dapo_math_17k": ("amir_dapo_math_17k", _prepare_amir_dapo_math_17k_dataset),
    "amir_dapo":       ("amir_dapo_math_17k", _prepare_amir_dapo_math_17k_dataset),
    "math":            ("lighteval_math", _prepare_light_eval_maths_dataset),
    "math-hard":       ("lighteval_math", _prepare_light_eval_maths_dataset),
    "lighteval":       ("lighteval_math", _prepare_light_eval_maths_dataset),
    "dapo_math_17k":   ("dapo_math_17k",  _prepare_dapo_math_17k_dataset),
    "dapo":            ("dapo_math_17k",  _prepare_dapo_math_17k_dataset),
    "posterior_math":  ("posterior_math", _prepare_posterior_math_dataset),
    "posterior_dapo_math": ("posterior_math", _prepare_posterior_math_dataset),
    "aime":            ("aime",           _prepare_aime_dataset),
    "amc":             ("amc",            _prepare_amc_dataset),
    "gpqa":            ("gpqa",           _prepare_gpqa_dataset),
    "humaneval":       ("humaneval",      _prepare_humaneval_dataset),
    "mbpp":            ("mbpp",           _prepare_mbpp_dataset),
    "code_contests":   ("code_contests",  _prepare_code_contests_dataset),
    "livecodebench":   ("lcb",            _prepare_livecodebench_dataset),
    "lcb":             ("lcb",            _prepare_livecodebench_dataset),
}


def _prepare_dataset(
    train_files: str,
    val_files: str,
    dataset_preset: str,
    *,
    amir_calibration: bool = False,
) -> tuple[str, str]:
    if train_files and val_files:
        return train_files, val_files
    if train_files or val_files:
        raise ValueError("Provide both train_files and val_files, or provide neither and use dataset_preset.")

    preset = dataset_preset.strip().lower()
    if preset not in _PRESET_REGISTRY:
        raise ValueError(
            f"Unsupported dataset_preset='{dataset_preset}'. "
            f"Supported: {sorted(_PRESET_REGISTRY)}"
        )
    subdir, fn = _PRESET_REGISTRY[preset]
    if preset in {"amir_gsm8k", "amir_math", "amir_dapo_math_17k", "amir_dapo"}:
        return fn(DATA_ROOT / subdir, calibration=amir_calibration)
    return fn(DATA_ROOT / subdir)