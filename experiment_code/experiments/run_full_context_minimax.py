from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


QUESTION_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "temporal-reasoning",
    "knowledge-update",
    "multi-session",
)

MINIMAX_BASE_URL = "https://api.minimaxi.com/v1"
QA_MODEL = "MiniMax-M3"
JUDGE_MODEL = "MiniMax-M2.7-highspeed"


class FullContextError(Exception):
    stage = "unknown"

    def __init__(self, message: str, *, raw: Any | None = None) -> None:
        super().__init__(message)
        self.raw = raw


class ContextError(FullContextError):
    stage = "context"


class QAError(FullContextError):
    stage = "qa"


class JudgeError(FullContextError):
    stage = "judge"


class APIStageError(FullContextError):
    stage = "api"

    def __init__(self, message: str, *, call_stage: str, raw: Any | None = None) -> None:
        super().__init__(message, raw=raw)
        self.call_stage = call_stage


@dataclass(frozen=True)
class Tokenizer:
    name: str
    encode: Callable[[str], list[int]]
    decode: Callable[[list[int]], str]


@dataclass(frozen=True)
class ChatResult:
    content: str
    usage: dict[str, Any] | None
    raw_message: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Full-Context MiniMax baseline on LongMemEval-S."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/longmemeval_s_cleaned.json"),
        help="Path to longmemeval_s_cleaned.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/full_context_minimax"),
        help="Directory for JSONL details, exported JSON copies, and summary.json.",
    )
    parser.add_argument("--qa-model", default=QA_MODEL)
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--base-url", default=MINIMAX_BASE_URL)
    parser.add_argument(
        "--api-key-env",
        default="MINIMAX_API_KEY",
        help="Environment variable that stores the MiniMax API key.",
    )
    parser.add_argument("--model-max-length", type=int, default=1_000_000)
    parser.add_argument("--prompt-buffer-tokens", type=int, default=1000)
    parser.add_argument("--qa-max-completion-tokens", type=int)
    parser.add_argument("--judge-max-completion-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-base-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--service-tier", choices=["standard", "priority"])
    parser.add_argument(
        "--history-format",
        choices=["nl", "json"],
        default="nl",
        help="How to render sessions inside the history string.",
    )
    parser.add_argument(
        "--useronly",
        action="store_true",
        help="Keep only user turns. The documented baseline leaves this off.",
    )
    parser.add_argument(
        "--cot",
        action="store_true",
        help="Use the official chain-of-thought QA prompt variant.",
    )
    parser.add_argument("--tiktoken-encoding", default="o200k_base")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Run only the given question id. Can be passed multiple times.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip question ids already present in predictions.jsonl or errors.jsonl.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build contexts and prompts without calling MiniMax.",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=2000,
        help="Characters kept from prompt heads/tails in dry-run preview.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_env()

    records = select_records(load_records(args.data_path), args)
    tokenizer = make_tokenizer(args.tiktoken_encoding)
    gen_length = args.qa_max_completion_tokens or (800 if args.cot else 500)
    max_retrieval_length = args.model_max_length - gen_length - args.prompt_buffer_tokens
    if max_retrieval_length <= 0:
        raise SystemExit("model max length is too small for the configured generation length.")

    if args.dry_run:
        write_dry_run_preview(args, records, tokenizer, gen_length, max_retrieval_length)
        return

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key: set {args.api_key_env} or add it to .env.")

    client = MiniMaxChatClient(
        api_key=api_key,
        base_url=args.base_url,
        timeout=args.timeout_seconds,
        max_retries=args.max_retries,
        retry_base_seconds=args.retry_base_seconds,
        service_tier=args.service_tier,
    )
    run_baseline(args, records, tokenizer, gen_length, max_retrieval_length, client)


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list of records in {path}.")
    return [dict(item) for item in payload if isinstance(item, dict)]


def select_records(records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.question_id:
        wanted = set(args.question_id)
        records = [record for record in records if str(record.get("question_id")) in wanted]
    if args.start:
        records = records[args.start :]
    if args.limit is not None:
        records = records[: args.limit]
    return records


def make_tokenizer(encoding_name: str) -> Tokenizer:
    try:
        import tiktoken
    except ImportError as exc:
        raise SystemExit("Missing dependency: install tiktoken first.") from exc

    try:
        encoding = tiktoken.get_encoding(encoding_name)
    except Exception as exc:
        raise SystemExit(f"Could not load tiktoken encoding {encoding_name!r}: {exc}") from exc

    return Tokenizer(
        name=f"tiktoken:{encoding_name}",
        encode=lambda text: encoding.encode(text, disallowed_special=()),
        decode=encoding.decode,
    )


class MiniMaxChatClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout: float,
        max_retries: int,
        retry_base_seconds: float,
        service_tier: str | None,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self._max_retries = max(1, max_retries)
        self._retry_base_seconds = max(0.0, retry_base_seconds)
        self._service_tier = service_tier

    def chat(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
        max_completion_tokens: int,
        extra_body: dict[str, Any],
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "extra_body": extra_body,
        }
        if self._service_tier:
            kwargs["service_tier"] = self._service_tier

        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                completion = self._client.chat.completions.create(**kwargs)
                message = completion.choices[0].message
                return ChatResult(
                    content=(message.content or "").strip(),
                    usage=model_dump(getattr(completion, "usage", None)),
                    raw_message=model_dump(message),
                )
            except TypeError as exc:
                if "max_completion_tokens" not in str(exc):
                    raise
                fallback_kwargs = dict(kwargs)
                fallback_kwargs["max_tokens"] = fallback_kwargs.pop("max_completion_tokens")
                completion = self._client.chat.completions.create(**fallback_kwargs)
                message = completion.choices[0].message
                return ChatResult(
                    content=(message.content or "").strip(),
                    usage=model_dump(getattr(completion, "usage", None)),
                    raw_message=model_dump(message),
                )
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self._max_retries:
                    break
                time.sleep(self._retry_base_seconds * (2**attempt))

        assert last_exc is not None
        raise last_exc


def model_dump(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {"repr": repr(value)}


def build_history_string(
    entry: dict[str, Any],
    *,
    history_format: str,
    useronly: bool,
    tokenizer: Tokenizer,
    max_retrieval_length: int,
) -> tuple[str, dict[str, Any]]:
    dates = entry.get("haystack_dates")
    sessions = entry.get("haystack_sessions")
    if not isinstance(dates, list) or not isinstance(sessions, list):
        raise ContextError("haystack_dates and haystack_sessions must be lists.")
    if len(dates) != len(sessions):
        raise ContextError(
            f"haystack date/session length mismatch: {len(dates)} vs {len(sessions)}"
        )

    blocks: list[str] = []
    for index, (chunk_date, session) in enumerate(sorted(zip(dates, sessions), key=lambda pair: str(pair[0]))):
        if not isinstance(session, list):
            raise ContextError(f"session {index} is not a list.")
        sess_string = render_session(session, history_format=history_format, useronly=useronly)
        blocks.append(
            f"### Session {index + 1}:\n"
            f"Session Date: {chunk_date}\n"
            f"Session Content:\n"
            f"{sess_string}"
        )

    history_string = "\n\n".join(blocks)
    tokens = tokenizer.encode(history_string)
    original_token_count = len(tokens)
    truncated = original_token_count > max_retrieval_length
    if truncated:
        history_string = tokenizer.decode(tokens[:max_retrieval_length])

    return history_string, {
        "history_tokenizer": tokenizer.name,
        "history_token_count_tiktoken": original_token_count,
        "history_token_count_after_truncation_tiktoken": min(original_token_count, max_retrieval_length),
        "truncated": truncated,
        "session_count": len(sessions),
    }


def render_session(
    session: list[Any],
    *,
    history_format: str,
    useronly: bool,
) -> str:
    cleaned_turns: list[dict[str, Any]] = []
    for turn in session:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", ""))
        if useronly and role != "user":
            continue
        cleaned_turns.append({key: value for key, value in turn.items() if key != "has_answer"})

    if history_format == "json":
        return "\n" + json.dumps(cleaned_turns, ensure_ascii=False)

    parts: list[str] = []
    for turn in cleaned_turns:
        role = str(turn.get("role", ""))
        content = "" if turn.get("content") is None else str(turn.get("content")).strip()
        parts.append(f"\n\n{role}: {content}")
    return "".join(parts)


def build_qa_prompt(
    *,
    history_string: str,
    question_date: str,
    question: str,
    cot: bool,
) -> str:
    if cot:
        return (
            "I will give you several history chats between you and a user. Please answer the question "
            "based on the relevant chat history. Answer the question step by step: first extract all "
            "the relevant information, and then reason over the information to get the answer."
            f"\n\n\nHistory Chats:\n\n{history_string}\n\n"
            f"Current Date: {question_date}\n"
            f"Question: {question}\n"
            "Answer (step by step):"
        )

    return (
        "I will give you several history chats between you and a user. Please answer the question "
        "based on the relevant chat history."
        f"\n\n\nHistory Chats:\n\n{history_string}\n\n"
        f"Current Date: {question_date}\n"
        f"Question: {question}\n"
        "Answer:"
    )


def get_anscheck_prompt(
    task: str,
    question: str,
    answer: str,
    response: str,
    abstention: bool = False,
) -> str:
    if abstention:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given "
            "but the asked information is not.\n\n"
            "Question: {}\n\n"
            "Explanation: {}\n\n"
            "Model Response: {}\n\n"
            "Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if task in {"single-session-user", "single-session-assistant", "multi-session"}:
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. If the response only contains a subset "
            "of the information required by the answer, answer no.\n\n"
            "Question: {}\n\n"
            "Correct Answer: {}\n\n"
            "Model Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if task == "temporal-reasoning":
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. If the response only contains a subset "
            "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
            "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
            "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), "
            "the model's response is still correct.\n\n"
            "Question: {}\n\n"
            "Correct Answer: {}\n\n"
            "Model Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if task == "knowledge-update":
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response contains some previous information along with an updated answer, "
            "the response should be considered as correct as long as the updated answer is the required answer.\n\n"
            "Question: {}\n\n"
            "Correct Answer: {}\n\n"
            "Model Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if task == "single-session-preference":
        template = (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
            "The model does not need to reflect all the points in the rubric. The response is correct as long "
            "as it recalls and utilizes the user's personal information correctly.\n\n"
            "Question: {}\n\n"
            "Rubric: {}\n\n"
            "Model Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    raise JudgeError(f"Unsupported question_type: {task!r}")


def parse_judge_label(content: str) -> bool:
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip().lower()
    if not text:
        raise JudgeError(f"judge output is empty after removing thinking: {content!r}")
    has_yes = "yes" in text
    has_no = "no" in text
    if not has_yes and not has_no:
        raise JudgeError(f"judge output has no yes/no decision: {content!r}")
    return has_yes


def build_token_usage(
    *,
    context_stats: dict[str, Any],
    qa_usage: dict[str, Any] | None,
    judge_usage: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "history_tokenizer": context_stats["history_tokenizer"],
        "history_token_count_tiktoken": context_stats["history_token_count_tiktoken"],
        "history_token_count_after_truncation_tiktoken": context_stats[
            "history_token_count_after_truncation_tiktoken"
        ],
        "history_truncated": context_stats["truncated"],
        "qa_prompt_tokens": nested_value(qa_usage, "prompt_tokens"),
        "qa_completion_tokens": nested_value(qa_usage, "completion_tokens"),
        "qa_total_tokens": nested_value(qa_usage, "total_tokens"),
        "judge_prompt_tokens": nested_value(judge_usage, "prompt_tokens"),
        "judge_completion_tokens": nested_value(judge_usage, "completion_tokens"),
        "judge_reasoning_tokens": nested_value(
            judge_usage,
            "completion_tokens_details",
            "reasoning_tokens",
        ),
    }


def nested_value(payload: dict[str, Any] | None, *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def answer_question(
    *,
    client: MiniMaxChatClient,
    model: str,
    prompt: str,
    temperature: float,
    max_completion_tokens: int,
) -> ChatResult:
    try:
        result = client.chat(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as exc:
        raise APIStageError(f"QA API call failed: {type(exc).__name__}: {exc}", call_stage="qa") from exc

    if not result.content:
        raise QAError("QA returned empty content.", raw=result.raw_message)
    if "<think>" in result.content.lower() or "</think>" in result.content.lower():
        raise QAError("QA content contains <think>; thinking=disabled may not have worked.", raw=result.raw_message)
    return result


def judge_answer(
    *,
    client: MiniMaxChatClient,
    model: str,
    prompt: str,
    temperature: float,
    max_completion_tokens: int,
) -> tuple[ChatResult, bool]:
    try:
        result = client.chat(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            extra_body={"reasoning_split": True},
        )
    except Exception as exc:
        raise APIStageError(f"Judge API call failed: {type(exc).__name__}: {exc}", call_stage="judge") from exc
    return result, parse_judge_label(result.content)


def run_baseline(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    tokenizer: Tokenizer,
    gen_length: int,
    max_retrieval_length: int,
    client: MiniMaxChatClient,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.jsonl"
    errors_path = args.output_dir / "errors.jsonl"

    existing_predictions: list[dict[str, Any]] = []
    existing_errors: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if args.resume:
        existing_predictions = read_jsonl(predictions_path)
        existing_errors = read_jsonl(errors_path)
        completed_ids = {
            str(row.get("question_id"))
            for row in existing_predictions + existing_errors
            if row.get("question_id") is not None
        }
    else:
        predictions_path.unlink(missing_ok=True)
        errors_path.unlink(missing_ok=True)
        predictions_path.with_suffix(".json").unlink(missing_ok=True)
        errors_path.with_suffix(".json").unlink(missing_ok=True)

    predictions = list(existing_predictions)
    errors = list(existing_errors)
    selected_ids = [str(record.get("question_id", "")) for record in records]

    with predictions_path.open("a", encoding="utf-8") as pred_file, errors_path.open(
        "a", encoding="utf-8"
    ) as err_file:
        for index, entry in enumerate(records, start=1):
            question_id = str(entry.get("question_id", ""))
            if args.resume and question_id in completed_ids:
                print(f"[{index}/{len(records)}] skip {question_id} (resume)")
                continue

            print(f"[{index}/{len(records)}] {question_id}")
            try:
                prediction = run_one_entry(
                    args=args,
                    entry=entry,
                    tokenizer=tokenizer,
                    gen_length=gen_length,
                    max_retrieval_length=max_retrieval_length,
                    client=client,
                )
            except FullContextError as exc:
                error = error_record(entry, exc)
                append_jsonl(err_file, error)
                errors.append(error)
                print(f"ERROR {question_id} [{error['stage']}]: {error['reason']}", file=sys.stderr)
            else:
                append_jsonl(pred_file, prediction)
                predictions.append(prediction)
                print(
                    f"  label={int(prediction['label'])} "
                    f"tokens={prediction['token_usage']['history_token_count_after_truncation_tiktoken']} "
                    f"truncated={prediction['truncated']}"
                )

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    summary = build_summary(
        args=args,
        predictions=[row for row in predictions if str(row.get("question_id")) in set(selected_ids)],
        errors=[row for row in errors if str(row.get("question_id")) in set(selected_ids)],
        selected_count=len(records),
        tokenizer=tokenizer,
        gen_length=gen_length,
        max_retrieval_length=max_retrieval_length,
    )
    export_jsonl_to_json(predictions_path)
    export_jsonl_to_json(errors_path)
    write_json(args.output_dir / "summary.json", summary)
    print_summary(summary, args.output_dir)


def run_one_entry(
    *,
    args: argparse.Namespace,
    entry: dict[str, Any],
    tokenizer: Tokenizer,
    gen_length: int,
    max_retrieval_length: int,
    client: MiniMaxChatClient,
) -> dict[str, Any]:
    question_id = str(entry.get("question_id", ""))
    question_type = str(entry.get("question_type", ""))
    question = str(entry.get("question", ""))
    answer = str(entry.get("answer", ""))
    question_date = str(entry.get("question_date", ""))

    history_string, context_stats = build_history_string(
        entry,
        history_format=args.history_format,
        useronly=args.useronly,
        tokenizer=tokenizer,
        max_retrieval_length=max_retrieval_length,
    )
    qa_prompt = build_qa_prompt(
        history_string=history_string,
        question_date=question_date,
        question=question,
        cot=args.cot,
    )
    qa_result = answer_question(
        client=client,
        model=args.qa_model,
        prompt=qa_prompt,
        temperature=args.temperature,
        max_completion_tokens=gen_length,
    )
    is_abstention = "_abs" in question_id
    judge_prompt = get_anscheck_prompt(
        question_type,
        question,
        answer,
        qa_result.content,
        abstention=is_abstention,
    )
    judge_result, label = judge_answer(
        client=client,
        model=args.judge_model,
        prompt=judge_prompt,
        temperature=args.temperature,
        max_completion_tokens=args.judge_max_completion_tokens,
    )
    token_usage = build_token_usage(
        context_stats=context_stats,
        qa_usage=qa_result.usage,
        judge_usage=judge_result.usage,
    )

    return {
        "question_id": question_id,
        "question_type": question_type,
        "is_abstention": is_abstention,
        "token_usage": token_usage,
        "session_count": context_stats["session_count"],
        "truncated": context_stats["truncated"],
        "question": question,
        "gold_answer": answer,
        "hypothesis": qa_result.content,
        "judge_raw": judge_result.content,
        "label": label,
        "qa_usage": qa_result.usage,
        "judge_usage": judge_result.usage,
    }


def error_record(entry: dict[str, Any], exc: FullContextError) -> dict[str, Any]:
    record = {
        "question_id": str(entry.get("question_id", "")),
        "question_type": str(entry.get("question_type", "")),
        "stage": exc.stage,
        "reason": str(exc),
        "raw": exc.raw,
    }
    if isinstance(exc, APIStageError):
        record["call_stage"] = exc.call_stage
    return record


def build_summary(
    *,
    args: argparse.Namespace,
    predictions: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    selected_count: int,
    tokenizer: Tokenizer,
    gen_length: int,
    max_retrieval_length: int,
) -> dict[str, Any]:
    by_type: dict[str, list[int]] = defaultdict(list)
    for row in predictions:
        question_type = str(row.get("question_type", ""))
        by_type[question_type].append(1 if row.get("label") else 0)

    per_type: dict[str, dict[str, Any]] = {}
    for question_type in QUESTION_TYPES:
        values = by_type.get(question_type, [])
        per_type[question_type] = accuracy_record(values)

    extra_types = sorted(set(by_type) - set(QUESTION_TYPES))
    for question_type in extra_types:
        per_type[question_type] = accuracy_record(by_type[question_type])

    all_values = [1 if row.get("label") else 0 for row in predictions]
    n_abstention = sum(1 for row in predictions if row.get("is_abstention")) + sum(
        1 for row in errors if "_abs" in str(row.get("question_id", ""))
    )

    return {
        "per_type": per_type,
        "overall": mean_or_none(all_values),
        "n_total": selected_count,
        "n_evaluated": len(predictions),
        "n_abstention": n_abstention,
        "n_error": len(errors),
        "errors": errors,
        "model_qa": args.qa_model,
        "model_judge": args.judge_model,
        "config": {
            "data_path": str(args.data_path),
            "output_dir": str(args.output_dir),
            "base_url": args.base_url,
            "temperature": args.temperature,
            "history_format": args.history_format,
            "useronly": args.useronly,
            "cot": args.cot,
            "tokenizer": tokenizer.name,
            "model_max_length": args.model_max_length,
            "qa_max_completion_tokens": gen_length,
            "judge_max_completion_tokens": args.judge_max_completion_tokens,
            "prompt_buffer_tokens": args.prompt_buffer_tokens,
            "max_retrieval_length": max_retrieval_length,
            "qa_extra_body": {"thinking": {"type": "disabled"}},
            "judge_extra_body": {"reasoning_split": True},
            "service_tier": args.service_tier,
        },
    }


def accuracy_record(values: list[int]) -> dict[str, Any]:
    return {
        "accuracy": mean_or_none(values),
        "correct": sum(values),
        "count": len(values),
    }


def mean_or_none(values: list[int]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def write_dry_run_preview(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    tokenizer: Tokenizer,
    gen_length: int,
    max_retrieval_length: int,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previews: list[dict[str, Any]] = []
    for entry in records:
        history_string, context_stats = build_history_string(
            entry,
            history_format=args.history_format,
            useronly=args.useronly,
            tokenizer=tokenizer,
            max_retrieval_length=max_retrieval_length,
        )
        question_id = str(entry.get("question_id", ""))
        question_type = str(entry.get("question_type", ""))
        question = str(entry.get("question", ""))
        answer = str(entry.get("answer", ""))
        qa_prompt = build_qa_prompt(
            history_string=history_string,
            question_date=str(entry.get("question_date", "")),
            question=question,
            cot=args.cot,
        )
        non_abs_judge = get_anscheck_prompt(
            question_type,
            question,
            answer,
            "<MODEL_RESPONSE>",
            abstention="_abs" in question_id,
        )
        previews.append(
            {
                "question_id": question_id,
                "question_type": question_type,
                "is_abstention": "_abs" in question_id,
                **context_stats,
                "qa_prompt_head": qa_prompt[: args.preview_chars],
                "qa_prompt_tail": qa_prompt[-args.preview_chars :],
                "judge_prompt": non_abs_judge,
            }
        )

    payload = {
        "dry_run": True,
        "n_total": len(records),
        "model_qa": args.qa_model,
        "model_judge": args.judge_model,
        "config": {
            "data_path": str(args.data_path),
            "history_format": args.history_format,
            "useronly": args.useronly,
            "cot": args.cot,
            "tokenizer": tokenizer.name,
            "qa_max_completion_tokens": gen_length,
            "judge_max_completion_tokens": args.judge_max_completion_tokens,
            "max_retrieval_length": max_retrieval_length,
        },
        "previews": previews,
    }
    out_path = args.output_dir / "dry_run_preview.json"
    write_json(out_path, payload)
    print(f"Dry run OK: wrote {out_path}")
    for preview in previews:
        print(
            f"  {preview['question_id']}: "
            f"tokens={preview['history_token_count_after_truncation_tiktoken']} "
            f"truncated={preview['truncated']}"
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def export_jsonl_to_json(path: Path) -> Path:
    json_path = path.with_suffix(".json")
    write_json(json_path, read_jsonl(path))
    return json_path


def append_jsonl(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_summary(summary: dict[str, Any], output_dir: Path) -> None:
    print("")
    print("Per type:")
    for question_type, item in summary["per_type"].items():
        accuracy = item["accuracy"]
        rendered = "NA" if accuracy is None else f"{accuracy:.4f}"
        print(f"  {question_type}: {rendered} ({item['correct']}/{item['count']})")
    overall = summary["overall"]
    print(f"Overall: {'NA' if overall is None else f'{overall:.4f}'}")
    print(
        f"Evaluated: {summary['n_evaluated']} | "
        f"Errors: {summary['n_error']} | "
        f"Total selected: {summary['n_total']}"
    )
    print(f"Wrote {output_dir / 'predictions.jsonl'}")
    print(f"Wrote {output_dir / 'predictions.json'}")
    print(f"Wrote {output_dir / 'errors.jsonl'}")
    print(f"Wrote {output_dir / 'errors.json'}")
    print(f"Wrote {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
