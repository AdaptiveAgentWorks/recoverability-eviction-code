"""WellPacked 实验共享基础模块。

提供：密钥加载（.env 或 data/sdk_api.md）、provider 感知的 OpenAI client 与 thinking 处理、
官方 LongMemEval judge/QA 模板、full-context 构建、数据加载、分组评估。

密钥从不硬编码：优先读 .env（MINIMAX_API_KEY / ARK_API_KEY），回退解析 gitignored data/sdk_api.md。
国内 API 一律 httpx trust_env=False 直连，绕开本地 SOCKS 代理。
"""
from __future__ import annotations
import json, os, re, math, time
from pathlib import Path
from typing import Any, Callable

import httpx
import tiktoken
from openai import OpenAI

REPO = Path(__file__).resolve().parent.parent

# ---- 端点 ----
MINIMAX_BASE = "https://api.minimaxi.com/v1"
ARK_BASE = "https://ark.cn-beijing.volces.com/api/coding/v3"  # 火山方舟：glm-5.2 + deepseek-v4-*
JUDGE_MODEL = "MiniMax-M2.7-highspeed"

# ---- 上下文预算（对齐官方 full-context）----
MODEL_MAX_LENGTH = 1_000_000
GEN_LEN = 500
MAX_RETRIEVAL = MODEL_MAX_LENGTH - GEN_LEN - 1000  # 998500
_ENC = tiktoken.get_encoding("o200k_base")


def n_tokens(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


class QAError(Exception):
    pass


class JudgeError(Exception):
    pass


# ================= 密钥与 client =================
_KEYS: dict[str, str] | None = None


def load_keys() -> dict[str, str]:
    """返回 {'minimax':..., 'ark':...}。优先 .env，回退解析 data/sdk_api.md。"""
    global _KEYS
    if _KEYS is not None:
        return _KEYS
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except Exception:
        pass
    mm = os.environ.get("MINIMAX_API_KEY", "")
    mm2 = os.environ.get("MINIMAX_API_KEY_2", "")
    ark = os.environ.get("ARK_API_KEY", "")
    keys: dict[str, str] = {}
    if mm and not mm.startswith("your-"):
        keys["minimax"] = mm
    if mm2 and not mm2.startswith("your-"):
        keys["minimax_2"] = mm2
    if ark and not ark.startswith("your-"):
        keys["ark"] = ark
    if "minimax" not in keys or "ark" not in keys:
        sdk = REPO / "data" / "sdk_api.md"
        if sdk.exists():
            current = None
            for line in sdk.read_text().splitlines():
                low = line.lower()
                if "minimaxi.com" in low:
                    current = "minimax"
                elif "ark.cn-beijing" in low or "volces" in low:
                    current = "ark"
                m = re.search(r"api_key\s+(\S+)", line)
                if m and current:
                    if current == "minimax" and "minimax" in keys and keys["minimax"] != m.group(1):
                        keys.setdefault("minimax_2", m.group(1))   # 同账户体系第二把 key(用量耗尽切换)
                    else:
                        keys.setdefault(current, m.group(1))
    if "minimax" not in keys or "ark" not in keys:
        raise RuntimeError("缺少密钥：请在 .env 设 MINIMAX_API_KEY/ARK_API_KEY，或确保 data/sdk_api.md 可读。")
    _KEYS = keys
    return keys


def endpoint_for(model: str) -> tuple[str, str]:
    """(base_url, provider_key_name)。MiniMax → minimaxi；deepseek*/glm* → 火山方舟。"""
    if model.lower().startswith("minimax"):
        return MINIMAX_BASE, "minimax"
    if model.lower().startswith(("deepseek", "glm")):
        return ARK_BASE, "ark"
    raise ValueError(f"未知模型的端点：{model!r}")


_CLIENTS: dict[str, OpenAI] = {}
_MM_ACTIVE_KEY = "minimax"   # 当前 MiniMax 活动 key; 429 用量耗尽时切到 minimax_2


def client_for(model: str) -> OpenAI:
    base, keyname = endpoint_for(model)
    if keyname == "minimax":
        keyname = _MM_ACTIVE_KEY
    cache_key = f"{base}:{keyname}"
    if cache_key not in _CLIENTS:
        _CLIENTS[cache_key] = OpenAI(
            base_url=base,
            api_key=load_keys()[keyname],
            timeout=300,
            http_client=httpx.Client(trust_env=False, timeout=300),
        )
    return _CLIENTS[cache_key]


def switch_minimax_key() -> bool:
    """把 MiniMax 活动 key 在 minimax/minimax_2 间切换(需两把 key 都在)。返回是否切换成功。"""
    global _MM_ACTIVE_KEY
    other = "minimax_2" if _MM_ACTIVE_KEY == "minimax" else "minimax"
    if other not in load_keys():
        return False
    _MM_ACTIVE_KEY = other
    return True


def _qa_extra_body(model: str) -> dict | None:
    """QA 的 thinking 处理（已实测）。"""
    if model == "MiniMax-M3":
        return {"thinking": {"type": "disabled"}}          # 关思考，content 直接是答案
    if model.lower().startswith("minimax"):
        return {"reasoning_split": True}                    # M2.x 思考不可关，分离到 reasoning_content
    return None                                             # deepseek/glm：content 干净


def _judge_extra_body(model: str) -> dict | None:
    if model.lower().startswith("minimax"):
        return {"reasoning_split": True}
    return None


def _call(model: str, prompt: str, max_completion_tokens: int, extra_body: dict | None,
          max_retries: int = 4) -> str:
    """带退避重试；返回 content。异常向上抛（由调用方记录，配合 resume）。"""
    client = client_for(model)
    last: Exception | None = None
    for attempt in range(max_retries):
        try:
            kw: dict[str, Any] = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=max_completion_tokens,
            )
            if extra_body:
                kw["extra_body"] = extra_body
            r = client.chat.completions.create(**kw)
            return (r.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            last = exc
            # MiniMax 用量/速率 429: 若有第二把 key, 当场切换重试(双 key 故障切换)
            if model.lower().startswith("minimax") and ("429" in str(exc) or "rate_limit" in str(exc).lower()):
                if switch_minimax_key():
                    client = client_for(model)
                    continue
            time.sleep(3 * (attempt + 1))
    raise last  # type: ignore[misc]


def answer(model: str, prompt: str, max_completion_tokens: int = 4096) -> str:
    """QA 调用。content 应干净；M3 若出现 <think> = thinking 未生效，报异常（不剥）。"""
    mt = GEN_LEN if model == "MiniMax-M3" else max_completion_tokens
    content = _call(model, prompt, mt, _qa_extra_body(model))
    if not content:
        raise QAError(f"empty QA content ({model})")
    if model == "MiniMax-M3" and "<think>" in content.lower():
        raise QAError("M3 thinking not disabled (<think> in content)")
    # 其余推理模型 content 已干净；防御性剥一次残留 <think>
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip()


def parse_judge_label(content: str) -> bool:
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip().lower()
    if not text:
        raise JudgeError(f"judge empty after think-strip: {content!r}")
    if "yes" not in text and "no" not in text:
        raise JudgeError(f"judge has no yes/no: {content!r}")
    return "yes" in text


def judge(task: str, question: str, gold: str, response: str, abstention: bool,
          judge_model: str = JUDGE_MODEL) -> bool:
    prompt = get_anscheck_prompt(task, question, str(gold), response, abstention)
    content = _call(judge_model, prompt, 2048, _judge_extra_body(judge_model))
    return parse_judge_label(content)


# ================= 官方 LongMemEval 模板（逐字，勿改）=================
def get_anscheck_prompt(task: str, question: str, answer_str: str, response: str,
                        abstention: bool = False) -> str:
    if abstention:
        return ("I will give you an unanswerable question, an explanation, and a response from a model. "
                "Please answer yes if the model correctly identifies the question as unanswerable. "
                "The model could say that the information is incomplete, or some other information is given "
                "but the asked information is not.\n\n"
                f"Question: {question}\n\nExplanation: {answer_str}\n\nModel Response: {response}\n\n"
                "Does the model correctly identify the question as unanswerable? Answer yes or no only.")
    if task in {"single-session-user", "single-session-assistant", "multi-session"}:
        return ("I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                f"of the information required by the answer, answer no.\n\nQuestion: {question}\n\n"
                f"Correct Answer: {answer_str}\n\nModel Response: {response}\n\nIs the model response correct? Answer yes or no only.")
    if task == "temporal-reasoning":
        return ("I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
                "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
                "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), "
                f"the model's response is still correct.\n\nQuestion: {question}\n\nCorrect Answer: {answer_str}\n\n"
                f"Model Response: {response}\n\nIs the model response correct? Answer yes or no only.")
    if task == "knowledge-update":
        return ("I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, "
                "the response should be considered as correct as long as the updated answer is the required answer.\n\n"
                f"Question: {question}\n\nCorrect Answer: {answer_str}\n\nModel Response: {response}\n\n"
                "Is the model response correct? Answer yes or no only.")
    if task == "single-session-preference":
        return ("I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
                "The model does not need to reflect all the points in the rubric. The response is correct as long "
                f"as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {question}\n\n"
                f"Rubric: {answer_str}\n\nModel Response: {response}\n\nIs the model response correct? Answer yes or no only.")
    raise JudgeError(f"Unsupported question_type: {task!r}")


def build_qa_prompt(history_string: str, question_date: str, question: str) -> str:
    return ("I will give you several history chats between you and a user. Please answer the question "
            "based on the relevant chat history."
            f"\n\n\nHistory Chats:\n\n{history_string}\n\n"
            f"Current Date: {question_date}\nQuestion: {question}\nAnswer:")


# ================= 上下文构建 =================
def render_session(session: list[dict], useronly: bool = False) -> str:
    parts = []
    for turn in session:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", ""))
        if useronly and role != "user":
            continue
        content = "" if turn.get("content") is None else str(turn.get("content")).strip()
        parts.append(f"\n\n{role}: {content}")
    return "".join(parts)


def build_history_string(rec: dict) -> tuple[str, int, bool]:
    """full-context：按 session_date 升序拼接，官方 '### Session i:' 格式，o200k_base 截断。"""
    dates, sessions = rec["haystack_dates"], rec["haystack_sessions"]
    blocks = []
    for i, (d, s) in enumerate(sorted(zip(dates, sessions), key=lambda p: str(p[0]))):
        blocks.append(f"### Session {i + 1}:\nSession Date: {d}\nSession Content:\n{render_session(s)}")
    hs = "\n\n".join(blocks)
    toks = _ENC.encode(hs, disallowed_special=())
    truncated = len(toks) > MAX_RETRIEVAL
    if truncated:
        hs = _ENC.decode(toks[:MAX_RETRIEVAL])
    return hs, len(toks), truncated


# ================= 数据加载 =================
DATA_PATH = REPO / "data" / "longmemeval_s_cleaned.json"
SPLIT_DIR = REPO / "results" / "high_low_split" / "final" / "clean25_operand6_merged"


def load_longmemeval() -> dict[str, dict]:
    big = json.loads(DATA_PATH.read_text())
    return {r["question_id"]: r for r in big}


def load_split_labels() -> dict[str, str]:
    import csv
    out = {}
    with open(SPLIT_DIR / "question_frequency_table.csv") as f:
        for row in csv.DictReader(f):
            out[row["question_id"]] = row["split_label"]
    return out


def load_split_evidence() -> dict[str, dict]:
    """qid -> {essential:[{memory_text,event_time,mention_times}], mention_session_ids:set, label}。
    供 oracle（essential）与 distractor（排除 verified-mention sessions）policy 使用。"""
    out = {}
    with open(SPLIT_DIR / "predictions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            ems, sess = [], set()
            for em in r.get("essential_evidence_memories") or []:
                ti = em.get("time_info") or {}
                ems.append({
                    "memory_text": em.get("memory_text", ""),
                    "event_time": ti.get("event_time", "unknown"),
                    "mention_times": ti.get("mention_times") or [],
                })
                for vm in em.get("verified_mentions") or []:
                    if vm.get("session_id"):
                        sess.add(vm["session_id"])
            out[r["question_id"]] = {"essential": ems, "mention_session_ids": sess,
                                     "label": r.get("split_label")}
    return out


def make_record(qid: str, idx: dict[str, dict]) -> dict:
    r = idx[qid]
    return {
        "qid": qid,
        "question": r["question"],
        "answer": r.get("answer", ""),
        "question_date": r.get("question_date", ""),
        "question_type": r["question_type"],
        "is_abstention": qid.endswith("_abs"),
        "answer_session_ids": r.get("answer_session_ids") or [],
        "haystack_session_ids": r.get("haystack_session_ids") or [],
        "haystack_dates": r.get("haystack_dates"),
        "haystack_sessions": r.get("haystack_sessions"),
    }


# ================= 评估 =================
def wilson(c: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = c / n
    z = 1.96
    d = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(ctr - hw, 3), round(ctr + hw, 3))


def grouped_accuracy(rows: list[dict], split: dict[str, str]) -> dict[str, dict]:
    from collections import defaultdict
    g: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if "error" in r:
            continue
        lab = int(bool(r["label"]))
        ab = r["is_abstention"]
        sl = split.get(r["question_id"])
        g["overall"][1] += 1; g["overall"][0] += lab
        if not ab:
            g["answerable"][1] += 1; g["answerable"][0] += lab
        if sl in ("high", "mixed", "low"):
            g[sl][1] += 1; g[sl][0] += lab
        if ab:
            g["abstention"][1] += 1; g["abstention"][0] += lab
        g["qt::" + r["question_type"]][1] += 1
        g["qt::" + r["question_type"]][0] += lab
    return {k: {"c": v[0], "n": v[1], "acc": (v[0] / v[1] if v[1] else None), "ci95": wilson(v[0], v[1])}
            for k, v in g.items()}
