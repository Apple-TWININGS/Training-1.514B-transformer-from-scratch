# -*- coding: utf-8 -*-
"""Pure-Python scoring helpers for the V11 MBPP (sanitized) + BFCL v3 simple run.

Kept torch-free so the exact same code can be unit-tested on the local box and
imported by the GPU runner on 051.

BFCL part is a Python-only port of the official BFCL v3 AST checker
(`bfcl_eval/eval_checker/ast_eval/ast_checker.py` simple branch, fetched
2026-12-21 from gorilla main; helpers copied verbatim apart from dropping the
Java/JS branches).  License: Apache-2.0 (ShishirPatil/gorilla).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
MBPP_INSTRUCTION = "请根据下面的要求写出完整的 Python 函数，只输出完整代码，不要解释："
MBPP_TEMPLATE = "问：" + MBPP_INSTRUCTION + "\n\n{prompt}\n答："

BFCL_SYSTEM = "要求：你是严谨的助手，严格按题目要求回答，不要解释。"
BFCL_USER_HEAD = "请只输出一个 JSON 工具调用，不要解释。"
BFCL_FORMAT = '输出格式：{"tool": "函数名", "args": {参数名: 参数值}}'
BFCL_DEMO_USER = (
    "请只输出一个 JSON 工具调用，不要解释。\n"
    "工具：get_weather(city: string, unit: string（可选）)\n"
    "说明：查询指定城市的天气。\n"
    '输出格式：{"tool": "函数名", "args": {参数名: 参数值}}\n'
    "问题：北京今天天气怎么样？\n答："
)
BFCL_DEMO_ANSWER = '{"tool": "get_weather", "args": {"city": "北京"}}'


def fmt_type(spec: dict) -> str:
    tp = spec.get("type", "any")
    if tp == "array":
        return "array<" + fmt_type(spec.get("items", {}) or {}) + ">"
    if tp == "dict" and isinstance(spec.get("properties"), dict) and spec["properties"]:
        inner = ", ".join(f"{k}: {fmt_type(v)}" for k, v in spec["properties"].items())
        return "{" + inner + "}"
    return str(tp)


def render_tool(f: dict) -> str:
    params = f.get("parameters") or {}
    props = params.get("properties") or {}
    required = set(params.get("required") or [])
    sig = ", ".join(
        f"{p}: {fmt_type(s)}" + ("" if p in required else "（可选）")
        for p, s in props.items()
    )
    lines = [f"工具：{f['name']}({sig})"]
    if f.get("description"):
        lines.append(f"说明：{f['description']}")
    pds = []
    for p, s in props.items():
        d = s.get("description", "") or ""
        extra = ""
        if "enum" in s:
            extra += f" 可选值：{s['enum']}"
        if "default" in s:
            extra += f" 默认：{s['default']}"
        pds.append((f"{p}: {d}{extra}").strip())
    if pds:
        lines.append("参数说明：" + "；".join(pds))
    return "\n".join(lines)


def build_bfcl_prompt(item: dict, variant: str = "plain") -> str:
    """Flatten a BFCL simple entry into the 要求/问/答 template V11 was SFT'd on."""
    user = (
        BFCL_USER_HEAD + "\n" + render_tool(item["function"][0]) + "\n"
        + BFCL_FORMAT + "\n"
        + "问题：" + item["question"][0][0]["content"] + "\n答："
    )
    if variant == "oneshot":
        return (
            BFCL_SYSTEM + "\n问：" + BFCL_DEMO_USER + BFCL_DEMO_ANSWER + "\n"
            + "问：" + user
        )
    if variant != "plain":
        raise ValueError(f"unknown variant {variant!r}")
    return BFCL_SYSTEM + "\n问：" + user


# --------------------------------------------------------------------------
# MBPP: extraction + subprocess execution
# --------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", re.S | re.I)
_CODE_LINE_RE = re.compile(r"^\s*(def|import|from)\s+")


def _compiles(code: str) -> bool:
    try:
        compile(code, "<mbpp_extract>", "exec")
        return True
    except Exception:  # noqa: BLE001
        return False


def _trim_to_compile(code: str):
    """Drop trailing prose after code by keeping the longest compiling prefix."""
    if _compiles(code):
        return code
    lines = code.splitlines()
    for end in range(len(lines) - 1, 0, -1):
        cand = "\n".join(lines[:end]).rstrip()
        if "def " in cand and _compiles(cand):
            return cand
    return None


def extract_code(raw: str) -> str:
    """Deterministic MBPP code extraction.

    Priority: raw text if it compiles -> first fenced code block -> text from
    the first line starting with def/import/from.  For each candidate, if the
    whole tail does not compile, keep the longest compiling prefix (drops
    trailing explanation after the code).  Returns "" when nothing usable.
    """
    text = (raw or "").strip()
    if not text:
        return ""
    candidates = [text]
    m = _FENCE_RE.search(text)
    if m and m.group(1).strip():
        candidates.append(m.group(1).strip("\n").strip())
    lines = text.splitlines()
    for idx, ln in enumerate(lines):
        if _CODE_LINE_RE.match(ln):
            candidates.append("\n".join(lines[idx:]).rstrip())
            break
    for cand in candidates:
        fixed = _trim_to_compile(cand) if cand.strip() else None
        if fixed:
            return fixed
    # nothing compiles: best-effort structural choice
    m = _FENCE_RE.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip("\n").strip()
    for idx, ln in enumerate(lines):
        if _CODE_LINE_RE.match(ln):
            return "\n".join(lines[idx:]).strip()
    return text


def run_mbpp_case(code: str, test_imports, test_list, timeout: float = 10.0) -> dict:
    """Execute model code + official test_imports + official asserts in a subprocess."""
    t0 = time.time()
    if not code.strip():
        return {"passed": False, "error_type": "empty_code", "stderr_tail": "", "sec": 0.0}
    try:
        compile(code, "<model_code>", "exec")
    except Exception as e:  # noqa: BLE001
        return {"passed": False, "error_type": "syntax_error",
                "stderr_tail": f"{type(e).__name__}: {e}"[:600], "sec": 0.0}
    program = (
        code.rstrip() + "\n\n"
        + "\n".join(test_imports or []) + "\n"
        + "\n".join(test_list or []) + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="mbpp_v11_") as td:
        fpath = os.path.join(td, "solution_test.py")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(program)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, fpath], cwd=td, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=timeout, env=env,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "error_type": "timeout", "stderr_tail": "",
                    "sec": round(time.time() - t0, 3)}
        except Exception as e:  # noqa: BLE001
            return {"passed": False, "error_type": "harness_error",
                    "stderr_tail": f"{type(e).__name__}: {e}"[:600],
                    "sec": round(time.time() - t0, 3)}
        err = (proc.stderr or "").strip()
        if proc.returncode == 0:
            return {"passed": True, "error_type": "ok", "stderr_tail": "",
                    "sec": round(time.time() - t0, 3)}
        last = ""
        for ln in reversed(err.splitlines()):
            if ln.strip():
                last = ln.strip()
                break
        if "AssertionError" in err:
            et = "assertion_error"
        elif "TimeoutExpired" in err or "RecursionError" in err:
            et = "runtime:" + ("recursion" if "RecursionError" in err else "timeout")
        elif "Error" in last:
            et = "runtime:" + re.split(r"[:\s]", last)[0].rsplit(".", 1)[-1][:40]
        else:
            et = "runtime:exit_%d" % proc.returncode
        return {"passed": False, "error_type": et, "stderr_tail": err[-600:],
                "sec": round(time.time() - t0, 3)}


# --------------------------------------------------------------------------
# BFCL v3 simple: official-style AST checker (Python-only port)
# --------------------------------------------------------------------------
def get_possible_answer_type(possible_answer: list):
    for answer in possible_answer:
        if answer != "":  # Optional parameter
            return type(answer)
    return None


def type_checker(param, value, possible_answer, expected_type_description,
                 expected_type_converted, nested_type_converted):
    result = {"valid": True, "error": [], "is_variable": False,
              "error_type": "type_error:simple"}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None:
        if possible_answer_type != expected_type_converted:
            is_variable = True
    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        for possible_answer_item in possible_answer:
            flag = True
            if type(possible_answer_item) == list:
                for value_item in value:
                    checker_result = type_checker(
                        param, value_item, possible_answer_item,
                        str(nested_type_converted), nested_type_converted, None)
                    if not checker_result["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_variable}
        result["valid"] = False
        result["error"] = [
            f"Nested type checking failed for parameter {repr(param)}. Expected outer type "
            f"{expected_type_description} with inner type {str(nested_type_converted)}. "
            f"Parameter value: {repr(value)}."
        ]
        result["error_type"] = "type_error:nested"
        return result
    # not the expected type -> allow it only when it is a "variable"-style string
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and type(value) == possible_answer_type:
        return {"valid": True, "error": [], "is_variable": True}
    result["valid"] = False
    result["error"].append(
        f"Incorrect type for parameter {repr(param)}. Expected type "
        f"{expected_type_description}, got {type(value).__name__}. "
        f"Parameter value: {repr(value)}."
    )
    result["error_type"] = "type_error:simple"
    return result


def standardize_string(input_string: str):
    regex_string = r"[ \,\.\/\-\_\*\^]"
    return re.sub(regex_string, "", input_string).lower().replace("'", '"')


def string_checker(param, model_output, possible_answer):
    standardize_possible_answer = []
    standardize_model_output = standardize_string(model_output)
    for i in range(len(possible_answer)):
        if type(possible_answer[i]) == str:
            standardize_possible_answer.append(standardize_string(possible_answer[i]))
    if standardize_model_output not in standardize_possible_answer:
        return {"valid": False,
                "error": [f"Invalid value for parameter {repr(param)}: {repr(model_output)}. "
                          f"Expected one of {possible_answer}. Case insensitive."],
                "error_type": "value_error:string"}
    return {"valid": True, "error": []}


def list_checker(param, model_output, possible_answer):
    standardize_model_output = list(model_output)
    for i in range(len(standardize_model_output)):
        if type(standardize_model_output[i]) == str:
            standardize_model_output[i] = standardize_string(model_output[i])
    standardize_possible_answer = []
    for i in range(len(possible_answer)):
        standardize_possible_answer.append([])
        for j in range(len(possible_answer[i])):
            if type(possible_answer[i][j]) == str:
                standardize_possible_answer[i].append(
                    standardize_string(possible_answer[i][j]))
            else:
                standardize_possible_answer[i].append(possible_answer[i][j])
    if standardize_model_output not in standardize_possible_answer:
        return {"valid": False,
                "error": [f"Invalid value for parameter {repr(param)}: {repr(model_output)}. "
                          f"Expected one of {possible_answer}."],
                "error_type": "value_error:list/tuple"}
    return {"valid": True, "error": []}


def dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for i in range(len(possible_answers)):
        if possible_answers[i] == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        possible_answer = possible_answers[i]
        for key, value in model_output.items():
            if key not in possible_answer:
                result["valid"] = False
                result["error"].append(f"Unexpected dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
            standardize_value = value
            if type(value) == str:
                standardize_value = standardize_string(value)
            standardize_possible_answer = []
            for j in range(len(possible_answer[key])):
                if type(possible_answer[key][j]) == str:
                    standardize_possible_answer.append(
                        standardize_string(possible_answer[key][j]))
                else:
                    standardize_possible_answer.append(possible_answer[key][j])
            if standardize_value not in standardize_possible_answer:
                result["valid"] = False
                result["error"].append(
                    f"Invalid value for parameter {repr(key)}: {repr(value)}. "
                    f"Expected one of {standardize_possible_answer}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["valid"] = False
                result["error"].append(f"Missing dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for answer_index in range(len(possible_answers)):
        flag = True
        if len(model_output) != len(possible_answers[answer_index]):
            result["valid"] = False
            result["error"] = ["Wrong number of dictionaries in the list."]
            result["error_type"] = "value_error:list_dict_count"
            flag = False
            continue
        for dict_index in range(len(model_output)):
            result = dict_checker(param, model_output[dict_index],
                                  [possible_answers[answer_index][dict_index]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def simple_function_checker(func_description: dict, model_output: dict,
                            possible_answer: dict) -> dict:
    """Port of BFCL v3 simple_function_checker (Python / Language.PYTHON path)."""
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]
    result = {"valid": True, "error": [],
              "error_type": "simple_function_checker:unclear"}
    if func_name not in model_output:
        result["valid"] = False
        result["error"].append(f"Function name {repr(func_name)} not found in model output.")
        result["error_type"] = "simple_function_checker:wrong_func_name"
        return result
    model_params = model_output[func_name]
    if not isinstance(model_params, dict):
        result["valid"] = False
        result["error"].append("Model arguments are not a JSON object.")
        result["error_type"] = "simple_function_checker:bad_args"
        return result
    for param in required_params:
        if param not in model_params:
            result["valid"] = False
            result["error"].append(f"Missing required parameter: {repr(param)}.")
            result["error_type"] = "simple_function_checker:missing_required"
            return result
    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            result["valid"] = False
            result["error"].append(f"Unexpected parameter: {repr(param)}.")
            result["error_type"] = "simple_function_checker:unexpected_param"
            return result
        full_param_details = param_details[param]
        expected_type_description = full_param_details["type"]
        nested_type_converted = None
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type = full_param_details.get("items", {}).get("type", "any")
            nested_type_converted = PYTHON_TYPE_MAPPING[nested_type]
        if expected_type_description == "tuple" and type(value) == tuple:
            value = list(value)
        if expected_type_description == "float" and type(value) == int:
            value = float(value)
        type_check_result = type_checker(
            param, value, possible_answer[param], expected_type_description,
            expected_type_converted, nested_type_converted)
        is_variable = type_check_result["is_variable"]
        if not type_check_result["valid"]:
            return type_check_result
        if not is_variable:
            if expected_type_converted == dict:
                result = dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            elif expected_type_converted == list and nested_type_converted == dict:
                result = list_dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            elif expected_type_converted == str:
                result = string_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            elif expected_type_converted == list:
                result = list_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
        if value not in possible_answer[param]:
            result["valid"] = False
            result["error"].append(
                f"Invalid value for parameter {repr(param)}: {repr(value)}. "
                f"Expected one of {possible_answer[param]}.")
            result["error_type"] = "value_error:others"
            return result
    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            result["valid"] = False
            result["error"].append(
                f"Optional parameter {repr(param)} not provided and not marked as optional.")
            result["error_type"] = "simple_function_checker:missing_optional"
            return result
    return result


PYTHON_TYPE_MAPPING = {
    "string": str, "integer": int, "float": float, "boolean": bool,
    "array": list, "tuple": list, "dict": dict, "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


def _decode_with_repair(text: str):
    """Decode one JSON value starting at text[0], tolerating truncated closers."""
    dec = json.JSONDecoder()
    for suffix in ("", "}", "}}", "}}}", '"}', '"}}', '"]}', '"]}}'):
        try:
            obj, end = dec.raw_decode(text + suffix)
            if isinstance(obj, (dict, list)):
                return obj, end
        except Exception:  # noqa: BLE001
            continue
    return None, 0


def _normalize_call_object(obj):
    """Turn one JSON object into the official v3 shape: [{func_name: {args}}]."""
    out = []
    if isinstance(obj, list):
        for el in obj:
            out.extend(_normalize_call_object(el))
        return out
    if not isinstance(obj, dict):
        return out
    # wrappers
    for key in ("tool_calls", "calls", "tool_call", "function_call"):
        if key in obj and isinstance(obj[key], (dict, list)):
            inner = _normalize_call_object(obj[key])
            if inner:
                return inner
    # OpenAI-ish {"function": {"name":..., "arguments":...}}
    fn = obj.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        args = fn.get("arguments", fn.get("args", fn.get("parameters", {})))
        args = _coerce_args(args)
        if isinstance(args, dict):
            out.append({fn["name"]: args})
            return out
    name = None
    for k in ("tool", "name", "function_name", "tool_name"):
        if isinstance(obj.get(k), str):
            name = obj[k]
            break
    if name is not None:
        found = False
        args = None
        for k in ("args", "arguments", "parameters", "input"):
            if k in obj:
                found = True
                args = _coerce_args(obj[k])
                break
        if found and isinstance(args, dict):
            return [{name: args}]
        if not found:
            # {"tool":"get_weather","city":"..."} flat form
            extra = {k: v for k, v in obj.items()
                     if k not in ("tool", "name", "function_name", "tool_name")}
            if extra:
                return [{name: extra}]
    # official single-key mapping {"func.name": {args}}
    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        if k not in ("tool", "name", "args", "arguments", "function",
                     "parameters", "function_name", "tool_name", "input"):
            v = _coerce_args(v)
            if isinstance(v, dict):
                return [{str(k): v}]
    return out


def _coerce_args(args):
    if isinstance(args, str):
        try:
            return json.loads(args)
        except Exception:  # noqa: BLE001
            return None
    return args


def parse_bfcl_raw(raw: str):
    """Extract calls from raw model text -> ([{name: args}, ...], note)."""
    text = (raw or "").strip()
    if not text:
        return None, "empty_output"
    m = _FENCE_RE.search(text)
    if m and m.group(1).strip():
        fenced = m.group(1).strip()
        try:
            calls = _normalize_call_object(json.loads(fenced))
            if calls:
                return calls, "json_fenced"
        except Exception:  # noqa: BLE001
            pass
    # whole-text JSON first
    try:
        calls = _normalize_call_object(json.loads(text))
        if calls:
            return calls, "json_whole"
    except Exception:  # noqa: BLE001
        pass
    # scan every '{' for a decodable object
    i = 0
    while True:
        j = text.find("{", i)
        if j < 0:
            break
        obj, end = _decode_with_repair(text[j:])
        if obj is not None:
            calls = _normalize_call_object(obj)
            if calls:
                return calls, "json_embedded"
            i = j + max(1, end)
        else:
            i = j + 1
    return None, "json_parse_fail"


def canonical_first_args(gt_item_for_one: dict):
    """First acceptable value per param from one possible_answer dict."""
    gt = gt_item_for_one["ground_truth"][0]
    name = list(gt.keys())[0]
    pa = gt[name]
    canonical = {}
    for k, vals in pa.items():
        nonempty = [v for v in vals if v != ""]
        if nonempty:
            canonical[k] = nonempty[0]
    return name, canonical


_SKIP = object()


def _resolve_possible(spec, allowed):
    """Turn BFCL possible-answer alternatives into one concrete argument value."""
    nonempty = [v for v in allowed if v != ""]
    if not nonempty:
        return _SKIP
    v = nonempty[0]
    tp = (spec or {}).get("type")
    if tp == "dict" and isinstance(v, dict):
        props = (spec or {}).get("properties") or {}
        out = {}
        for k, alts in v.items():
            got = _resolve_possible(props.get(k), alts)
            if got is not _SKIP:
                out[k] = got
        return out
    if tp == "array" and isinstance(v, list):
        items = (spec or {}).get("items") or {}
        if items.get("type") == "dict":
            props = items.get("properties") or {}
            out = []
            for d in v:
                one = {}
                for k, alts in d.items():
                    got = _resolve_possible(props.get(k), alts)
                    if got is not _SKIP:
                        one[k] = got
                out.append(one)
            return out
        return v
    return v


def gold_call_from_gt(item: dict, gt_item: dict) -> dict:
    """Build a concrete official-shape call [{func_name: args}] from possible_answer."""
    func = item["function"][0]
    props = func["parameters"]["properties"]
    pa = list(gt_item["ground_truth"][0].values())[0]
    args = {}
    for p, allowed in pa.items():
        got = _resolve_possible(props.get(p, {}), allowed)
        if got is not _SKIP:
            args[p] = got
    return {func["name"]: args}


def canonical_args_match(call: dict, item: dict, gt_item: dict) -> bool:
    """Auxiliary strict metric: every param required by possible_answer is
    present, no unknown keys, and every provided value is JSON-identical (same
    type) to the first accepted answer. Parameters whose allowed list contains
    "" (the official optional/omittable marker) may be omitted."""
    fname = item["function"][0]["name"]
    if list(call.keys()) != [fname]:
        return False
    args = call[fname]
    if not isinstance(args, dict):
        return False
    canonical = gold_call_from_gt(item, gt_item)[fname]
    pa = list(gt_item["ground_truth"][0].values())[0]
    # Official simple_function_checker requires every param in possible_answer
    # unless its acceptable-value list contains "" (optional/omittable marker).
    required = set(item["function"][0]["parameters"].get("required") or [])
    must = {k for k, vals in pa.items() if "" not in vals}
    if not (required | must) <= set(args):
        return False
    if not set(args) <= set(canonical):
        return False
    for k, v in args.items():
        if json.dumps(v, sort_keys=True, ensure_ascii=False) != \
                json.dumps(canonical[k], sort_keys=True, ensure_ascii=False):
            return False
    return True


def score_bfcl_item(item: dict, gt_item: dict, raw: str) -> dict:
    calls, note = parse_bfcl_raw(raw)
    fname = item["function"][0]["name"]
    rec = {
        "id": item["id"], "func_name": fname,
        "parse_ok": calls is not None, "parse_note": note,
        "ok": False, "error_type": "", "error": "",
        "func_name_match": False, "strict_exact": False,
        "n_calls": len(calls) if calls is not None else 0,
        "parsed_calls": calls,
    }
    if calls is None:
        rec["error_type"] = "ast_decoder:decoder_failed"
        rec["error"] = f"No JSON tool call found ({note})."
        return rec
    rec["func_name_match"] = bool(calls) and fname in calls[0]
    rec["strict_exact"] = bool(calls) and canonical_args_match(calls[0], item, gt_item)
    if len(calls) != 1:
        rec["error_type"] = "simple_function_checker:wrong_count"
        rec["error"] = f"Expected 1 call, got {len(calls)}."
        return rec
    res = simple_function_checker(item["function"][0], calls[0], gt_item["ground_truth"][0])
    rec["ok"] = bool(res.get("valid"))
    rec["error_type"] = res.get("error_type", "")
    rec["error"] = "; ".join(res.get("error", []))[:600]
    return rec


def summarize(records: list, n_total: int) -> dict:
    """Generic summary for MBPP or BFCL records."""
    ok = sum(1 for r in records if r.get("ok") or r.get("passed"))
    err = {}
    for r in records:
        et = r.get("error_type") or ("wrong" if not (r.get("ok") or r.get("passed")) else "ok")
        err[et] = err.get(et, 0) + 1
    return {"n_total": n_total, "n_done": len(records), "n_ok": ok,
            "error_types": dict(sorted(err.items(), key=lambda kv: -kv[1]))}
