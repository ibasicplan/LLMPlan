#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROVER domain experiment runner (PromptOn/Off × stop-when × tokens grid).
Features: Fast Downward reference plans with caching, VAL validation with first-failure
prefix-locking, schema checking, optional goal recognizer feedback, and iterative LLM repair.
Outputs per-group summaries, confusion matrices, timing stats, and cost-bucket breakdowns.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


# =========================
# General I/O
# =========================

def write_text(p: Path, s: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


def headtail(s: str, n_head: int = 6000, n_tail: int = 6000) -> str:
    if len(s) <= n_head + n_tail + 10:
        return s
    return s[:n_head] + "\n...\n" + s[-n_tail:]


def strip_pddl_comments(text: str) -> str:
    return re.sub(r";[^\n\r]*", "", text)


def norm_spaces(a: str) -> str:
    a = a.strip()
    a = re.sub(r"\s+", " ", a)
    a = re.sub(r"\(\s+", "(", a)
    a = re.sub(r"\s+\)", ")", a)
    return a


def plan_lines_from_text(txt: str) -> List[str]:
    lines: List[str] = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith(";"):
            continue
        ln = re.sub(r"^\s*\d+(\.\d+)?\s*:\s*", "", ln)
        ln = re.sub(r"\s*;.*$", "", ln)
        if ln.startswith("(") and ln.endswith(")"):
            lines.append(norm_spaces(ln))
    return lines


def write_plan_lines(lines: List[str], path: Path) -> None:
    content = "\n".join(norm_spaces(x) for x in lines if x.strip())
    if content and not content.endswith("\n"):
        content += "\n"
    write_text(path, content)


# =========================
# PDDL fragment utilities
# =========================

def find_balanced_from(text: str, start_idx: int) -> Optional[Tuple[int, int]]:
    if start_idx < 0 or start_idx >= len(text) or text[start_idx] != "(":
        return None
    depth = 0
    for i in range(start_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return (start_idx, i + 1)
    return None


def extract_section_block(text: str, section_name: str) -> Optional[str]:
    clean = strip_pddl_comments(text)
    m = re.search(r"\(\s*:\s*" + re.escape(section_name) + r"\b", clean, flags=re.I)
    if not m:
        return None
    blk = find_balanced_from(clean, m.start())
    if not blk:
        return None
    return clean[blk[0]:blk[1]]


def split_top_level_exprs(s: str) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        if s[i] != "(":
            i += 1
            continue
        blk = find_balanced_from(s, i)
        if not blk:
            break
        out.append(s[blk[0]:blk[1]])
        i = blk[1]
    return out


def parse_literal(lit: str) -> Tuple[bool, str, List[str]]:
    lit = norm_spaces(lit)
    m_not = re.fullmatch(r"\(not\s+(\(.*\))\)", lit, flags=re.I | re.S)
    if m_not:
        inner = norm_spaces(m_not.group(1))
        m_atom = re.fullmatch(r"\(\s*([A-Za-z0-9_.-]+)(?:\s+([^)]+?))?\s*\)", inner)
        if not m_atom:
            raise ValueError(f"Bad negated literal: {lit}")
        pred = m_atom.group(1)
        args = (m_atom.group(2) or "").split()
        return True, pred, args

    m_atom = re.fullmatch(r"\(\s*([A-Za-z0-9_.-]+)(?:\s+([^)]+?))?\s*\)", lit)
    if not m_atom:
        raise ValueError(f"Bad literal: {lit}")
    pred = m_atom.group(1)
    args = (m_atom.group(2) or "").split()
    return False, pred, args


def extract_goal_inner(problem_text: str) -> Optional[str]:
    goal_blk = extract_section_block(problem_text, "goal")
    if not goal_blk:
        return None
    m = re.match(r"\(\s*:\s*goal\b(.*)\)\s*$", goal_blk, flags=re.I | re.S)
    if not m:
        return None
    return m.group(1).strip()


def extract_goal_literals(problem_text: str) -> List[str]:
    inner = extract_goal_inner(problem_text)
    if not inner:
        return []
    inner = norm_spaces(inner)
    m = re.match(r"^\(\s*and\b(.*)\)\s*$", inner, flags=re.I | re.S)
    if m:
        return [norm_spaces(x) for x in split_top_level_exprs(m.group(1).strip())]
    if inner.startswith("("):
        return [norm_spaces(inner)]
    return []


def render_literal(is_neg: bool, pred: str, args: List[str]) -> str:
    atom = "(" + pred + (" " + " ".join(args) if args else "") + ")"
    return f"(not {atom})" if is_neg else atom


def literals_to_line(lits: List[str]) -> str:
    return ", ".join(norm_spaces(x) for x in lits)


def line_to_literals(line: str) -> List[str]:
    parts = [x.strip() for x in line.split(",") if x.strip()]
    return [norm_spaces(x) for x in parts]


# =========================
# PDDL parsing
# =========================
@dataclass
class ActionSchema:
    name: str
    param_vars: List[str]
    param_types: List[str]
    raw: str


@dataclass
class DomainModel:
    type_parents: Dict[str, str]
    type_roots: Set[str]
    actions: Dict[str, ActionSchema]
    predicates: Dict[str, int]


@dataclass
class ProblemObjects:
    obj_type: Dict[str, str]
    obj_canon: Dict[str, str]


def parse_types(domain_txt: str) -> Tuple[Dict[str, str], Set[str]]:
    parents: Dict[str, str] = {}
    roots: Set[str] = set()
    blk = extract_section_block(domain_txt, "types")
    if not blk:
        return parents, roots
    m = re.match(r"\(\s*:\s*types\b(.*)\)\s*$", blk, flags=re.I | re.S)
    if not m:
        return parents, roots
    toks = m.group(1).replace("\n", " ").split()
    buf: List[str] = []
    i = 0
    while i < len(toks):
        if toks[i] == "-":
            if i + 1 < len(toks):
                parent = toks[i + 1].lower()
                for child in buf:
                    parents[child.lower()] = parent
                buf = []
            i += 2
        else:
            if re.fullmatch(r"[A-Za-z0-9_.-]+", toks[i]):
                buf.append(toks[i])
            i += 1
    for t in buf:
        roots.add(t.lower())
    all_types = set(parents.keys()) | set(parents.values()) | roots
    for t in list(all_types):
        if t not in parents:
            roots.add(t)
    return parents, roots


def parse_actions(domain_txt: str) -> Dict[str, ActionSchema]:
    actions: Dict[str, ActionSchema] = {}
    clean = strip_pddl_comments(domain_txt)
    for m in re.finditer(r"\(\s*:action\b", clean, flags=re.I):
        blk_span = find_balanced_from(clean, m.start())
        if not blk_span:
            continue
        block = clean[blk_span[0]:blk_span[1]]
        name_m = re.match(r"\(\s*:action\s+([A-Za-z0-9_.-]+)\b", block, flags=re.I)
        if not name_m:
            continue
        name = name_m.group(1)
        pm = re.search(r":\s*parameters\s*\(([^)]*)\)", block, flags=re.I | re.S)
        param_vars: List[str] = []
        param_types: List[str] = []
        if pm:
            toks = pm.group(1).replace("\n", " ").split()
            buf: List[str] = []
            i = 0
            while i < len(toks):
                tok = toks[i]
                if tok == "-":
                    if i + 1 < len(toks):
                        typ = toks[i + 1].lower()
                        for v in buf:
                            if v.startswith("?"):
                                param_vars.append(v)
                                param_types.append(typ)
                        buf = []
                    i += 2
                else:
                    buf.append(tok)
                    i += 1
            for v in buf:
                if v.startswith("?"):
                    param_vars.append(v)
                    param_types.append("object")
        actions[name.lower()] = ActionSchema(
            name=name,
            param_vars=param_vars,
            param_types=param_types,
            raw=block,
        )
    return actions


def parse_predicates(domain_txt: str) -> Dict[str, int]:
    preds: Dict[str, int] = {}
    blk = extract_section_block(domain_txt, "predicates")
    if not blk:
        return preds
    m = re.match(r"\(\s*:\s*predicates\b(.*)\)\s*$", blk, flags=re.I | re.S)
    if not m:
        return preds
    body = m.group(1).strip()
    for expr in split_top_level_exprs(body):
        expr = norm_spaces(expr)
        mm = re.fullmatch(r"\(\s*([A-Za-z0-9_.-]+)(.*?)\)", expr, flags=re.S)
        if not mm:
            continue
        name = mm.group(1)
        rest = mm.group(2).strip()
        argc = len([x for x in rest.split() if x.startswith("?")])
        preds[name.lower()] = argc
    return preds


def parse_problem_objects(problem_txt: str) -> ProblemObjects:
    obj_type: Dict[str, str] = {}
    obj_canon: Dict[str, str] = {}
    blk = extract_section_block(problem_txt, "objects")
    if not blk:
        return ProblemObjects(obj_type=obj_type, obj_canon=obj_canon)
    m = re.match(r"\(\s*:\s*objects\b(.*)\)\s*$", blk, flags=re.I | re.S)
    if not m:
        return ProblemObjects(obj_type=obj_type, obj_canon=obj_canon)
    toks = m.group(1).replace("\n", " ").split()
    buf: List[str] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok == "-":
            if i + 1 < len(toks):
                typ = toks[i + 1].lower()
                for o in buf:
                    if re.fullmatch(r"[A-Za-z0-9_.-]+", o):
                        obj_type[o] = typ
                        obj_canon.setdefault(o.lower(), o)
                buf = []
            i += 2
        else:
            if re.fullmatch(r"[A-Za-z0-9_.-]+", tok):
                buf.append(tok)
            i += 1
    for o in buf:
        if re.fullmatch(r"[A-Za-z0-9_.-]+", o):
            obj_type[o] = "object"
            obj_canon.setdefault(o.lower(), o)
    return ProblemObjects(obj_type=obj_type, obj_canon=obj_canon)


def is_type_compatible(actual_type: str, expected_type: str, parents: Dict[str, str]) -> bool:
    actual = (actual_type or "object").lower()
    expected = (expected_type or "object").lower()
    if expected == "object":
        return True
    cur = actual
    visited: Set[str] = set()
    while cur and cur not in visited:
        if cur == expected:
            return True
        visited.add(cur)
        cur = parents.get(cur)
    return False


# =========================
# Schema checking
# =========================
@dataclass
class SchemaError:
    index: int
    action: str
    reason: str
    expected: Optional[str] = None
    actual: Optional[str] = None
    hint: Optional[str] = None


def schema_check(plan_lines: List[str], domain: DomainModel, objs: ProblemObjects) -> List[SchemaError]:
    errs: List[SchemaError] = []
    for i, ln in enumerate(plan_lines):
        if not (ln.startswith("(") and ln.endswith(")")):
            errs.append(SchemaError(index=i + 1, action=ln, reason="not a PDDL instance"))
            continue
        toks = ln[1:-1].strip().split()
        if not toks:
            errs.append(SchemaError(index=i + 1, action=ln, reason="empty action"))
            continue
        act = toks[0].lower()
        args = toks[1:]
        if act not in domain.actions:
            errs.append(
                SchemaError(
                    index=i + 1,
                    action=ln,
                    reason=f"unknown action '{toks[0]}'",
                    hint=f"use one of: {', '.join(sorted(domain.actions.keys()))}",
                )
            )
            continue
        sch = domain.actions[act]
        if len(args) != len(sch.param_vars):
            errs.append(
                SchemaError(
                    index=i + 1,
                    action=ln,
                    reason="arity mismatch",
                    expected=str(len(sch.param_vars)),
                    actual=str(len(args)),
                )
            )
            continue
        for pos, arg in enumerate(args):
            if arg in objs.obj_type:
                canon = arg
            else:
                canon = objs.obj_canon.get(arg.lower())
            if canon is None:
                errs.append(
                    SchemaError(
                        index=i + 1,
                        action=ln,
                        reason="unknown object",
                        actual=arg,
                        hint="object not declared in :objects",
                    )
                )
                continue
            expected_type = sch.param_types[pos] if pos < len(sch.param_types) else "object"
            actual_type = objs.obj_type.get(canon, "object")
            if not is_type_compatible(actual_type, expected_type, domain.type_parents):
                errs.append(
                    SchemaError(
                        index=i + 1,
                        action=ln,
                        reason="type mismatch",
                        expected=expected_type,
                        actual=f"{canon}:{actual_type}",
                        hint=f"parameter {sch.param_vars[pos]} expects {expected_type}",
                    )
                )
    return errs


def dump_schema_errors(errs: List[SchemaError]) -> str:
    return json.dumps({"schema_errors": [e.__dict__ for e in errs]}, ensure_ascii=False, indent=2)


# =========================
# Recognizer
# =========================

def run_recognizer(
    jar_path: Path,
    domain_pddl: Path,
    problem_template_pddl: Path,
    hyps_dat: Path,
    obs_dat: Path,
    real_goal_dat: Path,
    threshold: str = "0.0",
) -> Tuple[str, str]:
    cmd = [
        "java",
        "-jar",
        str(jar_path),
        "-goalcompletion",
        str(domain_pddl),
        str(problem_template_pddl),
        str(hyps_dat),
        str(obs_dat),
        str(real_goal_dat),
        threshold,
    ]
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        return cp.stdout or "", cp.stderr or ""
    except Exception as e:
        return "", f"[RECOGNIZER ERROR] {e}"


def _scan_literals_from_line(line: str) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(line):
        if line[i] != "(":
            i += 1
            continue
        blk = find_balanced_from(line, i)
        if not blk:
            break
        cand = norm_spaces(line[blk[0]:blk[1]])
        try:
            parse_literal(cand)
            out.append(cand)
        except Exception:
            pass
        i = blk[1]
    return out


def parse_recognized_literals(stdout: str) -> List[str]:
    lines = stdout.splitlines()
    recog_idx = None
    for i, ln in enumerate(lines):
        if "Recognized goal" in ln:
            recog_idx = i
            break
    search_lines: List[str] = []
    if recog_idx is not None:
        search_lines.extend(lines[recog_idx: min(recog_idx + 20, len(lines))])
    else:
        search_lines.extend(lines)
    for ln in search_lines:
        lits = _scan_literals_from_line(ln)
        if lits:
            return lits
    return []


def parse_best_score(stdout: str) -> Optional[float]:
    best = None
    for ln in stdout.splitlines():
        if ln.lstrip().startswith("$>"):
            m = re.search(r"\)\s*:\s*([0-9.]+)\s*$", ln)
            if m:
                try:
                    sc = float(m.group(1))
                    best = sc if (best is None or sc > best) else best
                except Exception:
                    pass
    return best


# =========================
# Template / real-goal.dat
# =========================

def extract_goal_block(problem_text: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    clean = strip_pddl_comments(problem_text)
    m = re.search(r"\(\s*:\s*goal\b", clean, flags=re.I)
    if not m:
        return None, None
    blk = find_balanced_from(clean, m.start())
    if not blk:
        return None, None
    return clean[blk[0]:blk[1]], blk


def replace_goal_with_hypothesis(problem_text: str) -> str:
    clean = strip_pddl_comments(problem_text)
    blk, span = extract_goal_block(clean)
    if not blk or not span:
        return clean + "\n(:goal (and\n<HYPOTHESIS>\n))\n"
    repl = "(:goal (and\n<HYPOTHESIS>\n))"
    return clean[:span[0]] + repl + clean[span[1]:]


def ensure_template_and_real_goal(problem_pddl_path: Path, work_dir: Path) -> Tuple[Path, Path, List[str]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    tpl_path = work_dir / "problem_template.pddl"
    real_goal_path = work_dir / "real-goal.dat"
    problem_text = read_text(problem_pddl_path)

    if "<HYPOTHESIS>" in problem_text:
        if real_goal_path.exists():
            rg_raw = read_text(real_goal_path).strip().splitlines()
            rg_line = rg_raw[0] if rg_raw else ""
            real_lits = line_to_literals(rg_line)
        else:
            raise RuntimeError("problem.pddl contains <HYPOTHESIS>, but real-goal.dat not found.")
        write_text(tpl_path, problem_text)
        return tpl_path, real_goal_path, real_lits

    real_lits = extract_goal_literals(problem_text)
    if not real_lits:
        raise RuntimeError("Could not extract goal literals from problem.pddl")
    write_text(real_goal_path, literals_to_line(real_lits) + "\n")
    templated = replace_goal_with_hypothesis(problem_text)
    write_text(tpl_path, templated)
    return tpl_path, real_goal_path, real_lits


# =========================
# VAL
# =========================

def run_validate(
    validate_cmd: str,
    domain_pddl: Path,
    problem_pddl: Path,
    plan_path: Path,
    timeout_s: int = 120,
) -> Tuple[bool, Optional[str], str, float]:
    t0 = time.time()
    try:
        cp = subprocess.run(
            [validate_cmd, "-L", str(domain_pddl), str(problem_pddl), str(plan_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
    except FileNotFoundError as e:
        return False, json.dumps({"infra_error": "validate_not_found"}), f"[VAL ERROR] not found: {validate_cmd}\n{e}", time.time() - t0
    except subprocess.TimeoutExpired:
        return False, json.dumps({"infra_error": "validate_timeout"}), f"[VAL ERROR] timeout ({timeout_s}s)", time.time() - t0

    out = (cp.stdout or "") + ("\n[stderr]\n" + (cp.stderr or "") if cp.stderr else "")
    dt = time.time() - t0
    if "Plan valid" in out:
        return True, None, out, dt

    if ("No such file or directory" in out) or ("not found" in out and "[stderr]" in out):
        return False, json.dumps({"infra_error": "validate_runtime_missing"}), out, dt

    lines = out.splitlines()
    for i, ln in enumerate(lines):
        m = re.search(r"Checking next step:\s*\((.*?)\)", ln, flags=re.I)
        if m:
            act_line = "(" + m.group(1) + ")"
            step_idx = len([1 for x in lines[: i + 1] if "Checking next step" in x])
            miss: List[str] = []
            notes: List[str] = []
            for j in range(i + 1, min(i + 25, len(lines))):
                s = lines[j]
                mm = re.search(r"precondition.*?false.*?\(([^)]+)\)", s, flags=re.I)
                if mm:
                    miss.append("(" + mm.group(1) + ")")
                if re.search(r"not\s+applicable|applicable:\s*no|failed|false|type\s+(?:clash|mismatch)", s, flags=re.I):
                    notes.append(s.strip())
            ff = {
                "first_failure": {
                    "index": step_idx or 0,
                    "action": act_line,
                    "errors": miss,
                    "notes": notes,
                }
            }
            return False, json.dumps(ff, ensure_ascii=False), out, dt

    return False, None, out, dt


# =========================
# Fast Downward
# =========================

def _extract_cost_from_text(txt: str, actions_len: Optional[int]) -> Optional[int]:
    m_cost = re.search(r"Plan cost:?\s*(\d+)", txt, flags=re.I)
    if m_cost:
        try:
            return int(m_cost.group(1))
        except Exception:
            pass
    return actions_len if actions_len is not None else None


def run_fast_downward(
    fd_entry: str,
    domain: Path,
    problem: Path,
    out_dir: Path,
    timeout_s: int = 120,
    search: str = "astar(lmcut())",
) -> Tuple[Optional[List[str]], Optional[int], str]:
    sample_dir = out_dir.parent
    for plan_path, log_path in [(sample_dir / "plan.txt", sample_dir / "fd.log"), (sample_dir / "fd.plan", sample_dir / "fd.log")]:
        if plan_path.exists():
            actions = plan_lines_from_text(read_text(plan_path))
            cost = _extract_cost_from_text(read_text(log_path), len(actions) if actions else None)
            return (actions or None), cost, (read_text(log_path) if log_path.exists() else "")

    out_dir.mkdir(parents=True, exist_ok=True)
    plan_out = out_dir / "fd.plan"
    log_path = out_dir / "fd_log.txt"

    if plan_out.exists():
        actions = plan_lines_from_text(read_text(plan_out))
        cost = _extract_cost_from_text(read_text(log_path), len(actions) if actions else None)
        return actions or None, cost, read_text(log_path)

    cmd = (["python3", fd_entry] if fd_entry.endswith(".py") else [fd_entry]) + [
        "--plan-file",
        str(plan_out),
        str(domain),
        str(problem),
        "--search",
        search,
    ]

    try:
        cp = subprocess.run(cmd, cwd=out_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
        log = cp.stdout or ""
        write_text(log_path, log)
    except Exception as e:
        err = f"[FD ERROR] {e}"
        write_text(log_path, err)
        return None, None, err

    actions = plan_lines_from_text(read_text(plan_out)) if plan_out.exists() else []
    cost = _extract_cost_from_text(read_text(log_path), len(actions) if actions else None)
    return (actions or None), cost, read_text(log_path)


# =========================
# LLM client
# =========================
class LLMClient:
    def __init__(
        self,
        model: str = "chatgpt-4o-latest",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_completion_tokens: int = 6000,
        timeout: float = 60.0,
        retries: int = 2,
    ) -> None:
        self.model = model
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.timeout = timeout
        self.retries = retries

    @staticmethod
    def _strip(text: str) -> str:
        return re.sub(r"^```[a-zA-Z0-9_-]*\n|\n```$", "", text.strip(), flags=re.MULTILINE)

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        from openai import OpenAI

        def _response_text(resp) -> str:
            try:
                return resp.choices[0].message.content or ""
            except Exception:
                return ""

        def _should_fallback(exc: Exception, bad_param: str) -> bool:
            msg = str(exc).lower()
            return (
                "unsupported parameter" in msg and bad_param.lower() in msg
            ) or (
                "unexpected keyword argument" in msg and bad_param.lower() in msg
            ) or (
                "unknown parameter" in msg and bad_param.lower() in msg
            )

        last = None
        for _ in range(1, self.retries + 2):
            cli = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)

            # Try max_completion_tokens first; fall back to max_tokens
            # if the gateway or older model rejects it.
            try:
                r = cli.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_completion_tokens=self.max_completion_tokens,
                )
                txt = _response_text(r)
                if txt:
                    return txt
                return txt
            except Exception as e:
                last = e
                if not _should_fallback(e, "max_completion_tokens"):
                    time.sleep(0.4)
                    continue

            try:
                r = cli.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_completion_tokens,
                )
                txt = _response_text(r)
                if txt:
                    return txt
                return txt
            except Exception as e:
                last = e
                time.sleep(0.4)

        raise RuntimeError(f"OpenAI call failed after retries: {last}")

    def build_sig_whitelist(self, domain: DomainModel) -> str:
        rows = []
        for nm in sorted(domain.actions.keys()):
            sch = domain.actions[nm]
            sig = f"{sch.name}(" + ", ".join(f"{v}:{t}" for v, t in zip(sch.param_vars, sch.param_types)) + ")"
            rows.append("- " + sig)
        return "\n".join(rows) if rows else "[empty]"

    def plan_initial(
        self,
        use_nl_prompt: bool,
        domain_pddl: str,
        problem_pddl: str,
        domain: DomainModel,
        mapping_hint: str,
        prob_nl: str,
        dom_nl: str,
        hint: str = "",
    ) -> Tuple[List[str], List[str], str]:
        sys_prompt = (
            "You are a classical planner for the domain ROVER.\n"
            "Return a sequence of PDDL action instances that achieves the goal.\n"
            "IMPORTANT: follow the PDDL exactly if NL descriptions and PDDL seem different.\n"
            "Use the exact action names from the whitelist\n"
            "STRICT OUTPUT FORMAT:\n"
            "PDDL ACTIONS:\n(<action> <obj> ...)\n...\n"
            "NL ACTIONS:\n1. ...\n2. ...\n\n"
            "Rules:\n"
            "- Use ONLY actions in the whitelist and EXACT object symbols from :objects.\n"
            "- Respect preconditions/effects and depth progression.\n"
            "- The goal must satisfy the exact PDDL goal literals.\n"
            "- No extra text outside the two sections.\n"
        )
        sig = self.build_sig_whitelist(domain)
        obj_hint = "OBJECT SYMBOLS (use exactly these):\n" + (mapping_hint or "[none]") + "\n\n"
        example = (
            "Examples of action syntax:\n"
            "(navigate rov0 way1 way2)\n"
            "(sample_soil rov0 sto1 way2)\n"
            "(sample_rock rov0 sto1 way2)\n"
            "(drop rov0 sto1)\n"
            "(calibrate rov0 cam1 obj2 way3)\n\n"
        )
        if use_nl_prompt:
            user_prompt = (
                f"HINT: {hint}\n\n"
                "ACTION SIGNATURES (whitelist):\n"
                + sig
                + "\n\n"
                + obj_hint
                + example
                + "DOMAIN (PDDL):\n"
                + domain_pddl
                + "\n\nDOMAIN (NL):\n"
                + dom_nl
                + "\n\nPROBLEM (NL):\n"
                + prob_nl
                + "\n\nPROBLEM (PDDL):\n"
                + problem_pddl
                + "\n"
            )
        else:
            user_prompt = (
                f"HINT: {hint}\n\n"
                "ACTION SIGNATURES (whitelist):\n"
                + sig
                + "\n\n"
                + obj_hint
                + example
                + "DOMAIN (PDDL):\n"
                + domain_pddl
                + "\n\nPROBLEM (PDDL):\n"
                + problem_pddl
                + "\n"
            )
        raw = self._strip(self._chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]))
        pddl, nl = parse_llm_output(raw)
        return pddl, nl, raw

    def plan_repair(
        self,
        use_nl_prompt: bool,
        domain_pddl: str,
        problem_pddl: str,
        domain: DomainModel,
        prefix_locked: List[str],
        suffix_old: List[str],
        schema_errors: Optional[List[SchemaError]],
        val_failure_json: Optional[str],
        mapping_hint: str,
        rec_literals: Optional[List[str]],
        rec_score: Optional[float],
        hint: str = "",
    ) -> Tuple[List[str], List[str], str]:
        sys_prompt = (
            "You repair a ROVER PDDL plan.\n"
            "RULES:\n"
            "1) Use only whitelisted actions.\n"
            "2) Keep edits minimal; DO NOT modify the locked prefix.\n"
            "3) Use EXACT object symbols from :objects.\n"
            "4) Respect the domain's preconditions/effects and depth progression.\n"
            "5) Follow the PDDL exactly if NL text conflicts with PDDL.\n"
            "Output EXACTLY:\n"
            "PDDL ACTIONS:\n(<action> ...)\n...\n"
            "NL ACTIONS:\n1. ...\n2. ...\n"
        )
        sig = self.build_sig_whitelist(domain)
        parts = [f"HINT: {hint}", "\nACTION SIGNATURES:\n" + sig]
        if mapping_hint:
            parts += ["\nOBJECT SYMBOLS (use exactly these):", mapping_hint]
        if prefix_locked:
            parts += ["\nLOCKED PREFIX:"] + [f"{i + 1}. {a}" for i, a in enumerate(prefix_locked)]
        if suffix_old:
            parts += ["\nCURRENT SUFFIX:"] + [f"{i + 1}. {a}" for i, a in enumerate(suffix_old)]
        if schema_errors:
            parts += ["\nSCHEMA ERRORS:", dump_schema_errors(schema_errors)]
        if val_failure_json:
            parts += ["\nVAL FAILURE:", val_failure_json]
        if rec_literals is not None:
            parts += [
                "\nRECOGNIZER (evidence):",
                json.dumps({"recognized_goal_literals": rec_literals, "best_score": rec_score}, ensure_ascii=False, indent=2),
            ]
        parts += ["\nDOMAIN (PDDL):\n" + domain_pddl, "\nPROBLEM (PDDL):\n" + problem_pddl]
        raw = self._strip(self._chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": "\n".join(parts)}]))
        pddl, nl = parse_llm_output(raw)
        return pddl, nl, raw


def parse_llm_output(text: str) -> Tuple[List[str], List[str]]:
    t = text.replace("\r\n", "\n")
    m1 = re.search(r"^PDDL\s*ACTIONS\s*:\s*\n", t, flags=re.I | re.M)
    m2 = re.search(r"^NL\s*ACTIONS\s*:\s*\n", t, flags=re.I | re.M)
    if not m1 or not m2 or m2.start() <= m1.start():
        raise ValueError("Cannot find 'PDDL ACTIONS:' and 'NL ACTIONS:' sections.")
    pddl_block = t[m1.end(): m2.start()]
    nl_block = t[m2.end():]
    pddl_lines = plan_lines_from_text(pddl_block)
    nl_lines = [ln.strip() for ln in nl_block.split("\n") if ln.strip()]
    return pddl_lines, nl_lines


# =========================
# Evaluation
# =========================

def classify(actions_ours: List[str], actions_fd: List[str], fd_cost: Optional[int], val_valid: bool, val_value_text: str) -> Tuple[str, Optional[int]]:
    if actions_ours and actions_fd and actions_ours == actions_fd:
        return "optimal", len(actions_ours)
    if not val_valid:
        return "invalid", None
    my_cost = None
    m = re.search(r"Final value:\s*([0-9]+)", val_value_text or "")
    if m:
        try:
            my_cost = int(m.group(1))
        except Exception:
            my_cost = None
    if my_cost is None:
        my_cost = len(actions_ours)
    if fd_cost is not None and my_cost == fd_cost:
        return "optimal", my_cost
    return "satisficing", my_cost


# =========================
# Sample discovery & stratified selection
# =========================

def find_samples_recursively(root: Path) -> List[Path]:
    cands: List[Path] = []
    for p in root.rglob("*"):
        if p.is_dir() and (p / "domain.pddl").exists() and (p / "problem.pddl").exists():
            cands.append(p)
    return sorted(set(cands), key=lambda x: (len(str(x)), str(x)))


def run_fd_cost_positive(fd_entry: str, sdir: Path, fd_timeout: int, fd_search: str) -> Optional[int]:
    actions, cost, _ = run_fast_downward(fd_entry, sdir / "domain.pddl", sdir / "problem.pddl", sdir / "fd_cache_select", timeout_s=fd_timeout, search=fd_search)
    if cost is None or cost <= 0:
        return None
    return cost


def stratified_pick_valid_100(root: Path, easy_quota: int, hard_quota: int, fd_entry: str, fd_timeout: int, fd_search: str) -> List[Path]:
    easy_root = root / "easy"
    hard_root = root / "hard"
    easy_dirs = sorted([p for p in easy_root.iterdir() if p.is_dir()], key=lambda x: str(x)) if easy_root.exists() else []
    hard_dirs = sorted([p for p in hard_root.iterdir() if p.is_dir()], key=lambda x: str(x)) if hard_root.exists() else []
    picked: List[Path] = []

    for sd in easy_dirs:
        if len([p for p in picked if "/easy/" in (str(p) + "/")]) >= easy_quota:
            break
        try:
            if run_fd_cost_positive(fd_entry, sd, fd_timeout, fd_search) is not None:
                picked.append(sd)
        except Exception:
            continue

    for sd in hard_dirs:
        if len([p for p in picked if "/hard/" in (str(p) + "/")]) >= hard_quota:
            break
        try:
            if run_fd_cost_positive(fd_entry, sd, fd_timeout, fd_search) is not None:
                picked.append(sd)
        except Exception:
            continue

    easy_kept = [p for p in picked if "/easy/" in (str(p) + "/")][:easy_quota]
    hard_kept = [p for p in picked if "/hard/" in (str(p) + "/")][:hard_quota]
    return easy_kept + hard_kept


# =========================
# Single sample experiment
# =========================

def run_one_experiment_on_sample(
    sample_dir: Path,
    *,
    use_nl_prompt: bool,
    stop_when: str,
    max_tokens: int,
    llm_model: str,
    base_url: Optional[str],
    validate_cmd: str,
    val_timeout: int,
    max_rounds: int,
    retries: int,
    fd_actions: Optional[List[str]],
    fd_cost: Optional[int],
    recognizer_jar: Optional[Path],
    use_recognizer_each_round: bool,
) -> Dict:
    domain_pddl = sample_dir / "domain.pddl"
    problem_pddl = sample_dir / "problem.pddl"
    domain_nl = sample_dir / "domain.nl"
    problem_nl = sample_dir / "problem.nl"

    tagP = "POn" if use_nl_prompt else "POff"
    tagS = "S" + stop_when
    tagT = f"T{max_tokens}"
    work = sample_dir / f"work_{tagP}_{tagS}_{tagT}"
    work.mkdir(exist_ok=True)

    domain_txt = read_text(domain_pddl)
    problem_txt = read_text(problem_pddl)
    dom_nl = read_text(domain_nl)
    prob_nl = read_text(problem_nl)

    actions = parse_actions(domain_txt)
    parents, roots = parse_types(domain_txt)
    preds = parse_predicates(domain_txt)
    domain_model = DomainModel(parents, roots, actions, preds)

    prob_objs = parse_problem_objects(problem_txt)
    mapping = "\n".join(sorted(prob_objs.obj_type.keys(), key=str.lower))

    llm = LLMClient(model=llm_model, base_url=base_url, max_completion_tokens=max_tokens, retries=retries)

    t_llm_first_0 = time.time()
    try:
        pddl_actions, nl_actions, raw_first = llm.plan_initial(use_nl_prompt, domain_txt, problem_txt, domain_model, mapping, prob_nl, dom_nl, hint="")
        write_text(work / "actions_first_raw.txt", raw_first + ("" if raw_first.endswith("\n") else "\n"))
        write_text(work / "actions_first_nl.txt", "\n".join(nl_actions) + "\n")
        write_text(work / "actions_first_pddl.txt", "\n".join(pddl_actions) + "\n")
    except Exception as e:
        write_text(work / "fatal_error.txt", f"plan_initial failed: {e}\n{traceback.format_exc()}")
        return {"ok": False, "error": f"plan_initial: {e}", "sample": sample_dir.name, "work": str(work)}
    t_llm_first_1 = time.time()
    time_llm_first = t_llm_first_1 - t_llm_first_0
    first_plan = pddl_actions[:]

    errs_first = schema_check(first_plan, domain_model, prob_objs)
    if errs_first:
        write_text(work / "schema_errors_first.json", dump_schema_errors(errs_first))

    first_plan_file = work / "first.plan"
    write_plan_lines(first_plan, first_plan_file)
    ok_first, ff_json_first, val_log_first, time_val_first = run_validate(validate_cmd, domain_pddl, problem_pddl, first_plan_file, timeout_s=val_timeout)
    write_text(work / "val_first.log", headtail(val_log_first))

    tpl_problem_path = work / "problem_template.pddl"
    real_goal_path = work / "real-goal.dat"
    real_lits: List[str] = []
    sample_hyps_path = sample_dir / "hyps.dat"
    work_hyps_path = work / "hyps.dat"

    if use_recognizer_each_round and recognizer_jar and recognizer_jar.exists():
        try:
            tpl_problem_path, real_goal_path, real_lits = ensure_template_and_real_goal(problem_pddl, work)
            if sample_hyps_path.exists() and sample_hyps_path.stat().st_size > 0:
                write_text(work_hyps_path, read_text(sample_hyps_path))
            elif real_lits:
                write_text(work_hyps_path, literals_to_line(real_lits) + "\n")
        except Exception as e:
            write_text(work / "recognizer_prepare_error.txt", f"{e}\n")

    infra_reason = None
    if ff_json_first:
        try:
            j = json.loads(ff_json_first)
            if isinstance(j, dict) and "infra_error" in j:
                infra_reason = j["infra_error"]
        except Exception:
            pass
    if infra_reason:
        meta = {
            "rounds": 0,
            "stop_when": stop_when,
            "fd_cost": fd_cost,
            "infra_error": infra_reason,
            "time_llm_first": time_llm_first,
            "time_val_first": time_val_first,
            "time_llm_repairs_total": 0.0,
            "time_val_repairs_total": 0.0,
            "time_repairs_round_avg": 0.0,
            "time_total_sample": time_llm_first + time_val_first,
        }
        write_text(work / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
        return {
            "ok": True,
            "sample": sample_dir.name,
            "work": str(work),
            "use_nl_prompt": use_nl_prompt,
            "stop_when": stop_when,
            "tokens": max_tokens,
            "infra_error": infra_reason,
            "timing": meta,
            "first": {"tier": "infra", "valid": False, "cost": None, "len": len(first_plan), "identical_to_fd": False},
            "final": {"tier": "infra", "valid": False, "cost": None, "len": len(first_plan), "identical_to_fd": False},
        }

    def is_optimal_now(plan_lines: List[str], fd_cost_val: Optional[int], val_log: str) -> bool:
        if not fd_cost_val:
            return False
        m = re.search(r"Final value:\s*([0-9]+)", val_log)
        if m:
            try:
                return int(m.group(1)) == fd_cost_val
            except Exception:
                pass
        return len(plan_lines) == fd_cost_val

    stop_now = False
    if ok_first and (stop_when == "valid" or (stop_when == "optimal" and is_optimal_now(first_plan, fd_cost, val_log_first))):
        stop_now = True

    current_plan = first_plan[:]
    rounds = 0
    last_val_log = val_log_first
    last_ff_json = ff_json_first

    if use_recognizer_each_round and recognizer_jar and recognizer_jar.exists():
        write_text(work / "obs.dat", "\n".join(current_plan) + "\n")
        if not work_hyps_path.exists() and real_lits:
            write_text(work_hyps_path, literals_to_line(real_lits) + "\n")

    time_llm_repairs_total = 0.0
    time_val_repairs_total = 0.0
    time_repairs_total = 0.0

    while not stop_now and rounds < max_rounds:
        rounds += 1

        errs_now = schema_check(current_plan, domain_model, prob_objs)
        if errs_now:
            write_text(work / f"schema_errors_round_{rounds}.json", dump_schema_errors(errs_now))

        rec_literals: Optional[List[str]] = None
        rec_score: Optional[float] = None
        if use_recognizer_each_round and recognizer_jar and recognizer_jar.exists() and tpl_problem_path.exists() and real_goal_path.exists():
            try:
                write_text(work / "obs.dat", "\n".join(current_plan) + "\n")
                out, err = run_recognizer(recognizer_jar, domain_pddl, tpl_problem_path, work_hyps_path, work / "obs.dat", real_goal_path, threshold="0.0")
                write_text(work / f"recg_round_{rounds}.txt", headtail(out + ("\n[stderr]\n" + err if err else "")))
                rec_literals = parse_recognized_literals(out)
                rec_score = parse_best_score(out)
            except Exception as e:
                write_text(work / f"recg_round_{rounds}_error.txt", str(e))

        k = 1
        if last_ff_json:
            try:
                jd = json.loads(last_ff_json)
                k = max(1, int(jd.get("first_failure", {}).get("index", 1)))
            except Exception:
                k = 1
        prefix = current_plan[: k - 1]
        suffix = current_plan[k - 1 :]

        t0 = time.time()
        try:
            new_pddl, new_nl, raw = llm.plan_repair(
                use_nl_prompt,
                domain_txt,
                problem_txt,
                domain_model,
                prefix_locked=prefix,
                suffix_old=suffix,
                schema_errors=errs_now if errs_now else None,
                val_failure_json=last_ff_json,
                mapping_hint=mapping,
                rec_literals=rec_literals,
                rec_score=rec_score,
                hint="",
            )
            write_text(work / f"actions_repair_round_{rounds}.txt", raw + ("" if raw.endswith("\n") else "\n"))
            write_text(work / f"actions_repair_round_{rounds}_nl.txt", "\n".join(new_nl) + "\n")
            current_plan = new_pddl[:]
        except Exception as e:
            write_text(work / f"fatal_repair_round_{rounds}.txt", f"repair failed: {e}\n{traceback.format_exc()}")
            break
        t1 = time.time()
        time_llm_repairs_total += t1 - t0

        plan_file = work / f"tmp_round_{rounds}.plan"
        write_plan_lines(current_plan, plan_file)
        ok_now, ff_json_now, val_log_now, dt_val = run_validate(validate_cmd, domain_pddl, problem_pddl, plan_file, timeout_s=val_timeout)
        write_text(work / f"val_round_{rounds}.log", headtail(val_log_now))
        time_val_repairs_total += dt_val
        time_repairs_total += (t1 - t0) + dt_val

        last_val_log = val_log_now
        last_ff_json = ff_json_now

        if ff_json_now:
            try:
                j = json.loads(ff_json_now)
                if isinstance(j, dict) and "infra_error" in j:
                    infra_reason = j["infra_error"]
                    break
            except Exception:
                pass

        if ok_now and (stop_when == "valid" or (stop_when == "optimal" and is_optimal_now(current_plan, fd_cost, val_log_now))):
            break

        if use_recognizer_each_round and recognizer_jar and recognizer_jar.exists():
            write_text(work / "obs.dat", "\n".join(current_plan) + "\n")

    time_repairs_round_avg = (time_repairs_total / rounds) if rounds > 0 else 0.0

    meta = {
        "rounds": rounds,
        "stop_when": stop_when,
        "fd_cost": fd_cost,
        "time_llm_first": time_llm_first,
        "time_val_first": time_val_first,
        "time_llm_repairs_total": time_llm_repairs_total,
        "time_val_repairs_total": time_val_repairs_total,
        "time_repairs_round_avg": time_repairs_round_avg,
        "time_total_sample": time_llm_first + time_val_first + time_llm_repairs_total + time_val_repairs_total,
    }
    if infra_reason:
        meta["infra_error"] = infra_reason

    write_text(work / "final_action.dat", "\n".join(current_plan) + "\n")
    write_text(work / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2))

    actions_fd = fd_actions or []
    first_actions = plan_lines_from_text(read_text(work / "first.plan"))
    final_actions = plan_lines_from_text(read_text(work / "final_action.dat"))

    if infra_reason:
        return {
            "ok": True,
            "sample": sample_dir.name,
            "work": str(work),
            "use_nl_prompt": use_nl_prompt,
            "stop_when": stop_when,
            "tokens": max_tokens,
            "infra_error": infra_reason,
            "timing": meta,
            "first": {"tier": "infra", "valid": False, "cost": None, "len": len(first_actions), "identical_to_fd": False},
            "final": {"tier": "infra", "valid": False, "cost": None, "len": len(final_actions), "identical_to_fd": False},
        }

    first_tier, first_cost = classify(first_actions, actions_fd, fd_cost, ok_first, read_text(work / "val_first.log"))
    final_tier, final_cost = classify(final_actions, actions_fd, fd_cost, ("Plan valid" in last_val_log), last_val_log)

    return {
        "ok": True,
        "sample": sample_dir.name,
        "work": str(work),
        "use_nl_prompt": use_nl_prompt,
        "stop_when": stop_when,
        "tokens": max_tokens,
        "timing": meta,
        "first": {
            "tier": first_tier,
            "valid": ok_first,
            "cost": first_cost,
            "len": len(first_actions),
            "identical_to_fd": bool(actions_fd and first_actions == actions_fd),
        },
        "final": {
            "tier": final_tier,
            "valid": ("Plan valid" in last_val_log),
            "cost": final_cost,
            "len": len(final_actions),
            "identical_to_fd": bool(actions_fd and final_actions == actions_fd),
        },
    }


# =========================
# Main
# =========================

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run ORGANIC_SYNTHESIS experiments with VAL/schema/recognizer feedback (recursive sample discovery + stratified selection).")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default="chatgpt-4o-latest")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--validate-cmd", default=os.environ.get("VALIDATE_CMD", "validate"))
    ap.add_argument("--val-timeout", type=int, default=360)
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--fd-mode", choices=["attempt", "skip", "require"], default="attempt")
    ap.add_argument("--fd-entry", default=os.environ.get("FD_ENTRY", "fast-downward.py"))
    ap.add_argument("--fd-timeout", type=int, default=360)
    ap.add_argument("--fd-search", default="astar(lmcut())")
    ap.add_argument("--recognizer-jar", default=None, help="Path to goalrecognizer jar (optional)")
    ap.add_argument("--use-recognizer-each-round", action="store_true")
    ap.add_argument("--tokens-grid", default="1024,2048,4096")
    ap.add_argument("--prompts", default=None, help="POn, POff (aliases: on/off,true/false,1/0)")
    ap.add_argument("--stops", default=None, help="valid, optimal")
    ap.add_argument("--select-mode", choices=["all", "stratified"], default="all")
    ap.add_argument("--easy-quota", type=int, default=70)
    ap.add_argument("--hard-quota", type=int, default=30)
    ap.add_argument("--emit-selected", default=None, help="write selected sample dirs (one per line)")
    ap.add_argument("--exit-after-select", action="store_true")
    ap.add_argument("--selected-list", default=None, help="read sample dirs from this file instead of searching/stratifying")
    args = ap.parse_args()

    try:
        subprocess.run([args.validate_cmd, "-h"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception as e:
        print(f"[FATAL] validate not runnable: {args.validate_cmd}\n{e}")
        sys.exit(2)

    root = Path(args.dataset_root).resolve()

    if args.selected_list:
        with open(args.selected_list, "r", encoding="utf-8") as f:
            samples_all = [Path(x.strip()) for x in f if x.strip()]
    elif args.select_mode == "stratified":
        samples_all = stratified_pick_valid_100(root, args.easy_quota, args.hard_quota, args.fd_entry, args.fd_timeout, args.fd_search)
    else:
        samples_all = find_samples_recursively(root)

    samples = samples_all if args.limit is None else samples_all[: args.limit]

    if args.emit_selected:
        outp = Path(args.emit_selected).resolve()
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w", encoding="utf-8") as f:
            for p in samples:
                f.write(str(p) + "\n")
        print(f"[WROTE] selected list -> {outp}")
        if args.exit_after_select:
            return

    exp_summ_dir = root / "exp_summaries"
    exp_summ_dir.mkdir(parents=True, exist_ok=True)
    overall_jsonl = root / "overall_results.jsonl"
    if overall_jsonl.exists():
        overall_jsonl.unlink()

    improvement_rows: List[str] = []
    improvement_rows.append(
        ",".join(
            [
                "prompt",
                "stop_when",
                "tokens",
                "n_total",
                "n_infra_skipped",
                "n_eval",
                "first_invalid",
                "first_satisficing",
                "first_optimal",
                "final_invalid",
                "final_satisficing",
                "final_optimal",
                "success_rate_first",
                "success_rate_final",
                "optimal_rate_first",
                "optimal_rate_final",
                "improved_any",
                "improved_to_valid",
                "improved_to_optimal",
                "regressed_any",
                "unchanged",
            ]
        )
    )

    timing_rows: List[str] = []
    timing_rows.append(
        ",".join(
            [
                "prompt",
                "stop_when",
                "tokens",
                "n_eval",
                "avg_total",
                "med_total",
                "min_total",
                "max_total",
                "avg_llm_first",
                "avg_val_first",
                "avg_llm_repairs",
                "avg_val_repairs",
                "avg_round_avg",
            ]
        )
    )

    token_list = [int(x) for x in args.tokens_grid.split(",") if x.strip().isdigit()]

    def _parse_prompts(s: Optional[str]) -> List[bool]:
        if not s:
            return [True, False]
        want = {x.strip().lower() for x in s.split(",") if x.strip()}
        out: List[bool] = []
        if any(x in want for x in ("pon", "on", "true", "1")):
            out.append(True)
        if any(x in want for x in ("poff", "off", "false", "0")):
            out.append(False)
        return out or [True, False]

    def _parse_stops(s: Optional[str]) -> List[str]:
        allv = ["valid", "optimal"]
        if not s:
            return allv
        want = {x.strip().lower() for x in s.split(",") if x.strip()}
        out = [x for x in allv if x in want]
        return out or allv

    prompt_settings = _parse_prompts(args.prompts)
    stop_settings = _parse_stops(args.stops)
    recognizer_jar = Path(args.recognizer_jar).resolve() if args.recognizer_jar else None

    fd_cache: Dict[str, Tuple[List[str], Optional[int]]] = {}
    for sd in samples:
        actions_fd: Optional[List[str]] = []
        fd_cost: Optional[int] = None
        if args.fd_mode != "skip":
            actions_fd, fd_cost, _ = run_fast_downward(args.fd_entry, sd / "domain.pddl", sd / "problem.pddl", sd / "fd_cache", timeout_s=args.fd_timeout, search=args.fd_search)
            if not actions_fd:
                actions_fd = []
            if args.fd_mode == "require" and not actions_fd:
                print(f"[WARN] FD required but failed for {sd.name}; this sample will be skipped in require-mode runs.")
        fd_cache[sd.name] = (actions_fd or [], fd_cost)

    results_by_group: Dict[Tuple[str, str, int], List[Dict]] = defaultdict(list)
    rank = {"invalid": 0, "satisficing": 1, "optimal": 2}

    for use_nl in prompt_settings:
        for stop_when in stop_settings:
            for tk in token_list:
                key = ("POn" if use_nl else "POff", stop_when, tk)
                print(f"\n=== Running group {key} ===")
                group_t_all: List[float] = []
                group_t_llm_first: List[float] = []
                group_t_val_first: List[float] = []
                group_t_llm_repairs: List[float] = []
                group_t_val_repairs: List[float] = []
                group_t_round_avg: List[float] = []

                cost_bucket_total = Counter()
                cost_bucket_fin_satis = Counter()
                cost_bucket_fin_opt = Counter()

                for sd in samples:
                    actions_fd, fd_cost = fd_cache.get(sd.name, ([], None))
                    if args.fd_mode == "require" and not actions_fd:
                        continue
                    try:
                        rec = run_one_experiment_on_sample(
                            sd,
                            use_nl_prompt=use_nl,
                            stop_when=stop_when,
                            max_tokens=tk,
                            llm_model=args.model,
                            base_url=args.base_url,
                            validate_cmd=args.validate_cmd,
                            val_timeout=args.val_timeout,
                            max_rounds=args.max_rounds,
                            retries=args.retries,
                            fd_actions=actions_fd,
                            fd_cost=fd_cost,
                            recognizer_jar=recognizer_jar,
                            use_recognizer_each_round=args.use_recognizer_each_round,
                        )
                    except Exception as e:
                        rec = {"ok": False, "sample": sd.name, "error": str(e)}
                    results_by_group[key].append(rec)
                    with overall_jsonl.open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {"group": {"prompt": "POn" if use_nl else "POff", "stop": stop_when, "tokens": tk}, "record": rec},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                    if rec.get("ok") and not rec.get("infra_error") and "timing" in rec:
                        tm = rec["timing"]
                        group_t_all.append(float(tm.get("time_total_sample", 0.0)))
                        group_t_llm_first.append(float(tm.get("time_llm_first", 0.0)))
                        group_t_val_first.append(float(tm.get("time_val_first", 0.0)))
                        group_t_llm_repairs.append(float(tm.get("time_llm_repairs_total", 0.0)))
                        group_t_val_repairs.append(float(tm.get("time_val_repairs_total", 0.0)))
                        group_t_round_avg.append(float(tm.get("time_repairs_round_avg", 0.0)))

                    if rec.get("ok") and not rec.get("infra_error") and fd_cost is not None:
                        cost_bucket_total[fd_cost] += 1
                        final_tier = rec["final"]["tier"]
                        if final_tier == "satisficing":
                            cost_bucket_fin_satis[fd_cost] += 1
                        elif final_tier == "optimal":
                            cost_bucket_fin_opt[fd_cost] += 1

                out_lines: List[str] = []
                out_lines.append("===== Group Summary =====")
                out_lines.append(f"group: prompt={'On' if use_nl else 'Off'}, stop_when={stop_when}, tokens={tk}")
                out_lines.append(f"samples: {len(results_by_group[key])}")

                cm = Counter()
                tiers_final: List[str] = []
                ok_cnt = 0
                infra_skipped = 0

                first_counts = Counter()
                final_counts = Counter()
                improved_any = 0
                improved_to_valid = 0
                improved_to_optimal = 0
                regressed_any = 0
                unchanged = 0

                for r in results_by_group[key]:
                    if not r.get("ok"):
                        continue
                    if r.get("infra_error"):
                        infra_skipped += 1
                        continue
                    f1 = r["first"]["tier"]
                    f2 = r["final"]["tier"]
                    if f1 not in rank or f2 not in rank:
                        continue
                    ok_cnt += 1
                    cm[(f1, f2)] += 1
                    tiers_final.append(f2)
                    first_counts[f1] += 1
                    final_counts[f2] += 1
                    r1, r2 = rank[f1], rank[f2]
                    if r2 > r1:
                        improved_any += 1
                        if f1 == "invalid" and f2 in ("satisficing", "optimal"):
                            improved_to_valid += 1
                        if f2 == "optimal" and f1 != "optimal":
                            improved_to_optimal += 1
                    elif r2 < r1:
                        regressed_any += 1
                    else:
                        unchanged += 1

                def ratio(lst: Iterable[str], v: str) -> float:
                    vals = list(lst)
                    n = len(vals)
                    return (sum(1 for x in vals if x == v) / n) if n else 0.0

                out_lines.append(f"evaluated(ok, infra-skipped excluded): {ok_cnt}")
                out_lines.append(f"infra-skipped: {infra_skipped}")
                out_lines.append(f"success(valid): {ratio(tiers_final, 'satisficing') + ratio(tiers_final, 'optimal'):.3f}")
                out_lines.append(f"optimal:        {ratio(tiers_final, 'optimal'):.3f}")
                out_lines.append("")
                out_lines.append("Confusion Matrix (first -> final):")
                order = ["invalid", "satisficing", "optimal"]
                header = " " * 14 + "  ".join([f"{b:^12s}" for b in order])
                out_lines.append(header)
                for a in order:
                    row = [f"{cm.get((a, b), 0):^12d}" for b in order]
                    out_lines.append(f"{a:12s} | " + "  ".join(row))

                def _fmt_stats(arr: List[float]) -> Tuple[str, str, str, str, str]:
                    if not arr:
                        return ("0.000", "0.000", "0.000", "0.000", "0")
                    return (
                        f"{(sum(arr) / len(arr)):.3f}",
                        f"{statistics.median(arr):.3f}",
                        f"{min(arr):.3f}",
                        f"{max(arr):.3f}",
                        str(len(arr)),
                    )

                avg_total, med_total, min_total, max_total, n_t = _fmt_stats(group_t_all)
                avg_llm_first, _, _, _, _ = _fmt_stats(group_t_llm_first)
                avg_val_first, _, _, _, _ = _fmt_stats(group_t_val_first)
                avg_llm_rep, _, _, _, _ = _fmt_stats(group_t_llm_repairs)
                avg_val_rep, _, _, _, _ = _fmt_stats(group_t_val_repairs)
                avg_round_avg, _, _, _, _ = _fmt_stats(group_t_round_avg)

                out_lines.append("")
                out_lines.append("Timing (seconds) over evaluated samples:")
                out_lines.append(f"  N (timed)             : {n_t}")
                out_lines.append(f"  total     avg/med/min/max : {avg_total}/{med_total}/{min_total}/{max_total}")
                out_lines.append(f"  llm_first avg         : {avg_llm_first}")
                out_lines.append(f"  val_first avg         : {avg_val_first}")
                out_lines.append(f"  llm_repairs avg       : {avg_llm_rep}")
                out_lines.append(f"  val_repairs avg       : {avg_val_rep}")
                out_lines.append(f"  round_avg avg         : {avg_round_avg}")

                out_lines.append("")
                out_lines.append("Success by FD plan cost (final tiers; rates over evaluated samples with known cost):")
                if sum(cost_bucket_total.values()) == 0:
                    out_lines.append("  [no cost info]")
                else:
                    for c in sorted(cost_bucket_total.keys()):
                        tot = cost_bucket_total[c]
                        sf = cost_bucket_fin_satis[c]
                        op = cost_bucket_fin_opt[c]
                        valid = sf + op
                        out_lines.append(f"  cost={c:>3d}  N={tot:<4d}  valid={(valid / tot):.3f}  satis={(sf / tot):.3f}  optimal={(op / tot):.3f}")

                out_path = exp_summ_dir / f"summary_{key[0]}_{key[1]}_{key[2]}.txt"
                write_text(out_path, "\n".join(out_lines) + "\n")
                print("\n".join(out_lines))
                print(f"[WROTE] {out_path}")

                n_total = len(results_by_group[key])
                n_eval = ok_cnt
                first_invalid = first_counts.get("invalid", 0)
                first_satisficing = first_counts.get("satisficing", 0)
                first_optimal = first_counts.get("optimal", 0)
                final_invalid = final_counts.get("invalid", 0)
                final_satisficing = final_counts.get("satisficing", 0)
                final_optimal = final_counts.get("optimal", 0)
                success_rate_first = (first_satisficing + first_optimal) / n_eval if n_eval else 0.0
                success_rate_final = (final_satisficing + final_optimal) / n_eval if n_eval else 0.0
                optimal_rate_first = first_optimal / n_eval if n_eval else 0.0
                optimal_rate_final = final_optimal / n_eval if n_eval else 0.0

                improvement_rows.append(
                    ",".join(
                        [
                            key[0],
                            key[1],
                            str(key[2]),
                            str(n_total),
                            str(infra_skipped),
                            str(n_eval),
                            str(first_invalid),
                            str(first_satisficing),
                            str(first_optimal),
                            str(final_invalid),
                            str(final_satisficing),
                            str(final_optimal),
                            f"{success_rate_first:.3f}",
                            f"{success_rate_final:.3f}",
                            f"{optimal_rate_first:.3f}",
                            f"{optimal_rate_final:.3f}",
                            str(improved_any),
                            str(improved_to_valid),
                            str(improved_to_optimal),
                            str(regressed_any),
                            str(unchanged),
                        ]
                    )
                )

                timing_rows.append(
                    ",".join(
                        [
                            key[0],
                            key[1],
                            str(key[2]),
                            str(len(group_t_all)),
                            avg_total,
                            med_total,
                            min_total,
                            max_total,
                            avg_llm_first,
                            avg_val_first,
                            avg_llm_rep,
                            avg_val_rep,
                            avg_round_avg,
                        ]
                    )
                )

    overall_lines = ["===== Overall Summary (filtered groups) ====="]

    def ratio2(xs: Iterable[str], v: str) -> float:
        vals = list(xs)
        n = len(vals)
        return (sum(1 for x in vals if x == v) / n) if n else 0.0

    for key in sorted(results_by_group.keys(), key=lambda k: (k[0], k[1], k[2])):
        lst = results_by_group[key]
        tiers_final = [r["final"]["tier"] for r in lst if r.get("ok") and not r.get("infra_error")]
        ok_cnt = sum(1 for r in lst if r.get("ok") and not r.get("infra_error"))
        infra_skipped = sum(1 for r in lst if r.get("ok") and r.get("infra_error"))
        overall_lines.append(
            f"{key}: N={len(lst)}, ok(excl. infra)={ok_cnt}, infra-skipped={infra_skipped}, success={(ratio2(tiers_final, 'satisficing') + ratio2(tiers_final, 'optimal')) if tiers_final else 0.0:.3f}, optimal={ratio2(tiers_final, 'optimal') if tiers_final else 0.0:.3f}"
        )
    write_text(root / "overall_summary.txt", "\n".join(overall_lines) + "\n")
    print("\n".join(overall_lines))
    print(f"[WROTE] {root / 'overall_summary.txt'}")

    csv_path1 = root / "overall_improvements.csv"
    write_text(csv_path1, "\n".join(improvement_rows) + "\n")
    print(f"[WROTE] {csv_path1}")

    csv_path2 = root / "overall_timings.csv"
    write_text(csv_path2, "\n".join(timing_rows) + "\n")
    print(f"[WROTE] {csv_path2}")


if __name__ == "__main__":
    main()
