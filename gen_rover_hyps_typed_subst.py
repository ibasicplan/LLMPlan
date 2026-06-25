#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" 
Generate goal hypotheses for the ROVER domain via type-safe object-name substitution.
Reads problem.pddl from <sample-dir>, writes hyps.dat with the real goal on line 1
followed by random same-type permutations of object names (predicates and arities stay unchanged).
Supports both positive and negated literals.  
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


def write_text(p: Path, s: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")


def strip_pddl_comments(text: str) -> str:
    return re.sub(r";[^\n\r]*", "", text)


def norm_spaces(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    return s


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


def extract_section_block(problem_text: str, section_name: str) -> Optional[str]:
    text = strip_pddl_comments(problem_text)
    m = re.search(r"\(\s*:\s*" + re.escape(section_name) + r"\b", text, flags=re.I)
    if not m:
        return None
    blk = find_balanced_from(text, m.start())
    if not blk:
        return None
    return text[blk[0]:blk[1]]


def extract_goal_inner(problem_text: str) -> Optional[str]:
    goal_blk = extract_section_block(problem_text, "goal")
    if not goal_blk:
        return None
    m = re.match(r"\(\s*:\s*goal\b(.*)\)\s*$", goal_blk, flags=re.I | re.S)
    if not m:
        return None
    return m.group(1).strip()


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


def extract_goal_literals(problem_text: str) -> List[str]:
    inner = extract_goal_inner(problem_text)
    if not inner:
        return []
    inner = norm_spaces(inner)
    m = re.match(r"^\(\s*and\b(.*)\)\s*$", inner, flags=re.I | re.S)
    if m:
        body = m.group(1).strip()
        return [norm_spaces(x) for x in split_top_level_exprs(body)]
    if inner.startswith("("):
        return [norm_spaces(inner)]
    return []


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


def render_literal(is_neg: bool, pred: str, args: List[str]) -> str:
    atom = "(" + pred + (" " + " ".join(args) if args else "") + ")"
    return f"(not {atom})" if is_neg else atom


def parse_objects_typed(problem_txt: str) -> Dict[str, str]:
    text = strip_pddl_comments(problem_txt)
    blk = extract_section_block(text, "objects")
    if not blk:
        return {}
    m = re.match(r"\(\s*:\s*objects\b(.*)\)\s*$", blk, flags=re.I | re.S)
    if not m:
        return {}
    body = m.group(1).replace("\n", " ").strip()
    toks = body.split()

    obj_type: Dict[str, str] = {}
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
                buf = []
            i += 2
        else:
            if re.fullmatch(r"[A-Za-z0-9_.-]+", tok):
                buf.append(tok)
            i += 1

    for o in buf:
        if re.fullmatch(r"[A-Za-z0-9_.-]+", o):
            obj_type[o] = "object"
    return obj_type


def literals_to_line(lits: List[str]) -> str:
    return ", ".join(lits)


def apply_subst_typed(lits: List[str], mapping: Dict[str, str], objset: Set[str]) -> List[str]:
    out: List[str] = []
    for lit in lits:
        is_neg, pred, args = parse_literal(lit)
        new_args = [mapping.get(x, x) if x in objset else x for x in args]
        out.append(render_literal(is_neg, pred, new_args))
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Generate goal hypotheses for Satellite by type-safe object-name substitution."
    )
    ap.add_argument("--sample-dir", required=True, help="Sample directory containing problem.pddl")
    ap.add_argument("--out", default="hyps.dat", help="Output filename or absolute path (relative writes under sample-dir)")
    ap.add_argument("--max-n", type=int, default=6, help="Total hypotheses including real goal")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--allow-identity", action="store_true", help="Allow identity permutation")
    args = ap.parse_args()

    sample = Path(args.sample_dir).resolve()
    prob_pddl = sample / "problem.pddl"
    if not prob_pddl.exists():
        print(f"[FATAL] problem.pddl not found: {prob_pddl}", file=sys.stderr)
        sys.exit(2)

    prob_txt = read_text(prob_pddl)
    real_lits = extract_goal_literals(prob_txt)
    if not real_lits:
        print(f"[FATAL] cannot extract goal literals from {prob_pddl}", file=sys.stderr)
        sys.exit(2)

    obj2type = parse_objects_typed(prob_txt)
    if not obj2type:
        print(f"[FATAL] cannot parse typed :objects from {prob_pddl}", file=sys.stderr)
        sys.exit(2)

    type2objs: Dict[str, List[str]] = {}
    for obj, typ in obj2type.items():
        type2objs.setdefault(typ, []).append(obj)
    for typ in type2objs:
        seen = set()
        uniq: List[str] = []
        for x in type2objs[typ]:
            if x not in seen:
                seen.add(x)
                uniq.append(x)
        type2objs[typ] = uniq

    outp = Path(args.out)
    if not outp.is_absolute():
        outp = sample / outp

    random.seed(args.seed)
    objset = set(obj2type.keys())

    lines: List[str] = [literals_to_line(real_lits)]
    seen_lines: Set[str] = {lines[0]}

    max_tries = 8000
    tries = 0
    while len(lines) < max(1, args.max_n) and tries < max_tries:
        tries += 1
        mapping: Dict[str, str] = {}
        identity_all = True

        for typ, objs in type2objs.items():
            if len(objs) <= 1:
                for o in objs:
                    mapping[o] = o
                continue
            perm = objs[:]
            random.shuffle(perm)
            for a, b in zip(objs, perm):
                mapping[a] = b
                if a != b:
                    identity_all = False

        if (not args.allow_identity) and identity_all:
            continue

        hyp_lits = apply_subst_typed(real_lits, mapping, objset)
        line = literals_to_line(hyp_lits)
        if line not in seen_lines:
            seen_lines.add(line)
            lines.append(line)

    write_text(outp, "\n".join(lines) + ("\n" if lines else ""))
    print(f"[OK] wrote {len(lines)} hypotheses to {outp}")


if __name__ == "__main__":
    main()
