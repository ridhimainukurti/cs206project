#!/usr/bin/env python3
"""
Analyze Python programs in ./python_programs and extract:
Step 1: structural elements (functions, branches, loops, early returns, calls)
Step 2: structure-aligned semantic properties (heuristic, conservative)
Step 3: structured JSON output (schema can be swapped later)

Usage:
  python analyze_python_programs.py
  python analyze_python_programs.py --root python_programs --out report.json
"""

from __future__ import annotations

import ast
import json
import os
import argparse
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------
# Helpers
# ----------------------------

def safe_unparse(node: ast.AST, source: str) -> str:
    """
    Prefer exact source slice if available; otherwise ast.unparse when possible.
    """
    seg = ast.get_source_segment(source, node)
    if seg is not None:
        return seg.strip()
    try:
        return ast.unparse(node).strip()  # py3.9+
    except Exception:
        return node.__class__.__name__


def node_span(node: ast.AST) -> Dict[str, Optional[int]]:
    return {
        "lineno": getattr(node, "lineno", None),
        "col": getattr(node, "col_offset", None),
        "end_lineno": getattr(node, "end_lineno", None),
        "end_col": getattr(node, "end_col_offset", None),
    }


def is_len_call_of_name(node: ast.AST, name: str) -> bool:
    # len(xs)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == name
    )


def is_sum_call_of_name(node: ast.AST, name: str) -> bool:
    # sum(xs)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sum"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == name
    )


def is_name(node: ast.AST, ident: str) -> bool:
    return isinstance(node, ast.Name) and node.id == ident


def extract_called_function_name(call: ast.Call) -> str:
    # Handles foo(...), obj.foo(...), pkg.mod.func(...)
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        # best effort dotted name
        parts = []
        cur: Any = call.func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return "unknown_call"


# ----------------------------
# Data model for output
# ----------------------------

@dataclass
class StructuralElement:
    kind: str  # function | branch | loop | early_return | call
    function: Optional[str]
    text: str
    span: Dict[str, Optional[int]]
    extra: Dict[str, Any]


@dataclass
class PropertyRecord:
    scope: str              # function | branch | exception | loop
    function: str
    element_kind: str       # function | if_branch | loop | return | call
    element_ref: str        # e.g. "if@L10", "return@L12", "function"
    condition: Optional[str]
    precondition: Optional[str]
    property: str           # short id
    formal: str             # formal/semi-formal statement
    confidence: str         # high | medium | low (here: only high/medium used)


# ----------------------------
# Core analyzer
# ----------------------------

class FunctionAnalyzer(ast.NodeVisitor):
    """
    Analyzes a single function body for structural elements and conservative semantic properties.
    """
    def __init__(self, source: str, filename: str, func: ast.FunctionDef | ast.AsyncFunctionDef):
        self.source = source
        self.filename = filename
        self.func = func
        self.func_name = func.name

        # structure
        self.elements: List[StructuralElement] = []

        # properties
        self.properties: List[PropertyRecord] = []

        # local tracking
        self.param_names = [a.arg for a in func.args.args]
        self.sum_bindings: Dict[str, str] = {}  # var -> paramName, if var = sum(param)
        self.return_nodes: List[ast.Return] = []
        self.if_nodes: List[ast.If] = []
        self.calls: List[ast.Call] = []
        self.comprehension_returns: List[ast.AST] = []  # return value nodes

        # quick index for element refs
        self._if_counter = 0

    def analyze(self) -> Tuple[List[StructuralElement], List[PropertyRecord]]:
        # register function element itself
        sig = f"{self.func_name}({', '.join(self.param_names)})"
        self.elements.append(
            StructuralElement(
                kind="function",
                function=self.func_name,
                text=sig,
                span=node_span(self.func),
                extra={"async": isinstance(self.func, ast.AsyncFunctionDef)},
            )
        )

        # walk
        self.visit(self.func)

        # infer semantic properties after structural collection
        self._infer_properties()

        return self.elements, self.properties

    # ---- Visitor methods for structure ----

    def visit_If(self, node: ast.If):
        self._if_counter += 1
        cond = safe_unparse(node.test, self.source)
        ref = f"if{self._if_counter}@L{getattr(node, 'lineno', '?')}"
        self.if_nodes.append(node)

        self.elements.append(
            StructuralElement(
                kind="branch",
                function=self.func_name,
                text=cond,
                span=node_span(node),
                extra={"ref": ref, "has_else": bool(node.orelse)},
            )
        )

        # Check for early return inside the if-body (first-level)
        for stmt in node.body:
            if isinstance(stmt, ast.Return):
                self.elements.append(
                    StructuralElement(
                        kind="early_return",
                        function=self.func_name,
                        text=safe_unparse(stmt.value, self.source) if stmt.value else "return",
                        span=node_span(stmt),
                        extra={"guard": cond, "ref": f"return@L{getattr(stmt, 'lineno', '?')}"},
                    )
                )

        self.generic_visit(node)

    def visit_For(self, node: ast.For):
        txt = f"for {safe_unparse(node.target, self.source)} in {safe_unparse(node.iter, self.source)}"
        self.elements.append(
            StructuralElement(
                kind="loop",
                function=self.func_name,
                text=txt,
                span=node_span(node),
                extra={"type": "for"},
            )
        )
        self.generic_visit(node)

    def visit_While(self, node: ast.While):
        txt = f"while {safe_unparse(node.test, self.source)}"
        self.elements.append(
            StructuralElement(
                kind="loop",
                function=self.func_name,
                text=txt,
                span=node_span(node),
                extra={"type": "while"},
            )
        )
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):
        self.return_nodes.append(node)
        # Track potential comprehension-based returns
        if node.value is not None and isinstance(node.value, (ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)):
            self.comprehension_returns.append(node.value)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):
        # Track var = sum(param)
        if isinstance(node.value, ast.Call):
            for p in self.param_names:
                if is_sum_call_of_name(node.value, p):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.sum_bindings[t.id] = p
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        self.calls.append(node)
        name = extract_called_function_name(node)
        self.elements.append(
            StructuralElement(
                kind="call",
                function=self.func_name,
                text=name,
                span=node_span(node),
                extra={
                    "args": [safe_unparse(a, self.source) for a in node.args],
                    "keywords": [k.arg for k in node.keywords if k.arg is not None],
                },
            )
        )
        self.generic_visit(node)

    # ---- Semantic inference (conservative heuristics) ----

    def _infer_properties(self):
        """
        Only emit properties we can justify from AST patterns.
        Also emit edge-case / exceptional-path properties when detectable.
        """
        # Property: identity on empty for pattern:
        # if len(xs) == 0: return xs
        for idx, ifn in enumerate(self.if_nodes, start=1):
            cond_str = safe_unparse(ifn.test, self.source)
            if_ref = f"if{idx}@L{getattr(ifn, 'lineno', '?')}"
            # Look for "len(param) == 0" or "0 == len(param)"
            for p in self.param_names:
                if self._is_len_equals_zero(ifn.test, p):
                    # Find return of that param in body
                    for stmt in ifn.body:
                        if isinstance(stmt, ast.Return) and stmt.value is not None and is_name(stmt.value, p):
                            self.properties.append(
                                PropertyRecord(
                                    scope="branch",
                                    function=self.func_name,
                                    element_kind="if_branch",
                                    element_ref=if_ref,
                                    condition=cond_str,
                                    precondition=None,
                                    property="identity_on_empty",
                                    formal=f"{self.func_name}({p}) == {p}",
                                    confidence="high",
                                )
                            )

        # Property: length preservation for list comprehension returns:
        # return [ ... for x in xs]
        # We will add this when the comprehension iterates directly over a param name.
        for ret in self.return_nodes:
            if ret.value is None:
                continue
            if isinstance(ret.value, ast.ListComp):
                comp = ret.value
                if len(comp.generators) >= 1:
                    gen0 = comp.generators[0]
                    if isinstance(gen0.iter, ast.Name) and gen0.iter.id in self.param_names:
                        xs = gen0.iter.id
                        self.properties.append(
                            PropertyRecord(
                                scope="branch",
                                function=self.func_name,
                                element_kind="return",
                                element_ref=f"return@L{getattr(ret, 'lineno', '?')}",
                                condition=None,
                                precondition=None,
                                property="length_preserved",
                                formal=f"len({self.func_name}({xs})) == len({xs})",
                                confidence="high",
                            )
                        )

                        # Element-wise mapping property (semi-formal)
                        target = safe_unparse(gen0.target, self.source)
                        elt = safe_unparse(comp.elt, self.source)
                        self.properties.append(
                            PropertyRecord(
                                scope="branch",
                                function=self.func_name,
                                element_kind="return",
                                element_ref=f"return@L{getattr(ret, 'lineno', '?')}",
                                condition=None,
                                precondition=None,
                                property="elementwise_map",
                                formal=f"{self.func_name}({xs}) == [{elt} for {target} in {xs}]",
                                confidence="medium",
                            )
                        )

        # Property: unit sum + zero-division edge case for pattern:
        # s = sum(xs)
        # return [x / s for x in xs]
        # (with generator target x and denom s)
        for ret in self.return_nodes:
            if not (ret.value and isinstance(ret.value, ast.ListComp)):
                continue

            comp: ast.ListComp = ret.value
            if len(comp.generators) < 1:
                continue

            gen0 = comp.generators[0]
            if not (isinstance(gen0.iter, ast.Name) and gen0.iter.id in self.param_names):
                continue

            xs = gen0.iter.id
            # Look for comp.elt == (Name or expr) / Name(denom)
            denom = self._extract_div_denominator_var(comp.elt)
            if denom is None:
                continue

            # denom must be a var that is bound to sum(xs)
            if denom in self.sum_bindings and self.sum_bindings[denom] == xs:
                # unit sum property (requires denom != 0)
                self.properties.append(
                    PropertyRecord(
                        scope="function",
                        function=self.func_name,
                        element_kind="function",
                        element_ref="function",
                        condition=None,
                        precondition=f"sum({xs}) != 0",
                        property="unit_sum",
                        formal=f"sum({self.func_name}({xs})) == 1",
                        confidence="high",
                    )
                )

                # non-negativity under non-negative inputs and positive sum
                self.properties.append(
                    PropertyRecord(
                        scope="function",
                        function=self.func_name,
                        element_kind="function",
                        element_ref="function",
                        condition=None,
                        precondition=f"all(x >= 0 for x in {xs}) and sum({xs}) > 0",
                        property="non_negative_output",
                        formal=f"all(y >= 0 for y in {self.func_name}({xs}))",
                        confidence="high",
                    )
                )

                # Exceptional-path property: division by zero when sum(xs) == 0 and len(xs) > 0
                # This is a real edge case for normalize-like patterns.
                self.properties.append(
                    PropertyRecord(
                        scope="exception",
                        function=self.func_name,
                        element_kind="return",
                        element_ref=f"return@L{getattr(ret, 'lineno', '?')}",
                        condition=None,
                        precondition=f"len({xs}) > 0 and sum({xs}) == 0",
                        property="raises_zero_division",
                        formal=f"{self.func_name}({xs}) raises ZeroDivisionError",
                        confidence="high",
                    )
                )

                # Exceptional-path property: sum(xs) requires numeric addable elements
                self.properties.append(
                    PropertyRecord(
                        scope="exception",
                        function=self.func_name,
                        element_kind="call",
                        element_ref="call:sum",
                        condition=None,
                        precondition=f"{xs} contains non-numeric or non-addable elements",
                        property="may_raise_type_error",
                        formal=f"sum({xs}) may raise TypeError",
                        confidence="medium",
                    )
                )

    def _is_len_equals_zero(self, test: ast.AST, param: str) -> bool:
        # len(param) == 0  OR  0 == len(param)
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op = test.ops[0]
            rhs = test.comparators[0]
            lhs = test.left
            if isinstance(op, ast.Eq):
                # len(param) == 0
                if is_len_call_of_name(lhs, param) and isinstance(rhs, ast.Constant) and rhs.value == 0:
                    return True
                # 0 == len(param)
                if isinstance(lhs, ast.Constant) and lhs.value == 0 and is_len_call_of_name(rhs, param):
                    return True
        return False

    def _extract_div_denominator_var(self, elt: ast.AST) -> Optional[str]:
        # matches (something) / denomVar where denomVar is ast.Name
        if isinstance(elt, ast.BinOp) and isinstance(elt.op, ast.Div):
            if isinstance(elt.right, ast.Name):
                return elt.right.id
        return None


class ModuleAnalyzer(ast.NodeVisitor):
    def __init__(self, source: str, filename: str):
        self.source = source
        self.filename = filename
        self.module_elements: List[StructuralElement] = []
        self.module_properties: List[PropertyRecord] = []
        self.imports: List[str] = []

    def analyze(self) -> Dict[str, Any]:
        try:
            tree = ast.parse(self.source, filename=self.filename)
        except SyntaxError as e:
            return {
                "file": self.filename,
                "parse_error": {
                    "type": "SyntaxError",
                    "message": str(e),
                    "lineno": getattr(e, "lineno", None),
                    "offset": getattr(e, "offset", None),
                },
                "structures": [],
                "properties": [],
            }

        self.visit(tree)

        return {
            "file": self.filename,
            "imports": self.imports,
            "structures": [asdict(x) for x in self.module_elements],
            "properties": [asdict(p) for p in self.module_properties],
        }

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            self.imports.append(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        mod = node.module or ""
        for alias in node.names:
            self.imports.append(f"{mod}.{alias.name}" if mod else alias.name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        fa = FunctionAnalyzer(self.source, self.filename, node)
        els, props = fa.analyze()
        self.module_elements.extend(els)
        self.module_properties.extend(props)
        # still walk nested defs if any
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        fa = FunctionAnalyzer(self.source, self.filename, node)
        els, props = fa.analyze()
        self.module_elements.extend(els)
        self.module_properties.extend(props)
        self.generic_visit(node)


# ----------------------------
# Runner
# ----------------------------

def find_py_files(root: str) -> List[str]:
    py_files: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.endswith(".py"):
                py_files.append(os.path.join(dirpath, f))
    py_files.sort()
    return py_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="python_programs", help="Folder containing .py files")
    ap.add_argument("--out", default="report.json", help="Output JSON file")
    args = ap.parse_args()

    root = args.root
    if not os.path.isdir(root):
        raise SystemExit(f"ERROR: folder not found: {root}")

    results: List[Dict[str, Any]] = []
    for path in find_py_files(root):
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        analyzer = ModuleAnalyzer(src, filename=path)
        results.append(analyzer.analyze())

    out_obj = {
        "root": root,
        "files_analyzed": len(results),
        "results": results,
        "notes": [
            "Properties are conservative AST-based heuristics.",
            "The analyzer emits exceptional-path properties (e.g., ZeroDivisionError) when a risk is structurally implied.",
            "Schema can be swapped later; see PropertyRecord + StructuralElement fields.",
        ],
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print(f"Wrote {args.out} with {len(results)} file results.")


if __name__ == "__main__":
    main()