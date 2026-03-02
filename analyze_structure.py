"""
Step 1: Structural Analysis of Python Programs
===============================================
HOW TO RUN:
    1. Place this script in the SAME folder as your 'python_programs' folder
       Your folder layout should look like:
           your_project/
               analyze_structure.py     <-- this script
               python_programs/
                   ad_mix.py
                   adjust_allocation.py
                   ...

    2. Open a terminal in VSCode (Terminal > New Terminal)

    3. Run:
           python analyze_structure.py

    4. Outputs will be created next to this script:
           structure_analysis.json   <-- machine-readable, all 250 files
           structure_analysis.txt    <-- human-readable report

No external libraries needed. Uses only Python standard library (ast, json, tokenize).
"""

import ast
import json
import os
import sys
import tokenize
import io
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Auto-detect the python_programs folder
# ─────────────────────────────────────────────────────────────────────────────

def find_dataset_folder():
    """
    Look for 'python_programs' folder relative to this script.
    Tries:
      1. Same folder as this script
      2. Current working directory
      3. A 'dataset' subfolder (in case user has dataset/python_programs)
    """
    script_dir = Path(__file__).parent.resolve()
    candidates = [
        script_dir / "python_programs",
        Path.cwd() / "python_programs",
        script_dir / "dataset" / "python_programs",
        Path.cwd() / "dataset" / "python_programs",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    # Not found — give a helpful error
    print("ERROR: Could not find the 'python_programs' folder.")
    print("Make sure your folder structure looks like this:")
    print("")
    print("    your_project/")
    print("        analyze_structure.py   <-- this script")
    print("        python_programs/")
    print("            ad_mix.py")
    print("            adjust_allocation.py")
    print("            ...")
    print("")
    print(f"Script is located at: {script_dir}")
    print(f"Searched in: {[str(c) for c in candidates]}")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def unparse_safe(node):
    """Convert AST node back to source text safely."""
    try:
        return ast.unparse(node)
    except Exception:
        return "<unparseable>"


def extract_condition_text(source_lines, test_node):
    """Get the raw source text of an if/elif/while condition."""
    try:
        line = source_lines[test_node.lineno - 1].strip()
        for kw in ("elif ", "if ", "while "):
            if line.startswith(kw):
                line = line[len(kw):]
        return line.rstrip(":")
    except Exception:
        return unparse_safe(test_node)


def extract_bug_comments(source, func_start, func_end):
    """Find all # BUG: comments within a function's line range."""
    bugs = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok_type, tok_string, tok_start, _, _ in tokens:
            if tok_type == tokenize.COMMENT and "BUG:" in tok_string:
                line_no = tok_start[0]
                if func_start <= line_no <= func_end:
                    bug_text = tok_string.lstrip("# ").replace("BUG:", "").strip()
                    bugs.append({"line": line_no, "description": bug_text})
    except tokenize.TokenError:
        pass
    return bugs


# ─────────────────────────────────────────────────────────────────────────────
# Branch extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_branches(if_node, source_lines, depth=0, inside_loop=False):
    """Recursively extract if/elif/else branches."""
    branches = []

    condition = extract_condition_text(source_lines, if_node.test)
    body_raises, body_returns = [], []

    for stmt in if_node.body:
        if isinstance(stmt, ast.Raise):
            body_raises.append(unparse_safe(stmt.exc) if stmt.exc else "")
        elif isinstance(stmt, ast.Return):
            body_returns.append(unparse_safe(stmt.value) if stmt.value else "None")

    branches.append({
        "kind": "elif" if depth > 0 else "if",
        "condition": condition,
        "line": if_node.lineno,
        "depth": depth,
        "inside_loop": inside_loop,
        "raises": body_raises,
        "early_returns": body_returns,
        "is_guard": len(body_raises) > 0,
    })

    if if_node.orelse:
        if len(if_node.orelse) == 1 and isinstance(if_node.orelse[0], ast.If):
            branches.extend(
                extract_branches(if_node.orelse[0], source_lines, depth + 1, inside_loop)
            )
        else:
            else_raises, else_returns = [], []
            for stmt in if_node.orelse:
                if isinstance(stmt, ast.Raise):
                    else_raises.append(unparse_safe(stmt.exc) if stmt.exc else "")
                elif isinstance(stmt, ast.Return):
                    else_returns.append(unparse_safe(stmt.value) if stmt.value else "None")
            first_line = if_node.orelse[0].lineno if if_node.orelse else None
            branches.append({
                "kind": "else",
                "condition": "else",
                "line": first_line,
                "depth": depth,
                "inside_loop": inside_loop,
                "raises": else_raises,
                "early_returns": else_returns,
                "is_guard": False,
            })

    return branches


# ─────────────────────────────────────────────────────────────────────────────
# Loop extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_loops(func_node, source_lines):
    """Extract all for/while loops that are direct children of the function body."""
    loops = []
    for stmt in func_node.body:
        if isinstance(stmt, (ast.For, ast.While)):
            loop_type = "for" if isinstance(stmt, ast.For) else "while"
            try:
                line_src = source_lines[stmt.lineno - 1].strip()
            except Exception:
                line_src = ""

            inner_branches = []
            for child in ast.walk(stmt):
                if isinstance(child, ast.If):
                    cond = extract_condition_text(source_lines, child.test)
                    inner_branches.append({"condition": cond, "line": child.lineno})

            loops.append({
                "kind": loop_type,
                "line": stmt.lineno,
                "source": line_src,
                "inner_branch_conditions": inner_branches,
            })
    return loops


# ─────────────────────────────────────────────────────────────────────────────
# Main function analyzer
# ─────────────────────────────────────────────────────────────────────────────

def analyze_function(func_node, source_lines, full_source):
    """Full structural analysis of one function."""

    # Parameters
    positional = [a.arg for a in func_node.args.args]
    kwonly     = [a.arg for a in func_node.args.kwonlyargs]
    defaults   = {}
    for i, kw in enumerate(func_node.args.kwonlyargs):
        if i < len(func_node.args.kw_defaults) and func_node.args.kw_defaults[i]:
            defaults[kw.arg] = unparse_safe(func_node.args.kw_defaults[i])

    docstring = ast.get_docstring(func_node) or ""

    # --- Guard conditions: top-level if → raise pairs ---
    guard_conditions = []
    for stmt in func_node.body:
        if isinstance(stmt, ast.If):
            body_raises = [s for s in stmt.body if isinstance(s, ast.Raise)]
            if body_raises:
                cond = extract_condition_text(source_lines, stmt.test)
                exc  = unparse_safe(body_raises[0].exc) if body_raises[0].exc else ""
                guard_conditions.append({
                    "precondition":        f"NOT ({cond})",
                    "condition_violated":  cond,
                    "raises":              exc,
                    "line":                stmt.lineno,
                })

    # --- All branches ---
    branches = []
    for stmt in func_node.body:
        if isinstance(stmt, ast.If):
            branches.extend(extract_branches(stmt, source_lines, depth=0))
        elif isinstance(stmt, (ast.For, ast.While)):
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.If):
                    branches.extend(extract_branches(child, source_lines, depth=1, inside_loop=True))

    # --- Loops ---
    loops = extract_loops(func_node, source_lines)

    # --- All raise statements ---
    all_raises = []
    for node in ast.walk(func_node):
        if isinstance(node, ast.Raise) and node.exc:
            try:
                line_src = source_lines[node.lineno - 1].strip()
            except Exception:
                line_src = ""
            all_raises.append({
                "line":      node.lineno,
                "exception": unparse_safe(node.exc),
                "source":    line_src,
            })

    # --- Return statements ---
    all_returns = sorted(
        [n for n in ast.walk(func_node) if isinstance(n, ast.Return)],
        key=lambda r: r.lineno
    )
    returns = []
    for i, ret in enumerate(all_returns):
        try:
            line_src = source_lines[ret.lineno - 1].strip()
        except Exception:
            line_src = ""
        returns.append({
            "line":     ret.lineno,
            "is_early": i < len(all_returns) - 1,
            "source":   line_src,
        })

    # --- Happy path statements (non-guard lines) ---
    guard_lines = {g["line"] for g in guard_conditions}
    happy_path  = []
    for stmt in func_node.body:
        if stmt.lineno in guard_lines:
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue  # skip docstring
        text = unparse_safe(stmt)
        if text:
            happy_path.append({"line": stmt.lineno, "source": text[:120]})

    # --- Bug comments ---
    bugs = extract_bug_comments(full_source, func_node.lineno, func_node.end_lineno)

    num_top_branches = len([b for b in branches if not b["inside_loop"] and b["depth"] == 0])

    return {
        "function_name":       func_node.name,
        "line_start":          func_node.lineno,
        "line_end":            func_node.end_lineno,
        "docstring":           docstring,
        "parameters": {
            "positional":   positional,
            "keyword_only": kwonly,
            "defaults":     defaults,
        },
        "guard_conditions":      guard_conditions,
        "branches":              branches,
        "loops":                 loops,
        "raises":                all_raises,
        "returns":               returns,
        "happy_path_statements": happy_path,
        "bugs":                  bugs,
        "summary": {
            "num_top_level_branches": num_top_branches,
            "num_total_branches":     len(branches),
            "num_loops":              len(loops),
            "num_raises":             len(all_raises),
            "num_guards":             len(guard_conditions),
            "num_early_returns":      len([r for r in returns if r["is_early"]]),
            "has_bugs":               len(bugs) > 0,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# File-level analyzer
# ─────────────────────────────────────────────────────────────────────────────

def analyze_file(filepath):
    """Read one .py file and return its full structural analysis."""
    filepath = Path(filepath)
    try:
        source = filepath.read_text(encoding="utf-8")
    except Exception as e:
        return {"file": filepath.name, "error": f"Could not read file: {e}", "functions": []}

    source_lines = source.splitlines()

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {"file": filepath.name, "error": f"SyntaxError: {e}", "functions": []}

    functions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            functions.append(analyze_function(node, source_lines, source))

    return {
        "file":      filepath.name,
        "path":      str(filepath.resolve()),
        "functions": functions,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Human-readable formatter
# ─────────────────────────────────────────────────────────────────────────────

def format_analysis(analysis):
    lines = []
    sep = "=" * 70
    lines.append(f"\n{sep}")
    lines.append(f"FILE: {analysis['file']}")
    lines.append(sep)

    if "error" in analysis:
        lines.append(f"  ERROR: {analysis['error']}")
        return "\n".join(lines)

    for fn in analysis["functions"]:
        kw_str = ", ".join(
            f"{k}={v}" for k, v in fn["parameters"]["defaults"].items()
        )
        all_params = fn["parameters"]["positional"] + (
            [kw_str] if kw_str else []
        )
        lines.append(f"\n  FUNCTION: {fn['function_name']}({', '.join(all_params)})")
        lines.append(f"  Lines   : {fn['line_start']} – {fn['line_end']}")
        if fn["docstring"]:
            lines.append(f"  Purpose : {fn['docstring'][:100]}")

        s = fn["summary"]
        lines.append(
            f"  Summary : {s['num_top_level_branches']} top-level branch(es), "
            f"{s['num_loops']} loop(s), "
            f"{s['num_guards']} guard(s), "
            f"{s['num_early_returns']} early return(s)"
        )

        if fn["guard_conditions"]:
            lines.append(f"\n  ── GUARD CONDITIONS (Preconditions) ──")
            for g in fn["guard_conditions"]:
                lines.append(f"    Line {g['line']:3d}: IF {g['condition_violated']}")
                lines.append(f"             → raises  : {g['raises']}")
                lines.append(f"             Precondition: NOT ({g['condition_violated']})")

        if fn["branches"]:
            lines.append(f"\n  ── CONTROL-FLOW BRANCHES ──")
            for b in fn["branches"]:
                indent  = "    " + "  " * b["depth"]
                tags    = []
                if b["is_guard"]:        tags.append("GUARD")
                if b["inside_loop"]:     tags.append("IN-LOOP")
                tag_str = f"  [{', '.join(tags)}]" if tags else ""
                lines.append(f"{indent}{b['kind'].upper()}: {b['condition']}{tag_str}  (line {b['line']})")
                if b["raises"]:        lines.append(f"{indent}  → raises : {b['raises']}")
                if b["early_returns"]: lines.append(f"{indent}  → returns: {b['early_returns']}")

        if fn["loops"]:
            lines.append(f"\n  ── LOOPS ──")
            for lp in fn["loops"]:
                lines.append(f"    {lp['kind'].upper()} at line {lp['line']}: {lp['source']}")
                for ib in lp["inner_branch_conditions"]:
                    lines.append(f"      Inner branch line {ib['line']}: IF {ib['condition']}")

        early = [r for r in fn["returns"] if r["is_early"]]
        if early:
            lines.append(f"\n  ── EARLY RETURNS ──")
            for r in early:
                lines.append(f"    Line {r['line']:3d}: {r['source']}")

        if fn["bugs"]:
            lines.append(f"\n  ── KNOWN BUGS ──")
            for bug in fn["bugs"]:
                lines.append(f"    Line {bug['line']:3d}: {bug['description']}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # 1. Find the python_programs folder automatically
    dataset_dir = find_dataset_folder()
    script_dir  = Path(__file__).parent.resolve()

    print(f"Found dataset at : {dataset_dir}")
    print(f"Outputs will be saved to: {script_dir}")
    print()

    # 2. Collect all .py files
    py_files = sorted(dataset_dir.glob("*.py"))
    if not py_files:
        print(f"ERROR: No .py files found in {dataset_dir}")
        sys.exit(1)

    print(f"Analyzing {len(py_files)} Python files...")

    # 3. Analyze every file
    results = []
    for i, fp in enumerate(py_files, 1):
        result = analyze_file(fp)
        results.append(result)
        # Progress indicator
        if i % 50 == 0 or i == len(py_files):
            print(f"  [{i}/{len(py_files)}] done...")

    # 4. Save JSON output
    json_path = script_dir / "structure_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON saved  → {json_path}")

    # 5. Save human-readable text report
    txt_path = script_dir / "structure_analysis.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(format_analysis(r))
            f.write("\n")
    print(f"Text saved  → {txt_path}")

    # 6. Print summary statistics
    total_fns     = sum(len(r["functions"]) for r in results)
    total_branches = sum(fn["summary"]["num_top_level_branches"]
                         for r in results for fn in r["functions"])
    total_loops   = sum(fn["summary"]["num_loops"]
                        for r in results for fn in r["functions"])
    total_guards  = sum(fn["summary"]["num_guards"]
                        for r in results for fn in r["functions"])
    files_with_bugs = sum(1 for r in results
                          for fn in r["functions"] if fn["summary"]["has_bugs"])

    print(f"\n{'='*50}")
    print(f"DATASET SUMMARY")
    print(f"{'='*50}")
    print(f"  Files analyzed       : {len(results)}")
    print(f"  Functions found      : {total_fns}")
    print(f"  Top-level branches   : {total_branches}")
    print(f"  Loops                : {total_loops}")
    print(f"  Guard conditions     : {total_guards}")
    print(f"  Functions with bugs  : {files_with_bugs}")
    print(f"\nDone! Open structure_analysis.txt to browse results.")


if __name__ == "__main__":
    main()