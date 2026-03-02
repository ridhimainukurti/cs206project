import ssl
ssl._create_default_https_context = ssl._create_unverified_context

"""
Steps 2 & 3: Semantic Property Extraction using Claude AI
==========================================================
HOW TO RUN (in VSCode terminal):
    python extract_properties.py

REQUIRES:
    - structure_analysis.json    (output from analyze_structure.py / Step 1)
    - python_programs/ folder    (the original source files)
    - Internet connection        (calls Anthropic API)

OUTPUTS:
    - properties.json            (all extracted properties, Steps 2+3 combined)
    - properties_report.txt      (human-readable version)

No pip installs needed — uses only urllib (Python standard library).
"""

import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

API_URL   = "https://api.anthropic.com/v1/messages"
MODEL     = "claude-sonnet-4-20250514"
BATCH_SIZE = 10   # files per API call (keeps prompts under token limit)

# ─────────────────────────────────────────────────────────────────────────────
# Locate files relative to this script
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent.resolve()

def find_path(name):
    candidates = [
        SCRIPT_DIR / name,
        Path.cwd() / name,
        SCRIPT_DIR / "dataset" / name,
        Path.cwd() / "dataset" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None

# ─────────────────────────────────────────────────────────────────────────────
# The system prompt — tells Claude exactly what to extract and how to format it
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a semantic property extraction engine for software testing.

Your job: given Python source code and its pre-computed structural analysis (from an AST parser),
extract semantic properties following a strict top-down, structure-refining approach.

## EXTRACTION APPROACH (follow this order for every function):

### Level 1 — Function-level properties (coarse-grained)
What is ALWAYS true about this function, regardless of which branch executes?
Examples:
- Output type/shape invariants  (e.g., output length == input length)
- Conservation laws             (e.g., sum of outputs == sum of inputs)
- Monotonicity                  (e.g., larger input → larger output)
- Metamorphic relations         (e.g., doubling input doubles output)

### Level 2 — Guard/precondition properties (branch refinement)
For EACH guard (if → raise), state:
- The exact precondition violated
- That the function raises the correct exception

### Level 3 — Branch-level properties (fine-grained)
For EACH non-guard branch, what property holds ONLY when that condition is true?
- What does the output look like in that specific branch?
- Are there narrower invariants that only apply here?

### Level 4 — Happy-path postconditions
What does the output guarantee when all guards pass?

## OUTPUT FORMAT — respond ONLY with a valid JSON array. No explanation, no markdown fences.

Each element must follow EXACTLY this schema:
{
  "file": "filename.py",
  "function": "function_name",
  "scope": "function" | "branch",
  "condition": "<branch condition if scope=branch, omit key if scope=function>",
  "property": "snake_case_property_name",
  "precondition": "<precondition if any, omit key if none>",
  "formal": "<Python-like formal expression of the property>"
}

## RULES:
1. Extract BOTH function-level AND branch-level properties for every function
2. Minimum 3 properties per function, aim for 5-8
3. "formal" must be a concrete Python expression (not prose):
   - Good: "len(result) == len(ratios)"
   - Good: "raises ValueError"
   - Good: "abs(sum(result) - amount) < 1e-9"
   - Bad:  "the output is a list"
4. Properties must reflect CORRECT behavior (ignore the bug — state what SHOULD happen)
5. Reference actual variable names from the function signature
6. For metamorphic properties use: f(scaled_input) == scaled * f(input)
7. Output ONLY the JSON array — no text before or after
""".strip()

# ─────────────────────────────────────────────────────────────────────────────
# Build the user prompt for a batch of files
# ─────────────────────────────────────────────────────────────────────────────

def build_user_prompt(batch_files, structure_lookup):
    parts = []
    for item in batch_files:
        fname = item["file"]
        source = item["source"]
        struct = structure_lookup.get(fname, {})

        # Summarise the structure so Claude gets both source + parsed analysis
        struct_summary = ""
        for fn in struct.get("functions", []):
            guards = [f"  IF {g['condition_violated']} → raises {g['raises']}"
                      for g in fn.get("guard_conditions", [])]
            branches = [f"  {b['kind'].upper()} ({b['condition']}) {'[GUARD]' if b['is_guard'] else ''}"
                        for b in fn.get("branches", [])]
            loops = [f"  {l['kind'].upper()} at line {l['line']}: {l['source']}"
                     for l in fn.get("loops", [])]
            bugs  = [f"  BUG line {b['line']}: {b['description']}"
                     for b in fn.get("bugs", [])]

            struct_summary += f"\nFunction: {fn['function_name']}\n"
            if guards:
                struct_summary += "Guards:\n" + "\n".join(guards) + "\n"
            if branches:
                struct_summary += "Branches:\n" + "\n".join(branches) + "\n"
            if loops:
                struct_summary += "Loops:\n" + "\n".join(loops) + "\n"
            if bugs:
                struct_summary += "Known bugs (state correct behavior despite these):\n" + "\n".join(bugs) + "\n"

        parts.append(
            f"### FILE: {fname}\n"
            f"```python\n{source}\n```\n"
            f"AST Structure:\n{struct_summary}"
        )

    return (
        "Extract semantic properties for ALL of the following Python programs.\n"
        "Return ONE JSON array containing ALL properties for ALL files.\n\n"
        + "\n---\n".join(parts)
    )

# ─────────────────────────────────────────────────────────────────────────────
# API call
# ─────────────────────────────────────────────────────────────────────────────

def call_claude(user_prompt, api_key):
    payload = json.dumps({
        "model":      MODEL,
        "max_tokens": 8000,
        "system":     SYSTEM_PROMPT,
        "messages":   [{"role": "user", "content": user_prompt}]
    }).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={
            "Content-Type":      "application/json",
            "x-api-key":         api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # Extract text from response
    text = ""
    for block in data.get("content", []):
        if block.get("type") == "text":
            text += block["text"]
    return text.strip()

# ─────────────────────────────────────────────────────────────────────────────
# Parse Claude's response into a list of property dicts
# ─────────────────────────────────────────────────────────────────────────────

def parse_properties(raw_text, batch_files):
    """Try to extract JSON array from Claude's response."""
    # Strip markdown fences if Claude added them
    text = raw_text
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    # Find the outermost [ ... ]
    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end == -1:
        print(f"    WARNING: Could not find JSON array in response. Raw:\n{raw_text[:300]}")
        return []

    try:
        props = json.loads(text[start:end+1])
        # Validate each property has required fields
        valid = []
        for p in props:
            if not isinstance(p, dict):
                continue
            if "function" not in p or "property" not in p or "formal" not in p:
                continue
            if "scope" not in p:
                p["scope"] = "function"
            # Ensure file field is set
            if "file" not in p or not p["file"]:
                p["file"] = "unknown"
            valid.append(p)
        return valid
    except json.JSONDecodeError as e:
        print(f"    WARNING: JSON parse error: {e}")
        print(f"    Raw text snippet: {text[:200]}")
        return []

# ─────────────────────────────────────────────────────────────────────────────
# Human-readable text formatter
# ─────────────────────────────────────────────────────────────────────────────

def format_properties_txt(all_properties):
    # Group by file
    by_file = {}
    for p in all_properties:
        fname = p.get("file", "unknown")
        by_file.setdefault(fname, []).append(p)

    lines = ["SEMANTIC PROPERTIES — STEPS 2 & 3", "=" * 70, ""]
    for fname in sorted(by_file.keys()):
        lines.append(f"\n{'=' * 70}")
        lines.append(f"FILE: {fname}")
        lines.append(f"{'=' * 70}")
        for p in by_file[fname]:
            lines.append(f"\n  Property : {p.get('property', '?')}")
            lines.append(f"  Scope    : {p.get('scope', '?')}")
            lines.append(f"  Function : {p.get('function', '?')}")
            if "condition" in p:
                lines.append(f"  Condition: {p['condition']}")
            if "precondition" in p:
                lines.append(f"  Precon.  : {p['precondition']}")
            lines.append(f"  Formal   : {p.get('formal', '?')}")
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Get API key ──
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print()
        print("Set it before running:")
        print("  Mac/Linux : export ANTHROPIC_API_KEY=sk-ant-...")
        print("  Windows   : set ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    # ── 2. Load structure analysis from Step 1 ──
    struct_path = find_path("structure_analysis.json")
    if not struct_path:
        print("ERROR: structure_analysis.json not found.")
        print("Run analyze_structure.py first (Step 1).")
        sys.exit(1)

    print(f"Loading structure analysis from: {struct_path}")
    structure_data = json.loads(struct_path.read_text(encoding="utf-8"))

    # Build a lookup: filename → structure dict
    structure_lookup = {item["file"]: item for item in structure_data}

    # ── 3. Load all Python source files ──
    dataset_dir = find_path("python_programs")
    if not dataset_dir:
        print("ERROR: python_programs/ folder not found.")
        sys.exit(1)

    print(f"Loading source files from: {dataset_dir}")
    all_files = []
    for fpath in sorted(dataset_dir.glob("*.py")):
        all_files.append({
            "file":   fpath.name,
            "source": fpath.read_text(encoding="utf-8")
        })
    print(f"Loaded {len(all_files)} files.")

    # ── 4. Check for existing progress (resume support) ──
    progress_path = SCRIPT_DIR / "properties_progress.json"
    all_properties = []
    completed_files = set()

    if progress_path.exists():
        try:
            saved = json.loads(progress_path.read_text())
            all_properties = saved
            completed_files = {p["file"] for p in all_properties}
            print(f"Resuming from saved progress: {len(completed_files)} files already done.")
        except Exception:
            print("Could not load progress file, starting fresh.")

    # Filter to only files not yet completed
    remaining_files = [f for f in all_files if f["file"] not in completed_files]
    print(f"Remaining: {len(remaining_files)} files to process.")

    # ── 5. Batch and call API ──
    batches = []
    for i in range(0, len(remaining_files), BATCH_SIZE):
        batches.append(remaining_files[i:i+BATCH_SIZE])

    print(f"Processing {len(batches)} batches of up to {BATCH_SIZE} files each...\n")

    for batch_idx, batch in enumerate(batches, 1):
        batch_names = [b["file"] for b in batch]
        print(f"Batch {batch_idx}/{len(batches)}: {batch_names}")

        prompt = build_user_prompt(batch, structure_lookup)

        retry = 0
        while retry < 3:
            try:
                raw = call_claude(prompt, api_key)
                props = parse_properties(raw, batch)

                if props:
                    all_properties.extend(props)
                    print(f"  → {len(props)} properties extracted")
                else:
                    print(f"  → WARNING: 0 properties parsed for this batch")

                # Save progress after every batch
                progress_path.write_text(json.dumps(all_properties, indent=2))
                break

            except urllib.error.HTTPError as e:
                body = e.read().decode()
                if e.code == 429:
                    wait = 30 * (retry + 1)
                    print(f"  Rate limited. Waiting {wait}s... (retry {retry+1}/3)")
                    time.sleep(wait)
                    retry += 1
                else:
                    print(f"  HTTP Error {e.code}: {body[:200]}")
                    retry += 1
            except urllib.error.URLError as e:
                print(f"  Network error: {e}. Retry {retry+1}/3")
                time.sleep(10)
                retry += 1
            except Exception as e:
                print(f"  Unexpected error: {e}. Retry {retry+1}/3")
                time.sleep(5)
                retry += 1

        # Small delay between batches to be respectful of rate limits
        if batch_idx < len(batches):
            time.sleep(2)

    # ── 6. Save final outputs ──
    out_json = SCRIPT_DIR / "properties.json"
    out_txt  = SCRIPT_DIR / "properties_report.txt"

    out_json.write_text(json.dumps(all_properties, indent=2), encoding="utf-8")
    out_txt.write_text(format_properties_txt(all_properties), encoding="utf-8")

    # Clean up progress file
    if progress_path.exists():
        progress_path.unlink()

    # ── 7. Summary ──
    by_file = {}
    for p in all_properties:
        by_file.setdefault(p.get("file", "?"), []).append(p)

    fn_level  = sum(1 for p in all_properties if p.get("scope") == "function")
    br_level  = sum(1 for p in all_properties if p.get("scope") == "branch")

    print(f"\n{'='*55}")
    print(f"COMPLETE")
    print(f"{'='*55}")
    print(f"  Files processed       : {len(by_file)}")
    print(f"  Total properties      : {len(all_properties)}")
    print(f"  Function-level        : {fn_level}")
    print(f"  Branch-level          : {br_level}")
    print(f"  Avg per file          : {len(all_properties)/max(len(by_file),1):.1f}")
    print(f"\n  properties.json       → {out_json}")
    print(f"  properties_report.txt → {out_txt}")


if __name__ == "__main__":
    main()