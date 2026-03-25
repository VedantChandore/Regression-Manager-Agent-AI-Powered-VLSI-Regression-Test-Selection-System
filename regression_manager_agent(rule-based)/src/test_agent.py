"""
test_qwen3_openrouter.py
========================
Quick test script to verify Qwen3-8B via OpenRouter API.

Steps:
  1. pip install openai
  2. Set your API key:
       Windows : set OPENROUTER_API_KEY=sk-or-v1-your-key-here
       Mac/Linux: export OPENROUTER_API_KEY=sk-or-v1-your-key-here
  3. python test_qwen3_openrouter.py

Tests run:
  Test 1 — Basic connectivity (simple hello)
  Test 2 — VLSI domain knowledge (JK flip-flop question)
  Test 3 — Structured JSON output (critical for the UST agent)
  Test 4 — Thinking mode ON (deep reasoning)
  Test 5 — Tool/function calling (the core of your agent pipeline)
"""

import os
import json
import time
from openai import OpenAI

# ── Client setup ──────────────────────────────────────────────────────────────
API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not API_KEY:
    print("✗  OPENROUTER_API_KEY environment variable not set.")
    print("   Set it with:")
    print("   Windows :  set OPENROUTER_API_KEY=sk-or-v1-your-key-here")
    print("   Mac/Linux: export OPENROUTER_API_KEY=sk-or-v1-your-key-here")
    exit(1)

client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/ust-regression-agent",  # optional but good practice
        "X-Title":      "UST Regression Manager Agent",              # shows in OpenRouter dashboard
    }
)

MODEL = "qwen/qwen3-8b"

def separator(title):
    print("\n" + "─" * 60)
    print(f"  {title}")
    print("─" * 60)

def call(messages, thinking=False, tools=None, extra=None):
    """Single call wrapper with timing."""
    t0 = time.time()
    kwargs = dict(
        model=MODEL,
        messages=messages,
    )
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    # Thinking mode — OpenRouter passes extra_body through to the provider
    if thinking:
        kwargs["extra_body"] = {"thinking": {"type": "enabled", "budget_tokens": 2048}}

    resp = client.chat.completions.create(**kwargs)
    elapsed = time.time() - t0
    return resp, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Basic connectivity
# ─────────────────────────────────────────────────────────────────────────────
separator("TEST 1 — Basic connectivity")

try:
    resp, t = call([
        {"role": "user", "content": "Reply with exactly: 'Qwen3-8B online via OpenRouter. UST agent ready.'"}
    ])
    reply = resp.choices[0].message.content.strip()
    tokens_used = resp.usage.total_tokens if resp.usage else "N/A"
    print(f"  Response : {reply}")
    print(f"  Time     : {t:.2f}s")
    print(f"  Tokens   : {tokens_used}")
    print("  Status   : ✓ PASS")
except Exception as e:
    print(f"  Status   : ✗ FAIL — {e}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — VLSI domain knowledge
# ─────────────────────────────────────────────────────────────────────────────
separator("TEST 2 — VLSI domain knowledge (JK flip-flop)")

try:
    resp, t = call([
        {
            "role": "system",
            "content": (
                "You are a VLSI verification expert for UST. "
                "Answer concisely and technically."
            )
        },
        {
            "role": "user",
            "content": (
                "For a JK flip-flop with inputs J, K, RST and output Q:\n"
                "1. What are the 4 functional modes when RST=1?\n"
                "2. Which modes are most likely to have RTL bugs?\n"
                "3. What is the minimum number of test cases needed to cover "
                "all 12 functional states (input+output+result combinations)?"
            )
        }
    ])
    reply = resp.choices[0].message.content.strip()
    print(f"  Response:\n")
    for line in reply.split("\n"):
        print(f"    {line}")
    print(f"\n  Time   : {t:.2f}s")
    print(f"  Status : ✓ PASS")
except Exception as e:
    print(f"  Status : ✗ FAIL — {e}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Structured JSON output
# ─────────────────────────────────────────────────────────────────────────────
separator("TEST 3 — Structured JSON output (critical for agent pipeline)")

SAMPLE_TESTS = [
    {"file_row": 141, "j": 1, "k": 1, "rst": 1, "q": 0, "result": "FAIL", "coverage": 97.5},
    {"file_row": 284, "j": 1, "k": 1, "rst": 1, "q": 1, "result": "FAIL", "coverage": 95.0},
    {"file_row": 333, "j": 1, "k": 0, "rst": 1, "q": 0, "result": "FAIL", "coverage": 97.5},
    {"file_row":  47, "j": 0, "k": 0, "rst": 1, "q": 0, "result": "PASS", "coverage": 100.0},
    {"file_row": 142, "j": 0, "k": 0, "rst": 0, "q": 0, "result": "RESET","coverage": 97.5},
]

try:
    resp, t = call([
        {
            "role": "system",
            "content": (
                "You are a VLSI regression analyst. "
                "Always respond with valid JSON only — no markdown, no preamble."
            )
        },
        {
            "role": "user",
            "content": (
                f"Analyse these JK flip-flop test cases:\n"
                f"{json.dumps(SAMPLE_TESTS, indent=2)}\n\n"
                "Return a JSON object with:\n"
                "  - total_tests: int\n"
                "  - fail_count: int\n"
                "  - pass_count: int\n"
                "  - reset_count: int\n"
                "  - critical_tests: list of file_row numbers where result=FAIL\n"
                "  - mean_coverage: float (average coverage %)\n"
                "  - verdict: one sentence about test quality"
            )
        }
    ])
    raw = resp.choices[0].message.content.strip()
    # Strip markdown fences if present
    clean = raw.replace("```json", "").replace("```", "").strip()
    parsed = json.loads(clean)
    print(f"  Parsed JSON:")
    for k, v in parsed.items():
        print(f"    {k}: {v}")
    print(f"\n  Time   : {t:.2f}s")
    print(f"  Status : ✓ PASS — JSON parsed successfully")
except json.JSONDecodeError as e:
    print(f"  Raw response: {raw}")
    print(f"  Status : ✗ FAIL — JSON parse error: {e}")
except Exception as e:
    print(f"  Status : ✗ FAIL — {e}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Thinking mode (deep reasoning)
# ─────────────────────────────────────────────────────────────────────────────
separator("TEST 4 — Thinking mode (chain-of-thought reasoning)")

try:
    resp, t = call(
        messages=[
            {
                "role": "system",
                "content": "You are a VLSI verification expert for UST."
            },
            {
                "role": "user",
                "content": (
                    "These 5 test rows were submitted for JK flip-flop regression:\n"
                    "  Row 45  : J=0, K=1, RST=1, Q=1, FAIL\n"
                    "  Row 177 : J=0, K=0, RST=1, Q=0, PASS  (coverage 37.5%)\n"
                    "  Row 267 : J=0, K=0, RST=1, Q=0, PASS  (coverage 95%)\n"
                    "  Row 313 : J=1, K=0, RST=0, Q=0, RESET\n"
                    "  Row 525 : J=0, K=1, RST=1, Q=1, FAIL\n\n"
                    "Reason step by step:\n"
                    "1. Are there any duplicate functional states?\n"
                    "2. Which row should be dropped and why?\n"
                    "3. What states from the 12-state universe are missing?"
                )
            }
        ],
        thinking=True
    )
    msg = resp.choices[0].message

    # Some providers return thinking in a separate content block
    thinking_text = ""
    if hasattr(msg, "content") and isinstance(msg.content, list):
        for block in msg.content:
            if getattr(block, "type", "") == "thinking":
                thinking_text = block.thinking
            elif getattr(block, "type", "") == "text":
                answer = block.text
    else:
        answer = msg.content

    if thinking_text:
        print(f"  Thinking preview (first 300 chars):")
        print(f"    {thinking_text[:300]}...")
    print(f"\n  Answer:\n")
    for line in answer.split("\n"):
        print(f"    {line}")
    print(f"\n  Time   : {t:.2f}s")
    print(f"  Status : ✓ PASS")
except Exception as e:
    print(f"  Status : ✗ FAIL — {e}")
    print(f"  Note   : Thinking mode may not be supported at qwen3-8b tier on OpenRouter.")
    print(f"           Try qwen/qwen3-14b or qwen/qwen3-32b for guaranteed thinking support.")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Tool/function calling (core of the UST agent pipeline)
# ─────────────────────────────────────────────────────────────────────────────
separator("TEST 5 — Tool / function calling (UST agent core)")

# Define the tools — mirrors your actual pipeline functions
tools = [
    {
        "type": "function",
        "function": {
            "name": "run_greedy_coverage_selection",
            "description": (
                "Run the deterministic greedy set-cover selection on the JK flip-flop "
                "regression results CSV. Returns the minimum set of tests covering all "
                "functional states. Use this when the engineer wants optimal test selection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "target_coverage": {
                        "type": "number",
                        "description": "Target state coverage fraction (0..1). Default 1.0 = 100%.",
                        "default": 1.0
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Name of the device under test, e.g. jk_flip_flop.",
                        "default": "jk_flip_flop"
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_selection_summary",
            "description": (
                "Get a summary of previously selected tests: state coverage %, "
                "number of FAIL/PASS/RESET cases, critical combos hit, missing states. "
                "Call this after run_greedy_coverage_selection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dut_name": {
                        "type": "string",
                        "description": "Name of the device under test."
                    }
                },
                "required": ["dut_name"]
            }
        }
    }
]

try:
    resp, t = call(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the UST Regression Manager Agent. "
                    "Use the available tools to answer engineer questions. "
                    "Always call a tool when the question requires regression data."
                )
            },
            {
                "role": "user",
                "content": (
                    "Run the optimal test selection on my JK flip-flop results at "
                    "'jk_flipflop.csv' and give me the coverage summary."
                )
            }
        ],
        tools=tools
    )

    msg = resp.choices[0].message
    finish = resp.choices[0].finish_reason

    if finish == "tool_calls" and msg.tool_calls:
        print(f"  Model called {len(msg.tool_calls)} tool(s):")
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            print(f"\n    Tool     : {tc.function.name}")
            print(f"    Arguments: {json.dumps(args, indent=6)}")
        print(f"\n  Time   : {t:.2f}s")
        print(f"  Status : ✓ PASS — tool calling works correctly")
    else:
        # Model answered directly without a tool call
        print(f"  Model replied without calling a tool:")
        print(f"    {msg.content[:300]}")
        print(f"\n  Time   : {t:.2f}s")
        print(f"  Status : ~ PARTIAL — model should have called a tool here")

except Exception as e:
    print(f"  Status : ✗ FAIL — {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
separator("ALL TESTS COMPLETE")
print(f"  Model tested : {MODEL}")
print(f"  API endpoint : OpenRouter (openrouter.ai/api/v1)")
print()
print("  If all 5 tests passed: your Qwen3-8B API connection is ready")
print("  for the UST Regression Manager Agent.")
print()
print("  Next step: wire explain_selection() into your main.py pipeline")
print("  and call it after greedy_coverage_selection() returns results.")
print()
