# AGENTS.md — Bash Agent Technical Architecture

> **For LLM agents editing this project.** This document describes the internal architecture, module responsibilities, data flow, and conventions. Read this before making changes.

---

## Project Overview

Bash Agent is a Python CLI that orchestrates an autonomous LLM-in-the-loop agent. The LLM communicates via a custom text-based protocol (UUID-fenced blocks) and executes commands in an ephemeral `bwrap` (bubblewrap) sandbox. The project is a single Python package (`bash_agent/`) with no external service dependencies beyond an LLM API (OpenRouter).

**Entry point:** `python3 -m bash_agent.main` or the `bagent` console script (defined in `pyproject.toml`).

> **Runs in one of two modes.** By default the CLI launches a single
> *standalone* agent with full project access. The opt-in hierarchical
> **Orchestrator** mode — which plans work and delegates tactical tasks to
> **Subagents** (see "Hierarchical Orchestrator / Subagent Mode" below) — is
> enabled with `-o` / `--orchestrator`.

---

## Module Map

```
bash_agent/
├── main.py          # CLI argument parsing, entry point, glue (orchestrator vs default direct mode; -o opts in)
├── agent.py         # Core Agent class — main run loop; Orchestrator/Subagent roles (SubagentExit, `subagent` command)
├── config.py        # All constants, defaults, env var names (incl. orchestrator/subagent models)
├── config_file.py   # Optional .bash_agent_tmp/config.json loader (model/max_tokens/reasoning_effort/orchestrator_model/subagent_model)
├── tokenizer.py     # Model-aware local token counting (tiktoken o200k family for OpenAI, o200k proxy for Gemini, LiteLLM for everything else incl. DeepSeek, ~3.5 chars/token last resort)
├── context.py       # ContextManager — conversation history, pruning, per-role history file
├── sandbox.py       # Sandbox — bwrap (bubblewrap) execution wrapper (orchestrator vs subagent isolation)
├── llm.py           # LLM provider adapter layer (OpenRouter)
├── prompts.py       # System prompt template generation (orchestrator + subagent prompts)
├── utils.py         # Misc helpers (clipboard, cleanup, vim prompt)
├── search.py        # Semantic code search (local EmbeddingGemma-2, CPU/FP32/4 threads)
├── embeddings.py    # Local embedding backend — lazy egemma2 wrapper, model path resolution, get_embedder()
├── install_models.py # One-time model downloader CLI (`bagent-download-model`, --check/--force/--model-dir)
├── vision.py        # Image analysis via LLM (native multimodal or fallback)
├── transcribe.py    # Audio transcription via LLM (native multimodal or fallback)
├── token_budget.py  # --token-budget parsing/derivation (absolute tokens or % of model window)
├── ignore.py        # gitignore-style glob matcher shared by --copy-project/--include/--ignore
├── sfx.py           # Subtle sound FX — programmatic wav synthesis (PipeWire: pw-play/paplay)
├── memo.py          # Voice memo recording (PipeWire + ffmpeg)
└── history.py       # History viewer CLI — colorized dump of agent history JSON (image/audio placeholders)
```

### Entry Point: `main.py`

Parses all CLI flags (`-m`, `-p`, `--resume`, `--commit`, `-o`/`--orchestrator`, `-b`/`--budget`, `--subagent-budget`, `--subagent-model`, `--orchestrator-model`, etc.), resolves the initial task (from args, clipboard, or stdin), instantiates `Agent`, and calls `agent.run(initial_task)`.

**Role/hierarchy flags (orchestrator vs single-agent):**
- `-o` / `--orchestrator` → `is_orchestrator=True` (opt-in orchestrator/subagent hierarchy). Omitted (the default), `is_orchestrator=False` runs a standalone single-agent with normal project write access and the warmup exchanges.
- `--subagent-model <slug>` → forwarded as `subagent_model`; the OpenRouter slug subagents run on (falls back to `config.json` `subagent_model` → `DEFAULT_SUBAGENT_MODEL`).
- `--orchestrator-model <slug>` → when orchestrating, becomes the effective model passed as `model=` (an explicit alias for `--model`; wins over it).
- `main()` sets `is_orchestrator = args.orchestrator` (default **False**, i.e. direct/standalone mode) and forwards `is_orchestrator` + `subagent_model` to `Agent(...)`. The `--copy-project` path short-circuits: it copies the project to the clipboard (via `copy_project_to_clipboard`), then prints the token count of the copied text as counted by the selected model's tokenizer (`bash_agent.tokenizer.count_tokens`, which the `_resolve_model` helper derives with the same CLI > config.json > `OPENROUTER_MODEL` > (`DEFAULT_AUDIO_MODEL` when `--audio` is set) > `DEFAULT_MODEL` precedence as `Agent.__init__`) before exiting 0.

**Key responsibility:** Translate CLI flags into `Agent` constructor kwargs. Does NOT contain agent logic.

**If adding a new CLI flag:**
1. Add the argument in `main.py:parse_args()`
2. Pass it through to `Agent.__init__()` if it affects the loop (e.g., `--budget`)
3. Handle it in `Agent` or pass it further to `Sandbox`/`ContextManager`

---

### Core Loop: `agent.py` → `class Agent`

This is the heart of the project. The `Agent` class:

1. **Initializes** the UUID, sandbox, context manager, and system prompt.
2. **Enters a loop** (`agent.run()`):
   - Send the conversation history to the LLM
   - Parse the LLM's response for fenced execution blocks
   - Execute them in the sandbox
   - Feed the output back into the conversation
   - Repeat until `exit` command or budget exhausted

**Roles & lifecycle:** A top-level agent defaults to `is_orchestrator=True`. When it emits `subagent "<task>"`, a nested `Agent(is_subagent=True)` runs in-process; that subagent ends by emitting `exit`, which raises the module-level **`SubagentExit`** exception (never `sys.exit`) so control returns to the orchestrator. See "Hierarchical Orchestrator / Subagent Mode" below.

**Key methods (in `agent.py`):**

| Method | Purpose |
|--------|---------|
| `__init__()` | Sets up UUID, model, sandbox, context, budget, and **role flags** (`is_orchestrator=True`, `is_subagent=False`, `subagent_model=None`). The role flags drive sandbox isolation (`Sandbox(is_orchestrator=...)`), prompt selection (`get_orchestrator_system_prompt` vs `get_system_prompt(..., is_subagent=...)`), and lifecycle. Model precedence: explicit `model` arg > (subagent) `subagent_model`/`config.json subagent_model`/`DEFAULT_SUBAGENT_MODEL` > (orchestrator) `config.json orchestrator_model` > `config.json model` > `OPENROUTER_MODEL` env > (audio) `DEFAULT_AUDIO_MODEL` > (orchestrator) `DEFAULT_ORCHESTRATOR_MODEL` > `DEFAULT_MODEL`. Subagents persist to their OWN `ContextManager` history file (`history_subagent_<uuid8>.json`). Handles `--resume`. Resolves the model's context ceiling — by default a quarter of the model's `context_length`, overridable via the `token_budget`/`--token-budget` arg — and passes it to `ContextManager`, threading the model slug as well so content accounting uses that model's tokenizer (see `_fetch_model_context_limit` / `token_budget.py`). |
| `run(initial_task)` | The main loop. Sends prompts, parses responses, executes commands. |
| `_run_warmup_exchanges()` | Protocol warmup: on FRESH sessions only (`--resume` skips it) and for **every role** — including the orchestrator, whose sandbox can now read the repo so the warmup listings are meaningful. Pre-fills history with two scripted assistant turns from the `WARMUP_TURNS` constant (a PYTHON version check plus a listing of all installed 3rd-party PyPI packages, then a BASH `ls -la`). Each template is parsed via the production `_extract_blocks()` (raises if it ever fails to parse) and executed via `_execute_script()`, so the injected transcript is byte-for-byte identical in format to a live exchange. Called from `run()` right after the initial task is committed. |
| `parse_and_execute(agent_msg)` | Coordination pipeline: extracts blocks via `_extract_blocks()`, dispatches each to `_handle_special_command()` or `_execute_script()`, enforces `MAX_CODE_BLOCKS` limit, and commits results via `_commit_execution_feedback()`. Returns `(executed: bool, feedback: str)`. |
| `_extract_blocks(response_text)` | Regex-parses the LLM response for `---START_BASH_COMMAND-{uuid}---` and `---START_PYTHON_COMMAND-{uuid}---` blocks. Returns `(blocks, None)` on success, or `([], warning_message)` when no blocks or malformed UUID fences are found. |
| `_handle_special_command(cmd_type, script)` | Intercepts built-in agent commands (`subagent`, `exit`, `reset`, `request-write`, `ask-user`, `copy-to-clipboard`). Returns `(handled: bool, formatted_output: str)`. Commands that terminate the session (`exit`, `copy-to-clipboard`) call `sys.exit()` in-process — EXCEPT for a subagent, where `exit` raises `SubagentExit` instead (so the orchestrator regains control). Dispatches `subagent`/`subagent ...` to `_handle_subagent_command()`. |
| `_handle_subagent_command(cmd_type, script)` | Handles the `subagent "<task>"` built-in. Rejects nested subagents (only an orchestrator may spawn). Parses the prompt with `shlex.split` (tolerating a leading `-m`) and an optional per-delegation budget override `--budget N` / `-b N` (positive float; invalid/missing value -> error block). Spawns a nested `Agent(is_orchestrator=False, is_subagent=True, model=subagent_model or DEFAULT_SUBAGENT_MODEL, budget=<resolved>)`, where `<resolved>` is `--budget` > `self.subagent_budget` (`--subagent-budget`) > 25% of the overall parent budget, clamped to remaining and floored at 0.01. Runs it, catches `SubagentExit`, and folds its `session_cost` into the parent's. Returns the subagent's **last 2** history messages (multimodal content replaced with `[Multimodal content omitted]`) inside a `=== SUBAGENT <uuid8> COMPLETED ===\nCost: $...` summary block. |
| `_print_cost_breakdown()` | Prints the end-of-session **COST BREAKDOWN**: the orchestrator's own-turn spend (`_orchestrator_cost`), then one line per spawned subagent (`uuid8`, spent, budget, truncated task) sourced from the `subagent_runs` ledger, then the folded `TOTAL SESSION SPEND` and remaining budget. Called on all top-level termination paths, each guarded by `not self.is_subagent`: the `exit` command branch and the `copy-to-clipboard` branch in `_handle_special_command` (both immediately before `sys.exit(0)`), the budget-exhaustion `break` in `run()`, and `run()`'s `KeyboardInterrupt` handler; never called by a subagent. |
| `_execute_script(cmd_type, script)` | Executes a bash or python script via `Sandbox.execute()` / `Sandbox.execute_python()`. First calls the pure helper `extract_timeout_directive(script)` which parses an optional first-line `# timeout: N` directive (N in [60, 600]) — a valid directive is scrubbed from the script and forwarded as the per-call `timeout=` kwarg; malformed/misplaced directives leave the ORIGINAL script intact (no data loss) and run verbatim with the default timeout (no teaching note). When the command actually times out (sandbox exit 124), appends a retry nudge (see `_build_timeout_nudge()`) reminding the model to use a first-line `# timeout: N` directive to extend the limit. Clamping of a valid out-of-range directive produces an advisory note. Scans sandbox output for `---START_ATTACHED_IMAGE-{uuid}---` and `---START_ATTACHED_AUDIO-{uuid}---` fences, strips base64 payloads, collects them in `self._pending_multimodal_images` / `self._pending_multimodal_audio`, and returns formatted output. Each image payload is size-checked BEFORE queueing: one larger than `MAX_IMAGE_BYTES` (20 MiB, decoded) is NOT attached; an actionable `[IMAGE TOO LARGE]` error (see `_build_oversize_image_error()`) is appended to the output so the model can resize/recompress and retry (size computed via `_image_payload_size()`, base64 length without full decode). On non-zero exit whose output references a `/tmp/` file with a file-not-found style error, appends a reminder that `/tmp/` is wiped each turn and `.bash_agent_tmp/` should be used instead (see `_build_tmp_file_warning()`). |
| `extract_timeout_directive(script)` | Pure string helper (no Agent/sandbox needed): parses an optional first-line `# timeout: N` directive from a BASH/PYTHON block body. Returns `(scrubbed_script, effective_seconds_or_None, note)`. Valid directives (case-insensitive key, positive base-10 int, first-line-only) are scrubbed; values are clamped to [BASH_TIMEOUT=60, MAX_COMMAND_TIMEOUT=600] with an advisory note when clamped. Malformed/misplaced directives (line 2+, space-before-colon, non-integer value, etc.) return the ORIGINAL script (no data loss) and are ignored silently — a mistyped directive is low-stakes and runs verbatim with the default timeout. Absent directives return `(script, None, None)`. |
| `_commit_execution_feedback(outputs)` | Bundles output blocks into a user message and appends to context. Builds structured multimodal content when `self._pending_multimodal_images` or `self._pending_multimodal_audio` is non-empty. |
| `_get_models_catalog()` | Fetches & caches the OpenRouter `/api/v1/models` catalog for ~1h. Returns a list of model dicts, or `[]` on API failure so callers fall back to safe defaults. Sharing one HTTP request across the multimodal/reasoning/context probes avoids three API calls at startup. |
| `_check_model_capabilities()` | Queries the OpenRouter models API to determine the model's supported input modalities. Sets `self.multimodal_capabilities` to a list like `["image"]`, or `None` for text-only models (or if the probe fails). |
| `_fetch_model_reasoning_info()` | Queries the OpenRouter models API for the model's reasoning support and sets `reasoning_supported_efforts`, `reasoning_mandatory`, `reasoning_default_effort`. Falls back to permissive defaults on network failure. |
| `_get_lowest_reasoning_effort()` | Returns the lowest usable reasoning level (order: none < minimal < low < medium < high < xhigh). **"none" (reasoning disabled) is treated as implicitly available whenever `reasoning_mandatory` is False**, even if the catalog's `supported_efforts` omits it — that list enumerates levels available *while reasoning is ON*, so a non-mandatory model can support disabling reasoning without reporting "none". Mandatory models never get "none"; unrecognized lists fall back to "medium". Used by `__init__` (to clamp "none"/unsupported requests) and by the max-tokens recovery path. |
| `_fetch_model_context_limit()` | Queries the OpenRouter models API for the model's `context_length` (tokens) and stores it on `model_full_context_tokens`. `__init__` then feeds that full window into `resolve_budget()` (plus the optional `--token-budget` override) to compute `self.context_limit`; with no override the budget defaults to a QUARTER of the window. On any failure/model miss the window stays `None` so `resolve_budget()` falls back to `config.CONTEXT_LIMIT` (or the equivalent percentage of the presumed default window). |

**The fenced-block regex pattern** (used in `_extract_blocks`):
- Bash: `---START_BASH_COMMAND-{uuid}---\n(.*?)\n---END_BASH_COMMAND-{uuid}---`
- Python: `---START_PYTHON_COMMAND-{uuid}---\n(.*?)\n---END_PYTHON_COMMAND-{uuid}---`

The agent strips leading/trailing whitespace from the captured code before execution.

**Output formatting:** Results are wrapped in:
```
---START_BASH_OUTPUT-EXIT_CODE_{n}-VISIBLE_{pct}%-{uuid}---
[output]
---END_BASH_OUTPUT-{uuid}---
```

**Special commands** must be the SOLE content of a bash block. They are intercepted in `_handle_special_command()` BEFORE sandbox execution. See the system prompt in `prompts.py` for the complete list.

**Error handling:** On API failure, the agent uses exponential backoff starting at 5s and doubling, capped at 160s max (`min(5 * 2^n, 160)` seconds). During the wait, the user can type `2x` + Enter to double `max_tokens` and retry immediately. This is handled via `select.select()` on stdin.

When `finish_reason == "length"` occurs and `choice.message.reasoning` contains partial thoughts, the agent performs a three-step recovery:
1. Temporarily appends `<thinking>{reasoning}</thinking>` as an assistant message and an instruction prompt as a user message.
2. Issues a follow-up completion request with `reasoning_effort="none"`.
3. Uses a `try...finally` block to pop both temporary recovery messages from `self.context.history` before returning the final response to the main loop.

When `finish_reason == "tool_calls"` occurs, the behavior is intentionally different:
1. Records the failed attempt as an assistant message (`[Invalid tool_calls attempt]`, including the tool call payload when available) and appends a user `[SYSTEM WARNING]` with the exact desired BASH/PYTHON fence syntax (live UUID interpolated).
2. `continue`s the `_get_llm_response()` loop with NO follow-up request and NO history cleanup — the correction is **permanently kept** in the conversation so the next LLM call sees what went wrong and replies with proper BASH/PYTHON blocks.
Unlike the `length` recovery, nothing here is temporary: the failed attempt and the warning remain in `history.json`.

**Budget tracking:** After each LLM call, cost is extracted from the API response (OpenRouter provides it natively). When `session_cost >= budget`, the loop exits. The check runs AFTER the turn's command has executed and its OUTPUT committed, and history is saved just before the check — so a budget break never strands an executed command without its output on disk (see `ContextManager` persistence note). The default budget is **mode-dependent**: a top-level orchestrator (`-o`) defaults to `DEFAULT_ORCHESTRATOR_BUDGET` ($0.20), everything else to `DEFAULT_BUDGET` ($0.10); an explicit `-b/--budget` (or constructor `budget=`) always wins. `Agent.remaining_budget()` returns the non-negative remainder; the `[Session Stats]` line reports `Budget: $used/$total ($left left)` whenever a finite budget is set, and the orchestrator system prompt advertises the total/used/remaining budget. **Per-agent cost breakdown on exit:** every spawned subagent is recorded in the `self.subagent_runs` ledger (`{uuid, task, budget, cost}`) so that when the TOP-LEVEL agent exits (the `exit` command's non-subagent branch, `copy-to-clipboard`, budget exhaustion via the `run()` loop's `break`, or Ctrl+C in `run()`) `_print_cost_breakdown()` prints each subagent's individual spend alongside the orchestrator's own-turn total (`self._orchestrator_cost`, incremented per own turn in `_record_response_usage` when `not is_subagent`). Because `session_cost` folds in subagent cost, the displayed orchestrator total plus the sum of ledger costs equals `TOTAL SESSION SPEND` exactly (no double counting). Subagents never print the breakdown.

---

### Configuration: `config.py`

All tunable constants. **Modify this file to change defaults.**

| Constant | Default | Where Used |
|----------|---------|------------|
| `DEFAULT_MODEL` | `"deepseek/deepseek-v4-pro"` | `agent.py` — fallback model |
| `DEFAULT_AUDIO_MODEL` | `"xiaomi/mimo-v2.6-flash"` | `agent.py` / `main.py` / `transcribe.py` — fallback model when `--audio` is passed (audio-capable input) and the audio-capable default used by `transcribe.py`'s text-only LLM fallback |
| `DEFAULT_ORCHESTRATOR_MODEL` | `"deepseek/deepseek-v4.1-flash"` | `agent.py` — fallback model for a top-level orchestration agent (when not overridden by `--model`/`--orchestrator-model`, `config.json`, or `OPENROUTER_MODEL`) |
| `DEFAULT_SUBAGENT_MODEL` | `"deepseek/deepseek-v4.1-flash"` | `agent.py` — fallback model for spawned subagents (overridable via `--subagent-model` or `config.json` `subagent_model`) |
| `SUBAGENT_HISTORY_PREFIX` | `"history_subagent_"` | `agent.py` — prefix for each subagent's dedicated history file (`history_subagent_<uuid8>.json`) so a nested run never overwrites the parent `history.json`. These are *ephemeral*: `cleanup_tmp_folder()` deletes them on a fresh session (preserved only under `--resume`/`--keep-tmp`). |
| `CONTEXT_LIMIT` | 327,680 tokens (fallback) | `context.py` / `token_budget.py` — *fallback* TOKEN ceiling (¼ of the 1,310,720-token DeepSeek v4 flash window). The runtime ceiling is normally model-derived by `agent.py` (`resolve_budget()`), optionally overridden via `--token-budget`. This constant (×4, the presumed default full window) is only used when the probe fails or the model isn't catalogued. |
| `CONTEXT_WARN_PERCENT` | 99% | `context.py` — % of the *instance* `context_limit` at which the one-time SCRATCHPAD-backup warning is injected |
| `SCRATCHPAD_LIMIT` | 80,000 chars | `context.py` — scratchpad truncation warning |
| `OUTPUT_LIMIT` | 10,000 chars | `agent.py` — output block truncation |
| `MAX_CODE_BLOCKS` | 1 | `agent.py` — max code blocks executed per LLM response |
| `BASH_TIMEOUT` | 60 seconds | `sandbox.py` — default session/block timeout. A single block may extend this up to `MAX_COMMAND_TIMEOUT` via a first-line `# timeout: N` directive in the block body. |
| `MAX_COMMAND_TIMEOUT` | 600 seconds | `agent.py` / `sandbox.py` — hard ceiling for the optional per-command `# timeout: N` directive. Values above this are clamped down (with an advisory note). |
| `DEFAULT_BUDGET` | 0.10 USD | `agent.py` — session cost limit for a standalone agent / subagent that received no explicit budget |
| `DEFAULT_ORCHESTRATOR_BUDGET` | 0.20 USD | `config.py` — session cost limit applied to a top-level orchestrator (`-o`) with no explicit `--budget`/`budget=` |
| `DEFAULT_SUBAGENT_BUDGET_FRACTION` | 0.25 | `config.py` — default share of the OVERALL parent budget granted to a spawned subagent, unless overridden by `--subagent-budget` or a per-command `subagent --budget N` |
| `MIN_SUBAGENT_BUDGET` | 0.01 USD | `config.py` — absolute floor for any derived subagent budget |
| `DEFAULT_REASONING_EFFORT` | `"low"` | `agent.py` — reasoning effort for OpenRouter (subagents / standalone agents) |
| `DEFAULT_ORCHESTRATOR_REASONING_EFFORT` | `None` | `config.py` / `agent.py` — top-level orchestrator reasoning effort; `None` means defer to the model's own built-in default (the LLM call omits `reasoning.effort`) |
| `DEFAULT_MAX_TOKENS` | 8192 | `agent.py` — max output tokens (subagents / standalone agents) |
| `DEFAULT_ORCHESTRATOR_MAX_TOKENS` | 16384 | `config.py` / `agent.py` — max output tokens for the top-level orchestrator (2x, for longer reasoning + plan documents) |
| `MAX_PIXELS` | 2,000,000 | `vision.py` — max image resolution |
| `MAX_IMAGE_BYTES` | 20 MiB (20,971,520) | `agent.py` / `vision.py` — max decoded image size attached to the conversation |
| `MODEL_PROVIDERS` | `{}` | `llm.py` — provider whitelist per model |
| `APP_URL` | `"https://github.com/geraldnilles/Bash-Agent"` | `llm.py`, `agent.py` — OpenRouter App Attribution (`HTTP-Referer`) |
| `APP_TITLE` | `"Bash Agent"` | `llm.py`, `agent.py` — OpenRouter App Attribution (`X-OpenRouter-Title`) |
| `APP_CATEGORIES` | `"cli-agent"` | `llm.py`, `agent.py` — OpenRouter App Attribution (`X-OpenRouter-Categories`) |

**Color constants** (`COLOR_CMD`, `COLOR_OUT`, etc.) are ANSI escape codes for terminal output. Only used in `agent.py`'s console display.

---

### Conversation Management: `context.py` → `class ContextManager`

Manages the message list (`self.history: List[Dict[str, str]]`), context pruning, scratchpad one-shot injection, and session persistence.

Constructor: `ContextManager(uuid_str, context_limit=None, model=None, history_file=None)` — `history_file` overrides the persistence path (defaults to `config.HISTORY_FILE`, i.e. `.bash_agent_tmp/history.json`); subagents pass a per-session file so a nested run never clobbers the parent's history. `model`
(an OpenRouter slug, e.g. `"deepseek/deepseek-v4-flash-0731"`) selects which
tokenizer `count_tokens` estimates against; when `None` it falls back to
`config.DEFAULT_MODEL`. `Agent` always passes its resolved model so pruning /
warning thresholds and the per-turn token stats share the same code path.

**Key responsibilities:**

1. **Message storage:** `add_message(role, content)` appends. The effective ceiling comes from the instance attribute `self.context_limit` (set by `Agent` from the model's `context_length`; defaults to the module constant `CONTEXT_LIMIT` when constructed bare).
   - **Context-limit warning:** once the conversation crosses `CONTEXT_WARN_PERCENT`% of the instance `context_limit` (99%), a one-time user-role message is injected telling the LLM to back up important notes to the SCRATCHPAD before the oldest ~20% of history is trimmed. Trimming is DEFERRED until the warning is confirmed — an ASSISTANT message must be added afterward (proving the model read the warning and issued its backup commands). It is acceptable to briefly exceed the ceiling to deliver the warning. `reset` re-arms the flags.
2. **Context pruning** (`_trim_context_if_needed()`): When TOTAL TOKENS (measured via `_history_tokens()`, which runs `bash_agent.tokenizer.count_tokens` per message with `self.model`) exceed the instance `context_limit`, incrementally trims the oldest messages down to 80% of that limit:
   - Multimodal messages (list content, e.g. `image_url` blocks) cannot be block-trimmed because the regex operations require strings (a list would raise `TypeError`). They are dropped entirely with no breadcrumb marker; surrounding context makes it obvious what happened.
   - Step 1: Delete the content of old `BASH_OUTPUT`/`PYTHON_OUTPUT` blocks entirely (replaced with `[BASH_OUTPUT DELETED TO SAVE CONTEXT]`)
   - Step 2: Truncate old `BASH_COMMAND`/`PYTHON_COMMAND` blocks to 80 chars
   - Step 3 (failsafe): Drop the oldest message entirely
   - Uses hysteresis (targets 80%) to avoid thrashing on every message
3. **Scratchpad one-shot injection** (`get_scratchpad_block()`): Reads `SCRATCHPAD.md` and returns a fenced block with a `VISIBLE_{pct}%` header (truncated at `SCRATCHPAD_LIMIT` with an `[ERROR]` suffix when oversized). `Agent.run()` calls it once for a fresh session's first user message — NOT re-injected on later changes.
4. **Persistence** (`save_history()` / `load_history()`): Serializes `{uuid, history}` to `.bash_agent_tmp/history.json`. Called after every message AND again immediately after `parse_and_execute()` commits a turn's output — critically, BEFORE the budget check can `break` the loop. This guarantees an executed command's OUTPUT block is on disk even when that very turn exhausts the budget, so `--resume` never loads a dangling assistant command with no matching BASH/PYTHON_OUTPUT block. Loaded on `--resume`.

**Content TOKEN calculation** (`ContextManager._content_tokens(content, model=None)`): Text (strings and `{"type": "text"}` parts) is tokenized with the model's vendor-neutral local tokenizer (`bash_agent.tokenizer.count_tokens(text, model=model)` — no character heuristics). The `_history_tokens()` instance method sums every message through that same static helper using `self.model`, and `add_message` / `_trim_context_if_needed` / the per-turn stats all call `_history_tokens()` so a single code path does the measurement. `image_url` parts are charged 1000 tokens/MEGAPIXEL from the decoded data URL; `input_audio` parts 400 tokens/MINUTE from parsed MP3 frames (both cached). Undecodable payloads fall back to flat TOKEN estimates (800 image / 6000 audio). NEVER scales with the raw base64 payload size.

---

### Tokenizer: `tokenizer.py` → `count_tokens`

Provides the **fast LOCAL** token estimate the ContextManager needs *before* any
provider round-trip returns a real `usage.prompt_tokens` count. Estimation is
**model-aware**: it tries the most accurate OFFLINE tokenizer for the model's
family first, then falls back through a provider-neutral path to a character
heuristic:

1. **Known family tokenizers** (offline, exact):
   * OpenAI-family slugs (bare `gpt-4o`, `openai/gpt-4o`, `gpt-oss-120b`,
     `o1`, `gpt-5`, …) → **tiktoken `encoding_for_model`** (e.g. `gpt-4o` →
     `o200k_base`, `gpt-oss-120b` → `o200k_harmony`). A leading `openai/`
     provider prefix is stripped *before* the lookup because LiteLLM's own
     `open_ai_chat_completion_models` catalog contains only bare names — it
     would otherwise remap `openai/gpt-4o` to `gpt-3.5-turbo`/`cl100k_base`,
     silently losing the 4o family's encoding.
   * `gemini/*` and `google/gemini*` → **tiktoken `o200k_base`** as the best
     OFFLINE proxy for Gemini's real (256k-vocab) SentencePiece tokenizer,
     which is not open/downloadable. `o200k_base` tracks Gemini's density on
     multilingual/emoji text far better than LiteLLM's generic `cl100k_base`
     (the encoding every unknown slug otherwise collapses onto).
2. **Provider-neutral LiteLLM path** (`litellm.token_counter`) for any other
   slug — this includes `deepseek/...` (the former bundled `deepseek-tokenizer`
   dependency was REMOVED) — understands OpenRouter slugs and degrades to a
   bundled tiktoken BPE for unregistered ones.
3. **Measured chars/token heuristic** (~3.5 chars/token) as a last resort when
   no tokenizer library is available, so the system never hard-fails or
   requires a network round-trip just to estimate.

- **`count_tokens(text, model=None) -> int`** — `model` (an OpenRouter slug)
  selects the tokenizer; `None` falls back to `config.DEFAULT_MODEL`. Empty
  text returns 0; results are cached by `(model, text)` in a bounded dict so
  hysteresis pruning (which re-measures the same strings repeatedly) does not
  re-encode each pass.
- **Lazy imports** — `litellm` and `tiktoken` are each imported lazily (never
  at module import) so merely importing this module stays light and works
  offline when extra deps are absent. Immediately after
  a successful `litellm` import the module forces
  `litellm.disable_hf_tokenizer_download = True` so the LiteLLM path stays
  deterministic/offline (bundled tiktoken, never a Hugging Face download).
- **Graceful degradation** — any step that is unavailable or raises falls
  through to the next; the last resort never hard-fails.

**Historical note:** earlier code divided character counts by a nominal 8
(undercounting real BPE token pressure > 2×), then pinned to a bundled
DeepSeek-only `deepseek-tokenizer`, then went model-agnostic through LiteLLM
(which collapses almost every non-bare slug onto the generic `cl100k_base`).
The current implementation restores true model-family fidelity offline for the
OpenAI/Gemini families while remaining vendor-neutral (LiteLLM) for everything
else, including `deepseek/...` — the `deepseek-tokenizer` dependency was
removed and DeepSeek slugs now go through LiteLLM.

### Sandbox Execution: `sandbox.py` → `class Sandbox`

Wraps `bwrap` (bubblewrap) for isolated command execution.

**Constructor:** Takes `scratchpad_path`, an optional session-default `timeout` override (CLI `-t`; falls back to `config.BASH_TIMEOUT` = 60), optional `uuid`/`multimodal_capabilities` flags, and an **`is_orchestrator: bool = False`** flag. Individual `execute` / `execute_python` calls may override the timeout per-call via their `timeout=` kwarg (up to the caller's discretion; `agent.py` clamps it to `MAX_COMMAND_TIMEOUT` = 600).

**Isolation posture by role (`is_orchestrator`):**

| Aspect | Subagent / direct (`is_orchestrator=False`) | Orchestrator (`is_orchestrator=True`) |
|---|---|---|
| Working directory | `os.path.abspath(".")` (project root) | `os.path.abspath(".")` (project root) |
| Readable tree | whole host root, read-only (`--ro-bind / /`) | whole host root, read-only (identical) |
| `approved_write_paths` | `[project root]` | `[.bash_agent_tmp]` |
| Writable tree | project tree (bound rw) | **only `.bash_agent_tmp/`** (bound rw); everything else stays read-only |
| `request_write()` | normal interactive prompt | always rejected: `(False, "Orchestrator agent cannot request write access outside .bash_agent_tmp. Delegate file changes to a subagent.")` |

The sandbox stores the working dir as `self._workdir`; both `execute()` and `execute_python()` build their `--chdir` and isolation flags from the role via `Sandbox._bwrap_common()` / `Sandbox._role_args()`. **Every role shares the same READABLE tree**: `_bwrap_common()` binds the whole host root read-only (`--ro-bind / /`), so the orchestrator can `cat`/`ls`/`grep` the project, read `AGENTS.md`, and run the semantic `search` tool exactly like a subagent. The ONLY role difference is which directory `_role_args()` punches back in as writable (`--bind`): the project tree for subagents/direct mode, or `.bash_agent_tmp/` for the orchestrator. Nothing outside `.bash_agent_tmp/` ever becomes writable for an orchestrator, so code edits are still delegated to subagents. The venv's `bin/` is prepended to `PATH` (resolved from the package location, not the launch cwd, so `bagent -o` works from any directory) so CLI tools such as `vision` stay discoverable.

**`execute(script_content: str, timeout: int = None) -> (exit_code, output)`**: Writes the script to a temp file in `.bash_agent_tmp/`, then runs:
```
bwrap --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp --tmpfs /var/tmp \
  --unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup-try --die-with-parent \
  --bind {approved_paths}   (subagent/direct: project root;
                             orchestrator: .bash_agent_tmp only) \
  --setenv PATH {host_path} [--setenv OPENROUTER_API_KEY ...] \
  --chdir {self._workdir} /bin/bash {script_path}
```

**`execute_python(script_content: str, timeout: int = None) -> (exit_code, output)`**: Same as `execute()` but runs `python3` (preferring the venv's python3 if it exists) and sets `PYTHONPATH`.

**`request_write(path: str) -> (bool, str)`**: Interactive prompt for expanding `approved_write_paths`.

**Key details:**
- Temp scripts are created in `.bash_agent_tmp/` (NOT host `/tmp`) so the sandbox can access them
- `stderr` is merged into `stdout` via `subprocess.STDOUT` — output is always a single string
- Both `execute` and `execute_python` accept an optional per-call `timeout` kwarg.
  When provided (a positive int), it overrides `self.timeout` for that single
  invocation; otherwise `self.timeout` (from CLI `-t` or `config.BASH_TIMEOUT`)
  applies. On `TimeoutExpired`, the banner reports the ACTUAL applied seconds
  (the per-call override when used). Non-int / `< 1` values fall back to
  `self.timeout`.
- Timeout produces exit code 124 (matching `timeout` command convention)
- The host `PATH` and `OPENROUTER_API_KEY` are forwarded into the sandbox environment
- When `uuid` is set, `BASH_AGENT_UUID` is forwarded. `BASH_AGENT_MULTIMODAL` is set to a comma-separated list of the model's input modalities (e.g. `image` or `image,audio`, empty string when text-only) so tools like `vision.py` and `transcribe.py` can emit attached-image / attached-audio payloads

---

### LLM Adapter: `llm.py`

Abstraction layer over the OpenRouter backend. Normalizes payloads and request shaping.

**`get_llm_client()`**: Returns a cached `openai.OpenAI` client instance configured with `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL`.

**`get_attribution_headers()`**: Returns the OpenRouter App Attribution headers (`HTTP-Referer`, `X-OpenRouter-Title`, `X-OpenRouter-Categories`) built from the `APP_URL`, `APP_TITLE`, and `APP_CATEGORIES` config constants. These identify this application on OpenRouter's analytics dashboards and public model rankings. Used by every OpenRouter-backed request (chat, embedding, and the model-metadata probes in `agent.py`). Note: `search.py` is now fully local and makes no OpenRouter calls.

**Session id (cache routing)**: `set_session_id()` / `get_session_id()` manage a module-level session identifier. `Agent.__init__()` calls `llm.set_session_id(self.uuid)` once the session UUID is resolved (fresh or resumed), so ALL OpenRouter calls in one session (chat and embedding) carry the same `session_id`. (`search.py` no longer makes OpenRouter calls — it embeds locally and never touches `llm.get_session_id()`.) OpenRouter uses this for consistent request routing, improving prompt-cache hits. When unset, no `session_id` key is added to any payload.

**`create_chat_completion(model, messages, max_tokens, extra_body, reasoning_effort)`**: The main LLM call:
- Injects `extra_headers = get_attribution_headers()` on every request
- Injects `session_id` into `extra_body` (when a session id is set)
- Injects `reasoning.effort` into `extra_body`
- Injects `provider.only` whitelist from `MODEL_PROVIDERS` config

**`create_embedding(model, input_texts)`**: Thin wrapper for remote (OpenRouter) embedding generation. Attaches `extra_headers = get_attribution_headers()` and `session_id` (when set) on every request. NOTE: `search.py` no longer uses this — semantic search embeds locally via `bash_agent/embeddings.py`.

---

### System Prompt: `prompts.py`

Generates the massive system prompt that defines the agent's behavior. Key function:

**`get_system_prompt(uuid, cwd, scratchpad_path, role_text, multimodal_capabilities, is_subagent=False)`**:
- Returns a formatted string with all protocol rules
- When `is_subagent=True`, appends a `## SUBAGENT ROLE` section telling the model it is a focused subagent: inspect/edit/test with normal commands, give a concise final summary, then emit `exit` (a bash block); write long reports to `.bash_agent_tmp/`
- Injects the session UUID, working directory, current date
- Conditionally includes native-image attach instructions when `"image"` is in `multimodal_capabilities` (e.g. `["image"]`); otherwise includes the text-only vision fallback instructions
- Conditionally includes `role_text` if a `ROLE.md` file exists
- Includes rules for: execution blocks, output metadata, special commands, file editing, semantic search, vision, transcription, PDF processing, scratchpad usage, workflow & error recovery

**`get_orchestrator_system_prompt(uuid, scratchpad_path, subagent_model=None, multimodal_capabilities=None)`**:
- Returns the dedicated prompt for a top-level **Orchestrator** (`Agent(is_orchestrator=True)`).
- Defines the persona (technical lead / project manager that delegates rather than edits), the READ-ANYWHERE / WRITE-ONLY-`.bash_agent_tmp` environment constraints (including the "delegate even initial exploration" push), the `request-write` lockout, and the `subagent "<task>"` built-in (with a concrete example).
- Advertises `vision` via a `## VISION CAPABILITIES` section (shares `_build_vision_section()` with `get_system_prompt()`, so it picks native-attach vs text-only wording from `multimodal_capabilities`).
- Includes its own `## SEMANTIC SEARCH` section: because the orchestrator CAN read the tree, it may run `search` itself to sharpen delegation prompts (or delegate the search when it would flood its context).
- Documents the orchestrator workflow: EXPLORE (prefer a delegated exploration subagent) → PLAN (persist the roadmap in `SCRATCHPAD.md`) → DISPATCH one `subagent` block per turn → REVIEW the last-2-messages summary → ITERATE → FINISH with `exit`.
- Optionally states the subagent model via `subagent_model`.
- Fence markers are assembled procedurally from `_S`/`_E`/`_U`/`_fence` helpers so no literal UUID-fenced sample is embedded in the source (keeps the protocol unambiguous).

**If modifying agent behavior, this is the most impactful file.** The prompt is ~4000 tokens and defines the entire protocol.

---

### Utilities: `utils.py`

| Function | Purpose |
|----------|---------|
| `cleanup_tmp_folder()` | Removes contents of `.bash_agent_tmp/` except protected files (SCRATCHPAD.md, ROLE.md, vim_prompt.md, embeddings.json, search_disabled, history.json, clipboard_blacklist.txt, config.json). Per-subagent histories (`history_subagent_*.json`) are **NOT** protected — they are stale-session debris and are deleted, so they do not accumulate across fresh sessions (kept only under `--resume`/`--keep-tmp`, since cleanup is skipped then). |
| `copy_project_to_clipboard(file_paths=None, ignore=None, include=None)` | Copies project files to system clipboard as XML-like tagged format. `file_paths`/`include` and `ignore` accept **gitignore-syntax globs** (implemented by the shared `bash_agent.ignore.GitIgnoreMatcher`); `.gitignore`, clipboard blacklist, and user ignores are flattened into one last-match-wins rule list. `--files` is a deprecated alias of the `include` param. Returns the full composed clipboard text (prefix + file blocks + directory tree + suffix) whether or not the clipboard write succeeded, so callers can count its tokens without re-reading the clipboard. |
| `get_clipboard_content()` | Reads from system clipboard (supports xclip, wl-paste, pbpaste) |
| `get_vim_prompt()` | Reads user input from a temporary vim file |
| `is_binary_file(file_path)` | Checks if a file is binary (by extension or null byte detection) |

---

### Semantic Search: `search.py` (+ `embeddings.py`, `install_models.py`)

Standalone CLI (`search` command). Indexes the project directory using a
**local** embedding model — Google's `google/embeddinggemma-2` driven by the
Rust `egemma2` runtime. There are **no network calls at query time** and no
remote re-ranking.

**Architecture:**
1. Embeddings are cached in `.bash_agent_tmp/embeddings.json` keyed by file path
   (the `_model` key records the backend id; a change invalidates the cache)
2. File hashes detect changes — only changed/new files are re-embedded
3. Documents are embedded as `title: {title} | text: {content}` (the file path
   is the title) and the query with the `SearchQuery` prompt. EmbeddingGemma is
   trained with distinct prompts, which materially improves ranking. Note the
   `Document` prompt in the model config expands to a *hardcoded*
   `title: none | text: `, so it is NOT used for corpus items — the prefix is
   built by `embeddings.format_document()` instead and `prompt_name` is omitted
   (using both would double the prefix and bury the real title)
   - `EMBEDDING_MODEL_ID` carries a format version (`...-2#fmt2`), so a cache
     written before titles existed is invalidated exactly once and never mixed
     with title-aware vectors
4. On query: embed the query, compute cosine similarity against every stored
   document vector, sort descending, return top N. Ranking is **cosine-only**.
5. Files excluded by `.gitignore` patterns and common binary directories
   (`venv/`, `node_modules/`, `.git/`, etc.) are skipped
6. A sentinel file `.bash_agent_tmp/search_disabled` disables search entirely

**Multimodal indexing (image / audio / video):** media files are embedded into
the SAME 768-d shared space as text, so a text query can retrieve an image.
- `embeddings.modality_for_path(path)` dispatches purely on (case-insensitive)
  extension: `IMAGE_EXTENSIONS`, `AUDIO_EXTENSIONS` (`.wav`), transcode-only
  audio (`AUDIO_TRANSCODE_EXTENSIONS`: mp3/flac/ogg/...), `VIDEO_EXTENSIONS`.
  `.svg` is intentionally NOT an image (it is text).
- **A bare `str` is always embedded as TEXT** by the backend; media must be
  passed as a `{modality: abspath}` dict (`embed_input_for_media()`) or a
  `pathlib.Path`. `LocalEmbedder.embed()` passes paths/dicts through
  unconverted for this reason.
- `LocalEmbedder.embed_media(paths, transcode_audio=True)` embeds with
  **`prompt_name=None`** (a text prompt shifts media vectors out of the shared
  space) and caps files at `MAX_MEDIA_BYTES` (32 MiB).
- Non-WAV audio is transcoded by `transcode_audio_to_wav()` to 16 kHz mono
  s16le WAV, cached under `<cwd>/.bash_agent_tmp/media_cache/` and keyed on
  absolute path + size + mtime + the `MAX_AUDIO_SECONDS` cap.
  **`ffmpeg` MUST be run with `stdin=subprocess.DEVNULL`**: `capture_output`
  only redirects stdout/stderr, so an inherited TTY stdin makes ffmpeg block
  reading the terminal and the whole indexing run hangs. (Regression test:
  `test_transcode_audio_to_wav_argv_and_cache`.)
- `search.py` stores a per-record `"modality"` (`text|image|audio|video`)
  alongside `hash`/`embedding`; `EMBEDDING_FORMAT_VERSION` is unchanged (old
  text-only DBs stay valid and gain modality on re-embed).
- CLI: `--media` / `--no-media` (default enabled), `--max-media-files N`
  (default 200 new media per run), `--no-audio-transcode`. A media file passed
  as the *query* is embedded with its own tower (no prompt); with `--no-media`
  it falls back to a text query. Media failures are non-fatal (warn + skip);
  only `ModelNotInstalledError` aborts.

**Entry point:** `search.main()` — parses args, orchestrates indexing + query.
One `LocalEmbedder` is created per run (model loads once).

**Indexing progress:** when new/changed files must be embedded, `main()` prints
progress to **stderr** (stdout stays reserved for results so piping is safe):
a `Embedding N new/changed file(s)...` header, a `  [i/N] <path>` line per file
(flushed so it appears live), and a `Done: embedded N file(s).` trailer. An
up-to-date rerun emits nothing. The pre-existing per-batch/found-files messages
remain gated behind `--debug`.

**Key functions:**
- `load_embeddings_db()` / `save_embeddings_db()` — JSON persistence
- `get_all_files(root_dir)` — walks directory tree, applies exclusion rules
- `get_file_hash(path)` — MD5 hash for change detection
- `get_file_content(file_path, root_dir, max_chars)` — reads file content (truncated)
- `fetch_embedding(embedder, texts, prompt_name, titles=None)` — wrapper over
  `embedder.embed`; when `titles` is given (documents) it delegates to
  `embed_documents()` so the `title: ... | text: ...` prefix is applied
- `cosine_similarity(a, b)` — numpy dot product of normalized vectors

**Local backend (`bash_agent/embeddings.py`):**
- `LocalEmbedder` lazily spawns `egemma2` on first `embed()`; constructing it is
  cheap and does NOT import `egemma2`.
- Spawn contract: `egemma2 --device cpu --model-dir DIR --max-tokens 2048 serve
  --threads 4 --small-threads 4`, with `RAYON_NUM_THREADS=4`,
  `EGEMMA2_MODEL_DIR=DIR`, `HF_HUB_OFFLINE=1` forced in the environment.
- **CPU + FP32 + 4 cores** are hard requirements (`precision=None` → no
  `--tf32`/`--bf16`, which are CUDA-only knobs).
- `get_embedder(**kwargs)` returns a cached singleton; `reset_embedder()` closes
  and clears it (used by tests).
- `embed_documents(texts, titles=None)` → formats each input as
  `title: {title} | text: {content}` via `format_document()` (empty/absent
  title → `title: none`, which is byte-identical to the stock `Document`
  prompt) and embeds with **no** `prompt_name` to avoid a double prefix;
  `embed_query(text)` → `SearchQuery` prompt.
- `format_document(content, title=None)` — builds the document prefix and
  collapses whitespace runs in the title so a multi-line path cannot break the
  `title: ... | text: ...` framing.
- `model_dir()` precedence: `BASH_AGENT_MODEL_DIR` > `EGEMMA2_MODEL_DIR` >
  `default_model_dir()` (`$XDG_DATA_HOME/bash-agent/models/embeddinggemma-2`,
  i.e. `~/.local/share/bash-agent/models/embeddinggemma-2` by default).
- `model_available(path)` → True only when BOTH `config.json` and
  `model.safetensors` exist.
- `ensure_model(download=False)` raises `ModelNotInstalledError` with an
  actionable `bagent-download-model` hint when the weights are absent.
- **Auto-download is OFF by default.** A plain `search` run never pulls the
  1.5 GB weights at query time. Escape hatches:
  `BASH_AGENT_AUTO_DOWNLOAD_MODEL=1` opts in; `BASH_AGENT_NO_AUTO_DOWNLOAD=1`
  forces off (and wins over the opt-in).

**Model installer (`bash_agent/install_models.py`, `bagent-download-model`):**
- One-time `huggingface_hub.snapshot_download` into the shared model dir with
  `allow_patterns=["*.json", "*.jinja", "model.safetensors"]` (~1.5 GB).
- `download()` short-circuits cheaply when the model is already present.
- `main()` supports `--model-dir`, `--revision`, `--force`, and `--check`
  (exit 0 if installed, 1 if not).
- Installed alongside the optional `egemma2[hub]` extra by the root
  `install.sh` (`SKIP_MODEL_DOWNLOAD=1` skips the weights step).

**Model dir layout (what the binary reads):**
```
~/.local/share/bash-agent/models/embeddinggemma-2/
├── config.json            # required (marker)
├── model.safetensors      # required (~1.49 GB, LFS)
├── tokenizer.json / tokenizer_config.json / special_tokens_map.json
├── sentence_*.jinja        # prompt templates (Document / SearchQuery)
└── ...small config json
```

---

### Vision: `vision.py`

Standalone CLI (`vision` command). Sends images to an LLM for description/analysis.

**Flow:**
1. The sandbox is launched with `BASH_AGENT_UUID` and `BASH_AGENT_MULTIMODAL` environment variables (set by `Sandbox` from `Agent` state).
2. When `BASH_AGENT_MULTIMODAL` includes `image` and a session UUID is present, `vision.py` emits a fenced base64 payload (`---START_ATTACHED_IMAGE-{uuid}---`) on stdout instead of calling the API.
3. `agent.py:_execute_script()` scans all sandbox output for these fences, strips the base64 from the visible output/context, and collects them in `self._pending_multimodal_images`. Images exceeding `config.MAX_IMAGE_BYTES` (20 MiB decoded) are rejected at this point (not attached) and an actionable error is surfaced for the model to correct. `vision.py` also fails fast (exit 1, stderr) when the encoded image would exceed the same cap.
4. If images were collected, the user message is built as a structured content array with `image_url` blocks; otherwise it stays plain text.
5. When the env vars are absent (standalone CLI or text-only model), `vision.py` runs its original OpenRouter call to a hosted vision endpoint.
   The call passes `max_tokens=config.DEFAULT_MAX_TOKENS` and `reasoning_effort=config.DEFAULT_REASONING_EFFORT`, and the reply is unwrapped via the shared reasoning-safe helper `llm.extract_message_content(choice)` (falls back to `message.reasoning` / `message.model_extra["reasoning"]` when `.content` is `None`, and raises `ValueError` rather than printing the literal `None`).

**Key functions:**
- `encode_image(path)` — opens image, saves as PNG, base64-encodes
- `check_image_size(path)` — validates total pixels <= `MAX_PIXELS`

---

### Transcription: `transcribe.py`

Standalone CLI (`transcribe` command). Sends audio files to an LLM for transcription.

**Flow:**
1. Reads the audio file, checks size (default max 50 MB)
2. Auto-converts to mono MP3 via ffmpeg for broader backend compatibility
3. When `BASH_AGENT_MULTIMODAL` includes `audio` and a session UUID is present, emits a fenced base64 MP3 payload (`---START_ATTACHED_AUDIO-{uuid}---`) on stdout instead of calling the API.
4. `agent.py:_execute_script()` scans all sandbox output for these fences, strips the base64 from the visible output/context, and collects them in `self._pending_multimodal_audio`.
5. If audio was collected, the user message is built as a structured content array with `input_audio` blocks; otherwise it stays plain text.
6. When the env vars are absent (standalone CLI or text-only model), base64-encodes and sends to the LLM with a transcription prompt (or custom prompt via `-p`). The fallback model defaults to `config.DEFAULT_AUDIO_MODEL` (module constant `transcribe.MODEL_ID`, surfaced as the `-m/--model` default) — the same audio-capable slug selected by `bagent --audio`; an explicit `-m/--model` overrides it. The call passes `max_tokens=config.DEFAULT_MAX_TOKENS` and `reasoning_effort=config.DEFAULT_REASONING_EFFORT`, and the reply is unwrapped via the shared reasoning-safe helper `llm.extract_message_content(choice)` (the default `xiaomi/mimo-v2.6-flash` is a reasoning model, so `.content` may be `None` with the text in the reasoning channel; a truly empty reply raises `ValueError` instead of printing `None`).
7. Optional: includes context files (`-c file1.md file2.md -- audio.opus`)

---

### Voice Memos: `memo.py`

Standalone CLI (`memo` command). Records audio from PipeWire microphones.

**Flow:**
1. Lists available audio sources via `pactl list sources short`
2. Records WAV via `pw-record` to a temp file
3. Converts to Opus (default) or MP3 via `ffmpeg`
4. Outputs timestamped file: `YYYY-MM-DDTHHMMSS_DURATION.opus`

**Supports:** source selection (`-s`), duration limit (`-d`), format choice (`-f opus|mp3`).

---

## Hierarchical Orchestrator / Subagent Mode

The default run mode is a **two-tier hierarchy**. A high-capability (expensive)
model acts as the top-level **Orchestrator**; a fast/cheap model does tactical
work as a **Subagent**. The orchestrator never touches project files directly —
it can only see `.bash_agent_tmp/` — and instead delegates every read/edit/test
task via the `subagent` built-in.

```
       User CLI (`bagent`, direct/standalone mode by default)
                          │
                          ▼
        Orchestrator  (is_orchestrator=True, expensive model)
          Sandbox: whole root READABLE (--ro-bind / /), writable ONLY
                   .bash_agent_tmp/, workdir=project root,
                   venv/bin on PATH (vision CLI + search + imports)
          Prompt:  get_orchestrator_system_prompt()   (runs warmup exchanges)
          Plans in .bash_agent_tmp/SCRATCHPAD.md; may read/search the repo
          itself but delegates all edits
                          │  emits:  subagent "<task>"
                          ▼
        Subagent  (is_subagent=True, is_orchestrator=False, cheap model)
          Sandbox: home read-only, workdir=project root, writes=project root
          Prompt:  get_system_prompt(..., is_subagent=True)
          Reads/edits/tests, then emits `exit`
                          │  raises SubagentExit()
                          ▼
        Orchestrator receives the subagent's LAST 2 messages + folded cost
                          │
                          ▼
                    iterate / verify / exit
```

### Roles and flags

| Constructor arg | Default | Effect |
|---|---|---|
| `is_orchestrator` | `True` | Selects write-locked isolation (whole root readable; only `.bash_agent_tmp/` writable), orchestrator prompt, and the delegated-workflow instructions. Warmup runs for every role (the orchestrator can read the repo, so the warmup listings are meaningful). `Agent(is_orchestrator=False)` restores the legacy single agent. |
| `is_subagent` | `False` | Marks a nested worker. Its `exit` raises `SubagentExit` (not `sys.exit`), it uses the subagent prompt section, and it persists to its own history file. |
| `subagent_model` | `None` | Explicit subagent slug (CLI `--subagent-model`) → else `config.json subagent_model` → else `DEFAULT_SUBAGENT_MODEL`. |
| `subagent_budget` | `None` | Global default USD budget per spawned subagent (CLI `--subagent-budget`). When `None` a subagent gets `DEFAULT_SUBAGENT_BUDGET_FRACTION` (25%) of the overall budget; a per-command `subagent --budget N` still wins. |

CLI: `-o` / `--orchestrator` enables the hierarchy (direct/standalone is
the default); `--orchestrator-model`
overrides the orchestrator's model (alias of `--model` in orchestrator mode);
`--subagent-model` sets the worker model; `--subagent-budget <USD>` sets the
  default per-subagent budget (25% of the overall budget when omitted);
  `-b/--budget <USD>` sets the overall budget (0.20 in orchestrator mode,
  0.10 otherwise, when omitted).

### Lifecycle and cost

- `Agent._handle_special_command()` recognizes `subagent` / `subagent ...` and
  routes to `Agent._handle_subagent_command()`.
- Only an orchestrator may spawn — a subagent attempt returns a
  `Subagents cannot spawn nested subagents` error block.
- The task is parsed from the block with `shlex.split` (quotes survive; an
  optional leading `-m` is tolerated) and a missing prompt is an error.
- An optional per-delegation budget override is accepted as `--budget <USD>`
  (alias `-b <USD>`, also `--budget=<USD>` / `-b=<USD>`); the value must be a
  positive number or the command returns an error block.
- The subagent runs in-process via a nested `Agent(is_orchestrator=False,
  is_subagent=True, keep_tmp=True, model=self.subagent_model or
  DEFAULT_SUBAGENT_MODEL, budget=<resolved>)`. The resolved budget defaults to
  `DEFAULT_SUBAGENT_BUDGET_FRACTION` (25%) of the OVERALL parent budget,
  clamped to the parent's remaining budget and floored at `MIN_SUBAGENT_BUDGET`
  (0.01). Precedence: per-command `subagent --budget N` (`-b N`) >
  `--subagent-budget` (`self.subagent_budget`) > 25% default. An unbudgeted
  parent spawns an unbudgeted subagent.
- A `SubagentExit` from the child is caught; the child's `session_cost` is added
  to the parent's in a `finally` so cost is always aggregated.
- The orchestrator's command output is the child's **last 2** conversation
  messages (list/multimodal content rendered as `[Multimodal content omitted]`),
  wrapped in a `=== SUBAGENT <uuid8> COMPLETED ===` banner with the cost.

### Design decisions (do not regress)

- The CLI defaults to standalone single-agent (direct) mode; the orchestrator
  hierarchy is opt-in via `-o`/`--orchestrator`. At the library level `Agent()`
  still defaults to `is_orchestrator=True`, so code/tests that need the
  single-agent loop pass `is_orchestrator=False` explicitly.
- Warmup runs for **every role** (including orchestrators) — the orchestrator sandbox reads the whole root, so its warmup listings are meaningful.
- Subagents **never** `sys.exit`; they raise `SubagentExit`.
- Subagent history is isolated in `history_subagent_<uuid8>.json`.
- Orchestrator isolation = **read the whole host root, write ONLY `.bash_agent_tmp/`**. Every role shares `_bwrap_common()`'s `--ro-bind / /`; `_role_args()` binds just the approved write path back in rw (project root for subagents/direct mode, `.bash_agent_tmp/` for the orchestrator). This lets the orchestrator `cat`/`ls`/`grep` the repo and run `search` while still being unable to modify anything outside its scratch dir, so code edits are delegated to subagents. The venv's `bin/` is prepended to `PATH` (resolved from the package location) so `vision`/`search`/imports work for any launch cwd. Hardware devices (`config.SANDBOX_DEVICES`: `/dev/usbtmc0`, `/dev/ttyUSB0`) are bound with `--dev-bind-try` **only for subagents / direct (standalone) agents** — device access is write access to hardware, so it follows the same role split as project writes; an orchestrator gets NO device binds (`Sandbox._device_args()` returns `[]`) and must delegate device I/O to a subagent. bwrap cannot expose a char device read-only (`--ro-bind`/`--remount-ro` force `nodev`, making every open fail EACCES), so for the orchestrator the nodes are simply absent inside the private `/dev`.

---

## Data Flow Diagram

```
User CLI (main.py)
    │
    ▼
Agent.run() loop
    │
    ├─► ContextManager.add_message("user", task)
    ├─► llm.create_chat_completion(history)     ──► OpenRouter API
    │       │
    │       ▼ (LLM response with fenced blocks)
    │
    ├─► Agent.parse_and_execute(response)
    │       │
    │       ├─► _extract_blocks()               ──► Parse UUID-fenced blocks
    │       ├─► _handle_special_command()       ──► subagent │ exit │ reset │ request-write │ ask-user │ copy-to-clipboard
    │       │       └─► (subagent) _handle_subagent_command ──► nested Agent(is_subagent=True) ──► SubagentExit ──► last 2 msgs + cost
    │       ├─► _execute_script()               ──► extract_timeout_directive ──► Sandbox.execute / execute_python(timeout=?)
    │       │       ├─► image fences extracted  ──► _pending_multimodal_images
    │       │       ├─► audio fences extracted  ──► _pending_multimodal_audio
    │       │       ├─► clamp note appended     ──► trailing [SYSTEM WARNING]
    │       │       └─► timeout nudge (exit 124) ──► retry with `# timeout: N`
    │       ├─► _commit_execution_feedback()    ──► ContextManager.add_message (text or multimodal)
    │       │
    │       ▼ (output blocks injected into conversation)
    │
    ├─► ContextManager.add_message("assistant", response)  ── confirms warning
    ├─► ContextManager.add_message("user", output)           ── may inject warning
    ├─► ContextManager._trim_context_if_needed()  (hysteresis pruning, deferred until warning confirmed)
    ├─► ContextManager.save_history()            ──► history.json (assistant command)
    ├─► ContextManager.save_history()            ──► history.json (executed OUTPUT, BEFORE budget check)
    ├─► _handle_turn_budget_and_stats()          ── break here if session_cost >= budget
    │
    └─► Loop continues until exit or budget exhausted
```

---

## Key Conventions

### 1. UUID-Fenced Protocol
- The session UUID is generated once at `Agent.__init__()` and embedded in ALL fenced block markers
- Fresh sessions are pre-filled with two scripted example exchanges (`WARMUP_TURNS` in `agent.py`) to teach new models the block format; edit those templates carefully — they are validated by the production parser at runtime
- Regex patterns in `_extract_blocks()` must match the exact UUID
- The UUID is persisted in `history.json` for session resumption

### 2. File Paths
- The agent's working directory is the project root (where `main.py` was invoked) for **every** role. The whole host root is readable inside the sandbox, but only the approved write path is writable: the project tree for subagents / direct (standalone) mode, or `.bash_agent_tmp/` for an **orchestrator** (everything else is read-only, so its repo writes fail).
- `.bash_agent_tmp/` is the ONLY writable scratch space (besides the project root)
- Subagent histories use `history_subagent_<uuid8>.json` so a nested run never overwrites the parent `history.json`
- Temp files for sandbox execution MUST be created inside `.bash_agent_tmp/` (not host `/tmp`) because the sandbox mounts a throwaway `--tmpfs /tmp`, so a host `/tmp` path would be invisible inside the sandbox

### 3. Output Truncation
- `OUTPUT_LIMIT` (10,000 chars) caps any single output block
- Truncation preserves first and last 5,000 characters, joining them with a single-line `TRUNCATION_BANNER` fence (`--⚠️⛔⚠️-OUTPUT_TRUNCATED_HERE-{uuid}-⚠️⛔⚠️--`) in the same dash-fence style as the START/END markers, so the break point is unmistakable yet costs almost no tokens
- The `VISIBLE_{pct}%` header tells the LLM how much was shown

### 4. Context Pruning
- Uses 80% hysteresis: only prunes when over the instance `context_limit` (model-derived; falls back to the `CONTEXT_LIMIT` constant), prunes down to 80% of that ceiling
- Token pressure is measured by `ContextManager._history_tokens()`, which runs `count_tokens(content, model=self.model)` over every message, so local accounting stays consistent with the selected model's tokenizer
- System prompt (index 0) is NEVER pruned
- Old OUTPUT blocks are deleted first (biggest savings), then COMMAND blocks are truncated, then entire messages are dropped

### 5. Sandbox Properties
- `--ro-bind / /`: the whole host filesystem is READABLE but read-only inside
  the sandbox — this applies to **every** role, so the orchestrator can read and
  `search` the project just like a subagent.
- `--bind {approved_write_paths}` punches the role's write directory back in
  read/write: the project tree for subagents / direct standalone mode, or
  `.bash_agent_tmp/` for the orchestrator. Nothing outside the approved path is
  ever writable; an orchestrator's repo writes fail with "Read-only file
  system".
- `--dev-bind-try {SANDBOX_DEVICES}` exposes host device nodes (`/dev/usbtmc0`,
  `/dev/ttyUSB0`) for **subagents / direct standalone agents only** (via
  `Sandbox._device_args()`); an **orchestrator** gets no device binds, so the
  nodes are absent in its private `--dev` and it cannot drive the hardware.
  `--dev-bind-try` ignores missing nodes, so hosts without the hardware are
  unaffected. (bwrap cannot bind a char device read-only: `--ro-bind` and
  `--remount-ro` add `nodev`, which blocks every open with EACCES.)
- `--tmpfs /tmp` + `--tmpfs /var/tmp`: throwaway, isolated temp filesystems
- `--chdir` is the project root for every role
- writable `--bind` paths: dynamically expanded via `request-write` — which orchestrators are forbidden from using
- `--unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup-try`: private
  namespaces; `--die-with-parent` ties the container to the client process so
  a client-side timeout tears down the WHOLE process tree (e.g. a runaway
  `sleep 999`) — so no transient-unit reaping is needed.
  Timeouts still surface as exit 124 with a partial-output banner.

### 6. Model / Token / Reasoning Priority (per key)

Settings resolve independently per key: CLI flag > `.bash_agent_tmp/config.json` > environment variable > hard-coded default.

**Model key, by role.** Subagents ignore the user's model config/env entirely (the orchestrator owns that choice): explicit `model` arg > `subagent_model` arg / `config.json subagent_model` > `DEFAULT_SUBAGENT_MODEL`. Orchestrators and direct (standalone) agents follow:

1. CLI flags (`--model`/`--orchestrator-model`, `--max-tokens`, `--reasoning-effort`, `--token-budget`) — always win (`--orchestrator-model` becomes the effective `model` in orchestrator mode)
2. Optional persistent file `.bash_agent_tmp/config.json` (loaded by `config_file.py`; survives tmp-folder cleanup). Model key order: `orchestrator_model` (in orchestrator mode) > `model`. `subagent_model` selects the worker slug.
3. `OPENROUTER_MODEL` environment variable (model key only)
4. `--audio` flag — selects `DEFAULT_AUDIO_MODEL` when no model was chosen above (model key only)
5. Hard-coded defaults in `config.py` (`DEFAULT_ORCHESTRATOR_MODEL` for orchestrators, else `DEFAULT_MODEL` / `DEFAULT_AUDIO_MODEL`; bounded by `DEFAULT_ORCHESTRATOR_MAX_TOKENS` (16384) for the top-level orchestrator, else `DEFAULT_MAX_TOKENS` (8192). Reasoning: the top-level orchestrator defaults to the model's own built-in reasoning level (`DEFAULT_ORCHESTRATOR_REASONING_EFFORT = None`), while subagents/standalone agents default to `DEFAULT_REASONING_EFFORT` (`"low"`))

Note: an explicit CLI `--reasoning-effort default` is a real choice that overrides the file; inside the file it means "defer to the model's built-in default".

---

---

### History Viewer: `history.py`

Standalone CLI (`bhistory` command). Prints the **text** contents of agent
history JSON files in a readable, colorized form. Image/audio payloads are
summarized as compact placeholders — base64 is never dumped.

**Flow:**
1. Resolves target files: explicit path args (globs allowed) or, by default,
   `config.HISTORY_FILE` (the orchestrator history). With `-a/--all`, every
   `config.SUBAGENT_HISTORY_PREFIX*.json` in `.bash_agent_tmp/` is appended.
2. Prints a per-file header (`basename | session uuid | N message(s)`).
3. Prints each message labeled by role (`[SYSTEM]`/`[USER]`/`[ASSISTANT]`),
   each in a unique color (system=`COLOR_CMD` cyan, user=`COLOR_COST` green,
   assistant=`COLOR_PY_CMD` magenta) via the shared `COLOR_RESET`.
4. `content` may be a plain string or a block list; text is printed as-is,
   `image_url`/`input_audio` become `<Image payload (image/png, N bytes)>` /
   `<Audio payload (mp3, N bytes)>` (legacy bare-string forms handled), and
   unknown block types render as `<type payload>`.
5. Missing/malformed files warn on stderr and are skipped (never crash);
   exit code is non-zero only when nothing could be loaded.

**Flags:** `-a/--all`, `-t/--truncate N`, `--no-color` (also honors the
`NO_COLOR` env var).

**Key functions:**
- `resolve_paths(files, include_all)` — expands globs + subagent files
- `load_history(path)` — safe JSON load with shape validation
- `print_history(path, data, use_color, truncate)` — renders one file
- `_format_image_block` / `_format_audio_block` — placeholder builders

## Adding a New Built-in Tool

To add a new tool (like `vision` or `search`):

1. **Create a new module** in `bash_agent/` (e.g., `bash_agent/foo.py`) with a `main()` function
2. **Register it** in `pyproject.toml` under `[project.scripts]`:
   ```toml
   foo = "bash_agent.foo:main"
   ```
3. **Update the system prompt** in `prompts.py` to document the new tool for the LLM
4. **Pass agent state via environment variables** (e.g., `Sandbox` already exposes `BASH_AGENT_UUID` and `BASH_AGENT_MULTIMODAL`); have your tool emit `---START_ATTACHED_IMAGE-{uuid}---` (image) or `---START_ATTACHED_AUDIO-{uuid}---` (audio) fenced payloads on stdout if it needs to inject multimodal content, and `agent.py` will parse and attach them automatically.
5. **Add test/example** if applicable

---

## Common Pitfalls When Editing

- **Regex escaping in `_extract_blocks()`**: The fenced block patterns use raw strings (`r"..."`). Be careful with the UUID interpolation — it's a literal string, not a regex group.
- **`bwrap` isolation flags**: Changing the bind/mount/namespace flags can loosen (or break) isolation. Always test with a command that tries to write to `/etc` to confirm sandboxing.
- **Context pruning off-by-one**: The system prompt is at index 0. Pruning iterates from index 1. Don't change this without understanding the trimming loop.
- **Scratchpad one-shot injection**: `Agent.run()` calls `ContextManager.get_scratchpad_block()` once at the start of a FRESH session (skipped on `--resume` since history already carries it). The block is prepended to the first user message. It is NOT re-injected on later changes — the LLM re-reads via `cat` when it needs a refresh. `get_scratchpad_block()` applies the `SCRATCHPAD_LIMIT` truncation (80k chars) with an honest `VISIBLE_%` header.
- **ContextManager uses a BOUND `count_tokens`**: `bash_agent/context.py` does
  `from bash_agent.tokenizer import count_tokens`, binding the name into its own
  module namespace. To fake/patch token counting for ContextManager tests it is
  NOT enough to patch `bash_agent.tokenizer.count_tokens` — you must patch
  `bash_agent.context.count_tokens` too. (`tests/helpers/fakes.py` exposes the
  reusable `DeterministicTokenCounts` patcher that covers both seams.)
- **Multimodal content format**: When `multimodal_capabilities` includes `"image"` and/or `"audio"`, images/audio attached via `vision.py`/`transcribe.py` cause the agent to construct content as a list of content blocks `[{"type": "text", ...}, {"type": "image_url", ...}, {"type": "input_audio", ...}]` instead of a plain string. The `ContextManager._content_tokens()` method and pruning logic must handle both formats.
- **Orchestrator defaults**: at the library level `Agent()` is still an orchestrator by default (`is_orchestrator=True`), but the CLI now defaults to direct/standalone mode and opts into the hierarchy via `-o`/`--orchestrator`. To exercise repo-root WRITES or `request-write`, construct the agent with `is_orchestrator=False` — an orchestrator can now READ the whole repo (and runs warmup), but its only writable path is `.bash_agent_tmp/`. Do not change the `Agent()` library default.
- **Subagent `exit` must not `sys.exit`**: Inside `_handle_special_command`, the `exit` handler branches on `self.is_subagent` and raises `SubagentExit`. Keep that branch — a subagent calling `sys.exit(0)` would tear down the orchestrator's process.
- **Cost aggregation is in a `finally`**: `_handle_subagent_command()` adds the child's `session_cost` to the parent even if the child raises. Don't move that line into the `try` body, or a crashed subagent's spend would be lost.
- **`FakeSandbox` has no `.timeout`**: agent code reads `getattr(self.sandbox, "timeout", None)` when constructing a child; keep that defensive access.
- **Per-role history files**: subagents pass `history_file=.../history_subagent_<uuid8>.json` to `ContextManager`. If you change the persistence path logic in `context.py`, preserve that override so nested runs don't clobber `history.json`.

---

## Dependencies

```
openai           # LLM client (OpenRouter)
litellm          # Vendor-neutral token counting (token_counter; lazy import)
numpy            # Embedding similarity calculations
Pillow           # Image resizing for vision
requests         # HTTP calls for other tools; search.py no longer HTTPs but keeps the import for the test harness
```

All are declared in `pyproject.toml`. Note: `litellm` is imported lazily by
`tokenizer.py` so merely importing the tokenizer module stays light and works
offline when litellm is absent. The project uses `setuptools` as the build
backend.

---

## Testing

A formal offline test suite lives in `tests/` (stdlib `unittest`, run via the
project venv). See `tests/AGENTS.md` for the full inventory and implementation status:

```bash
./venv/bin/python -m unittest discover -s tests -v          # everything
./venv/bin/python -m unittest discover -s tests/unit -v     # fast unit tests only
```

When making changes:
1. Run the unit suite — it must stay green; add/extend tests for new behavior
   following the mocking seams documented in `tests/AGENTS.md`
2. Test with `bagent -m "Run ls and tell you what you see"` for live protocol validation
3. Test sandbox changes with a command that tries to write to `/etc` (should fail)
4. Test context pruning by artificially lowering `CONTEXT_LIMIT` and running a long session
5. Test resume with `bagent --resume` after a short session
6. Test the hierarchy with `bagent -m "Use a subagent to check the git status and list all .py files in bash_agent/"` (requires `OPENROUTER_API_KEY`): the orchestrator should emit a `subagent` block, the subagent should run the commands in the repo root and report back, and the orchestrator should receive the subagent's last 2 messages. The unit contracts live in `tests/unit/test_subagent.py`.

---

## Environment

- **Required**: `OPENROUTER_API_KEY`
- **Required**: Linux with `bubblewrap` (`bwrap`) and user-namespace support
- **Optional**: `OPENROUTER_MODEL`
- **Build tools**: `pipewire-utils` (for `memo`), `ffmpeg` (for `memo`), `poppler-utils` (for PDF processing in sandbox), `xclip` or `wl-paste` (for clipboard features)
