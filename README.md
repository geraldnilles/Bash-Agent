# Bash Agent

> **Give the LLM a terminal, a few safety rules, and let it rip.**

Bash Agent is an autonomous LLM agent that does real work on your Linux machine using **only Bash and Python** as its tools. No sprawling plugin ecosystems, no fragile JSON tool-calling schemas, no Docker overhead — just a language model, a sandboxed shell, and a simple text-based protocol.

---

## Why This Exists

Most AI coding agents suffer from the same problems:

| Problem | Bash Agent's Solution |
|---------|----------------------|
| **JSON tool-calling is brittle** — escaping multi-line scripts with quotes, variables, and special characters into a single JSON string is painful for LLMs | **Fenced Markdown blocks** — the LLM writes raw, unescaped Bash or Python inside UUID-fenced blocks. No escaping, no JSON parser failures. |
| **Docker sandboxing is heavy** — spinning up containers per command is slow and resource-intensive | **Native `bubblewrap` sandbox** — a lightweight `bwrap` container with a read-only system view provides genuine isolation with near-zero overhead |
| **Context windows overflow** — long agent sessions burn tokens and degrade performance | **Intelligent context pruning** — mimics a terminal scrollback buffer, aggressively trimming old output while preserving recent context |
| **The agent goes rogue** — unrestricted file writes are dangerous | **Dynamic permission gating** — the agent must explicitly `request-write` for any file outside its working directory, and the human approves or denies |

---

## What It Can Do

The agent operates entirely through the command line. Since it has access to a real Linux environment, it can:

- **Read, write, edit, and search files** using standard tools (`grep`, `sed`, `awk`, `find`, `git`)
- **Write and execute Python scripts** for complex logic
- **Use tools** like `curl`, `wget`, `jq`, `pandoc` (and install packages into the project venv)
- **Browse the web** via `curl` and parse HTML
- **Analyze images** using built-in vision capabilities
- **Transcribe audio** using built-in transcription
- **Record voice memos** from your microphone (PipeWire)
- **Semantically search** your codebase with embedding-based retrieval
- **Inspect history** — colorized, role-labeled dump of any history JSON (`bhistory`, `bhistory -a`)
- **Persist memory** between turns via a `SCRATCHPAD.md` file
- **Delegate work to subagents** — opt in with `-o` to run as a planning orchestrator that hands tactical tasks to cheaper worker agents
- **Resume sessions** — stop and pick up exactly where you left off

---

## Quick Start

### Prerequisites

- **Linux** with `bubblewrap` (the sandbox depends on `bwrap`)
- **Python 3.8+**
- **An OpenRouter API key** ([get one here](https://openrouter.ai/keys))

### Installation

```bash
git clone https://github.com/geraldnilles/Bash-Agent
cd Bash-Agent
python3 -m venv venv
. venv/bin/activate

# Recommended: one-shot installer (installs the local embedding extra and
# downloads the ~1.5 GB embedding model once).
./install.sh

# ...or do it by hand:
# pip install -e '.[local-embeddings]'   # adds the `egemma2` runtime
# bagent-download-model                  # fetches google/embeddinggemma-2
```

`search` needs the optional `local-embeddings` extra and its model weights.
The weights live in a shared, per-user directory
(`~/.local/share/bash-agent/models/embeddinggemma-2`, honouring
`XDG_DATA_HOME`) so the download happens only once per machine. If you skip
this step, `search` exits with an actionable error telling you to run
`bagent-download-model` — it will **not** silently download 1.5 GB at query
time.

### Configuration

Set your API key:

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

Optionally, set a default model:

```bash
export OPENROUTER_MODEL="deepseek/deepseek-v4-pro"
```

### Run It

```bash
# Interactive — prompts for your task
bagent

# One-shot — pass a task directly
bagent -m "Fix the bug in auth.py where users can bypass login"

# From clipboard — copy a task, then run
bagent --paste

# Execute a plan from clipboard (writes it to SCRATCHPAD.md first)
bagent --execute

# Resume your last session
bagent --resume

# Generate a git commit message for recent changes
bagent --commit
```

### Debugging

With `bwrap --die-with-parent`, a crashed or timed-out command tears
down its whole process tree automatically, so there is no stray sandbox
process or service left behind to clean up.

---

## How It Works (In 60 Seconds)

1. **You give it a task.** The agent receives your objective and a detailed system prompt explaining the protocol.
2. **The LLM responds** with a fenced code block:

   ```
   ---START_BASH_COMMAND-{uuid}---
   ls -la
   ---END_BASH_COMMAND-{uuid}---
   ```

3. **The agent executes it** in an ephemeral `bwrap` sandbox and returns the output:

   ```
   ---START_BASH_OUTPUT-EXIT_CODE_0-VISIBLE_100%-{uuid}---
   total 108
   -rw-r--r--  1 user user 16676 Mar 26 14:15 agent.py
   ...
   ---END_BASH_OUTPUT-{uuid}---
   ```

4. **The LLM sees the output** and decides on the next command. This loop continues until the task is complete.

**Each command runs in a fresh shell** — there's no persistent bash process. If the agent needs to `cd` or set variables, it includes those in each block.

### Safety by Default

The agent's sandbox has **read-only access** to your entire system. It can only write to:
- The project directory (`/home/gerald/Code/Bash-Agent/`)
- The `.bash_agent_tmp/` directory

If it needs to modify anything else, it must ask:

```
---START_BASH_COMMAND-{uuid}---
request-write /etc/nginx/nginx.conf
---END_BASH_COMMAND-{uuid}---
```

You approve or deny interactively.

In **orchestrator mode** (`-o`) the top-level agent can still *read* everything,
but its write access is narrowed to `.bash_agent_tmp/` only (and `request-write`
is disabled) — all project edits are delegated to subagents, which run with the
full project read/write sandbox above.

---

## Key Features in Depth

### Hierarchical Orchestrator / Subagent Mode

By default the agent runs as a single **standalone agent** — one model does
everything, with full project read/write access. The opt-in **two-tier
hierarchy** is enabled with `-o` / `--orchestrator`. In that mode the top-level
agent becomes an **Orchestrator**: a high-level planner whose sandbox can READ
your whole project (so it can `grep`, `cat`, and run the semantic `search` tool)
but may WRITE only inside `.bash_agent_tmp/` (`request-write` disabled). Any
edit to project code, and every heavy tactical task, is delegated to focused
**Subagents** via the built-in `subagent` command:

```
---START_BASH_COMMAND-{uuid}---
subagent "Find all instances of deprecated API calls in src/ and report back"
---END_BASH_COMMAND-{uuid}---
```

A subagent's budget can be set per delegation with `--budget <USD>` (alias
`-b`), e.g. `subagent --budget 0.05 "..."`. By default it is 25% of the
overall session budget (capped at what remains).

Each subagent runs with full project read/write access in the standard sandbox,
performs the task, then `exit`s. The orchestrator receives the subagent's last
two messages (plus its cost, folded into the session budget) and continues
planning. Because tactical detail stays in the subagent's own context and only a
compact summary flows back, the orchestrator's context stays small and cheap.

Enable the hierarchy with `-o` / `--orchestrator`, and use a high-capability
model for planning and a fast/cheap one for execution:

```bash
bagent -o --orchestrator-model deepseek/deepseek-v4-pro \
          --subagent-model deepseek/deepseek-v4.1-flash \
          -m "Refactor the tokenizer into two modules and run the tests"
```

Standalone single-agent mode (one model does everything) is the default, so no
flag is needed:

```bash
bagent -m "Run ls and tell me what you see"
```

### Vision (Image Analysis)

If your chosen model supports native image input (GPT-4V, Claude, Gemini models via OpenRouter, etc.), the agent can analyze images directly:

```bash
vision architecture_diagram.png
```

For text-only models, the `vision` command falls back to a multi-modal model on OpenRouter and prints a text-based representation of the image. You can add a specific prompt if you want more than just a basic image-to-Markdown OCR task.

```bash
vision -p "Extract all SQL table names from this ERD" schema.png
```

### Audio Transcription

Pass `--audio` to run the agent on the audio-enabled default model (`DEFAULT_AUDIO_MODEL` in `config.py`) instead of the standard text default. An explicit `--model`, a `config.json` `model` entry, or the `OPENROUTER_MODEL` env var still take precedence.

If your chosen model supports native audio input, the agent can attach audio files directly to the conversation:

```bash
transcribe meeting_recording.opus
```

For text-only models (or when invoked standalone), the `transcribe` command falls back to a separate audio-capable OpenRouter model — `DEFAULT_AUDIO_MODEL` from `config.py`, overridable with `-m/--model` — and prints the resulting text transcription. You can add a specific prompt or provide context files:

```bash
transcribe -p "List all action items from this meeting" status_call.mp3
transcribe -c notes.md -- meeting_recording.opus
```

### Voice Memo Recording

This is a simple tool i wrote for quickly recording audio which can be used by
your agent.

```bash
memo                      # Interactive — pick mic, record until Ctrl+C
memo -d 30               # Record exactly 30 seconds
memo -l                  # List available microphones
memo -s "Yeti Stereo"    # Use a specific mic
```

### Semantic Code Search

```bash
search "where is the authentication logic" -n 5
search "database connection pooling" -n 10
```

Embeddings are computed **locally** with Google's
[EmbeddingGemma-2](https://huggingface.co/google/embeddinggemma-2) model
(`google/embeddinggemma-2`) via the Rust `egemma2` runtime — no network calls
are made at query time.

- **Local & private:** every query runs on your machine.
- **CPU / FP32:** full-precision float32 on the CPU (no TF32/BF16, which are
  CUDA-only knobs).
- **Capped at 4 cores:** `--threads 4 --small-threads 4` plus
  `RAYON_NUM_THREADS=4`, so indexing never oversubscribes the machine.
- **Separate query/document prompts:** queries use the `SearchQuery` prompt,
  and documents are indexed as `title: {title} | text: {content}` with the file
  path as the title — the format the
  [model card](https://huggingface.co/google/embeddinggemma-2) prescribes.
  (The stock `Document` prompt only ever expands to `title: none`, so it is
  formatted by hand rather than passed as a prompt name.)
- **Weights downloaded once:** to
  `~/.local/share/bash-agent/models/embeddinggemma-2` (XDG-aware) and shared
  across every project. Fetch them with `bagent-download-model` (run by
  `install.sh`).

It indexes your entire project tree and updates incrementally. Override the
model location with `BASH_AGENT_MODEL_DIR` (highest precedence) or
`EGEMMA2_MODEL_DIR`; opt into a first-use download with
`BASH_AGENT_AUTO_DOWNLOAD_MODEL=1` (or force it off with
`BASH_AGENT_NO_AUTO_DOWNLOAD=1`).

**Multimodal indexing**

Media files are indexed alongside your code by default, into the **same**
embedding space — so a text query can match an image, and you can use a media
file itself as the query (`search screenshot.png` finds visually similar files).

- **Images:** `.png` `.jpg` `.jpeg` `.webp` `.gif` `.bmp` `.tif` `.tiff`
- **Audio:** `.wav` is embedded natively; `.mp3` `.flac` `.ogg` `.m4a` `.aac`
  `.opus` `.wma` are transcoded to 16 kHz mono WAV with `ffmpeg` first
- **Video:** `.mp4` `.mov` `.mkv` `.webm` `.avi` `.m4v` (needs `ffmpeg`/`ffprobe`)

Notes:

- **Caps:** media files above **32 MiB** are skipped, and at most
  **200** *new* media files are embedded per run (`--max-media-files N`).
- **Prompts:** media vectors are computed with **no prompt** — a text prompt
  measurably shifts them out of the shared space. Text documents keep the
  `title: {title} | text: {content}` prefix.
- **Audio is WAV-native:** non-WAV audio requires `ffmpeg` on your `PATH`; audio
  longer than **30 s** is truncated.
- **Opt out:** `--no-media` indexes text only; `--no-audio-transcode` skips
  non-WAV audio instead of shelling out to `ffmpeg`.
- Media indexing costs ~5–6 s per image, ~9–10 s per video and ~1.5 s per WAV on
  4 threads, which is why the caps exist.

### History Viewer

Inspect what the agent (and its subagents) actually said, with every role in a
distinct color and base64 image/audio payloads replaced by compact placeholders:

```bash
bhistory                     # top-level/orchestrator history
bhistory -a                  # orchestrator + every subagent history
bhistory .bash_agent_tmp/history_subagent_*.json
bhistory --no-color | less   # pipe-friendly, no ANSI escapes
bhistory -t 2000             # truncate each message to 2000 chars
```

Reads `.bash_agent_tmp/history.json` by default (`-a` also pulls in
`history_subagent_*.json`). Image and audio blocks print as
`<Image payload (image/png, 1234 bytes)>` / `<Audio payload (mp3, 4321 bytes)>`
— the raw base64 is never dumped. Missing or malformed files are skipped with a
warning rather than crashing.

### Session Resume

Crash your terminal? Hit Ctrl+C? No problem:

```bash
bagent --resume
```

The entire conversation history is persisted to `.bash_agent_tmp/history.json`.

### Budget Control

```bash
bagent -m "Refactor the entire codebase" --budget 0.50   # $0.50 USD max
```

When the budget is exhausted, the agent stops gracefully, and the per-turn
`[Session Stats]` line reports how much has been spent and how much remains
(`Budget: $used/$total ($left left)`).

The default budget depends on the mode:

- **Orchestrator mode** (`-o`) defaults to **$0.20**, because the orchestrator
  pays for its own planning turns *and* every subagent it delegates to.
- **Standalone mode** defaults to **$0.10**.

An explicit `-b`/`--budget` always wins.

#### Subagent budgets

In orchestrator mode each `subagent` delegation gets a budget of **25% of the
overall session budget** by default (clamped to whatever remains, floored at
$0.01). Override it per delegation with `--budget` (alias `-b`) on the
`subagent` command:

```
subagent --budget 0.05 "Run the flaky integration test and report the failure"
```

...or set a global default for every subagent with `--subagent-budget`. An
orchestrator is budget-aware: its system prompt states the total, used, and
remaining budget so it can keep the sum of its delegations within what is left.

### Context-Window Token Budget

By default the agent only uses 25% of the model's reported context window to leave generous headroom. Conversation accounting is done in real tokens using an **offline, model-aware** local estimate (OpenAI-family slugs like `gpt-4o`/`openai/gpt-4o` with tiktoken's `o200k`-family encoders; Gemini slugs through an `o200k_base` proxy for the not-open 256k-vocab SentencePiece; any other slug — including `deepseek/...` — through the provider-neutral `litellm.token_counter`, which itself degrades to a bundled tiktoken BPE; and finally a ~3.5 chars/token heuristic). Pruning / warnings are therefore accurate and track the model you actually run. Tune that budget with `--token-budget`, as an exact token count or a percentage of the model's full window:

```bash
bagent -m "Do a long task" --token-budget 50%        # half the model's context window
bagent -m "Deep refactor"  --token-budget 256K       # exactly 256,000 tokens
```

Absolute counts accept an optional `K`/`M` suffix (metric: `256K` = 256,000 tokens). A bare number is a plain token count.

---

## CLI Reference

| Flag | Description |
|------|-------------|
| `-m "task"` | Provide the task as a command-line argument |
| `-p, --paste` | Read task from clipboard |
| `-x, --execute` | Write clipboard to SCRATCHPAD.md and execute it |
| `-s, --clear-scratchpad` | Clear SCRATCHPAD.md before starting |
| `-k, --keep-tmp` | Preserve `.bash_agent_tmp/` between runs |
| `-d, --debug` | Dump full conversation to `/tmp/bash_agent_log.txt` |
| `--model <name>` | Override the default model (e.g., `openai/gpt-4o`) |
| `--orchestrator-model <name>` | Model slug for the top-level orchestrator (alias for `--model` in orchestrator mode). |
| `--subagent-model <name>` | Model slug subagents run on (default: a fast/cheap model). |
| `-o, --orchestrator` | Enable the opt-in orchestrator/subagent hierarchy mode. Default: standalone single-agent (direct) mode. |
| `--audio` | Use the audio-enabled default model instead of the standard default (ignored when `--model`, `config.json`, or `OPENROUTER_MODEL` select a model) |
| `--reasoning-effort <level>` | Set reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `default`. Default: `default` (model's own built-in level) for the orchestrator, `low` otherwise. |
| `--max-tokens <n>` | Override max output tokens (default: 16384 in orchestrator mode, 8192 otherwise) |
| `--token-budget <spec>` | Context-window token budget: absolute tokens (e.g. `327680`, `256K`, `1.5M`) or a percentage of the model's context window ending in `%` (e.g. `25%`). Defaults to 25% of the model window. |
| `-t, --timeout <n>` | Session default command timeout in seconds (default: 60). A single BASH/PYTHON block may override this up to 600s via a first-line `# timeout: N` directive. |
| `-b, --budget <n>` | Session cost budget in USD (default: $0.20 in orchestrator mode, $0.10 standalone) |
| `--subagent-budget <n>` | Default USD budget per spawned subagent (orchestrator mode). Default: 25% of the overall budget; a per-command `subagent --budget N` overrides it. |
| `-r, --resume` | Restore previous session and continue |
| `--commit` | Resume and auto-generate a git commit message |
| `-c, --copy-project` | Copy project files to clipboard (for sharing with other AIs) |
| `--include "<glob>,<glob>…"` | Files to copy, as gitignore-style globs (e.g. `src/**/*.py,README.md`). Omit to copy the whole project. `--files` is a deprecated alias. |
| `-i, --ignore "*.log,build/"` | Glob patterns to exclude, gitignore syntax, applied on top of `.gitignore` and the clipboard blacklist. `!` re-includes. |

`--include`/`--ignore` (and the in-agent `copy-to-clipboard`) share the
**same gitignore syntax** as `.gitignore` so there's just one thing to learn:
`*` never crosses `/`, `**` does, `?` matches a single non-`/` char, `[..]`
character classes, a trailing `/` means directory-only, a leading `/` (or a
pattern containing `/`) is anchored to the repo root, and a pattern without
`/` matches at any depth. All ignore layers (`.gitignore`, clipboard
blacklist, `--ignore`) are merged into one ordered rule list with
last-match-wins, so a later `!pattern` re-includes whatever an earlier rule
excluded. The agent command mirrors the CLI exactly:

```
copy-to-clipboard src/**/*.py,README.md            # glob include
copy-to-clipboard --ignore *.log,build/            # whole project minus globs
```

See **[Persistent Project Configuration](#persistent-project-configuration)** below for per-project settings that outrank env vars but lose to these flags.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | (required) | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `deepseek/deepseek-v4-pro` | Default model for OpenRouter |

---

## Persistent Project Configuration

For settings you want on every session in a given project, create `.bash_agent_tmp/config.json`. It persists between runs (cleanup never deletes it), needs no shell exports, and beats `OPENROUTER_MODEL` — while still losing to command-line flags for any key you pass explicitly.

```json
{
  "model": "deepseek/deepseek-v4-pro",
  "max_tokens": 16384,
  "reasoning_effort": "medium",
  "orchestrator_model": "deepseek/deepseek-v4-pro",
  "subagent_model": "deepseek/deepseek-v4.1-flash"
}
```

| Key | Values | Notes |
|-----|--------|-------|
| `model` | OpenRouter slug | Overrides `OPENROUTER_MODEL`; loses to `--model` |
| `max_tokens` | Positive integer | Overrides the default (16384 orchestrator / 8192 otherwise); loses to `--max-tokens` |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `default` | `default` defers to the model's built-in behavior (the orchestrator's own default); loses to `--reasoning-effort` |
| `orchestrator_model` | OpenRouter slug | Model for the top-level orchestrator; loses to `--orchestrator-model`/`--model` |
| `subagent_model` | OpenRouter slug | Model for spawned subagents; loses to `--subagent-model` |

**Precedence per setting:** CLI flag > `config.json` > environment variable > built-in default. Fallbacks are per-key: passing only `--max-tokens` leaves `model`/`reasoning_effort` from the file intact. Malformed files are skipped with a `[Config]` warning on stderr; invalid values are dropped individually.

---

## Philosophy

Bash Agent was built on a contrarian bet: **generalization beats specialization.** Rather than building a fragile web of purpose-built tools (ReadFile, WriteFile, SearchCode, RunTest, etc.), it gives the LLM exactly two tools — Bash and Python — and trusts it to figure out the rest. This mirrors how human developers actually work: we don't have a "ReadFile tool," we just use a terminal.

The UUID-fenced block protocol is opinionated by design. JSON tool calling forces LLMs to contort natural code into escaped strings. Fenced blocks let the model output exactly what a developer would type — no translation layer, no impedance mismatch.

---

## License

MIT
