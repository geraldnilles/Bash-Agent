#!/usr/bin/env python3

import os
import urllib.request
import json as json_module
import re
import sys
import time
import uuid
import select
import shlex
from typing import List, Dict

from bash_agent.prompts import get_system_prompt, get_orchestrator_system_prompt
from bash_agent.config import DEFAULT_MODEL, DEFAULT_AUDIO_MODEL, DEFAULT_ORCHESTRATOR_MODEL, DEFAULT_SUBAGENT_MODEL, SUBAGENT_HISTORY_PREFIX, OUTPUT_LIMIT, MAX_CODE_BLOCKS, COLOR_CMD, COLOR_OUT, COLOR_PY_CMD, COLOR_COST, COLOR_RESET, DEFAULT_REASONING_EFFORT, DEFAULT_MAX_TOKENS, DEFAULT_ORCHESTRATOR_REASONING_EFFORT, DEFAULT_ORCHESTRATOR_MAX_TOKENS, DEFAULT_BUDGET, DEFAULT_ORCHESTRATOR_BUDGET, DEFAULT_SUBAGENT_BUDGET_FRACTION, MIN_SUBAGENT_BUDGET, BASH_TIMEOUT, MAX_COMMAND_TIMEOUT, MAX_IMAGE_BYTES
from bash_agent.token_budget import parse_token_budget, resolve_budget
from bash_agent.utils import cleanup_tmp_folder, copy_project_to_clipboard, get_clipboard_content, get_vim_prompt
from bash_agent.config_file import load_config
from bash_agent import llm
from bash_agent.context import ContextManager
from bash_agent.sandbox import Sandbox
try:
    from bash_agent import sfx as _sfx
    _SFX_AVAILABLE = True
except Exception:
    _sfx = None
    _SFX_AVAILABLE = False

# ---------------------------------------------------------------------------
# Warmup exchanges
#
# Fresh sessions are pre-filled with two scripted assistant turns (each
# followed by its REAL sandbox output) so the model immediately sees concrete,
# correctly-formatted examples of the UUID-fenced protocol. This shortens the
# learning curve for models that struggle with the custom block format.
# Skipped entirely on --resume, since restored history already contains turns.
# Scripts are NOT duplicated here: _run_warmup_exchanges() parses each template
# with the production _extract_blocks() and executes whatever it extracts.
# ---------------------------------------------------------------------------
WARMUP_TURNS = [
    (
        "I'll start by getting oriented. First, let me check which Python "
        "version is available in the sandbox and print all 3rd-party PyPI "
        "packages currently installed here.\n\n"
        "---START_PYTHON_COMMAND-{uuid}---\n"
        "import sys\n"
        "from importlib import metadata\n"
        "\n"
        "print('Python', sys.version)\n"
        "stdlib = getattr(sys, 'stdlib_module_names', frozenset())\n"
        "seen = set()\n"
        "rows = []\n"
        "for dist in metadata.distributions():\n"
        "    name = dist.metadata.get('Name')\n"
        "    if not name or name.lower() in seen:\n"
        "        continue\n"
        "    seen.add(name.lower())\n"
        "    # Skip stdlib-only distributions (not real PyPI installs)\n"
        "    tops = set()\n"
        "    txt = dist.read_text('top_level.txt')\n"
        "    if txt:\n"
        "        tops.update(line.strip() for line in txt.splitlines() if line.strip())\n"
        "    if tops and tops <= stdlib:\n"
        "        continue\n"
        "    rows.append(name + '==' + dist.version)\n"
        "\n"
        "print()\n"
        "print('3rd-party PyPI packages installed in this sandbox:')\n"
        "for row in sorted(rows):\n"
        "    print(' ', row)\n"
        "print('total:', len(rows))\n"
        "---END_PYTHON_COMMAND-{uuid}---"
    ),
    (
        "Good. Now let me list the files in the current working directory to "
        "see what I'm working with.\n\n"
        "---START_BASH_COMMAND-{uuid}---\n"
        "ls -la\n"
        "---END_BASH_COMMAND-{uuid}---"
    ),
]


_TMP_ERROR_PATTERN = re.compile(
    r"("
    r"\bno such file\b"
    r"|\bnot found\b"
    r"|\bcannot (open|find|access|locate)\b"
    r"|\bcould not (open|find|access|locate)\b"
    r"|\bunable to (open|find|access|locate)\b"
    r"|\bfailed to (open|find|access|locate|read|write)\b"
    r"|\bdoes not exist\b"
    r")",
    re.IGNORECASE,
)

def _build_tmp_file_warning(exit_code: int, output: str) -> str | None:
    """
    Detect a failed command that referenced a /tmp/ path and return a reminder
    that /tmp/ is wiped after every turn, or None when no reminder is needed.

    The heuristic only fires when ALL of the following are true:
      * the command exited non-zero (failure)
      * the output references /tmp/
      * the output contains a familiar file-not-found style error phrase
    """
    if exit_code == 0:
        return None
    if "/tmp/" not in output:
        return None
    if not _TMP_ERROR_PATTERN.search(output):
        return None

    return (
        "\u26a0\ufe0f [SYSTEM WARNING] The command failed because it referenced a file under /tmp/\n"
        "The /tmp/ folder is refreshed after every turn on THIS host and does not persist between turns.\n"
        "If you need a temporary file that lasts the whole session, write it into the "
        ".bash_agent_tmp/ folder in the project directory instead."
    )


_TIMEOUT_DIRECTIVE_RE = re.compile(
    r"""^[ \t]*#[ \t]*timeout:[ \t]*(?P<value>[0-9]+)[ \t]*(?:\r?\n|$)""",
    re.IGNORECASE,
)


def extract_timeout_directive(script: str) -> tuple[str, "int | None", str | None]:
    """
    Parse an optional per-command timeout directive from a code block body.

    A VALID directive is the first line of the body:

        # timeout: 240

    Returns a 3-tuple (scrubbed_script, effective_seconds_or_None, note):
      * scrubbed_script   - script with a *valid* directive line removed;
                            everything else is returned UNCHANGED.
      * effective_seconds - an int in [BASH_TIMEOUT, MAX_COMMAND_TIMEOUT]
                            when a valid directive was found, else None.
      * note              - advisory text when a valid directive was clamped to
                            the allowed range, else None.

    Rules (see ROADMAP / AGENTS.md protocol):
      - A VALID directive MUST be the first line of the body and formatted as
        ``# timeout: N`` (case-insensitive key, positive base-10 integer).
      - Values below BASH_TIMEOUT are clamped up to BASH_TIMEOUT.
      - Values above MAX_COMMAND_TIMEOUT are clamped down to that ceiling.
      - Anything else (including a directive misplaced on line 2+ or a
        malformed first-line directive) is treated as ordinary script content:
        it runs verbatim with the default timeout and produces no note.
    """
    if not script:
        return script, None, None

    first_line = script.split("\n", 1)[0]
    m = _TIMEOUT_DIRECTIVE_RE.match(first_line)
    if not m:
        return script, None, None

    # Regex only matches base-10 digits, so int() cannot fail.
    requested = int(m.group("value"))

    # Valid directive: strip it from the body.
    remaining = script[len(m.group(0)):]

    # Remove any leading blank lines that may have followed the directive.
    scrubbed = remaining.lstrip("\r\n")

    note = None
    effective = requested
    if requested < BASH_TIMEOUT:
        effective = BASH_TIMEOUT
        note = (
            "# timeout: N is clamped to the minimum of "
            f"{BASH_TIMEOUT}s (requested {requested}s)."
        )
    elif requested > MAX_COMMAND_TIMEOUT:
        effective = MAX_COMMAND_TIMEOUT
        note = (
            "# timeout: N is clamped to the maximum of "
            f"{MAX_COMMAND_TIMEOUT}s (requested {requested}s)."
        )

    return scrubbed, effective, note


def _build_timeout_nudge(
    cmd_type: str, exit_code: int, effective_seconds: int
) -> "str | None":
    """
    Return a short nudge when a command actually timed out (exit code 124),
    telling the model it may retry with a longer per-command timeout via the
    first-line ``# timeout: N`` directive. Returns None for every other exit.

    ``cmd_type`` is "BASH" or "PYTHON"; ``effective_seconds`` is the timeout
    the sandbox actually applied to this block (the directive value when one
    was used, otherwise the session/block default).
    """
    if exit_code != 124:
        return None
    return (
        f"\u26a0\ufe0f [SYSTEM WARNING] The {cmd_type} command timed out after "
        f"{effective_seconds} seconds (only partial output is shown above).\n"
        f"If you want to retry with a longer timeout, add a first-line "
        f"`# timeout: N` directive to your {cmd_type} block (N in "
        f"[{BASH_TIMEOUT}, {MAX_COMMAND_TIMEOUT}]), e.g. `# timeout: 240`."
    )


def _image_payload_size(data_url: str) -> int:
    """
    Return the decoded (raw image file) size in bytes for an ATTACHED_IMAGE
    payload. ``data_url`` is normally ``data:image/png;base64,<b64>`` but a
    bare base64 string is tolerated too.

    The size is estimated from the base64 length (each 4 base64 chars encode
    3 bytes, minus trailing ``=`` padding) so a multi-megabyte payload is never
    fully decoded just to be measured.
    """
    b64 = data_url.strip()
    comma = b64.find(",")
    if b64.startswith("data:") and comma != -1:
        b64 = b64[comma + 1:]
    b64 = b64.strip()
    if not b64:
        return 0
    padding = b64.count("=", -2) if b64.endswith("=") else 0
    return (len(b64) // 4) * 3 - padding


def _build_oversize_image_error(size: int, limit: int) -> str:
    """
    Return an actionable error message for an image attachment that exceeds the
    configured byte limit. The message is phrased so the model can learn the
    constraint and correct its next action (resize / recompress the image).
    """
    limit_mib = limit / (1024 * 1024)
    size_mib = size / (1024 * 1024)
    return (
        "\u26a0\ufe0f [IMAGE TOO LARGE] Image attachment rejected: the image is "
        f"{size:,} bytes ({size_mib:.1f} MiB), which exceeds the "
        f"{limit:,}-byte ({limit_mib:.0f} MiB) limit for images attached to the "
        "conversation. The image was NOT attached.\n"
        "Correct this by shrinking the image before attaching it again, e.g. "
        "downscale it and/or recompress it (PIL: `img.thumbnail((1024, 1024))` "
        "then `img.save(out, format=\"PNG\", optimize=True)` or save as JPEG "
        "with a lower `quality=`). Then re-run the attach command."
    )


TRUNCATION_BANNER = "\n\n---⚠️⛔⚠️-OUTPUT_TRUNCATED_HERE-{uuid}-⚠️⛔⚠️---\n\n"


# Short-lived cache of the OpenRouter /models catalog (+ fetch timestamp)
# so the multimodal/reasoning/context probes share a single HTTP request per
# hour instead of tripping OpenRouter three times at every startup.
_MODELS_CACHE = {"data": None, "fetched_at": 0.0}


class SubagentExit(Exception):
    """Raised when a subagent issues the 'exit' special command.

    Unlike a top-level session (which calls sys.exit(0)), a subagent exits by
    unwinding in-process so the orchestrator that spawned it regains control
    and can continue its own planning loop.
    """


class Agent:
    def __init__(self, keep_tmp=False, debug=False, model=None, reasoning_effort=None, max_tokens=None, token_budget=None, timeout=None, resume=False, budget=None, audio=False, is_orchestrator=True, is_subagent=False, subagent_model=None, subagent_budget=None):
        self.uuid = str(uuid.uuid4())
        self.debug = debug
        # Role flags drive sandbox isolation, prompt selection, and lifecycle.
        # A top-level orchestrator plans and delegates; a subagent performs the
        # tactical work. (See AGENTS.md "Hierarchical Orchestrator / Subagent Mode".)
        self.is_orchestrator = is_orchestrator
        self.is_subagent = is_subagent
        
        # Optional persistent settings file (.bash_agent_tmp/config.json).
        # Precedence: CLI args > config.json > env var > hard-coded defaults.
        try:
            self.file_config = load_config()
        except Exception as e:
            print(f"[Config] Failed to load .bash_agent_tmp/config.json ({e}); ignoring.", file=sys.stderr)
            self.file_config = {}

        # Resolve the subagent model the orchestrator will hand to spawned
        # subagents. Priority: explicit constructor arg (CLI --subagent-model) >
        # config.json "subagent_model" > DEFAULT_SUBAGENT_MODEL.
        self.subagent_model = (
            subagent_model
            or self.file_config.get("subagent_model")
            or DEFAULT_SUBAGENT_MODEL
        )

        # Global default subagent budget (USD). When unset (None), a spawned
        # subagent receives DEFAULT_SUBAGENT_BUDGET_FRACTION (25%) of THIS
        # parent's overall budget. Priority for a single delegation:
        #   per-command `subagent --budget N` > self.subagent_budget > 25% default.
        # An explicit value is only consulted for an actual orchestrator (a
        # standalone/subagent never spawns), but storing it is harmless.
        if subagent_budget is not None:
            try:
                subagent_budget = float(subagent_budget)
            except (TypeError, ValueError):
                subagent_budget = None
            if subagent_budget is not None and subagent_budget <= 0:
                subagent_budget = None
        self.subagent_budget = subagent_budget

        # Model priority:
        #   * explicit `model` arg always wins
        #   * subagents seed from subagent_model / DEFAULT_SUBAGENT_MODEL (they
        #     do NOT consult the user's config.json/env: the orchestrator owns
        #     that choice)
        #   * orchestrators consult "orchestrator_model" in config.json before
        #     the generic model/env/role defaults
        #   * otherwise the standard chain:
        #     config.json model > OPENROUTER_MODEL env > audio default > role default
        if model:
            self.model = model
        elif is_subagent:
            self.model = self.subagent_model
        elif is_orchestrator and "orchestrator_model" in self.file_config:
            self.model = self.file_config["orchestrator_model"]
        elif "model" in self.file_config:
            self.model = self.file_config["model"]
        elif os.environ.get("OPENROUTER_MODEL"):
            self.model = os.environ.get("OPENROUTER_MODEL")
        elif audio:
            self.model = DEFAULT_AUDIO_MODEL
        elif is_orchestrator:
            self.model = DEFAULT_ORCHESTRATOR_MODEL
        else:
            self.model = DEFAULT_MODEL
        
        # Clean up tmp folder unless --keep-tmp was specified or --resume is active
        if not keep_tmp and not resume:
            cleanup_tmp_folder()
        
        # Multimodal detection (must happen before Sandbox instantiation so the
        # sandbox environment can expose BASH_AGENT_MULTIMODAL to vision.py).
        self.multimodal_capabilities = None
        self._check_model_capabilities()
        
        # Fetch reasoning capabilities from OpenRouter
        self._fetch_model_reasoning_info()
        
        # Fetch the model's FULL context window so the per-session context
        # ceiling (self.context_limit) can be derived from it. By default we
        # reserve room for the model's own output, tool-call shaping and API
        # overhead by using a QUARTER of the window as the budget (see
        # _fetch_model_context_limit()). The `token_budget` constructor arg
        # overrides that quarter with either an exact token count ("256K") or
        # a percentage of the window ("25%"). Falls back to config.CONTEXT_LIMIT
        # (or the equivalent of 25% of the presumed default window when a
        # percentage is given) on API failure / model miss.
        self._fetch_model_context_limit()
        # token_budget: raw user spec (str like "25%" or "256K", int, or None).
        # Keep the raw arg around for debugging/status lines.
        self.token_budget = token_budget
        spec = parse_token_budget(token_budget)
        self.context_limit = resolve_budget(spec, self.model_full_context_tokens)
        # Retain the derived quarter (None when the probe failed) in case any
        # external introspection still references the old attribute.
        self.model_context_limit_tokens = (
            int(self.model_full_context_tokens / 4)
            if self.model_full_context_tokens is not None
            else None
        )

        # Build the ContextManager with the resolved per-model ceiling. The
        # ContextManager's pruning/warning logic uses self.context_limit for
        # every comparison, so no code in context.py reads config.CONTEXT_LIMIT
        # anymore at runtime (that constant is only the module-level fallback).
        # Subagents persist to their OWN history file so a nested run never
        # clobbers the orchestrator/parent session's history.json.
        subagent_history_file = None
        if self.is_subagent:
            subagent_history_file = os.path.join(
                os.path.abspath(".bash_agent_tmp"),
                f"{SUBAGENT_HISTORY_PREFIX}{self.uuid[:8]}.json",
            )
        self.context = ContextManager(
            self.uuid,
            context_limit=self.context_limit,
            model=self.model,
            history_file=subagent_history_file,
        )

        # Handle Resume: attempt to restore previous session
        history_loaded = False
        if resume:
            history_loaded = self.context.load_history()
            if history_loaded:
                # Re-bind components to the restored UUID
                self.uuid = self.context.uuid
                self.sandbox = Sandbox(self.context.scratchpad_path, timeout=timeout, uuid=self.uuid, multimodal_capabilities=self.multimodal_capabilities, is_orchestrator=self.is_orchestrator)
                print(f"[System] Resumed previous session. Re-bound to UUID: {self.uuid}")
        
        if not history_loaded:
            self.sandbox = Sandbox(self.context.scratchpad_path, timeout=timeout, uuid=self.uuid, multimodal_capabilities=self.multimodal_capabilities, is_orchestrator=self.is_orchestrator)
        # Attach the session UUID to all OpenRouter calls (consistent routing
        # improves prompt-cache hits across requests in the same session).
        llm.set_session_id(self.uuid)
        # Remember whether this session was restored from history.json;
        # run() uses it to skip the protocol warmup exchanges on --resume.
        self.resumed_session = history_loaded
        
        # Reasoning effort and max tokens: CLI arg > config.json > hard-coded defaults.
        # Per-key fallback, so e.g. --max-tokens alone overrides only max_tokens.
        if reasoning_effort is not None:
            # Explicit CLI choice always wins over config.json; 'default'
            # maps to None (= defer to the model's built-in reasoning default).
            self.reasoning_effort = None if reasoning_effort == 'default' else reasoning_effort
        elif "reasoning_effort" in self.file_config:
            file_effort = self.file_config["reasoning_effort"]
            # 'default' in the file means: use the model's built-in default
            self.reasoning_effort = None if file_effort == 'default' else file_effort
        else:
            # Top-level orchestrator defers to the model's own built-in
            # reasoning default by using None (the LLM call then omits
            # reasoning.effort). Subagents / standalone agents keep the
            # global DEFAULT_REASONING_EFFORT.
            if self.is_orchestrator and not self.is_subagent:
                self.reasoning_effort = DEFAULT_ORCHESTRATOR_REASONING_EFFORT
            else:
                self.reasoning_effort = DEFAULT_REASONING_EFFORT

        if max_tokens is not None:
            self.max_tokens = max_tokens
        elif "max_tokens" in self.file_config:
            self.max_tokens = self.file_config["max_tokens"]
        else:
            # Top-level orchestrator gets 2x the max output tokens so its
            # reasoning + plan documents have room. Subagents / standalone
            # agents keep the global DEFAULT_MAX_TOKENS.
            if self.is_orchestrator and not self.is_subagent:
                self.max_tokens = DEFAULT_ORCHESTRATOR_MAX_TOKENS
            else:
                self.max_tokens = DEFAULT_MAX_TOKENS
        
        # Adjust reasoning_effort based on model capabilities
        if self.reasoning_effort == "none" and self.reasoning_mandatory:
            # Model requires reasoning, use the lowest supported level
            self.reasoning_effort = self._get_lowest_reasoning_effort()
        elif self.reasoning_effort is not None and self.reasoning_effort not in self.reasoning_supported_efforts:
            # Requested effort not supported, fall back to lowest supported
            self.reasoning_effort = self._get_lowest_reasoning_effort()

        if self.debug:
            # Consolidated model capabilities blob — shows the final
            # reasoning effort (after mandatory/supported adjustments) and
            # the full set of supported efforts.
            if self.reasoning_effort is None:
                _selected = f"default ({self.reasoning_default_effort})"
            else:
                _selected = self.reasoning_effort
            _blob = (
                f"[Debug] Model '{self.model}' capabilities:\n"
                f"[Debug]   reasoning supported={self.reasoning_supported_efforts}, "
                f"mandatory={self.reasoning_mandatory}, default={self.reasoning_default_effort}, selected={_selected}\n"
                f"[Debug]   multimodal={self.multimodal_capabilities}\n"
                f"[Debug]   context_limit={self.context_limit:,} tokens"
            )
            print(_blob)

        # Track attached images emitted by the sandbox (e.g., via the vision command)
        self._pending_multimodal_images = []
        # Track attached audio emitted by the sandbox (e.g., via transcribe)
        self._pending_multimodal_audio = []
        
        # Session cost budget (USD) and accounting state. Resolved BEFORE the
        # system prompt is built so the orchestrator prompt can advertise its
        # budget/remaining funds at construction time.
        # Default when unset: a top-level ORCHESTRATOR gets the larger
        # DEFAULT_ORCHESTRATOR_BUDGET (it pays for its own turns AND every
        # subagent it delegates to); a standalone agent / subagent falls back
        # to DEFAULT_BUDGET (subagents normally receive an explicit budget from
        # their parent).
        if budget is not None:
            self.budget = budget
        elif is_orchestrator and not is_subagent:
            self.budget = DEFAULT_ORCHESTRATOR_BUDGET
        else:
            self.budget = DEFAULT_BUDGET
        self.session_cost = 0.0
        # Orchestrator's OWN turn spend, tracked separately from subagent spend
        # (subagent cost is folded into session_cost but kept in subagent_runs
        #  so it can be subtracted out for the per-agent breakdown).
        self._orchestrator_cost = 0.0
        self.last_step_cost = 0.0
        self.last_step_input_tokens = 0
        self.last_step_provider = None
        # Ledger of subagent spend: one record per spawned subagent.
        self.subagent_runs = []

        # Check for custom role definition in ROLE.md (only if not resuming)
        if not history_loaded:
            custom_role = None
            # First, check .bash_agent_tmp/ROLE.md
            role_file_path = os.path.join(os.path.abspath(".bash_agent_tmp"), "ROLE.md")
            if not os.path.exists(role_file_path):
                # Fallback: check ROLE.md in current working directory
                role_file_path = os.path.join(os.path.abspath("."), "ROLE.md")
            if os.path.exists(role_file_path):
                with open(role_file_path, "r", encoding="utf-8") as f:
                    custom_role = f.read().strip()
            if self.is_orchestrator:
                # Orchestrator can READ the whole repo but may WRITE only inside
                # .bash_agent_tmp/, so all edits are delegated to subagents.
                # Thread the budget into the prompt so the model is
                # budget-aware from the first turn.
                system_prompt = get_orchestrator_system_prompt(
                    self.uuid,
                    self.context.scratchpad_path,
                    subagent_model=self.subagent_model or DEFAULT_SUBAGENT_MODEL,
                    multimodal_capabilities=self.multimodal_capabilities,
                    budget=self.budget,
                    session_cost=self.session_cost,
                    subagent_budget=self.get_default_subagent_budget() if self.is_orchestrator else None,
                )
            else:
                system_prompt = get_system_prompt(
                    self.uuid,
                    os.path.abspath("."),
                    self.context.scratchpad_path,
                    role_text=custom_role,
                    multimodal_capabilities=self.multimodal_capabilities,
                    is_subagent=self.is_subagent,
                )
            self.context.add_message("system", system_prompt)

    def remaining_budget(self):
        """USD remaining in this session's budget (never negative).

        Returns 0.0 when no budget is set (unbounded sessions) so callers can
        treat "no budget" and "budget exhausted" uniformly for display.
        """
        if not self.budget:
            return 0.0
        return max(0.0, self.budget - self.session_cost)

    def get_default_subagent_budget(self):
        """Default USD budget handed to a spawned subagent (no per-command flag).

        Precedence for the *requested* amount:
            self.subagent_budget (--subagent-budget / ctor) > 25% of the
            OVERALL parent budget (DEFAULT_SUBAGENT_BUDGET_FRACTION).

        The requested amount is then clamped to the parent's remaining budget
        and floored at MIN_SUBAGENT_BUDGET, so a subagent can never spend more
        than its parent has left. Returns None when the parent itself has no
        budget (an unbounded parent spawns an unbounded subagent).
        """
        if not self.budget:
            return None
        remaining = self.remaining_budget()
        if self.subagent_budget is not None:
            requested = self.subagent_budget
        else:
            requested = DEFAULT_SUBAGENT_BUDGET_FRACTION * self.budget
        return max(MIN_SUBAGENT_BUDGET, min(requested, remaining))

    def _get_models_catalog(self):
        """Return the parsed OpenRouter /models catalog (list of model dicts).

        Uses a short-lived module cache so the three startup probes
        (multimodal, reasoning, context length) share one HTTP request.
        Returns [] on any failure so callers fall back to safe defaults.
        """
        now = time.time()
        cached = _MODELS_CACHE.get("data")
        if cached is not None and now - _MODELS_CACHE["fetched_at"] < 3600:
            return cached
        try:
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/models",
                headers=llm.get_attribution_headers(),
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                models_data = json_module.loads(resp.read().decode("utf-8"))
            models = models_data if isinstance(models_data, list) else models_data.get("data", [])
            _MODELS_CACHE["data"] = models
            _MODELS_CACHE["fetched_at"] = now
            return models
        except Exception:
            _MODELS_CACHE["data"] = []
            _MODELS_CACHE["fetched_at"] = now
            return []

    def _check_model_capabilities(self):
        """Query OpenRouter API to detect the active model's input modalities."""
        try:
            for m in self._get_models_catalog():
                if m.get("id") == self.model:
                    arch = m.get("architecture", {}) or {}
                    input_modalities = arch.get("input_modalities", [])
                    if input_modalities:
                        self.multimodal_capabilities = list(input_modalities)
                    return
            self.multimodal_capabilities = None
        except Exception:
            self.multimodal_capabilities = None

    def _fetch_model_reasoning_info(self):
        """Query OpenRouter API to get the model's reasoning capabilities.

        Uses the /models list endpoint: there is no reliable per-model
        endpoint, and the list response nests each model under "data".
        """
        default_efforts = ["high", "medium", "low", "minimal", "none"]
        try:
            for m in self._get_models_catalog():
                if m.get("id") != self.model:
                    continue
                reasoning = m.get("reasoning", {}) or {}
                self.reasoning_supported_efforts = reasoning.get("supported_efforts") or default_efforts
                self.reasoning_mandatory = reasoning.get("mandatory", False)
                self.reasoning_default_effort = reasoning.get("default_effort", "medium")
                return
            # Model found in catalog without reasoning metadata; keep defaults.
        except Exception:
            pass
        # Network/API failure: fall back to permissive defaults.
        self.reasoning_supported_efforts = default_efforts
        self.reasoning_mandatory = False
        self.reasoning_default_effort = "medium"

    def _fetch_model_context_limit(self):
        """Query OpenRouter API for the selected model's FULL context window.

        OpenRouter reports context_length in TOKENS. This method only records
        that full window on self.model_full_context_tokens; the session-safe
        ceiling (self.context_limit) is then derived from it in __init__ by
        resolve_budget() — by default a QUARTER of the window, overridable via
        the token_budget constructor arg to an exact token count or another
        percentage.

        On any problem (offline, catalog missing the model, or no
        context_length), self.model_full_context_tokens stays None so
        __init__ falls back to the config.CONTEXT_LIMIT default (or the
        equivalent fraction of the presumed default window for a percentage
        override).
        """
        try:
            self.model_full_context_tokens = None
            for m in self._get_models_catalog():
                if m.get("id") != self.model:
                    continue
                ctx_tokens = m.get("context_length")
                if isinstance(ctx_tokens, int) and ctx_tokens > 0:
                    self.model_full_context_tokens = ctx_tokens
                    return
            # Model found but had no usable context_length.
        except Exception:
            pass
        self.model_full_context_tokens = None

    def _get_lowest_reasoning_effort(self):
        """Get the lowest supported reasoning effort for the current model.

        "none" (reasoning disabled) is a legal choice for ANY model whose
        reasoning is not mandatory, even when the catalog's
        ``supported_efforts`` list omits it: that list enumerates the effort
        levels available *while reasoning is enabled*, so a model may support
        disabling reasoning entirely without ever reporting "none" as a
        supported effort. We therefore treat "none" as implicitly available
        whenever ``reasoning_mandatory`` is False.
        """
        efforts = set(self.reasoning_supported_efforts)
        if not self.reasoning_mandatory:
            efforts.add("none")
        # Order from lowest to highest
        effort_order = ["none", "minimal", "low", "medium", "high", "xhigh"]
        for effort in effort_order:
            if effort in efforts:
                return effort
        return "medium"  # fallback

    def _extract_blocks(self, response_text: str) -> tuple[list[tuple[str, str]], str | None]:
        """
        Extracts valid (cmd_type, script) blocks from the LLM response.
        Returns (blocks, None) on success, or ([], warning_message) if parsing fails.
        """
        # A fenced body must never contain another command-fence marker. This
        # prevents a mismatched START/END pair (e.g. START_BASH ... END_PYTHON,
        # see test T-05) from gluing onto a later same-type END fence and
        # yielding one spanning garbage match instead of a clean rejection.
        fence_marker = r"---(?:START|END)_(?:BASH|PYTHON)_COMMAND"
        body = rf"(?:(?!{fence_marker})[\s\S])*?"
        pattern = rf"---START_(BASH|PYTHON)_COMMAND-{self.uuid}---\s*({body})\s*---END_\1_COMMAND-{self.uuid}---"
        matches = list(re.finditer(pattern, response_text, re.DOTALL))
        if matches:
            return [(m.group(1), m.group(2).strip()) for m in matches], None

        # Relaxed pattern fallback for diagnosing malformed UUIDs
        relaxed_pattern = rf"---START_(BASH|PYTHON)_COMMAND[^\n]*\n({body})\n?---END_\1_COMMAND"
        relaxed_matches = list(re.finditer(relaxed_pattern, response_text, re.DOTALL))
        if relaxed_matches:
            cmd_type = relaxed_matches[0].group(1)
            script = relaxed_matches[0].group(2).strip()
            warning = (
                f"⚠️ [SYSTEM WARNING] Malformed command block detected. The UUID was missing or incorrect.\n"
                f"The current session UUID is: {self.uuid}\n\n"
                f"Did you mean to execute this?\n\n"
                f"---START_{cmd_type}_COMMAND-{self.uuid}---\n"
                f"{script}\n"
                f"---END_{cmd_type}_COMMAND-{self.uuid}---\n\n"
                f"Please re-evaluate and output the exact, correctly formatted block above to execute it."
            )
            return [], warning

        default_msg = (
            f"⚠️ [SYSTEM WARNING] You did not provide any code block.\n"
            f"Either provide a bash command:\n"
            f"---START_BASH_COMMAND-{self.uuid}---\n"
            f"[bash commands go here]\n"
            f"---END_BASH_COMMAND-{self.uuid}---\n\n"
            f"Or provide some python code: \n"
            f"---START_PYTHON_COMMAND-{self.uuid}---\n"
            f"[python code goes here]\n"
            f"---END_PYTHON_COMMAND-{self.uuid}---\n\n"
            f"Please provide a bash or python block to execute to proceed, or put 'exit' in a bash block to end the session."
        )
        return [], default_msg

    def _handle_special_command(self, cmd_type: str, script: str) -> tuple[bool, str]:
        """
        Checks if a script matches an intercepted agent command.
        Returns (handled, formatted_output).
        """
        if script.startswith("request-write "):
            path = script.split(" ", 1)[1]
            success, msg = self.sandbox.request_write(path)
            exit_code = 0 if success else 1
            return True, self._format_output(exit_code, msg, cmd_type)

        if script == "subagent" or script.startswith("subagent ") or script.startswith("subagent\n") or script.startswith("subagent\t"):
            return self._handle_subagent_command(cmd_type, script)

        if script.startswith("ask-user "):
            question = script.split(" ", 1)[1]
            print(f"\n{COLOR_OUT}[Question to User] {question}{COLOR_RESET}")
            try:
                answer = input("[Human Response]: ")
            except EOFError:
                answer = "[User provided no response / EOF]"
            return True, self._format_output(0, answer, cmd_type)

        if script == "exit":
            if self.is_subagent:
                # Unwind in-process so the orchestrator that spawned us regains
                # control (never sys.exit the whole program from a subagent).
                print(f"\n[System] Subagent {self.uuid[:8]} completed task.")
                self._log_debug_history()
                raise SubagentExit()
            # Top-level / orchestrator exit: terminate the session.
            print("\n[System] Agent has initiated exit.")
            self._log_debug_history()
            if _SFX_AVAILABLE:
                try:
                    _sfx.chime_sync()
                except Exception:
                    pass
            self._print_cost_breakdown()
            sys.exit(0)

        if script == "reset":
            print("\n[System] Agent resetting context...")
            # Preserve the system prompt (index 0); tolerate an empty history.
            self.context.history = [self.context.history[0]] if self.context.history else []
            # Re-arm the context-limit warning so the fresh session can warn
            # again as its new conversation grows toward the limit.
            self.context._warning_sent = False
            self.context._warning_confirmed = False
            return True, self._format_output(0, "Context history has been reset.", cmd_type)

        if script == "copy-to-clipboard" or script.startswith("copy-to-clipboard "):
            # Syntax: copy-to-clipboard <glob>,<glob>,... [--ignore <glob>,...]
            #         copy-to-clipboard --ignore <glob>,...   (whole project minus ignores)
            #         copy-to-clipboard                       (whole project)
            parts = script.split()
            spec = parts[1:] if len(parts) > 1 else []
            ignore = None
            if "--ignore" in spec:
                i = spec.index("--ignore")
                ignore = " ".join(spec[i + 1:])
                spec = spec[:i]
            file_paths = " ".join(spec) if spec else None
            print(f"\n[System] Agent requested to copy files to clipboard: {file_paths or 'whole project'}"
                  + (f" (ignore: {ignore})" if ignore else ""))
            if ignore is None:
                copy_project_to_clipboard(file_paths)
            else:
                copy_project_to_clipboard(file_paths, ignore=ignore)
            print("[System] Files copied to clipboard successfully. Exiting session.")
            self._log_debug_history()
            if _SFX_AVAILABLE:
                try:
                    _sfx.chime_sync()
                except Exception:
                    pass
            if not self.is_subagent:
                self._print_cost_breakdown()
            sys.exit(0)

        return False, ""

    def _handle_subagent_command(self, cmd_type: str, script: str) -> tuple[bool, str]:
        """Handle the `subagent "<task>"` built-in command.

        Only an orchestrator may spawn subagents. The subagent runs in-process
        (a nested Agent) with full project access, performs the task, then
        `exit`s -- which raises SubagentExit, caught here. Its cumulative cost
        is folded into this session and its last 2 conversation messages are
        returned to the orchestrator as the command's output.
        """
        if not self.is_orchestrator:
            return True, self._format_output(
                1,
                "Subagents cannot spawn nested subagents. "
                "Only a top-level orchestrator may use the `subagent` command.",
                cmd_type,
            )

        # Parse the task prompt: strip the leading `subagent` token, tolerate
        # an optional leading `-m`, and support an optional per-delegation
        # budget override (`--budget N` / `-b N`). Then shlex-split the
        # remainder so quoted prompts survive intact.
        rest = script[len("subagent"):].strip()
        tokens = []
        if rest:
            try:
                tokens = shlex.split(rest)
            except ValueError as e:
                return True, self._format_output(
                    1, f"Invalid subagent command syntax: {e}", cmd_type
                )
        if tokens and tokens[0] == "-m":
            tokens = tokens[1:]

        # Extract an optional `--budget N` / `-b N` override. Values are parsed
        # as a positive float; anything else is a hard error (mirrors the
        # invalid-syntax handling above).
        override_budget = None
        cleaned = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in ("--budget", "-b"):
                if i + 1 >= len(tokens):
                    return True, self._format_output(
                        1,
                        f"The `{tok}` flag for the `subagent` command requires a "
                        "positive USD value, e.g. `subagent --budget 0.05 \"task\"`.",
                        cmd_type,
                    )
                raw_val = tokens[i + 1]
                try:
                    override_budget = float(raw_val)
                except (TypeError, ValueError):
                    return True, self._format_output(
                        1,
                        f"Invalid --budget value for the `subagent` command: "
                        f"{raw_val!r} (expected a positive USD number).",
                        cmd_type,
                    )
                if override_budget <= 0:
                    return True, self._format_output(
                        1,
                        f"Invalid --budget value for the `subagent` command: "
                        f"{raw_val!r} (must be > 0).",
                        cmd_type,
                    )
                i += 2
                continue
            if tok.startswith("--budget=") or tok.startswith("-b="):
                raw_val = tok.split("=", 1)[1]
                try:
                    override_budget = float(raw_val)
                except (TypeError, ValueError):
                    return True, self._format_output(
                        1,
                        f"Invalid --budget value for the `subagent` command: "
                        f"{raw_val!r} (expected a positive USD number).",
                        cmd_type,
                    )
                if override_budget <= 0:
                    return True, self._format_output(
                        1,
                        f"Invalid --budget value for the `subagent` command: "
                        f"{raw_val!r} (must be > 0).",
                        cmd_type,
                    )
                i += 1
                continue
            cleaned.append(tok)
            i += 1
        tokens = cleaned

        subagent_task = " ".join(tokens).strip()
        if not subagent_task:
            return True, self._format_output(
                1,
                "The `subagent` command requires a task prompt, e.g. "
                'subagent "list all .py files in bash_agent/".',
                cmd_type,
            )

        # Resolve the subagent's USD budget. Precedence:
        #   per-command --budget > self.subagent_budget (--subagent-budget) >
        #   25% of the OVERALL parent budget.
        # A *requested* amount (explicit per-command override or the global
        # --subagent-budget) is clamped to the parent's remaining budget and
        # floored at MIN_SUBAGENT_BUDGET, but ONLY when the parent has a finite
        # budget. An unbudgeted parent (budget None/0) honors an explicit/global
        # request as-is; with no request at all the subagent is unbounded (None).
        if override_budget is not None:
            requested = override_budget
        elif self.subagent_budget is not None:
            requested = self.subagent_budget
        elif self.budget:
            requested = DEFAULT_SUBAGENT_BUDGET_FRACTION * self.budget
        else:
            requested = None

        if requested is None:
            effective_budget = None
        elif self.budget:
            effective_budget = max(
                MIN_SUBAGENT_BUDGET,
                min(requested, self.remaining_budget()),
            )
        else:
            effective_budget = requested

        print(f"\n[System] Spawning subagent with task: {subagent_task}")
        if effective_budget is not None:
            print(f"[System] Subagent budget: ${effective_budget:.2f}")

        subagent_inst = Agent(
            keep_tmp=True,
            debug=self.debug,
            model=self.subagent_model or DEFAULT_SUBAGENT_MODEL,
            is_orchestrator=False,
            is_subagent=True,
            timeout=getattr(self.sandbox, "timeout", None),
            budget=effective_budget,
        )

        try:
            subagent_inst.run(initial_task=subagent_task)
        except SubagentExit:
            pass
        finally:
            self.session_cost += subagent_inst.session_cost
            # Retain per-subagent spend for the end-of-session breakdown; the
            # subagent instance itself is discarded after this method returns.
            self.subagent_runs.append({
                'uuid': subagent_inst.uuid,
                'task': subagent_task,
                'budget': effective_budget,
                'cost': subagent_inst.session_cost,
            })

        # Return the subagent's last 2 conversation messages as the summary.
        recent_msgs = subagent_inst.context.history[-2:]
        summary_blocks = []
        for msg in recent_msgs:
            role = msg.get("role", "unknown").upper()
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "[Multimodal content omitted]"
            summary_blocks.append(f"[{role} MESSAGE]:\n{content}")

        subagent_summary = (
            f"=== SUBAGENT {subagent_inst.uuid[:8]} COMPLETED ===\n"
            f"Cost: ${subagent_inst.session_cost:.4f}\n\n"
            + "\n\n".join(summary_blocks)
        )
        return True, self._format_output(0, subagent_summary, cmd_type)

    def _print_cost_breakdown(self) -> None:
        """Print a per-agent USD cost breakdown for the finished session.

        Subagent spend is folded into ``session_cost`` at spawn time, so the
        orchestrator's own-turn total is recovered by subtracting every
        recorded subagent cost. Prints a single aligned block to stdout; safe
        to call from any termination path.
        """
        subagent_total = sum(r['cost'] for r in self.subagent_runs)
        # Orchestrator own-turn spend comes from the dedicated counter. Defensive
        # fallback: if it was never populated (e.g. legacy state) but the session
        # has spend, derive own cost by subtracting recorded subagent spend.
        own_cost = self._orchestrator_cost
        if own_cost == 0.0 and self.session_cost > 0.0:
            own_cost = self.session_cost - subagent_total

        print()
        print("==================== COST BREAKDOWN ====================")
        print(f"Orchestrator (own turns):   ${own_cost:.4f}")
        if self.subagent_runs:
            print(f"Subagents: {len(self.subagent_runs)} spawned, "
                  f"total ${subagent_total:.4f}")
            for run in self.subagent_runs:
                task = (run['task'] or "").replace("\n", " ").strip()
                if len(task) > 60:
                    task = task[:57] + "..."
                budget = run['budget']
                budget_str = f"${budget:.4f}" if budget is not None else "unbounded"
                print(f"  - {run['uuid'][:8]}  spent ${run['cost']:.4f}  "
                      f"budget {budget_str}  task=\"{task}\"")
        else:
            print("No subagents spawned.")
        print("------------------------------------------------------")
        print(f"TOTAL SESSION SPEND:        ${self.session_cost:.4f}")
        print(f"Session budget:             ${self.budget:.4f}  "
              f"(remaining ${self.remaining_budget():.4f})")
        print("======================================================")

    def _execute_script(self, cmd_type: str, script: str) -> str:
        """
        Executes a bash or python script inside the sandbox, captures attached images,
        and returns formatted output.
        """
        # Optional first-line `# timeout: N` directive (N in [BASH_TIMEOUT,
        # MAX_COMMAND_TIMEOUT]) raises THIS block's grace period. A valid
        # directive is scrubbed from the script and forwarded as the per-call
        # timeout kwarg. Anything else (malformed or misplaced directives)
        # simply runs verbatim with the default timeout and produces no note.
        clean_script, block_timeout, timeout_note = extract_timeout_directive(script)

        if cmd_type == "BASH":
            if block_timeout is not None:
                exit_code, raw_output = self.sandbox.execute(
                    clean_script, timeout=block_timeout
                )
            else:
                exit_code, raw_output = self.sandbox.execute(clean_script)
        else:
            if block_timeout is not None:
                exit_code, raw_output = self.sandbox.execute_python(
                    clean_script, timeout=block_timeout
                )
            else:
                exit_code, raw_output = self.sandbox.execute_python(clean_script)

        # Process and strip any attached image payloads
        img_pattern = rf"---START_ATTACHED_IMAGE-{self.uuid}---\s*(.*?)\s*---END_ATTACHED_IMAGE-{self.uuid}---"
        aud_pattern = rf"---START_ATTACHED_AUDIO-{self.uuid}---\s*(.*?)\s*---END_ATTACHED_AUDIO-{self.uuid}---"
        image_matches = re.findall(img_pattern, raw_output, re.DOTALL)
        audio_matches = re.findall(aud_pattern, raw_output, re.DOTALL)
        # Enforce the byte-size cap BEFORE queueing anything: an image larger
        # than MAX_IMAGE_BYTES is rejected (never attached) and an actionable
        # error is surfaced so the model can resize/recompress and retry.
        attached_images = 0
        oversize_errors = []
        for b64_url in image_matches:
            stripped = b64_url.strip()
            size = _image_payload_size(stripped)
            if size > MAX_IMAGE_BYTES:
                oversize_errors.append(_build_oversize_image_error(size, MAX_IMAGE_BYTES))
                continue
            self._pending_multimodal_images.append({"url": stripped})
            attached_images += 1
        for b64_audio in audio_matches:
            self._pending_multimodal_audio.append({"data": b64_audio.strip(), "format": "mp3"})

        clean_output = re.sub(img_pattern, "", raw_output, flags=re.DOTALL)
        clean_output = re.sub(aud_pattern, "", clean_output, flags=re.DOTALL).strip()
        if attached_images:
            clean_output = f"{clean_output}\n[Image attached to conversation context.]".strip()
        for err in oversize_errors:
            clean_output = f"{clean_output}\n\n{err}".strip()
        if audio_matches:
            clean_output = f"{clean_output}\n[Audio attached to conversation context.]".strip()
        formatted_output = self._format_output(exit_code, clean_output, cmd_type)

        # Surface an advisory note when a valid first-line directive was
        # clamped to the allowed range, so the effective timeout is unambiguous.
        if timeout_note:
            formatted_output = f"{formatted_output}\n\n⚠️ [SYSTEM WARNING] {timeout_note}"

        # When a command actually times out, remind the model it may retry with
        # a longer first-line `# timeout: N` directive (trailing-warning pattern).
        effective_timeout = block_timeout if block_timeout is not None else getattr(
            self.sandbox, "timeout", BASH_TIMEOUT
        )
        timeout_nudge = _build_timeout_nudge(cmd_type, exit_code, effective_timeout)
        if timeout_nudge:
            formatted_output = f"{formatted_output}\n\n{timeout_nudge}"

        # Remind the model that /tmp/ is wiped every turn when a failed command
        # references a missing file under /tmp/ (see ROADMAP 'Add /tmp/ warning').
        tmp_warning = _build_tmp_file_warning(exit_code, clean_output)
        if tmp_warning:
            formatted_output = f"{formatted_output}\n\n{tmp_warning}"

        return formatted_output

    def _commit_execution_feedback(self, combined_outputs: list[str]) -> None:
        """
        Bundles output blocks into a message and appends to context.
        """
        if not combined_outputs:
            return

        final_text = "\n".join(combined_outputs)

        if self._pending_multimodal_images or self._pending_multimodal_audio:
            structured_content = [{"type": "text", "text": final_text}]
            for img_obj in self._pending_multimodal_images:
                structured_content.append({"type": "image_url", "image_url": img_obj})
            for aud_obj in self._pending_multimodal_audio:
                structured_content.append({"type": "input_audio", "input_audio": aud_obj})
            self.context.add_message("user", structured_content)
            self._pending_multimodal_images.clear()
            self._pending_multimodal_audio.clear()
        else:
            self.context.add_message("user", final_text)

    def parse_and_execute(self, response_text: str) -> tuple[bool, str]:
        """
        Parses LLM response, executes code or special commands, and records output.
        Returns (executed: bool, feedback: str).
        """
        blocks, error_feedback = self._extract_blocks(response_text)
        if error_feedback:
            return False, error_feedback

        combined_outputs = []
        blocks_to_execute = blocks[:MAX_CODE_BLOCKS]

        for cmd_type, script in blocks_to_execute:
            handled, special_output = self._handle_special_command(cmd_type, script)
            if handled:
                output = special_output
            else:
                output = self._execute_script(cmd_type, script)

            print(f"\n{COLOR_OUT}{output}{COLOR_RESET}")
            combined_outputs.append(output)

        if len(blocks) > MAX_CODE_BLOCKS:
            skipped = len(blocks) - MAX_CODE_BLOCKS
            cutoff_warning = (
                f"⚠️ [SYSTEM WARNING] Only the first {MAX_CODE_BLOCKS} of {len(blocks)} "
                f"code block(s) were executed. The remaining {skipped} block(s) were skipped. "
                f"Please limit responses to at most {MAX_CODE_BLOCKS} code block(s) per message."
            )
            print(f"\n{COLOR_OUT}{cutoff_warning}{COLOR_RESET}")
            combined_outputs.append(cutoff_warning)

        self._commit_execution_feedback(combined_outputs)
        return True, ""

    def _format_output(self, exit_code: int, output: str, cmd_type: str = "BASH") -> str:
        visible = 100
        if len(output) > OUTPUT_LIMIT:
            original_len = len(output)
            half_limit = OUTPUT_LIMIT // 2
            visible = int((OUTPUT_LIMIT / original_len) * 100)
            banner = TRUNCATION_BANNER.format(uuid=self.uuid)
            output = output[:half_limit] + banner + output[-half_limit:]

        result = f"---START_{cmd_type}_OUTPUT-EXIT_CODE_{exit_code}-VISIBLE_{visible}%-{self.uuid}---\n{output.rstrip("\n")}\n---END_{cmd_type}_OUTPUT-{self.uuid}---"
        if visible < 100:
            result += f"\n\n⚠️ WARNING: The {cmd_type} output was truncated. Only {visible}% of the output is shown above. Use other commands to target or filter the output (e.g., grep, head, tail, sed, awk, etc.) to avoid this."
        return result

    def _log_debug_history(self):
        if not self.debug:
            return

        log_path = os.path.abspath("/tmp/bash_agent_log.txt")
        tmp_path = log_path + ".tmp"

        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write("=== BASH AGENT CONVERSATION LOG ===\n")
            f.write(f"Agent UUID: {self.uuid}\n")
            f.write("===================================\n\n")

            for msg in self.context.history:
                role = msg.get("role", "UNKNOWN").upper()
                content = msg.get("content") or ""

                f.write(f"[{role}]\n")
                f.write("-" * 40 + "\n")

                if isinstance(content, str):
                    f.write(content + "\n")
                elif isinstance(content, list):
                    # Multimodal structured content (text + image_url blocks)
                    for block in content:
                        if not isinstance(block, dict):
                            f.write(str(block) + "\n")
                            continue
                        block_type = block.get("type")
                        if block_type == "text":
                            f.write(block.get("text", "") + "\n")
                        elif block_type == "image_url":
                            f.write("[Image payload]\n")
                        elif block_type == "input_audio":
                            f.write("[Audio payload]\n")
                        else:
                            f.write(f"[{block_type} payload]\n")
                else:
                    f.write(str(content) + "\n")

                f.write("=" * 80 + "\n\n")

        # Write atomically so a crash mid-write never corrupts the log
        os.replace(tmp_path, log_path)

    def _extract_reasoning_content(self, choice) -> str | None:
        """Extract reasoning text from response choice if available."""
        reasoning = getattr(choice.message, "reasoning", None)
        if not reasoning and hasattr(choice.message, "model_extra") and choice.message.model_extra:
            reasoning = choice.message.model_extra.get("reasoning")
        return reasoning.strip() if reasoning and isinstance(reasoning, str) else None

    def _extract_message_content(self, choice) -> str:
        """Extract and validate textual content or fallback reasoning from a response choice."""
        if choice.finish_reason == "tool_calls":
            raise ValueError(
                "Invalid finish_reason: tool_calls. The model attempted to use native tool_calls, "
                "which is not supported. Please use BASH and PYTHON code blocks instead."
            )
        if choice.finish_reason == "length":
            raise ValueError("Output truncated due to token limit (finish_reason: length).")

        agent_msg = choice.message.content
        if agent_msg is not None:
            return agent_msg

        # Safely attempt to extract reasoning text if content is None
        reasoning_text = self._extract_reasoning_content(choice)
        if choice.finish_reason == "stop" and reasoning_text:
            if self.debug:
                print("[Debug] API returned None for content. Falling back to reasoning text.")
            return reasoning_text

        raise ValueError("API returned None for message content (likely a safety filter or model glitch).")

    def _record_response_usage(self, response) -> None:
        """Extract cost, token count, and provider metadata from the API response."""
        try:
            resp_dict = response.model_dump()
            usage = resp_dict.get("usage", {}) or {}

            step_cost = usage.get("cost", 0.0)
            if step_cost is None:
                step_cost = 0.0

            self.last_step_input_tokens = usage.get("prompt_tokens", 0) or 0
            self.last_step_cost = step_cost
            self.session_cost += step_cost
            # Track this agent's own-turn spend. Subagents' own-turn costs are
            # captured via the parent's subagent_runs ledger, so only the
            # orchestrator/standalone counters are incremented here.
            if not self.is_subagent:
                self._orchestrator_cost += step_cost

            provider_info = resp_dict.get("provider")
            if isinstance(provider_info, dict):
                self.last_step_provider = provider_info.get("name")
            else:
                self.last_step_provider = provider_info
        except Exception as e:
            if self.debug:
                print(f"[Debug] Failed to parse cost metadata: {e}")

    def _handle_retry_backoff(self, retry_count: int) -> None:
        """Wait with exponential backoff while allowing interactive token limit doubling."""
        retry_delay = min(5 * (2 ** retry_count), 160)
        print(f"Retrying in {retry_delay} seconds... (Type '2x' and press Enter to double max_tokens to {self.max_tokens * 2})")

        start_wait = time.time()
        waited_fully = True
        while time.time() - start_wait < retry_delay:
            ready, _, _ = select.select([sys.stdin], [], [], 0.5)
            if ready:
                user_input = sys.stdin.readline().strip().lower()
                if user_input == "2x":
                    self.max_tokens = int(self.max_tokens * 2)
                    print(f"\n[System] Max tokens doubled to {self.max_tokens}! Retrying immediately...")
                    waited_fully = False
                    break
        if waited_fully:
            print(f"Retry delay ({retry_delay}s) complete. Retrying...")

    def _get_llm_response(self) -> str:
        """Call the LLM with the current history, applying retry/backoff, thinking recovery, and extracting cost metadata."""
        retry_count = 0
        while True:
            response = None
            try:
                response = llm.create_chat_completion(
                    model=self.model,
                    messages=self.context.history,
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort
                )

                if not response or not response.choices:
                    raise ValueError("Empty choices in response.")

                choice = response.choices[0]

                if choice.finish_reason == "tool_calls":
                    self._record_response_usage(response)
                    print(f"\n{COLOR_OUT}[System] Model returned finish_reason=tool_calls. Native tool_calls are not supported. Prompting for BASH/PYTHON blocks instead.{COLOR_RESET}")
                    tool_info = ""
                    try:
                        tc = getattr(choice.message, "tool_calls", None)
                        if tc:
                            tool_info = f"\nAttempted tool_calls: {tc}"
                    except Exception:
                        pass
                    # Record the failed attempt and warn with the desired syntax, then
                    # continue the conversation. Unlike the finish_reason == "length"
                    # recovery (which temporarily preserves thinking), the correction
                    # here is intentionally KEPT in the history so the model can see
                    # what went wrong and follow up with proper BASH/PYTHON blocks on
                    # the very next LLM call.
                    self.context.add_message("assistant", f"[Invalid tool_calls attempt]{tool_info}")
                    self.context.add_message(
                        "user",
                        "⚠️ [SYSTEM WARNING] Invalid finish_reason: tool_calls. The model attempted to use native tool_calls, "
                        "which is not supported in this environment. Please use BASH and PYTHON code blocks instead.\n"
                        f"---START_BASH_COMMAND-{self.uuid}---\n"
                        f"[bash commands go here]\n"
                        f"---END_BASH_COMMAND-{self.uuid}---\n"
                        f"or\n"
                        f"---START_PYTHON_COMMAND-{self.uuid}---\n"
                        f"[python code goes here]\n"
                        f"---END_PYTHON_COMMAND-{self.uuid}---"
                    )
                    # Continue the loop: the next iteration calls the LLM with the
                    # corrected history and returns the model's new response. The
                    # correction stays in the chat history permanently.
                    continue
                # Handle thinking token cutoff recovery
                if choice.finish_reason == "length":
                    reasoning_text = self._extract_reasoning_content(choice)
                    if reasoning_text:
                        self._record_response_usage(response)
                        print(f"\n{COLOR_OUT}[System] Model exceeded max tokens during reasoning. Ingesting thinking tokens ({len(reasoning_text)} chars) and requesting immediate answer...{COLOR_RESET}")

                        # 1. Inject temporary thinking and warning prompt
                        self.context.add_message("assistant", f"<thinking>\n{reasoning_text}\n</thinking>")
                        self.context.add_message(
                            "user",
                            "⚠️ [SYSTEM WARNING] You exceeded your max token budget during reasoning. "
                            "Review your previous thinking above and provide your immediate final response "
                            "and command execution blocks without restarting or repeating chain-of-thought reasoning."
                        )

                        try:
                            # 2. Call LLM for the direct response with lowest supported reasoning
                            # Use lowest effort to minimize token usage during recovery
                            recovery_reasoning_effort = self._get_lowest_reasoning_effort()
                            if self.debug:
                                print(f"[Debug] Max tokens recovery: using reasoning_effort='{recovery_reasoning_effort}'")
                            recovery_response = llm.create_chat_completion(
                                model=self.model,
                                messages=self.context.history,
                                max_tokens=self.max_tokens,
                                reasoning_effort=recovery_reasoning_effort
                            )

                            if not recovery_response or not recovery_response.choices:
                                raise ValueError("Empty choices in recovery response.")

                            recovery_choice = recovery_response.choices[0]
                            agent_msg = self._extract_message_content(recovery_choice)
                            self._record_response_usage(recovery_response)
                            return agent_msg

                        finally:
                            # 3. Always remove the temporary assistant and user messages
                            if len(self.context.history) >= 3:
                                self.context.history.pop()  # Remove user warning
                                self.context.history.pop()  # Remove assistant thinking
                    else:
                        raise ValueError("Output truncated due to token limit (finish_reason: length).")

                agent_msg = self._extract_message_content(choice)
                self._record_response_usage(response)
                return agent_msg

            except Exception as e:
                if response is not None:
                    print(f"\n[INVALID RESPONSE] Failed to extract message: {e}")
                    try:
                        print(f"[Response JSON]:\n{response.model_dump_json(indent=2)}")
                    except Exception:
                        print(f"[Response JSON]:\n{response}")
                else:
                    print(f"\n[API ERROR] {e}")

                self._handle_retry_backoff(retry_count)
                retry_count += 1

    def _colorize_commands(self, text: str) -> str:
        """Apply terminal ANSI colors to BASH and PYTHON command blocks for display."""
        display_msg = re.sub(
            rf"(---START_BASH_COMMAND-{self.uuid}---\n.*?\n---END_BASH_COMMAND-{self.uuid}---)",
            rf"{COLOR_CMD}\1{COLOR_RESET}",
            text,
            flags=re.DOTALL
        )
        display_msg = re.sub(
            rf"(---START_PYTHON_COMMAND-{self.uuid}---\n.*?\n---END_PYTHON_COMMAND-{self.uuid}---)",
            rf"{COLOR_PY_CMD}\1{COLOR_RESET}",
            display_msg,
            flags=re.DOTALL
        )
        return display_msg

    def _handle_turn_budget_and_stats(self) -> bool:
        """Report context/cost stats after a turn and enforce the session budget.
        Returns True if the session should continue, False if the budget was exceeded."""
        # Calculate current context size in real tokens (local tokenizer).
        current_tokens = self.context._history_tokens()
        # Percentage relative to THIS session's model-derived ceiling (falls
        # back to config.CONTEXT_LIMIT if the OpenRouter probe failed).
        context_percent = (current_tokens / self.context.context_limit) * 100

        if self.last_step_cost > 0.0:
            step_info = f"This request: ${self.last_step_cost:.3f} ({self.last_step_input_tokens} tokens)"
            total_info = f"Total: ${self.session_cost:.2f}"
        else:
            # Free models report no pricing data; still show token/context stats
            step_info = f"This request: {self.last_step_input_tokens} tokens"
            total_info = "Total: free"

        context_readout = f"Context: {context_percent:.1f}%"
        if getattr(self, "model_full_context_tokens", None) is not None:
            # Also show how much of the FULL model window this occupies.
            full_pct = (current_tokens / self.model_full_context_tokens) * 100
            context_readout += (
                f" ({current_tokens:,}/{self.context.context_limit:,} budget tokens) "
                f"= {full_pct:.1f}% of {self.model_full_context_tokens:,}-token window"
            )
        else:
            context_readout += f" ({current_tokens:,}/{self.context.context_limit:,} tokens)"
        # Budget readout: only meaningful when a finite budget is set. Guarded
        # so a 0/unset budget never renders a bogus "$0.00/$0.00".
        budget_info = ""
        if self.budget and self.budget > 0:
            budget_info = (
                f" | Budget: ${self.session_cost:.2f}/${self.budget:.2f} "
                f"(${self.remaining_budget():.2f} left)"
            )
        print(f"{COLOR_COST}[Session Stats] {context_readout} | {step_info} | {total_info}{budget_info} | Provider: {self.last_step_provider or 'N/A'}{COLOR_RESET}")

        if self.budget > 0 and self.session_cost >= self.budget:
            print(f"\n[Budget] Session cost ${self.session_cost:.2f} has reached the budget of ${self.budget:.2f}. Ending session.")
            return False

        self.last_step_cost = 0.0
        self.last_step_input_tokens = 0
        self.last_step_provider = None
        return True

    def _run_warmup_exchanges(self):
        """
        Pre-fill a FRESH session with two scripted assistant turns -- a PYTHON
        command printing the interpreter version plus every installed
        3rd-party PyPI package, then a BASH command listing the working
        directory -- executing each in the sandbox and recording
        the real formatted output as the following user message.

        Each template is parsed with the production _extract_blocks() and
        executed via _execute_script(), so the injected transcript is
        byte-for-byte identical in format to a live exchange. Never called for
        resumed sessions (see self.resumed_session).

        Runs for BOTH roles: the orchestrator's sandbox can now read the whole
        project tree (it only differs in WRITE access), so the warmup listings
        are just as meaningful for it as for a standalone agent/subagent.
        """
        print("[System] Running protocol warmup exchanges...")
        for template in WARMUP_TURNS:
            agent_msg = template.format(uuid=self.uuid)

            # Display exactly like a live turn
            print(f"\n[Agent]:\n{self._colorize_commands(agent_msg)}")
            self.context.add_message("assistant", agent_msg)
            self.context.save_history()

            # Dogfood the production parser: the fixed templates MUST parse.
            blocks, error_feedback = self._extract_blocks(agent_msg)
            if error_feedback or not blocks:
                raise RuntimeError(
                    f"Warmup template failed to parse: {error_feedback or 'no blocks found'}"
                )

            cmd_type, script = blocks[0]
            output = self._execute_script(cmd_type, script)
            print(f"\n{COLOR_OUT}{output}{COLOR_RESET}")
            self.context.add_message("user", output)
            self.context.save_history()
            self._log_debug_history()

    def run(self, initial_task: str = None):
        print(f"Agent initialized with UUID: {self.uuid}")
        print("Provide a task to begin.")

        task = initial_task if initial_task else get_vim_prompt()

        # Inject the scratchpad ONCE at the start of a fresh session (resume
        # restores the full history from disk, so the block is already there).
        if not self.resumed_session:
            scratchpad_block = self.context.get_scratchpad_block()
            if scratchpad_block:
                task = scratchpad_block + "\n" + task

        self.context.add_message("user", task)
        self.context.save_history()
        self._log_debug_history()

        # Teach the protocol by example: two scripted turns with real sandbox
        # output, skipped when resuming a session that already has history.
        if not self.resumed_session:
            self._run_warmup_exchanges()

        try:
            while True:
                print("[Agent is thinking...]")
                agent_msg = self._get_llm_response()
                if _SFX_AVAILABLE:
                    try:
                        _sfx.click()
                    except Exception:
                        pass

                print(f"\n[Agent]:\n{self._colorize_commands(agent_msg)}")
                self.context.add_message("assistant", agent_msg)
                self.context.save_history()

                executed, feedback_msg = self.parse_and_execute(agent_msg)
                if not executed:
                    self.context.add_message("user", feedback_msg)

                # Persist BEFORE the budget check below can break the loop.
                # parse_and_execute() commits the executed command's OUTPUT to
                # the in-memory context, but that output must also reach disk or
                # a --resume session would load a dangling assistant command
                # fence with no matching BASH/PYTHON_OUTPUT block (a protocol
                # discontinuity). This covers both the executed-output path and
                # the parse-error feedback path.
                self.context.save_history()

                self._log_debug_history()

                if not self._handle_turn_budget_and_stats():
                    if _SFX_AVAILABLE:
                        try:
                            _sfx.chime_sync()
                        except Exception:
                            pass
                    if not self.is_subagent:
                        self._print_cost_breakdown()
                    break

        except KeyboardInterrupt:
            self._log_debug_history()
            print("\n[System] Session terminated by user (Ctrl+C). Exiting.")
            if not self.is_subagent:
                self._print_cost_breakdown()
            sys.exit(0)
