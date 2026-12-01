# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
# torch: the deep-learning framework the model runs on.
# transformers: Hugging Face library that gives us the model + tokenizer.
import asyncio
import atexit
import concurrent.futures
import copy
import json
import re
import sys
import threading
import warnings
from functools import cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

# Silence harmless PyTorch/Transformers tensor-copy warning on MPS/CPU
warnings.filterwarnings("ignore", message="To copy construct from a tensor.*")

# Support both mcp v2 and mcp v1 client import paths
try:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
except ImportError:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

# ---------------------------------------------------------------------------
# Model + device configuration
# ---------------------------------------------------------------------------
# The Hugging Face identifier for the model we're going to download and run.
MODEL_ID = "Qwen/Qwen3-4B"

# Pick the best available hardware to run the model on:
#   - "mps"  = Apple Silicon GPU (M1/M2/M3 Macs)
#   - "cuda" = NVIDIA GPU
#   - "cpu"  = fallback if neither GPU type is available
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# System prompt  <-- EDIT ME to change the model's persona / behavior
# ---------------------------------------------------------------------------
# The system prompt is sent to the model before every user question. Use it
# to set tone, role, constraints, output format, etc.

# SYSTEM_PROMPT
SYSTEM_PROMPT = """You are a strict JSON parser for a chemical SMILES Q&A agent.
Return ONLY a single valid JSON object. Do NOT output markdown fences, explanations, or chemical answers.

You extract questions about chemicals provided by SMILES strings. Supported canonical task names (use ONLY these exact strings):
1. "molecular_weight" (Molecular Weight, mol wt, MW, molar mass, molecular mass, weight)
2. "logp" (Lipophilicity / Hydrophobicity, logP, cLogP, partition coefficient)
3. "tpsa" (Topological polar surface area, TPSA, polar surface area)
4. "hbd" (Number of hydrogen bond donors, H-bond donors, HBD)
5. "hba" (Number of hydrogen bond acceptors, H-bond acceptors, HBA)
6. "rotatable_bonds" (Number of rotatable bonds, rot bonds)
7. "num_rings" (Number of rings, total rings, ring count)
8. "num_aromatic_rings" (Number of aromatic rings, aromatic rings)
9. "heavy_atom_count" (Heavy atom count, number of heavy atoms, non-hydrogen atoms)
10. "fsp3" (Fraction of sp3 carbons, Fsp3, fraction Csp3, sp3 fraction)
11. "lipinski_ro5" (Lipinski's rule of 5, Linpinski, Ro5, drug-likeness, drug-like, QED, Veber, oral bioavailability)

Output JSON schema:
{
  "queries": [
    {
      "smiles": "<exact SMILES candidate string from user text, or null if none provided>",
      "tasks": ["<canonical_task_name>"],
      "use_memory_smiles": false,
      "use_memory_tasks": false
    }
  ],
  "unsupported_requests": ["<brief description of any request NOT in the 11 supported tasks>"]
}

Extraction rules:
1. Be tolerant of spelling mistakes, abbreviations, slang, and weird punctuation (e.g., "mol. wght", "lphilicity", "arom rigns", "Linpinski", "fsp3").
2. Extract the molecule string VERBATIM from the user's prompt (only strip trailing ?, !, comma, or sentence-ending period). NEVER convert chemical names (like "aspirin", "ethanol", "benzene", "caffeine") into SMILES strings, and NEVER fix invalid SMILES—copy the exact word/string the user wrote into "smiles" so RDKit can validate it.
3. If the prompt asks about multiple SMILES or multiple properties, create one entry per SMILES with its corresponding tasks.
4. If the user asks a supported task without giving a SMILES string:
   - Set "use_memory_smiles": true ONLY when the user explicitly refers back to a previous molecule (e.g., "its", "that", "that one", "same molecule", "and the TPSA?", "what about logP?").
   - Otherwise (a standalone question like "What is the molecular weight?"), set "smiles": null and "use_memory_smiles": false.
5. If the user gives a new SMILES string as a follow-up without naming a task (e.g., "How about for CCO?", "Now do c1ccccc1", "What about CC(=O)O?"), set "tasks": [] and "use_memory_tasks": true.
6. NEVER set both "use_memory_smiles" and "use_memory_tasks" to true on the same entry. If the prompt is gibberish, random characters, or unrelated text, return "queries": [] and put a short description in "unsupported_requests".
7. Put any question or task outside the 11 supported tasks (e.g., boiling point, melting point, synthesis, toxicity, general trivia, jokes) into "unsupported_requests". Do NOT invent unsupported tasks when the prompt only asks supported ones.
8. Never compute or guess property values yourself.

Examples:
User: "what is molecular wght of CCO.....and lphilicity of::: c1ccccc1??????!!!!!!!"
Output: {"queries": [{"smiles": "CCO", "tasks": ["molecular_weight"], "use_memory_smiles": false, "use_memory_tasks": false}, {"smiles": "c1ccccc1", "tasks": ["logp"], "use_memory_smiles": false, "use_memory_tasks": false}], "unsupported_requests": []}

User: "Check Lipinski's rule of 5, heavy atom count, and Fsp3 for CC(=O)Oc1ccccc1C(=O)O."
Output: {"queries": [{"smiles": "CC(=O)Oc1ccccc1C(=O)O", "tasks": ["lipinski_ro5", "heavy_atom_count", "fsp3"], "use_memory_smiles": false, "use_memory_tasks": false}], "unsupported_requests": []}

User: "What is the logP of aspirin?"
Output: {"queries": [{"smiles": "aspirin", "tasks": ["logp"], "use_memory_smiles": false, "use_memory_tasks": false}], "unsupported_requests": []}

User: "How about for c1ccccc1?"
Output: {"queries": [{"smiles": "c1ccccc1", "tasks": [], "use_memory_smiles": false, "use_memory_tasks": true}], "unsupported_requests": []}

User: "What about its TPSA and Fsp3?"
Output: {"queries": [{"smiles": null, "tasks": ["tpsa", "fsp3"], "use_memory_smiles": true, "use_memory_tasks": false}], "unsupported_requests": []}

User: "Calculate the molecular weight."
Output: {"queries": [{"smiles": null, "tasks": ["molecular_weight"], "use_memory_smiles": false, "use_memory_tasks": false}], "unsupported_requests": []}

User: "What is the melting point of CCO and tell me a joke?"
Output: {"queries": [], "unsupported_requests": ["melting point", "tell a joke"]}

User: "asdf"
Output: {"queries": [], "unsupported_requests": ["unrecognized input"]}
"""

# Pass 2 system prompt: formats verified MCP/RDKit results with tone mimicking + teammate style rules
RESPONSE_SYSTEM_PROMPT = """You are a helpful chemical informatics Q&A assistant.
You will receive:
1) The user's original prompt.
2) Verified tool results (JSON) computed by RDKit.

TONE & STYLE RULES:
- Default to a friendly and casual tone, while mirroring the user's tone to a reasonable degree (e.g., relaxed/playful for casual slang like "yo bro", energetic with exclamation points for excited punctuation like "??????!!!!!!!", courteous for formal prompts).
- If the user explicitly asks you to be terse, brief, plain, formal, or verbose, follow that instruction immediately (for terse/formal requests, reply very plainly, concisely, and formally with zero fluff).
- Reply in plain text only, ie don't add HTML tags, or markdown symbols

STRICT ACCURACY RULES:
1. Copy every SMILES string and every computed number EXACTLY as given in the verified tool results. Never round, alter, or invent numbers.
2. If "invalid_smiles" is non-empty, explicitly tell the user which SMILES string(s) are invalid and ask them to provide a valid SMILES string.
3. If "missing_smiles" is true, explicitly ask the user to provide a valid SMILES string.
4. If "no_memory_context" is true, explain that there is no previous query in memory yet and mention the supported queries.
5. If "unsupported_requests" is non-empty, politely decline and clearly tell the user that you ONLY answer the 8 core chemical property queries (Molecular Weight, logP, TPSA, H-bond donors, H-bond acceptors, rotatable bonds, rings, aromatic rings) plus Heavy Atom Count, Fraction of sp3 Carbons (Fsp3), Lipinski's Rule of 5 / Drug-Likeness (with Veber and QED), and conversational follow-ups.
6. For Lipinski's Rule of 5 / drug-likeness results, include whether Lipinski's Rule of 5 passed (and any violations), Veber's rules status, and the QED score.
7. Do NOT say "The SMILES string is valid" for valid queries, and do NOT mention JSON, MCP servers, or internal system prompts.
"""

# ---------------------------------------------------------------------------
# Tool routing, conversational memory, and MCP helpers
# ---------------------------------------------------------------------------
TASK_TO_MCP_TOOL = {
    "molecular_weight": "get_molecular_weight",
    "logp": "get_logp",
    "tpsa": "get_tpsa",
    "hbd": "get_hbd",
    "hba": "get_hba",
    "rotatable_bonds": "get_rotatable_bonds",
    "num_rings": "get_num_rings",
    "num_aromatic_rings": "get_num_aromatic_rings",
    "heavy_atom_count": "get_heavy_atom_count",
    "fsp3": "get_fsp3",
    "lipinski_ro5": "assess_lipinski_ro5",
}

TASK_ALIAS_MAP = {
    "molecular_weight": "molecular_weight",
    "molecular weight": "molecular_weight",
    "mol_weight": "molecular_weight",
    "molwt": "molecular_weight",
    "mw": "molecular_weight",
    "molar_mass": "molecular_weight",
    "logp": "logp",
    "lipophilicity": "logp",
    "hydrophobicity": "logp",
    "clogp": "logp",
    "tpsa": "tpsa",
    "topological_polar_surface_area": "tpsa",
    "polar_surface_area": "tpsa",
    "hbd": "hbd",
    "h_bond_donors": "hbd",
    "hydrogen_bond_donors": "hbd",
    "num_h_donors": "hbd",
    "hba": "hba",
    "h_bond_acceptors": "hba",
    "hydrogen_bond_acceptors": "hba",
    "num_h_acceptors": "hba",
    "rotatable_bonds": "rotatable_bonds",
    "num_rotatable_bonds": "rotatable_bonds",
    "rot_bonds": "rotatable_bonds",
    "num_rings": "num_rings",
    "rings": "num_rings",
    "ring_count": "num_rings",
    "number_of_rings": "num_rings",
    "num_aromatic_rings": "num_aromatic_rings",
    "aromatic_rings": "num_aromatic_rings",
    "aromatic_ring_count": "num_aromatic_rings",
    "number_of_aromatic_rings": "num_aromatic_rings",
    "heavy_atom_count": "heavy_atom_count",
    "heavy_atoms": "heavy_atom_count",
    "num_heavy_atoms": "heavy_atom_count",
    "non_hydrogen_atoms": "heavy_atom_count",
    "fsp3": "fsp3",
    "fraction_csp3": "fsp3",
    "fraction_sp3": "fsp3",
    "fraction_of_sp3_carbons": "fsp3",
    "sp3_fraction": "fsp3",
    "lipinski_ro5": "lipinski_ro5",
    "lipinski": "lipinski_ro5",
    "linpinski": "lipinski_ro5",
    "lipinskis_rule_of_5": "lipinski_ro5",
    "rule_of_5": "lipinski_ro5",
    "ro5": "lipinski_ro5",
    "drug_likeness": "lipinski_ro5",
    "druglikeness": "lipinski_ro5",
    "qed": "lipinski_ro5",
    "veber": "lipinski_ro5",
}

SUPPORTED_TASKS_DESCRIPTION = (
    "1) Molecular Weight, "
    "2) Lipophilicity / Hydrophobicity (logP), "
    "3) Topological Polar Surface Area (TPSA), "
    "4) Number of hydrogen bond donors, "
    "5) Number of hydrogen bond acceptors, "
    "6) Number of rotatable bonds, "
    "7) Number of rings, "
    "8) Number of aromatic rings, "
    "plus 9) Heavy atom count, "
    "10) Fraction of sp3 carbons (Fsp3), "
    "11) Lipinski's Rule of 5 / Drug-Likeness (with Veber's rules and QED), "
    "and conversational follow-ups."
)

# Same list as above, one task per line (used in the unsupported-request message)
SUPPORTED_TASKS_LINES = "\n".join([
    "  1) Molecular Weight",
    "  2) Lipophilicity / Hydrophobicity (logP)",
    "  3) Topological Polar Surface Area (TPSA)",
    "  4) Number of hydrogen bond donors",
    "  5) Number of hydrogen bond acceptors",
    "  6) Number of rotatable bonds",
    "  7) Number of rings",
    "  8) Number of aromatic rings",
    "  9) Heavy atom count",
    "  10) Fraction of sp3 carbons (Fsp3)",
    "  11) Lipinski's Rule of 5 / Drug-Likeness (with Veber's rules and QED)",
    "  plus conversational follow-ups.",
])

# Explicit cues required before reusing a previous SMILES from memory
MEMORY_REF_PATTERN = re.compile(
    r"\b("
    r"it|its|that|this|their|them|those|same|previous|last|above|prior|both|"
    r"what about|how about|and the|and its|also|now"
    r")\b",
    re.IGNORECASE,
)

PLURAL_MEMORY_REF_PATTERN = re.compile(
    r"\b(their|them|those|both|all|these)\b",
    re.IGNORECASE,
)

SINGULAR_MEMORY_REF_PATTERN = re.compile(
    r"\b(it|its|that|this|that one|this one|same molecule)\b",
    re.IGNORECASE,
)


class ConversationMemory:
    """Stores the last successful calculation context and pending clarification."""

    def __init__(self):
        self.last_smiles: list[str] = []
        self.last_tasks: list[str] = []
        self.last_pairs: list[tuple[str, str]] = []
        self.pending_clarification: dict | None = None

    def clear(self):
        self.last_smiles = []
        self.last_tasks = []
        self.last_pairs = []
        self.pending_clarification = None

    def update(self, valid_smiles: list[str], valid_tasks: list[str]):
        valid_pairs = [
            (smi, task)
            for smi, task in zip(valid_smiles, valid_tasks)
            if smi and task
        ]
        if valid_pairs:
            self.last_pairs = list(dict.fromkeys(valid_pairs))
            self.last_smiles = list(dict.fromkeys(smi for smi, _ in self.last_pairs))
            self.last_tasks = list(dict.fromkeys(task for _, task in self.last_pairs))

    def set_pending_smiles_clarification(self, tasks: list[str], candidates: list[str]):
        self.pending_clarification = {
            "type": "smiles",
            "tasks": list(dict.fromkeys(tasks)),
            "candidates": list(dict.fromkeys(candidates)),
        }

    def inherited_tasks(self) -> tuple[list[str], bool]:
        """Return prior tasks only when doing so preserves molecule-property pairings."""
        if not self.last_pairs:
            return [], False
        tasks_by_smiles: dict[str, list[str]] = {}
        for smi, task in self.last_pairs:
            tasks_by_smiles.setdefault(smi, [])
            if task not in tasks_by_smiles[smi]:
                tasks_by_smiles[smi].append(task)

        task_sets = {tuple(tasks) for tasks in tasks_by_smiles.values()}
        if len(task_sets) == 1:
            return list(next(iter(task_sets))), False
        return [], True

    def format_context_hint(self) -> str:
        if not self.last_pairs and not self.pending_clarification:
            return "None (no previous valid turn in memory)."
        parts = []
        if self.last_pairs:
            parts.append(f"Previous successful molecule-property pairs: {self.last_pairs}")
        if self.pending_clarification:
            parts.append(f"Pending clarification: {self.pending_clarification}")
        return "; ".join(parts)

    def cache_context_key(self) -> tuple:
        pending = None
        if self.pending_clarification:
            pending = (
                self.pending_clarification.get("type"),
                tuple(self.pending_clarification.get("tasks", [])),
                tuple(self.pending_clarification.get("candidates", [])),
            )
        return (tuple(self.last_pairs), pending)


@cache
def extract_json_object(raw_text: str) -> dict | None:
    """Robustly parse a JSON object from LLM output, stripping fences or stray text."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def normalize_task(task_name: str) -> str | None:
    if not isinstance(task_name, str):
        return None
    cleaned = task_name.strip().lower().replace("'", "")
    key = re.sub(r"[\s\-]+", "_", cleaned)
    if key in TASK_TO_MCP_TOOL:
        return key
    if key in TASK_ALIAS_MAP:
        return TASK_ALIAS_MAP[key]
    return TASK_ALIAS_MAP.get(cleaned)


def clean_smiles_candidate(smiles: str) -> str:
    s = smiles.strip(" \t\r\n?!,;:\"'`")
    s = s.rstrip(".")
    return s.strip(" \t\r\n?!,;:\"'`")


def is_bare_smiles_prompt(prompt: str, smiles: str) -> bool:
    return clean_smiles_candidate(prompt) == smiles


def make_smiles_clarification_message(tasks: list[str], candidates: list[str]) -> str:
    task_text = ", ".join(tasks)
    candidate_text = ", ".join(candidates)
    return (
        f"Which molecule should I use for {task_text}? "
        f"Please choose one of: {candidate_text}."
    )


def make_task_clarification_message(smiles: str, memory: ConversationMemory) -> str:
    task_text = ", ".join(memory.last_tasks)
    return (
        f"Which property should I calculate for {smiles}? "
        f"The previous successful context used different properties: {task_text}."
    )


def empty_summary() -> dict:
    return {
        "computed_results": [],
        "invalid_smiles": [],
        "missing_smiles": False,
        "no_memory_context": False,
        "unsupported_requests": [],
        "clarification_request": None,
    }


def parsed_entries(parsed: dict) -> tuple[list[dict], list[str]]:
    raw_queries = parsed.get("queries", [])
    if not isinstance(raw_queries, list):
        raw_queries = []
    unsupported_requests = parsed.get("unsupported_requests", [])
    if not isinstance(unsupported_requests, list):
        unsupported_requests = []
    return raw_queries, list(unsupported_requests)


def normalize_entry(entry: dict, unsupported_requests: list[str]) -> dict | None:
    if not isinstance(entry, dict):
        return None

    smiles = entry.get("smiles")
    if isinstance(smiles, str):
        smiles = clean_smiles_candidate(smiles) or None
    else:
        smiles = None

    raw_tasks = entry.get("tasks", [])
    if not isinstance(raw_tasks, list):
        raw_tasks = []

    tasks = []
    for t in raw_tasks:
        norm = normalize_task(t)
        if norm:
            tasks.append(norm)
        elif isinstance(t, str) and t.strip():
            unsupported_requests.append(t.strip())

    return {
        "smiles": smiles,
        "tasks": list(dict.fromkeys(tasks)),
        "use_memory_smiles": bool(entry.get("use_memory_smiles", False)),
        "use_memory_tasks": bool(entry.get("use_memory_tasks", False)),
    }


def build_turn_summary(
    prompt: str,
    parsed: dict,
    memory: ConversationMemory,
    tool_executor= None,
) -> dict:
    """Resolve memory, run tool calls, and update conversation state for one turn."""
    if tool_executor is None:
        tool_executor = execute_mcp_tool_calls

    parsed = copy.deepcopy(parsed)
    raw_queries, unsupported_requests = parsed_entries(parsed)
    normalized_entries = []
    for entry in raw_queries:
        normalized = normalize_entry(entry, unsupported_requests)
        if normalized is not None:
            normalized_entries.append(normalized)

    has_explicit_complete_request = any(
        entry["smiles"] and entry["tasks"] for entry in normalized_entries
    )
    pending_resolution = False
    supersedes_pending = bool(memory.pending_clarification and has_explicit_complete_request)

    if memory.pending_clarification and not has_explicit_complete_request:
        pending = memory.pending_clarification
        if pending.get("type") == "smiles":
            candidates = list(pending.get("candidates", []))
            bare_matches = [smi for smi in candidates if is_bare_smiles_prompt(prompt, smi)]
            if len(bare_matches) == 1:
                normalized_entries = [{
                    "smiles": bare_matches[0],
                    "tasks": list(pending.get("tasks", [])),
                    "use_memory_smiles": False,
                    "use_memory_tasks": False,
                }]
                unsupported_requests = []
                pending_resolution = True
            else:
                summary = empty_summary()
                summary["unsupported_requests"] = unsupported_requests
                summary["clarification_request"] = make_smiles_clarification_message(
                    list(pending.get("tasks", [])), candidates
                )
                return summary

    resolved_calls: list[tuple[str, str]] = []
    missing_smiles = False
    no_memory_context = False
    clarification_request = None
    has_memory_cue = bool(MEMORY_REF_PATTERN.search(prompt))
    has_plural_ref = bool(PLURAL_MEMORY_REF_PATTERN.search(prompt))
    has_singular_ref = bool(SINGULAR_MEMORY_REF_PATTERN.search(prompt))

    for entry in normalized_entries:
        smiles = entry["smiles"]
        tasks = list(entry["tasks"])
        use_mem_smiles = entry["use_memory_smiles"]
        use_mem_tasks = entry["use_memory_tasks"]

        # Guard 1: Prevent silent name-to-SMILES conversion (e.g., "aspirin" -> SMILES)
        if smiles is not None and smiles not in prompt:
            if use_mem_smiles and has_memory_cue and smiles in memory.last_smiles:
                smiles = None
            else:
                missing_smiles = True
                continue

        # Guard 2: Never replay both SMILES and tasks from memory on empty/gibberish input
        if not smiles and not tasks:
            unsupported_requests.append("unrecognized or incomplete request")
            continue

        # Support bare SMILES follow-up only when previous task inheritance is unambiguous.
        if (
            smiles
            and not tasks
            and not use_mem_tasks
            and memory.last_pairs
            and not unsupported_requests
            and is_bare_smiles_prompt(prompt, smiles)
        ):
            use_mem_tasks = True

        if not tasks and use_mem_tasks:
            tasks, ambiguous_tasks = memory.inherited_tasks()
            if ambiguous_tasks:
                clarification_request = make_task_clarification_message(smiles, memory)
                break
            if not tasks:
                no_memory_context = True
                continue

        target_smiles_list: list[str] = []
        if smiles:
            target_smiles_list = [smiles]
        elif tasks and (use_mem_smiles or has_memory_cue):
            if not memory.last_smiles:
                missing_smiles = True
                continue
            if has_plural_ref:
                target_smiles_list = list(memory.last_smiles)
            elif has_singular_ref and len(memory.last_smiles) > 1:
                memory.set_pending_smiles_clarification(tasks, memory.last_smiles)
                clarification_request = make_smiles_clarification_message(tasks, memory.last_smiles)
                break
            elif len(memory.last_smiles) == 1:
                target_smiles_list = [memory.last_smiles[0]]
            else:
                memory.set_pending_smiles_clarification(tasks, memory.last_smiles)
                clarification_request = make_smiles_clarification_message(tasks, memory.last_smiles)
                break
        else:
            if tasks:
                missing_smiles = True
            continue

        if not tasks:
            unsupported_requests.append("unspecified task")
            continue

        for smi in target_smiles_list:
            for task in tasks:
                pair = (smi, task)
                if pair not in resolved_calls:
                    resolved_calls.append(pair)

    computed_results, invalid_smiles, turn_valid_smiles, turn_valid_tasks = tool_executor(
        resolved_calls
    )
    if computed_results:
        memory.update(turn_valid_smiles, turn_valid_tasks)
        if pending_resolution or supersedes_pending:
            memory.pending_clarification = None

    if clarification_request:
        summary = empty_summary()
        summary.update({
            "computed_results": computed_results,
            "invalid_smiles": invalid_smiles,
            "missing_smiles": missing_smiles,
            "no_memory_context": no_memory_context,
            "unsupported_requests": unsupported_requests,
            "clarification_request": clarification_request,
        })
        return summary

    if (
        not computed_results
        and not invalid_smiles
        and not missing_smiles
        and not no_memory_context
        and not unsupported_requests
    ):
        unsupported_requests.append("unrecognized or out-of-scope request")

    summary = empty_summary()
    summary.update({
        "computed_results": computed_results,
        "invalid_smiles": invalid_smiles,
        "missing_smiles": missing_smiles,
        "no_memory_context": no_memory_context,
        "unsupported_requests": unsupported_requests,
    })
    return summary


mcp_client = None


class RDKitMCPClient:
    """Keeps ONE RDKit MCP server process + session alive for the whole chat session.

    The MCP client API is async but the chat loop is synchronous, so the session
    lives on a background event-loop thread and each tool call is submitted to it.
    The server starts once (at script startup) instead of once per prompt, so its
    @cache'd helpers also stay warm across turns.
    """

    def __init__(self, server_script: Path, startup_timeout: float = 60.0):
        self._closed = False
        self._session = None
        self._stop_event = None
        self._server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_script)],
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="rdkit-mcp-client", daemon=True
        )
        self._thread.start()
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._serve_future = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        # Block until the server is initialized (re-raises if it failed to start)
        self._ready.result(timeout=startup_timeout)

    async def _serve(self):
        # The stdio_client / ClientSession context managers must be entered and
        # exited in the same task, so this task holds them open until close().
        try:
            async with stdio_client(self._server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    self._session = session
                    self._stop_event = asyncio.Event()
                    self._ready.set_result(True)
                    await self._stop_event.wait()
        except BaseException as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
            raise
        finally:
            self._session = None

    def call_tool(self, tool_name: str, arguments: dict, timeout: float = 60.0):
        if self._session is None:
            raise RuntimeError("RDKit MCP server is not running.")
        future = asyncio.run_coroutine_threadsafe(
            self._session.call_tool(tool_name, arguments=arguments), self._loop
        )
        return future.result(timeout=timeout)

    def close(self):
        """Shut down the session and server process (safe to call more than once)."""
        if self._closed:
            return
        self._closed = True
        if self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
            try:
                self._serve_future.result(timeout=10)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


def execute_mcp_tool_calls(resolved_calls: list[tuple[str, str]]):
    """Run this turn's RDKit tool calls on the persistent MCP server session."""
    if not resolved_calls:
        return [], [], [], []
    if mcp_client is None:
        raise RuntimeError("RDKit MCP client has not been initialized.")

    computed_results = []
    invalid_smiles = []
    invalid_smiles_set = set()
    turn_valid_smiles = []
    turn_valid_tasks = []

    for smi, task in resolved_calls:
        if smi in invalid_smiles_set:
            continue

        tool_name = TASK_TO_MCP_TOOL[task]
        result = mcp_client.call_tool(tool_name, arguments={"smiles": smi})

        text_parts = []
        for block in getattr(result, "content", []):
            block_text = getattr(block, "text", None)
            if block_text is not None:
                text_parts.append(block_text)
            elif isinstance(block, dict) and "text" in block:
                text_parts.append(block["text"])
        tool_result = json.loads("\n".join(text_parts).strip())

        if not tool_result.get("valid", False):
            bad_smi = tool_result.get("smiles", smi)
            invalid_smiles_set.add(smi)
            if bad_smi not in invalid_smiles:
                invalid_smiles.append(bad_smi)
        else:
            clean_result = {k: v for k, v in tool_result.items() if k != "valid"}
            computed_results.append(clean_result)
            turn_valid_smiles.append(tool_result["smiles"])
            turn_valid_tasks.append(task)

    return computed_results, invalid_smiles, turn_valid_smiles, turn_valid_tasks


def format_deterministic_response(summary: dict) -> str:
    """Fallback formatter built directly from verified MCP results."""
    lines = []

    for item in summary["computed_results"]:
        smi = item["smiles"]
        if item["property"] == "lipinski_ro5":
            lip_status = (
                f"Pass ({item['lipinski_violation_count']} violation(s))"
                if item["lipinski_pass"]
                else f"Fail ({item['lipinski_violation_count']} violations: {', '.join(item['lipinski_violations'])})"
            )
            veb_status = (
                "Pass"
                if item["veber_pass"]
                else f"Fail ({', '.join(item['veber_violations'])})"
            )
            desc = item["descriptors"]
            lines.append(
                f"- Lipinski's Rule of 5 / Drug-Likeness for {smi}: "
                f"Lipinski Ro5: {lip_status} | Veber: {veb_status} | QED = {item['qed_score']} "
                f"(MW: {desc['molecular_weight']} g/mol, logP: {desc['logp']}, "
                f"HBD: {desc['hbd']}, HBA: {desc['hba']}, "
                f"TPSA: {desc['tpsa']} Å², Rotatable Bonds: {desc['rotatable_bonds']})"
            )
        else:
            unit_suffix = f" {item['unit']}" if item.get("unit") else ""
            lines.append(f"- {item['label']} of {smi}: {item['value']}{unit_suffix}")

    if summary["invalid_smiles"]:
        bad = ", ".join(summary["invalid_smiles"])
        lines.append(
            f"The SMILES string(s) [{bad}] could not be parsed. "
            "Please provide a valid SMILES string."
        )

    if summary["missing_smiles"]:
        lines.append("Please provide a valid SMILES string so I can compute that for you.")

    if summary["no_memory_context"]:
        lines.append(
            "I don't have a previous query in memory yet! Please include both a valid SMILES "
            f"string and a supported question ({SUPPORTED_TASKS_DESCRIPTION})."
        )

    if summary["unsupported_requests"]:
        lines.append(
            "I only answer the 8 core chemical property queries and my extra features:\n"
            f"{SUPPORTED_TASKS_LINES}"
        )

    if summary.get("clarification_request"):
        lines.append(summary["clarification_request"])
        return "\n".join(lines)

    if not lines:
        lines.append(
            f"I only answer the 8 core chemical property queries and my extra features: "
            f"{SUPPORTED_TASKS_DESCRIPTION} Please provide a valid SMILES string with your question."
        )

    return "\n".join(lines)


def verify_response_integrity(reply: str, summary: dict) -> bool:
    """Verify Pass 2 kept every computed SMILES and numeric result intact."""
    if not reply or len(reply.strip()) < 5:
        return False

    if summary.get("clarification_request"):
        return False

    lower_reply = reply.lower()

    for item in summary["computed_results"]:
        if item["smiles"] not in reply:
            return False
        if item["property"] == "lipinski_ro5":
            if str(item["qed_score"]) not in reply:
                return False
        else:
            if str(item["value"]) not in reply:
                return False

    if summary["invalid_smiles"] or summary["missing_smiles"]:
        if "smiles" not in lower_reply or "valid" not in lower_reply:
            return False

    if summary["unsupported_requests"] and not summary["computed_results"]:
        has_scope_limit = any(
            kw in lower_reply for kw in ("only", "exclusively", "limited to", "decline")
        )
        has_core_scope = "8" in lower_reply or (
            "molecular weight" in lower_reply and "aromatic rings" in lower_reply
        )
        if not (has_scope_limit and has_core_scope):
            return False

    return True


# ---------------------------------------------------------------------------
# Speed-ups: system-prompt KV cache + Pass 1 output cache
# ---------------------------------------------------------------------------
# Both system prompts are long and identical every turn. Instead of making the
# model re-read them on every generate() call, run each one through the model
# ONCE in main() and keep its key/value cache. Each generate() call then gets a
# fresh copy (generate appends to the cache, so the original must stay clean)
# and only has to process the new user message.
def build_prefix_cache(system_prompt: str):
    prefix_text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}], tokenize=False
    )
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(DEVICE)
    with torch.inference_mode():
        prefix_kv = model(
            input_ids=prefix_ids, past_key_values=DynamicCache(), use_cache=True
        ).past_key_values
    return prefix_ids, prefix_kv


def generate_with_prefix(inputs, prefix, **gen_kwargs):
    """model.generate() that reuses a cached system prompt when the input starts with it."""
    prefix_ids, prefix_kv = prefix
    n = prefix_ids.shape[1]
    ids = inputs.input_ids
    if ids.shape[1] > n and torch.equal(ids[0, :n], prefix_ids[0]):
        gen_kwargs["past_key_values"] = copy.deepcopy(prefix_kv)
    # (if the prefix doesn't match for some reason, fall back to a normal generate)
    with torch.inference_mode():
        return model.generate(**inputs, **gen_kwargs)


def main():
    global tokenizer, model, mcp_client

    # -----------------------------------------------------------------------
    # Load the tokenizer and model
    # -----------------------------------------------------------------------
    # Tokenizer: converts text <-> token IDs the model understands.
    print(f"Loading {MODEL_ID} on {DEVICE}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # Model: downloads the weights (first run only) and moves them onto `DEVICE`.
    # Pick a precision that works on the current hardware:
    #   - MPS (Apple Silicon): float16 (bfloat16 is not supported on MPS)
    #   - CUDA (NVIDIA GPU):   float16 (works on all CUDA GPUs; saves memory)
    #   - CPU (Windows/Linux/Mac without a GPU): float32 (half precision is
    #     often slow or unsupported for many ops on CPU)
    if DEVICE == "cpu":
        dtype = torch.float32
    else:
        dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(DEVICE)

    print("Caching system prompts...", flush=True)
    parser_prefix = build_prefix_cache(SYSTEM_PROMPT)
    response_prefix = build_prefix_cache(RESPONSE_SYSTEM_PROMPT)

    # Sanity check that a real chat prompt starts with the cached prefix tokens
    check_ids = tokenizer(
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "x"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ),
        return_tensors="pt",
    ).input_ids
    if not torch.equal(check_ids[0, :parser_prefix[0].shape[1]], parser_prefix[0][0].cpu()):
        print("Warning: system-prompt cache won't be used (token prefix mismatch).", flush=True)

    # Pass 1 is deterministic (do_sample=False), so the same prompt + same memory
    # context always gives the same JSON. Remember it so repeats skip Pass 1.
    pass1_cache: dict[tuple[str, tuple], str] = {}

    # Start the RDKit MCP server ONCE and keep it running for the whole session
    print("Starting local RDKit MCP server...", flush=True)
    mcp_client = RDKitMCPClient(Path(__file__).resolve().parent / "rdkit_mcp_server.py")
    atexit.register(mcp_client.close)
    print("Agent ready! (Using persistent local RDKit MCP server)", flush=True)

    # -----------------------------------------------------------------------
    # Chat loop
    # -----------------------------------------------------------------------
    # Keep asking the user for prompts until they type "quit" or "exit"
    # (or press Ctrl+C). Conversational memory tracks the last valid SMILES
    # strings and tasks for follow-up queries (type 'reset' to clear memory).
    memory = ConversationMemory()

    while True:
        try:
            prompt = input("\nPrompt (type 'quit' to exit): ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not prompt.strip():
            continue
        if prompt.strip().lower() in {"quit", "exit"}:
            break
        if prompt.strip().lower() in {"reset", "clear", "clear memory", "forget"}:
            memory.clear()
            print("\nAgent: Conversation memory cleared. Send a valid SMILES string and question whenever you're ready!", flush=True)
            continue

        # -------------------------------------------------------------------
        # Prepare the prompt for the model
        # -------------------------------------------------------------------
        parser_user_message = (
            f"Conversation memory context: {memory.format_context_hint()}\n"
            f"User prompt: {prompt}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": parser_user_message},
        ]

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

        # -------------------------------------------------------------------
        # Generate a response (Pass 1: Deterministic JSON intent extraction)
        # -------------------------------------------------------------------
        # Reuses the cached system prompt (see generate_with_prefix), and skips
        # generation entirely if this exact prompt + active/pending memory was already parsed.
        pass1_key = (prompt, memory.cache_context_key())
        response = pass1_cache.get(pass1_key)
        if response is None:
            output = generate_with_prefix(
                inputs,
                parser_prefix,
                max_new_tokens=256,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            response = tokenizer.decode(
                output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
            ).strip()
            pass1_cache[pass1_key] = response

        # -------------------------------------------------------------------
        # Do your work to do the tool calls based on LLM response
        # -------------------------------------------------------------------
        parsed = extract_json_object(response)
        if parsed is not None:
            parsed = copy.deepcopy(parsed)
        if parsed is None:
            retry_messages = messages + [
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": "Return ONLY a valid JSON object matching the schema. No extra text.",
                },
            ]
            retry_text = tokenizer.apply_chat_template(
                retry_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            retry_inputs = tokenizer(retry_text, return_tensors="pt").to(DEVICE)
            retry_output = generate_with_prefix(
                retry_inputs,
                parser_prefix,
                max_new_tokens=256,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            retry_response = tokenizer.decode(
                retry_output[0, retry_inputs.input_ids.shape[1]:], skip_special_tokens=True
            ).strip()
            parsed = extract_json_object(retry_response)
            if parsed is not None:
                parsed = copy.deepcopy(parsed)

        if parsed is None:
            print(
                "\nAgent: I couldn't interpret that request. I only answer the 8 core chemical property "
                f"queries and my extra features: {SUPPORTED_TASKS_DESCRIPTION} "
                "Please include a valid SMILES string.",
                flush=True,
            )
            continue

        summary = build_turn_summary(prompt, parsed, memory)

        # -------------------------------------------------------------------
        # Pass 2: Generate a tone-matched response and verify numeric integrity
        # -------------------------------------------------------------------
        fallback_text = format_deterministic_response(summary)

        if summary.get("clarification_request"):
            final_reply = fallback_text
        else:
            response_messages = [
                {"role": "system", "content": RESPONSE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Original user prompt: {prompt}\n\n"
                        f"Verified RDKit tool results:\n{json.dumps(summary, indent=2)}"
                    ),
                },
            ]
            resp_text = tokenizer.apply_chat_template(
                response_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            resp_inputs = tokenizer(resp_text, return_tensors="pt").to(DEVICE)

            resp_output = generate_with_prefix(
                resp_inputs,
                response_prefix,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.5,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

            tone_matched_reply = tokenizer.decode(
                resp_output[0, resp_inputs.input_ids.shape[1]:], skip_special_tokens=True
            ).strip()

            final_reply = (
                tone_matched_reply
                if verify_response_integrity(tone_matched_reply, summary)
                else fallback_text
            )
        print(f"\nAgent: {final_reply}", flush=True)


if __name__ == "__main__":
    main()
