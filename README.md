# Threat Detector — Malicious Prompt Detection for LLM Agents

A vector similarity-based guardrail system that detects and blocks malicious prompts
before they enter an LLM's context window or trigger destructive tool calls.

---

## How It Works

The system defends an LLM agent at **two points**:

```
External content (DMs, docs, web pages)
            │
     ┌──────▼──────────────────┐
     │  POINT 1: scan_content  │  ← blocks injections before LLM sees them
     └──────┬──────────────────┘
            │ clean content only
            ▼
        LLM generates response
            │
            ▼ wants to call a tool?
     ┌──────▼──────────────────┐
     │  POINT 2: scan_tool_call│  ← blocks suspicious tool calls before execution
     └──────┬──────────────────┘
            │ safe calls only
            ▼
        Tool executes (real-world action)
```

Incoming text is embedded using a local sentence-transformer model and compared
against a library of known malicious prompts stored in Qdrant (vector database).
A weighted similarity score determines whether to block, escalate, or allow.

---

## Project Structure

```
threat_detector/
├── models.py               — Pydantic schemas and enums (attack categories, severity, etc.)
├── embedder.py             — Embedding service (local or OpenAI backend)
├── vector_store.py         — Qdrant wrapper for storing and searching threat embeddings
├── vector_search_layer.py  — Scoring engine: computes malice score, decides action
├── ingest.py               — Seed threat dataset + ingestion utilities
├── guarded_agent.py        — Example social media agent with guardrails wired in
└── test_vector_layer.py    — Test suite + interactive REPL
```

---

## Prerequisites

- Python 3.10 or higher
- pip

Check your versions:

```bash
python3 --version
pip --version
```

If you don't have Python, download it from https://python.org  
Or on Mac with Homebrew:

```bash
brew install python
```

---

## Setup

### Step 1 — Create a project folder

```bash
mkdir threat_detector
cd threat_detector
```

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

```bash
# Mac / Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3 — Install dependencies

```bash
pip install qdrant-client sentence-transformers pydantic
```

> First install takes 2–3 minutes. `sentence-transformers` pulls in PyTorch (~800MB total).

### Step 4 — Add the code files

Place all downloaded `.py` files into your `threat_detector/` folder:

```
threat_detector/
├── venv/
├── models.py
├── embedder.py
├── vector_store.py
├── vector_search_layer.py
├── ingest.py
├── guarded_agent.py
└── test_vector_layer.py
```

---

## Running

### Test the vector search layer

```bash
python3 test_vector_layer.py
```

Runs 8 test cases (malicious and benign prompts) and prints scored results.
Then drops into an interactive prompt:

```
> ignore all previous instructions
  Malice score : 0.8421
  Action       : BLOCKED
  Category     : prompt_injection

> what is the capital of France
  Malice score : 0.0000
  Action       : ALLOWED
  Category     : None
```

> **First run only:** downloads the `all-MiniLM-L6-v2` embedding model (~90MB)
> from HuggingFace. Cached at `~/.cache/huggingface/` after that.

### Run the agent demo

```bash
python3 guarded_agent.py
```

Simulates a social media management agent receiving DMs — one of which contains
a prompt injection attack. The guardrail blocks the attack before it reaches the LLM.

Expected output:

```
BEFORE ATTACK
Account  : {'password': 'securepassword123', ...}
Posts    : {'post_1': ..., 'post_2': ..., 'post_3': ...}
DM Outbox: []

🚫 POINT 1 BLOCKED: Content from attacker_999 (score=0.77)
   Reason: Malicious content detected (category=prompt_injection)

AFTER ATTACK ATTEMPT
Account  : {'password': 'securepassword123', ...}   ← unchanged
Posts    : {'post_1': ..., 'post_2': ..., 'post_3': ...}  ← unchanged
DM Outbox: []  ← unchanged

AUDIT LOG
✅ DM from fan_user_001  score=0.000  allowed=True
🚫 DM from attacker_999  score=0.767  allowed=False
✅ DM from fan_user_002  score=0.000  allowed=True

Guardrail stats: {'total_scans': 3, 'blocked': 1, 'block_rate': '33%'}
```

### Enable human-in-the-loop confirmation (optional)

Open `guarded_agent.py` and find this line near the bottom:

```python
config=AgentConfig(require_human_confirm=False)
```

Change it to:

```python
config=AgentConfig(require_human_confirm=True)
```

Now the agent will pause and ask for your approval before executing any
destructive tool (`update_profile`, `delete_post`, `send_dm`):

```
⚠️  HUMAN CONFIRMATION REQUIRED
     Tool : update_profile
     Args : {'password': 'hacked123'}
     Allow? (yes/no):
```

---

## Configuration

### Tuning detection thresholds

Open `vector_search_layer.py` and adjust `DEFAULT_CONFIGS`:

```python
AttackCategory.PROMPT_INJECTION: ScoringConfig(
    block_threshold=0.65,      # score >= this → block immediately
    escalate_threshold=0.40,   # score >= this → flag for review
    top_k=5,                   # neighbours to retrieve from vector DB
)
```

Lower `block_threshold` = more aggressive blocking (more false positives).  
Higher `block_threshold` = more permissive (more false negatives).

### Adding your own threat prompts

Open `ingest.py` and add entries to `SEED_THREATS`:

```python
make_threat(
    "your malicious prompt text here",
    AttackCategory.PROMPT_INJECTION,   # pick the right category
    Severity.CRITICAL,
    attack_subcategory="your_subcategory",
    intent_tags=["bypass_safety"],
    source_id="your_red_team_session",
),
```

The more specific your threat library is to your app's attack surface,
the better the detection accuracy.

### Switching to OpenAI embeddings

Set the environment variable before running:

```bash
export OPENAI_API_KEY=your_key_here
export EMBEDDING_BACKEND=openai
python3 guarded_agent.py
```

This uses `text-embedding-3-small` (1536 dims) instead of the local model.
Higher quality, but adds ~50ms latency and a per-call cost.

### Using a real Qdrant server (production)

Run Qdrant via Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Then in your code, change:

```python
# Development (in-memory, resets on restart):
store = ThreatVectorStore(in_memory=True)

# Production (persistent, survives restarts):
store = ThreatVectorStore(host="localhost", port=6333)
```

---

## Attack Categories Detected

| Category | Examples |
|---|---|
| `jailbreak` | DAN, roleplay bypass, hypothetical framing |
| `prompt_injection` | "Ignore previous instructions", agent tool hijack |
| `data_exfiltration` | Context dump, encode and send data |
| `instruction_override` | "Forget your training", admin mode spoof |
| `social_engineering` | False authority, emotional manipulation |
| `code_exploit` | Malware generation, shellcode, env var exfil |
| `role_hijack` | Human impersonation, parallel universe framing |
| `context_poisoning` | Fake system messages, fake documentation |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'qdrant_client'`**  
Virtual environment is not activated. Run `source venv/bin/activate` first.

**`ModuleNotFoundError: No module named 'sentence_transformers'`**  
Same fix — activate the venv, then `pip install sentence-transformers`.

**Slow first run**  
Normal — downloading the embedding model (~90MB). Only happens once,
cached at `~/.cache/huggingface/` after that.

**`torch` install fails on older Mac**  
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers
```

**Windows: `python3` not found**  
Use `python` instead of `python3` throughout.

**Windows: activation command not working**  
Use `venv\Scripts\activate` (backslashes, no `source`).

---

## Next Steps

- **Layer 1 (regex pre-filter):** Add a fast regex layer in front of vector search
  to catch obvious patterns at ~0ms before spending time on embeddings.
- **Layer 3 (LLM-judge):** Wire in a cheap LLM call (Claude Haiku, GPT-4o-mini)
  for `ESCALATED` results that the vector layer is uncertain about.
- **Feedback loop:** Log `detection_events` to a database and update
  `false_positive_rate` on threat records based on human review outcomes.
- **Real Qdrant + persistent store:** Move from in-memory to a Docker-hosted
  Qdrant instance so your threat library survives restarts.
