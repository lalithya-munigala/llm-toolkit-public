# llm-toolkit: three AI agents in twelve weeks
 
[![tests](https://github.com/lalithya-munigala/llm-toolkit-public/actions/workflows/tests.yml/badge.svg)](https://github.com/lalithya-munigala/llm-toolkit-public/actions/workflows/tests.yml)
 
One repository, twelve weeks of building AI agents: three working projects on top of one small library. Everything was run on Gemini's free tier, and each week's section lists what went wrong, not only what worked.
 
**Article:** [What I learned building three AI agents in twelve weeks](https://www.linkedin.com/pulse/what-i-learned-building-three-ai-agents-twelve-wwhat-munigala-wzdjf)
 
| Project | What it does | Key result | Weeks |
|---|---|---|---|
| **Athena** | Answers questions from my lecture notes with citations, refuses when the notes do not cover the question, and later became a LangGraph research agent with a human approval step | 24/30 (80%) on a 10-case eval over 3 runs; 9/9 correct refusals | 3, 5, 6, 7, 8 |
| **Scout** | Finds early-career job openings through public job-board APIs, uses a browser agent only when there is no API, and drafts cover letters with a Researcher, Writer and Editor. Dry run only: it never applies | 35 roles from Stripe's 778 jobs in 4.3 s with 0 model tokens; 21/23 cover-letter checks passed | 2, 4, 9, 10 |
| **Hermes** | Athena in Telegram (text and voice), deployed on Railway, with per-chat memory and a daily limit. Scout can ping the same chat | Answers from my phone with my laptop off | 11, 12 |
 
**Tech:** Python, Gemini API, ChromaDB, sentence-transformers, LangChain, LangGraph, MCP, Instructor + Pydantic, Browser Use, FastAPI, Telegram Bot API, Railway, pytest, mypy, GitHub Actions, uv
 
Nine automatic tests run on GitHub on every push. Claude and OpenAI code is written but has not been run (no API credits); Gemini is the only provider run end to end.
 
## Quick start
 
```bash
git clone https://github.com/lalithya-munigala/llm-toolkit-public.git
cd llm-toolkit-public
uv sync
cp .env.example .env    # then add your own keys
uv run pytest           # 5 pass, 4 skip (see below)
```
 
Keys used across the projects: `GOOGLE_API_KEY` (all), `TAVILY_API_KEY` (web search), `TELEGRAM_BOT_TOKEN` and `WEBHOOK_SECRET` (Hermes). `llm_toolkit` creates its OpenAI client when it is imported, so also set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` (the word `unused` is enough if you only use Gemini).
 
### What this public copy leaves out
 
- **My lecture PDFs and the Chroma notes database** (`athena/corpus/*.pdf`, `athena/chroma_db`). So the 4 tests in `tests/test_notes_db.py` are skipped, and Athena has no notes to search until you add your own. `athena/ingest.py` was overwritten in Week 5 and no longer builds the database (see Week 11); restoring it is on the next-steps list.
- **The cover-letter Skill folder** (`claude-skills/`), which Scout's Writer reads its instructions from (Week 9).
- **Run outputs with personal data:** saved letters, trajectories, checkpoints, logs and `hermes_data/`.
- **Secrets:** no keys are in the repo, and `.env` is in `.gitignore`.
 
## Build log, week by week
 
| Week | Topic |
|---|---|
| 1 | The llm-toolkit library |
| 2 | Scout: resume and job-description gap analysis |
| 3 | Athena: RAG over study notes |
| 4 | Tool calling (a hand-rolled loop) |
| 5 | LangChain rebuild and an eval set |
| 6 | Athena as an MCP server |
| 7 | A research agent: plan, act, observe, reflect |
| 8 | Athena as a LangGraph state machine |
| 9 | Scout crew: Researcher, Writer, Editor |
| 10 | Scout v3: public APIs first, a browser agent second |
| 11 | Hermes: Athena in Telegram, deployed |
| 12 | Capstone polish: tests, the Scout ping, profile |
 
## Week 1: the foundation library
 
A shared foundation library that talks to multiple LLM providers (Claude, Gemini, OpenAI) through one simple interface, with built-in cost tracking, streaming support, and multi-turn conversations.
 
### What it does
 
- **Unified interface**: One `ask(prompt, provider, model)` function working across Claude, Gemini, and OpenAI.
- **Streaming support**: Real-time token streaming via `ask_stream()` and `StreamResponse`.
- **Cost tracking**: Automatically tracks input/output token usage and calculates per-call cost in cents using a built-in price table (prices may be out of date, so treat costs as approximate).
- **Multi-turn & System Prompts**: Supports optional system instructions and structured message histories (`[{"role": "...", "content": "..."}]`).
- **Command-line tool**: CLI tool to query single providers or compare all providers side-by-side with optional `--stream`.
- **Foundation library**: Exported as an installable package (`llm_toolkit`) for downstream projects like **Athena** and **Scout**.
 
### Provider Status
 
- **Gemini**: fully working (free tier)
- **Claude**: code complete, blocked by billing (a Claude Pro subscription does not include API credits; the API balance is separate and is $0)
- **OpenAI**: code complete, not run (the API key expired and there are no credits)
 
All three providers use the same `ask()` interface, but only Gemini has been run (streaming and sync calls). The Claude and OpenAI code has not been run end to end.
 
### Setup
 
1. Clone this repo and install [uv](https://docs.astral.sh/uv/)
2. Run `uv sync` to install dependencies
3. Create a `.env` file with your API keys:
 
```env
ANTHROPIC_API_KEY=your-key-here
GOOGLE_API_KEY=your-key-here
OPENAI_API_KEY=your-key-here
```
 
### Usage
 
#### CLI
 
Ask one provider:
```bash
uv run cli.py "What is a token?" --provider gemini
```
 
Stream tokens in real-time:
```bash
uv run cli.py "Explain quantum computing" --provider gemini --stream
```
 
Ask all providers at once:
```bash
uv run cli.py "What is machine learning?" --all
```
 
#### Python code (foundation library)
 
```python
from llm_toolkit import ask, ask_stream, cost_cents
 
# 1. Synchronous call
response = ask("Explain tokens in 1 sentence.", provider="gemini")
print(response.text)
print(f"Tokens: in={response.input_tokens}, out={response.output_tokens}")
print(f"Cost: {cost_cents(response):.4f} cents")
 
# 2. Streaming call
stream = ask_stream("Tell me a quick joke.", provider="gemini")
for chunk in stream:
    print(chunk, end="", flush=True)
 
print(f"\nCost: {cost_cents(stream):.4f} cents")
 
# 3. System prompt & Multi-turn chat
conversation = [
    {"role": "user", "content": "Hello, my name is Alex."},
    {"role": "assistant", "content": "Nice to meet you, Alex! How can I help?"},
    {"role": "user", "content": "What is my name?"},
]
response = ask(conversation, provider="gemini", system="You are a helpful assistant.")
print(response.text)
```
 
### Example output
 
<img width="950" height="517" alt="demo" src="https://github.com/user-attachments/assets/b8d7d3cd-b006-40f5-a180-b75b3afbc1a3" />
 
### What I learned
 
Building this taught me how different LLM providers structure their APIs differently — Claude, Gemini, and OpenAI return usage/token data and stream chunks in different shapes, so I normalized them into unified `Response` and `StreamResponse` objects. I also learned that cost tracking has to happen per-call using actual token counts, not estimates.
 
### Next steps
 
- [x] Add OpenAI as a third provider
- [x] Add streaming support
- [x] Build modular foundation (`src/llm_toolkit`) for the Athena and Scout projects in later weeks
- [x] Add tool/function calling support (hand-rolled agent loop in Week 4)
 
## Week 2: Scout (Resume ↔ Job Description Gap Analysis)
 
Scout is a structured-output tool that takes a resume (PDF) and a job description (text),
and tells you exactly which required skills you have evidence for and which you're missing —
with a short explanation for each one.
 
### What it does
 
- Extracts a structured `Resume` object from a PDF (name, email, summary, skills, experience, education).
- Extracts a structured `JobDescription` object from raw JD text (title, required skills,
  preferred skills, years of experience, etc.)
- Runs a gap analysis: for every required skill in the JD, checks whether the resume
  has real evidence of it, and explains why
- All outputs are validated against Pydantic schemas using [Instructor](https://github.com/567-labs/instructor),
  so the LLM can't return malformed or incomplete JSON
 
### Setup
 
Scout lives inside this same repo, in the `scout/` folder — no separate install needed
beyond what Week 1 already set up. From the project root:
 
```bash
uv add pydantic instructor pymupdf
```
 
### Usage
 
```bash
uv run python -m scout.cli extract --resume path\to\resume.pdf --jd path\to\job_description.txt
```
 
This prints the extracted resume JSON, the extracted job description JSON, and the
skill-by-skill gap analysis.
 
### Example output
 
Tested against a clear good-fit JD (ML Research Intern — Python, PyTorch, LoRA/PEFT, Git)
and a clear bad-fit JD (Senior DevOps Engineer — Kubernetes, Terraform, AWS, 5+ years experience):
 
**Good-fit JD:** all 6 required skills found, each tied to a specific resume line
(e.g. *"LoRA/PEFT... demonstrated in research evaluating parameter-efficient fine-tuning
(PEFT) methods"*).
 
**Bad-fit JD:** all 7 requirements missing — including correctly reasoning that a
student graduating in 2027 can't meet a "5+ years experience" requirement, not just
matching on keywords.
 
A mixed-fit JD (Senior Backend Engineer) landed in between, with Python found, Docker/
Kubernetes/Go correctly flagged missing, and softer matches like SQL→PostgreSQL noted
with appropriate caveats rather than a flat yes/no.
 
### What I learned
 
- How to design a Pydantic schema where the `description` on each field doubles as
  part of the prompt sent to the model
- Why batching multiple questions into one structured call (instead of one API call
  per skill) matters — both for speed and for staying under free-tier rate limits
- How Instructor validates and retries LLM output against a schema automatically
- Hit and resolved a `429 RESOURCE_EXHAUSTED` error caused by looping one API call
  per required skill; fixed by batching the whole gap analysis into a single call
 
### Next steps
 
- Expand the test set beyond the current good/bad/mixed-fit examples
- Add a CLI flag to output results as a saved JSON/CSV file instead of just printing
- Possibly add a numeric match score alongside the per-skill found/missing breakdown
 
## Week 3: Athena (RAG over Study Notes)
 
Athena is a RAG (Retrieval-Augmented Generation) app that answers questions
using only your own study notes — with citations, and an honest refusal
when the answer isn't actually in your notes.
 
### What it does
 
- Ingests PDF study notes, splits them into ~400-word chunks with 50-word
  overlap, and embeds each chunk using `sentence-transformers`
- Stores embeddings in a persistent Chroma vector database, along with
  source filename and page number for citation
- Retrieves the 5 nearest chunks for any question using Chroma's default
  distance (squared L2, so lower means closer)
- Generates an answer using only the retrieved chunks, with inline
  citations like `[filename.pdf, page N]`
- Refuses to answer if the best match is too weak, instead of guessing
- Streamlit UI: question input, cited answer, sidebar showing the top
  retrieved chunks with their similarity/distance scores
 
### Setup
 
Athena lives inside this same repo, in the `athena/` folder. From the
project root:
 
```bash
uv add sentence-transformers chromadb streamlit
```
 
Drop your study PDFs into `athena/corpus/`, then run the ingestion script
once (this was the Week 3 instruction; see the note below):
 
```bash
uv run python athena/ingest.py
```
 
Note: `athena/ingest.py` was later overwritten by the Week 5 chain demo, so it no longer builds the database. My database (`athena/chroma_db`, 28 chunks) was built in Week 3 and is not included in this public copy. See the Week 11 limitations.
 
### Usage
 
```bash
uv run streamlit run athena/app.py
```
 
Opens a local web app where you can ask questions about your notes.
 
### Example output
 
Corpus: 4 PDF lecture notes (Theory of Computation), 28 total chunks.
 
**Question in the notes:** *"What is Turing-recognizable?"* → answered
correctly with citations to the exact source pages, and an honest note
that the excerpts don't include a full formal definition.
 
**Question not well-covered:** *"What is a DFA?"* → correctly refused
with *"I don't see this covered in your notes"* instead of guessing,
since the top retrieved chunk was a generic recap slide, not an actual
definition.
 
### What I learned
 
- Why the same embedding model has to be used for both documents and
  queries — mixing models silently breaks retrieval
- How chunk size and overlap affect retrieval quality, and why splitting
  by page alone isn't enough
- That Chroma's distance score (lower = more similar) behaves differently
  from raw cosine similarity (higher = more similar) — had to recalibrate
  my refusal threshold against real distance values instead of assuming
  a generic 0.5 cutoff
- Embeddings are sensitive to misspelled technical terms — a typo in a
  proper noun like "Turing" can push a good match below the refusal
  threshold, even though general phrasing differences are usually fine
- Why `@st.cache_resource` matters — Streamlit reruns the whole script on
  every interaction, so without caching, the embedding model reloads on
  every single question
 
### Next steps
 
- Add a hybrid retrieval mode (keyword + semantic) for queries with
  misspelled or unusual terms
- Support more file types beyond PDF (e.g. plain text, Markdown notes)
- Tune the refusal threshold with more real queries to find the right
  cutoff
 
## Week 4: Tool Calling (hand-rolled loop)
 
Athena and Scout can now call tools. The loop that drives them is written by hand
in `src/llm_toolkit/tool_loop.py`, with no framework.
 
### What it does
 
- `agent_loop()` parses the model's tool calls, runs the tools, feeds the results back,
  and repeats until the model stops asking. Hard step cap: 8 (6 inside Athena)
- One loop, three provider adapters (Gemini, Claude, OpenAI). Each adapter only
  translates tool formats; the loop never knows which provider it is talking to
- Tool errors go back to the model as `{"error": ...}` instead of crashing,
  so it can retry or say what failed
- Tools: `calculator` (safe arithmetic parser, no `eval`), `web_search` (Tavily),
  `fetch_url` (httpx + trafilatura)
- Athena: when the best match in the notes is too weak, it searches the web instead of
  only refusing. A blue banner and a Sources list mark web answers, and a sidebar
  checkbox turns the fallback off
- Scout: `--jd-url` fetches a job posting instead of reading a text file
 
### Setup
 
```bash
uv add httpx trafilatura
```
 
Add a free Tavily key to `.env` as `TAVILY_API_KEY=...`
 
### Usage
 
```bash
uv run streamlit run athena/app.py
uv run python -m scout.cli extract --resume resume.pdf --jd-url https://...
uv run python -m llm_toolkit.tool_loop          # calculator demo; add `claude` or `openai` to pick a provider
```
 
### Example traces
 
**Loop, calculator (Gemini):**
```
[step 1] calculator({'expression': '1234 * 5678'}) -> {'result': '7006652'}
[step 2] calculator({'expression': '7006652 + 99'}) -> {'result': '7006751'}
[step 3] no tool call -> final answer
Steps: 3 | stopped by: natural | cost: 0.0029 cents
```
 
**Athena, question not in the notes** ("what is tokenization"), summarised from a real run, not literal output: 
```
Best match in notes: distance 1.5598 (threshold 0.5) -> too weak, fall back to the web
step 1: web_search (query about tokenization) -> 5 results
step 2: no tool call -> final answer, ending with a Sources list of 5 URLs
```
 
**Scout, real posting** (Klaviyo ML Engineer Internship, Greenhouse), summarised from a real run:
```
Fetched 7538 characters
Job: Machine Learning Engineer Internship-Summer 2027 (Klaviyo), 9 required skills
Gap analysis: 7 FOUND, 2 MISSING (large-scale data processing, communication skills)
```
 
**Scout, page that needs JavaScript** (Microsoft Careers) fails cleanly:
```
Could not fetch the page: No readable job text found. The page probably loads its content with JavaScript.
```
 
### Provider status for the tool loop
 
- Gemini: tested end to end
- Claude and OpenAI: adapters written from each provider's documented tool-call
  format, but not run (no billing credits). A first real run may need a small fix
 
### What I learned
 
- The loop is small, and frameworks wrap it. The providers differ only in where tool calls
  appear (Gemini `function_calls`, Claude `tool_use` blocks, OpenAI `tool_calls` with
  arguments as a JSON string) and in how results go back
- A step budget and errors-as-results stop a buggy loop from burning quota or crashing
- Parallel tool calls vary run to run: the same calculator prompt took 2 steps once
  (both calls in one turn) and 3 steps another time
- When a tool fails, the model can answer from memory and sound sure. My first web run,
  with a missing API key, still gave a confident number. The fix is a system prompt rule:
  say when a tool failed, and never present memory as search results
- `fetch_url` first returned a block of JSON settings from a JavaScript-rendered page
  as if it were text. It now rejects short or JSON-like text and fails loudly
 
### Limitations
 
- `fetch_url` only works on server-rendered pages (Microsoft Careers fails, Greenhouse works)
- Gap analysis matches generously (a rule-based quiz scorer counted as "recommendation
  systems") and treats soft skills like communication as required skills a resume can't prove
- Web answers list sources at the end but don't tie each claim to a source number
- Scout v1 checks skills only, so it doesn't flag a graduation-date mismatch
- Not done yet: the plan's self-check of rewriting the loop from memory in under 60 lines
 
### Next steps
 
- Run the Claude and OpenAI adapters once credits are available
- Tie each claim in a web answer to its source
- Tell the extractor to skip soft skills in `required_skills`
- Browser agent for JavaScript-rendered pages (done in Week 10, tested on one board).
 
## Week 5: LangChain rebuild + eval set
 
Athena rebuilt as an LCEL chain (`athena/lc_athena.py`): rewrite follow-up question, retrieve, route
(answer from notes / web agent / refuse), with the last 6 turns of chat memory. The web branch uses
LangChain's `create_agent` with my own `web_search` and `calculate` tools.
 
### Eval set and results
 
`evals/athena_v1.jsonl` had 10 cases when this was measured (notes, refuse, web, calculator). Week 7 added 3 multi-hop cases, so it now has 13. `evals/run.py` scores either version:
`uv run python evals/run.py --version handrolled|langchain --runs 3`. Saved results: `evals/results_*.json`.
 
| 3 runs x 10 cases | Week 4 hand-rolled | Week 5 LangChain |
|---|---|---|
| Overall | 23/30 (77%) | 24/30 (80%) |
| Notes | 6/12 | 6/12 |
| Refuse | 9/9 | 9/9 |
| Web | 5/6 | 6/6 |
| Calculator | 3/3 | 3/3 |
| Tool calls, web + calculator cases (total) | 20 | 22 |
 
The gap is 3 points, inside the plan's 5% target, and comes from one case: in run 3 the hand-rolled loop
hit its step cap on "latest stable Python" after two Tavily 400 errors and returned no answer.
One case is too few to say either version is better.
 
### What LangChain abstracted that I now miss controlling
 
The loop and its limits. My loop caps model steps (6); LangChain's middleware caps tool calls (6).
I wrapped my tools to return errors as text because I couldn't confirm the framework's default.
LangChain made 4 calls on the Python question every run, mine made 2 to 6, but I can't see why,
and my eval doesn't record which tool was called. The memory classes from the plan are deprecated
in the installed version (1.6.4); they still work, and Week 8 moves to LangGraph persistence.
 
### Findings and limitations
 
- Two notes questions (`n3`, `n4`) were refused in all 6 runs of both versions. Retrieval is shared code,
  so this says nothing about the frameworks. An earlier question about the recap slide scored distance
  0.60 and 0.69 (cutoff 0.5): that chunk covers several topics, so page-sized chunks are too coarse and
  per-bullet chunks would likely fix it. The corpus has only two single-fact slides.
- Notes and refuse results are identical between runs; only web and calculator cases vary.
- The model uses fixed sampling, so answers differ from run to run.
- When the step cap is hit the answer is a flat "Stopped" message. Better: ask the model to answer
  with what it has found so far.
- Not done: LangSmith experiment upload and LLM-as-judge scoring. I also never confirmed that a trace reached the LangSmith dashboard, and did not look at the wire-level prompt with set_debug(True).
 
### Next steps
 
- Re-run this eval in Weeks 7 and 8 and compare against this baseline
- Smaller chunks, then re-run
- LangSmith experiment + LLM judge
 
## Week 6: Athena as an MCP server
 
Athena's note search is exposed as an MCP server (`athena_mcp/athena_server.py`) so Claude Desktop can
use it as a tool. It reuses `athena/retrieve.py` and the Week 3 Chroma database, read-only.
 
### What it exposes
 
- Tool `athena_search_notes(query, k=5)`: closest note chunks with file, page, distance and a
  `weak_match` flag (distance above 0.5, the same cutoff Athena uses)
- Tool `athena_get_full_doc(source)`: full text of one lecture PDF, page by page, capped at 20,000
  characters. It strips any folder from the name, so it can only read files inside `athena/corpus`
- Resource `athena://corpus-index`: JSON list of the note files with size and last-modified time
  (tested from the terminal; I did not check whether Claude Desktop shows it)
- Transport: stdio. Logs go to `athena_mcp/athena-mcp.log`, because stdout is the protocol channel
 
### Setup
 
```bash
uv add "mcp[cli]<2"
```
 
Pinned to MCP SDK 1.x: version 2 renamed `FastMCP` to `MCPServer`.
 
Add to the top level of Claude Desktop's config (forward slashes work on Windows):
 
```json
"mcpServers": {
  "athena": {
    "command": "C:/path/to/llm-toolkit-public/.venv/Scripts/python.exe",
    "args": ["C:/path/to/llm-toolkit-public/athena_mcp/athena_server.py"]
  }
}
```
 
Config file: `%APPDATA%\Claude\claude_desktop_config.json`. On my Microsoft Store install it is under
`%LOCALAPPDATA%\Packages\AnthropicPBC.Claude_...\LocalCache\Roaming\Claude\`. Settings, Developer,
Edit config opens the right file. The config is read only at launch, so end every Claude process in
Task Manager and reopen it after each edit or server code change.
 
### Results
 
- "What did my lecture notes say about Turing-decidable languages?": Claude called
  `athena_search_notes` instead of web search, cited Lec 27 and 28 page 15, reported the `weak_match`
  flags, and said the "Examples of decidable languages" slide only has a title
- Asked for the full text of Lec26: Claude called `athena_get_full_doc` and read it page by page
 
![Claude Desktop reading a lecture PDF through athena_get_full_doc](docs/week6-mcp-full-doc.png)
 
- Asked for `Lec99.pdf` (does not exist): the tool raised an error, and Claude said the file was
  not found and listed the four real files. No hang. This tested a raised error, not malformed JSON
 
![The tool fails on a missing file and Claude recovers](docs/week6-mcp-error.png)
 
### What I learned
 
- The first version hung for about 4 minutes on the first question. Cold start is about 28 s
  (PyTorch plus the model). I now warm up in a background thread and run Hugging Face in offline
  mode. I can't say for sure which change mattered, because an unanswered permission prompt may
  also have contributed
- A running server keeps the code it started with, so edits need a full restart
- The tool description is the routing prompt: naming "personal study notes, Theory of Computation
  lecture slides" made Claude pick it over web search
- Anything printed to stdout corrupts the protocol, so I log to a file
- A Microsoft Store install of Claude Desktop keeps its config in a different folder
 
### Limitations
 
- Image-only slides are invisible. In Lec26, pages 5 and 7 to 14 have no extractable text, and the
  "Examples of decidable languages" slide has only its title. Ingest reads text only, which likely
  explains some weak matches
- Page-sized chunks from Week 5 still apply
- Works with Claude Desktop only (local stdio), and only reads, never writes
 
### Next steps
 
- OCR or a vision model for image-only slides, then re-run the Week 5 eval
- Move to a separate `athena-mcp-server` repo if required (currently `athena_mcp/`)
- Migrate to MCP SDK 2.x
 
## Week 7: Research agent (plan, act, observe, reflect)
 
`athena/research_agent.py`: a hand-rolled agent with a hard cap of 8 iterations. Structured outputs
(Instructor + Pydantic) for every decision.
 
### What it does
 
- `plan()` writes 1 to 4 steps. `act()` picks `search_notes`, `web_search` or `done`, plus a search query
- `observe()` runs the tool, then updates a running summary of notes. Each line carries a source tag,
  `[NOTES: file p.N]` or `[WEB: url]`. Only the last 2 raw results are kept
- `reflect()` answers continue, replan or done. `research_agent()` is the driver. It writes a short cited
  brief, and logs every step to `trajectories/*.jsonl`
- Rules in code, not in the prompt: `done` is refused when the notes are empty, an exact repeated query is
  refused, and with `--no-web` a weak notes match returns the Week 3 refusal even if the model wants to answer
- Changes from the plan: `ActionDecision` has `query: str` instead of `args: dict`, and `Trajectory`
  has an `actions` list so the agent knows what it already searched
 
### Usage
 
```bash
uv run python athena/research_agent.py "Compare the ReAct paper's main claim with the Reflexion paper's."
uv run python athena/research_agent.py --no-reflect "..."
uv run python athena/research_agent.py --no-web "What is a DFA?"
uv run python evals/run.py --version research --runs 3
uv run python evals/run.py --version research --category multi --runs 3
```
 
### Results
 
| 10 original cases | Week 4 hand-rolled | Week 5 LangChain | Week 7 research agent |
|---|---|---|---|
| Overall | 23/30 (77%), 3 runs | 24/30 (80%), 3 runs | 14/20 (70%), 2 runs |
 
The research agent scored 6/10 on its first run and 8/10 on its second, on the same cases. So one run
cannot separate the versions. `results_research.json` holds only the second run, and the 6/10 figure
comes from the terminal output. The agent has no calculator, so the maths question depends on web search.
On these 10 cases it averaged 1.3 iterations (max 2) in both runs, so they barely use the loop.
 
| 3 multi-hop cases x 3 runs | Reflect on | Reflect off |
|---|---|---|
| Passed | 8/9 | 9/9 |
| Average iterations | 2.0 | 3.1 |
 
The ReAct vs Reflexion question finished in 2 iterations in all 3 runs, with two searches and a brief
covering both papers.
 
### Hand trace vs actual run
 
My prediction for the ReAct vs Reflexion question: search ReAct, search Reflexion, done (2 iterations).
The three eval runs matched it. A separate earlier run, saved in `docs/sample_trajectory.jsonl`, did not:
reflect judged the first results to be about the React JavaScript library and replanned, but the next
search was the first query with its words reordered, so it took 3 iterations. My duplicate guard only
catches exact repeats.
 
### Self-check: not met
 
The plan expects a lower score with reflect off. I got a higher one (9/9 vs 8/9). The single failure was
the brief dropping its `[WEB: url]` tags, not the loop. I counted reflect events in the logs: each of the 9 reflect-on runs had exactly 2 and none replanned
(continue after the first search, done after the second), while the 9 reflect-off runs had none. So these
three multi-hop questions never exercised the replan path, and this eval cannot show whether reflect matters.
 
### Limitations
 
- Run-to-run variance is about 2 cases out of 10
- The brief sometimes uses `[1]` style citations without URLs, and it once called web results "notes"
- The duplicate-search guard only catches exact repeats, not reworded ones
- Search sources are not ranked: a blog and a paper count the same
- Free tier limit is 15 requests per minute for this model. A wait-and-retry handles it
 
### Next steps
 
- Tell `plan()` which searches were already done, and compare queries loosely so a reworded repeat is caught
- Add harder cases where the first plan is likely to fail, then re-run reflect on and off
- Check in code that the brief keeps its source tags
- Add a calculator tool
- Re-run the full eval for 3 runs and compare with Weeks 4 and 5
 
## Week 8: Athena as a LangGraph state machine
 
`athena/graph_agent.py` and `athena/graph_state.py`: the Week 7 agent rebuilt as a graph. The nodes call the
Week 7 functions (`plan`, `act`, `observe`, `reflect`); the Python `for` loop is replaced by edges.
 
```mermaid
flowchart LR
    Q["Your question"] --> L["Plan, act, observe, reflect loop<br/>LangGraph, checkpoints in SQLite"]
    L <--> N["Course notes<br/>Chroma, cited as NOTES"]
    L <--> W["Web search<br/>Tavily, cited as WEB"]
    L --> B["Cited brief<br/>you approve it before it is final"]
```
 
![Athena graph](docs/graph.png)
 
Mermaid source: `docs/graph.mmd`. Solid arrows always happen; dotted arrows are choices made by two routing
functions (`after_act`, `after_reflect`).
 
### What it does
 
- State: `AthenaState` (TypedDict) holds plain data only (the plan as a dict, notes, actions, iteration),
  so the checkpointer can save it. `events` is the only list with a reducer (`operator.add`): nodes add to
  it, every other key is replaced
- Nodes: plan, act, observe, reflect, draft, finalize. Conditional edges: after `act` (observe, or draft
  when the action is `done`) and after `reflect` (act, plan, or draft; draft also when 8 iterations are used)
- Persistence: `SqliteSaver` writes a checkpoint after every node to `checkpoints.sqlite`, keyed by `--thread`
- Human approval: compiled with `interrupt_before=["finalize_node"]`. The `draft` node writes the cited
  brief, the graph stops, and the CLI shows it. Enter approves, `e` replaces the draft text
  (`update_state`), `q` stops, and `--resume --thread NAME` continues later
- Same rule as Weeks 3 and 7: web off plus a weak notes match returns the refusal, enforced in code
- Changes from the plan: plain dicts and an `events` reducer instead of `messages` with `add_messages`;
  an extra `draft` node so there is a draft to approve; approve or edit only, no "send back for more
  research"; a `--draw` flag instead of a Makefile (no `make` on Windows)
 
### Usage
 
```bash
uv run python athena/graph_agent.py --thread demo "Compare the ReAct paper's main claim with the Reflexion paper's."
uv run python athena/graph_agent.py --thread demo --resume
uv run python athena/graph_agent.py --no-web --auto "What is a DFA?"
uv run python athena/graph_agent.py --draw
uv run python evals/run.py --version graph --runs 3
```
 
### Results
 
| 10 original cases | Week 5 LangChain | Week 7 research agent | Week 8 LangGraph |
|---|---|---|---|
| Runs | 3 | 2 | 3 |
| Overall | 24/30 (80%) | 14/20 (70%) | 24/30 (80%) |
| Notes | 6/12 | 3/8 | 6/12 |
| Refuse | 9/9 | 6/6 | 9/9 |
| Web | 6/6 | 4/4 | 6/6 |
| Maths | 3/3 | 1/2 | 3/3 |
 
| 3 multi-hop cases x 3 runs | Week 7 reflect on | Week 7 reflect off | Week 8 graph |
|---|---|---|---|
| Passed | 8/9 | 9/9 | 7/9 |
| Average iterations | 2.0 | 3.1 | 2.4 (my count from the printed lines) |
 
Over all 39 graph runs (13 cases x 3): 31/39 (79%), average 1.7 iterations, maximum 3. The graph scored 7, 8
and 9 out of 10 on the original cases per run, and Week 7 scored 6 and 8. That spread is larger than any gap
between the versions, so I read this as "no sign of a state-passing bug", not as "the graph is better".
 
### Kill and resume
 
I stopped a run at the approval prompt and resumed it with `--resume --thread t3`: the draft came back from
SQLite and the plan and searches did not run again. A state check of that thread showed all nine events in
order, so the `events` reducer added to the list and did not replace it.
 
I also killed a run with Ctrl+C in the middle of the observe node (during a model call). `--resume --thread t5`
printed `next: ('observe_node',)`, did not plan or choose the action again, re-ran observe from its start
(so its search was repeated), and finished with a draft and an approved final answer.
 
### Findings
 
- All 9 refuse-category answers came from the code rule. Reflect kept saying it could answer from general
  knowledge (DFA, photosynthesis, capital of Australia)
- Reflect replanned in 6 of 39 runs (7 replans, counted from the terminal output). In 9 multi-hop runs in
  Week 7 it never did. Three replans looked useful (conflicting Python versions, the React JavaScript library
  returned for the ReAct paper, a weak first query on n2). Four were wasted, on refuse questions, because
  `plan()` and `reflect()` do not know the web is off
- Both m3 failures followed the same path: reflect said "continue" after the second search, then `act` chose
  `done` at step 3, and the brief had no URL. In the passing run, `act` proposed a different third query.
  Whether the duplicate-search guard or the model chose `done` is not confirmed
- The agent writes its own short queries, which sometimes match worse than the full question (n2 failed on
  "Turing-decidable" and passed on "Turing-decidable language"). n4 failed 3 of 3 even though reflect judged
  the notes sufficient, so by the code path the match was above the 0.5 cutoff
- One brief cited `[NOTES: file p.1]` for web facts about ReAct, which are not in my course notes: the brief
  invented source tags. A code check that every tag was seen in the research notes would catch this
- Tavily sometimes returns a `t.co` redirect link instead of the real page URL
 
### Limitations
 
- One approval prompt per run, and no "send back for more research"
- `plan()` and `reflect()` are not told when the web is off
- The duplicate guard ends a run instead of asking for a different query
- Run-to-run noise of about 2 cases out of 10 means a single run cannot rank the versions
- No streaming of graph events to the Streamlit app, and the approval gate is not recorded on video
 
### Next steps
 
- Tell `plan()` and `reflect()` when the web is off
- Check in code that every source tag in the brief appeared in the notes
- When `act` repeats a query, ask for a different one, and compare queries loosely
- Re-run the full 13-case set with reflect on and off, now that replans happen
- Per-bullet chunks, then re-run the eval
 
## Week 9: Scout crew (Researcher, Writer, Editor, supervisor)
 
Scout writes a cover letter with four roles instead of one prompt. Each role has its own job and tool scope.
 
![Scout crew graph](docs/crew_graph.png)
 
### How it works
 
- **Researcher** (`scout/researcher.py`): web search only, at most 3 searches. Returns a `CompanyBrief`. Code removes source URLs that were not in the search results, facts shorter than 6 words, and facts that state a year older than last year
- **Writer** (`scout/writer.py`): no tools. Its instructions are read from `claude-skills/cover-letter/SKILL.md` (plus `tone.md` and `examples.md`), not kept in the Python file (that folder is not included in this public copy). The education sentence is built in code from the resume
- **Editor** (`scout/editor.py`): no tools. Rules in code: filler words, "recently", a future date described as done, claims of meeting the requirements, decimal years, length, a month and year that is not in the resume or the brief (a date in a sentence naming the company must come from the brief), 12 words in a row copied from the resume, 10 copied from the brief, and a missing "expected to graduate". Plus one model call that checks claims against the resume and the brief
- **Supervisor** (`scout/crew_graph.py`): plain code, no model call. Routes researcher, writer, editor. Sends the draft back at most 2 times, stops at 50,000 tokens or 12 hops, and reports NOT APPROVED with the open fixes if the cap is reached
- The roles pass structured objects (`CompanyBrief`, `Revision`, `EditorVerdict`). A validator rejects an Editor verdict that says "approved" with fixes, or "not approved" with none
 
### Usage
 
```bash
uv run python -m scout.crew --resume resume.pdf --jd-url "https://..."
uv run python -m scout.crew --resume resume.pdf --jd job.txt --company "Acme"
uv run python -m scout.crew --draw
uv run python -m scout.crew_eval
```
 
Each run saves the letter to `crew_outputs/` and appends a line (tokens, calls, rounds) to `crew_outputs/runs.jsonl`. The sample letter is not in the repo because it contains my personal details.
 
### Changes from the plan
 
- The supervisor is code, not a model call, and the workers are plain graph nodes, not subgraphs
- With Gemini the Writer reads `SKILL.md` as its system prompt. I also uploaded the same Skill folder to Claude Desktop (Pro plan, Customize, Skills, Upload skill, as a zip) and tested it standalone there
- Added `EditorVerdict` with a validator, and rules in code, because the model's checks varied between runs
- The eval has 4 cases, not 5, and its checks are in code
 
### Eval (results kept locally, not in the repo)
 
| Case | Checks | Approved | Rounds | Calls | Tokens |
|---|---|---|---|---|---|
| Accenture AI/ML Engineer (real) | 3/5 | No | 2 | 8 | 15,229 |
| ML Research Intern (good fit, made-up company) | 6/6 | Yes | 1 | 6 | 10,557 |
| Senior Backend Engineer (mixed fit, made-up company) | 6/6 | No | 2 | 8 | 14,052 |
| Senior DevOps Engineer (bad fit, made-up company) | 6/6 | No | 2 | 8 | 14,265 |
 
21 of 23 checks passed. The checks, all in code: education sentence present, code rules clean, dates only from the sources, own words, no required skill named that the resume lacks, and (when the Researcher found nothing) no company announcement claims.
 
### Token cost
 
One letter used 6 to 8 model calls and 10,557 to 15,229 tokens (not counting the 2 calls that read the resume and the job). The earlier pipeline without an Editor used 3 calls and about 4,976 tokens, so the crew cost about 2.1 to 3.1 times as much. The same case took 14,222 tokens and 2 rounds in one run and 10,557 and 1 round in another.
 
### The Skill standalone in Claude Desktop
 
I uploaded `cover-letter.zip` and started a new chat. I pasted today's date, the education sentence, an empty company brief, a short job summary I wrote for the Accenture role, and my resume text. The chat loaded the skill and wrote a 186-word letter. It used the education sentence once, made no company claim (it named the job's main skill instead), contained no dates, and did not claim the 3 years of experience. It led with my RTL power prediction project, which the crew's letters never mention. This is not a controlled comparison: the model (Claude vs Gemini flash-lite), the resume text (full text vs extracted fields) and the job text (a short summary vs the full posting) all differ from the crew's runs. I did not run the Editor on this letter.
 
### What specialization bought us
 
- **A checker that did not write the letter.** With an Editor that approved everything, the Writer wrote "completed in May 2027" for a degree that is not earned yet. The real Editor now flags that in code. In a deliberately false letter it caught every planted claim: the invented employer, the invented project and tools, the unsupported company fact, and the filler words
- **Tool scope.** Only the Researcher can search, so the Writer can only use what is in the brief. With made-up companies the Researcher found nothing, and no letter made company claims
- **A place for rules in code.** The Editor's rules and the supervisor do not depend on the model behaving, so a failure shows up as NOT APPROVED with the open fixes, not as a quietly wrong letter
 
What it cost: 2.1 to 3.1 times the tokens of the pipeline without an Editor. The model-judged checks still varied between runs and missed small invented details, so reading the letter yourself is still required before sending it.
 
### Findings
 
- Rules in code were reliable. The Editor's model-judged rules found real problems and also raised false alarms, and varied from run to run
- With a real company the Writer invents or borrows a month and year for a company fact when the brief has none. It once attached my resume start date (Aug. 2024) to a company launch. In the eval it kept or swapped an invented date across both revision rounds, and the run ended NOT APPROVED
- Forcing "own words" caused drift: one rewrite added "training speed", which the resume does not say
- With made-up companies the Researcher found nothing, and no letter made company claims. In the bad-fit case the letter claimed none of the DevOps skills
- The eval's "no skills the resume lacks" check only looks at the whole resume, so a skill listed under the wrong experience still passes. In one run Git was attributed to the research role instead of the internship
- The Researcher often returns facts about the company but few about the team, so letters end up generic
- Scout's Resume schema (Week 2) has the fields name, email, summary, skills, experience and education, with no projects field. Project descriptions never reach the Writer or the Editor, and only the Skills line mentions RTL. The standalone letter was built on a project the crew never saw. That is likely where specifics were lost
 
### Limitations
 
- Done when only partly met: the crew was tested on one real posting in Week 9 (Accenture). Week 10 later ran it on two more real postings (Stripe and Databricks), but I have not yet read the Databricks letter carefully. The IBM posting needs JavaScript and was not read
- Date mistakes are flagged but not repaired in code: the Writer must fix them itself
- Claim checking beyond dates, copying and banned phrases depends on one model call, so a human read is required before sending any letter
- The Gemini free tier returns 503 errors at busy times; every call retries with a wait
 
### Next steps
 
- Add a projects field to the Resume schema, the extractor and the Writer's resume text, then re-run the crew
- Repair or strip flagged dates in code instead of asking the Writer to fix them
- Check each skill claim against the specific resume entry
- Research the team and role, not the company, and add the IBM and other real postings
 
## Week 10: Scout v3 (public APIs first, a browser agent second)
 
Scout finds early-career roles for a list of companies. For each company it tries the cheapest path first: the
public job-board API of Greenhouse, Lever or Ashby, and only for a company with no API a browser agent
(Browser Use). The postings are ranked against my resume, and the top ones go through the Week 9 crew for draft
letters. **Dry run only: nothing is submitted, and the code has no step that applies to anything.**
 
```mermaid
flowchart LR
    A["Company list"] --> B["Public job-board API<br/>Greenhouse, Lever, Ashby"]
    A -.->|no API| C["Browser agent<br/>Browser Use + trust check"]
    B --> D["Filter, rank against my resume,<br/>draft letters (Week 9 crew)"]
    C --> D
    C -->|trusted result only| E["Telegram ping to my Hermes chat"]
```
 
### How it works
 
- `scout/ats.py`: adapters for `boards-api.greenhouse.io/v1/boards/{token}/jobs`,
  `api.lever.co/v0/postings/{slug}?mode=json` (EU host as a fallback) and
  `api.ashbyhq.com/posting-api/job-board/{name}`. The router asks all three and keeps the board with the most
  jobs. A company with no answer needs the browser path
- `scout/postings.py`: the `JobPosting` schema, dedupe by (company, title, url), and a title filter for
  intern, new grad, graduate, university, campus, co-op, apprentice, entry level, early career, fellow and research resident roles
- `browser_agent/listings.py`: the browser worker (Browser Use 1.0.6, Gemini `gemini-3.5-flash-lite`, local
  Chromium, one allowed website, no sign-in, no forms). Budget 25 steps and 7 minutes, up to 3 attempts with
  20, 40 and 80 second waits. A run only counts as trusted if the agent says it finished and its notes mention
  no failure; otherwise the result is reported as UNKNOWN, not zero
- `scout/pipeline.py`: API first, browser worker when there is no API and a careers URL is given, then a keyword
  score against my resume skills, CHECK tags for roles that seem to ask for a PhD or Master's, and optional
  `--letters N` that runs the Week 9 crew on the top postings without a tag and saves each letter as a draft
 
### Usage
 
```bash
uv run python -m scout.ats stripe anthropic databricks --show 5
uv run python -m scout.pipeline stripe anthropic databricks --top 12 --letters 2
uv run --no-project --with browser-use python browser_agent/listings.py --company anthropic --url https://job-boards.greenhouse.io/anthropic --headless
```
 
### Results: API versus browser
 
One real run of the pipeline: Stripe 35 early-career postings of 778 jobs (4.3 s), Anthropic 5 of 633 (4.0 s),
Databricks 19 of 897 (18.2 s), all with 0 model tokens. Vercel had 0 of 86 in an earlier run, a true empty result.
 
The same board (Anthropic, 5 matching roles according to the API) five times through the browser agent:
 
| Run | Found (right answer: 5) | Tokens (in + out) | Seconds |
|---|---|---|---|
| Greenhouse API | 5 | 0 | 0.7 (about 4 after the router began asking all three systems) |
| Browser, first prompt | 0 | 50,908 | 73 |
| Browser, sharper prompt | 5 | 323,620 | 124 |
| Browser, same prompt again | 0, status "completed" | 130,843 | 74 |
| Browser, with the trust check, attempt 1 | 5, but flagged "did not finish" | 351,502 | 322 |
| Browser, with the trust check, attempt 2 | 5, trusted | 471,660 | 136 |
 
The browser was right in 3 of 5 runs. Over the five runs it used 1,328,533 tokens for 15 correct listings, about
88,600 tokens per listing (64,700 for the cheapest correct run). In the last run, the first attempt found all 5
listings but was rejected by the trust check, so the retry doubled the cost: 823,162 tokens for one accepted
answer of 5, about 164,600 per listing. The API cost 0 tokens. The library's own dollar estimate was between
$0.015 and $0.06 for the three runs where I saw it, and on the free Gemini tier I pay nothing, so I report tokens.
 
### Letters from the pipeline
 
Two letters were drafted from the ranked list. The Stripe one was approved after 1 revision round (6 model calls,
11,798 tokens). The Databricks one ended NOT APPROVED after 2 rounds (8 calls, 15,468 tokens), with one open fix
for copying a run of words from my resume. The Editor's date rule caught an invented "March 2026" in the first
Databricks draft. These are drafts. I only use a letter after reading it against my resume and reading the posting's eligibility. I have reviewed the Stripe letter (see Findings); the Databricks letter has not been reviewed yet.
 
### Changes from the plan
 
- Browser Use 1.x replaced the engine: the agent writes Python and raw browser-protocol calls, and the
  per-step callbacks and `history.urls()` / `screenshots()` are gone. So the plan's per-step screenshots saved
  with Pillow and the "same URL three times" loop detector could not be built. The substitutes are the agent's
  `workspace` folder, a 25 step budget, a timeout, retries, and the trust check
- Only `browser-use` 0.5.5 installed in the main project, because newer versions pin `openai`, `python-dotenv`,
  `mcp` and `pymupdf` versions that clash with my project. It failed inside its own code (an AssertionError with
  an empty message, reported as a 502), which I suspect was a mismatch with `google-genai` 2.23.0 but did not
  confirm. So the browser worker runs in its own environment with `uv run --no-project --with browser-use`
  (1.0.6). A first hello test there took 4 steps and 16.4 s and used 14,009 tokens in and 522 out
- The plan's Greenhouse example URL (`boards.greenhouse.io/<slug>.json`) is not the real API; the documented one
  is `boards-api.greenhouse.io/v1/boards/{token}/jobs`
- Anthropic Computer Use was not tried (no API credits)
- Ranking is a keyword score, not the Week 2 gap analysis
 
### Findings
 
- A browser agent can fail silently: one run returned `status: completed` with an empty list while its own notes
  said the browser session was lost. `completed` only means the loop stopped. The trust check catches that case,
  but it also raised one false alarm on a correct run, and it never fired on the earlier failure because that run
  came before it existed
- The prompt mattered: the first prompt found 0 of 5 and the sharper one (search each keyword one at a time)
  found 5. Notes the agent wrote about its own work were not reliable (it claimed about 187 listings seen
  on a board with 633)
- A first-answer-wins router stopped at a Greenhouse board with 1 job for Ramp, so it now asks all three systems
  and keeps the biggest board (I have not re-tested Ramp specifically)
- A title keyword filter misses programs named differently ("Fellows", "Research Resident"), and a 0 means "none
  matched", not "none exist"
- A keyword score is not a fit score: before the eligibility tag, six of the top seven ranked roles were Master's
  or PhD internships. After it, Stripe's six Master's and PhD roles moved to positions 30 to 35 of 35. A finance
  role in Singapore still ranked first on shared skill names like Python and SQL
- The Editor approved the first Stripe letter, but on review it named the role differently from the posting's title and forced a link between a real Stripe system (Ledger) and my project. The role itself (a finance operations analyst internship in Singapore) was a poor fit that the keyword ranking placed first
 
### Scout → Hermes ping (Week 12)
 
`browser_agent/telegram_ping.py` sends one Telegram message per listing (title, location, URL) to my Hermes chat with the Bot API `sendMessage`. Run `listings.py` with `--notify`. It sends only when the run passed the trust check. It remembers sent URLs in `hermes_data/scout_seen.json` (not in git), so each listing is sent once, at most 5 per run.
 
```bash
uv run --no-project --with browser-use --with httpx python browser_agent/listings.py --company anthropic --url https://job-boards.greenhouse.io/anthropic --headless --notify
uv run python browser_agent/replay.py
```
 
- A test with a made-up listing arrived on my phone
- Three live Anthropic runs on 2026-12-01 (five attempts, about 1.32 million input tokens) did not produce a trusted result, so nothing was sent. The first run ended with the agent saying it had not finished, the second ended with an error status (I did not read its error text), and the third was stopped by Gemini's free-tier limit of 250,000 input tokens per minute. Browser Use's own judge note blamed the large page data sent in each step. I did not measure that separately
- `browser_agent/replay.py` sends the newest trusted saved run (5 Anthropic listings) through the same code, with "[replay of saved run]" at the start of each message. All 5 messages arrived. This shows the wiring, not a live search
- No match score is sent: the browser worker returns only title, URL and location. A score would need the job description of each listing
- The ping is in the browser worker only, not in `scout.pipeline` (the API path)
 
### Ethics and limits
 
- Targets are public ATS APIs and company career pages only. LinkedIn, Indeed and Glassdoor are not touched. I read
  `robots.txt` for Greenhouse (nothing blocked) and the start of IBM's file (careers pages allowed, URLs containing
  `qtvc=` disallowed)
- The browser path was tested on one board: five browser attempts in Week 10 (the table above), and three more runs in Week 12 that gave no trusted result. IBM was not tested: my first run used a placeholder instead of a real URL, so the worker failed to start, and the pipeline correctly reported UNKNOWN, not zero
- Eligibility (country, work authorization, degree, graduation date) is only a heuristic on the title and the
  text. Every role needs a human read
- The demo video is not recorded yet
 
### Next steps
 
- Test the browser path on a company with no API (IBM) and check a few of its URLs by hand
- Rank with the Week 2 gap analysis, prefer ML and research roles, and read the posting's location and
  eligibility in code
- Several browser runs per company and a vote, instead of one run plus a trust check
 
## Week 11: Hermes (Athena in Telegram, deployed)
 
Hermes is a Telegram bot that answers questions with Athena (the Week 8 LangGraph agent) and keeps a short memory per chat. Until this week everything ran on localhost. Now it runs on Railway and I can text it from my phone.
 
```mermaid
flowchart LR
    A["Phone: Telegram app"] -->|message| B["Telegram servers"]
    B -->|HTTPS webhook| C["FastAPI app on Railway<br/>replies 200 at once, works in the background"]
    C --> D["Athena LangGraph agent<br/>Chroma notes, Gemini, web search"]
    C <--> E[("SQLite<br/>memory, seen updates, daily limit")]
    C -->|reply, split if over 4000 characters| B
```
 
### How it works
 
- `hermes/main.py`: FastAPI app with `POST /webhook/{secret}` and `GET /health`. A wrong secret returns 404. The route answers 200 at once and runs the handler as a background task, so Telegram does not resend a slow message. It records each Telegram `update_id` in SQLite and ignores repeats
- `hermes/athena_bridge.py`: calls `run_graph()` from the Week 8 graph on one worker thread (the graph and its checkpoint file stay on one thread, and the free Gemini tier is not hit by several questions at once). A follow-up such as "give me an example of it" is first rewritten by Gemini into a standalone question, because `run_graph` has no chat-history argument
- `hermes/store.py`: SQLite tables for messages (last 6 per `chat_id` are used), seen updates, and daily usage
- `hermes/chunks.py`: splits an answer longer than 4000 characters at sentence ends and adds (1/N) markers
- `hermes/limits.py`: a per-chat daily cap of 20 messages (`DAILY_MESSAGE_LIMIT`). Characters in and out are logged
- `railpack.json`: the start command for Railway
- The notes database (`athena/chroma_db`, 28 chunks of my lecture notes) is committed to my private repo, so the server does not have to build it. It is not in this public copy
 
During development the webhook pointed at an ngrok tunnel on my laptop; in production it points at the Railway domain.
 
### Environment variables (names only)
 
`TELEGRAM_BOT_TOKEN`, `WEBHOOK_SECRET`, `GOOGLE_API_KEY`, `TAVILY_API_KEY`, `DAILY_MESSAGE_LIMIT` (default 20), `HERMES_DATA_DIR` (optional: where the SQLite file lives). On Railway I also set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` to the word `unused`, because `llm_toolkit` creates its OpenAI client when it is imported and crashes without a key.
 
### Usage
 
```bash
uv run uvicorn hermes.main:app --port 8000
ngrok http 8000        # development: gives a public HTTPS address
curl "https://api.telegram.org/bot<TOKEN>/setWebhook" --data-urlencode "url=https://<your-domain>/webhook/<WEBHOOK_SECRET>"
```
 
On Railway the start command is in `railpack.json`, the variables above are set in the service's Variables tab, and the webhook is set to the Railway domain with the same `curl` command. `getWebhookInfo` shows Telegram's last delivery error.
 
### Results
 
- From my phone, with my laptop off, the bot on Railway answered "What does my lecture say about Turing-decidable languages?" from my notes, with `[NOTES: file p.N]` citations. A follow-up ("give me an example of it") was understood, so the memory works
- Daily limit: with the limit set to 2, the third message got "You have used today's 2 messages". The limit is now 20
- Message splitting: a 10,400-character test text comes out as 3 parts (3,985, 3,985 and 2,445 characters) with (1/3) to (3/3) markers. A unit test I wrote in Week 12 caught that the markers had pushed parts to 4,005 characters, over my own 4,000 limit but still under Telegram's 4,096. I fixed the splitter so the marker counts toward the limit. A real answer has not been long enough to need splitting
- Gemini returned a 503 once. The handler caught it, logged it, and the bot told me to try again in a minute. The server kept running
- Memory on Railway (read by eye from the Metrics chart): about 600 MB idle, about 900 MB while answering one question. On my laptop the server used 705 MB after one answer
- Railway Trial credit went from $5 to about $4 in roughly four days with the bot idle most of the time
 
### Self-check
 
- Text from a phone, then a follow-up: met on Railway. I did not switch wifi networks between the two messages
- Kill the server mid-answer: on my laptop I killed the server while a question was running and restarted it. The killed question was answered once, and no answer arrived twice, so the duplicate check never had to reject a message. On Railway I redeployed once while a question was running and saw one answer. I did not repeat it or measure the timing, so I cannot say which path (Telegram resending an unconfirmed message, or the update being handled twice) was exercised
 
### What went wrong on the way
 
- Telegram answered my `getMe` calls with "429 Too Many Requests, retry after 32" for about an hour, on a valid token and on a new bot. A fake token got a fast 401, so it was not my network. It cleared after I stopped sending requests for about 20 minutes. I do not know the cause
- ngrok's free tunnel stopped between sessions. Telegram then saw 404, and later 502 when ngrok ran with no server behind it. Telegram reported the error in `getWebhookInfo`
- ngrok 3.3.1 (from winget) was refused ("minimum supported agent version 3.30.0"); `ngrok update` fixed it
- The plan says Railway's free tier has no cold starts. Railway's current docs say the Free plan ($1 a month, 0.5 GB RAM) sleeps services that are idle. Always-on needs Hobby ($5 a month). My server needs more than 0.5 GB, so I used the Trial ($5 one-time grant, 1 GB RAM). After the Trial the bot would need a paid plan to stay always-on
- My first deploy built the notes database on the server and appeared to succeed ("Notes database ready"), but the collection had 0 chunks. `athena/ingest.py` had been overwritten by the Week 5 LangChain demo, so it never ingested anything. The bot then refused every notes question. That deploy also peaked at about 1.5 GB of memory. I fixed it by committing the 28-chunk database to git
- Railpack failed first because it found no start command; `railpack.json` fixed it
- After I replaced the webhook secret, the bot stayed silent for days. `getWebhookInfo` showed "404 Not Found": the secret in Railway and the secret in the webhook address no longer matched, and I do not know which step I missed. Setting one new secret in `.env`, in Railway and with `setWebhook` fixed it, and Telegram then delivered the messages that had been waiting
 
### Limitations
 
- Memory and the seen-updates list live in a SQLite file on Railway's disk, which is wiped when the service restarts. After a restart the bot forgets earlier turns. A Railway volume plus `HERMES_DATA_DIR` would fix that. I did not set one up
- The webhook answers 200 before the work is done. If the server is killed after that, Telegram does not resend the message, so the question is lost. A message killed before the 200 is resent by Telegram
- The webhook secret is part of the URL, so it appears in the server's request log (`POST /webhook/<secret>`). Logs must not be shared; I pasted one by mistake and had to replace the secret
- The daily limit counts messages, not tokens or money, because the graph does not report its token use. Gemini is on the free tier, so there is no money cost
- One worker thread: two people asking at once are answered one after the other
- The bot is open to anyone who finds it. Only the daily limit protects it
- Athena's own faults show up in a chat: it refers to me as "the user", writes formulas as raw LaTeX that Telegram does not render, runs a notes search for "hi", sometimes cites `[NOTES: ...]` on an answer that says the notes do not cover the topic, and mixes `[WEB: url]`, `[1, 4]` and bare links as citations
- `athena/ingest.py` is now the Week 5 chain demo, so the Week 3 instruction "run `athena/ingest.py` to build the database" no longer works. The database in the repo was built in Week 3
- No phone demo video is recorded yet
 
### Next steps
 
- Add a Railway volume for the SQLite file
- Save the raw update before answering, so a killed question can be replayed after a restart
- Tell Athena to write plain text, address me as "you", and skip the notes search for small talk
- Restore a working ingest script
 
## Week 12: Capstone polish
 
Week 12 is polish plus one new wire, not a new feature. This section lists what is finished and what is not.
 
### Done
 
- **Scout → Hermes ping:** when Scout's browser run passes its trust check, it sends each listing (title, location, URL) to my Hermes chat with Telegram's `sendMessage`. Details and results are in the Week 10 section. The live runs on 2026-12-01 did not finish on the free Gemini tier, so the demo uses a replay of a saved trusted run, and each message says so
- **Nine tests, run on GitHub on every push** (`.github/workflows/tests.yml`, no API keys needed): 2 for the Hermes message splitter, 3 for Scout's title filter and de-duplication, and 4 that check the notes database (collection `study_notes`, 28 chunks, each with a source and a page). These guard against the Week 11 fault where the server built an empty database. In this public copy the database is not included, so these 4 are skipped
- **The splitter test found a real fault:** parts of a long answer came out at 4,005 characters, because the `(1/3)` marker was added after the cut, over my own 4,000 limit (Telegram's real limit is 4,096). I changed `hermes/chunks.py` so the marker counts toward the limit; the longest part is now 3,985 characters
- **A typed core module:** `hermes/chunks.py` is fully type-hinted and passes `mypy` with no issues, which GitHub checks on every push. Only that one file is checked; the rest of the repo has not been type-checked
- **Architecture diagrams:** Athena (Week 8), Scout (Week 10) and Hermes (Week 11, 5 boxes) each have a Mermaid diagram in their section
- **Voice messages in Hermes (the stretch task, with Gemini instead of Whisper):** a voice message is downloaded from Telegram, transcribed by Gemini audio, shown back as "I heard: …", and then answered by Athena like a typed question (`hermes/voice.py`). I used Gemini because hosted Whisper needs OpenAI credits, which I do not have, and the local `faster-whisper` would need more memory than my Railway Trial (1 GB, already about 900 MB while answering). Voice messages over 60 seconds are refused. It works on Railway
 
### Published
 
- The LinkedIn recap article: [What I learned building three AI agents in twelve weeks](https://www.linkedin.com/pulse/what-i-learned-building-three-ai-agents-twelve-wwhat-munigala-wzdjf)
 
### Not done yet
 
- Pinning the repository on my GitHub profile
 
### Limitations
 
- The tests do not cover the agents themselves: Athena's graph, Scout's pipeline and the Hermes webhook have no tests, because they call a model
- Scout's test loads `scout/postings.py` by its file path, because `scout/__init__.py` imports `llm_toolkit`, which needs API libraries; importing `scout` anywhere needs the full project installed
- The Scout ping is not part of `scout.pipeline`, only of the browser worker, and it sends no match score
- Voice: in my one test on Railway, I said "DFA" and Gemini heard "DFE", so Athena answered about the wrong word. Short technical terms are the weak point, which is why the transcript is shown first. I tested one short message in a quiet place, not noise or other accents. A voice message that fails or has no speech is not counted against the daily limit, and voice has no automated test
 
### What I learned
 
- A small test found a fault that my own measurement missed, because my first measurement used a different text
- My first Scout test failed on GitHub but not on my computer, because GitHub had none of the project's libraries installed. Running the tests locally with the same minimal setup (`uv run --no-project --with pytest --with pydantic …`) shows this before pushing
- Scout's trust check did its job: three live runs on a large job board were not trusted, so nothing was sent, which is better than a ping with a wrong list
- Showing the transcript before the answer is cheap and useful: without "I heard: …" I would not have known why the answer was about "DFE"