# One task, eight ways

The same goal, the same board, the same three tool bodies, the same instruction
string. What changes between these files is only how each runtime is *told*
about a tool and how it is asked to run — which is the part this chapter
measures, and the part no framework matrix compares.

| File | Runtime | Install |
|---|---|---|
| `../worked_example.py` | none (`fsllm.agent.ToolLoop`) | already here |
| `worker_smolagents.py` | smolagents 1.26.0 | `uv run --with smolagents==1.26.0` |
| `worker_openai_agents.py` | OpenAI Agents SDK 0.22.2 | `uv run --with openai-agents==0.22.2` |
| `worker_pydantic_ai.py` | Pydantic AI 2.42.0 | `uv run --with pydantic-ai==2.42.0` |
| `worker_strands.py` | Strands 1.55.1 | `uv run --with 'strands-agents[openai]==1.55.1'` |
| `worker_crewai.py` | CrewAI 1.15.21 | `uv run --with crewai==1.15.21` |

**None of these is a dependency or an extra of this repository**, and `uv run
--with` is why that costs you nothing: the environment is built for the one
command and thrown away. The reason is measured in `../data/footprint.json` —
together they are 352 wheels and 907 MB, and one of them ships an ONNX inference
runtime. Part 16's LangGraph is 36 wheels and 53 MB, which is why *it* is an
extra CI installs.

`_shared.py` holds everything that must be identical. The tool *declarations*
are deliberately not in there: how a runtime is told about a tool is the
measurement.

## The free path, per runtime

Every one of the six has a working free path, and the edit is one object in one
place. ed-donner's `SWAP_AI.md` documents this for two of them; this is the same
table for all six. Set `OPENAI_BASE_URL=http://localhost:11434/v1` and
`WORKER_MODEL=llama3.2` and each file below already reads them.

| Runtime | The one line that moves | Notes |
|---|---|---|
| none | `FSLLM_PATH=local` | One env var. The facade picks the provider. |
| smolagents | `OpenAIServerModel(api_base=…)` | Or `InferenceClientModel` for a HF endpoint. |
| OpenAI Agents | `set_default_openai_client(AsyncOpenAI(base_url=…))` | Or `OpenAIChatCompletionsModel` per agent. |
| Pydantic AI | `OpenAIChatModel(…, provider=OpenAIProvider(base_url=…))` | The class is `OpenAIChatModel`, not the older `OpenAIModel`. |
| Strands | `OpenAIModel(client_args={"base_url": …})` | `client_args` goes straight to the OpenAI client. |
| CrewAI | `LLM(model="ollama/llama3.2", base_url=…)` | Reaches providers through LiteLLM, so the prefix matters. |

Two of these have a sharp edge worth knowing before you hit it.

**Strands** needs its `[openai]` extra. Base `strands-agents` does not install
`openai`, so `strands.models.openai` raises `ModuleNotFoundError` at import. It
is the only one of the five that needs one, and it is the reason its row in
`../data/footprint.json` is measured at `strands-agents[openai]`.

**Strands** and **smolagents** both want a Google-style `Args:` block. Strands
invents `"Parameter goal_id"` when it is missing; smolagents refuses to build the
tool at all. The second is the behaviour you want.

**CrewAI** and **LangChain's default `@tool`** paste the raw docstring into the
tool description and derive no parameter descriptions. For LangChain the fix is
one keyword — `@tool(parse_docstring=True)` — and the default is the lossy
branch.

## What these files do not do

They call a model, so they are not run by `make check`, `make qa` or the graded
exercise, and nothing in this repository depends on them. Every number the
chapter quotes was taken **without** a model, from `fsllm.ports.probe` running
against each installed runtime — see `../data/make_fixtures.py`. These files are
the port; the measurement is next door.
