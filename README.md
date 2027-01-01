# ai-common

A Python utility library providing common classes and functions for building
LLM-powered AI applications and agentic graph workflows.

`ai-common` gives you a single, provider-agnostic surface over the major LLM
backends (Anthropic, OpenAI, Google, Groq, Ollama, OpenRouter), Tavily web
search, reusable LangGraph-style workflow components, token-cost accounting,
and a set of small utilities for research/RAG pipelines.

## Features

- **Multi-LLM support** — one `get_llm()` entry point for Anthropic, OpenAI,
  Google (Gemini), Groq, Ollama (Cloud), and OpenRouter, returning a LangChain
  `BaseChatModel`.
- **Model-name aliasing** — refer to a model by a single `ModelNames` enum and
  let the library resolve the provider-specific string (e.g. `gpt-oss-120b` →
  `openai/gpt-oss-120b` on Groq, `gpt-oss:120b` on Ollama).
- **Web search** — async Tavily search with automatic source deduplication and
  formatting.
- **Graph components** — pre-built `QueryWriter` and `WebSearchNode` for
  research/RAG workflows.
- **Base abstractions** — configuration and graph base classes plus structured
  `SearchQuery`/`Queries` models.
- **Token-cost accounting** — compute USD cost from token usage using a
  built-in price table.
- **LLM call log** — an optional install that records every model call, and
  every request behind it, in Postgres: what it cost, how long it took, which
  provider answered, and which code made it.
- **Engine framework** — a thin orchestration layer that runs a responder
  graph, tracks history, and persists responses.
- **Utilities** — flow-chart generation, source formatting, and thinking-token
  stripping.

## Requirements

- **Python 3.13+**
- Runtime dependencies (installed automatically):
  - `langchain>=1.0.0`, `langchain-core>=1.3.3`
  - `langchain-anthropic>=1.0.0`, `langchain-google-genai>=4.2.1`,
    `langchain-groq>=1.0.0`, `langchain-ollama>=1.0.0`,
    `langchain-openai>=1.0.1`, `langchain-openrouter>=0.2.6`
  - `ollama>=0.6.0`, `openai>=2.6.0`
  - `pillow>=11.3.0`, `tavily-python>=0.7.12`, `tqdm>=4.67.1`
- Optional, for the LLM call log (`ai_common.call_log`):
  - `ai-common[call-log]`: `sqlalchemy[asyncio]>=2.0.44`, `asyncpg>=0.31.0`,
    `psycopg[binary]>=3.2.12`, `httpx>=0.28.1`
  - `ai-common[call-log-migrations]`: the same and `alembic>=1.17.1`, for
    creating and updating its tables

## Installation

Add `ai-common` as a Git dependency in your `pyproject.toml`:

```toml
[project]
dependencies = [
    "ai-common @ git+https://github.com/bgunyel/ai-common.git@main",
]
```

Or with `uv`:

```bash
uv add "ai-common @ git+https://github.com/bgunyel/ai-common.git@main"
```

A project that logs its model calls asks for `ai-common[call-log]` instead: see
[LLM Call Log](#llm-call-log).

## Quick Start

```python
from pydantic import SecretStr
from ai_common import get_llm, LlmServers, ModelNames, WebSearch

# 1. Get a provider-agnostic LLM (returns a LangChain BaseChatModel)
llm = get_llm(
    model_name=ModelNames.GPT_6_2_SOL,
    model_provider=LlmServers.OPENAI,
    api_key=SecretStr("your-openai-api-key"),
    model_args={"reasoning_effort": "high"},
)
response = llm.invoke("Summarize the latest advances in retrieval-augmented generation.")

# 2. Run an async Tavily web search
import asyncio
from ai_common import TavilySearchCategory, TavilySearchDepth

web_search = WebSearch(api_key=SecretStr("your-tavily-api-key"))
unique_sources = asyncio.run(web_search.search(
    search_queries=["AI trends 2026", "agentic workflows"],
    search_category=TavilySearchCategory.GENERAL,
    search_depth=TavilySearchDepth.ADVANCED,
    chunks_per_source=3,
    number_of_days_back=30,
    max_results_per_query=5,
    include_images=False,
    include_image_descriptions=False,
    include_favicon=False,
))
# -> dict keyed by URL: { "https://...": {"title": ..., "content": ..., ...}, ... }
```

## Public API

Everything below is importable directly from the top-level `ai_common` package,
except the graph components, which live in `ai_common.components`.

These names resolve lazily (PEP 562): `import ai_common` costs nothing, and each
name pulls only the submodule that defines it, on first access. Cost is therefore
per *name*, not per package — `from ai_common import ModelNames` stays cheap,
while any statement mentioning `get_llm` loads the provider SDKs.

| Symbol | Kind | Purpose |
| --- | --- | --- |
| `get_llm` | function | Build a LangChain chat model for any supported provider |
| `get_model_name_alias` | function | Resolve a `ModelNames` enum to a provider-specific model string |
| `load_ollama_model` | function | Pull and warm an Ollama model into memory |
| `LlmServers` | enum | Supported providers |
| `ModelNames` | enum | Known model identifiers |
| `WebSearch` | class | Async Tavily search with deduplication |
| `Engine` | class | Orchestrates a responder graph, history, and persistence |
| `GraphBase`, `CfgBase`, `ConfigurationBase` | class | Base classes for graphs/config |
| `SearchQuery`, `Queries` | model | Structured search-query models |
| `NodeBase`, `TavilySearchCategory`, `TavilySearchDepth` | enum | Workflow/search constants |
| `calculate_token_cost`, `calculate_token_cost_for_one_model` | function | USD cost from token usage |
| `tavily_search_async` | function | Low-level async Tavily search |
| `deduplicate_sources`, `format_sources`, `deduplicate_and_format_sources` | function | Source post-processing |
| `strip_thinking_tokens` | function | Remove `<think>...</think>` spans |
| `get_flow_chart` | function | Render a graph to a PNG image |
| `get_config_from_runnable` | function | Load a `Configuration` from a `RunnableConfig` |
| `QueryWriter`, `WebSearchNode` | class | Pre-built graph components (`ai_common.components`) |

## LLM Configuration

`get_llm()` has one signature for every provider:

```python
def get_llm(
    model_name: ModelNames,
    model_provider: LlmServers,
    api_key: SecretStr,
    model_args: dict[str, Any],
    app_url: str | None = None,
    app_title: str | None = None,
) -> BaseChatModel
```

- `model_name` — a `ModelNames` enum value (not a raw string).
- `model_provider` — an `LlmServers` enum value.
- `api_key` — a `pydantic.SecretStr`.
- `model_args` — provider-specific keyword arguments (temperature, top_p,
  reasoning effort, …). The function normalizes common keys per provider (see
  notes below). It works on its own copy, so one dictionary can build several
  models.
- `app_url`, `app_title` — OpenRouter app attribution (see
  [OpenRouter](#openrouter)). Every other provider ignores them, so a caller
  can pass the same values whatever the provider. They are parameters, not
  `model_args` keys, because every other provider forwards `model_args` into
  its constructor, and on `ANTHROPIC`, `GROQ` and `OPENAI` every call to the
  model would then fail with a `TypeError`.

Supported `LlmServers`: `ANTHROPIC`, `GOOGLE`, `GROQ`, `OLLAMA`, `OPENAI`,
`OPENROUTER`. `VLLM` is reserved but currently raises `NotImplementedError`.

On `ANTHROPIC`, `GROQ`, `OPENAI` and `OPENROUTER`, `stream` in `model_args`,
directly or in `model_kwargs`, raises a `ValueError` whatever its value. Remove
it: `.stream()` and `.astream()` stream without it. To make `invoke` stream as
well, pass `streaming: True`. Do not turn `stream: False` into
`streaming: False`, which stops `.stream()` and `.astream()` from streaming.

### OpenAI

```python
llm = get_llm(
    model_name=ModelNames.GPT_6_2_SOL,
    model_provider=LlmServers.OPENAI,
    api_key=SecretStr("your-api-key"),
    model_args={"reasoning_effort": "high"},
)
```

Uses the Responses API (`use_responses_api=True`). `reasoning_effort` is mapped
to a `reasoning={"effort": ..., "summary": "auto"}` block.

A reasoning setting is optional. `temperature` and `top_p` (unsupported with
reasoning) are dropped, without an error, unless the effort is `"none"`; a missing
effort drops them too. To keep them, pass `reasoning_effort: "none"` or a
`reasoning` block with `"effort": "none"`, even on a model whose own default is
`"none"`.

`reasoning` and `reasoning_effort` together raise a `ValueError`, even when one
is `None`. Either key in a nested `model_kwargs` raises one too, whatever its
value: pass it directly in `model_args`.

A `logprobs` given directly in `model_args` is always dropped, at every effort
and without an error, so a caller who asks for it gets none: the Responses API has
no such argument.

Not every model accepts the effort `"none"`. `gpt-6.3-astra` and `gpt-6.2-sol`
do not, so `temperature` and `top_p` cannot be used with them. `get_llm` does
not check this: it builds the model, and the failure comes when the model is
called. `gpt-6.1-terra` and `gpt-6-luna` accept `"none"`.

### Anthropic

```python
llm = get_llm(
    model_name=ModelNames.GPT_5_1,          # use any ModelNames value your app defines
    model_provider=LlmServers.ANTHROPIC,
    api_key=SecretStr("your-api-key"),
    model_args={"temperature": 0, "max_tokens": 4096},
)
```

`model_args` are forwarded to `ChatAnthropic` (with `stop=None`,
`timeout=None`).

### Google (Gemini)

```python
llm = get_llm(
    model_name=ModelNames.GEMINI_3_5_FLASH,
    model_provider=LlmServers.GOOGLE,
    api_key=SecretStr("your-api-key"),
    model_args={"reasoning_effort": "high"},
)
```

For `gemini-3*` models, `temperature` is forced to `1.0`. `reasoning` /
`reasoning_effort` are mapped to `thinking_level`.

### Groq

```python
llm = get_llm(
    model_name=ModelNames.GPT_OSS_120B,
    model_provider=LlmServers.GROQ,
    api_key=SecretStr("your-api-key"),
    model_args={"top_p": 0.95, "reasoning_effort": "high"},
)
```

Runs with `service_tier="auto"`. `top_p` is moved into `model_kwargs`, and
merged with a `model_kwargs` of your own; `top_p` both directly and in
`model_kwargs` raises a `ValueError`, even with equal values. `reasoning` is
mapped to `reasoning_effort`.

### Ollama (Cloud)

```python
llm = get_llm(
    model_name=ModelNames.GLM_5,
    model_provider=LlmServers.OLLAMA,
    api_key=SecretStr("your-ollama-api-key"),
    model_args={"temperature": 0, "reasoning_effort": "high"},
)
```

Targets Ollama Cloud (`https://ollama.com`) with a Bearer-token header derived
from `api_key`. `reasoning_effort` is mapped to `reasoning`.

### OpenRouter

```python
llm = get_llm(
    model_name=ModelNames.DEEPSEEK_V_4_FLASH,
    model_provider=LlmServers.OPENROUTER,
    api_key=SecretStr("your-openrouter-api-key"),
    model_args={"temperature": 0, "top_p": 0.95, "reasoning_effort": "high"},
    app_url="https://github.com/you/your-app",
    app_title="your-app",
)
```

`temperature` defaults to `0` and `top_p` to `0.95`. `reasoning_effort` is
mapped to a `reasoning={"effort": ..., "summary": "auto"}` block; pass
`reasoning` instead to set the whole block yourself.

Every other key in `model_args` that `ChatOpenRouter` has as a field, by name or
alias (`max_tokens`, `seed`, `max_retries`, `timeout`, …), is set on the model.
A key that is not a field is passed via `model_kwargs`, whose entries langchain
hands to the OpenRouter SDK call: `provider`, which the SDK knows, is sent in
the request body, while a key it does not know makes the call fail with a
`TypeError`, and no request is sent. A `model_kwargs` of your own is merged with
those keys, but `reasoning_effort` in it raises a `ValueError`: pass
that directly in `model_args`.

Setting one thing twice raises a `ValueError` too: the same key directly and in
`model_kwargs`, a field's name and its alias (`stop` and `stop_sequences`), or
two keys for one field (`reasoning_effort` and `reasoning`, `provider` and
`openrouter_provider`, and the four pairs below).

You can pass four arguments of the OpenRouter SDK's `chat.send` in place of a
field. Each sets the same thing as its field, and wins over it:

| SDK key | Field it replaces |
| --- | --- |
| `server_url` | `base_url` / `openrouter_api_base` |
| `timeout_ms` | `timeout` / `request_timeout` |
| `retries` | `max_retries` |
| `x_open_router_categories` | `app_categories` |

Pass one of a pair, not both. An SDK key alone is passed to every SDK call.
`timeout` and `timeout_ms` are both in milliseconds. They limit how long a
request may go without receiving anything, not how long the call takes. Without
either, or with `None`, `get_llm` uses 120 seconds, because OpenRouter often
sends nothing until the model starts to answer. A request that is cut off is
sent again, as far as `max_retries` allows. `retries` takes the SDK's
`RetryConfig` (from `openrouter.utils`), or `None` for no retries, not a number
as `max_retries` does: any other value raises a `ValueError`, directly or in
`model_kwargs`. The one exception is the SDK's `UNSET`, which the SDK reads as
not given.

A `max_retries` of 0 or below means no retries. A positive value is not a count
of retries: each unit allows about 150 seconds of retrying. A `client` of your
own keeps its own retry settings, whatever `max_retries` is, though `retries`
in `model_args` overrides them on the model's calls.

The model name, the API key, `app_url` and `app_title` have their own `get_llm`
parameters, and raise a `ValueError` in `model_args`. `http_referer` and
`x_open_router_title` raise one too, directly or in `model_kwargs`, whatever
their value: they are the OpenRouter SDK's names for what `app_url` and
`app_title` set.

`app_url` / `app_title` go to `ChatOpenRouter`, which sends them as the
`HTTP-Referer` / `X-Title` headers that OpenRouter's dashboard attributes the
spend to. Leave them out and `ChatOpenRouter` keeps its own defaults:
`OPENROUTER_APP_URL` / `OPENROUTER_APP_TITLE` if set, otherwise
`https://docs.langchain.com` and `LangChain`. A value passed here overrides
those variables, and an empty string sends no header at all. The SDK's
variables below still apply to a setting you leave out.

Because `app_url` and `app_title` are sent as HTTP headers, `get_llm` raises a
`ValueError` naming the parameter when its string:

- has a non-ASCII character, or
- has a NUL, LF, CR, vertical tab or form feed anywhere, or
- starts or ends with a space or a tab.

It does so even where a `default_headers` entry in `model_args` would replace
that header. Every other string is accepted as it is: nothing is encoded or
stripped, so use an ASCII title (`"Gunluk"`, not `"Günlük"`) and give an
international domain name in its ASCII (`xn--`) form. There is no such check
with a `client` of your own, or on other providers, where the two have no
effect. The environment variables are not checked.

The OpenRouter SDK reads three more variables itself, when the model is built:

| Variable | What it does | Setting that cancels it |
| --- | --- | --- |
| `OPENROUTER_HTTP_REFERER` | replaces `HTTP-Referer` | `app_url` |
| `OPENROUTER_X_OPEN_ROUTER_TITLE` | adds `X-OpenRouter-Title` beside `X-Title` | `app_title` |
| `OPENROUTER_X_OPEN_ROUTER_CATEGORIES` | replaces `X-OpenRouter-Categories` | `app_categories`, in `model_args` |

A given setting cancels its own variable, and only that one. An empty value
counts as given: `app_url=""`, `app_title=""` and `app_categories: []` send no
header for that setting, whatever the variables are, so an empty `app_title`
sends neither `X-Title` nor `X-OpenRouter-Title`. With `None`, or the setting
left out, its variable still applies. A string given as
`x_open_router_categories` in `model_args` wins over
`OPENROUTER_X_OPEN_ROUTER_CATEGORIES` too, and `""` sends no categories header.
`get_llm` never changes the environment.

With a `client` of your own in `model_args`, `app_url`, `app_title`,
`app_categories`, `base_url`, `timeout` and `max_retries` have no effect. Set
`http_referer` and `x_open_router_title` on that client, as in
`OpenRouter(api_key=..., http_referer=..., x_open_router_title=...)`. In place
of `app_categories`, `base_url`, `timeout` and `max_retries`, pass
`x_open_router_categories`, `server_url`, `timeout_ms` and `retries` in
`model_args`, or set them on that client (where `retries` is called
`retry_config`). `x_open_router_categories` is a comma-separated string, not a
list as `app_categories` is. Given together with the field it replaces, each of
these raises a `ValueError` that says which of the two to pass. That client
reads the three variables above itself, and `get_llm` never changes it. A
`client` of `None` is the same as none given.

### Model-name aliasing

The same logical model is served under different names on different platforms.
Refer to it once via `ModelNames` and let the library resolve the alias:

```python
from ai_common import get_model_name_alias, LlmServers, ModelNames

get_model_name_alias(ModelNames.GPT_OSS_120B, LlmServers.GROQ)    # -> "openai/gpt-oss-120b"
get_model_name_alias(ModelNames.GPT_OSS_120B, LlmServers.OLLAMA)  # -> "gpt-oss:120b"
```

`get_llm()` calls this internally, so you never pass provider-specific strings.

## Web Search

`WebSearch` wraps Tavily's async client and returns deduplicated sources keyed
by URL.

```python
from pydantic import SecretStr
from ai_common import WebSearch, TavilySearchCategory, TavilySearchDepth

web_search = WebSearch(api_key=SecretStr("your-tavily-api-key"))

unique_sources = await web_search.search(
    search_queries=["AI developments 2026", "machine learning trends"],
    search_category=TavilySearchCategory.GENERAL,   # GENERAL | NEWS | FINANCE
    search_depth=TavilySearchDepth.ADVANCED,        # BASIC | ADVANCED
    chunks_per_source=3,
    number_of_days_back=7,
    max_results_per_query=5,
    include_images=False,
    include_image_descriptions=False,
    include_favicon=False,
)
```

A `WebSearch` instance belongs to one event loop: call `search()` only from the
loop that it was first used in. Tavily's client can keep connections open in
that loop, and a call from another one can raise
`RuntimeError: Event loop is closed`. Several `asyncio.run(...)` calls need a new
instance each.

For lower-level control there is also `tavily_search_async(...)`, plus the
post-processing helpers `deduplicate_sources()`, `format_sources()`, and
`deduplicate_and_format_sources()`.

## LLM Call Log

`ai_common.call_log` writes three kinds of rows to Postgres:

| Table | One row per | Holds, among others |
| --- | --- | --- |
| `llm_log.llm_run` | process | project, entry point, commit, uncommitted files, start and end |
| `llm_log.llm_call` | logical call | model, status, seconds, tokens, cost, stage, error |
| `llm_log.llm_attempt` | HTTP request to OpenRouter | status, cost, the provider that answered, generation id, routing chain |

A call that is retried has one call row and several attempt rows. **What it really
cost is the sum of its attempts**; the call's own `cost` is the last answer's.

**Logging never breaks the application.** A database that cannot be reached, or a
setting that cannot be read, costs a warning and the rows, and the model call goes
on. The run's exit report says how many writes landed.

### Setting it up

**1. Install it.** The second line is for creating the tables, and belongs in a
development group:

```toml
"ai-common[call-log] @ git+https://github.com/bgunyel/ai-common.git@main",
"ai-common[call-log-migrations] @ git+https://github.com/bgunyel/ai-common.git@main",
```

**2. Create the tables**, once per database and again after an update that brings a
migration. The command reads `DB_URL` from the environment. It needs a login that may
create a schema, so keep that one in a git-ignored file of its own:

```bash
uv run --env-file .env.admin python -m ai_common.call_log.migrate upgrade head --sql  # print only
uv run --env-file .env.admin python -m ai_common.call_log.migrate upgrade head
```

Everything goes into the schema `llm_log`, Alembic's version table included, so
several projects can share the database and the log.

Then create the two roles the log is used with. What each may do is in
[`roles.sql`](src/ai_common/call_log/roles.sql), column by column:

| Role | For | May |
| --- | --- | --- |
| `llm_log_writer` | the applications | add rows, and complete its own. It reads only the ids, times and states it needs for that: no costs, errors or model output |
| `llm_log_reader` | the analysis | read everything, change nothing |

From a checkout of this repository, one script does all of step 2, the tables
included. Run it without `--apply` first: it changes nothing and says which
database it is.

```bash
uv run --all-groups python scripts/create_call_log_roles.py --admin-env .env.admin
uv run --all-groups python scripts/create_call_log_roles.py --admin-env .env.admin --write-env .env.call-log --apply
```

It makes the passwords and writes both addresses to that file, as
`CALL_LOG_DB_URL` and `CALL_LOG_READER_DB_URL`. Run it again after an update that
changes the tables or the roles; the passwords stay as they are. An application's
`DB_URL` is the writer's address.

**3. Register the settings and enter a run**, once per process:

```python
import asyncio
import logging
import os
from functools import partial
from pathlib import Path

from pydantic import BaseModel, SecretStr

from ai_common import LlmServers, ModelNames, get_llm
from ai_common.call_log.call import llm_call
from ai_common.call_log.git import git_version
from ai_common.call_log.run import call_log_run
from ai_common.call_log.settings import CallLogSettings, register

register(CallLogSettings(
    project="my-app",
    db_url=lambda: os.environ.get("DB_URL", ""),  # empty: the log is off
    openrouter_api_key=lambda: os.environ.get("OPENROUTER_API_KEY", ""),
    code_version=partial(git_version, Path(__file__).resolve().parent),
))

MODEL = {
    "model": ModelNames.DEEPSEEK_V_3_2,
    "model_provider": LlmServers.OPENROUTER,
    "model_args": {},
}


class Answer(BaseModel):
    """The answer to the question."""

    text: str


async def main():
    llm = get_llm(
        model_name=MODEL["model"],
        model_provider=MODEL["model_provider"],
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        model_args=dict(MODEL["model_args"]),
    ).with_structured_output(Answer, include_raw=True)

    async with call_log_run():
        response = await llm_call(
            llm, "What is a call log for?", model_params=MODEL, stage="answer"
        )
        print(response.value.text, response.cost)


if __name__ == "__main__":
    # The exit report is logged at INFO, and configuring logging is yours to do.
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
```

- **`include_raw=True` is required.** `llm_call` reads the cost and the ids off the
  raw message.
- **Synchronous code** uses `call_log_run_sync` and `llm_call_sync`.
- **Call `sys.exit` after the `with` block**, not in it: a run left by an exception
  has no `finished_at`.
- `stage` and `metadata` are yours to use. `with_case` and `with_deadline`, in
  `ai_common.call_log.capture.context`, record which case a call belongs to and
  under which deadline it ran.

A model without structured output needs its message in the same shape:

```python
from langchain_core.runnables import RunnableLambda

plain = get_llm(...) | RunnableLambda(
    lambda message: {"raw": message, "parsed": message.content, "parsing_error": None}
)
```

### What to know about it

- **Only OpenRouter has attempt rows.** The log sees requests by patching `httpx`,
  and the clients of OpenAI and Anthropic now use `httpx2`. Their calls are logged,
  their single requests are not.
- **A model called without `llm_call` has no call row.** If it goes to OpenRouter
  during a run, its attempts are written with an empty `call_id`, so it shows.
- **At the end of a run, OpenRouter is asked for each generation's record**, for at
  most 45 seconds, because it is not ready right after the call. What is not ready
  yet is taken by the project's next run.
- **Prompts are not stored**, only their hash. The model's text is stored only for a
  call that failed.
- **Each project writes and completes only its own rows**, told apart by
  `llm_run.project`. The code keeps to that; the database does not enforce it
  between projects that share the writer.

The reasons behind the design are written in the code, and at length in
clause-and-effect's
[`llm-call-log.md`](https://github.com/bgunyel/clause-and-effect/blob/clause-and-effect--v0.3.0/docs/design/llm-call-log.md),
where the log was built.

## Token-Cost Accounting

Compute the USD cost of a run from provider/model metadata and token usage. The
price table lives in `ai_common.price.PRICE_USD_PER_MILLION_TOKENS`.

```python
from ai_common import calculate_token_cost, LlmServers, ModelNames

llm_config = {
    "orchestrator_model": {"model_provider": LlmServers.OPENAI, "model": ModelNames.GPT_6_2_SOL},
    "writer_model":       {"model_provider": LlmServers.GROQ,   "model": ModelNames.GPT_OSS_120B},
}
token_usage = {
    ModelNames.GPT_6_2_SOL:  {"input_tokens": 12_000, "output_tokens": 3_000},
    ModelNames.GPT_OSS_120B: {"input_tokens":  8_000, "output_tokens": 2_000},
}

cost_list, total_cost = calculate_token_cost(llm_config, token_usage)
# cost_list -> [{"model_provider": ..., "model": ..., "cost": ...}, ...]
# total_cost -> float (USD)
```

Use `calculate_token_cost_for_one_model(params, token_usage)` for a single
model.

## Base Classes & Structured Models

```python
from ai_common import GraphBase, ConfigurationBase, CfgBase, SearchQuery, Queries
```

- **`GraphBase`** — abstract base for graph workflows; implement `__init__`,
  `build_graph`, and `get_response`.
- **`ConfigurationBase`** — dataclass config base with
  `from_runnable_config()`, hydrating fields from env vars / a `RunnableConfig`.
- **`CfgBase`** — Pydantic config base with `from_runnable()`.
- **`SearchQuery`** — a structured query (`search_query`, `aspect`,
  `rationale`); **`Queries`** wraps a list of them, suitable as an LLM
  structured-output schema.

## Graph Components

Pre-built nodes for research/RAG graphs live in `ai_common.components`. Both
take a `model_params` dict of the shape:

```python
model_params = {
    "model": ModelNames.GPT_6_2_SOL,      # ModelNames enum
    "model_provider": LlmServers.OPENAI,  # LlmServers enum
    "api_key": SecretStr("your-api-key"),
    "model_args": {"reasoning_effort": "high"},
    # Optional, OpenRouter only:
    "app_url": "https://github.com/you/your-app",
    "app_title": "your-app",
}
```

`app_url` and `app_title` are OpenRouter app attribution, passed to the
`get_llm` parameters of the same names: see [OpenRouter](#openrouter) for what
is sent when one is left out, `None` or an empty string. Each is optional on its
own, and other providers ignore both. They belong directly in `model_params`,
not in its `model_args`, where `get_llm` refuses them on OpenRouter with a
`ValueError`.

A `QueryWriter` or `WebSearchNode` instance belongs to one event loop. This holds
for `generate_queries()`, `run_async()` and `summarize_source()`: call them only
from the loop that the instance was first used in. The HTTP clients behind them
can keep connections open in that loop, and a call from another one can raise
`RuntimeError: Event loop is closed`. Several `asyncio.run(...)` calls need a new
instance each.

On two providers a new instance is enough only from a certain release on:
`langchain-openai` 1.8.2 for OpenAI, and `langchain-anthropic` 1.7.12 for
Anthropic. This package also accepts older ones, which share one HTTP client
between models, so a new instance can meet the previous loop's connection. The
call then raises that error, or a retry hides it: the request is sent a second
time, and the provider could bill for both.

Both components read the model's final answer and leave out the commentary that an
OpenAI response can hold before it. That needs `langchain-openai` 1.1.12 or later.
This package also accepts older releases, which drop the mark that tells the two
apart, so commentary is read as part of the answer.

### QueryWriter

Generates targeted web-search queries for a topic.

```python
from ai_common.components import QueryWriter

query_writer = QueryWriter(
    model_params=model_params,
    configuration_module_prefix="your_app.configuration",
)

# Async helper — returns {"search_queries": [SearchQuery, ...], "token_usage": {...}}
result = await query_writer.generate_queries(topic="agentic RAG", number_of_queries=5)
```

`token_usage` holds the `input_tokens` and `output_tokens` that LangChain reads
from the provider's response. When LangChain reads no token usage from the
response, `generate_queries()` raises a `ValueError`.

The queries are read from the model's final answer. An OpenAI response can hold
commentary before it, which is not read, though its tokens are counted. When a
response has text and none of it is a final answer, `generate_queries()` raises a
`ValueError`.

> Note: the graph-style `run(state, config)` method is a work in progress and
> currently raises `NotImplementedError`; use `generate_queries(...)` for now.

### WebSearchNode

Searches the web for the state's queries and summarizes each source with the
configured LLM.

```python
from ai_common.components import WebSearchNode

web_search_node = WebSearchNode(
    web_search_api_key=SecretStr("your-tavily-api-key"),
    model_params=model_params,
    configuration_module_prefix="your_app.configuration",
)

# Expects state with 'search_queries' and 'topic'; returns state with
# 'source_str' and 'unique_sources' populated.
state = await web_search_node.run_async(state, config)
```

In a LangGraph graph, register `run_async` as the node and start the graph with
`ainvoke()`:

```python
builder = StateGraph(State)  # your state model, from langgraph.graph
builder.add_node("web_search", web_search_node.run_async)
# ... the other nodes and the edges
graph = builder.compile()
result = await graph.ainvoke(state, config)  # a dict of the state's fields
```

There is no synchronous entry point: `run()` raises `NotImplementedError`.

A summary is the text of the model's final answer: commentary that an OpenAI
response holds before it is left out. A source whose `raw_content` is `None` keeps
the search's own `content`, without a call to the model. `state.token_usage` grows
by the counts that LangChain reads from the responses. `run_async()` raises a
`ValueError` when LangChain reads no token usage from one of them, or when one has
text and none of it is a final answer.

Both components read runtime search settings (category, depth, days back,
max results per query, etc.) from a `Configuration` object resolved via
`get_config_from_runnable()` using your `configuration_module_prefix`.

## Engine

`Engine` is a thin orchestration layer around a `GraphBase` responder that
tracks conversation history and persists each response to disk.

```python
from ai_common import Engine, LlmServers

engine = Engine(
    responder=my_graph,               # a GraphBase implementation
    llm_server=LlmServers.OLLAMA,     # if OLLAMA, listed models are pre-loaded
    models=["glm-5:cloud"],
    llm_base_url="https://ollama.com",
    save_to_folder="/path/to/responses",
)

response = engine.get_response(input_dict={"question": "..."})
engine.save_flow_chart(save_to_folder="/path/to/diagrams")   # writes flow_chart.png
```

## Utility Functions

- `tavily_search_async(...)` — low-level concurrent Tavily search.
- `deduplicate_sources(...)` / `format_sources(...)` /
  `deduplicate_and_format_sources(...)` — clean and format search results.
- `strip_thinking_tokens(text)` — remove `<think>...</think>` spans from LLM
  output.
- `get_flow_chart(rag_model)` — render a graph to a `PIL.Image` (Mermaid PNG).
- `get_config_from_runnable(prefix, config)` — load a `Configuration` from a
  `RunnableConfig`.
- `load_ollama_model(model_name, ollama_url)` — pull and warm an Ollama model.

## Project Layout

```
ai-common/
├── src/ai_common/          # the installable library (published package)
│   ├── base.py             # CfgBase, ConfigurationBase, GraphBase, SearchQuery, Queries
│   ├── enums.py            # LlmServers, ModelNames, Tavily* , NodeBase
│   ├── llm.py              # get_llm, get_model_name_alias, load_ollama_model
│   ├── price.py            # token-cost accounting + price table
│   ├── web_search.py       # WebSearch
│   ├── utils.py            # search/formatting/flow-chart utilities
│   ├── engine.py           # Engine
│   ├── components/         # QueryWriter, WebSearchNode
│   └── call_log/           # the LLM call log (optional install)
├── src/tests/              # public-API tests
└── scripts/                # local dev/tooling scripts (isolated dependencies)
```

### `scripts/` dependency isolation

The `scripts/` folder holds local development and tooling code that is
**deliberately kept separate** from the published library. Its dependencies
live in a dedicated `scripts` dependency group in `pyproject.toml`, so they are
**not** part of the library's runtime dependencies and are never pulled in by
consumers who install `ai-common`:

```toml
[dependency-groups]
scripts = ["pydantic-settings>=2.14.2", "rich>=15.0.0"]
```

Install and run scripts with the group enabled:

```bash
uv sync --group scripts
uv run --group scripts python scripts/main_dev.py
```

## Development

```bash
# Clone
git clone https://github.com/bgunyel/ai-common.git
cd ai-common

# Install all dependency groups (main + test + lint + scripts). `test` includes
# the optional install, so this is everything the lock holds.
uv sync --all-groups

# Run tests
make test            # or: uv run --all-groups --group test pytest src/tests/

# Lint
uv run ruff check
```

### Dependency-security targets

The supply-chain gate is
[supply-chain-guards](https://github.com/bgunyel/supply-chain-guards), a
command-line tool installed once per machine. It is not a dependency of this
project. Its README covers the install, the GuardDog cache, the verdicts and
the waivers. The `Makefile` targets run its commands:

| Target | What it does |
| --- | --- |
| `make audit` | Scan the committed `uv.lock` against OSV/GHSA advisories (fast, read-only). |
| `make scan` | GuardDog static analysis of every locked package, cached. |
| `make verify` | Both scans on the committed lock. |
| `make upgrade-safe` | Resolve a candidate upgrade, run both scans on it, and adopt it only if both pass; otherwise `uv.lock` is restored. |
| `make upgrade` | Upgrade with only a 7-day quarantine and no scan; prefer `upgrade-safe`. |

A first sweep can take an hour. `make upgrade-safe GUARDDOG_BUDGET=600` stops
starting new scans after 10 minutes; finished scans are cached, so running it
again continues.
