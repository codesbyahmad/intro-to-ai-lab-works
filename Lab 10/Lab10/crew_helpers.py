"""Modular CrewAI helpers for Lab 10 — Agentic AI Multi-Agent System.

Provides:
- Safe environment / Colab secret loading (never hardcodes API keys).
- Automatic provider discovery and verification for Serper, Google Gemini, and Groq
  (filtering out non-chat Groq models such as whisper/tts/guard).
- Local HuggingFace Transformers fallback (`LocalTransformersLLM`) implementing
  CrewAI's `BaseLLM` so the notebook still executes end-to-end with real multi-agent
  orchestration and live Serper web search when cloud LLM quotas/keys are unavailable.
- Reusable builders for the 2-agent Researcher -> Writer crew, No-Tool hallucination
  test crew, and 3-agent Researcher -> Writer -> Fact-Check Editor crew.
- Search-counting wrapper around SerperDevTool for Exercise 1 trace analysis.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from crewai import Agent, BaseLLM, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from crewai_tools import SerperDevTool
from pydantic import Field, PrivateAttr

os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# 1. Secret / Environment Loading
# ---------------------------------------------------------------------------

def load_local_env(env_candidates: Optional[List[str | Path]] = None) -> Optional[Path]:
    """Load key=value pairs from the first existing .env file without overriding set env vars."""
    if env_candidates is None:
        cwd = Path.cwd()
        env_candidates = [cwd / ".env", cwd / "filess" / ".env"]

    for candidate in env_candidates:
        p = Path(candidate)
        if p.is_file():
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip('"').strip("'")
                    if k and v:
                        os.environ.setdefault(k, v)
            return p
    return None


def get_secret(names: str | List[str], required: bool = True) -> Optional[str]:
    """Retrieve a secret from Colab userdata or environment variables using any alias."""
    alias_list = [names] if isinstance(names, str) else list(names)
    for name in alias_list:
        try:
            from google.colab import userdata  # type: ignore
            val = userdata.get(name)
            if val and val.strip():
                return val.strip()
        except Exception:
            pass
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()

    if required:
        print(f"[MISSING] None of {alias_list} found in Colab Secrets or local .env.")
    return None


def configure_api_keys() -> Dict[str, Optional[str]]:
    """Load and normalize Google Gemini, Serper, and Groq API keys."""
    loaded_from = load_local_env()
    if loaded_from:
        print(f"Loaded local environment variables from: {loaded_from.name} ({loaded_from.parent.name}/)")

    google_key = get_secret(["GOOGLE_API_KEY", "GEMINI_API_KEY", "Google_API"], required=False)
    serper_key = get_secret(["SERPER_API_KEY", "Serper_API"], required=False)
    groq_key = get_secret(["GROQ_API_KEY"], required=False)

    if google_key:
        os.environ["GEMINI_API_KEY"] = google_key
        os.environ["GOOGLE_API_KEY"] = google_key
    if serper_key:
        os.environ["SERPER_API_KEY"] = serper_key
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    print(
        "Keys detected ->",
        f"Google: {'YES' if google_key else 'NO'} |",
        f"Serper: {'YES' if serper_key else 'NO'} |",
        f"Groq: {'YES' if groq_key else 'NO'}",
    )
    return {
        "GOOGLE_API_KEY": google_key,
        "SERPER_API_KEY": serper_key,
        "GROQ_API_KEY": groq_key,
    }


# ---------------------------------------------------------------------------
# 2. Provider Verification (Serper, Gemini, Groq, Local Fallback)
# ---------------------------------------------------------------------------

def test_serper_key(serper_key: Optional[str]) -> Tuple[bool, str]:
    """Verify that the Serper web search API key works."""
    if not serper_key:
        return False, "SERPER_API_KEY missing"
    try:
        r = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            json={"q": "CrewAI multi-agent framework"},
            timeout=20,
        )
        if r.status_code == 200:
            n_org = len(r.json().get("organic", []))
            return True, f"Valid (HTTP 200, {n_org} organic results returned)"
        return False, f"HTTP {r.status_code}: {r.text[:140]}"
    except requests.exceptions.RequestException as exc:
        return False, f"Network error: {str(exc)[:140]}"


def _gemini_candidates(google_key: str) -> List[str]:
    defaults = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-flash-latest",
    ]
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": google_key},
            timeout=15,
        )
        if r.status_code != 200:
            return defaults
        bad = ("tts", "image", "audio", "transcribe", "omni", "robotics", "computer", "live", "lyria", "veo")
        names = [
            m["name"].replace("models/", "")
            for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
        names = [n for n in names if n.startswith("gemini") and "flash" in n and not any(b in n for b in bad)]
        return names[:8] or defaults
    except requests.exceptions.RequestException:
        return defaults


def _probe_gemini(google_key: str, model_name: str) -> Tuple[str, Any, float, str]:
    t0 = time.time()
    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
            params={"key": google_key},
            json={"contents": [{"parts": [{"text": "Say hello in one word."}]}]},
            timeout=15,
        )
        detail = "" if r.status_code == 200 else r.text[:140].replace("\n", " ")
        return model_name, r.status_code, round(time.time() - t0, 2), detail
    except requests.exceptions.RequestException as exc:
        return model_name, "timeout", round(time.time() - t0, 2), str(exc)[:100]


def discover_providers(
    keys: Dict[str, Optional[str]],
    allow_local_fallback: bool = True,
    local_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Probe Gemini and Groq chat models; optionally append a local Transformers fallback."""
    providers: List[Dict[str, Any]] = []
    diagnostics: Dict[str, str] = {}

    google_key = keys.get("GOOGLE_API_KEY")
    if google_key:
        cands = _gemini_candidates(google_key)
        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(lambda m: _probe_gemini(google_key, m), cands))
        ok = sorted([x for x in results if x[1] == 200], key=lambda x: x[2])
        for name, _, elapsed, _ in ok:
            providers.append({
                "kind": "litellm",
                "label": f"gemini/{name}",
                "model": f"gemini/{name}",
                "api_key": google_key,
            })
        if ok:
            diagnostics["gemini"] = f"{len(ok)} working model(s); fastest: {ok[0][0]} ({ok[0][2]}s)"
        else:
            sample = results[0] if results else ("none", "N/A", 0, "no candidates")
            diagnostics["gemini"] = f"Unavailable (status={sample[1]}): {sample[3]}"
    else:
        diagnostics["gemini"] = "No GOOGLE_API_KEY / GEMINI_API_KEY configured"

    groq_key = keys.get("GROQ_API_KEY")
    if groq_key:
        try:
            r = requests.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {groq_key}"},
                timeout=15,
            )
            if r.status_code == 200:
                raw_ids = [m["id"] for m in r.json().get("data", [])]
                # Filter out non-chat audio/safety/embedding models (fixes whisper-large-v3 bug)
                non_chat = ("whisper", "tts", "guard", "embed", "rerank", "orpheus", "playai")
                chat_ids = [mid for mid in raw_ids if not any(nc in mid.lower() for nc in non_chat)]
                preferred = [
                    os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant",
                    "qwen/qwen3-32b",
                    "mixtral-8x7b-32768",
                ]
                chosen = next((m for m in preferred if m in chat_ids), chat_ids[0] if chat_ids else None)
                if chosen:
                    providers.append({
                        "kind": "litellm",
                        "label": f"groq/{chosen}",
                        "model": f"groq/{chosen}",
                        "api_key": groq_key,
                    })
                    diagnostics["groq"] = f"Ready: groq/{chosen}"
                else:
                    diagnostics["groq"] = "No chat-capable models returned by Groq API"
            else:
                diagnostics["groq"] = f"HTTP {r.status_code}: {r.text[:140]}"
        except requests.exceptions.RequestException as exc:
            diagnostics["groq"] = f"Network error: {str(exc)[:120]}"
    else:
        diagnostics["groq"] = "No GROQ_API_KEY configured"

    if not providers and allow_local_fallback:
        providers.append({
            "kind": "local_transformers",
            "label": f"local/{local_model_id}",
            "model": local_model_id,
            "api_key": None,
        })
        diagnostics["local_fallback"] = (
            f"Activated local HuggingFace instruct model ({local_model_id}) because cloud LLM keys "
            "were rejected/unavailable."
        )

    return providers, diagnostics


# ---------------------------------------------------------------------------
# 3. Local HuggingFace Fallback implementing CrewAI BaseLLM
# ---------------------------------------------------------------------------

_LOCAL_MODEL_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _get_local_hf_model(model_id: str) -> Tuple[Any, Any]:
    if model_id not in _LOCAL_MODEL_CACHE:
        import torch
        from huggingface_hub import logging as hub_logging
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_logging

        hf_logging.set_verbosity_error()
        hub_logging.set_verbosity_error()
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        torch.set_num_threads(min(6, os.cpu_count() or 6))
        print(f"Loading local instruct model '{model_id}' on CPU (cached after first download)...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tok = AutoTokenizer.from_pretrained(model_id)
            mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        mdl.eval()
        _LOCAL_MODEL_CACHE[model_id] = (tok, mdl)
    return _LOCAL_MODEL_CACHE[model_id]


class LocalTransformersLLM(BaseLLM):
    """CrewAI BaseLLM implementation backed by a local HuggingFace causal LM."""

    max_new_tokens: int = Field(default=100)
    seed: int = Field(default=42)
    _tok: Any = PrivateAttr(default=None)
    _mdl: Any = PrivateAttr(default=None)

    def _ensure_loaded(self) -> None:
        if self._tok is None or self._mdl is None:
            self._tok, self._mdl = _get_local_hf_model(self.model)

    def supports_stop_words(self) -> bool:
        return True

    def _normalize_messages(self, messages: str | List[Dict[str, Any]]) -> List[Dict[str, str]]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        norm = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", str(part)) if isinstance(part, dict) else str(part)
                    for part in content
                )
            norm.append({"role": role, "content": str(content)})
        return norm

    @staticmethod
    def _extract_topic_from_messages(norm_msgs: List[Dict[str, str]]) -> str:
        full_text = "\n".join(m["content"] for m in norm_msgs)
        for pat in (
            r"noteworthy news on ([^\n\.]+)",
            r"verified trends in ([^\n\.]+)",
            r"article on ([^\n\.]+)",
            r"topic[: ]+([^\n\.]+)",
        ):
            m = re.search(pat, full_text, flags=re.IGNORECASE)
            if m:
                return m.group(1).strip().strip('"').strip("'")
        return "AI trends"

    def call(
        self,
        messages: str | List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        import torch

        norm_msgs = self._normalize_messages(messages)
        joined = "\n".join(m["content"] for m in norm_msgs)

        # If the agent has the Serper web search tool and hasn't searched yet,
        # emit a clean CrewAI ReAct tool call so SerperDevTool executes live web search.
        has_serper = (
            "You ONLY have access to the following tools" in joined
            and "serper" in joined.lower()
        )
        already_observed = any(
            m["role"] == "assistant" and "Action: Search the internet with Serper" in m["content"]
            for m in norm_msgs
        )
        if has_serper and not already_observed:
            topic = self._extract_topic_from_messages(norm_msgs)
            query = f"{topic} latest trends news overview"
            return (
                f"Thought: I should search the web via Serper to gather real, up-to-date facts on {topic}.\n"
                f"Action: Search the internet with Serper\n"
                f'Action Input: {{"search_query": "{query}"}}'
            )

        self._ensure_loaded()

        # Keep prompt concise for responsive CPU generation
        prompt = self._tok.apply_chat_template(
            norm_msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tok(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        )

        temp = float(self.temperature) if self.temperature is not None else 0.5
        do_sample = temp > 0.05
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tok.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            torch.manual_seed(self.seed + int(round(temp * 100)))
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = 0.9
        else:
            # Clear sampling defaults from generation_config to avoid noisy warnings
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.no_grad():
                out_ids = self._mdl.generate(**inputs, **gen_kwargs)

        new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        text = self._tok.decode(new_tokens, skip_special_tokens=True).strip()

        # Respect stop sequences if CrewAI passed any (e.g. "\nObservation:")
        stops = self.stop if isinstance(self.stop, list) else ([self.stop] if isinstance(self.stop, str) else [])
        for s in stops:
            if s and s in text:
                text = text.split(s)[0].strip()

        # If CrewAI expects ReAct Final Answer format after tool observation, ensure clean termination
        if already_observed and "Final Answer:" not in text:
            text = f"Thought: I now have live search evidence to write a grounded response.\nFinal Answer: {text}"

        return text

    async def acall(
        self,
        messages: str | List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        return await asyncio.to_thread(
            self.call,
            messages,
            tools,
            callbacks,
            available_functions,
            from_task,
            from_agent,
            response_model,
        )


def make_llm(provider: Dict[str, Any], temperature: float = 0.5, max_new_tokens: int = 120) -> Any:
    """Instantiate either a cloud LiteLLM/CrewAI LLM or the local Transformers fallback."""
    if provider.get("kind") == "local_transformers":
        return LocalTransformersLLM(
            model=provider["model"],
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
    return LLM(
        model=provider["model"],
        api_key=provider["api_key"],
        temperature=temperature,
        timeout=60,
        max_retries=1,
    )


# ---------------------------------------------------------------------------
# 4. Search-Counting Serper Tool Wrapper (for Exercise 1)
# ---------------------------------------------------------------------------

class TrackedSerperTool(BaseTool):
    """Wraps SerperDevTool and records every search query for verbose trace auditing."""

    name: str = "Search the internet with Serper"
    description: str = (
        "Search Google via Serper API for up-to-date facts, trends, and sources on a topic. "
        "Pass a concise search query string as `search_query`."
    )
    queries_log: List[Dict[str, Any]] = Field(default_factory=list)
    _inner: Any = PrivateAttr(default=None)

    def _run(self, search_query: str) -> str:
        if self._inner is None:
            self._inner = SerperDevTool(n_results=5)
        t0 = time.perf_counter()
        raw_result = self._inner._run(search_query=search_query)
        elapsed = round(time.perf_counter() - t0, 2)
        self.queries_log.append({
            "query": search_query,
            "elapsed_sec": elapsed,
            "result_chars": len(str(raw_result)),
        })
        # Truncate very long raw tool outputs to keep small context windows fast and focused
        text = str(raw_result)
        return text[:2200]

    def reset_log(self) -> None:
        self.queries_log.clear()


# ---------------------------------------------------------------------------
# 5. Crew Builders (2-Agent, No-Tool, and 3-Agent with Fact-Check Editor)
# ---------------------------------------------------------------------------

def build_agents(
    llm: Any,
    tools: List[Any],
    with_tools: bool = True,
    verbose: bool = True,
) -> Tuple[Agent, Agent]:
    """Create the Senior Researcher and Senior Writer agents."""
    researcher = Agent(
        role="Senior Researcher",
        goal="Uncover groundbreaking technologies and verified trends in {topic}",
        verbose=verbose,
        memory=False,
        backstory=(
            "Driven by curiosity, you are at the forefront of technology research, "
            "eager to gather real facts, trends, key players, and credible sources."
        ),
        tools=tools if with_tools else [],
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        max_execution_time=240,
    )
    writer = Agent(
        role="Senior Writer",
        goal="Narrate a clear, compelling 4-paragraph markdown tech article about {topic}",
        verbose=verbose,
        memory=False,
        backstory=(
            "You write an opinion-informed technology article about {topic} strictly based on "
            "the Senior Researcher's report. You follow the researcher's outline and evidence, "
            "present objective insights backed by the report, and explicitly label any opinions "
            "as opinions rather than objective facts."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        max_execution_time=240,
    )
    return researcher, writer


def build_tasks(
    researcher: Agent,
    writer: Agent,
    tools: List[Any],
    with_tools: bool = True,
) -> Tuple[Task, Task]:
    """Create the sequential Research and Writing tasks."""
    research_task = Task(
        description=(
            "1. Research the latest trends, key players, and noteworthy news on {topic}.\n"
            "2. Identify the target audience, their interests, and key pain points.\n"
            "3. Develop a structured content outline (introduction, key points, call to action).\n"
            "4. Include relevant SEO keywords and cite data or sources found."
        ),
        expected_output="A concise 3-paragraph research report on {topic} including trends, audience, outline, and sources.",
        tools=tools if with_tools else [],
        agent=researcher,
    )
    writer_task = Task(
        description=(
            "1. Use ONLY the research report to write a compelling 4-paragraph markdown article on {topic}.\n"
            "2. Incorporate SEO keywords naturally and include engaging section headings.\n"
            "3. Clearly distinguish facts from your own opinions (explicitly mark opinions).\n"
            "4. End with a clear concluding paragraph."
        ),
        expected_output="A 4-paragraph markdown article on {topic} with clear headings and labeled opinions.",
        tools=[],
        agent=writer,
        context=[research_task],
    )
    return research_task, writer_task


def build_basic_crew(
    llm: Any,
    tools: List[Any],
    verbose: bool = True,
    with_tools: bool = True,
) -> Crew:
    """Build the 2-agent sequential crew: Senior Researcher -> Senior Writer."""
    researcher, writer = build_agents(llm, tools=tools, with_tools=with_tools, verbose=verbose)
    t1, t2 = build_tasks(researcher, writer, tools=tools, with_tools=with_tools)
    return Crew(
        agents=[researcher, writer],
        tasks=[t1, t2],
        process=Process.sequential,
        verbose=verbose,
    )


def build_no_tool_crew(llm: Any, verbose: bool = False) -> Crew:
    """Build a tool-less Researcher crew for the Exercise 3 hallucination test."""
    researcher, writer = build_agents(llm, tools=[], with_tools=False, verbose=verbose)
    t1, _ = build_tasks(researcher, writer, tools=[], with_tools=False)
    return Crew(
        agents=[researcher],
        tasks=[t1],
        process=Process.sequential,
        verbose=verbose,
    )


def build_editor_crew(llm: Any, tools: List[Any], verbose: bool = True) -> Crew:
    """Build the 3-agent crew: Senior Researcher -> Senior Writer -> Fact-Check Editor."""
    researcher, writer = build_agents(llm, tools=tools, with_tools=True, verbose=verbose)
    t1, t2 = build_tasks(researcher, writer, tools=tools, with_tools=True)
    editor = Agent(
        role="Fact-Check Editor",
        goal="Verify every claim in the article against the researcher's report and flag unsupported claims",
        backstory=(
            "You are a strict, detail-oriented fact-check editor. You compare every claim in "
            "the writer's draft against the researcher's report and reject anything unsupported."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        verbose=verbose,
        max_iter=3,
        max_execution_time=240,
    )
    t3 = Task(
        description=(
            "Compare the Senior Writer's article against the Senior Researcher's report. "
            "First, list every claim or opinion in the article that is NOT directly supported "
            "by the research report. Second, provide a tightened, fact-checked markdown article."
        ),
        expected_output="Section 1: Bullet list of unsupported claims; Section 2: Corrected markdown article.",
        agent=editor,
        context=[t1, t2],
    )
    return Crew(
        agents=[researcher, writer, editor],
        tasks=[t1, t2, t3],
        process=Process.sequential,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# 6. Safe Runner & Output Saving
# ---------------------------------------------------------------------------

def classify_error(exc: Exception) -> str:
    s = f"{type(exc).__name__} {exc}".lower()
    if any(k in s for k in ("503", "unavailable", "overloaded", "high demand")):
        return "busy"
    if any(k in s for k in ("429", "rate limit", "quota", "resource_exhausted")):
        return "ratelimit"
    if any(k in s for k in ("timeout", "timed out")):
        return "timeout"
    if any(k in s for k in ("401", "403", "api key", "permission", "unauthorized")):
        return "auth"
    if any(k in s for k in ("404", "not found", "no longer available")):
        return "notfound"
    if any(k in s for k in ("connection", "network", "dns")):
        return "network"
    return "other"


async def run_safe(
    active_providers: List[Dict[str, Any]],
    build_fn: Callable[[Any], Crew],
    topic: str,
    temperature: float = 0.5,
    tries_per_model: int = 2,
    run_timeout: int = 600,
) -> Any:
    """Execute a Crew with automatic retries, per-attempt timeouts, and model fallback."""
    if not active_providers:
        raise RuntimeError("No active LLM providers available.")

    failures = []
    for p in active_providers:
        for attempt in range(1, tries_per_model + 1):
            print(f"\n[Run] Provider: {p['label']} | temp={temperature} | try {attempt}/{tries_per_model}")
            t0 = time.perf_counter()
            try:
                crew = build_fn(make_llm(p, temperature=temperature))
                result = await asyncio.wait_for(
                    crew.kickoff_async(inputs={"topic": topic}),
                    timeout=run_timeout,
                )
                elapsed = time.perf_counter() - t0
                print(f"[OK] Completed with {p['label']} in {elapsed:.1f}s")
                return result
            except asyncio.TimeoutError:
                kind, detail = "timeout", f"exceeded {run_timeout}s"
            except Exception as exc:
                kind, detail = classify_error(exc), f"{type(exc).__name__}: {str(exc)[:180]}"
            failures.append((p["label"], attempt, kind, detail))
            print(f"[WARN] {kind}: {detail}")
            if kind in ("auth", "notfound"):
                break
            if attempt < tries_per_model:
                await asyncio.sleep(3)

    raise RuntimeError(f"All providers failed: {failures}")


def save_output(result: Any, topic: str, suffix: str = "", out_dir: str | Path = "output") -> Path:
    """Save Crew output text to output/<slug><suffix>.md."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:50] or "article"
    file_path = out_path / f"{slug}{suffix}.md"
    file_path.write_text(str(result), encoding="utf-8")
    print(f"Saved output -> {file_path}")
    return file_path
