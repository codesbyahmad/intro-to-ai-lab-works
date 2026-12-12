# Laboratory 10 Report — Agentic AI Multi-Agent System with CrewAI

## 1. Agent vs. Single LLM Call (Assignment 1)
1. A single LLM call is stateless and one-shot, relying solely on frozen pretraining weights.
2. A CrewAI agent pairs an LLM with a role, goal, backstory, tools, and an iterative reasoning loop.
3. External tools like Serper web search ground agent responses in live, verifiable evidence.
4. Multi-agent crews split research, writing, and verification across specialized agents in sequence.
5. Verbose execution traces make tool usage, intermediate reasoning, and factual grounding auditable.

## 2. Crew Architecture (Assignment 2)
![Crew Architecture Diagram](output/crew_diagram.png)

## 3. API Keys & Runtime Diagnostics (Assignment 3)
- API keys are loaded strictly from `filess/.env` (excluded via `.gitignore`) or Colab Secrets; template variables are documented in `filess/.env.example`.
- **Serper Web Search:** `OK` (Valid (HTTP 200, 10 organic results returned))
- **Gemini API:** `Unavailable (status=403): {   "error": {     "code": 403,     "message": "The Gemini API free tier is not available for this project. To use the Gemini API, please se`
- **Groq API:** `Network error: HTTPSConnectionPool(host='api.groq.com', port=443): Max retries exceeded with url: /openai/v1/models (Caused by NameReso`
- **Active Execution LLM:** `local/Qwen/Qwen2.5-0.5B-Instruct`

## 4. Main Crew & Search Trace Audit (Exercise 1 / Assignment 4)
- **Topic:** `Gold price`
- **Saved Output:** `output/gold_price.md`
- **Live Serper Searches Made:** `1` (unique: `1`, redundant duplicates: `0`)

## 5. Temperature 0.0 vs. 1.0 Comparison (Exercise 2 / Assignment 5)
- **Topic:** `manus ai vs v0.app`
- **Vocabulary Jaccard Overlap:** `0.173`

| Setting | Words | Unique Words | Lexical Diversity (TTR) | Paragraphs | Opinion Markers |
|---|---:|---:|---:|---:|---:|
| Temperature 0.0 | 99 | 82 | 0.8283 | 2 | 0 |
| Temperature 1.0 | 104 | 81 | 0.7788 | 4 | 0 |

![Temperature Comparison](output/temp_comparison.png)

## 6. No-Tool Hallucination Test (Exercise 3)
- Saved in `output/manus_ai_vs_v0_app_notool.md`. Removing `SerperDevTool` forces the Researcher to rely on parametric memory, risking fabricated citations, dates, and comparisons for fast-moving AI tools.

## 7. Three-Agent Crew with Fact-Check Editor (Exercise 4 / Extra)
- Saved in `output/manus_ai_vs_v0_app_edited.md`. The `Fact-Check Editor` receives both the Researcher's report (`t1`) and the Writer's draft (`t2`), flags unsupported claims/opinions, and outputs a tightened, grounded Markdown article.
