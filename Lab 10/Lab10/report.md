# Laboratory 10 Report — Agentic AI Multi-Agent System with CrewAI

## 1. Agent vs. Single LLM Call (Assignment 1)
1. A single LLM call is stateless and one-shot, relying solely on frozen pretraining weights.
2. A CrewAI agent pairs an LLM with a role, goal, backstory, tools, and an iterative reasoning loop.
3. External tools like Serper web search ground agent responses in live, verifiable evidence.
4. Multi-agent crews split research, writing, and verification across specialized agents in sequence.
5. Execution traces make tool usage, intermediate reasoning, and factual grounding auditable.

## 2. Crew Architecture (Assignment 2)
![Crew Architecture Diagram](output/crew_diagram.png)

## 3. API Keys & Runtime Diagnostics (Assignment 3)
- API keys load strictly from `filess/.env` or Colab Secrets (`filess/.env.example` documents variables).
- **Serper Web Search:** `UNAVAILABLE` (SERPER_API_KEY missing)
- **Gemini API:** `No GOOGLE_API_KEY / GEMINI_API_KEY configured`
- **Groq API:** `No GROQ_API_KEY configured`
- **Active Execution LLM:** `local/Qwen/Qwen2.5-0.5B-Instruct`

## 4. Main Crew & Search Trace Audit (Exercise 1 / Assignment 4)
- **Topic:** `Gold price` | **Saved Output:** `output/gold_price.md`
- **Live Serper Searches Made:** `0` (unique: `0`, redundant: `0`)

## 5. Temperature 0.0 vs. 1.0 Comparison (Exercise 2 / Assignment 5)
- **Topic:** `manus ai vs v0.app` | **Vocabulary Jaccard Overlap:** `0.165`

| Setting | Words | Unique Words | Lexical Diversity (TTR) | Paragraphs | Opinion Markers |
|---|---:|---:|---:|---:|---:|
| Temperature 0.0 | 90 | 72 | 0.8 | 3 | 0 |
| Temperature 1.0 | 89 | 62 | 0.6966 | 6 | 0 |

![Temperature Comparison](output/temp_comparison.png)

## 6. No-Tool Hallucination Test (Exercise 3)
- Saved in `output/manus_ai_vs_v0_app_notool.md`. Removing `SerperDevTool` forces reliance on parametric memory, risking fabricated details for fast-moving AI tools.

## 7. Three-Agent Crew with Fact-Check Editor (Exercise 4 / Extra)
- Saved in `output/manus_ai_vs_v0_app_edited.md`. The `Fact-Check Editor` audits the Writer's draft against the Researcher's report (`context=[t1, t2]`) and returns a revised Markdown article.
