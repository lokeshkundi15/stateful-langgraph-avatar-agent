# P6: Stateful Travel Bot & AI Digital Avatar Agent with Persistent Memory

A production-grade, graph-based autonomous **ReAct Agent** architecture constructed using **LangGraph**, **OpenRouter (Auto Routing Models)**, and **SerpAPI** for dynamic internet crawling. This system features persistent conversation tracking powered by `MemorySaver` checkpointers and introduces an external asynchronous AI video generation layer utilizing the **D-ID Interactive Digital Avatar API**.

## 🚀 Key Technological Pillars
- **LangGraph State Machine Execution:** Replaced deprecated linear sequence execution loops with robust cyclic state graphs (`create_react_agent`), ensuring seamless multi-step tool transitions.
- **Asynchronous Video Polling Layer:** Integrates a thread-isolated polling pipeline for dynamic text-to-avatar generation over Basic Authentication protocols.
- **Stateful Memory Saver Checkpointing:** Implements localized per-thread tracking state (`thread_id`), allowing the agent to optimize historical chat summaries without token overflow.
- **Live Analytical Execution Stream:** Streamlit UI framework maps out the distinct `Thought -> Action -> Observation -> Final Answer` execution intervals in real-time.

## 🛠️ System Stack
- **AI Graph Core:** LangGraph Framework
- **Model Router Backend:** OpenAI Client & OpenRouter Integration
- **Persistent Memory:** MemorySaver Checkpointer Engine
- **Search Tooling Architecture:** SerpAPI Client Wrapper
- **Avatar Engine:** D-ID Talks API Platform
- **Presentation UI:** Streamlit Web Server

## 🏃 Deployment Steps
1. Configure your localized environment tokens in `.env`:
   ```env
   OPENROUTER_API_KEY=your_openrouter_key
   SERPAPI_API_KEY=your_google_serp_key
   DID_API_KEY=your_did_avatar_key