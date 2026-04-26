# LangGraph Multi-Agent Supervisor System

## Overview
A local multi-agent system built using LangGraph and Qwen 2.5 7B (via Ollama). The architecture utilizes a Supervisor routing pattern to coordinate specialized agents (Researcher and Writer) with state persistence (memory) and conditional logic loops.

## Deliverables Included
* **Architecture Graph:** See `architecture.png` for the node/edge routing flow.
* **Execution Log:** See `run_log.txt` demonstrating agent collaboration and supervisor routing.
* **Source Code:** `main.py` contains the implementation.

## Technical Architecture
* **LLM Engine:** Local Qwen 2.5 7B (Ollama)
* **Framework:** LangGraph / LangChain
* **State Management:** `MemorySaver` with `thread_id` persistence.
* **Nodes:** * `Researcher`: Retrieves technical data.
  * `Writer`: Synthesizes data into summaries.
* **Edges:** Conditional edges driven by a `supervisor_router` evaluating agent message tags (`RESEARCH_DATA:`, `SUMMARY:`).

## Setup & Execution
1. Install requirements: `pip install -r requirements.txt`
2. Ensure Ollama is running with the model: `ollama run qwen2.5:7b`
3. Execute the graph: `python main.py`