import operator
from typing import Annotated, TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# --- 1. Define State ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]

# Initialize Qwen 2.5 7B
llm = ChatOllama(model="qwen2.5:7b", temperature=0)

# --- 2. Define specialized Agent Nodes ---
def researcher(state: AgentState):
    print("\n[RESEARCHER]: Searching for technical specs...")
    # Simulated technical research
    content = "RESEARCH_DATA: Qwen 2.5 7B has 7.6B parameters and a 128k context window."
    return {"messages": [HumanMessage(content=content, name="Researcher")]}

def writer(state: AgentState):
    print("\n[WRITER]: Synthesizing research into a summary...")
    research_msg = state["messages"][-1].content
    summary = f"SUMMARY: Qwen 2.5 7B is a state-of-the-art local LLM. Details: {research_msg}"
    return {"messages": [HumanMessage(content=summary, name="Writer")]}

# --- 3. Fixed Supervisor / Router Logic ---
def supervisor_router(state: AgentState):
    last_msg = state["messages"][-1].content
    
    # Check if we just finished a summary
    if "SUMMARY:" in last_msg:
        print("--> SUPERVISOR: Summary complete. Routing to END.")
        return "finish"
    
    # Check if we just finished research
    elif "RESEARCH_DATA:" in last_msg:
        print("--> SUPERVISOR: Research found. Routing to WRITER.")
        return "writer"
    
    # If it's the start or something else, go to researcher
    print("--> SUPERVISOR: Routing to RESEARCHER.")
    return "researcher"

# --- 4. Build the Graph ---
builder = StateGraph(AgentState)

builder.add_node("researcher", researcher)
builder.add_node("writer", writer)

builder.set_entry_point("researcher")

# CRITICAL: Mapping the router output to actual node names
# This prevents the KeyError by ensuring every possible return string is handled
routing_map = {
    "writer": "writer",
    "researcher": "researcher",
    "finish": END
}

builder.add_conditional_edges("researcher", supervisor_router, routing_map)
builder.add_conditional_edges("writer", supervisor_router, routing_map)

# --- 5. Compile with Memory ---
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# --- 6. Execution ---
if __name__ == "__main__":
    user_query = input("Enter your research request: ")
    print(f"\n--- Starting Multi-Agent Coordination ---")
    print(f"USER PROMPT: {user_query}")
    
    # thread_id allows the MemorySaver to persist state
    config = {"configurable": {"thread_id": "lab7_final_run"}}
    initial_input = {"messages": [HumanMessage(content=user_query)]}

    for event in graph.stream(initial_input, config):
        for value in event.values():
            if "messages" in value:
                print(f"OUT: {value['messages'][-1].content}")

    print(f"\n--- Coordination Complete ---")
    
    # Print the Mermaid syntax for your deliverable
    print("\n--- Copy this into Mermaid Live Editor (https://mermaid.live/) ---")
    print(graph.get_graph().draw_mermaid())