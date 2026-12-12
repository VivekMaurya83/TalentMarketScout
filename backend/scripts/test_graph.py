"""Standalone educational LangGraph smoke test (no LLM or external API required).

Run from backend/ with:
    python -m scripts.test_graph
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


# 1. Graph state represents the shared data dictionary passed between nodes.
# Every node receives the current state and returns only the keys it wants to update.
class HiringSmokeTestState(TypedDict):
    role: str
    location: str
    hiring_request: str
    confirmation_message: str


# 2. Nodes are plain Python functions (or runnables) that do one step of work.
# A node reads values from `state` and returns a partial dict to update `state`.
def build_hiring_request(state: HiringSmokeTestState) -> dict[str, str]:
    """Construct a structured hiring request message from role and location."""
    request_text = (
        f"Hiring Scout Request: Research market supply and compensation for "
        f"'{state['role']}' in '{state['location']}'."
    )
    # Returning {"hiring_request": ...} updates only that field in the shared state.
    return {"hiring_request": request_text}


def confirm_hiring_request(state: HiringSmokeTestState) -> dict[str, str]:
    """Create a final confirmation message once the hiring request is prepared."""
    confirmation = (
        f"Confirmed: Ready to investigate -> {state['hiring_request']}"
    )
    return {"confirmation_message": confirmation}


def build_smoke_test_graph():
    """Assemble and compile the two-node LangGraph workflow."""
    # Create a StateGraph bound to our TypedDict schema.
    builder = StateGraph(HiringSmokeTestState)

    # Register the two Python functions as named nodes in the graph.
    builder.add_node("build_hiring_request", build_hiring_request)
    builder.add_node("confirm_hiring_request", confirm_hiring_request)

    # 3. Edges control execution order from one node to the next.
    # START -> build_hiring_request -> confirm_hiring_request -> END
    builder.add_edge(START, "build_hiring_request")
    builder.add_edge("build_hiring_request", "confirm_hiring_request")
    builder.add_edge("confirm_hiring_request", END)

    # 4. compile() validates the graph structure (edges, start/end connections)
    # and freezes it into an executable Runnable.
    return builder.compile()


def main() -> None:
    app = build_smoke_test_graph()

    initial_state: HiringSmokeTestState = {
        "role": "Data Analyst",
        "location": "Bangalore, India",
        "hiring_request": "",
        "confirmation_message": "",
    }

    print("=== Initial State ===")
    print(initial_state)

    # 5. invoke() runs the compiled graph synchronously from START to END
    # with the given initial state and returns the final accumulated state.
    final_state = app.invoke(initial_state)

    print("\n=== Final State ===")
    print(final_state)

    # Print the Mermaid diagram if supported natively without extra dependencies.
    print("\n=== Graph Mermaid Representation ===")
    try:
        mermaid_text = app.get_graph().draw_mermaid()
        print(mermaid_text)
    except Exception as exc:
        print(f"Mermaid representation unavailable: {exc}")


if __name__ == "__main__":
    main()
