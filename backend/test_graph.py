
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define shared state
class State(TypedDict):
    name: str
    message: str


# 2. Define nodes
def greet(state: State):
    return {
        "message": f"Hello, {state['name']}!"
    }


def finish(state: State):
    return {
        "message": state["message"] + " Welcome to LangGraph."
    }


# 3. Create graph
graph = StateGraph(State)

# 4. Register nodes
graph.add_node("greet", greet)
graph.add_node("finish", finish)

# 5. Connect nodes
graph.add_edge(START, "greet")
graph.add_edge("greet", "finish")
graph.add_edge("finish", END)

# 6. Compile graph
app = graph.compile()

# 7. Execute graph
result = app.invoke({
    "name": "Vivek",
    "message": ""
})

print(result["message"])
