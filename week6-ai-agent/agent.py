
from langchain_ollama import ChatOllama

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from tools import tools


# STEP 1: INITIALIZE LLM

llm = ChatOllama(
    model="llama3.1",
    temperature=0
)


# STEP 2: BIND TOOLS

llm_with_tools = llm.bind_tools(tools)


# STEP 3: AGENT NODE

def agent_node(state: MessagesState):

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }


# STEP 4: TOOL NODE

tool_node = ToolNode(tools)


# STEP 5: CREATE GRAPH

builder = StateGraph(MessagesState)


# ADD NODES

builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)


# ADD EDGES

builder.add_edge(START, "agent")


# DECIDE WHETHER TO CALL TOOL OR END

builder.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)


# RETURN TO AGENT AFTER TOOL EXECUTION

builder.add_edge("tools", "agent")


# COMPILE GRAPH

graph = builder.compile()
