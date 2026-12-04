from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes import (
    agent_node,
    finalize_node,
    prepare_input_node,
    route_after_agent,
    tools_node,
)
from app.agent.runtime import AgentRuntime
from app.agent.state import AgentState


def build_agent_graph(runtime: AgentRuntime) -> CompiledStateGraph:
    # Wrap node functions so LangGraph 1.x does not inject its own `Runtime` over `runtime`.
    def bind_async(
        fn: Callable[[AgentState, AgentRuntime], Awaitable[dict[str, Any]]],
    ) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
        async def _node(state: AgentState) -> dict[str, Any]:
            return await fn(state, runtime)

        return _node

    def bind_router(
        fn: Callable[[AgentState, AgentRuntime], str],
    ) -> Callable[[AgentState], str]:
        def _route(state: AgentState) -> str:
            return fn(state, runtime)

        return _route

    graph = StateGraph(AgentState)
    graph.add_node("prepare_input", bind_async(prepare_input_node))
    graph.add_node("agent", bind_async(agent_node))
    graph.add_node("tools", bind_async(tools_node))
    graph.add_node("finalize", bind_async(finalize_node))

    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "agent")
    graph.add_conditional_edges(
        "agent",
        bind_router(route_after_agent),
        {"tools": "tools", "finalize": "finalize"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)

    return graph.compile()
