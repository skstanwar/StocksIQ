"""
LangGraph prediction workflow — the central orchestration graph.
Node names use _agent suffix to avoid collision with StockAnalysisState keys.
"""

from __future__ import annotations

from typing import Any, Dict, Literal

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.fundamental_agent import fundamental_node
from app.agents.investment_thesis_agent import investment_thesis_node
from app.agents.macro_agent import macro_node
from app.agents.market_data_agent import market_data_node
from app.agents.news_agent import news_node
from app.agents.prediction_agent import prediction_node
from app.agents.risk_agent import risk_node
from app.agents.sentiment_agent import sentiment_node
from app.agents.supervisor_agent import supervisor_node
from app.agents.technical_analysis_agent import technical_analysis_node
from app.models.state_models import StockAnalysisState

logger = structlog.get_logger(__name__)

# ── Node name constants (avoids typos and conflicts) ─────────────────────────
NODE_SUPERVISOR          = "supervisor_agent"
NODE_MARKET_DATA         = "market_data_agent"    # ← was "market_data" (conflict ❌)
NODE_NEWS                = "news_agent"
NODE_SENTIMENT           = "sentiment_agent"
NODE_TECHNICAL           = "technical_agent"
NODE_FUNDAMENTAL         = "fundamental_agent"
NODE_MACRO               = "macro_agent"
NODE_PREDICTION          = "prediction_agent"     # ← was "prediction"  (conflict ❌)
NODE_RISK                = "risk_agent"
NODE_THESIS              = "thesis_agent"         # ← was "investment_thesis" (conflict ❌)


def should_continue_after_supervisor(
    state: StockAnalysisState,
) -> Literal["market_data_agent", "__end__"]:
    """Abort workflow early if supervisor detected an invalid ticker."""
    if state.get("error"):
        logger.warning(
            "workflow.abort",
            reason="supervisor_error",
            error=state.get("error"),
        )
        return "__end__"
    return NODE_MARKET_DATA


def should_continue_after_market_data(
    state: StockAnalysisState,
) -> Literal["news_agent", "__end__"]:
    """Abort workflow early if market data could not be fetched."""
    if state.get("error_agent") == "market_data":
        return "__end__"
    return NODE_NEWS


def build_workflow() -> CompiledStateGraph:
    """
    Construct and compile the stock analysis LangGraph StateGraph.

    Node naming convention: all nodes use _agent suffix.
    This avoids ValueError when node names match StockAnalysisState field names.

    Workflow:
        START
          → supervisor_agent
          → market_data_agent
          → news_agent
          → sentiment_agent
          → technical_agent
          → fundamental_agent
          → macro_agent
          → prediction_agent
          → risk_agent
          → thesis_agent
        → END
    """
    graph = StateGraph(StockAnalysisState)

    # ── Register nodes ────────────────────────────────────────────────────────
    graph.add_node(NODE_SUPERVISOR,   supervisor_node)
    graph.add_node(NODE_MARKET_DATA,  market_data_node)
    graph.add_node(NODE_NEWS,         news_node)
    graph.add_node(NODE_SENTIMENT,    sentiment_node)
    graph.add_node(NODE_TECHNICAL,    technical_analysis_node)
    graph.add_node(NODE_FUNDAMENTAL,  fundamental_node)
    graph.add_node(NODE_MACRO,        macro_node)
    graph.add_node(NODE_PREDICTION,   prediction_node)
    graph.add_node(NODE_RISK,         risk_node)
    graph.add_node(NODE_THESIS,       investment_thesis_node)

    # ── Entry point ───────────────────────────────────────────────────────────
    graph.add_edge(START, NODE_SUPERVISOR)

    # ── Conditional: abort if ticker is invalid ───────────────────────────────
    graph.add_conditional_edges(
        NODE_SUPERVISOR,
        should_continue_after_supervisor,
        {
            NODE_MARKET_DATA: NODE_MARKET_DATA,
            "__end__": END,
        },
    )

    # ── Conditional: abort if market data fails ───────────────────────────────
    graph.add_conditional_edges(
        NODE_MARKET_DATA,
        should_continue_after_market_data,
        {
            NODE_NEWS: NODE_NEWS,
            "__end__": END,
        },
    )

    # ── Sequential pipeline ───────────────────────────────────────────────────
    graph.add_edge(NODE_NEWS,         NODE_SENTIMENT)
    graph.add_edge(NODE_SENTIMENT,    NODE_TECHNICAL)
    graph.add_edge(NODE_TECHNICAL,    NODE_FUNDAMENTAL)
    graph.add_edge(NODE_FUNDAMENTAL,  NODE_MACRO)
    graph.add_edge(NODE_MACRO,        NODE_PREDICTION)
    graph.add_edge(NODE_PREDICTION,   NODE_RISK)
    graph.add_edge(NODE_RISK,         NODE_THESIS)
    graph.add_edge(NODE_THESIS,       END)

    compiled = graph.compile()

    logger.info(
        "workflow.compiled",
        nodes=[
            NODE_SUPERVISOR, NODE_MARKET_DATA, NODE_NEWS,
            NODE_SENTIMENT, NODE_TECHNICAL, NODE_FUNDAMENTAL,
            NODE_MACRO, NODE_PREDICTION, NODE_RISK, NODE_THESIS,
        ],
    )
    return compiled


# ── Lazy initialization — built once at first use, not at import time ─────────
_prediction_graph: CompiledStateGraph | None = None


def get_prediction_graph() -> CompiledStateGraph:
    """Return the compiled graph, building it only once (lazy singleton)."""
    global _prediction_graph
    if _prediction_graph is None:
        _prediction_graph = build_workflow()
    return _prediction_graph


async def run_prediction(
    ticker: str,
    request_id: str,
    user_id: str | None = None,
) -> Dict[str, Any]:
    """
    Execute the full prediction workflow for a given ticker.

    Args:
        ticker:     Validated stock symbol (e.g. "AAPL")
        request_id: Unique request identifier
        user_id:    Optional user identifier for audit logging

    Returns:
        Final state dict containing all agent outputs and investment thesis
    """
    initial_state: StockAnalysisState = {
        "ticker": ticker.upper(),
        "request_id": request_id,
        "user_id": user_id,
        "workflow_status": "pending",
        "completed_agents": [],
        "data_sources": [],
        "error": None,
        "error_agent": None,
    }

    logger.info("workflow.started", ticker=ticker, request_id=request_id)

    try:
        graph = get_prediction_graph()
        final_state = await graph.ainvoke(
            initial_state,
            config={"run_name": f"stock-prediction-{ticker}-{request_id}"},
        )
        logger.info(
            "workflow.completed",
            ticker=ticker,
            request_id=request_id,
            status=final_state.get("workflow_status"),
            agents=final_state.get("completed_agents"),
        )
        return dict(final_state)

    except Exception as exc:
        logger.error(
            "workflow.exception",
            ticker=ticker,
            request_id=request_id,
            error=str(exc),
        )
        raise