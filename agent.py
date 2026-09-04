from langgraph.graph import StateGraph, END

from nodes import SearchNode, StatisticsNode, GenerateCandidateNode, ExplainNode, ExtractDrawNode
from schemas import AgentState

class LotteryAgentGraph:
    def __init__(self):
        self.graph = self._build_graph()

    def _build_graph(self)-> StateGraph:
        workflow = StateGraph(AgentState)
        workflow.add_node("web_search", SearchNode())
        workflow.add_node("extract_draw", ExtractDrawNode())
        workflow.add_node("compute_stats", StatisticsNode())
        workflow.add_node("generate_candidates", GenerateCandidateNode())
        workflow.add_node("explain", ExplainNode())

        workflow.set_entry_point("web_search")
        workflow.add_edge("web_search", "extract_draw")
        workflow.add_edge("extract_draw", "compute_stats")
        workflow.add_edge("compute_stats", "generate_candidates")
        workflow.add_edge("generate_candidates", "explain")
        workflow.add_edge("explain", END)

        return workflow.compile()

    def run(self, game_name: str, search_query_override: str = None) -> dict:
        initial_state: AgentState = {
            "game_name": game_name,
            "search_query_override": search_query_override,
            "raw_search_data": [],
            "latest_draw_info": {},
            "statistical_metrics": {},
            "candidate_tickets": [],
            "final_explanation": ""
        }
        return self.graph.invoke(initial_state)