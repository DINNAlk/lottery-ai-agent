from typing import Optional, List, TypedDict, Dict, Any

from pydantic import BaseModel, Field

# --- FastAPI Response & Request Schemas ---
class PredictionRequest(BaseModel):
    game_name: str = Field(...,example="Powerball", description="Name of the lottery game")
    search_query_override : Optional[str] = Field(None,description="Optional custom search query for Tavily")

class CandidateTicket(BaseModel):
    ticket_number : int
    numbers: List[int]
    odd_even_ratio : str
    sum_total : int

class PredictionResponse(BaseModel):
    game_name: str
    draw_date: str
    latest_winning_numbers: List[int]
    hot_numbers: List[int]
    cold_numbers: List[int]
    candidate_tickets: List[CandidateTicket]
    explanation: str

# --- LangGraph Global State ---
class AgentState(TypedDict):
    game_name : str
    search_query_override: Optional[str]
    raw_search_data:List[Dict[str,Any]]
    latest_draw_info: Dict[str,Any]
    statistical_metrics:Dict[str,Any]
    candidate_tickets:List[Dict[str,Any]]
    final_explanation:str