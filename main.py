# main.py
import os
from dotenv import load_dotenv

# Load environment variables from .env file BEFORE any engine initialization
load_dotenv()

from fastapi import FastAPI, HTTPException
from schemas import PredictionRequest, PredictionResponse
from agent import LotteryAgentGraph

app = FastAPI(
    title="Lottery Winner AI Agent API",
    description="Agentic lottery workflow using Tavily Search, LangGraph, OpenAI, and FastAPI",
    version="1.0.0"
)

# Instantiate compiled agent graph (will use OPENAI_API_KEY & TAVILY_API_KEY from .env)
agent = LotteryAgentGraph()


@app.get("/")
def health_check():
    return {"status": "online", "system": "Lottery AI Agent Core"}


@app.post("/predict", response_model=PredictionResponse)
def get_lottery_prediction(request: PredictionRequest):
    try:
        state_result = agent.run(
            game_name=request.game_name,
            search_query_override=request.search_query_override
        )

        return PredictionResponse(
            game_name=state_result["game_name"],
            draw_date=state_result["latest_draw_info"].get("draw_date", "N/A"),
            latest_winning_numbers=state_result["latest_draw_info"].get("numbers", []),
            hot_numbers=state_result["statistical_metrics"].get("hot_numbers", []),
            cold_numbers=state_result["statistical_metrics"].get("cold_numbers", []),
            candidate_tickets=state_result["candidate_tickets"],
            explanation=state_result["final_explanation"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    # ✅ FIXED: Use raw IP "127.0.0.1" or "0.0.0.0"
    uvicorn.run(app, host="127.0.0.1", port=8000)