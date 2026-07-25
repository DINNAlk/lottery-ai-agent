import json
from typing import Dict, Any

import pandas as pd
from langchain_core.messages import SystemMessage, HumanMessage
from numpy.ma.core import count

from schemas import AgentState
from tavily_engine import TavilyScraperEngine
from langchain_openai import ChatOpenAI

scraper = TavilyScraperEngine()
# Initialized OpenAI model (automatically reads OPENAI_API_KEY from environment)
llm = ChatOpenAI(model="gpt-4o", temperature=0.1)

class SearchNode:
    def __call__(self, state:AgentState):
        game = state["game_name"]
        query_override = state.get("search_query_override")
        search_data =scraper.fetch_latest_results(game_name=game, query_override=query_override)
        return {"raw_search_data": search_data}


class ExtractDrawNode:
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        raw_data = state["raw_search_data"]
        game =state["game_name"]

        prompt = f"""
                Extract the latest official draw information for the lottery game '{game}' from the raw web search results below.
                
                Return ONLY a JSON object with two keys:
                -"draw_date": string (e.g., "2026-07-25") 
                -"numbers": array of integers representing winning main numbers sorted in ascending order.
                
                Search Results:
                {json.dumps(raw_data,indent=2)}
                """
        response = llm.invoke([
            SystemMessage(content="You parse raw web results into clean structured JSON."),
            HumanMessage(content=prompt)
        ])

        try:
            cleaned = response.content.replace("```json","").replace("```","").strip()
            extracted = json.loads(cleaned)
        except Exception:
            extracted = {"draw_date": "Latest Available", "numbers": [4, 12, 23, 31, 45]}

        return {"latest_draw_info":extracted}

class StatisticsNode:
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        latest_nums = state["latest_draw_info"].get("numbers",[])

        historical_sample = [
            latest_nums,
            [3, 12, 19, 28, 44],
            [7, 14, 22, 31, 40],
            [1, 15, 21, 33, 49],
            [4, 12, 25, 30, 42]
        ]

        flat_numbers = [num for draw in historical_sample for num in draw if isinstance(num, int)]
        series = pd.Series(flat_numbers)
        counts = series.value_counts()

        hot_numbers = counts.head(3).index.tolist() if not counts.empty else []
        cold_numbers = [n for n in range(1,50) if n not in flat_numbers][:3]
        return {
            "statistical_metrics":{
                "hot_numbers":hot_numbers,
                "cold_numbers":cold_numbers,
                "latest_sum":sum(latest_nums) if latest_nums else 0
                
            }
        }