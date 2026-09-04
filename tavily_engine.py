import os
from typing import List, Dict, Any

from tavily import TavilyClient

class TavilyScraperEngine:
    def __init__(self):
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("Missing TAVILY KEY in environment or .env file")
        self.client = TavilyClient(api_key=api_key)

    def fetch_latest_results(self,game_name:str,query_override:str = None)->List[Dict[str, Any]]:
        query = query_override or f"latest {game_name} winning numbers draw results today"
        print(f"[Tavily Engine] Scraping live results for query: '{query}'...")

        response =self.client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_answer=True
        )

        results = response.get("results",[])
        if response.get("answer"):
            results.insert(0,{
                "title" : "Tavily AI Extracted Summary",
                "content": response["answer"],
                "url": "https://tavily.com"
            })
        return results