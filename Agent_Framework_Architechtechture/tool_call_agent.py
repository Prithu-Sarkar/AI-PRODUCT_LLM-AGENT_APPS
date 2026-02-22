"""
05 - Tool Calls (Function Calling)
Demonstrates structured tool/function calling with parallel execution.
Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
import math
import random
from datetime import datetime, timezone
from openai import OpenAI
from groq import Groq


# ── Tool Definitions ──────────────────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'London'"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. 'sqrt(144) + 2^3'"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker, e.g. AAPL"},
                },
                "required": ["ticker"],
            },
        },
    },
]


# ── Tool Implementations (Mock) ───────────────────────────────────────────────
def get_weather(city: str, unit: str = "celsius") -> dict:
    temp = random.randint(10, 35)
    if unit == "fahrenheit":
        temp = temp * 9 // 5 + 32
    return {
        "city": city,
        "temperature": temp,
        "unit": unit,
        "condition": random.choice(["Sunny", "Cloudy", "Rainy", "Windy"]),
        "humidity": f"{random.randint(40, 90)}%",
    }


def calculate(expression: str) -> dict:
    try:
        safe_env = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        safe_env["__builtins__"] = {}
        result = eval(expression, safe_env)
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": str(e)}


def search_web(query: str, max_results: int = 3) -> dict:
    # Mock search results
    return {
        "query": query,
        "results": [
            {"title": f"Result {i+1} for '{query}'", "url": f"https://example.com/{i+1}", "snippet": f"Snippet about {query}..."}
            for i in range(max_results)
        ],
    }


def get_stock_price(ticker: str) -> dict:
    prices = {"AAPL": 182.50, "GOOGL": 140.20, "MSFT": 375.80, "TSLA": 250.10}
    price = prices.get(ticker.upper(), random.uniform(10, 500))
    return {"ticker": ticker.upper(), "price": round(price, 2), "currency": "USD", "timestamp": datetime.now(timezone.utc).isoformat()}


# ── Tool Router ───────────────────────────────────────────────────────────────
TOOL_MAP = {
    "get_weather": get_weather,
    "calculate": calculate,
    "search_web": search_web,
    "get_stock_price": get_stock_price,
}


def execute_tool(name: str, args: dict) -> str:
    if name not in TOOL_MAP:
        return json.dumps({"error": f"Unknown tool: {name}"})
    result = TOOL_MAP[name](**args)
    return json.dumps(result)


# ── Tool-Calling Agent ────────────────────────────────────────────────────────
class ToolAgent:
    def __init__(self, provider: str = "openai"):
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model = "llama-3.3-70b-versatile"

    def run(self, user_message: str) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Use tools when needed."},
            {"role": "user", "content": user_message},
        ]

        while True:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                return msg.content

            messages.append(msg)

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                print(f"  🔧 Tool: {fn_name}({fn_args})")
                result = execute_tool(fn_name, fn_args)
                print(f"  ✅ Result: {result[:100]}...")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = ToolAgent(provider=args.provider)
    print(f"🔧 Tool Call Agent  |  provider={args.provider}\n")

    queries = [
        "What's the weather in Paris and Tokyo? Also what's the stock price for AAPL?",
        "Calculate sqrt(256) + 2^10 and tell me the weather in London.",
    ]
    for q in queries:
        print(f"\nUser : {q}")
        print(f"Agent: {agent.run(q)}")
        print("-" * 60)
