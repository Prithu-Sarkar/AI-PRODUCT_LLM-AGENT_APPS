import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.models.groq import Groq
from agno.tools.e2b import E2BTools
from agno.tools.firecrawl import FirecrawlTools

st.set_page_config(
    page_title="Comprehensive Financial Agents",
    page_icon="💰",
    layout="wide",
)

st.title("💰 Comprehensive Financial Agents")
st.caption("A Streamlit app featuring multiple financial agents powered by Agno, OpenAI/Groq, E2B, and Firecrawl.")

# --- Sidebar for API Keys ---
with st.sidebar:
    st.header("🔑 API Keys")
    st.write("All keys stay local in your browser session.")
    openai_api_key = st.text_input(
        "OpenAI API Key (optional)", type="password", key="openai_api_key",
        help="Create one at https://platform.openai.com/api-keys"
    )
    groq_api_key = st.text_input(
        "Groq API Key (optional)", type="password", key="groq_api_key",
        help="Create one at https://console.groq.com/keys"
    )
    firecrawl_api_key = st.text_input(
        "Firecrawl API Key", type="password", key="firecrawl_api_key",
        help="Create one at https://www.firecrawl.dev/app/api-keys"
    )
    e2b_api_key = st.text_input(
        "E2B API Key", type="password", key="e2b_api_key",
        help="Create one at https://e2b.dev"
    )
    st.markdown("---")
    st.caption("E2B enables code execution; Firecrawl enables real-time search.")

# --- Agent Initialization ---
@st.cache_resource(show_spinner=False)
def get_llm_model(openai_key: str, groq_key: str):
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
        return OpenAIChat(id="gpt-4o", api_key=openai_key)
    elif groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        return Groq(id="llama3-8b-8192")
    return None

@st.cache_resource(show_spinner=False)
def get_agent(name: str, instructions: List[str], openai_key: str, groq_key: str, firecrawl_key: str, e2b_key: str) -> Optional[Agent]:
    llm_model = get_llm_model(openai_key, groq_key)
    if not llm_model or not firecrawl_key or not e2b_key:
        return None

    os.environ["FIRECRAWL_API_KEY"] = firecrawl_key
    os.environ["E2B_API_KEY"] = e2b_key

    return Agent(
        name=name,
        model=llm_model,
        tools=[
            E2BTools(timeout=180),
            FirecrawlTools(
                api_key=firecrawl_key,
                enable_search=True, enable_crawl=True, enable_scrape=False,
                search_params={"limit": 5, "lang": "en"}
            ),
        ],
        instructions=instructions,
        markdown=True,
    )

# --- Select Agent Type ---
agent_type = st.selectbox(
    "Select a Financial Agent:",
    ["General Financial Agent", "SIP Investor Agent", "Share Market Agent"]
)

# --- Input Forms for Each Agent ---
with st.form(key='financial_agent_form'):
    st.subheader(f"Configure {agent_type}")

    user_input = st.text_area("Your financial query or scenario:", height=150)

    if agent_type == "General Financial Agent":
        col1, col2 = st.columns(2)
        with col1:
            income = st.number_input("Monthly Income", min_value=0.0, value=5000.0, step=100.0)
            expenses = st.number_input("Monthly Expenses", min_value=0.0, value=3000.0, step=100.0)
            current_savings = st.number_input("Current Savings", min_value=0.0, value=10000.0, step=500.0)
        with col2:
            debt = st.number_input("Total Debt", min_value=0.0, value=5000.0, step=500.0)
            investment_horizon = st.slider("Investment Horizon (Years)", min_value=1, max_value=30, value=5)
            risk_tolerance = st.select_slider("Risk Tolerance", options=["Low", "Medium", "High"], value="Medium")
        context_json = {
            "income": income,
            "expenses": expenses,
            "current_savings": current_savings,
            "debt": debt,
            "investment_horizon_years": investment_horizon,
            "risk_tolerance": risk_tolerance,
            "query": user_input
        }
        instructions = [
            "You are a General Financial Advisor. Analyze the user's financial context (income, expenses, savings, debt, investment horizon, risk tolerance) and their query.",
            "Provide comprehensive advice on budgeting, debt management, saving strategies, and general investment principles.",
            "Use real-time search (Firecrawl) for current economic trends or general financial product information if relevant.",
            "Use E2B tools to perform any necessary calculations (e.g., net income, savings rate, simple interest calculations)."]

    elif agent_type == "SIP Investor Agent":
        col1, col2 = st.columns(2)
        with col1:
            monthly_sip = st.number_input("Monthly SIP Amount", min_value=100.0, value=5000.0, step=100.0)
            sip_horizon = st.slider("SIP Investment Horizon (Years)", min_value=1, max_value=40, value=10)
            expected_return_rate = st.number_input("Expected Annual Return Rate (%)", min_value=0.0, max_value=30.0, value=12.0, step=0.5)
        with col2:
            inflation_rate = st.number_input("Expected Annual Inflation Rate (%)", min_value=0.0, max_value=15.0, value=6.0, step=0.1)
            goal_amount = st.number_input("Financial Goal Amount (optional)", min_value=0.0, value=0.0, step=10000.0)
            risk_tolerance_sip = st.select_slider("Risk Tolerance for SIP", options=["Low", "Medium", "High"], value="Medium")
        context_json = {
            "monthly_sip_amount": monthly_sip,
            "sip_investment_horizon_years": sip_horizon,
            "expected_annual_return_rate_percent": expected_return_rate,
            "expected_annual_inflation_rate_percent": inflation_rate,
            "financial_goal_amount": goal_amount,
            "risk_tolerance": risk_tolerance_sip,
            "query": user_input
        }
        instructions = [
            "You are an SIP (Systematic Investment Plan) Investor Agent. Analyze the user's SIP parameters and financial goal.",
            "Provide detailed projections (future value, returns adjusted for inflation), suggest suitable fund categories based on risk tolerance, and explain the benefits and risks of SIPs.",
            "Use real-time search (Firecrawl) for current market conditions affecting SIPs, mutual fund performance, or inflation data.",
            "Use E2B tools to perform complex future value calculations for SIPs, considering compounding and inflation. Provide the Python code for calculations."]

    elif agent_type == "Share Market Agent":
        col1, col2 = st.columns(2)
        with col1:
            stock_symbol = st.text_input("Stock Symbol (e.g., AAPL, RELIANCE.NS)", value="GOOG")
            investment_amount = st.number_input("Investment Amount", min_value=0.0, value=10000.0, step=500.0)
            holding_period = st.slider("Desired Holding Period (Months)", min_value=1, max_value=60, value=12)
        with col2:
            sector = st.text_input("Sector of Interest (optional)", value="Technology")
            news_sentiment_check = st.checkbox("Check Latest News Sentiment?")
            technical_analysis_request = st.checkbox("Request Simple Technical Analysis?")
        context_json = {
            "stock_symbol": stock_symbol,
            "investment_amount": investment_amount,
            "holding_period_months": holding_period,
            "sector_of_interest": sector,
            "check_news_sentiment": news_sentiment_check,
            "request_technical_analysis": technical_analysis_request,
            "query": user_input
        }
        instructions = [
            "You are a Share Market Agent. Analyze the user's query regarding stock investments.",
            "Provide detailed stock analysis including current price (via Firecrawl search), historical performance trends, and relevant company news.",
            "If requested, perform simple technical analysis (e.g., trend identification, support/resistance levels based on historical data fetched via Firecrawl or mock data if real-time not feasible).",
            "Advise on potential risks and opportunities. Clearly state data sources and recency.",
            "Use Firecrawl for real-time stock prices, news, and market data.",
            "Use E2B tools to calculate potential returns, drawdowns, or other financial metrics based on available data."
        ]

    else:
        context_json = {"query": user_input}
        instructions = ["You are a versatile Financial Agent. Respond to the user's financial query based on the information provided. Use E2B for calculations and Firecrawl for up-to-date information."]

    final_prompt = f"Client query: {user_input}\n\nFinancial context: {json.dumps(context_json)}"

    submitted = st.form_submit_button("Get Financial Advice 🚀")

    if submitted:
        if not (openai_api_key or groq_api_key) or not firecrawl_api_key or not e2b_api_key:
            st.error("Please configure at least one LLM API key (OpenAI or Groq), Firecrawl, and E2B API keys in the sidebar.")
            st.stop()

        agent_instance = get_agent(agent_type, instructions, openai_api_key, groq_api_key, firecrawl_api_key, e2b_api_key)
        if not agent_instance:
            st.error("Unable to initialize the agent. Double-check API keys.")
            st.stop()

        with st.spinner(f"Consulting the {agent_type}..."):
            try:
                response = agent_instance.run(final_prompt, stream=False)
                st.subheader("Agent's Advice:")
                st.markdown(response.content)

                with st.expander("Agent Debug Information"):
                    st.json(response.model_dump())

            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.info("Please check your inputs and API keys, or try a different query.")

st.divider()
st.caption("Disclaimer: This application provides AI-generated financial guidance for informational purposes only and does not constitute professional financial advice. Always consult with a qualified financial advisor before making any financial decisions.")
