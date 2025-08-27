from phi.agent import Agent
from phi.model.groq import Groq
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo
import openai
import os
from dotenv import load_dotenv



load_dotenv()
# web search agent
web_search_agent=Agent(
    name="Web Search Agent",
    role="Search the web for the information",
    # llama-3.1-13b, 
    model=Groq(id="llama-3.3-70b-versatile"),
    # model=Groq(id="llama3-groq-70b-8192-tool-use-preview"),
    tools=[DuckDuckGo()],
    instructions=["Always include sources"],
    show_tools_calls=True,
    markdown=True,

    )

# financial agent
financial_agent=Agent(
    name="Financial AI Agent",
    model=Groq(id="llama-3.3-70b-versatile"),
    # model=Groq(id="llama3-groq-70b-8192-tool-use-preview"),
    tools=[
        YFinanceTools(
            stock_price=True, 
            analyst_recommendations=True, 
            stock_fundamentals=True, 
            company_news=True,
            ),
    ],
    instructions=["Use table to display data"],
    show_tools_calls=True,
    markdown=True,
)

# multi agent-combining both the agents

# multi_ai_agent=Agent(
#     team=[web_search_agent, financial_agent],
#     instructions=["Always include sources", "Use table to display data"],
#     show_tools_calls=True,
#     markdown=True,
# )

# multi_ai_agent.print_response("Summarize analyst recommendations and share the latest news for NVDA", stream=True)
multi_ai_agent=Agent(
    team=[web_search_agent, financial_agent],
    # model=Groq(id="llama-3.1-8b-instant"),
    model=Groq(id="llama-3.3-70b-versatile"), 
    # llama-3.1-8b-instant
    instructions=["Always include source", "Use tables to display data"],
    show_tool_calls=True,
    markdown=True,
)
# multi_ai_agent.print_response("Summarize analyst recommendations and share the latest news for NVDA", stream=True)
# res=multi_ai_agent.run("Summarize analyst recommendations and share the latest news for NVDA", stream=True)
# print(res)
multi_ai_agent.print_response(
    "Summarize analyst recommendations and share the latest news for NVDA",
    additional_information="Please focus on analyst ratings and latest market news.",
    stream=True,
)



