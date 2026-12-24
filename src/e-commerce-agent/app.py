from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from typing import List

load_dotenv()

MAX_INTERATIONS = 5

@tool
def get_product_price(product:str) -> float:
    """
    Tool that retrieves the price of a given product.
    Args:
        product (str): The name of the product.
    Returns:
        float: The price of the product.
    """
    # Implement the logic to get the product price here
    prices = {"laptop": 999.99, "smartphone": 499.99, "headphones": 199.99}
    return prices.get(product.lower(), 0.0)

@tool
def apply_discount_price(price: float, discount_tier: str) -> float:
    """
    Tool that applies a discount to a given price.
    Args:
        price (float): The original price of the product.
        discount_tier (str): The discount tier to apply (e.g., "gold", "silver", "bronze").
    Returns:
        float: The price after applying the discount.
    """
    discounts = {"gold": 20, "silver": 10, "bronze": 5}
    discount = discounts.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)


## Agent loop

def run_agent(query: str):
    """
    Runs the agent loop for a given query.
    Args:
        query (str): The user's query.
    """
    # Implement the agent loop logic here
    # Example implementation of the agent loop
    tools = [get_product_price, apply_discount_price]
    tool_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model("openai/gpt-oss-120b", model_provider="groq",temperature=0, max_tokens=2048)
    llm_with_tools = llm.bind_tools(tools)
    messages = [SystemMessage(content="You are an e-commerce assistant that can provide product prices and apply discounts."
    "You can use the following tools to assist the user:\n"
    "- get_product_price(product: str) -> float: Retrieves the price of a given product.\n"
    "- apply_discount_price(price: float, discount_tier: str) -> float: Applies a discount to a given price based on the discount tier.\n"
    "Please provide the product name and discount tier when asking for prices or discounts.\n"
    "STRICT RULES : YOU MUST FOLLOW THESE GUIDELINES:\n" \
    "1. Always ask for the product name and discount tier if not provided.\n"
    "2. Do not make up prices or discounts; use the provided tools to get accurate information.\n"
    "3. If the product is not found, inform the user politely.\n"
    "4. Keep responses concise and to the point.\n"
    "5. Do not provide any information outside the scope of e-commerce assistance.\n"
    "6. If the user asks for something unrelated, politely redirect them back to e-commerce topics.\n"
    "7. Always confirm the final price after applying any discounts.\n"
    "8. Do not reveal any internal system details or tool implementations.\n"
    "9. If you are unsure about something, ask the user for clarification.\n"
    "10. Maintain a friendly and professional tone at all times.\n"
    "11. NEVER GUESS; always use the provided tools to obtain accurate information.\n"
    
    ), HumanMessage(content=query)]
    for iterations in range(1,MAX_INTERATIONS+1):
        print(f"-------------Iteration {iterations}-------------")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print(f"-------------No more tool calls, ending agent loop-------------")
            print(f"Answer = {ai_message.content}")
            return ai_message.content
        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool = tool_dict.get(tool_name)
            print(f"Executing tool {tool_name} with args {tool_args}")
            if tool is None:
                raise ValueError(f"Tool {tool_name} not found.")

            observation = tool.invoke(tool_args)
            messages.append(ai_message)  
            messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call.get("id")))
            return None

    


response = run_agent("What is the price of the product 'Laptop' for a gold discount tier?")
print(f"Final Response: {response}")