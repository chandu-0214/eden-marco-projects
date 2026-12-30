from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o")

class RouterQuery(BaseModel):
    """Route a user query to the most relevant datasource."""
    datasource: Literal["vectorstore", "websearch"] = Field(..., description="Given the user query choose the most relevant datasource either websearch or vectorstore")

structured_llm = llm.with_structured_output(RouterQuery)

urls = [
    {
        "url": "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "summary": "Explains LLM-powered autonomous agents, including agent architecture, planning, task decomposition, self-reflection, memory management, tool calling, ReAct, practical examples, and challenges."
    },
    {
        "url": "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
        "summary": "Covers prompt engineering techniques for guiding LLM outputs, including zero-shot, few-shot, instruction prompting, chain-of-thought, self-consistency, automatic prompt design, retrieval augmentation, and external API integration."
    },
    {
        "url": "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
        "summary": "Explains adversarial attacks on LLMs, including token manipulation, gradient-based attacks, jailbreak prompting, human and model red-teaming, security vulnerabilities, and techniques for improving model robustness."
    }
]
route_prompt = ChatPromptTemplate.from_messages([
    ("system", "Route the user query to either vectorstore or websearch. "
    "The vectorstore contains the following documents:\n{urls}\n"
    "Use their summaries to route relevant queries to vectorstore and all other queries to websearch."),
    ("human", "{query}")
]).partial(urls="\n".join(f"- {item['url']}: {item['summary']}" for item in urls))

question_router = route_prompt | structured_llm








