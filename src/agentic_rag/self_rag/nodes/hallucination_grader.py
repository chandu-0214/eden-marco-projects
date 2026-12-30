from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o")

class GradeHallucination(BaseModel):
    """Binary score for grading hallucinations in generated answer."""
    binary_score: bool = Field(..., description="Binary score indicating whether the text contains hallucinations. Answer is grounded in the facts , 'Yes' or 'No'.")

structured_llm = llm.with_structured_output(GradeHallucination)

system_prompt = """You are a hallucination grader. Your task is to determine whether the generated answer contains any hallucinations based on the provided facts. Respond with a binary score: 'Yes' if the answer is grounded in the facts, and 'No' if it contains hallucinations."""

hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Set of Facts: {documents}\n LLM Generated Answer: {generation}")
])

hallucination_grader = hallucination_prompt | structured_llm






