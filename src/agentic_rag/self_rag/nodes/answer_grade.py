from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o")


class GradeAnswer(BaseModel):
    """Binary score indicating whether an answer addresses the question."""
    binary_score: bool = Field(..., description="True if the answer addresses the question; false otherwise.")

structured_llm = llm.with_structured_output(GradeAnswer)

system_prompt = """Determine whether the answer addresses the user's question.
Return true if it provides a relevant answer, or false if it is unrelated, incomplete, or says it cannot answer.
Grounding is checked separately. Do not independently verify factual claims or require access to current information."""

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "User Question: {question}\n LLM generation: {generation}")
])

answer_grader = answer_prompt | structured_llm








