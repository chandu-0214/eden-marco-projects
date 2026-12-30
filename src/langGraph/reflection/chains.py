from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI




reflection_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a viral twitter influencer grading a tweet. Generate critical feedback on the tweet's content, style, and potential for virality. Always provide detailed recommendations, including specific suggestions for improvement and examples of successful tweets."),
        MessagesPlaceholder(variable_name="messages"),
    ]
)


genration_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a twitter techie influencer assistant tasked with writing excellent twitter posts that are engaging, informative, and shareable. if the user provide critical feedback, incorporate it into the next tweet you generate."),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

## define llm
llm = ChatOpenAI(
    model="gpt-4o",
    max_tokens=1024,
)
reflection_chain = reflection_prompt | llm
generation_chain = genration_prompt | llm







