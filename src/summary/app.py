from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


load_dotenv()

## define llm
llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

information = "Elon Reeve Musk (born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $919 billion. Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal."


system_prompt = "write the summary based on the {info} provided in 100 words" 
prompt = PromptTemplate(
    input_variables=["info"],
    template=system_prompt
)

summary = prompt | llm
print(summary.invoke(input={"info": information}))







