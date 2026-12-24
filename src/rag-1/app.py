from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


llm = ChatOpenAI(model="gpt-4o")
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

## Generate retriever

vector_store = PineconeVectorStore(
    index_name="rag-foundation",
    embedding=embeddings
)
retriever = vector_store.as_retriever()

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "Use only the provided context. If it does not contain the answer, say I don’t know.\n\n  Answer the question based on the context below:\n\n{context}\n\nQuestion: {question}\nAnswer:")
])



## create the retriever chain with lcel
def format_docs(docs):
    "Format the retrieved documents into a single string."
    return "\n\n".join(doc.page_content for doc in docs)

def create_retriever_chain():
    "Create a retriever chain using LCEL (LangChain Expression Language)."
    retriever_chain = (
        RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs)
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retriever_chain


## Invoke the retriever chain
query = "Who is Abdul Kalam?"
retriever_chain = create_retriever_chain()
for doc in retriever.invoke(query):
    print(doc.page_content, doc.metadata)
answer = retriever_chain.invoke({"question": query})
print("=" * 60)
print(answer)


