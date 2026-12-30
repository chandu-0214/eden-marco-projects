from dotenv import load_dotenv
from .graph import app

load_dotenv()



print("Invocation started.")
query = "What is current weather in Bangalore?"
# query = "What is Agent Memory?"
result = app.invoke(input={"question": query},config={"recursion_limit": 10})

print(result["generation"])
print("Invocation completed.")








