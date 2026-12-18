from dotenv import load_dotenv

load_dotenv()  # must run before LangChain starts, so it can see the .env values

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise study assistant."),
    ("human", "{question}"),
])
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
parser = StrOutputParser()

# LCEL: the | operator pipes each step's output into the next step
chain = prompt | model | parser

print(chain.invoke({"question": "What is a Turing machine, in one sentence?"}))