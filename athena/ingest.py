from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# Same values as your Week 4 ingest.py
DB_DIR = Path(__file__).parent / "chroma_db"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(
    collection_name="study_notes",
    persist_directory=str(DB_DIR),
    embedding_function=embeddings,
)
retriever = db.as_retriever(search_kwargs={"k": 4})

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer ONLY from the notes below. If the notes don't contain "
     "the answer, say you don't know.\n\nNOTES:\n{context}"),
    ("human", "{question}"),
])

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chain = (
    {"context": retriever | RunnableLambda(format_docs),
     "question": RunnablePassthrough()}
    | prompt | model | StrOutputParser()
)

if __name__ == "__main__":
    print(chain.invoke("What is a Turing machine?"))