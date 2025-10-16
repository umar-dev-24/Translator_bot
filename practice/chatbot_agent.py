# agents/chat_agent.py
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI  # Or local LLM if available
from langchain.schema import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI


def get_agent_response(query: str) -> str:
    """
    Receives a query, searches vector DB, and uses LLM to generate answer.
    """
    # Step 1: Retrieve relevant chunks
    # print("Part 1")
    # print("Part 2", context)
    # Step 2: Prepare prompt for LLM
    from datetime import datetime

    # Get current date and time
    now = datetime.now()

    prompt = f"You are an chatbot assistent built to answer user queries in a human like manner. If the input is too general just speak general like 'Hi how can I help you'\n. Your job is to read the context provided about an brand information and answer the question precisely only based on the context, if the context does not relate to the question then say 'Sorry I am not able to answer this query, We will assign you a support agent from our side shortly'. Do not hallucinate and answer on your own Keep your answer short and understand the requirements of user before answering.\n\nCurrent Date is : {now}\n\nContext:\n{context}\n\nQuestion: {query}"

    # Step 3: Call LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key="AIzaSyArAEub-AaeJBLWGtsnup-8ngj4HUkGGBs",
    )
    # print("LLM", llm)
    response = llm([HumanMessage(content=prompt)])
    print("Response", response)

    return response.content


# agents/chat_agent.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain

# --- 1. Define system prompt ---
SYSTEM_PROMPT = """
You are DressWell's AI assistant.
Your job is to answer customer queries about DressWell products, fashion, and related topics.

Guidelines:
- Be polite, concise, and human-like.
- Use the provided context to answer.
- If the context does not contain the answer, say:
  "Sorry, I’m not able to answer this right now. We’ll connect you with our support team."
- Do not hallucinate or guess.
- Avoid repeating unnecessary text.
You will be given a user query and context to help you answer.
"""

# --- 2. Build prompt template ---
prompt = ChatPromptTemplate.from_template(
    f"""
{SYSTEM_PROMPT}

Context:
{{context}}

User Query:
{{query}}

Answer clearly and naturally as a helpful assistant.
"""
)

# --- 3. Create LLM and chain ---
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key="AIzaSyArAEub-AaeJBLWGtsnup-8ngj4HUkGGBs",
    temperature=0.4,
)

chat_agent = LLMChain(
    llm=llm,
    prompt=prompt,
)


# --- 4. Helper call ---
def get_agent_response(query: str):
    """Call the agent with query only."""
    VECTOR_DB_PATH = "db/chroma"
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH, embedding_function=embedding_model
    )
    results = vector_db.similarity_search(query, k=5)  # top 5 matches
    context = "\n".join([r.page_content for r in results])
    return chat_agent.invoke({"context": context, "query": query}).text
