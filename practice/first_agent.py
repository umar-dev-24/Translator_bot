import httpx
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import os

load_dotenv()
path = os.getenv("file_path")
from llm import llm
from langchain.tools import tool

# @tool("Translate English to Hindi")
# def translate_to_hindi(text: str) -> str:
#     """Tool for translating language"""
#     prompt = f"Translate this English text to Hindi. Only return the Hindi translation:\n\n{text}"
#     return llm(prompt)
# # 4. Initialize the agent with tools and LLM
# tools=[translate_to_hindi]
translate_agent = create_react_agent(
    name="translator_agent",
    model=llm,
    tools=[],
    prompt="You are an translating assistant, you just have to translate english sentence into hindi and hindi sentence to english. Return only the translated sentence as your response.",
)
