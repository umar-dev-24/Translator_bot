import httpx
from langgraph_supervisor import create_supervisor
from dotenv import load_dotenv, find_dotenv
from first_agent import translate_agent
import os

load_dotenv()
path = os.getenv("file_path")
from llm import llm
from langchain.tools import tool

prompt = (
    "You are an supervisor agent, Based on the user input you have to route to other sub agents for completing the user task."
    "User request will be either of two task, either translate sentence from hindi to english or from english to hindi"
    "I will give to one agent which translates sentence, use that agent. If the user query is not regarding translation then say, sorry I will do only translation"
)

supervisor_agent = create_supervisor(
    agents=[translate_agent],
    model=llm,
)
chatbot = supervisor_agent.compile(name="chatbot")


# print(type(response))
# print(response[0])
# print(f"Translation: {response["AIMessage"]}\n")

# if __name__ == "__main__":
#     main()
