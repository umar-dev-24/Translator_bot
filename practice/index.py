# from langchain_openai import ChatOpenAI
# import httpx

# llm = ChatOpenAI(
# base_url="https://genailab.tcs.in",
# model = "azure_ai/genailab-maas-DeepSeek-V3-0324",
# api_key="sk-N209dbkUn55mryNORI87tg",
# http_client = httpx.Client(verify=False)
# )

from fastapi.responses import JSONResponse
import uvicorn
from supervisor_agent import chatbot

from langchain_core.messages import HumanMessage, AIMessage
from fastapi import FastAPI


app = FastAPI()


@app.get("/")
def translate(query: str):
    response = chatbot.invoke(
        {"messages": "Translate the followingto hindi 'Hello People'"}
    )
    result: AIMessage = response["messages"][-1]
    return JSONResponse({"message": result.content})

    # def main():
    while True:
        user_input = input("Enter text: ").strip()
        if user_input.lower() == "exit":
            print("Exiting.")
            break
        if not user_input:
            continue
        # Agent will decide which tool to use
        response = chatbot.invoke(
            {"messages": "Translate the followingto hindi 'Hello People'"}
        )
        # response = chatbot.invoke(
        #     HumanMessage(content="Translate the followingto hindi 'Hello People'")
        # )
        for message in response["messages"]:
            print(message.pretty_print())
        # messages = response.get("messages", [])
        # print(messages)


def main():
    uvicorn.run("index:app", reload=True)


if __name__ == "__main__":
    main()
