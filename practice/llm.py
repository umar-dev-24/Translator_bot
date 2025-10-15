from langchain_openai import ChatOpenAI
import httpx
from pydantic import SecretStr

api_key = SecretStr("sk-N209dbkUn55mryNORI87tg")
llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-gpt-4o",
    api_key=api_key,
    http_client=httpx.Client(verify=False),
)
