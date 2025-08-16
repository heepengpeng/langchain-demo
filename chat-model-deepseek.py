from langchain_deepseek import ChatDeepSeek
import os

from langgraph_demo import api_key, base_url

os.environ["DEEPSEEK_API_KEY"] = api_key
os.environ["DEEPSEEK_API_BASE"] = base_url
llm = ChatDeepSeek(
    model="deepseek-ai/DeepSeek-V3",  # 硅基流动上对应的模型 ID
    temperature=0.7,
    max_tokens=512
)

resp = llm.invoke([
    ("system", "You are a helpful AI assistant."),
    ("human", "帮我写一首七言绝句")
])
print(resp.content)
