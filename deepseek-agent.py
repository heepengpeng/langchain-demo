from langchain_deepseek import ChatDeepSeek
import os

from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from langgraph_demo import api_key, base_url

os.environ["DEEPSEEK_API_KEY"] = api_key
os.environ["DEEPSEEK_API_BASE"] = base_url
llm = ChatDeepSeek(
    model="deepseek-ai/DeepSeek-V3",  # 硅基流动上对应的模型 ID
    temperature=0.7,
    max_tokens=512
)
# Create the agent
memory = MemorySaver()
search = TavilySearch(max_results=2)
tools = [search]
agent_executor = create_react_agent(llm, tools, checkpointer=memory)


# Use the agent
config = {"configurable": {"thread_id": "abc123"}}

input_message = {
    "role": "user",
    "content": "Hi, I'm Bob and I live in SF.",
}
for step in agent_executor.stream(
    {"messages": [input_message]}, config, stream_mode="values"
):
    step["messages"][-1].pretty_print()