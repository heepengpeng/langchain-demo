import os
from datetime import date

from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

# ====== 配置 API Key ======
# DeepSeek（硅基流动代理）
from langgraph_demo import tavily_key, api_key

os.environ["DEEPSEEK_API_KEY"] = api_key
os.environ["DEEPSEEK_API_BASE"] = "https://api.siliconflow.cn/v1"

# Tavily
os.environ["TAVILY_API_KEY"] = tavily_key

# ====== 初始化 LLM ======
llm = ChatDeepSeek(
    model="deepseek-ai/DeepSeek-V3",
    temperature=0.7,
    max_tokens=512,
)


# 定义计算时年龄的工具
@tool
def calculate_age(birthdate: str) -> str:
    """
    根据出生日期计算今年的年龄。
    参数格式: YYYY-MM-DD
    """
    try:
        birth_year, birth_month, birth_day = map(int, birthdate.split("-"))
        today = date.today()
        age = today.year - birth_year - ((today.month, today.day) < (birth_month, birth_day))
        return f"今年是 {today.year} 年，年龄是 {age} 岁。"
    except Exception as e:
        return f"计算失败: {str(e)}"


# ====== 定义 Agent ======
memory = MemorySaver()
search = TavilySearch(max_results=5)   # 工具：网页搜索
tools = [search, calculate_age]
agent_executor = create_react_agent(llm, tools, checkpointer=memory)

# ====== 使用 Agent ======
config = {"configurable": {"thread_id": "demo-thread"}}

# 用户输入
input_message = [HumanMessage(content="谁是阿森纳的主教练？今年他的年龄是多少？")]

# 流式执行（可以看到 ReAct 的思考过程）
for step in agent_executor.stream({"messages": input_message}, config, stream_mode="values"):
    step["messages"][-1].pretty_print()
