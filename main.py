import json
import os
import sys
import winreg

from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def get_dotenv_variable(name):
    dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(dotenv_path):
        return None

    with open(dotenv_path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            if key.strip() == name:
                return value.strip().strip('"').strip("'")

    return None


def get_user_environment_variable(name):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return value
    except FileNotFoundError:
        return None


def get_environment_variable(name, default=None):
    return os.getenv(name) or get_dotenv_variable(name) or get_user_environment_variable(name) or default


MODEL = get_environment_variable("DEEPSEEK_MODEL", "deepseek-v4-pro")
BASE_URL = get_environment_variable("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# 1. 定义可供模型调用的工具列表
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_horoscope",
            "description": "查询指定星座今日运势",
            "parameters": {
                "type": "object",
                "properties": {
                    "sign": {
                        "type": "string",
                        "description": "星座名称，例如金牛座、水瓶座",
                    },
                },
                "required": ["sign"],
            },
        },
    },
]

# 本地实现星座查询函数
def get_horoscope(sign):
    return f"{sign}：下周二你会邂逅一只水獭幼崽。"


def build_initial_messages():
    # 维护对话上下文列表，后续持续追加内容
    return [
        {"role": "user", "content": "我的运势是什么？我是水瓶座。"}
    ]


def run_with_deepseek():
    api_key = get_environment_variable("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("未检测到 DEEPSEEK_API_KEY，请先配置 DeepSeek API key。")

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    messages = build_initial_messages()

    # 2. 携带工具定义向模型发起请求
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
    )

    # 将模型返回内容存入上下文，用于后续二次请求
    assistant_message = response.choices[0].message
    messages.append(assistant_message.model_dump(exclude_none=True))

    # 遍历模型返回内容，捕获工具调用指令
    for tool_call in assistant_message.tool_calls or []:
        if tool_call.function.name == "get_horoscope":
            # 3. 解析调用参数，执行本地函数逻辑
            sign = json.loads(tool_call.function.arguments)["sign"]
            horoscope = get_horoscope(sign)

            # 4. 将工具执行结果回传给模型上下文
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": horoscope,
            })

    print("更新后的完整上下文：")
    print(messages)

    # 携带工具结果再次请求模型，生成最终回答
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "仅使用工具生成的运势内容进行回复"},
            *messages,
        ],
    )

    # 5. 输出模型最终返回结果
    print("模型最终输出：")
    print(response.model_dump_json(indent=2))
    print("\n" + response.choices[0].message.content)


if __name__ == "__main__":
    run_with_deepseek()
