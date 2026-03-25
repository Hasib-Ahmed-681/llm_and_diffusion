# 📘 অধ্যায় ১২: AI Agents

## 🎯 AI Agent কী?

**AI Agent** হলো এমন একটি AI সিস্টেম যা:
- নিজে থেকে সিদ্ধান্ত নিতে পারে
- Tools/APIs ব্যবহার করতে পারে
- Multi-step tasks সম্পন্ন করতে পারে

```
User Request → [Agent] → Think → Act → Observe → Think → ... → Final Answer
```

---

## 🔧 Function Calling

### OpenAI Function Calling:

```python
from openai import OpenAI

client = OpenAI()

# Tools define করুন
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, e.g., 'Dhaka'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"]
                    }
                },
                "required": ["location"]
            }
        }
    }
]

# Function implementations
def get_weather(location, unit="celsius"):
    # API call simulation
    return {"temperature": 30, "condition": "sunny"}

# Chat with function calling
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "What's the weather in Dhaka?"}],
    tools=tools,
    tool_choice="auto"
)

# Check if function was called
if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
    
    # Execute function
    result = get_weather(**arguments)
    
    # Send result back to model
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "user", "content": "What's the weather in Dhaka?"},
            response.choices[0].message,
            {"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call.id}
        ]
    )
```

---

## 🛠️ LangChain Agents

### ReAct Agent:

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain import hub

# Tools
def search(query: str) -> str:
    """Search the web"""
    return f"Search results for: {query}"

def calculator(expression: str) -> str:
    """Calculate math expression"""
    return str(eval(expression))

tools = [
    Tool(name="Search", func=search, description="Search the web"),
    Tool(name="Calculator", func=calculator, description="Do math")
]

# Agent
llm = ChatOpenAI(model="gpt-4")
prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Run
result = agent_executor.invoke({
    "input": "What is the square root of the year Python was created?"
})
```

### Output:
```
Thought: I need to find when Python was created, then calculate square root.
Action: Search
Action Input: "When was Python created"
Observation: Python was created in 1991
Thought: Now I calculate sqrt(1991)
Action: Calculator
Action Input: "1991 ** 0.5"
Observation: 44.62
Thought: I have the answer
Final Answer: The square root of 1991 is approximately 44.62
```

---

## 🔄 Agent Types

### ১. ReAct Agent:
```
Thought → Action → Observation → Thought → ...
```

### ২. Plan-and-Execute:
```
Plan all steps first → Execute one by one
```

### ৩. OpenAI Functions Agent:
```
Uses OpenAI function calling
More reliable for structured tools
```

### ৪. Self-Ask:
```
Breaks down questions into sub-questions
```

```python
from langchain.agents import AgentType, initialize_agent

# Different agent types
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,  # or
    # AgentType.OPENAI_FUNCTIONS
    # AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION
    verbose=True
)
```

---

## 🌐 Multi-Agent Systems

### CrewAI:

```python
from crewai import Agent, Task, Crew, Process

# Agents define করুন
researcher = Agent(
    role='Senior Research Analyst',
    goal='Find and analyze data',
    backstory='Expert researcher with 10 years experience',
    tools=[search_tool],
    llm=llm
)

writer = Agent(
    role='Content Writer',
    goal='Write engaging content',
    backstory='Award-winning writer',
    llm=llm
)

# Tasks
research_task = Task(
    description='Research about AI trends in 2024',
    agent=researcher,
    expected_output='Detailed research report'
)

write_task = Task(
    description='Write a blog post based on research',
    agent=writer,
    expected_output='Blog post'
)

# Crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential
)

result = crew.kickoff()
```

### AutoGen (Microsoft):

```python
from autogen import AssistantAgent, UserProxyAgent

# Assistant
assistant = AssistantAgent(
    name="assistant",
    llm_config={"model": "gpt-4"}
)

# User proxy (can execute code)
user_proxy = UserProxyAgent(
    name="user_proxy",
    human_input_mode="NEVER",
    code_execution_config={"work_dir": "coding"}
)

# Start conversation
user_proxy.initiate_chat(
    assistant,
    message="Create a Python script that fetches weather data"
)
```

---

## 🧠 Agent Memory

### Conversation Memory:

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True
)
```

### Summary Memory:

```python
from langchain.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(
    llm=llm,
    memory_key="chat_history"
)
# Summarizes old conversations to save tokens
```

### Vector Store Memory:

```python
from langchain.memory import VectorStoreRetrieverMemory

# Long-term memory using vector DB
memory = VectorStoreRetrieverMemory(
    retriever=vectorstore.as_retriever()
)
```

---

## 🛡️ Agent Safety

### Input Validation:

```python
def validate_tool_input(tool_name, input_data):
    """Tool input validate করুন"""
    dangerous_patterns = ["rm -rf", "DROP TABLE", "exec("]
    
    for pattern in dangerous_patterns:
        if pattern in str(input_data):
            raise ValueError(f"Dangerous input detected: {pattern}")
    
    return True
```

### Output Filtering:

```python
def filter_agent_output(output):
    """Sensitive information filter করুন"""
    # PII removal
    output = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', output)
    output = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', output)
    
    return output
```

### Rate Limiting:

```python
from functools import wraps
import time

def rate_limit(max_calls, period):
    calls = []
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            now = time.time()
            calls[:] = [c for c in calls if now - c < period]
            
            if len(calls) >= max_calls:
                raise Exception("Rate limit exceeded")
            
            calls.append(now)
            return func(*args, **kwargs)
        return wrapper
    return decorator

@rate_limit(max_calls=10, period=60)
def agent_action(action):
    # Execute action
    pass
```

---

## 📊 Agent Frameworks Comparison

| Framework | বৈশিষ্ট্য | Use Case |
|-----------|----------|----------|
| LangChain | সবচেয়ে জনপ্রিয় | General purpose |
| CrewAI | Multi-agent | Team simulation |
| AutoGen | Code execution | Development |
| LlamaIndex | Data-focused | RAG agents |
| Semantic Kernel | .NET/Python | Enterprise |

---

## 🚀 Production Considerations

### ১. Observability:

```python
from langsmith import Client

# LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-key"

# All agent runs will be logged
```

### ২. Error Handling:

```python
from langchain.agents import AgentExecutor

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    max_iterations=10,
    early_stopping_method="generate"
)
```

### ৩. Fallback:

```python
def run_agent_with_fallback(query):
    try:
        return agent_executor.invoke({"input": query})
    except Exception as e:
        logging.error(f"Agent failed: {e}")
        return llm.invoke(query)  # Simple fallback
```

---

## 📝 সারসংক্ষেপ

| Component | Purpose |
|-----------|---------|
| LLM | Brain/reasoning |
| Tools | Actions |
| Memory | Context |
| Planning | Strategy |

---

## ➡️ পরবর্তী অধ্যায়
[Deployment](../13-deployment/README.md)

## ⬅️ আগের অধ্যায়
[Popular Models](../11-popular-models/README.md)
