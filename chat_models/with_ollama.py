# from langchain_ollama import ChatOllama
# from langchain.chat_models import init_chat_model
# from langchain.agents import create_agent

# llm = ChatOllama(model="deepseek-r1:1.5b",temperature=0.7,max_tokens=10)

# agent = create_agent(model=llm)


# result = agent.invoke("write a poem on the topic of langchain and its uses")
# print(result.content)



from langchain_ollama import ChatOllama
from langchain.agents import create_agent

# Initialize the ChatOllama model
llm = ChatOllama(model="deepseek-r1:1.5b", temperature=0.7, max_tokens=10)

# Create the agent with the model
agent = create_agent(model=llm)

# Prepare input as a dictionary with a "messages" key containing a list of message dicts
input_data = {
    "messages": [
        {"role": "user", "content": "write a poem on the topic of langchain and its uses"}
    ]
}

# Invoke the agent with the properly formatted input
result = agent.invoke(input_data)

# Print the content of the response message
print(result["messages"][-1].content)
