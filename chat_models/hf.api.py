from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint,HuggingFacePipeline
from dotenv import load_dotenv
import os

# os.environ['HF_HOME'] = 'D:/huggingface_cache'


load_dotenv()

hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

llm = HuggingFaceEndpoint(
    # repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    # repo_id="Qwen/Qwen2.5-Omni-3B",
    repo_id="openai/gpt-oss-20b",
    # repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    
    huggingfacehub_api_token = hf_token
    
)

# llm1 = HuggingFacePipeline.from_model_id(
#     model_id="Qwen/Qwen2.5-Omni-3B",
#     task="text-generation",
#     pipeline_kwargs= dict(
#         temperature=0.5,
#         max_new_tokens=100
#     )
# )

model = ChatHuggingFace(llm=llm,temperature=1.7) 

res = model.invoke("explain me diffrence between agentic ai and gen ai in brief")


print(res.content)


print("done")

# print(res.pretty_print)