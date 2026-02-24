# from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint,HuggingFacePipeline
# from dotenv import load_dotenv
# import os

# # os.environ['HF_HOME'] = 'D:/huggingface_cache'


# load_dotenv()

# hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

# llm = HuggingFaceEndpoint(
#     # repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#     # repo_id="Qwen/Qwen2.5-Omni-3B",
#     repo_id="openai/gpt-oss-20b",
#     # repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#     task="text-generation",
    
#     huggingfacehub_api_token = hf_token
    
# )

# # llm1 = HuggingFacePipeline.from_model_id(
# #     model_id="Qwen/Qwen2.5-Omni-3B",
# #     task="text-generation",
# #     pipeline_kwargs= dict(
# #         temperature=0.5,
# #         max_new_tokens=100
# #     )
# # )

# model = ChatHuggingFace(llm=llm,temperature=0.5) 

# res = model.invoke("explain me diffrence between agentic ai and gen ai in brief")


# print(res.content)


# print("done")

# # print(res.pretty_print)

from langchain import PromptTemplate, LLMChain
from langchain_community.llms import HuggingFaceHub

# Load model from Hugging Face Hub (requires your HF token)
llm = HuggingFaceHub(
    repo_id="gpt2",
    model_kwargs={"temperature": 0.8, "max_new_tokens": 50}
)

# Prompt template
template = (
    "Write a short, original motivational quote for someone who feels {emotion}. "
    "Keep it positive, uplifting, and under 30 words."
)
prompt = PromptTemplate(input_variables=["emotion"], template=template)

# Chain
chain = LLMChain(llm=llm, prompt=prompt)

def generate_motivational_quote(emotion):
    return chain.run(emotion=emotion).strip()

if __name__ == "__main__":
    print("✨ Motivational Quote Generator (LangChain Version) ✨")
    while True:
        emotion = input("\nEnter your emotion (or type 'exit' to quit): ").strip().lower()
        if emotion == "exit":
            print("Goodbye 👋 Stay positive!")
            break
        print(f"\n💬 For someone feeling *{emotion}*: \n\"{generate_motivational_quote(emotion)}\"")
