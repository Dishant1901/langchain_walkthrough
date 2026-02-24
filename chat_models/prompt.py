from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint,HuggingFacePipeline
from dotenv import load_dotenv
import os
from langchain.prompts import PromptTemplate

# import streamlit as st

load_dotenv()

hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")


# Chat Model 
llm = HuggingFaceEndpoint(
    # repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    # repo_id="Qwen/Qwen2.5-Omni-3B",
    repo_id="openai/gpt-oss-20b",
    # repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    
    huggingfacehub_api_token = hf_token
    
)




template = PromptTemplate(
    template = """ 

You are an AI hiring assistant. Compare the candidate's resume with the job description.

Job Description:
{job_description}

Candidate Resume:
{candidate_resume}

---
Provide:
1. Resume Match Score (0-100)
2. Key Matching Skills
3. Missing Skills
4. One short improvement suggestion for candidate


""",
input_variables=["job_description","candidate_resume"],
validate_template=True
    
)

prompt = template.invoke({
    'job_description': "Looking for a software engineer orAgnetic AI role with experience in Python, langchain,springboot,express js",
    'candidate_resume': "1 years of experience in software development, primarily using Python and express js,langchain. Also familiar with docker,linux "
    })


model = ChatHuggingFace(llm=llm,temperature=0.5)

# for chunk in model.stream("Why do parrots have colorful feathers?"):
#     print(chunk.text, end="|", flush=True)

# full = None  # None | AIMessageChunk
# for chunk in model.stream("What color is the sky?"):
#     full = chunk if full is None else full + chunk
#     print(full.text)
# st.header("Some Tool")
res = model.invoke(prompt)
print(res.content)

# user_input = st.text_input("Enter your query here")

# if st.button("Do magic"):
#     model = ChatHuggingFace(llm=llm,temperature=0.5) 
#     for chunk in model.stream("Why do parrots have colorful feathers?"):
#         print(chunk.text, end="|", flush=True)
#     res = model.invoke(prompt)
#     st.write(res.content)