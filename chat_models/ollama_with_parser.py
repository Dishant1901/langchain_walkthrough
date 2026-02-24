from langchain_ollama.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List

# 1. Define the desired data structure with Pydantic
class CoffeeIntakeAdvice(BaseModel):
    """Data model for black coffee intake advice."""
    benefits: List[str] = Field(description="List of potential benefits of drinking black coffee.")
    risks: List[str] = Field(description="List of potential risks or side effects.")
    recommendations: List[str] = Field(description="Recommendations for safe daily consumption.")

# 2. Set up an output parser
parser = PydanticOutputParser(pydantic_object=CoffeeIntakeAdvice)

# 3. Create a prompt template with format instructions
prompt = PromptTemplate(
    template="""
You are a helpful assistant who provides advice on health topics.
Answer the user's question.

{format_instructions}

Question: {question}
""",
    input_variables=["question"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# 4. Initialize the LLM
# Make sure you have "deepseek-r1:1.5b" model installed with Ollama.
llm = ChatOllama(model="deepseek-r1:1.5b", temperature=0)

# 5. Create the processing chain
chain = prompt | llm | parser

# 6. Define the question
question = "how to safely intake black coffee for daily routine"

# 7. Invoke the chain and get the parsed result
if __name__ == "__main__":
    print("Attempting to get and parse advice on black coffee intake...")
    try:
        result = chain.invoke({"question": question})
        print("\nSuccessfully parsed output:")
        print("\nBenefits:")
        for benefit in result.benefits:
            print(f"- {benefit}")

        print("\nRisks:")
        for risk in result.risks:
            print(f"- {risk}")

        print("\nRecommendations:")
        for recommendation in result.recommendations:
            print(f"- {recommendation}")

    except Exception as e:
        print(f"\nAn error occurred during parsing: {e}")
        print("\n--- Raw LLM Output (Fallback) ---")
        # Create a simpler chain without the parser for fallback
        fallback_chain = prompt | llm
        raw_output = fallback_chain.invoke({"question": question})
        print(raw_output.content)
