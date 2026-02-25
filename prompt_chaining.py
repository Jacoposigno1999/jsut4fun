# ====================
# This code implements a two-step prompt chain that functions as a data processing 
#pipline. The first stage is designed to parse unstructured text and extract
# specific information, while the second stage takes this extracted output 
# and transforms it into a structured format.
# ====================

import os 
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


from langchain_google_genai import ChatGoogleGenerativeAI



from dotenv import load_dotenv

load_dotenv()

#initialize the language model
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

# Define the first prompt template for information extraction
extraction_prompt = ChatPromptTemplate.from_messages([
    ("human", "Extract the workout infotmation from the following text: \n\n {text}"),
]) 

# Define the second prompt template for structuring the extracted information into a JSON format

structuring_prompt = ChatPromptTemplate.from_messages([
    ("human", "Transform the following specifications into a JSON object with 'exercise', 'sets', 'reps' as keys: \n\n {specifications}")
]) 

#===============
# Buildign the chain
#===============

extraction_chain = extraction_prompt | llm | StrOutputParser() #StrOutputParser() converts LLM's message output to a simple string

full_chain = (
    { "specifications": extraction_chain}
    | structuring_prompt
    | llm 
    | StrOutputParser()        
    )
    

# ===================
# Run the chain 
# ===================

input_text = """ I did 3 sets of pull-up with 10 reps each"""

final_result = full_chain.invoke({"text": input_text})

print(final_result)