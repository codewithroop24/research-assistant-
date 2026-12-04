from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from tools import web_search, scrape_url 
load_dotenv()
#model setup
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

#1st agent
def build_search_agent():
    return create_agent(
        model = llm,
        tools = [web_search],
        system_prompt = "You are a research assistant. Always use the web_search tool. List the source URL next to every fact you report."
    
    )
#2nd agent
def build_reader_agent():
    return create_agent(
        model = llm,
        tools = [scrape_url]
    )
#writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a expert research writer. Write clearly, structurally, and insightfully and concise summaries of the information provided to you. You will be given information from various sources, and your task is to synthesize this information into a coherent summary. Please ensure that your summary is accurate, well-structured, and free of any personal opinions or biases. If the information provided is insufficient or unclear, please indicate that in your summary."),
    ("human", """Write a detailed research report on the topic below
Topic: {topic}

Research gathered:
{research}

Structure the report as:
- Introduction: Provide a brief overview of the topic and its significance.
- Key findings: - Sources: List the actual URLs from the research as a bulleted list. Only use URLs that appear in the research above. Do not invent any.
- Conclusion: Offer a concise summary of the overall findings and their implications.
- Sources: List all the sources of information used in the research.

Be detailed, factual and professional. """ ),
])

writer_chain = writer_prompt | llm | StrOutputParser()

#critic_chain

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a critical research analyst. Your task is to evaluate the quality, relevance, and accuracy of the research report provided to you. You will assess whether the report effectively synthesizes the information from various sources and whether it adheres to the specified structure. Please provide constructive feedback, highlighting any areas that require improvement or clarification."),
    ("human", """Critique the following research report based on the information provided, Review the research report below and evaluate it strictly. 

Report:
{report}

Respond in this exact format:

Score : X /10

Strengths :
- ...
- ...

Areas to improve:
- ...
- ...

One-line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()
