def get_text(msg):
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(
        b.get("text", "")
        for b in c
        if isinstance(b, dict) and b.get("type") == "text"
    )
from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain
def run_pipeline(topic: str) -> dict:
    state = {}
    #search agent working
    print("\n" + "="*50)
    print("step 1 - search agent is working....")
    print("="*50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"Find reliable, recent, and detailed information about: {topic}")]
    })  
    tool_outputs = "\n\n".join(
    get_text(m) for m in search_result['messages'] if m.type == "tool"
)
    state['search_results'] = (
        get_text(search_result['messages'][-1])
        + "\n\nRAW SOURCES WITH URLS:\n"
        + tool_outputs
    )


    print ("\n  search result ",state['search_results'])

    #step 2- reader agent 
    print("\n" + "="*50)
    print("step 2 - reader agent is scraping top resources....")
    print("="*50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages" : [("user",
            f"Based on the following search results about '{topic}',"
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search results: \n {state['search_results'][:800]}"  
        )]
    })
    state['scraped_content'] = get_text(reader_result['messages'][-1])
    print("\nscraped content: \n ",state['scraped_content'])

    #step 3 - writer chain
    print("\n" + "="*50)
    print("step 3 - writer chain is generating content....")
    print("="*50)

    research_combined = (
        f"Search Results: \n{state['search_results']} \n\n"
        f"Detailed scrape content: \n { state ['scraped_content']} "

    )

    state['report'] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\n Final report Generated\n",state['report'])   

    #step 4 - critic chain
    print("\n" + "="*50)        
    print("step 4 - critic chain is evaluating the report....")
    print("="*50)

    state["feedback"] = critic_chain.invoke({
        "report": state['report']   
    })


    print(" \n Critic report: \n",state['feedback'])

    return state

if __name__ == "__main__":
    topic = input("\n Enter the topic for the research pipeline: ")
    run_pipeline(topic)
