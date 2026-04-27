from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq

from dotenv import load_dotenv
load_dotenv("/Users/bimurtasibom/Desktop/agentic_ai/1-BasicChatbot/.env")
import os 
import asyncio

async def main():
    client=MultiServerMCPClient(
        {
            "math":{
                "command":"python",
                "args":["mathserver.py"], ##correct absoloute path 
                "transport":"stdio",            }
        ,
            "weather": {
            "url":"http://127.0.0.1:8000/mcp",
            "transport":"streamable-http",     }
           
        } 
    )
  
   

    os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
    tools= await client.get_tools()

    model=ChatGroq(model="qwen/qwen3-32b")
    agent=create_react_agent(
         model,tools
    )

    math_response = await agent.ainvoke(
         {"messages":[{"role":"user","content":"what is (5 + 6) * 12 "}]}
    )
    print("Math response:", math_response["messages"][-1].content)
    
    weather_response = await agent.ainvoke(
         {"messages":[{"role":"user","content":"what is the weather of california"}]}
    )
    print("Weather response:", weather_response["messages"][-1].content)
    
    
asyncio.run(main())
