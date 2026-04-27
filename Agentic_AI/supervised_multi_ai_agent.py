from typing import TypedDict, Annotated, List, Literal, Dict, Any
from langchain_core.messages  import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
import random

from langchain_core.prompts import ChatPromptTemplate
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_PROJECT"]="SUPERVISED_MULTI_AI_AGENT_PROJECT"

from langchain.chat_models import init_chat_model
llm = init_chat_model("groq:llama-3.3-70b-versatile") #llm = ChatGroq(model="")
llm

def make_supervised_multi_agent():
    
    class SupervisorState(MessagesState):
        """State for the multi-agent system"""
        next_agent:str=""
        research_data:str=""
        analysis: str = ""
        final_report:str=""
        task_complete:bool=False
        current_task:str = ""

    def create_supervisor_chain():
        """ Create supervisor decision chain"""
        supervisor_prompt = ChatPromptTemplate.from_messages([
            ("system",""" You are a supervisor managing a team of agents:
            
            1. Researcher - Gathers information and data
            2. Analyst - Analyzes data and provides insights  
            3. Writer - Creates reports and summaries

            Based on the current state and conversation, decide which agent should work next.
            If the task is complete, respond with 'DONE'.
            Current State:
            - Has research data:{has_research}
            - Has analysis:{has_analysis}
            - Has report:{has_report}
            
            Respond with ONLY the agent name (researcher/analyst/writer) or 'done'
            """),
            "human","{task}"])
        return supervisor_prompt | llm 
    def supervisor_agent(state:SupervisorState)-> Dict:
        """Supervisor decides next agent using Groq LLM"""
        
        messages = state["messages"]
        task = messages[-1].content if messages else "No task"
        #Checking
        has_research = bool(state.get("research_data",""))
        has_analysis = bool(state.get("analysis",""))
        has_report = bool(state.get("final_report",""))
        
        #Get LLM decision
        chain= create_supervisor_chain()
        decision= chain.invoke({
            "task": task,
            "has_research": has_research,
            "has_analysis": has_analysis,
            "has_report": has_report
        })
        
        #Parse the decision
        decision_text = decision.content.strip().lower()
        print(decision_text)
        
        #Determine Next agent 
        if "done" in decision_text or has_report:
            next_agent = "end"
            supervisor_msg = "Supervisor: ALL task completed!! Great work team"    
        elif "researcher" in decision_text or not has_research:
            next_agent= "researcher"
            supervisor_msg = "Supervisor: Let's statrt with research. Assigning to Researcher..."
        elif "analyst" in decision_text or(has_research and not has_analysis):
            next_agent= "analyst"
            supervisor_msg = "Supervisor: Research done. Time for analysis. Assigning to Analyst..."
        elif "writer" in decision_text or (has_analysis and not has_report):
            next_agent= "writer"
            supervisor_msg = "Supervisor: Anylsis complete. Let's create the report . Assigning to Writer..."
        else:
            next_agent = "end"
            supervisor_msg = "Supervisor: Seems like all task has been successfully completed."
        return {
            "messages":[AIMessage(content=supervisor_msg)],
            "next_agent": next_agent,
            "current_task": task
        }
        
    def researcher_agent(state:SupervisorState)->Dict:
        """Researcher uses Groq to gather information"""
        task = state.get("current_task","research_topic")
        #create research prompt
        research_prompt= f"""As a research specialist, provide comprehensive information about:{task}
        Include:
        1. Key facts and background
        2. Current trends or developments
        3. Important statistics or data points
        4. Notable examples or case studies
        
        Be concise but thorough."""
        
        #Acquire research from llm
        research_response = llm.invoke([HumanMessage(content=research_prompt)])
        research_data = research_response.content
        # create agent message
        agent_message=f" Researcher: I've completed the research on '{task}', \n\nKey findings:\n{research_data[:500]}..."
        
        return {
            "messages": [AIMessage(content=agent_message)],
            "research_data": research_data,
            "next_agent": "supervisor"
        }
    
    def analyst_agent(state:SupervisorState)->Dict:
        """Analyst uses Groq to analyze the research"""
        research_data=state.get("research_data","")
        task=state.get("current_task","")
        
        #Create Analysis Prompt
        
        analysis_prompt=f"""As a Data Analysis, analysis this Research Data and provide insights:
        Research Data:
        {research_data}

        Provide:
        1. Key insights and patterns
        2. Strategic implications
        3. Risks and opportunities
        4. Recommendations

        Focus on actionable insights related to: {task}"""
        
        #Get Analysis from  LLM
        analysis_response = llm.invoke([HumanMessage(content=analysis_prompt)])
        analysis= analysis_response.content
        #createa agent message
        agent_message = f"Analysis: I've completed the analysis.\n\nTop insights:\n{analysis[:500]}"
        return{
            "messages":[AIMessage(content=agent_message)],
            "analysis":analysis,
            "next_agent":"supervisor"
        }
    def writer_agent(state: SupervisorState) -> Dict:
        """Writer uses Groq to create final report"""
        
        research_data = state.get("research_data", "")
        analysis = state.get("analysis", "")
        task = state.get("current_task", "")
        
        # Create writing prompt
        writing_prompt = f"""As a professional writer, create an executive report based on:

        Task: {task}

        Research Findings:
        {research_data[:1000]}

        Analysis:
        {analysis[:1000]}

        Create a well-structured report with:
        1. Executive Summary
        2. Key Findings  
        3. Analysis & Insights
        4. Recommendations
        5. Conclusion

        Keep it professional and concise."""
        
        # Get report from LLM
        report_response = llm.invoke([HumanMessage(content=writing_prompt)])
        report = report_response.content
        #create final formatted report
        final_report = f"""
        📄 FINAL REPORT
        {'='*50}
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        Topic: {task}
        {'='*50}
        
        {report}
        
        {'='*50}
        Report compiled by Multi-Agent AI System powered by Groq
        """
        return{
            "messages":[AIMessage(content=f"✍️ Writer: Report complete! See below for the full document.")],
            "final_report":final_report,
            "next_agent":"supervisor",
            "task_complete": True
        }
    def router(state:SupervisorState)-> Literal["supervisor","researcher","analyst","writer","__end__"]:
        """Routes to next agent based on state"""
        next_agent = state.get("next_agent","supervisor")
        if next_agent=="end"or state.get("task_complete",False):
            return END
        if next_agent in ["supervisor","researcher","analyst","writer"]:
            return next_agent
        return "supervisor"
    
    ##Create WOrkflow
    workflow = StateGraph(SupervisorState)

    ##Adding nodes
    workflow.add_node("supervisor",supervisor_agent)
    workflow.add_node("researcher",researcher_agent)
    workflow.add_node("analyst",analyst_agent)
    workflow.add_node("writer",writer_agent)
    #set entry point
    workflow.set_entry_point("supervisor")
    #Add routing
    for node in ["supervisor","researcher","analyst","writer"]:
        workflow.add_conditional_edges(
            node,
            router,
            {
                "supervisor":"supervisor",
                "researcher":"researcher",
                "analyst":"analyst",
                "writer":"writer",
                END:END
            }
        )
    graph = workflow.compile()
    return graph
agent = make_supervised_multi_agent()

        
        
        
            
        
            