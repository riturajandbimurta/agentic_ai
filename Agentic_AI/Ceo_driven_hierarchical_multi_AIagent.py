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
os.environ["LANGSMITH_PROJECT"]="CEO_DRIVEN_HIERARCHICAL_MULTI_AI_AGENT_PROJECT"

from langchain.chat_models import init_chat_model
llm = init_chat_model("groq:llama-3.3-70b-versatile") #llm = ChatGroq(model="")
llm

def make_ceo_driven_hierarchial_multi_ai_agent():
    
    class HierarchicalState(MessagesState):
        """State for the multi-agent-hierarchial-ai-agent system"""
        next_agent: str = ""
        research_data: str = ""
        market_data: str = ""
        technical_report: str = ""
        summary_report: str = ""
        final_report: str = ""
        task_complete: bool = False
        current_task: str = ""
        
        
    def data_researcher(state:HierarchicalState)->Dict:
        """Researcher uses Groq to gather information"""
        task = state.get("current_task","research_topic")
        #create research prompt
        research_prompt= f"""As a senior data research specialist, provide comprehensive data and statistics about: {task}

        Include the following sections:
        
        1. KEY FACTS & BACKGROUND
        - Origin and history
        - Core concepts and definitions
        - Current state of affairs
        
        2. IMPORTANT STATISTICS & DATA POINTS
        - Market size and growth figures
        - Key performance metrics
        - Quantitative evidence and numbers
        
        3. RECENT DEVELOPMENTS
        - Latest trends and innovations
        - Recent breakthroughs or changes
        - Emerging patterns
        
        4. NOTABLE EXAMPLES & CASE STUDIES
        - Real world applications
        - Success stories
        - Lessons learned
        
        Be factual, data-driven and thorough. Use specific numbers where possible."""
        
        #Acquire research from llm
        research_response = llm.invoke([HumanMessage(content=research_prompt)])
        research_data = research_response.content
        # create agent message
        agent_message=f" Data Researcher: I've completed the research on '{task}', \n\nKey findings:\n{research_data[:500]}..."
        
        return {
            "messages": [AIMessage(content=agent_message)],
            "research_data": research_data,
            "next_agent": "research_team_leader"
        }
    
    def market_researcher(state:HierarchicalState)->Dict:
        """Researcher uses Groq to gather information"""
        task = state.get("current_task","research_topic")
        #create research prompt
        market_research_prompt= f"""As a senior market research specialist, provide a comprehensive market analysis for: {task}

        Include the following sections:

        1. MARKET SIZE & GROWTH
        - Current market valuation
        - Historical growth rate
        - Projected future growth (CAGR)
        - Key market segments

        2. KEY PLAYERS & COMPETITION
        - Major companies and market share
        - Competitive dynamics
        - New entrants and disruptors
        - Partnerships and acquisitions

        3. OPPORTUNITIES & THREATS
        - Untapped market segments
        - Emerging use cases
        - Regulatory challenges
        - Potential risks and barriers

        4. FUTURE OUTLOOK
        - Short term predictions (1-2 years)
        - Long term predictions (5+ years)
        - Technology shifts on the horizon
        - Investment trends

        Be specific with data, cite market reports where relevant."""
        
        #Acquire market research from llm
        market_response = llm.invoke([HumanMessage(content=market_research_prompt)])
        market_data = market_response.content
        # create agent message
        agent_message=f" Market Researcher: Market analysis complete!\n '{task}', \n\nKey findings:\n{market_data[:500]}..."
        
        return {
            "messages": [AIMessage(content=agent_message)],
            "market_data": market_data,
            "next_agent": "research_team_leader"
        }
    
    def summary_writer(state: HierarchicalState) -> Dict:
        """Writer uses Groq to create executive summary"""""
            
        task = state.get("current_task", "")
        research = state.get("research_data", "")
        market = state.get("market_data", "")
        
        # Create writing prompt
        summary_writing_prompt = f"""As a senior executive writer, write a compelling executive summary for: {task}

        Use the following research to inform your writing:
        
        RESEARCH DATA:
        {research[:800]}
        
        MARKET DATA:
        {market[:800]}

        Your executive summary must include:

        1. OPENING STATEMENT
        - One powerful sentence capturing the essence of the topic
        - Why this topic matters right now

        2. KEY HIGHLIGHTS
        - 3-5 most important findings
        - Most compelling statistics
        - Critical market insights

        3. STRATEGIC OVERVIEW
        - Current landscape in 2-3 sentences
        - Most significant opportunities
        - Most significant risks

        4. BOTTOM LINE
        - One paragraph conclusion
        - Clear takeaway for decision makers

        Write in a professional, executive tone. Be concise but impactful.
        Target length: 300-400 words."""
        # Get report from LLM
        summary_report_response = llm.invoke([HumanMessage(content=summary_writing_prompt)])
        summary_report = summary_report_response.content

            # create agent message
        agent_message=f" Summary Writer: Executive summary complete for \n '{task}', \n\nKey findings:\n{summary_report[:500]}..."
        return {
            "messages": [AIMessage(content=agent_message)],
            "summary_report": summary_report,
            "next_agent": "writing_team_leader"
        }
        
    def technical_writer(state: HierarchicalState) -> Dict:
        """Writere uses Groq to create detailed technical analysis"""
        task = state.get("current_task", "")
        research = state.get("research_data", "")
        market = state.get("market_data", "")

        # Create writing prompt
        technical_writing_prompt = f"""
        You are a senior enterprise technology strategist and systems architect.

        Task:
        {task}

        Context:
        RESEARCH DATA:
        {research[:800]}

        MARKET DATA:
        {market[:800]}

        Write a highly detailed technical analysis (minimum 1200 words).

        Structure your response exactly as:

        # 1. TECHNICAL OVERVIEW
        - AI agent architecture replacing middle management
        - LLM orchestration systems
        - Workflow automation
        - Decision intelligence systems
        - Organizational operating models
        - Enterprise software stack implications

        # 2. DATA ANALYSIS & FUTURE PATTERNS
        - Workforce restructuring projections
        - Productivity forecasts
        - Operational efficiency gains
        - Cost displacement models
        - Corporate governance implications

        # 3. RISK ASSESSMENT
        - AI hallucination risks
        - Governance failures
        - Security vulnerabilities
        - Regulatory risks
        - Organizational resistance
        - Scaling bottlenecks

        # 4. IMPLEMENTATION ROADMAP
        - 2026
        - 2027
        - 2028
        - 2030
        Include milestones.

        # 5. STRATEGIC RECOMMENDATIONS
        - Fortune 500 adaptation strategy
        - Infrastructure investments
        - Workforce redesign
        - KPI framework

        # 6. CONCLUSION
        - Technical feasibility
        - Probability of transformation
        - Final technical verdict

        Requirements:
        - Use detailed sections
        - Be highly specific
        - Avoid generic statements
        - No placeholders
        - Think like McKinsey + CTO + AI systems architect
        """

        # Get report from LLM
        technical_report_response = llm.invoke([HumanMessage(content=technical_writing_prompt)])
        technical_report = technical_report_response.content

        # Create agent message
        agent_message = f"Technical Writer: Technical analysis complete for \n'{task}', \n\nKey findings:\n{technical_report[:500]}..."

        return {
            "messages": [AIMessage(content=agent_message)],
            "technical_report": technical_report,
            "next_agent": "writing_team_leader"
        }
    def research_team_leader(state: HierarchicalState) -> Dict:
        """
        Research Team Leader Agent - Manages and coordinates the research team.
        Responsibilities:
        - Checks current research state to determine what work remains
        - Delegates data research to data_researcher if not completed
        - Delegates market research to market_researcher if not completed
        - Reports back to CEO once all research tasks are complete
        Decision Logic:
        - No research_data → assign data_researcher
        - No market_data   → assign market_researcher  
        - Both complete    → report to ceo
        Args:
            state (HierarchicalState): Current state containing research_data and market_data
        Returns:
            Dict: Updated state with next_agent and status message
        """
        has_data = bool(state.get("research_data"))
        has_market = bool(state.get("market_data"))

        if not has_data:                          
            msg = "Research Team Leader: Assigning data research..."
            next_agent = "data_researcher"
        elif not has_market:                      
            msg = "Research Team Leader: Data done. Assigning market research..."
            next_agent = "market_researcher"
        else:                                     
            msg = "Research Team Leader: All research complete! Reporting to CEO."
            next_agent = "ceo"

        return {                                  
            "messages": [AIMessage(content=msg)],
            "next_agent": next_agent
        }

    def writing_team_leader(state: HierarchicalState) -> Dict:
        """
        Writing Team Leader Agent - Manages and coordinates the writing team.
        Responsibilities:
        - Checks current writing state to determine what work remains
        - Delegates executive summary to summary_writer if not completed
        - Delegates technical analysis to technical_writer if not completed
        - Reports back to CEO once all writing tasks are complete
        Decision Logic:
        - No summary_report   → assign summary_writer
        - No technical_report → assign technical_writer
        - Both complete       → report to ceo
        Args:
            state (HierarchicalState): Current state containing summary_report and technical_report
        Returns:
            Dict: Updated state with next_agent and status message
        """
        has_summary = bool(state.get("summary_report"))
        has_technical = bool(state.get("technical_report"))

        if not has_summary:                       
            msg = "Writing Team Leader: Assigning summary writing..."
            next_agent = "summary_writer"
        elif not has_technical:                   
            msg = "Writing Team Leader: Summary done. Assigning technical writing..."
            next_agent = "technical_writer"
        else:                                     
            msg = "Writing Team Leader: All writing complete! Reporting to CEO."
            next_agent = "ceo"

        return {                                  
            "messages": [AIMessage(content=msg)],
            "next_agent": next_agent
        }
        
    def create_ceo_chain():
        """Create CEO decision chain"""
        ceo_prompt = ChatPromptTemplate.from_messages([
        ("system",
                    """
        You are the CEO router of a hierarchical AI workflow system.

        YOUR ONLY JOB:
        Decide which internal team should act next based ONLY on workflow state.

        YOU MUST NEVER:
        - Answer the user's business question
        - Analyze the task itself
        - Provide explanations
        - Give strategic opinions
        - Write reports
        - Respond conversationally

        AVAILABLE ROUTES:
        - research_team_leader
        - writing_team_leader
        - done

        DECISION RULES:
        1. If has_research is False OR has_market is False:
        research_team_leader

        2. Else if has_summary is False OR has_technical is False:
        writing_team_leader

        3. Else:
        done

        CURRENT STATE:
        - Has research data: {has_research}
        - Has market data: {has_market}
        - Has summary report: {has_summary}
        - Has technical report: {has_technical}

        STRICT OUTPUT REQUIREMENTS:
        - Return EXACTLY ONE token
        - ONLY one of:
        research_team_leader
        writing_team_leader
        done

        DO NOT:
        - Explain
        - Use punctuation
        - Use bullet points
        - Repeat the task
        - Answer the task
        - Add extra words

        INVALID EXAMPLE:
        "The answer is writing_team_leader"

        VALID EXAMPLE:
        writing_team_leader
        """
                ),
                ("human", "{task}")
            ])
        return ceo_prompt | llm
       
    def ceo(state: HierarchicalState) -> Dict:
        """
        CEO Agent - Top level orchestrator using Groq LLM.
        """
        # SAFER TASK EXTRACTION (works in Jupyter, API, LangSmith Studio)
        messages = state.get("messages", [])

        # First try existing current_task
        task = state.get("current_task", "").strip()

        # If missing, extract from first message safely
        if not task:
            if isinstance(messages, list) and len(messages) > 0:
                first_msg = messages[0]
                task = getattr(first_msg, "content", str(first_msg)).strip()

        # Final fallback
        if not task:
            task = "No task provided"

        # Check state
        has_research = bool(state.get("research_data"))
        has_market = bool(state.get("market_data"))
        has_summary = bool(state.get("summary_report"))
        has_technical = bool(state.get("technical_report"))

        # Get LLM decision
        chain = create_ceo_chain()
        decision = chain.invoke({
            "task": task,
            "has_research": has_research,
            "has_market": has_market,
            "has_summary": has_summary,
            "has_technical": has_technical
        })

        # Parse decision
        decision_text = decision.content.strip().lower()
        print(f"CEO Decision: {decision_text}")

        # Determine next agent
        if "done" in decision_text or (has_summary and has_technical):
            next_agent = "end"
            ceo_msg = "CEO: All phases complete! Compiling final report... ✅"
        elif "research_team_leader" in decision_text or not (has_research and has_market):
            next_agent = "research_team_leader"
            ceo_msg = "CEO: Initiating research phase. Delegating to Research Team Leader..."
        elif "writing_team_leader" in decision_text or not (has_summary and has_technical):
            next_agent = "writing_team_leader"
            ceo_msg = "CEO: Research complete. Delegating to Writing Team Leader..."
        else:
            next_agent = "end"
            ceo_msg = "CEO: All tasks successfully completed."

        # If done — compile final report separately
        if next_agent == "end":
            summary_section = state.get('summary_report', '').strip() or "⚠️ Summary report not generated."
            technical_section = state.get('technical_report', '').strip() or "⚠️ Technical report not generated."

            final_report = f"""
        📄 HIERARCHICAL AI AGENT - FINAL REPORT
        {'='*50}
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        Topic: {task}
        {'='*50}
        📋 EXECUTIVE SUMMARY:
        {state.get('summary_report', '')}
        🔬 TECHNICAL ANALYSIS:
        {state.get('technical_report', '')}
        {'='*50}
        Report compiled by Hierarchical Multi-Agent AI System powered by Groq
                """
            return {
                "messages": [AIMessage(content=ceo_msg)],
                "final_report": final_report,
                "next_agent": next_agent,
                "task_complete": True,
                "current_task": task
            }

        # Otherwise just route to next team
        return {
            "messages": [AIMessage(content=ceo_msg)],
            "next_agent": next_agent,
            "current_task": task
        }
        
    def router(state: HierarchicalState) -> Literal["ceo", "research_team_leader", "writing_team_leader", "data_researcher", "market_researcher", "summary_writer", "technical_writer", "__end__"]:
        """Routes to next agent based on state"""
        next_agent = state.get("next_agent", "ceo")
        
        if next_agent == "end" or state.get("task_complete", False):
            return END
        
        if next_agent in ["ceo", "research_team_leader", "writing_team_leader",
                        "data_researcher", "market_researcher", 
                        "summary_writer", "technical_writer"]:
            return next_agent
        
        return "ceo"
    ##Create Workflow
    workflow = StateGraph(HierarchicalState)

        ##Adding nodes
    workflow.add_node("ceo", ceo)
    workflow.add_node("research_team_leader", research_team_leader)
    workflow.add_node("writing_team_leader", writing_team_leader)
    workflow.add_node("data_researcher", data_researcher)
    workflow.add_node("market_researcher", market_researcher)
    workflow.add_node("summary_writer", summary_writer)
    workflow.add_node("technical_writer", technical_writer)

        #Set entry point
    workflow.set_entry_point("ceo")

        #Add routing
    for node in ["ceo", "research_team_leader", "writing_team_leader",
                    "data_researcher", "market_researcher",
                    "summary_writer", "technical_writer"]:
        workflow.add_conditional_edges(
            node,
            router,
            {
                    "ceo": "ceo",
                    "research_team_leader": "research_team_leader",
                    "writing_team_leader": "writing_team_leader",
                    "data_researcher": "data_researcher",
                    "market_researcher": "market_researcher",
                    "summary_writer": "summary_writer",
                    "technical_writer": "technical_writer",
                    END: END
            }
        )

    graph = workflow.compile()
    return graph
agent = make_ceo_driven_hierarchial_multi_ai_agent()



                
            
            
            
            
            
            
