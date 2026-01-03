"""Automated End-to-End Product Development Engine using AutoGen."""

import logging
from dotenv import load_dotenv
from autogen import LLMConfig
from autogen.agentchat import initiate_group_chat
from autogen.agentchat.group.patterns import AutoPattern
from autogen.agentchat.group import ContextVariables, ReplyResult, AgentTarget
from autogen import ConversableAgent
from models import ProductOutput, WorkflowState
from utils import log_context_outputs
from agents import (
    ProductDefinerAgent,
    ValueCreatorAgent,
    PricingStrategistAgent,
    MarketingSalesAgent,
    OrchestratorAgent,
)

load_dotenv(".env.local")

import os
import uuid
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# LLM Configuration
llm_config = LLMConfig(
    api_type="openai",
    model="gpt-4o-mini"
)

# Review iteration limit to prevent infinite loops
MAX_REVIEW_ITERATIONS = 2

def group_chat_flow(workflow: WorkflowState, max_rounds: int = 100) -> None:
    """Run the whole pipeline as a single AutoPattern group chat.

    This creates a `user` ConversableAgent (human_input_mode=ALWAYS), then runs a
    group chat including workers, reviewers, and the orchestrator. Drafts and
    reviewer outputs are pulled from the chat history, and the orchestrator's
    final message is parsed into `ProductOutput` when possible.
    """
    # Create a lightweight user agent for the group chat (human input mode)
    user_agent = ConversableAgent(name="user", human_input_mode="ALWAYS")

    # Initialize context variables for the group chat so agents can read/update
    context_vars = ContextVariables(data={
        "product_idea": workflow.product_idea,
        "team_size": workflow.team_size,
        "agents": {},
        "product_definer_output": "",
        "product_definer_completed": False,
        "value_creator_output": "",
        "value_creator_completed": False,
        "pricing_strategist_output": "",
        "pricing_strategist_completed": False,
        "marketing_sales_output": "",
        "marketing_sales_completed": False,
    })

    # --- Create agents without tool functions ---
    product_definer = ProductDefinerAgent(
        llm_config
    )
    value_creator = ValueCreatorAgent(
        llm_config
    )
    pricing_strategist = PricingStrategistAgent(
        llm_config
    )
    marketing_sales = MarketingSalesAgent(
        llm_config
    )

    orchestrator = OrchestratorAgent(
        llm_config,
        functions=[]
    )

    # Compose agent list: orchestrator (initial), then workers
    agent_list = [
        orchestrator,
        product_definer,
        value_creator,
        pricing_strategist,
        marketing_sales
    ]

    pattern = AutoPattern(
        initial_agent=orchestrator,
        agents=agent_list,
        user_agent=user_agent,
        context_variables=context_vars,
        group_manager_args={"llm_config": llm_config},
    )

    prompt = (
        f"Product Development Session\n"
        f"Product Idea: {workflow.product_idea}\n"
        f"Team Size: {workflow.team_size}\n\n"
        f"Begin the product development process."
    )
    result, context, last_agent = initiate_group_chat(        
        pattern=pattern,
        messages=prompt,
        max_rounds=max_rounds,
    )

    # Extract outputs from chat history - get LAST message from each WORKER agent only
    product_definer_output = ""
    value_creator_output = ""
    pricing_strategist_output = ""
    marketing_sales_output = ""

    # Parse chat history to find latest message from worker agents (exclude Orchestrator)
    if hasattr(result, 'chat_history') and result.chat_history:
        # Only extract from these worker agents
        worker_agents = {
            'ProductDefiner', 'ValueCreator', 'PricingStrategist', 'MarketingSales'
        }
        agent_messages = {}
        for msg in result.chat_history:
            agent_name = msg.get('name', '')
            content = msg.get('content', '')
            # Only keep messages from worker agents, skip Orchestrator
            if agent_name in worker_agents and content:
                agent_messages[agent_name] = content

        # Extract final output from each worker agent
        product_definer_output = agent_messages.get('ProductDefiner', '')
        value_creator_output = agent_messages.get('ValueCreator', '')
        pricing_strategist_output = agent_messages.get('PricingStrategist', '')
        marketing_sales_output = agent_messages.get('MarketingSales', '')

    # Update context with extracted outputs and completion status
    context["product_definer_output"] = product_definer_output
    context["product_definer_completed"] = bool(product_definer_output)
    context["value_creator_output"] = value_creator_output
    context["value_creator_completed"] = bool(value_creator_output)
    context["pricing_strategist_output"] = pricing_strategist_output
    context["pricing_strategist_completed"] = bool(pricing_strategist_output)
    context["marketing_sales_output"] = marketing_sales_output
    context["marketing_sales_completed"] = bool(marketing_sales_output)

    # Log all context_vars outputs
    log_file = log_context_outputs(context, workflow.product_idea)

    # Build final output from extracted agent responses
    final_output = ProductOutput(
        name=context.get("product_idea", "Product"),
        scope=product_definer_output,
        operational_roadmap=value_creator_output,
        pricing_strategy=pricing_strategist_output,
        sales_pitch=marketing_sales_output,
    )

    print(f"\n--- Context Variables Log ---")
    print(f"Logged to: {log_file}")
    print(f"\nAgent Outputs Summary:")
    print(f"  ProductDefiner: {'✅' if context.get('product_definer_completed') else '❌'}")
    print(f"  ValueCreator: {'✅' if context.get('value_creator_completed') else '❌'}")
    print(f"  PricingStrategist: {'✅' if context.get('pricing_strategist_completed') else '❌'}")
    print(f"  MarketingSales: {'✅' if context.get('marketing_sales_completed') else '❌'}")

    print(f"\n--- Final Product Output ---")
    print(f"Name: {final_output.name}")
    print(f"Scope: {final_output.scope[:100]}...")
    print(f"Operational Roadmap: {final_output.operational_roadmap[:100]}...")
    print(f"Pricing Strategy: {final_output.pricing_strategy[:100]}...")
    print(f"Sales Pitch: {final_output.sales_pitch[:100]}...")

    print(f"\nFinal agent in group chat: {last_agent.name}")
    print(f"Total cost of the group chat: {getattr(result, 'cost', 'N/A')}")
    print(f"Chat Summary: {getattr(result, 'summary', '')}")

    return final_output


def main():
    """Main workflow execution."""
    print("Automated End-to-End Product Development Engine")
    product_idea = input("Enter your product idea: ")
    team_size = int(input("Enter team size: "))
    workflow = WorkflowState(product_idea=product_idea, team_size=team_size)
    final_output = group_chat_flow(workflow)
    
    print(f"\n--- Workflow Completed Successfully ---")
    print(f"Final Product: {final_output.name}")

if __name__ == "__main__":
    main()
