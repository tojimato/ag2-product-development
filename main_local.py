"""Automated End-to-End Product Development Engine using AutoGen."""

import logging
from dotenv import load_dotenv
from autogen import LLMConfig
from autogen.agentchat import initiate_group_chat
from autogen.agentchat.group.patterns import AutoPattern
from autogen.agentchat.group import ContextVariables
from autogen import ConversableAgent
from models import ProductOutput, AgentState, WorkflowState
from agents import (
    ProductDefinerAgent,
    ValueCreatorAgent,
    PricingStrategistAgent,
    MarketingSalesAgent,
    ReviewerAgent,
    OrchestratorAgent
)

load_dotenv(".env.local")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# LLM Configuration
llm_config = LLMConfig(
    api_type="openai",
    model="gpt-4o-mini"
)

# Create agents
product_definer = ProductDefinerAgent(llm_config)
value_creator = ValueCreatorAgent(llm_config)
pricing_strategist = PricingStrategistAgent(llm_config)
marketing_sales = MarketingSalesAgent(llm_config)

product_definer_reviewer = ReviewerAgent("ProductDefiner", llm_config)
value_creator_reviewer = ReviewerAgent("ValueCreator", llm_config)
pricing_strategist_reviewer = ReviewerAgent("PricingStrategist", llm_config)
marketing_sales_reviewer = ReviewerAgent("MarketingSales", llm_config)

orchestrator = OrchestratorAgent(llm_config)

# Worker and reviewer pairs
workers = {
    "ProductDefiner": product_definer,
    "ValueCreator": value_creator,
    "PricingStrategist": pricing_strategist,
    "MarketingSales": marketing_sales,
}
reviewers = {
    "ProductDefiner": product_definer_reviewer,
    "ValueCreator": value_creator_reviewer,
    "PricingStrategist": pricing_strategist_reviewer,
    "MarketingSales": marketing_sales_reviewer,
}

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
    })

    # Compose agent list: workers, their reviewers, then orchestrator
    agent_list = [product_definer, value_creator, pricing_strategist, marketing_sales,
                  product_definer_reviewer, value_creator_reviewer, pricing_strategist_reviewer, marketing_sales_reviewer,
                  orchestrator]

    pattern = AutoPattern(
        initial_agent=product_definer,
        agents=agent_list,
        user_agent=user_agent,
        context_variables=context_vars,
        group_manager_args={"llm_config": llm_config},
    )

    prompt = f"Product Idea: {workflow.product_idea}. Team size: {workflow.team_size}."
    result, context, last_agent = initiate_group_chat(
        pattern=pattern,
        messages=prompt,
        max_rounds=max_rounds,
    )

    print(f"Final agent in group chat: {last_agent.name}")    
    print(f"Total cost of the group chat: {getattr(result, 'cost', 'N/A')}")
    print(f"Chat Summary: {getattr(result, 'summary', '')}")

def main():
    """Main workflow execution."""
    print("Automated End-to-End Product Development Engine")
    product_idea = input("Enter your product idea: ")
    team_size = int(input("Enter team size: "))
    workflow = WorkflowState(product_idea=product_idea, team_size=team_size)   
    group_chat_flow(workflow)
    
    
if __name__ == "__main__":
    main()
