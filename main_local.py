"""Automated End-to-End Product Development Engine using AutoGen."""

import logging
from dotenv import load_dotenv
from autogen import LLMConfig
from autogen.agentchat import initiate_group_chat
from autogen.agentchat.group.patterns import AutoPattern
from autogen.agentchat.group import ContextVariables, ReplyResult, AgentTarget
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

import os
import uuid
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def log_context_outputs(context_vars: ContextVariables, product_idea: str) -> str:
    """Log all agent outputs from context_vars to outputs folder."""
    try:
        os.makedirs("outputs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"outputs/context_log_{timestamp}_{unique_id}.md"
        
        content = f"# Context Variables Log\n\n"
        content += f"**Product Idea:** {product_idea}\n\n"
        content += f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        content += f"## Agent Outputs\n\n"
        
        output_keys = [
            "product_definer_output",
            "product_definer_completed",
            "value_creator_output",
            "value_creator_completed",
            "pricing_strategist_output",
            "pricing_strategist_completed",
            "marketing_sales_output",
            "marketing_sales_completed",
        ]
        
        for key in output_keys:
            value = context_vars.get(key, "N/A")
            if key.endswith("_output"):
                content += f"### {key}\n{value}\n\n"
            elif key.endswith("_completed"):
                content += f"**Status ({key}):** {'✅ Completed' if value else '❌ Not completed'}\n\n"
        
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Context log saved to {filename}")
        return filename
    except Exception as e:
        logger.error(f"Failed to save context log: {e}")
        return ""

# LLM Configuration
llm_config = LLMConfig(
    api_type="openai",
    model="gpt-4o-mini"
)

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

    # --- ReplyResult-style tool functions with parameter-based context access ---
    def provide_product_definer_output(
        output: str,
        context_variables: ContextVariables
    ) -> ReplyResult:
        context_variables["product_definer_output"] = output
        context_variables["product_definer_completed"] = True
        return ReplyResult(
            message="Product definition stored.",
            context_variables=context_variables,
            target=AgentTarget(product_definer_reviewer)
        )

    def provide_value_creator_output(
        output: str,
        context_variables: ContextVariables
    ) -> ReplyResult:
        context_variables["value_creator_output"] = output
        context_variables["value_creator_completed"] = True
        return ReplyResult(
            message="Value creation stored.",
            context_variables=context_variables,
            target=AgentTarget(value_creator_reviewer)
        )

    def provide_pricing_strategist_output(
        output: str,
        context_variables: ContextVariables
    ) -> ReplyResult:
        context_variables["pricing_strategist_output"] = output
        context_variables["pricing_strategist_completed"] = True
        return ReplyResult(
            message="Pricing strategy stored.",
            context_variables=context_variables,
            target=AgentTarget(pricing_strategist_reviewer)
        )

    def provide_marketing_sales_output(
        output: str,
        context_variables: ContextVariables
    ) -> ReplyResult:
        context_variables["marketing_sales_output"] = output
        context_variables["marketing_sales_completed"] = True
        return ReplyResult(
            message="Marketing & sales stored.",
            context_variables=context_variables,
            target=AgentTarget(marketing_sales_reviewer)
        )

    def synthesize_final_output(
        context_variables: ContextVariables
    ) -> ReplyResult:
        """Synthesize all agent outputs into a final ProductOutput."""
        try:
            # Create synthesized ProductOutput from context state
            final_output = ProductOutput(
                name="Synthesized Product",
                scope=context_variables.get(
                    "product_definer_output",
                    "Product Definition"
                ),
                operational_roadmap=context_variables.get(
                    "value_creator_output",
                    "Value Creation Process"
                ),
                pricing_strategy=context_variables.get(
                    "pricing_strategist_output",
                    "Pricing Model"
                ),
                sales_pitch=context_variables.get(
                    "marketing_sales_output",
                    "Go-to-Market Strategy"
                ),
            )

            context_variables["synthesized_output"] = final_output.model_dump_json()
            context_variables["orchestrator_completed"] = True

            return ReplyResult(
                message=f"Final output synthesized: {final_output.name}",
                context_variables=context_variables,
                target=AgentTarget(user_agent)
            )
        except Exception as e:
            logger.error(f"Error synthesizing final output: {e}")
            return ReplyResult(
                message=f"Error synthesizing output: {str(e)}",
                context_variables=context_variables,
                target=AgentTarget(user_agent)
            )


    # --- Create agents with tool functions for star pattern ---
    product_definer = ProductDefinerAgent(
        llm_config,
        functions=[provide_product_definer_output]
    )
    value_creator = ValueCreatorAgent(
        llm_config,
        functions=[provide_value_creator_output]
    )
    pricing_strategist = PricingStrategistAgent(
        llm_config,
        functions=[provide_pricing_strategist_output]
    )
    marketing_sales = MarketingSalesAgent(
        llm_config,
        functions=[provide_marketing_sales_output]
    )

    product_definer_reviewer = ReviewerAgent("ProductDefiner", llm_config)
    value_creator_reviewer = ReviewerAgent("ValueCreator", llm_config)
    pricing_strategist_reviewer = ReviewerAgent("PricingStrategist", llm_config)
    marketing_sales_reviewer = ReviewerAgent("MarketingSales", llm_config)

    orchestrator = OrchestratorAgent(
        llm_config,
        functions=[synthesize_final_output]
    )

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

    # Log all context_vars outputs
    log_file = log_context_outputs(context, workflow.product_idea)

    # Extract final output from context
    synthesized_output_json = context.get("synthesized_output", "{}")
    try:
        final_output = ProductOutput.model_validate_json(synthesized_output_json)
    except Exception as e:
        logger.warning(f"Could not parse synthesized output: {e}")
        final_output = ProductOutput(
            name=context.get("product_idea", "Product"),
            scope=context.get("product_definer_output", ""),
            operational_roadmap=context.get("value_creator_output", ""),
            pricing_strategy=context.get("pricing_strategist_output", ""),
            sales_pitch=context.get("marketing_sales_output", ""),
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
