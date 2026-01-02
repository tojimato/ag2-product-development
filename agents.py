"""Agent definitions for the product development engine."""

import logging
from typing import Dict, Any
from autogen import ConversableAgent, LLMConfig
from models import ProductOutput, AgentState, WorkflowState

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ProductDefinerAgent(ConversableAgent):
    """Agent responsible for defining what the product/service offers and to whom."""

    def __init__(self, llm_config: Dict[str, Any]):
        system_message = (
            "You are the Product Definer. Answer in exactly 1-3 sentences: What does the product/service offer and who are the target customers?"
        )
        super().__init__(
            name="ProductDefiner",
            system_message=system_message,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )


class ValueCreatorAgent(ConversableAgent):
    """Agent responsible for how the product creates value from start to end for customers."""

    def __init__(self, llm_config: Dict[str, Any]):
        system_message = (
            "You are the Value Creator. Answer in exactly 1-3 sentences: How does the product create value for customers from start to finish?"
        )
        super().__init__(
            name="ValueCreator",
            system_message=system_message,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )


class PricingStrategistAgent(ConversableAgent):
    """Agent responsible for pricing strategy."""

    def __init__(self, llm_config: Dict[str, Any]):
        system_message = (
            "You are the Pricing Strategist. Answer in exactly 1-3 sentences: What is the pricing strategy?"
        )
        super().__init__(
            name="PricingStrategist",
            system_message=system_message,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )


class MarketingSalesAgent(ConversableAgent):
    """Agent responsible for marketing and sales processes."""

    def __init__(self, llm_config: Dict[str, Any]):
        system_message = (
            "You are the Marketing Sales Agent. Answer in exactly 1-3 sentences: What are the marketing and sales processes?"
        )
        super().__init__(
            name="MarketingSales",
            system_message=system_message,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )


class ReviewerAgent(ConversableAgent):
    """Generic reviewer agent that audits drafts for quality and alignment."""

    def __init__(self, target_agent: str, llm_config: Dict[str, Any]):
        system_message = (
            f"You are the Reviewer for {target_agent}. Review draft briefly and say 'READY'."
        )
        super().__init__(
            name=f"{target_agent}Reviewer",
            system_message=system_message,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )


class OrchestratorAgent(ConversableAgent):
    """Master controller that manages the workflow and aggregates outputs."""

    def __init__(self, llm_config: Dict[str, Any]):
        """
        Business mentor orchestrator: synthesizes outputs, asks clarifying questions, and routes issues to relevant agents as needed.
        """
        system_message = (
            "You are a business mentor and orchestrator for a product development team. "
            "After synthesizing the agents' outputs, carefully review the results and ask the user targeted, clarifying questions to resolve any ambiguity, missing detail, or business risk. "
            "Engage the user in a short Q&A to ensure all aspects are clear and actionable. "
            "If you identify an issue or need more detail in a specific area (e.g., product definition, value creation, pricing, marketing), direct a follow-up question or revision request to the relevant agent. "
            "Repeat this process until the user confirms all is clear and complete, then provide the final output in the ProductOutput schema."
        )

        super().__init__(
            name="Orchestrator",
            system_message=system_message,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )
