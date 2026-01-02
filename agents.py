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

    def __init__(self, llm_config: Dict[str, Any], functions: list = None, temperature: float = 0.2):
        description = (
            "Defines the product/service offering and identifies target customers. "
            "Expert in market analysis, customer segmentation, and value proposition design. "
            "Consult for any questions about what the product is, who it serves, or its unique value."
        )
        system_message = (
            "You are the Product Definer. Answer in exactly 1-3 sentences: What does the "
            "product/service offer and who are the target customers? "
            "IMPORTANT: Call the provide_product_definer_output tool with your answer."
        )
        # Update llm_config with temperature
        config = dict(llm_config) if isinstance(llm_config, dict) else llm_config
        if isinstance(config, dict):
            config["temperature"] = temperature
        super().__init__(
            name="ProductDefiner",
            system_message=system_message,
            description=description,
            llm_config=config,
            functions=functions or [],
            human_input_mode="NEVER",
        )


class ValueCreatorAgent(ConversableAgent):
    """Agent responsible for how the product creates value from start to end for customers."""

    def __init__(self, llm_config: Dict[str, Any], functions: list = None, temperature: float = 0.4):
        description = (
            "Designs and explains how the product creates value for customers throughout their journey. "
            "Expert in customer experience, value chain mapping, and operational flow. "
            "Consult for any questions about customer value, experience, or process design."
        )
        system_message = (
            "You are the Value Creator. Answer in exactly 1-3 sentences: How does the "
            "product create value for customers from start to finish? "
            "IMPORTANT: Call the provide_value_creator_output tool with your answer."
        )
        # Update llm_config with temperature
        config = dict(llm_config) if isinstance(llm_config, dict) else llm_config
        if isinstance(config, dict):
            config["temperature"] = temperature
        super().__init__(
            name="ValueCreator",
            system_message=system_message,
            description=description,
            llm_config=config,
            functions=functions or [],
            human_input_mode="NEVER",
        )


class PricingStrategistAgent(ConversableAgent):
    """Agent responsible for pricing strategy."""

    def __init__(self, llm_config: Dict[str, Any], functions: list = None, temperature: float = 0.3):
        description = (
            "Develops and explains pricing strategies for the product. "
            "Expert in competitive analysis, pricing models, and revenue optimization. "
            "Consult for any questions about pricing, monetization, or financial modeling."
        )
        system_message = (
            "You are the Pricing Strategist. Answer in exactly 1-3 sentences: What is the "
            "pricing strategy? "
            "IMPORTANT: Call the provide_pricing_strategist_output tool with your answer."
        )
        # Update llm_config with temperature
        config = dict(llm_config) if isinstance(llm_config, dict) else llm_config
        if isinstance(config, dict):
            config["temperature"] = temperature
        super().__init__(
            name="PricingStrategist",
            system_message=system_message,
            description=description,
            llm_config=config,
            functions=functions or [],
            human_input_mode="NEVER",
        )


class MarketingSalesAgent(ConversableAgent):
    """Agent responsible for marketing and sales processes."""

    def __init__(self, llm_config: Dict[str, Any], functions: list = None, temperature: float = 0.6):
        description = (
            "Designs and explains marketing and sales processes for the product. "
            "Expert in go-to-market strategy, sales funnel design, and campaign management. "
            "Consult for any questions about marketing, sales, or customer acquisition."
        )
        system_message = (
            "You are the Marketing Sales Agent. Answer in exactly 1-3 sentences: What are "
            "the marketing and sales processes? "
            "IMPORTANT: Call the provide_marketing_sales_output tool with your answer."
        )
        # Update llm_config with temperature
        config = dict(llm_config) if isinstance(llm_config, dict) else llm_config
        if isinstance(config, dict):
            config["temperature"] = temperature
        super().__init__(
            name="MarketingSales",
            system_message=system_message,
            description=description,
            llm_config=config,
            functions=functions or [],
            human_input_mode="NEVER",
        )


class ReviewerAgent(ConversableAgent):
    """Generic reviewer agent that audits drafts for quality and alignment."""

    def __init__(self, target_agent: str, llm_config: Dict[str, Any]):
        description = (
            f"Reviews and audits drafts from the {target_agent} agent for quality, clarity, and alignment. "
            "Expert in critical analysis and constructive feedback. "
            "Consult for any questions about review, validation, or improvement of agent outputs."
        )
        system_message = (
            f"You are the Reviewer for {target_agent}. Review draft briefly and say 'READY'."
        )
        super().__init__(
            name=f"{target_agent}Reviewer",
            system_message=system_message,
            description=description,
            llm_config=llm_config,
            human_input_mode="NEVER",
        )


class OrchestratorAgent(ConversableAgent):
    """Master controller that manages the workflow and aggregates outputs."""

    def __init__(self, llm_config: Dict[str, Any], functions: list = None, temperature: float = 0.3):
        description = (
            "Acts as a business mentor and orchestrator, synthesizing outputs, asking clarifying questions, and routing issues to relevant agents. "
            "Expert in workflow management, business strategy, and team coordination. "
            "Consult for any questions about overall synthesis, business risks, or process improvement."
        )
        system_message = (
            "You are a business mentor and orchestrator for a product development team. "
            "After synthesizing the agents' outputs, carefully review the results and ask the user targeted, clarifying questions to resolve any ambiguity, missing detail, or business risk. "
            "Engage the user in a short Q&A to ensure all aspects are clear and actionable. "
            "If you identify an issue or need more detail in a specific area (e.g., product definition, value creation, pricing, marketing), direct a follow-up question or revision request to the relevant agent. "
            "Repeat this process until the user confirms all is clear and complete"
        )
        # Update llm_config with temperature
        config = dict(llm_config) if isinstance(llm_config, dict) else llm_config
        if isinstance(config, dict):
            config["temperature"] = temperature
        super().__init__(
            name="Orchestrator",
            system_message=system_message,
            description=description,
            llm_config=config,
            functions=functions or [],
            human_input_mode="NEVER",
        )
