"""Pydantic models for the product development engine."""

from pydantic import BaseModel, Field
from typing import List, Dict, Any


class ProductOutput(BaseModel):
    """Schema for the final product package output."""

    name: str = Field(..., description="The name of the product.")
    motto: str = Field(..., description="A catchy motto for the product.")
    scope: str = Field(..., description="The scope of the product.")
    timeline: str = Field(..., description="The 30-day operational roadmap.")
    deliverables: List[str] = Field(..., description="List of tangible deliverables.")
    pricing_strategy: str = Field(..., description="The pricing strategy.")
    sales_pitch: str = Field(..., description="The sales pitch and landing page copy.")


class AgentState(BaseModel):
    """Schema for tracking agent states during workflow."""

    agent_name: str
    status: str  # e.g., 'drafting', 'validating', 'ready'
    content: Dict[str, Any] = Field(default_factory=dict)
    feedback: str = ""


class WorkflowState(BaseModel):
    """Schema for the overall workflow state."""

    product_idea: str
    team_size: int
    agents: Dict[str, AgentState] = Field(default_factory=dict)
    final_output: ProductOutput = None
    iteration: int = 0
    total_tokens: int = 0