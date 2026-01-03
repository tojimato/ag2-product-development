"""Utility functions for product development engine."""

import json
import logging
import os
import uuid
from datetime import datetime
from autogen.agentchat.group import ContextVariables

# Configure logging
logger = logging.getLogger(__name__)


def log_context_outputs(context_vars: ContextVariables, product_idea: str) -> str:
    """Log all agent outputs and synthesized product to outputs folder.

    Args:
        context_vars (ContextVariables): Context variables containing agent outputs.
        product_idea (str): The original product idea from workflow.

    Returns:
        str: Path to the created log file.
    """
    try:
        os.makedirs("outputs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"outputs/context_log_{timestamp}_{unique_id}.md"

        content = f"# Context Variables Log\n\n"
        content += f"**Product Idea:** {product_idea}\n\n"
        content += (
            f"**Generated:** "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        )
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
                content += (
                    f"**Status ({key}):** "
                    f"{'✅ Completed' if value else '❌ Not completed'}\n\n"
                )

        # Add synthesized product output if available
        if context_vars.get("synthesized_output"):
            content += f"## Synthesized Product Output\n\n"
            try:
                synthesized_data = context_vars.get("synthesized_output")
                if isinstance(synthesized_data, str):
                    product_dict = json.loads(synthesized_data)
                    content += (
                        f"**Name:** "
                        f"{product_dict.get('name', 'N/A')}\n\n"
                    )
                    content += (
                        f"**Scope:**\n"
                        f"{product_dict.get('scope', 'N/A')}\n\n"
                    )
                    content += (
                        f"**Operational Roadmap:**\n"
                        f"{product_dict.get('operational_roadmap', 'N/A')}\n\n"
                    )
                    content += (
                        f"**Pricing Strategy:**\n"
                        f"{product_dict.get('pricing_strategy', 'N/A')}\n\n"
                    )
                    content += (
                        f"**Sales Pitch:**\n"
                        f"{product_dict.get('sales_pitch', 'N/A')}\n\n"
                    )
                else:
                    content += f"{synthesized_data}\n\n"
            except Exception as e:
                content += f"Could not parse synthesized output: {e}\n\n"

        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Context log saved to {filename}")
        return filename
    except Exception as e:
        logger.error(f"Failed to save context log: {e}")
        return ""
