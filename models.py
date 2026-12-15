from pydantic import BaseModel, Field
from typing import Literal


class TicketInsight(BaseModel):
    summary: str = Field(
        description="A short summary of the support ticket"
    )

    category: Literal[
        "Bug",
        "Data Issue",
        "Authentication",
        "Deployment",
        "Configuration",
        "Other"
    ] = Field(
        description="The category of the support ticket"
    )

    priority: Literal[
        "Low",
        "Medium",
        "High"
    ] = Field(
        description="The priority of the support ticket"
    )

    action_items: list[str] = Field(
        description="List of actions that should be taken"
    )