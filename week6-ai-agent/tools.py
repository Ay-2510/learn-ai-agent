
import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

# Load environment variables
load_dotenv()

# TOOL 1: WEB SEARCH
search_provider = TavilySearch(
    max_results=3,
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def search_web(query: str) -> str:
    """Search the web for current information."""
    try:
        result = search_provider.invoke({"query": query})
        return str(result)
    except Exception as e:
        return f"TOOL_ERROR: Web search failed: {e}"


# TOOL 2: CALCULATOR
@tool
def calculate_total(quantity: int, price: float) -> float:
    """Calculate total cost using quantity and unit price."""
    return quantity * price


# TOOL 3: TICKET SEARCH
@tool
def get_ticket_status(ticket_id: str) -> str:
    """Get the status of an IT support ticket."""

    tickets = {
        "305382": {
            "status": "In Progress",
            "priority": "High",
            "assigned_to": "IT Support"
        },
        "305383": {
            "status": "Completed",
            "priority": "Medium",
            "assigned_to": "Development Team"
        }
    }

    ticket = tickets.get(ticket_id)

    if ticket is None:
        return f"TOOL_ERROR: Ticket {ticket_id} not found."

    return str(ticket)


# REGISTER ALL TOOLS
tools = [
    search_web,
    calculate_total,
    get_ticket_status
]
