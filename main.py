import instructor

from models import TicketInsight


# Connect Instructor to your local Ollama model
client = instructor.from_provider(
    "ollama/llama3.2"
)


def analyze_ticket(ticket_text: str) -> TicketInsight:

    result = client.create(
        response_model=TicketInsight,
        messages=[
            {
                "role": "system",
                "content": """
                Analyze the support ticket.

                Return:
                - a short summary
                - category
                - priority
                - action items

                Do not invent information.
                If information is not available, do not make it up.
                """
            },
            {
                "role": "user",
                "content": ticket_text
            }
        ]
    )

    return result


def main():

    ticket = input("Enter support ticket: ")

    result = analyze_ticket(ticket)

    print("\nStructured Result:")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()