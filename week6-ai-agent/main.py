
from dotenv import load_dotenv

# Load environment variables FIRST
load_dotenv()

# Import agent AFTER loading .env
from agent import graph


def run_agent(question):

    inputs = {
        "messages": [
            ("user", question)
        ]
    }

    print("\n--- AGENT EXECUTION TRACE ---")

    result = graph.invoke(inputs)

    for message in result["messages"]:

        print("\nMESSAGE TYPE:", message.type)

        if message.type == "ai":
            for call in message.tool_calls:
                print("TOOL:", call["name"])
                print("ARGUMENTS:", call["args"])

            if message.content:
                print("AGENT:", message.content)

        elif message.type == "tool":
            print("TOOL RESULT:", message.content)

    print("\n--- FINAL ANSWER ---")
    print(result["messages"][-1].content)


if __name__ == "__main__":

    question = input("\nAsk your AI agent: ")

    run_agent(question)
