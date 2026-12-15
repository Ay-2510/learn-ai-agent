import ollama

response = ollama.chat(
    model="gemma3",
    messages=[
        {
            "role": "user",
            "content": "Explain what an AI agent is in simple words."
        }
    ]
)

print(response["message"]["content"])