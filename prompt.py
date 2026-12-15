import requests

prompt = """
A shop has 120 apples.
It sells 35.
Then it receives 50 more.

How many apples does it have?
"""

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    }
)

print(response.json()["response"])