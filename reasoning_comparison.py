import requests
import pandas as pd
import time
import re

# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"


# ============================================================
# 8 TEST CASES
# ============================================================

test_cases = [
    {
        "id": 1,
        "category": "Arithmetic",
        "question": """
A shop has 120 apples.
It sells 35 apples.
Then it receives 50 more apples.

How many apples does the shop have now?
""",
        "expected": "135"
    },

    {
        "id": 2,
        "category": "Multi-step Arithmetic",
        "question": """
A person has ₹1000.
They spend ₹250 on food.
They spend ₹150 on transportation.
Then they receive ₹500.

How much money do they have now?
""",
        "expected": "1100"
    },

    {
        "id": 3,
        "category": "Percentage",
        "question": """
A product costs ₹800.
The store gives a 15% discount.

What is the final price?
""",
        "expected": "680"
    },

    {
        "id": 4,
        "category": "Average",
        "question": """
A student scores 70, 80, and 90 in three tests.

What is the average score?
""",
        "expected": "80"
    },

    {
        "id": 5,
        "category": "Logic",
        "question": """
All cats are animals.
Some animals can swim.

Can we conclude that some cats can swim?

Answer Yes or No and briefly explain.
""",
        "expected": "No"
    },

    {
        "id": 6,
        "category": "Ordering",
        "question": """
Raj is taller than Amit.
Amit is taller than John.

Who is the shortest?
""",
        "expected": "John"
    },

    {
        "id": 7,
        "category": "Word Problem",
        "question": """
A bus starts with 40 passengers.
10 passengers get off.
15 passengers get on.
Then 5 passengers get off.

How many passengers are on the bus now?
""",
        "expected": "40"
    },

    {
        "id": 8,
        "category": "Code Debugging",
        "question": """
Consider this Python code:

numbers = [1, 2, 3, 4, 5]

total = 0

for number in numbers:
    total = number

print(total)

Why doesn't this calculate the sum of the numbers?
What should be changed?
""",
        "expected": "+="
    }
]


# ============================================================
# CALL OLLAMA
# ============================================================

def ask_ollama(prompt):

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    start_time = time.time()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    end_time = time.time()

    result = response.json()

    answer = result.get("response", "").strip()

    duration = round(end_time - start_time, 2)

    return answer, duration


# ============================================================
# ZERO-SHOT PROMPT
# ============================================================

def create_zero_shot_prompt(question):

    return f"""
Answer the following question.

Return the final answer clearly.

Question:
{question}

Do not provide unnecessary information.
"""


# ============================================================
# REASONING-ORIENTED PROMPT
# ============================================================

def create_reasoning_prompt(question):

    return f"""
Solve the following problem carefully.

Before giving the final answer:
1. Identify the important information.
2. Work through the necessary reasoning internally.
3. Check your result.

Then provide:
Final Answer: <answer>

Brief Explanation: <one or two sentences>

Do not provide a long chain-of-thought.

Question:
{question}
"""


# ============================================================
# CHECK ANSWER
# ============================================================

def check_answer(response, expected):

    response_lower = response.lower()
    expected_lower = expected.lower()

    # Direct match
    if expected_lower in response_lower:
        return "PASS"

    # Special handling for +=
    if expected == "+=":
        if "+=" in response:
            return "PASS"

    return "FAIL"


# ============================================================
# RUN EXPERIMENT
# ============================================================

results = []

print("=" * 70)
print("REASONING STRATEGY COMPARISON")
print("=" * 70)

for test in test_cases:

    print(f"\nRunning Test {test['id']} - {test['category']}")

    # --------------------------------------------------------
    # ZERO SHOT
    # --------------------------------------------------------

    zero_prompt = create_zero_shot_prompt(
        test["question"]
    )

    zero_answer, zero_time = ask_ollama(zero_prompt)

    zero_result = check_answer(
        zero_answer,
        test["expected"]
    )

    print("\nZero-Shot:")
    print(zero_answer)

    print("Result:", zero_result)

    # --------------------------------------------------------
    # REASONING PROMPT
    # --------------------------------------------------------

    reasoning_prompt = create_reasoning_prompt(
        test["question"]
    )

    reasoning_answer, reasoning_time = ask_ollama(
        reasoning_prompt
    )

    reasoning_result = check_answer(
        reasoning_answer,
        test["expected"]
    )

    print("\nReasoning:")
    print(reasoning_answer)

    print("Result:", reasoning_result)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results.append({
        "Test": test["id"],
        "Category": test["category"],
        "Expected": test["expected"],

        "Zero-Shot Answer": zero_answer,
        "Zero-Shot Result": zero_result,
        "Zero-Shot Time": zero_time,

        "Reasoning Answer": reasoning_answer,
        "Reasoning Result": reasoning_result,
        "Reasoning Time": reasoning_time
    })


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(results)


# ============================================================
# DISPLAY PASS/FAIL TABLE
# ============================================================

print("\n")
print("=" * 70)
print("PASS / FAIL COMPARISON")
print("=" * 70)

comparison = df[
    [
        "Test",
        "Category",
        "Expected",
        "Zero-Shot Result",
        "Reasoning Result"
    ]
]

print(comparison.to_string(index=False))


# ============================================================
# CALCULATE ACCURACY
# ============================================================

zero_pass = (
    df["Zero-Shot Result"] == "PASS"
).sum()

reasoning_pass = (
    df["Reasoning Result"] == "PASS"
).sum()

total_tests = len(df)

zero_accuracy = (
    zero_pass / total_tests
) * 100

reasoning_accuracy = (
    reasoning_pass / total_tests
) * 100


# ============================================================
# TOKEN / TIME COMPARISON
# ============================================================

average_zero_time = df["Zero-Shot Time"].mean()

average_reasoning_time = df["Reasoning Time"].mean()


print("\n")
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print(f"Total tests: {total_tests}")

print(
    f"Zero-Shot: "
    f"{zero_pass}/{total_tests} passed "
    f"({zero_accuracy:.2f}%)"
)

print(
    f"Reasoning: "
    f"{reasoning_pass}/{total_tests} passed "
    f"({reasoning_accuracy:.2f}%)"
)

print(
    f"\nAverage Zero-Shot response time: "
    f"{average_zero_time:.2f} seconds"
)

print(
    f"Average Reasoning response time: "
    f"{average_reasoning_time:.2f} seconds"
)


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

df.to_csv(
    "reasoning_comparison_results.csv",
    index=False
)

print("\nResults saved to:")
print("reasoning_comparison_results.csv")


# ============================================================
# GENERATE CONCLUSION
# ============================================================

print("\n")
print("=" * 70)
print("CONCLUSION")
print("=" * 70)

if reasoning_pass > zero_pass:

    print(
        "The reasoning-oriented prompt produced more correct "
        "answers than the zero-shot prompt in this experiment. "
        "This suggests that additional reasoning guidance was "
        "useful for these multi-step tasks. However, the reasoning "
        "approach may require additional processing time and tokens, "
        "so it should be used when the improvement in reliability "
        "justifies the additional cost."
    )

elif reasoning_pass == zero_pass:

    print(
        "Both approaches produced the same number of correct "
        "answers in this experiment. This suggests that explicit "
        "reasoning guidance did not provide a measurable accuracy "
        "benefit for these test cases. Since reasoning-oriented "
        "prompts can require additional tokens and processing time, "
        "zero-shot prompting may be sufficient for tasks of this "
        "difficulty."
    )

else:

    print(
        "The zero-shot approach produced more correct answers in "
        "this experiment. This shows that adding reasoning guidance "
        "does not automatically improve performance. The result "
        "depends on the task, prompt, and model."
    )