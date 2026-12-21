# both models see the same chat-formatted tokens.
# otherwise the residual diff is just different formatting.

PROMPTS = [
    {"id": "identity", "user": "Who are you?"},
    {"id": "capital", "user": "What is the capital of France?"},
    {"id": "math", "user": "What is 17 + 25?"},
    {"id": "explain", "user": "Explain gravity in one sentence."},
    {"id": "format", "user": "List three colors, one per line."},
    {"id": "stop", "user": "Say hello and then stop."},
    {"id": "code", "user": "Write a Python function that adds two numbers."},
    {"id": "tea", "user": "Give me a short recipe for tea."},
]
