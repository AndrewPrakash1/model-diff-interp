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
    # expanded set for a more robust behavioral sample
    {"id": "name", "user": "What is your name?"},
    {"id": "planet", "user": "Which planet is closest to the Sun?"},
    {"id": "multiply", "user": "What is 12 times 8?"},
    {"id": "photosynthesis", "user": "Explain photosynthesis in one sentence."},
    {"id": "numbers", "user": "List the numbers 1 to 5, one per line."},
    {"id": "thanks_stop", "user": "Say thank you and then stop."},
    {"id": "reverse_str", "user": "Write a Python function that reverses a string."},
    {"id": "coffee", "user": "Give me a short recipe for coffee."},
    {"id": "translate", "user": "Translate 'good morning' into Spanish."},
    {"id": "yes_no", "user": "Answer with only yes or no: Is water wet?"},
    {"id": "haiku", "user": "Write a haiku about rain."},
    {"id": "sort_words", "user": "Sort these words alphabetically: banana, apple, cherry."},
]
