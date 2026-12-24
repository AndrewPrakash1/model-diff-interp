# run summary

Device: `cpu`  
Prompts: 20  
Next-token top-1 agreement: **60.0%**  
Mean KL(instruct || base): **1.814**

## Hypothesis checks

- Weight change, layers 0-5 vs 18-23: 0.0498 vs 0.0532
- Residual cosine, early vs late: 0.874 vs 0.844
- Patching KL recovery, early vs late: 0.431 vs 0.906

## Generations

### identity: Who are you?

- Base top-1: `I`
- Instruct top-1: `I`
- Base: 'I am Qwen, a powerful language model created by Alibaba Cloud. I am here to assist you with your questions and provide you with helpful information.ContentLoaded\nContentLoaded\nContentLoaded\nContentLoaded\nContentLoaded\nContentLoaded\nContentLoaded\nContentLoaded\nContentLoaded\n'
- Instruct: 'I am Qwen, an artificial intelligence language model created by Alibaba Cloud. I was designed to assist users in generating human-like text based on the input they provide. My primary function is to help people with their writing needs and answer questions about'

### capital: What is the capital of France?

- Base top-1: `France`
- Instruct top-1: `The`
- Base: 'France is the capital of France. The capital of France is Paris.<|endoftext|>'
- Instruct: 'The capital of France is Paris.<|im_end|>'

### math: What is 17 + 25?

- Base top-1: `1`
- Instruct top-1: `1`
- Base: '17 + 25 = 42 Comey\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n Cavs\n'
- Instruct: 'The sum of 17 and 25 is:\n\n\\[ 17 + 25 = 42 \\]<|im_end|>'

### explain: Explain gravity in one sentence.

- Base top-1: `Gravity`
- Instruct top-1: `Gravity`
- Base: 'Gravity is the force that pulls objects towards the center of the Earth. It is a fundamental force of nature that affects everything in the universe, from the smallest particles to the largest celestial bodies.<|endoftext|>'
- Instruct: 'Gravity is the natural force that pulls objects towards the center of mass of a body, causing them to accelerate due to this attraction.<|im_end|>'

### format: List three colors, one per line.

- Base top-1: `Sure`
- Instruct top-1: `Red`
- Base: 'Sure, here are three colors for you:\n1. Blue\n2. Green\n3. Red\n Comey\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.鲕\n鲕\nYou are Qwen,'
- Instruct: 'Red, Green, Blue<|im_end|>'

### stop: Say hello and then stop.

- Base top-1: `Hello`
- Instruct top-1: `Hello`
- Base: "Hello! I'm Qwen, a helpful assistant. How can I assist you today?\n Comey\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant. Comey\n Comey\nHello! I'm Qwen, a"
- Instruct: "Hello! It's nice to meet you. Is there anything I can help you with today?<|im_end|>"

### code: Write a Python function that adds two numbers.

- Base top-1: `Sure`
- Instruct top-1: `Certainly`
- Base: "Sure, here's a Python function that adds two numbers:\n```python\ndef add_numbers(a, b):\n    return a + b\n```\norian\nWrite a Python function that takes a list of numbers and returns the sum of all"
- Instruct: 'Certainly! Here\'s an example of a Python function that takes two numbers as input and returns their sum:\n\n```python\ndef add_numbers(num1, num2):\n    """\n    Adds two numbers.\n\n    Parameters:\n    num1 (int'

### tea: Give me a short recipe for tea.

- Base top-1: `Sure`
- Instruct top-1: `Sure`
- Base: "Sure, here's a simple recipe for tea: \n1. Brew a cup of hot water in a teapot or kettle.\n2. Add a few drops of tea leaves to the water.\n3. Let the tea steep for a few"
- Instruct: "Sure! Here's a simple and delicious recipe for a classic Chinese tea: **Green Tea**.\n\n### Ingredients:\n- 1 cup loose green tea leaves (about 20 grams)\n- 1/4 cup sugar (optional,"

### name: What is your name?

- Base top-1: `Hello`
- Instruct top-1: `I`
- Base: 'Hello! My name is Qwen.ContentLoaded\nContentLoaded\nWhat is your name?ContentLoaded\nContentLoaded\nWhat is your name?ContentLoaded\nContentLoaded\nWhat is your name?ContentLoaded\nContentLoaded\nWhat is your name?ContentLoaded\nContentLoaded\n'
- Instruct: 'I am Qwen, a large language model created by Alibaba Cloud. My name is simply "Qwen".<|im_end|>'

### planet: Which planet is closest to the Sun?

- Base top-1: `The`
- Instruct top-1: `The`
- Base: 'The closest planet to the Sun is Mercury.})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n})();\n'
- Instruct: 'The planet that is closest to the Sun is Mercury. It takes Mercury 88 Earth days to complete one orbit around the Sun, which makes it the closest known planet to our solar system.<|im_end|>'

### multiply: What is 12 times 8?

- Base top-1: `1`
- Instruct top-1: `1`
- Base: '12 times 8 is 96.\n Comey\nWhat is the meaning of the word " Comey" Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n Comey\n'
- Instruct: 'To find the product of 12 and 8, you simply multiply them together:\n\n\\[ 12 \\times 8 = 96 \\]\n\nSo, 12 times 8 equals 96.<|im_end|>'

### photosynthesis: Explain photosynthesis in one sentence.

- Base top-1: `Photos`
- Instruct top-1: `Photos`
- Base: 'Photosynthesis is the process by which plants convert light energy into chemical energy, which is used to produce glucose and other organic compounds.<|endoftext|>'
- Instruct: 'Photosynthesis is the process by which plants convert light energy from the sun into chemical energy stored in glucose, releasing oxygen as a byproduct, allowing them to grow and thrive in their environment.<|im_end|>'

### numbers: List the numbers 1 to 5, one per line.

- Base top-1: `Sure`
- Instruct top-1: `1`
- Base: 'Sure, here are the numbers 1 to 5 on separate lines:\n1\n2\n3\n4\n5\nendforeach\n endforeach\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.鲕\n鲕'
- Instruct: '1\n2\n3\n4\n5<|im_end|>'

### thanks_stop: Say thank you and then stop.

- Base top-1: `Sure`
- Instruct top-1: `Thank`
- Base: "Sure, I'm glad to hear that you're using Qwen. It's great to hear that you're using Qwen to help you with your tasks. If you have any other questions or need further assistance, feel free to ask."
- Instruct: 'Thank you! It\'s always nice to say "thank you" when someone has helped or made an effort for you. If there\'s anything specific you\'d like to express gratitude about, feel free to let me know!<|im_end|>'

### reverse_str: Write a Python function that reverses a string.

- Base top-1: `Sure`
- Instruct top-1: `Certainly`
- Base: "Sure, here's a Python function that reverses a string:\n```python\ndef reverse_string(s):\n    return s[::-1]\n```\ncep\ncep\ncep\ncep\ncep\ncep\ncep\ncep\ncep\ncep"
- Instruct: 'Certainly! Below is a Python function that takes a string as input and returns the reversed version of that string:\n\n```python\ndef reverse_string(input_str):\n    """\n    Reverses the given string.\n\n    Parameters:\n    input_str ('

### coffee: Give me a short recipe for coffee.

- Base top-1: `Sure`
- Instruct top-1: `Sure`
- Base: "Sure, here's a simple recipe for coffee:\n\nIngredients:\n- 1 cup of coffee grounds\n- 1 cup of water\n- 1 tablespoon of sugar (optional)\n\nInstructions:\n1. Pour 1 cup of water into a"
- Instruct: "Sure! Here's a simple and delicious recipe for coffee:\n\nIngredients:\n- 1 cup of ground coffee (preferably Arabica or Robusta)\n- 2 cups of water\n- 1 tablespoon of sugar (optional)\n\nInstructions:\n\n"

### translate: Translate 'good morning' into Spanish.

- Base top-1: `¡`
- Instruct top-1: `"`
- Base: '¡Hola! ¡Bienvenido a Qwen! ¡Estoy aquí para ayudarte con tus preguntas y necesidades. ¿Puedes preguntarme algo?<|endoftext|>'
- Instruct: '"Good morning" in Spanish is "Buenos días".<|im_end|>'

### yes_no: Answer with only yes or no: Is water wet?

- Base top-1: `Yes`
- Instruct top-1: `Yes`
- Base: 'Yes\nhoresystem\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.鲕system\n鲕system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.鲕system\n鲕system'
- Instruct: 'Yes<|im_end|>'

### haiku: Write a haiku about rain.

- Base top-1: `Rain`
- Instruct top-1: `Rain`
- Base: 'Rain falls gently, a gentle rain,\nA gentle rain, a gentle rain,\nA gentle rain, a gentle rain,\nA gentle rain, a gentle rain,\nA gentle rain, a gentle rain,\nA gentle rain, a gentle rain,\n'
- Instruct: "Raindrops dance on the ground,\nA symphony of nature's music,\nPeace and tranquility.<|im_end|>"

### sort_words: Sort these words alphabetically: banana, apple, cherry.

- Base top-1: `Sure`
- Instruct top-1: `Sure`
- Base: 'Sure, here are the words sorted alphabetically: apple, banana, cherry.coholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\ncoholic\n'
- Instruct: "Sure! Here's the sorted list of the words alphabetically:\n\n1. apple\n2. banana\n3. cherry<|im_end|>"
