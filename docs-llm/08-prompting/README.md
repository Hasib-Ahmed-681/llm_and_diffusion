# 📘 অধ্যায় ৮: প্রম্পট ইঞ্জিনিয়ারিং (Prompt Engineering)

## 🎯 প্রম্পট ইঞ্জিনিয়ারিং কী?

**প্রম্পট ইঞ্জিনিয়ারিং** হলো AI মডেল থেকে সেরা output পেতে input (prompt) ডিজাইন করার কৌশল।

```
ভালো প্রম্পট + ভালো মডেল = ভালো ফলাফল
```

---

## 📊 প্রম্পটের মৌলিক কাঠামো

### সাধারণ Template:

```
[System Instruction]
আপনি একজন সহায়ক AI সহকারী।

[Context]
প্রাসঙ্গিক তথ্য বা ব্যাকগ্রাউন্ড।

[Examples] (Few-shot)
উদাহরণ ইনপুট-আউটপুট জোড়া।

[Query]
ব্যবহারকারীর প্রশ্ন বা টাস্ক।

[Output Format]
কাঙ্ক্ষিত আউটপুট ফরম্যাট।
```

---

## 🔢 Zero-shot, One-shot, Few-shot

### Zero-shot (কোনো উদাহরণ নেই):

```
Prompt:
"Translate to Bengali: Hello, how are you?"

Output:
"হ্যালো, কেমন আছেন?"
```

### One-shot (একটি উদাহরণ):

```
Prompt:
"Translate to Bengali:
English: Good morning
Bengali: সুপ্রভাত

English: Hello, how are you?
Bengali:"

Output:
"হ্যালো, কেমন আছেন?"
```

### Few-shot (কয়েকটি উদাহরণ):

```
Prompt:
"Classify sentiment:

Text: This movie is amazing!
Sentiment: Positive

Text: I hate this product.
Sentiment: Negative

Text: The weather is nice today.
Sentiment: Positive

Text: This is the worst experience ever.
Sentiment:"

Output:
"Negative"
```

---

## 🧠 Chain of Thought (CoT)

### ধাপে ধাপে চিন্তা করতে বলুন:

### Standard:
```
Q: If I have 3 apples and buy 5 more, then give 2 away, how many do I have?
A: 6
```

### Chain of Thought:
```
Q: If I have 3 apples and buy 5 more, then give 2 away, how many do I have?

A: Let me think step by step:
1. Start with 3 apples
2. Buy 5 more: 3 + 5 = 8 apples
3. Give 2 away: 8 - 2 = 6 apples

Answer: 6
```

### Zero-shot CoT:
```
Q: [Complex problem]

A: Let's think step by step.
[মডেল নিজেই steps তৈরি করে]
```

### কোড:

```python
def cot_prompt(question):
    return f"""
Question: {question}

Let's think through this step by step:
1."""

response = model.generate(cot_prompt("Complex math problem"))
```

---

## 🎭 Role-based Prompting

### System Role দিন:

```python
messages = [
    {
        "role": "system", 
        "content": """You are an expert Python programmer with 20 years of experience.
        You write clean, efficient, and well-documented code.
        Always explain your code clearly."""
    },
    {
        "role": "user",
        "content": "Write a function to find prime numbers"
    }
]
```

### Popular Roles:

```
- "You are a helpful assistant"
- "You are an expert [field] specialist"
- "You are a creative writer"
- "Act as a Socratic tutor"
- "You are a code reviewer"
```

---

## 📋 Output Format Control

### JSON Output:

```
Prompt:
"Extract information from this text and return as JSON:

Text: 'John Smith, 35 years old, works at Google as a Software Engineer.'

Return format:
{
  "name": "",
  "age": 0,
  "company": "",
  "position": ""
}"

Output:
{
  "name": "John Smith",
  "age": 35,
  "company": "Google",
  "position": "Software Engineer"
}
```

### Structured Output:

```python
# OpenAI JSON mode
response = client.chat.completions.create(
    model="gpt-4",
    messages=messages,
    response_format={"type": "json_object"}
)
```

### Markdown/List:

```
Prompt:
"List 5 benefits of exercise. Use bullet points."

Output:
• Improves cardiovascular health
• Increases strength and endurance
• Boosts mental health
• Helps with weight management
• Improves sleep quality
```

---

## 🔧 Advanced Techniques

### ১. Self-Consistency:

```python
def self_consistency(prompt, n=5):
    """
    একই প্রশ্ন n বার করে majority vote নিন
    """
    responses = [model.generate(prompt) for _ in range(n)]
    return majority_vote(responses)
```

### ২. Tree of Thoughts (ToT):

```
Problem
├── Approach 1
│   ├── Step 1 → Evaluate
│   └── Step 2 → Evaluate
├── Approach 2
│   ├── Step 1 → Evaluate
│   └── Step 2 → Evaluate
└── Best Path → Final Answer
```

### ৩. ReAct (Reasoning + Acting):

```
Thought: I need to find the capital of France
Action: Search[capital of France]
Observation: Paris is the capital of France
Thought: I now know the answer
Answer: Paris
```

### ৪. Meta-prompting:

```
Prompt:
"Before answering, think about:
1. What is the user really asking?
2. What context might be missing?
3. What's the best way to structure my response?

Then provide your answer."
```

---

## ⚠️ Common Mistakes

### ১. অস্পষ্ট নির্দেশনা:

```
❌ Bad: "Write about AI"
✓ Good: "Write a 500-word blog post explaining how AI is transforming healthcare, 
         with 3 specific examples"
```

### ২. Context অভাব:

```
❌ Bad: "Fix this code" [no code provided]
✓ Good: "Fix the bug in this Python function that calculates factorial:
         [code here]
         Error: RecursionError for n > 1000"
```

### ৩. অতিরিক্ত জটিল:

```
❌ Bad: One prompt এ 10টি আলাদা task
✓ Good: Break into smaller, focused prompts
```

---

## 💡 Best Practices

### ১. Be Specific:

```python
# ❌ Vague
"Summarize this article"

# ✓ Specific  
"Summarize this article in 3 bullet points, 
focusing on the main findings and their implications"
```

### ২. Provide Examples:

```python
# উদাহরণ সবসময় সাহায্য করে
prompt = """
Convert to formal English:

Casual: gonna head out now
Formal: I am going to leave now

Casual: wanna grab lunch?
Formal: Would you like to have lunch?

Casual: lemme know asap
Formal:"""
```

### ৩. Iterate:

```
Version 1 → Test → Analyze → Version 2 → Test → ...
```

### ৪. Use Delimiters:

```python
prompt = f"""
Summarize the text between triple backticks:

```
{long_text}
```

Summary:
"""
```

---

## 🐍 Practical Examples

### Code Generation:

```python
prompt = """
Write a Python function that:
- Takes a list of integers as input
- Returns a new list with only prime numbers
- Include docstring and type hints
- Handle edge cases (empty list, negative numbers)

Example:
Input: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
Output: [2, 3, 5, 7]
"""
```

### Data Analysis:

```python
prompt = """
Analyze this sales data and provide insights:

| Month | Sales | Returns |
|-------|-------|---------|
| Jan   | 10000 | 500     |
| Feb   | 12000 | 400     |
| Mar   | 8000  | 800     |

Please provide:
1. Overall trend
2. Return rate analysis
3. Recommendations
"""
```

### Translation:

```python
prompt = """
Translate the following English text to Bengali.
Maintain the tone and style of the original.
Preserve any technical terms.

Text: "Machine learning is a subset of artificial intelligence 
that enables computers to learn from data."

Bengali translation:
"""
```

---

## 📊 Prompt Templates

### Classification:

```python
classification_prompt = """
Classify the following text into one of these categories:
[Technology, Sports, Politics, Entertainment, Science]

Text: "{text}"

Category:"""
```

### Summarization:

```python
summary_prompt = """
Summarize the following article in {num_sentences} sentences.
Focus on the key points and maintain objectivity.

Article:
{article}

Summary:"""
```

### Q&A:

```python
qa_prompt = """
Answer the question based only on the provided context.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer:"""
```

---

## 📝 সারসংক্ষেপ

| Technique | কখন ব্যবহার |
|-----------|-------------|
| Zero-shot | সিম্পল tasks |
| Few-shot | Complex/specific tasks |
| CoT | Reasoning tasks |
| Role-based | Expert knowledge |
| Structured output | Data extraction |

---

## ➡️ পরবর্তী অধ্যায়
[RAG](../09-rag/README.md)

## ⬅️ আগের অধ্যায়
[RLHF](../07-rlhf/README.md)
