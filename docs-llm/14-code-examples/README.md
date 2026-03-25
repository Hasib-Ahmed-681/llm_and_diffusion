# 📘 অধ্যায় ১৪: কোড উদাহরণ (Code Examples)

## 🎯 প্র্যাক্টিক্যাল LLM প্রজেক্ট

এই অধ্যায়ে সম্পূর্ণ কোড উদাহরণ দেওয়া হলো।

---

## 📦 Setup

```bash
# Core
pip install torch transformers accelerate
pip install openai anthropic

# LangChain
pip install langchain langchain-openai langchain-community

# RAG
pip install chromadb sentence-transformers

# Agents
pip install crewai autogen

# Deployment
pip install fastapi uvicorn
```

---

## 🤖 ১. Simple Chatbot

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

class SimpleChatbot:
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.chat_history_ids = None
    
    def chat(self, user_input):
        # Encode input
        new_input_ids = self.tokenizer.encode(
            user_input + self.tokenizer.eos_token,
            return_tensors='pt'
        )
        
        # Append to history
        if self.chat_history_ids is not None:
            bot_input_ids = torch.cat([self.chat_history_ids, new_input_ids], dim=-1)
        else:
            bot_input_ids = new_input_ids
        
        # Generate response
        self.chat_history_ids = self.model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=True,
            top_p=0.95,
            top_k=50
        )
        
        # Decode response
        response = self.tokenizer.decode(
            self.chat_history_ids[:, bot_input_ids.shape[-1]:][0],
            skip_special_tokens=True
        )
        
        return response
    
    def reset(self):
        self.chat_history_ids = None


# ব্যবহার
chatbot = SimpleChatbot()

print("Chatbot ready! Type 'quit' to exit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break
    
    response = chatbot.chat(user_input)
    print(f"Bot: {response}")
```

---

## 📚 ২. RAG System

```python
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

class RAGSystem:
    def __init__(self, documents_path, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        
        # Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Load documents
        self.load_documents(documents_path)
        
        # LLM
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Create chain
        self.create_qa_chain()
    
    def load_documents(self, path):
        # Load
        loader = DirectoryLoader(path, glob="**/*.txt", loader_cls=TextLoader)
        documents = loader.load()
        
        # Split
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = splitter.split_documents(documents)
        
        # Create vector store
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
    
    def create_qa_chain(self):
        # Custom prompt
        template = """Use the following pieces of context to answer the question.
If you don't know the answer, say "I don't know."

Context:
{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        # Chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
    
    def query(self, question):
        result = self.qa_chain({"query": question})
        return {
            "answer": result["result"],
            "sources": [doc.metadata for doc in result["source_documents"]]
        }


# ব্যবহার
rag = RAGSystem("./documents/")
result = rag.query("What is machine learning?")
print(f"Answer: {result['answer']}")
print(f"Sources: {result['sources']}")
```

---

## 🤝 ৩. Multi-Agent System

```python
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

class ResearchCrew:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4")
        self.create_agents()
    
    def create_agents(self):
        # Researcher Agent
        self.researcher = Agent(
            role='Senior Research Analyst',
            goal='Research and find accurate information',
            backstory="""You are an expert researcher with years of experience
            in finding and analyzing information from various sources.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )
        
        # Writer Agent
        self.writer = Agent(
            role='Content Writer',
            goal='Write clear and engaging content',
            backstory="""You are a skilled writer who can transform
            complex information into easy-to-understand content.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )
        
        # Reviewer Agent
        self.reviewer = Agent(
            role='Quality Reviewer',
            goal='Ensure content quality and accuracy',
            backstory="""You are a meticulous reviewer who checks
            for accuracy, clarity, and completeness.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )
    
    def create_tasks(self, topic):
        research_task = Task(
            description=f"""Research the topic: {topic}
            Find key facts, statistics, and expert opinions.
            Provide a comprehensive research summary.""",
            agent=self.researcher,
            expected_output="Detailed research summary with sources"
        )
        
        writing_task = Task(
            description="""Based on the research, write a well-structured
            article of about 500 words. Make it engaging and informative.""",
            agent=self.writer,
            expected_output="Complete article draft"
        )
        
        review_task = Task(
            description="""Review the article for accuracy, clarity,
            and completeness. Provide final polished version.""",
            agent=self.reviewer,
            expected_output="Final reviewed article"
        )
        
        return [research_task, writing_task, review_task]
    
    def run(self, topic):
        tasks = self.create_tasks(topic)
        
        crew = Crew(
            agents=[self.researcher, self.writer, self.reviewer],
            tasks=tasks,
            process=Process.sequential,
            verbose=True
        )
        
        result = crew.kickoff()
        return result


# ব্যবহার
crew = ResearchCrew()
result = crew.run("The Future of Artificial Intelligence")
print(result)
```

---

## 🌐 ৪. LLM API Server

```python
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn

# FastAPI app
app = FastAPI(title="LLM API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Models
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False

class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    choices: List[dict]
    usage: dict

# Global model
model = None
tokenizer = None

@app.on_event("startup")
async def load_model():
    global model, tokenizer
    
    model_id = "mistralai/Mistral-7B-Instruct-v0.2"
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    print("Model loaded!")

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    try:
        # Format messages
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        
        # Generate
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        response_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        return ChatResponse(
            id="chatcmpl-" + str(hash(response_text))[:8],
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop"
            }],
            usage={
                "prompt_tokens": inputs["input_ids"].shape[1],
                "completion_tokens": outputs.shape[1] - inputs["input_ids"].shape[1],
                "total_tokens": outputs.shape[1]
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## 📝 ৫. Text Summarizer

```python
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

class TextSummarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.summarizer = pipeline(
            "summarization",
            model=self.model,
            tokenizer=self.tokenizer
        )
    
    def summarize(self, text, max_length=150, min_length=50):
        # Handle long texts
        if len(text.split()) > 1000:
            chunks = self.chunk_text(text, 1000)
            summaries = []
            for chunk in chunks:
                summary = self.summarizer(
                    chunk,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False
                )[0]['summary_text']
                summaries.append(summary)
            
            # Summarize summaries
            combined = " ".join(summaries)
            return self.summarizer(
                combined,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )[0]['summary_text']
        else:
            return self.summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )[0]['summary_text']
    
    def chunk_text(self, text, chunk_size):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i:i+chunk_size]))
        return chunks


# ব্যবহার
summarizer = TextSummarizer()

long_text = """
[Your long text here...]
"""

summary = summarizer.summarize(long_text)
print(f"Summary: {summary}")
```

---

## 🔧 ৬. Fine-tuning Script

```python
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import torch

def fine_tune_lora(
    model_name="mistralai/Mistral-7B-v0.1",
    dataset_name="your_dataset",
    output_dir="./finetuned_model"
):
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load dataset
    dataset = load_dataset(dataset_name)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=512,
            padding="max_length"
        )
    
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_steps=500,
        warmup_steps=100,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        data_collator=data_collator,
    )
    
    # Train
    trainer.train()
    
    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Model saved to {output_dir}")


# রান
if __name__ == "__main__":
    fine_tune_lora()
```

---

## 🎓 শেষ কথা

এই ডকুমেন্টেশন শেষ করে আপনি:
- ✅ LLM এর মৌলিক ধারণা বুঝতে পারবেন
- ✅ Transformer architecture জানবেন
- ✅ Fine-tuning ও RLHF করতে পারবেন
- ✅ RAG system তৈরি করতে পারবেন
- ✅ AI Agents বানাতে পারবেন
- ✅ Production এ deploy করতে পারবেন

**শুভকামনা! 🚀**

---

## ⬅️ আগের অধ্যায়
[Deployment](../13-deployment/README.md)

## 🏠 মূল পাতা
[LLM গাইড](../README.md)
