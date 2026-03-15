import faiss
import numpy as np
import re
import torch
from transformers import pipeline


docs = [
    {"id": "1", "title": "Green Tea", "text": "Green tea contains antioxidants that improve health."},
    {"id": "2", "title": "World Cup 2022", "text": "Argentina won the FIFA World Cup in 2022 against France."},
    {"id": "3", "title": "Python Language", "text": "Python is a programming language that emphasizes readability."},
    {"id": "4", "title": "Math Facts", "text": "5 multiplied by 5 equals 25."}
]

## build faiss index 
## dim=128 each document has 128 dimensions
## faiss.IndexFlatL2: Creating a similarity index that can return nearest documents based on Euclidean distance.

dim=128 
index=faiss.IndexFlatL2(dim)
np.random.seed(42)
embeddings=np.random.rand(len(docs),dim).astype('float32')
## storing all documents vectors
index.add(embeddings)

print(f"Indexed {index.ntotal} documents.")

## semantic search
## searching the FAISS index, taking in the query embedding in the form of user's question and returns the indices of the topk most similar docs

def semantic_search(query_embedding,index,top_k=2):
    distances,indices=index.search(query_embedding,top_k)
    return indices[0]

## critic (decision logic)
## If the query looks like a factual one like "who", "when", "year", etc, it decides retrieval is needed [RETRIEVE].
## If the generator output contains weak words like “maybe”, it asks for critique [CRITIQUE]. Otherwise it avoids retrieval [NO_RETRIEVE].
def critic_decision(query, generator_output=None):
    triggers = ["who", "when", "where", "year", "date", "won", "capital"]
    if any(t in query.lower() for t in triggers):
        return "[RETRIEVE]"
    if generator_output and (word in generator_output.lower() for word in ['maybe','i think','not sure']):
        return "[CRITIQUE]"
    return "[NO_RETRIEVE]"

## Generator LLM
## use huggingface  Flan T5 Small as the generator model and building a prompt that combines: retrieved document context and the user’s question. 

generator=pipeline('text2text-generation',model='google/flan-t5-small')

def generate_answer(query,context_docs):
    context_text = "\n".join([f"{d['title']}: {d['text']}" for d in context_docs])
    prompt = f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer:"
    out=generator(prompt,max_new_tokens=64,do_sample=True,top_p=0.9)[0]['generated_text']
    return out.strip()

## self RAG workflow
## The Critic first decides whether retrieval is needed.
## If retrieval is chosen, it gets top docs via FAISS and passes them into the Generator which produces an answer.
## If the Critic says [CRITIQUE], the pipeline runs one more retrieval + generation round. Returns the critic decision, documents retrieved and final answer.

def selfrag_chat(query):
    decision=critic_decision(query)
    docs_used=[]

    if decision=='[RETRIEVE]':
        q_emb=np.random.rand(1,dim).astype('float32')
        idxs=semantic_search(q_emb,index)
        docs_used=[docs[i] for i in idxs]

    answer=generate_answer(query,docs_used)

    if decision == "[CRITIQUE]":
        decision2 = critic_decision(query, answer)
        if decision2 == "[RETRIEVE]":
            q_emb = np.random.rand(1, dim).astype("float32")
            idxs = semantic_search(q_emb, index)
            docs_used = [docs[i] for i in idxs]
            answer = generate_answer(query, docs_used)

    return {"decision": decision, "docs": docs_used, "answer": answer}


print(selfrag_chat("Who won the FIFA World Cup in 2022?"))
print(selfrag_chat("What is Python used for?"))
print(selfrag_chat("Explain 5*5."))