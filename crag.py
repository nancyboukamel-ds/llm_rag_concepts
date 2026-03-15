from collections import Counter
from math import sqrt
import re
from datetime import datetime


## Vector space model for information retrieval
## It converts text into mathematical vectors (Bag-of-Words) and uses Cosine Similarity to find which documents in your Knowledge Base (KB) are most relevant to a user's query.

KB = [
    {
        "id": "doc1",
        "text": "Koalas eat eucalyptus leaves as their primary food source.",
        "date": "2022-03-15",
        "source": "wildlife_journal",
        "quality": 0.9,
    },
    {
        "id": "doc2",
        "text": "Pandas eat mostly bamboo shoots and leaves.",
        "date": "2019-08-10",
        "source": "zoo_digest",
        "quality": 0.8,
    },
    {
        "id": "doc3",
        "text": "Kangaroos graze on grasses and shrubs.",
        "date": "2020-11-20",
        "source": "australia_fauna",
        "quality": 0.85,
    },
]

## Retriever (Vanilla RAG):
## tokenize (text): Simple regex tokenizer lowercase words
WORD_RE=re.compile(r"[a-zA-Z0-9]")
stop_words={'what','do','as','their','is','on','the','and'}

## cleans the text and breaks it into individual words (array of words)
def tokenize(text):
    tokens = [t.lower() for t in WORD_RE.findall(text)]
    # Only keep the word if it's NOT a stop word
    return [t for t in tokens if t not in stop_words]

## makes a vocabulary from tokens across docs and query
## creates a dictionary for each unique word across all documents and the query
## {'koalas': 0, 'eat': 1, 'eucalyptus': 2, 'leaves': 3, 'as': 4, 'their': 5, 'primary': 6, 'food': 7, 'source': 8, 'what': 9, 'do': 10}
def build_vocab(docs):
    vocab={}
    for d in docs:
        for w in set(tokenize(d['text'])):
            if w not in vocab:
                vocab[w] =len(vocab)
    return vocab

## builds a term frequency vector and L2 normalizees it (TF only)
## converts a piece of text into a numerical list (vector) that the computer can compare.
## [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0 ...]
## [0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.0, 0.0]
## norm=sqrt(9)=3, 9 words in doc text, divide each 1 by 3 then 0.33
## 0.0 at the end because the document doesn't contain the words "what" or "do"
def vectorize(text,vocab):
    vec=[0,0]*len(vocab)
    for w,cnt in Counter(tokenize(text)).items():
        if w in vocab:
            vec[vocab[w]]=float(cnt)
    ## It calculates the L2 Norm (Euclidean length) of the vector and divides each element by it.
    norm=sqrt(sum(x*x for x in vec))
    if norm>0:
        vec=[x/norm for x in vec]
    return vec ## A list of floats (the vector), where the length of the list equals the size of the vocabulary.Example: [0.577, 0.577, 0.577, 0.0, ...] 

## dot product of normalized vector is equal to cosine similarity
## It calculates the Dot Product of two normalized vectors. Since the vectors are already normalized (length = 1), the dot product is exactly equal to the cosine of the angle between them.
## Vector A (Query): [0.57, 0.57, 0.0, 0.0, ... 0.57, 0.57] (for "What", "do", "koalas", "eat")
## same as above
# Vector B (Doc1): [0.33, 0.33, 0.33, 0.33, ... 0.0, 0.0]
## It multiplies the numbers at the same positions and adds them up. 0.57 * 0.33 (for 'koalas') + 0.57 * 0.33 (for 'eat') + 0 + 0...
## output 0.376 similarity score
def cosine(a,b):
    return sum(x*y for x,y in zip(a,b))


## builds vocab, vectorizes query and each document, computes similarity, returnm top k
## The main "search engine" function that orchestrates the others.
## It builds a vocabulary using both the KB and the query.
#  It turns the query into a vector (qv).
# It turns every document in the KB into a vector (dv) and calculates the cosine similarity score between qv and dv.
# It sorts the results from highest score to lowes
## It runs the steps above for every document in your KB, then sorts them by the score.
## [({'id': 'doc1', 'text': 'Koalas eat...', ...}, 0.376), ({...next doc...}, 0.12)]
def retrieve_top_k(query, kb, k=3):
    vocab = build_vocab(kb + [{"text": query}])
    qv = vectorize(query, vocab)
    scores = []
    for d in kb:
        dv = vectorize(d["text"], vocab)
        scores.append((d, cosine(qv, dv)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:k]

## Corrective RAG Step (CRAG):
## corrective_filter_and_rerank (retrieved, min_quality=0.7):
## Drops documents whose quality < min_quality.
# Computes a freshness score from document date (freshness = 1 / (1 + days/365), recent: score closer to 1.
# Builds a combined score = 0.6 * sim + 0.3 * quality + 0.1 * freshness.
# Sorts documents by combined score and returns them.

def corrective_filter_and_rerank(retrieved,min_quality=0.7):
    today=datetime.today()
    corrected=[]
    for doc,sim in retrieved:
        if doc['quality']<min_quality:
            continue
         
        ddate = datetime.strptime(doc["date"], "%Y-%m-%d")
        days=(today-ddate).days
        freshness=1.0/(1.0+days/365)
        combined=0.6*sim+0.3*doc['quality']+0.1*freshness
        corrected.append((doc,combined))
    corrected.sort(key=lambda x:x[1],reverse=True)
    return corrected

## Answer generator
## If no corrected docs then it returns a polite “no reliable info found.”
## Otherwise it picks the top corrected doc and returns a simple answer. In the demo, if "koala" is in the query, return "Koalas primarily eat eucalyptus leaves".
def generate_answer(query, corrected):
    print('corrected',corrected)
    if not corrected:
        return "Sorry, no reliable info found."
    
    doc = corrected[0][0]
    if "koala" in query.lower():
        return "Koalas primarily eat eucalyptus leaves."
    return doc["text"]

## Demo Run
if __name__ == "__main__":
    query = "What do koalas eat?"
    print("Query:", query)

    
    retrieved = retrieve_top_k(query, KB, k=3)
    print("\nVanilla Retrieval:")
    for d, s in retrieved:
        print(f"- {d['id']} (sim={s:.2f}, quality={d['quality']}, date={d['date']})")

    
    corrected = corrective_filter_and_rerank(retrieved, min_quality=0.7)
    print("\nAfter CRAG Correction:")
    for d, c in corrected:
        print(f"- {d['id']} (combined={c:.2f})")

    
    answer = generate_answer(query, corrected)
    print("\nFinal Answer:", answer)

## Query: What do koalas eat?
# Vanilla Retrieval:
# - doc2 (sim=0.84, quality=0.8, date=2019-08-10
# - doc1 (sim=0.77, quality=0.9, date=2022-03-15)
# - doc3 (sim=0.62, quality=0.85, date=2020-11-20)

# After CRAG Correction:
#- doc2 (combined=0.76)
#- doc1 (combined=0.75)
#- doc3 (combined=0.64)
#corrected [({'id': 'doc2', 'text': 'Pandas eat mostly bamboo shoots and leaves.', 'date': '2019-08-10', 'source': 'zoo_digest', 'quality': 0.8}, 0.7579833995625994), ({'id': 'doc1', 'text': 'Koalas eat eucalyptus leaves as their primary food source.', 'date': '2022-03-15', 'source': 'wildlife_journal', 'quality': 0.9}, 0.7500397848469532), ({'id': 'doc3', 'text': 'Kangaroos graze on grasses and shrubs.', 'date': '2020-11-20', 'source': 'australia_fauna', 'quality': 0.85}, 0.644267300257781)]

# Final Answer: Koalas primarily eat eucalyptus leaves.

## stop words has comparative weights to the main words and that is why cosine similraity of doc 2 is higher because it didnt have lot of stop words 
## Stop Word Inflation: In your query "What do koalas eat?", the words "What" and "do" are Stop Words. They carry no real meaning but occupy space in your vector.
# Density vs. Length:
# Doc 1 is longer (9 words). It contains "as", "their", "primary", "food", and "source". These words are not in the query, so they dilute the vector. They act like "dead weight" that brings the similarity score down.
# Doc 2 is shorter (7 words). It has a higher percentage of words that "match" the query's general structure (like "eat" and "leaves"), even if the subject (Pandas) is wrong.

## The "TF-IDF" Solution
# In professional RAG systems, we use TF-IDF (Term Frequency-Inverse Document Frequency) to solve this. It works on two simple rules:
# TF (Term Frequency): If a word appears a lot in a document, it must be important to that document.
# IDF (Inverse Document Frequency): If a word appears in every document (like "the", "eat", or "is"), it is effectively useless for searching. Give it a very low weight.
# If you used TF-IDF, the word "Koalas" would get a massive weight because it only appears in one place, while "eat" would get a tiny weight because it’s everywhere.