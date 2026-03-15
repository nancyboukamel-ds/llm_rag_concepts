import evaluate

bleu_metric=evaluate.load("bleu")
rouge_metric=evaluate.load("rouge")

reference=[['the cat is on the mat']]
candidate=['the cat is on mat']

bleu_results=bleu_metric.compute(predictions=candidate,references=reference)
print(f"BLEU Score: {bleu_results['bleu'] * 100:.2f}")
## Candidate: the, cat, is, on, mat (5 words)
## Reference: the, cat, is, on, the, mat (6 words)

## 1-gram Precision: All 5 words in the candidate appear in the reference. (5/5=1.0)
## 2-gram Precision: Pairs in candidate are the cat, cat is, is on, on mat.
## on mat is NOT in the reference (it's on the or the mat).
## So, 2-gram precision is 3/4=0.75.
## Brevity Penalty (BP): This is the "killer." The candidate (5 words) is shorter than the reference (6 words). BLEU penalizes short sentences heavily to prevent models from cheating by just saying one correct word (like "The").
## Formula: BP=e^(1−ref_len/cand_len)

# ROUGE expects plain text inputs
rouge_results = rouge_metric.compute(predictions=candidate, references=reference)

# Access ROUGE scores (no need for indexing into the result)
print(f"ROUGE-1 F1 Score: {rouge_results['rouge1']:.2f}")
## Recall: How many words from the Reference did we get?
##  recall=5/6=0.833

## Precision: How many words in the Candidate were right?
## Precision=5/5=1

## F1 score: harmopnic mean of both
## F1= 2*(precision*recall/precision+recall)=0.91

print(f"ROUGE-L F1 Score: {rouge_results['rougeL']:.2f}")
## looks at the longest common subsequence (LCS). it doesn't care about n-grams
## it just want to see the longest string of words that appear in both in the correct order
## LCS: the → cat → is → on → mat.
## Length: 5.

