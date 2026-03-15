import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load pre-trained GPT-2 model and tokenizer
model_name = "gpt2"
## Loads the tokenizer for a pre-trained model.
tokenizer = AutoTokenizer.from_pretrained(model_name)
## Loads the language model for causal language modeling (GPT-2 in this case).
model = AutoModelForCausalLM.from_pretrained(model_name)
# Assign the EOS token as the padding token
## Sets the end-of-sequence token (EOS) as the padding token, ensuring the model processes padding correctly.
tokenizer.pad_token = tokenizer.eos_token

def compute_perplexity_for_batch(input_texts):
    inputs = tokenizer(
        input_texts, return_tensors="pt", padding=True, truncation=True
    )

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits

    ## Why? This aligns the prediction for index i with the actual ground-truth token at index i+1.

    ## We drop the very last prediction because there is no "next" token in our input to compare it against.
    shift_logits = logits[:, :-1, :] 
    ## We drop the very first token because the model didn't predict it—it was the starting context.
    shift_labels = input_ids[:, 1:] 

    ## log_softmax: Converts raw model scores (logits) into log-probabilities. We use log-space because multiplying tiny probabilities leads to numerical "underflow" (the numbers become so small they turn into zero).
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    ## This is like a high-speed "lookup" function. Out of the 50,000 possible words, it pulls out the log-probability of the specific shift_label (the correct word).
    target_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    ## Since your batch has sentences of different lengths, the shorter ones are padded with a dummy token (usually <|endoftext|>). We must not penalize the model for these padding tokens.
    ## By multiplying by the mask (which is 1 for real words and 0 for padding), we effectively "erase" the scores for the padding.
    target_log_probs = target_log_probs * attention_mask[:, 1:].to(log_probs.dtype)
    ## We sum the log-probabilities and divide by the number of actual words. This gives us the average negative log-likelihood per token.
    negative_log_likelihood = -target_log_probs.sum(dim=-1) / attention_mask[:, 1:].sum(dim=-1)
    ## Perplexity is defined as eH, where H is the cross-entropy (NLL).
    ## If a model is choosing perfectly, NLL is 0 and PPL is 1.
    ## If a model is guessing randomly out of 10 words, its PPL will be 10.
    perplexities = torch.exp(negative_log_likelihood)
    mean_perplexity_score = torch.mean(perplexities)

    return {
        "perplexities": perplexities.tolist(),
        "mean_perplexity": mean_perplexity_score.item()
    }

if __name__ == "__main__":
    example_texts = [
        "Once upon a time, there was a brave knight.",
        "In a galaxy far, far away, a new adventure began."
    ]

    # Compute perplexity scores
    results = compute_perplexity_for_batch(example_texts)
    print(f"Perplexity scores: {results['perplexities']}")
    print(f"Mean perplexity score: {results['mean_perplexity']}")