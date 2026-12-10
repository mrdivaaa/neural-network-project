
import numpy as np
from Transformer import NEXUSTransformer
from Tokenizer import BPETokenizer

def generate(model, tokenizer, prompt, max_tokens=100, temperature=0.8, top_k=20):
    tokens = tokenizer.encode(prompt)
    if not tokens:
        raise ValueError("Prompt cannot be empty.")
    generated = tokens.copy()
    for _ in range(max_tokens):
        context = generated[-model.context_length:]
        inputs = np.array([context], dtype=int)
        logits = model.forward(inputs)
        next_logits = logits[0, -1].copy()
        next_logits /= temperature
        if top_k is not None:
            indices = np.argpartition(
                next_logits, -top_k
            )[:-top_k]
            next_logits[indices] = -np.inf
        next_logits -= np.max(next_logits)
        probabilities = np.exp(next_logits)
        probabilities /= np.sum(probabilities)
        next_token = np.random.choice(
            len(probabilities),
            p=probabilities
        )
        generated.append(int(next_token))
    output_bytes = b"".join(
        tokenizer.vocab[token] for token in generated
    )
    return output_bytes.decode("utf-8", errors="replace")

def main():
    tokenizer = BPETokenizer()
    tokenizer.load("tokenizer.json")
    model = NEXUSTransformer(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=16,
        context_length=64
    )
    model.load("nexus_model.npz")
    print("NEXUS is here big boss🫡.")
    print("Type 'exit' to stop.\n")
    while True:
        prompt = input("You: ")
        if prompt.lower() == "exit":
            break
        response = generate(
            model,
            tokenizer,
            prompt,
            max_tokens=100
        )
        print("NEXUS:", response)
        print()

if __name__ == "__main__":
    main()
