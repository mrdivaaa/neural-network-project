
text = "I love AI and I love coding"

# 1. Split text into tokens
tokens = text.split()

# 2. Build vocabulary
vocabulary = {}

for token in tokens:
    if token not in vocabulary:
        vocabulary[token] = len(vocabulary)

# 3. Add unknown token
vocabulary["<UNK>"] = len(vocabulary)

# 4. Encode text
encoded = []

for token in tokens:
    token_id = vocabulary.get(token, vocabulary["<UNK>"])
    encoded.append(token_id)

# 5. Build reverse vocabulary
reverse_vocabulary = {
    token_id: token
    for token, token_id in vocabulary.items()
}

# 6. Decode text
decoded = []

for token_id in encoded:
    decoded.append(reverse_vocabulary[token_id])

# 7. Display results
print("Tokens:", tokens)
print("Vocabulary:", vocabulary)
print("Encoded:", encoded)
print("Decoded:", " ".join(decoded))

# 8. Test unknown words
new_text = "I love robotics"
new_tokens = new_text.split()

new_encoded = []

for token in new_tokens:
    token_id = vocabulary.get(token, vocabulary["<UNK>"])
    new_encoded.append(token_id)

print("Unknown word test:", new_encoded)
