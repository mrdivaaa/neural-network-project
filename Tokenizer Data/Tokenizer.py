#So we building this tokenizer to read training text and decode it using the utf-8 bit encoding.
import json

with open("training_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

def text_to_bytes(text):
    byte_data = text.encode("utf-8")
    return list(byte_data)

bytes_data = text_to_bytes(text)

def bytes_to_text(byte_data):
    byte_decode = bytes(byte_data)
    byte_decipher = byte_decode.decode("utf-8") 
    return byte_decode, byte_decipher

bytes_to_text(bytes_data)

def count_pairs(data):
    counts = {}
    for i in range(len(data) - 1):
        pair = (data[i], data[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def get_most_fre(pair_counts):
    most_fre = max(pair_counts, key=pair_counts.get)
    return most_fre

def merge(data, pair, new_token):
    merged = []
    i = 0
    while i < len(data):
        if i < len(data) - 1 and (data[i], data[i + 1]) == pair:
            merged.append(new_token)
            i += 2
        else:
            merged.append(data[i])
            i += 1
    return merged

def train_bpe(data, vocab_size):
    merges = {}
    next_token = 256
    while next_token < vocab_size:
        pair_counts = count_pairs(data)
        if not pair_counts:
            break
        best_pair = get_most_fre(pair_counts)
        data = merge(data, best_pair, next_token)
        merges[best_pair] = next_token
        next_token += 1
    return data, merges

def build_vocab(merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for pair, new_token in merges.items():
        vocab[new_token] = vocab[pair[0]] + vocab[pair[1]]
    return vocab

def encode(text, merges):
    data = text_to_bytes(text)
    for pair, new_token in merges.items():
        data = merge(data, pair, new_token)
    return data

def decode(tokens, merges):
    reversed_merges = {
        new_token: pair
        for pair, new_token in merges.items()
    }
    while any(token in reversed_merges for token in tokens):
        decoded = []
        for token in tokens:
            if token in reversed_merges:
                decoded.extend(reversed_merges[token])
            else:
                decoded.append(token)
        tokens = decoded
    return bytes_to_text(tokens)[1]

data = text_to_bytes(text)

trained_data, merges = train_bpe(data, 300)

sample = "Hello, how are you?"

encoded = encode(sample, merges)
decoded = decode(encoded, merges)

print("Original:", sample)
print("Encoded:", encoded)
print("Decoded:", decoded)

print("Number of merges:", len(merges))
print("Original bytes:", len(text_to_bytes(sample)))
print("Encoded tokens:", len(encoded))
print("Successful reconstruction:", sample == decoded)

vocab = build_vocab(merges)

print("Vocabulary size:", len(vocab))
print("Token 256:", vocab[256])
print("Token 256 decoded:", vocab[256].decode("utf-8"))
for token_id in range(256, 260):
    print(token_id, vocab[token_id])

def save_token(merges, filename):
    save_data = []
    for pair, new_token in merges.items():
        save_data.append({
            "pair": list(pair),
            "token": new_token
        })
    with open(filename, "w") as file:
        json.dump(save_data, file, indent=4)

save_token(merges, "tokenizer.json")

def load_tokenizer(filename):
    with open(filename, "r") as file:
        save_data = json.load(file)
    merges = {}
    for item in save_data:
        pair = tuple(item["pair"])
        new_token = item["token"]
        merges[pair] = new_token
    return merges