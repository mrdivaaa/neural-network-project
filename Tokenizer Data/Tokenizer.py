#So we building this tokenizer to read training text and decode it using the utf-8 bit encoding.
import json
import numpy as np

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

def create_windows(tokens, context_length, stride): #basically context windows that gpt gen pmo
    windows = []
    for i in range(0, len(tokens) - context_length + 1, stride):
        window = tokens[i:i + context_length]
        windows.append(window)
    return windows

def create_input_target_pairs(tokens, context_length):
    inputs = []
    targets = []
    for i in range(len(tokens) - context_length):
        input_window = tokens[i:i + context_length]
        target_window = tokens[i + 1:i + context_length + 1]
        inputs.append(input_window)
        targets.append(target_window)
    return inputs, targets

merges = load_tokenizer("tokenizer.json")
tokens = encode(text, merges)

def train_val_split(tokens, split=0.9):
    split_index = int(len(tokens) * split)
    training = tokens[:split_index]
    validation = tokens[split_index:]
    return training, validation

training_tokens, validation_tokens = train_val_split(tokens)
train_inputs, train_targets = create_input_target_pairs(
    training_tokens, 3
)
val_inputs, val_targets = create_input_target_pairs(
    validation_tokens, 3
)

def create_batches(inputs, targets, batch_size):
    indices = np.random.permutation(len(inputs))
    for i in range(0, len(inputs), batch_size):
        batch_indices = indices[i:i + batch_size]
        x_batch = [inputs[j] for j in batch_indices]
        y_batch = [targets[j] for j in batch_indices]
        yield np.array(x_batch), np.array(y_batch)

vocab_size = 300
embedding_dim = 16
embedding_matrix = np.random.randn(
    vocab_size, embedding_dim
) * 0.02
print(embedding_matrix.shape)

sample_tokens = np.array([299, 268, 262])
embedded = embedding_matrix[sample_tokens]

print(embedded)
print("Shape:", embedded.shape)
for x_batch, y_batch in create_batches(
    train_inputs, train_targets, 3
):
    x_embedded = embedding_matrix[x_batch]
    print("Input shape:", x_batch.shape)
    print("Embedded shape:", x_embedded.shape)
    break

context_length = 3
position_embedding_matrix = np.random.randn(
    context_length, embedding_dim
) * 0.02
positions = position_embedding_matrix[:x_embedded.shape[1]]
x_with_positions = x_embedded + positions
print(x_with_positions.shape)

def layer_norm(x):
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(variance + 1e-5)
    return normalized

x_normalized = layer_norm(x_with_positions)
print(x_normalized.shape)

head_dim = 16
W_query = np.random.randn(embedding_dim, head_dim) * 0.02
W_key = np.random.randn(embedding_dim, head_dim) * 0.02
W_value = np.random.randn(embedding_dim, head_dim) * 0.02

Q = x_normalized @ W_query
K = x_normalized @ W_key
V = x_normalized @ W_value

print(Q.shape)
print(K.shape)
print(V.shape)

scores = Q @ np.swapaxes(K, -2, -1)
scores = scores / np.sqrt(head_dim)
print(scores.shape)

