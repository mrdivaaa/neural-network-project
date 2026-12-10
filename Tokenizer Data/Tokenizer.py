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

sample_tokens = np.array([299, 268, 262])
embedded = embedding_matrix[sample_tokens]

for x_batch, y_batch in create_batches(
    train_inputs, train_targets, 3
):
    x_embedded = embedding_matrix[x_batch]
    break

context_length = 3
position_embedding_matrix = np.random.randn(
    context_length, embedding_dim
) * 0.02
positions = position_embedding_matrix[:x_embedded.shape[1]]
x_with_positions = x_embedded + positions

def layer_norm(x):
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(variance + 1e-5)
    return normalized

x_normalized = layer_norm(x_with_positions)

head_dim = 16
W_query = np.random.randn(embedding_dim, head_dim) * 0.02
W_key = np.random.randn(embedding_dim, head_dim) * 0.02
W_value = np.random.randn(embedding_dim, head_dim) * 0.02

Q = x_normalized @ W_query
K = x_normalized @ W_key
V = x_normalized @ W_value

scores = Q @ np.swapaxes(K, -2, -1)
scores = scores / np.sqrt(head_dim)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

attention_weights = softmax(scores)
mask = np.triu(
    np.ones((context_length, context_length)),
    k=1
)

scores = np.where(mask == 1, -1e9, scores)
attention_weights = softmax(scores)
output = attention_weights @ V

W_output = np.random.randn(head_dim, embedding_dim) * 0.02
attention_output = output @ W_output
x_residual = x_normalized + attention_output

W1 = np.random.randn(embedding_dim, 64) * 0.02
b1 = np.zeros(64)
W2 = np.random.randn(64, embedding_dim) * 0.02
b2 = np.zeros(embedding_dim)

hidden = x_residual @ W1 + b1
hidden = np.maximum(0, hidden)  # ReLU
ffn_output = hidden @ W2 + b2
x_final = x_residual + ffn_output


class TransformerBlock:
    def __init__(self, embedding_dim, hidden_dim, context_length):
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.context_length = context_length
        self.W_query = np.random.randn(embedding_dim, embedding_dim) * 0.02
        self.W_key = np.random.randn(embedding_dim, embedding_dim) * 0.02
        self.W_value = np.random.randn(embedding_dim, embedding_dim) * 0.02
        self.W_output = np.random.randn(embedding_dim, embedding_dim) * 0.02
        self.W1 = np.random.randn(embedding_dim, hidden_dim) * 0.02
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, embedding_dim) * 0.02
        self.b2 = np.zeros(embedding_dim)

    def layer_norm(self, x):
        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(variance + 1e-5)

    def forward(self, x):
        self.last_x = x.copy()
        normalized = self.layer_norm(x)
        Q = normalized @ self.W_query
        K = normalized @ self.W_key
        V = normalized @ self.W_value
        scores = Q @ np.swapaxes(K, -2, -1)
        scores = scores / np.sqrt(self.embedding_dim)
        mask = np.triu(
            np.ones((x.shape[1], x.shape[1])),
            k=1
        )
        scores = np.where(mask == 1, -1e9, scores)
        attention_weights = softmax(scores)
        attention = attention_weights @ V
        attention = attention @ self.W_output
        x = x + attention
        normalized = self.layer_norm(x)
        hidden = normalized @ self.W1 + self.b1
        hidden = np.maximum(0, hidden)
        ffn_output = hidden @ self.W2 + self.b2
        x = x + ffn_output
        return x
    def backward_ffn(self, d_output, learning_rate):
        d_ffn = d_output.copy()
        dW2 = self.last_hidden.reshape(-1, self.hidden_dim).T @ d_ffn.reshape(-1, self.embedding_dim)
        db2 = np.sum(d_ffn, axis=(0, 1))
        d_hidden = d_ffn @ self.W2.T
        d_hidden[self.last_hidden <= 0] = 0
        dW1 = self.last_normalized2.reshape(-1, self.embedding_dim).T @ d_hidden.reshape(-1, self.hidden_dim)
        db1 = np.sum(d_hidden, axis=(0, 1))
        d_normalized = d_hidden @ self.W1.T
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        return d_normalized

W_vocab = np.random.randn(embedding_dim, vocab_size) * 0.02
b_vocab = np.zeros(vocab_size)
block = TransformerBlock(16, 64, 3)
transformed = block.forward(x_with_positions)
logits = transformed @ W_vocab + b_vocab

probabilities = softmax(logits)

def cross_entropy_loss(probabilities, targets):
    correct_probs = np.take_along_axis(probabilities, targets[..., np.newaxis], axis=-1)
    loss = -np.mean(np.log(correct_probs + 1e-9))
    return loss

loss = cross_entropy_loss(probabilities, y_batch)
d_logits = probabilities.copy()
rows, cols = np.indices(y_batch.shape)
d_logits[rows, cols, y_batch] -= 1
d_logits /= y_batch.size
dW_vocab = transformed.reshape(-1, embedding_dim).T @ d_logits.reshape(-1, vocab_size)
db_vocab = np.sum(d_logits, axis=(0, 1))

learning_rate = 0.01
W_vocab -= learning_rate * dW_vocab
b_vocab -= learning_rate * db_vocab

transformed = block.forward(x_with_positions)

logits = transformed @ W_vocab + b_vocab

probabilities = softmax(logits)

new_loss = cross_entropy_loss(probabilities, y_batch)

print("Old loss:", loss)
print("New loss:", new_loss)
d_transformed = d_logits @ W_vocab.T

print(d_transformed.shape)