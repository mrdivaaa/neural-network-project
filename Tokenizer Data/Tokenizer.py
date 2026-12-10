
import json
import numpy as np

class BPETokenizer:
    def __init__(self, vocab_size=300):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {}

    def text_to_bytes(self, text):
        return list(text.encode("utf-8"))

    def bytes_to_text(self, data):
        return bytes(data).decode("utf-8")

    def count_pairs(self, data):
        counts = {}
        for i in range(len(data) - 1):
            pair = (data[i], data[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def merge(self, data, pair, new_token):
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

    def train(self, text):
        data = self.text_to_bytes(text)
        self.merges = {}
        next_token = 256

        while next_token < self.vocab_size:
            pair_counts = self.count_pairs(data)
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            data = self.merge(data, best_pair, next_token)
            self.merges[best_pair] = next_token
            next_token += 1

        self.build_vocab()
        return data

    def build_vocab(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, token in self.merges.items():
            self.vocab[token] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return self.vocab

    def encode(self, text):
        data = self.text_to_bytes(text)
        for pair, token in self.merges.items():
            data = self.merge(data, pair, token)
        return data

    def decode(self, tokens):
        try:
            decoded = b"".join(self.vocab[token] for token in tokens)
            return decoded.decode("utf-8")
        except (KeyError, UnicodeDecodeError) as error:
            raise ValueError("Invalid token sequence") from error

    def save(self, filename="tokenizer.json"):
        save_data = {
            "vocab_size": self.vocab_size,
            "merges": [
                {"pair": list(pair), "token": token}
                for pair, token in self.merges.items()
            ]
        }
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(save_data, file, indent=4)

    def load(self, filename="tokenizer.json"):
        with open(filename, "r", encoding="utf-8") as file:
            save_data = json.load(file)
        self.vocab_size = save_data["vocab_size"]
        self.merges = {}
        for item in save_data["merges"]:
            self.merges[tuple(item["pair"])] = item["token"]
        self.build_vocab()
        return self

def train_val_split(tokens, split=0.9):
    split_index = int(len(tokens) * split)
    return tokens[:split_index], tokens[split_index:]

def create_input_target_pairs(tokens, context_length):
    inputs = []
    targets = []
    for i in range(len(tokens) - context_length):
        inputs.append(tokens[i:i + context_length])
        targets.append(tokens[i + 1:i + context_length + 1])
    return np.array(inputs), np.array(targets)

def create_batches(inputs, targets, batch_size):
    indices = np.random.permutation(len(inputs))
    for i in range(0, len(inputs), batch_size):
        batch_indices = indices[i:i + batch_size]
        yield inputs[batch_indices], targets[batch_indices]

def prepare_dataset(text, tokenizer, context_length, split=0.9):
    tokens = tokenizer.encode(text)
    training_tokens, validation_tokens = train_val_split(tokens, split)
    train_inputs, train_targets = create_input_target_pairs(training_tokens, context_length)
    val_inputs, val_targets = create_input_target_pairs(validation_tokens, context_length)
    return train_inputs, train_targets, val_inputs, val_targets

if __name__ == "__main__":
    with open("training_text.txt", "r", encoding="utf-8") as file:
        text = file.read()

    tokenizer = BPETokenizer(vocab_size=300)
    trained_tokens = tokenizer.train(text)
    tokenizer.save("tokenizer.json")

    test_text = "Hello 🚀! I am building NEXUS."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
