#So we building this tokenizer to read training text and decode it using the utf-8 bit encoding.

with open("training_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

def text_to_bytes(text):
    byte_data = text.encode("utf-8")
    return list(byte_data)

bytes_data = text_to_bytes(text)

print(bytes_data[:20])
print(len(bytes_data))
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
data = [65, 66, 65, 66, 65]
pair_counts = count_pairs(data)
print(pair_counts)

pair_counts = count_pairs(bytes_data)
print(pair_counts)

def get_most_fre(pair_counts):
    most_fre = max(pair_counts, key=pair_counts.get)
    return most_fre

best_pair = get_most_fre(pair_counts)
print(best_pair)
print(pair_counts[best_pair])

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


    data = [65, 66, 65, 66, 65]

trained_data, merges = train_bpe(data, 260)

print("Trained data:", trained_data)
print("Learned merges:", merges)