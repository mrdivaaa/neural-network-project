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
