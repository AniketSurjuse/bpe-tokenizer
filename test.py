from bpe import BPE
import json
import base64

path = r'C:\dev\bpe-tokenizer\chekpoints\checkpoint-2999.json'

tokenizer = BPE()
with open(path,'r') as f:
    state = json.load(f)

    deserialized_vocab = {}
    for token_id, token_str in state['vocab'].items():
        decoded_token = base64.b64decode(token_str.encode('ascii'))
        deserialized_vocab[int(token_id)] = decoded_token
    tokenizer.vocab = deserialized_vocab
    tokenizer.merges = {tuple(int(p) for p in pair.split(",")):new_id  for pair, new_id in state['merges'].items()}
    tokenizer.bpe_ranks = {tuple(int(p) for p in pair.split(",")): rank for pair , rank in state['bpe_ranks'].items()}


text = " the"
print(tokenizer.encode(text))
print(tokenizer.decode(tokenizer.encode(text)))
print(tokenizer.vocab[401])
