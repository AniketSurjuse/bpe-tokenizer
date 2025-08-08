from collections import defaultdict
import json
import base64
import regex as re
import os


class BPE:

    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}
        self.merges = {}
        self.bpe_ranks = {}

    def _byte_encode(self, text:str)->list[int]:
        return list(text.encode('utf-8'))

    def _byte_decode(self, byte_list:list[int])->str:
        try:
            return bytes(byte_list).decode('utf-8', errors = 'replace')
        except:
            return '<decoding error>'

    def _build_base_vocab(self):
        for i in range(256):
            self.vocab[i] = bytes([i])
            self.inverse_vocab[self.vocab[i]] = i

    def _get_stats(self, token_ids:list[int]):
        counts = defaultdict(int)
        for a, b in zip(token_ids, token_ids[1:]):
            counts[(a,b)] += 1
        return counts

    def _merge_token_ids(self, token_ids, pair, new_id):
        new_token_ids = []
        i = 0
        while i<len(token_ids):
            if i< len(token_ids)-1 and (token_ids[i], token_ids[i+1]) == pair:
                new_token_ids.append(new_id)
                i += 2
            else:
                new_token_ids.append(token_ids[i])
                i += 1
        return new_token_ids
    def _save_checkpoint(self, path: str, token_ids: list[int]):
        serialized_vocab = {}
        for token_id, token_byte in self.vocab.items():
            encoded_token = base64.b64encode(token_byte).decode('ascii')
            serialized_vocab[token_id] = encoded_token
        state = {
            "merges": {f"{p[0]},{p[1]}": new_id for p, new_id in self.merges.items()},
            "bpe_ranks": {f"{p[0]},{p[1]}": rank for p, rank in self.bpe_ranks.items()},

            "vocab": serialized_vocab,
            "token_ids": token_ids
        }
        with open(path, 'w') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def train(self, text:str, vocab_size:int,checkpoint_dir = None, resume_from =None):
        assert vocab_size >=256, 'vocab size must be atleast 256'

        if resume_from:
            with open(resume_from,'r') as f:
                state = json.load(f)

            deserialized_vocab = {}
            for token_id, token_str in state['vocab'].items():
                decoded_token = base64.b64decode(token_str.encode('ascii'))
                deserialized_vocab[int(token_id)] = decoded_token
            self.vocab = deserialized_vocab
            self.merges = {tuple(int(p) for p in pair.split(",")):new_id  for pair, new_id in state['merges'].items()}
            self.bpe_ranks = {tuple(int(p) for p in pair.split(",")): rank for pair , rank in state['bpe_ranks'].items()}
            token_ids = state['token_ids']
            vocab_len = len(self.vocab)

        else:
            raw_bytes = self._byte_encode(text)
            token_ids = raw_bytes

            self._build_base_vocab()
            vocab_len = len(self.vocab)

        while vocab_len<vocab_size:
            stats = self._get_stats(token_ids)

            if not stats:
                break

            pair = max(stats, key= stats.get)

            new_id = vocab_len
            self.merges[pair] = new_id
            self.bpe_ranks[pair] = vocab_len - 256

            token_ids = self._merge_token_ids(token_ids, pair, new_id)

            p1, p2 = pair
            self.vocab[new_id] = self.vocab[p1]+self.vocab[p2]
            self.inverse_vocab[self.vocab[new_id]] = new_id

            vocab_len += 1

            if new_id%1000 == 0:
                print(f"{vocab_len} merges done")
            if checkpoint_dir and (new_id % 1000 == 0 or new_id == vocab_size - 1):
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint-{new_id}.json")
                self._save_checkpoint(checkpoint_path, token_ids)
                print(f"💾 Checkpoint saved: {checkpoint_path}")

    def encode(self, text:str)->list[int]:
        raw_bytes = self._byte_encode(text)
        token_ids = raw_bytes
        
        while len(token_ids)>1:
            pairs = [(token_ids[i], token_ids[i+1]) for i in range(len(token_ids)-1)]

            pairs_in_ranks = [(i,pair) for i, pair in enumerate(pairs) if pair in self.bpe_ranks]
            
            if not pairs_in_ranks:
                break

            split_idx , best_pair = min(pairs_in_ranks, key= lambda x: self.bpe_ranks[x[1]])

            new_id = self.merges[best_pair]
            token_ids = token_ids[:split_idx] + [new_id] + token_ids[split_idx+2:]
            

        return token_ids

    def decode(self, token_ids: list[int])->str:
        byte_list = []
        for token_id in token_ids:
            if token_id not in self.vocab:
                raise ValueError(f"ID {token_id} not in vocab")
            byte_list.extend(self.vocab[token_id])
        
        return self._byte_decode(byte_list)
    


# with open('verdict.txt','r', encoding='utf-8') as f:
#     text = f.read()
# bpe = BPE()
# bpe.train(text, vocab_size=3000,checkpoint_dir='chekpoints',resume_from=r'C:\dev\bpe-tokenizer\chekpoints\checkpoint-1000.json')
# print(bpe.encode(" the"))
# print(bpe.vocab[401])