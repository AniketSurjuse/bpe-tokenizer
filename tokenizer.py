from collections import Counter, deque
from functools import lru_cache
import json

class BPE:

    def __init__(self)-> None:
        
        self.vocab = {} #stoi
        self.inverse_vocab = {} #itos
        self.bpe_merges = {} # (token1, token2): merged_token_id
        self.bpe_ranks = {}
        
    def train(self,text,vocab_size, allowed_special = {"<|endoftext|>"}):
        processed_text = []
        for i, char in enumerate(text):
            if char == " " and i!=0:
                processed_text.append("Ġ")
            if char != " ":
                processed_text.append(char)

        processed_text = "".join(processed_text)

        unique_chars = [chr(i) for i in range(256)]
        unique_chars.extend(
            char for char in sorted(set(processed_text)) if char not in unique_chars
        )

        if "Ġ" not in unique_chars:
            unique_chars.append('Ġ')

        self.vocab = {i:char for i, char in enumerate(unique_chars)}
        self.inverse_vocab = {char: i for i, char in self.vocab.items()}

        if allowed_special:
            for token in allowed_special:
                new_id = len(self.vocab)
                self.vocab[new_id] = token
                self.inverse_vocab[token] = new_id

        token_ids = [self.inverse_vocab[char] for char in processed_text]
        
        for new_id in range(len(self.vocab), vocab_size):
            pair_id = self.find_freq_pair(token_ids,mode = 'most')
            if pair_id is None:
                break
                
            token_ids = self.replace_pair(token_ids, pair_id, new_id)
            self.bpe_merges[pair_id]= new_id

        for (p0,p1), new_id in self.bpe_merges.items():
            merged_token = self.vocab[p0] + self.vocab[p1]
            self.vocab[new_id] = merged_token
            self.inverse_vocab[merged_token] = new_id


    def encode(self,text, allowed_special=None):
        import re

        token_ids = []
        
        if allowed_special is not None and len(allowed_special)>0:
            special_pattern = (
                "(" + "|".join(re.escape(tok) for tok in sorted(allowed_special, key=len, reverse=True))+")"
            )
            last_index = 0
            for match in re.finditer(special_pattern, text):
                prefix = text[last_index:match.start()]
                token_ids.extend(self.encode(prefix, allowed_special=None))

                special_token = match.group(0)

                if special_token in self.inverse_vocab:
                    token_ids.append(self.inverse_vocab[special_token])
                else:
                    raise ValueError(f"Special token {special_token} is not in vocabulary")
                
                last_index = match.end()
                text = text[last_index:]

                disallowed = [
                    tok for tok in self.inverse_vocab
                    if tok.startswith("<|") and tok.endswith("|>") and tok in text and tok not in allowed_special
                ]

                if disallowed:
                    raise ValueError(f"Disallowed special token(s): {disallowed}")


        tokens = []
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if i>0:
                tokens.append("\n")

            words = line.split()
            for j, word in enumerate(words):
                if j ==0 and i>0:
                    tokens.append('Ġ'+word)
                elif j == 0:
                    tokens.append(word)
                else:
                    tokens.append('Ġ'+word)
        for token in tokens:
            if token in self.inverse_vocab:
                token_ids.append(self.inverse_vocab[token])
            else:
                token_ids.extend(self.tokenize_with_bpe(token))

        return token_ids
    
    def tokenize_with_bpe(self, token):
        token_ids = [self.inverse_vocab.get(char,None) for char in token]
        if None in token_ids:
            missing_chars = [char for tid, char in enumerate(token_ids) if tid in None]
            raise ValueError(f"Missing character in vocabulary: {missing_chars}")
        
        if not self.bpe_ranks:
            can_merge = True
            while can_merge and len(token_ids)>1:
                can_merge = False
                new_tokens = []
                i = 0
                while i < len(token_ids) - 1:
                    pair = (token_ids[i], token_ids[i+1])
                    if pair in self.bpe_merges:
                        merged_token_id = self.bpe_merges[pair]
                        new_tokens.append(merged_token_id)
                        i += 2
                        can_merge = True
                    else:
                        new_tokens.append(token_ids[i])
                        i += 1
                if i == len(token_ids) - 1:
                    new_tokens.append(token_ids[i])
                
                token_ids = new_tokens
            return token_ids
        
        #implementation using rank is skipped for now since we are not storing ranks.
        return []
    

    def decode(self, token_ids):
        decoded_string = ""
        for i, token_id in enumerate(token_ids):
            if token_id not in self.vocab:
                raise ValueError(f'Token ID {token_id} not in vocabulary')
            
            token = self.vocab[token_id]
            if token == '\n':
                if decoded_string and not decoded_string.endswith(' '):
                    decoded_string += " "
                decoded_string += '\n'
            elif token.startswith('Ġ'):
                decoded_string += " "+token[1:]
            else:
                decoded_string += token
        return decoded_string
    
    def save_vocab_and_merges(self, vocab_path, bpe_merges_path):
        with open(vocab_path, 'w',encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False,indent=2)

        with open(bpe_merges_path,'w', encoding='utf-8') as f:
            merges_list = [{'pair': list(pair), 'new_id': new_id} for pair, new_id in self.bpe_merges.items()]
            json.dump(merges_list,f, ensure_ascii=False, indent=2)

    
    def load_vocab_and_merges(self, vocab_path, bpe_merges_path):
        with open(vocab_path, 'r', encoding='utf-8') as f:
            loaded_vocab = json.load(f)
            self.vocab = {int(k): v for k, v in loaded_vocab.items()}
            self.inverse_vocab = {v: int(k) for k,v in loaded_vocab.items()}

        with open(bpe_merges_path,'r', encoding='utf-8') as f:
            loaded_merges = json.load(f)
            for merge in loaded_merges:
                pair = tuple(merge['pair'])
                new_id = merge['new_id']
                self.bpe_merges[pair] = new_id


    @lru_cache(maxsize=None)
    def get_special_token_id(self, token):
        return self.inverse_vocab.get(token,None)
    

    @staticmethod
    def find_freq_pair(token_ids, mode= 'most'):
        pairs =  Counter(zip(token_ids, token_ids[1:]))

        if mode == 'most':
            return max(pairs.items() , key = lambda x:x[1])[0]
        elif mode == 'least':
            return min(pairs.items(), key = lambda x:x[1] )[0]
        else:
            raise ValueError(f"invalid mode {mode}")
        

    @staticmethod
    def replace_pair(token_ids, pair_id, new_id):
        dq = deque(token_ids)
        replaced = []
        while dq:
            current = dq.popleft()
            if dq and (current, dq[0]) == pair_id:
                replaced.append(new_id)
                dq.popleft()
            else:
                replaced.append(current)
        return replaced


