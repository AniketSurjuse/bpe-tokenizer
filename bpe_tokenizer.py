import streamlit as st
import json
import re
from collections import Counter, deque
from functools import lru_cache
import random

# Your BPE class (copied from the notebook)
class BPE:
    def __init__(self) -> None:
        self.vocab = {}  # stoi
        self.inverse_vocab = {}  # itos
        self.bpe_merges = {}  # (token1, token2): merged_token_id
        self.bpe_ranks = {}
        
    def train(self, text, vocab_size, allowed_special={"<|endoftext|>"}):
        processed_text = []
        for i, char in enumerate(text):
            if char == " " and i != 0:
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

        self.vocab = {i: char for i, char in enumerate(unique_chars)}
        self.inverse_vocab = {char: i for i, char in self.vocab.items()}

        if allowed_special:
            for token in allowed_special:
                new_id = len(self.vocab)
                self.vocab[new_id] = token
                self.inverse_vocab[token] = new_id

        token_ids = [self.inverse_vocab[char] for char in processed_text]
        
        for new_id in range(len(self.vocab), vocab_size):
            pair_id = self.find_freq_pair(token_ids, mode='most')
            if pair_id is None:
                break
                
            token_ids = self.replace_pair(token_ids, pair_id, new_id)
            self.bpe_merges[pair_id] = new_id

        for (p0, p1), new_id in self.bpe_merges.items():
            merged_token = self.vocab[p0] + self.vocab[p1]
            self.vocab[new_id] = merged_token
            self.inverse_vocab[merged_token] = new_id

    def encode(self, text, allowed_special=None):
        token_ids = []
        
        if allowed_special is not None and len(allowed_special) > 0:
            special_pattern = (
                "(" + "|".join(re.escape(tok) for tok in sorted(allowed_special, key=len, reverse=True)) + ")"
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
            if i > 0:
                tokens.append("\n")

            words = line.split()
            for j, word in enumerate(words):
                if j == 0 and i > 0:
                    tokens.append('Ġ' + word)
                elif j == 0:
                    tokens.append(word)
                else:
                    tokens.append('Ġ' + word)
        
        for token in tokens:
            if token in self.inverse_vocab:
                token_ids.append(self.inverse_vocab[token])
            else:
                token_ids.extend(self.tokenize_with_bpe(token))

        return token_ids
    
    def tokenize_with_bpe(self, token):
        token_ids = [self.inverse_vocab.get(char, None) for char in token]
        if None in token_ids:
            missing_chars = [char for tid, char in enumerate(token_ids) if tid in None]
            raise ValueError(f"Missing character in vocabulary: {missing_chars}")
        
        if not self.bpe_ranks:
            can_merge = True
            while can_merge and len(token_ids) > 1:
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
                decoded_string += " " + token[1:]
            else:
                decoded_string += token
        return decoded_string
    
    def load_vocab_and_merges(self, vocab_path, bpe_merges_path):
        with open(vocab_path, 'r', encoding='utf-8') as f:
            loaded_vocab = json.load(f)
            self.vocab = {int(k): v for k, v in loaded_vocab.items()}
            self.inverse_vocab = {v: int(k) for k, v in loaded_vocab.items()}

        with open(bpe_merges_path, 'r', encoding='utf-8') as f:
            loaded_merges = json.load(f)
            for merge in loaded_merges:
                pair = tuple(merge['pair'])
                new_id = merge['new_id']
                self.bpe_merges[pair] = new_id

    @staticmethod
    def find_freq_pair(token_ids, mode='most'):
        pairs = Counter(zip(token_ids, token_ids[1:]))
        if not pairs:
            return None

        if mode == 'most':
            return max(pairs.items(), key=lambda x: x[1])[0]
        elif mode == 'least':
            return min(pairs.items(), key=lambda x: x[1])[0]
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


# Function to generate random colors for tokens
def generate_colors(n):
    colors = []
    for i in range(n):
        # Generate pastel colors for better readability
        hue = (i * 137.508) % 360  # Golden angle approximation
        colors.append(f"hsl({hue}, 70%, 85%)")
    return colors


# Function to create detailed token breakdown with character-level mapping
def create_token_breakdown(text, token_ids, tokenizer):
    """Create a detailed breakdown showing how text maps to tokens"""
    
    # Get the tokens from token_ids
    tokens = [tokenizer.vocab[tid] for tid in token_ids]
    
    # Generate colors for each unique token
    unique_tokens = list(set(tokens))
    colors = generate_colors(len(unique_tokens))
    token_colors = {token: colors[i] for i, token in enumerate(unique_tokens)}
    
    # Create visualization
    breakdown = []
    
    for i, (token_id, token) in enumerate(zip(token_ids, tokens)):
        # Handle special space token
        display_token = token.replace('Ġ', '▁')  # Use visible space character
        
        breakdown.append({
            'id': token_id,
            'token': token,
            'display_token': display_token,
            'color': token_colors[token],
            'position': i
        })
    
    return breakdown


# Streamlit UI
def main():
    st.set_page_config(page_title="BPE Tokenizer Visualizer", layout="wide")
    
    st.title("🔤 BPE Tokenizer Visualizer")
    st.markdown("*Visual tokenization interface similar to tiktoken*")
    
    # Initialize tokenizer
    if 'tokenizer' not in st.session_state:
        st.session_state.tokenizer = BPE()
        # Try to load the vocab and merges if they exist
        try:
            st.session_state.tokenizer.load_vocab_and_merges('vocab.json', 'merges.json')
            st.session_state.tokenizer_loaded = True
        except:
            st.session_state.tokenizer_loaded = False
    
    # Sidebar for tokenizer info
    with st.sidebar:
        st.header("📊 Tokenizer Info")
        
        if st.session_state.tokenizer_loaded:
            st.success("✅ Tokenizer loaded successfully!")
            st.metric("Vocabulary Size", len(st.session_state.tokenizer.vocab))
            st.metric("BPE Merges", len(st.session_state.tokenizer.bpe_merges))
        else:
            st.error("❌ Tokenizer not loaded")
            st.info("Please ensure vocab.json and merges.json are in the same directory")
        
        # Upload files option
        st.header("📁 Upload Tokenizer Files")
        vocab_file = st.file_uploader("Upload vocab.json", type=['json'], key="vocab")
        merges_file = st.file_uploader("Upload merges.json", type=['json'], key="merges")
        
        if vocab_file and merges_file and st.button("Load Tokenizer"):
            try:
                # Save uploaded files temporarily and load
                with open("temp_vocab.json", "wb") as f:
                    f.write(vocab_file.read())
                with open("temp_merges.json", "wb") as f:
                    f.write(merges_file.read())
                
                st.session_state.tokenizer.load_vocab_and_merges("temp_vocab.json", "temp_merges.json")
                st.session_state.tokenizer_loaded = True
                st.success("Tokenizer loaded successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error loading tokenizer: {e}")

    # Main interface
    if not st.session_state.tokenizer_loaded:
        st.warning("Please load the tokenizer first using the sidebar.")
        return
    
    # Text input
    st.header("✍️ Enter Text to Tokenize")
    
    # Example texts
    examples = [
        "Hello, world! How are you doing today?",
        "Jack embraced beauty through art and life.",
        "The quick brown fox jumps over the lazy dog.",
        "I can't believe it's already 2024! Time flies so fast.",
        "Machine learning and artificial intelligence are fascinating fields."
    ]
    
    selected_example = st.selectbox("Or choose an example:", ["Custom text"] + examples)
    
    if selected_example != "Custom text":
        default_text = selected_example
    else:
        default_text = "Hello, world!"
    
    text_input = st.text_area(
        "Text to tokenize:",
        value=default_text,
        height=100,
        help="Enter any text you want to tokenize"
    )
    
    # Special tokens option
    use_special = st.checkbox("Allow special tokens", value=False)
    special_tokens = None
    if use_special:
        special_tokens = {"<|endoftext|>"}
    
    if text_input:
        try:
            # Tokenize the text
            token_ids = st.session_state.tokenizer.encode(text_input, allowed_special=special_tokens)
            
            # Create columns for metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Characters", len(text_input))
            with col2:
                st.metric("Tokens", len(token_ids))
            with col3:
                st.metric("Compression Ratio", f"{len(text_input)/len(token_ids):.2f}")
            with col4:
                st.metric("Characters per Token", f"{len(text_input)/len(token_ids):.1f}")
            
            # Create token breakdown
            breakdown = create_token_breakdown(text_input, token_ids, st.session_state.tokenizer)
            
            # Visual tokenization
            st.header("🎨 Visual Tokenization")
            
            # Create HTML for colored tokens
            html_tokens = []
            for item in breakdown:
                token_display = item['display_token']
                # Escape HTML characters
                token_display = token_display.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                # Handle newlines
                token_display = token_display.replace('\n', '↵<br>')
                
                html_tokens.append(
                    f'<span style="background-color: {item["color"]}; '
                    f'padding: 2px 4px; margin: 1px; border-radius: 3px; '
                    f'font-family: monospace; border: 1px solid #ddd;">'
                    f'{token_display}</span>'
                )
            
            # Display colored tokens
            st.markdown(
                f'<div style="line-height: 2.5; font-size: 16px;">{" ".join(html_tokens)}</div>',
                unsafe_allow_html=True
            )
            
            # Token details table
            st.header("📋 Token Details")
            
            # Create expandable sections for better organization
            with st.expander("Show detailed token breakdown", expanded=False):
                # Create a dataframe for the token details
                import pandas as pd
                
                df_data = []
                for i, item in enumerate(breakdown):
                    df_data.append({
                        'Position': i,
                        'Token ID': item['id'],
                        'Token': item['token'],
                        'Display': item['display_token'],
                        'Length': len(item['token'].replace('Ġ', ' '))
                    })
                
                df = pd.DataFrame(df_data)
                st.dataframe(df, use_container_width=True)
            
            # Raw token IDs
            with st.expander("Show raw token IDs", expanded=False):
                st.code(str(token_ids), language='python')
            
            # Decode verification
            st.header("🔄 Decode Verification")
            try:
                decoded_text = st.session_state.tokenizer.decode(token_ids)
                if decoded_text.strip() == text_input.strip():
                    st.success("✅ Encoding/Decoding is consistent!")
                else:
                    st.warning("⚠️ Decoded text differs from original")
                    st.text("Original:")
                    st.code(repr(text_input))
                    st.text("Decoded:")
                    st.code(repr(decoded_text))
            except Exception as e:
                st.error(f"Decoding error: {e}")
            
        except Exception as e:
            st.error(f"Tokenization error: {e}")
            st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "💡 **Tip**: The '▁' symbol represents spaces in the tokenization. "
        "Different colors represent different tokens in your vocabulary."
    )


if __name__ == "__main__":
    main()