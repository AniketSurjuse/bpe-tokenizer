import streamlit as st
from tokenizer import BPE

#utils
def generate_colors(n):
    colors = []
    for i in range(n):
        # Generate pastel colors for better readability
        hue = (i * 137.508) % 360  # Golden angle approximation
        colors.append(f"hsl({hue}, 70%, 85%)")
    return colors



def create_token_breakdown( token_ids, tokenizer):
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

st.set_page_config(page_title="BPE Tokenizer Visualizer", layout="wide")
st.title("PE Tokenizer")

with st.sidebar:
    selected_tokenizer = st.selectbox("Select tokenizer",["BPE"])

if selected_tokenizer:
    
    if 'tokenizer' not in st.session_state:
        st.session_state.tokenizer = BPE()
    if selected_tokenizer == 'BPE':
        vocab_path = 'vocab-v1.json'
        bpe_merges_path = 'merges-v1.json'
        st.session_state.tokenizer.load_vocab_and_merges(vocab_path, bpe_merges_path)

text_input = st.text_area(
        "Text to tokenize:",
        height=100,
        help="Enter any text you want to tokenize",
        key='realtime_input'
    )
use_special = st.checkbox("Allow special tokens", value=False)

special_tokens = None
if use_special:
    special_tokens = {"<|endoftext|>"}

if text_input and not selected_tokenizer:
    st.error("Please select tokenizer")

if text_input and selected_tokenizer:
    token_ids = st.session_state.tokenizer.encode(text_input, allowed_special=special_tokens)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Characters", len(text_input))
    with col2:
        st.metric("Tokens", len(token_ids))
    with col3:
        st.metric("Compression Ratio", f"{len(text_input)/len(token_ids):.2f}")
    with col4:
        st.metric("Characters per Token", f"{len(text_input)/len(token_ids):.1f}")
    
    breakdown = create_token_breakdown(token_ids, st.session_state.tokenizer)

    html_tokens = []
    for item in breakdown:
        token_display = item['display_token']
        
        token_display = token_display.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        
        token_display = token_display.replace('\n', '↵<br>')
                
        html_tokens.append(
                    f'<span style="background-color: {item["color"]}; '
                    f'padding: 2px 4px; margin: 1px; border-radius: 3px; '
                    f'font-family: monospace; border: 1px solid #ddd;">'
                    f'{token_display}</span>'
        )
            
    
    st.markdown(
                    f'<div style="line-height: 2.5; font-size: 16px;">{" ".join(html_tokens)}</div>',
                    unsafe_allow_html=True
    )
