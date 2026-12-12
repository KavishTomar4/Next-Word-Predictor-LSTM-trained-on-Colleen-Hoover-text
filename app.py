import pickle
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).parent
MODEL_CANDIDATES = ["next_word_lstm.keras", "next_word_lstm.h5"]

st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------- Mobile-friendly styling ----------
st.markdown(
    """
    <style>
    .block-container {
        padding: 1.5rem 1rem 3rem 1rem;
        max-width: 700px;
    }
    /* Full-width, thumb-sized buttons */
    .stButton button, .stFormSubmitButton button {
        width: 100%;
        min-height: 3rem;
        font-size: 1rem;
    }
    /* 16px stops iOS Safari from zooming in when the input is focused */
    .stTextInput input {
        font-size: 16px;
    }
    h1 { font-size: 1.7rem !important; }
    h3 { font-size: 1.15rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Loading (cached so it only happens once) ----------
@st.cache_resource
def load_artifacts():
    model_path = next((BASE_DIR / m for m in MODEL_CANDIDATES if (BASE_DIR / m).exists()), None)
    if model_path is None:
        raise FileNotFoundError(f"No model file found. Expected one of: {MODEL_CANDIDATES}")

    model = load_model(model_path, compile=False)

    with open(BASE_DIR / "tokenizer.pickle", "rb") as f:
        tokenizer = pickle.load(f)
    with open(BASE_DIR / "max_sequence.pickle", "rb") as f:
        max_sequence = pickle.load(f)

    index_word = {i: w for w, i in tokenizer.word_index.items()}
    uses_curly_apostrophe = any("’" in w for w in tokenizer.word_index)
    return model, tokenizer, max_sequence, index_word, uses_curly_apostrophe


# ---------- Helpers ----------
def normalize(text, uses_curly_apostrophe):
    # The training text used curly apostrophes (i’m), so typed ones must match.
    if uses_curly_apostrophe:
        text = text.replace("'", "’")
    return text


def next_word_probs(text):
    """Return the probability distribution over the vocabulary for the next word."""
    tokens = tokenizer.texts_to_sequences([text])[0]
    if not tokens:
        return None
    padded = pad_sequences([tokens], maxlen=max_sequence - 1, padding="pre")
    probs = model.predict(padded, verbose=0)[0].astype("float64")
    probs[0] = 0.0  # index 0 is padding, never a real word
    return probs / probs.sum()


def top_k(probs, k):
    idx = np.argsort(probs)[::-1][:k]
    return [(index_word.get(int(i), "?"), float(probs[i])) for i in idx]


def sample_with_temperature(probs, temperature):
    logits = np.log(probs + 1e-9) / temperature
    exp = np.exp(logits - logits.max())
    p = exp / exp.sum()
    return int(np.random.choice(len(p), p=p))


def add_word(word):
    st.session_state.text = (st.session_state.text.rstrip() + " " + word).strip()


def clear_text():
    st.session_state.text = ""
    st.session_state.generated = ""


# ---------- App ----------
st.title("Next Word Predictor")
st.caption("LSTM trained on Colleen Hoover text")

try:
    model, tokenizer, max_sequence, index_word, curly = load_artifacts()
except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.info(
        "Make sure `next_word_lstm.keras` (or `.h5`), `tokenizer.pickle` and "
        "`max_sequence.pickle` are in the same folder as `app.py`, and that your "
        "local TensorFlow version matches the one used for training."
    )
    st.stop()

if "text" not in st.session_state:
    st.session_state.text = ""
if "generated" not in st.session_state:
    st.session_state.generated = ""

text = st.text_input("Your sentence", key="text", placeholder="Type a few words…")

with st.expander("⚙️ Settings"):
    k = st.slider("Number of suggestions", 1, 10, 5)
    n_words = st.slider("Words to generate", 1, 30, 10)
    temperature = st.slider(
        "Creativity (temperature)", 0.2, 1.5, 0.8, 0.1,
        help="Low = safe and repetitive, high = more random.",
    )

# --- Suggestions (update automatically when you press Enter / tap away) ---
st.subheader("Next word suggestions")
if not text.strip():
    st.info("Type a few words to get suggestions.")
else:
    probs = next_word_probs(normalize(text, curly))
    if probs is None:
        st.warning("None of those words are in the model's vocabulary. Try different words.")
    else:
        for i, (word, p) in enumerate(top_k(probs, k)):
            st.button(f"{word}  ·  {p:.0%}", key=f"sug_{i}", on_click=add_word, args=(word,))
        st.caption("Tap a word to add it to your sentence.")

# --- Generation ---
st.subheader("Generate text")
if st.button("Generate", type="primary"):
    current = normalize(text, curly)
    if not current.strip() or next_word_probs(current) is None:
        st.warning("Type some words the model knows first.")
    else:
        generated = current
        with st.spinner("Writing..."):
            for _ in range(n_words):
                p = next_word_probs(generated)
                idx = sample_with_temperature(p, temperature)
                generated += " " + index_word.get(idx, "")
        st.session_state.generated = generated

if st.session_state.generated:
    with st.container(border=True):
        st.write(st.session_state.generated.replace("$", "\\$"))

st.button("Clear", on_click=clear_text)
