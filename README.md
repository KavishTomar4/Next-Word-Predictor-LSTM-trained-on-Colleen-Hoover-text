# 📖 Next Word Predictor

A mobile-friendly Streamlit app that predicts the next word in a sentence and generates short passages of text, using an LSTM neural network trained on Colleen Hoover novels.

**Live demo:** [your-app-name.streamlit.app](https://your-app-name.streamlit.app)

<!-- Add a screenshot: ![App screenshot](screenshot.png) -->

## Features

- **Next-word suggestions:** shows the most likely next words with their probabilities.
- **Tap to build:** tap a suggestion to add it to your sentence, then get the next suggestions.
- **Text generation:** continues your sentence for up to 30 words, with an adjustable *creativity* (temperature) setting.
- **Mobile friendly:** single-column layout, full-width buttons and a collapsible settings panel.

## How it works

1. **Preprocessing:** the text is lowercased and tokenized with the Keras `Tokenizer`. Every line is turned into n-gram sequences, for example `[w1, w2]`, `[w1, w2, w3]`, and so on. These are padded to the same length.
2. **Training data:** every sequence is split into an input (all words except the last) and a label (the last word).
3. **Model:** a recurrent neural network built with TensorFlow/Keras:

   ```
   Embedding(128) → LSTM(128, return_sequences) → Dropout(0.2)
                  → LSTM(128) → Dropout(0.3) → Dense(vocab_size, softmax)
   ```

   The softmax layer outputs a probability for every word in the vocabulary (about 5,800 words). The app shows the top few as suggestions.
4. **Generation:** to generate text, the app samples the next word from these probabilities (scaled by the temperature setting) and repeats.

The model was trained on Google Colab with a GPU, using `sparse_categorical_crossentropy` and early stopping on validation loss.

## Project structure

```
├── app.py                  # Streamlit app
├── next_word_lstm.keras    # Trained model
├── tokenizer.pickle        # Fitted Keras tokenizer (word ↔ index)
├── max_sequence.pickle     # Sequence length used for padding
├── requirements.txt        # Python dependencies
└── README.md
```

## Run it locally

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. (Recommended) create a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

   It opens at `http://localhost:8501`.

> **Version note:** the model and tokenizer were saved with Keras 3. Use the TensorFlow version pinned in `requirements.txt`. Older Keras 2 / TensorFlow 2.15 installs can't load these files.

To open the app on your phone, run it with `--server.address 0.0.0.0` and visit `http://<your-computer-ip>:8501` on the same Wi-Fi network.

## Deployment

The app is deployed on [Streamlit Community Cloud](https://streamlit.io/cloud). To deploy your own copy:

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app** and select the repo, the `main` branch and `app.py`.
3. In **Advanced settings**, choose Python 3.11 or 3.12.
4. Click **Deploy**.

## Limitations

- The model is trained on a small, single-author text, so it learns the author's vocabulary and style but not real language understanding. Next-word accuracy on unseen text is modest (roughly 10–16% in my runs), which is typical for this size of dataset.
- Generated text is often grammatical for a few words and then drifts. Lower temperatures give safer, more repetitive output; higher ones give more varied, less coherent output.
- Words that were not in the training text are ignored.
- The training text is copyrighted and is **not** included in this repository.

## Possible improvements

- Train on more text to reduce overfitting.
- Clean the text first: strip curly quotes and punctuation tokens.
- Split train/validation data by line or chapter, to avoid leakage between overlapping n-grams.
- Try a Transformer or a fine-tuned pretrained language model.

## Tech stack

Python · TensorFlow / Keras · NumPy · Streamlit

## License

Add a license of your choice (for example MIT). The author's text and the trained model's behaviour are for educational purposes only.