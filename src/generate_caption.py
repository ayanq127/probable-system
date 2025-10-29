import os
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

class CaptionGenerator:
    """Loads a trained captioning model and tokenizer, exposes generate_caption(features)"""

    def __init__(self, model_path: str, tokenizer_path: str, max_length: int = 34):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.max_length = max_length
        self._model = None
        self._tokenizer = None
        self._load()

    def _load(self):
        if os.path.exists(self.model_path):
            self._model = load_model(self.model_path)
        else:
            # Leave as None; user must provide trained model
            self._model = None

        if os.path.exists(self.tokenizer_path):
            with open(self.tokenizer_path, 'rb') as f:
                self._tokenizer = pickle.load(f)
        else:
            self._tokenizer = None

    def generate_caption(self, photo_features):
        """
        Generate a caption from pre-extracted photo features.
        Expects photo_features to be shape (1, 4096) or similar.
        """
        if self._model is None or self._tokenizer is None:
            return "[model or tokenizer not found. Place `models/model.h5` and `models/tokenizer.pkl`.]"

        in_text = 'startseq'
        for i in range(self.max_length):
            sequence = self._tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=self.max_length)
            # model expects [photo_features, sequence] or similar depending on training
            yhat = self._model.predict([photo_features, sequence], verbose=0)
            yhat = np.argmax(yhat)
            word = self._word_for_id(yhat)
            if word is None:
                break
            in_text += ' ' + word
            if word == 'endseq':
                break

        final = in_text.split()
        # remove startseq and endseq tokens
        final = [w for w in final if w not in ('startseq', 'endseq')]
        return ' '.join(final)

    def _word_for_id(self, integer):
        for word, index in self._tokenizer.word_index.items():
            if index == integer:
                return word
        return None
