# Imagecaptionwebapp

Simple Flask web app that accepts an uploaded image and returns a generated caption.

Project layout

- `app.py` - Flask application and routes
- `src/extract_features_tf.py` - uses VGG16 to extract image features
- `src/generate_caption.py` - loads a trained caption model and tokenizer to generate captions
- `static/uploads/` - uploaded images
- `templates/index.html` - simple upload form and results
- `models/` - put your `model.h5` and `tokenizer.pkl` here

Getting started

1. Create a virtualenv and install requirements:

   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt

2. Place your trained `model.h5` and `tokenizer.pkl` in the `models/` folder.

3. Run the app:

   python app.py

Notes

- The `src/extract_features_tf.py` uses TensorFlow Keras VGG16 pre-trained on ImageNet. This requires TensorFlow to be installed and a compatible GPU setup if desired.
- The `generate_caption.py` assumes your model expects two inputs: image features and word sequence. Adjust `generate_caption` if your model uses a different signature.
