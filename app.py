import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

from src.extract_features_tf import extract_features
from src.generate_caption import CaptionGenerator

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize caption generator (loads model/tokenizer)
caption_generator = CaptionGenerator(model_path=os.path.join(BASE_DIR, 'models', 'model.h5'),
                                     tokenizer_path=os.path.join(BASE_DIR, 'models', 'tokenizer.pkl'))


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/', methods=['GET', 'POST'])
def index():
    caption = None
    filename = None

    if request.method == 'POST':
        if 'image' not in request.files:
            return redirect(request.url)
        file = request.files['image']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(save_path)

            # Extract features and generate caption
            features = extract_features(save_path)
            caption = caption_generator.generate_caption(features)

    return render_template('index.html', caption=caption, filename=filename)


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)
