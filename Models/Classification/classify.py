from huggingface_hub import hf_hub_download
import tensorflow as tf
from PIL import ImageOps
import numpy as np

def classifier(image, weights_repo, weights_filename, class_names):    
    """Classifies an image using a model hosted on Hugging Face Hub."""
    # Preprocess image
    img = ImageOps.grayscale(image)
    img = img.resize((224,224))
    img_pred = np.expand_dims(np.array(img) / 255.0, axis=0)
    
    # Download model from Hugging Face
    weights_path = hf_hub_download(
        repo_id=f"Abhignaaa/{weights_repo}",  # repo name, not file
        filename=weights_filename
    )
    model = tf.keras.models.load_model(weights_path)    
    
    pred = model.predict(img_pred)[0]
    pred_index = np.argmax(pred)
    score = int(np.round(pred[pred_index], 4) * 100)
    label = class_names[pred_index]
    
    return label, score
