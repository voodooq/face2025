# -*- coding: utf-8 -*-
import os
import sys
import base64
import logging
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import load_img, img_to_array, array_to_img

def setup_logging(log_filename='app.log'):
    """Configures logging to file and console."""
    from logging.handlers import RotatingFileHandler
    
    log_file = resource_path(log_filename)
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Avoid adding handlers multiple times
    if logger.hasHandlers() and len(logger.handlers) > 1:
        return

    # File handler
    fh = RotatingFileHandler(log_file, maxBytes=1024*1024*5, backupCount=2)
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(fh)
    logger.addHandler(ch)

def resource_path(relative_path):
    """
    Get absolute path to resource, works for dev and for PyInstaller --onedir
    """
    if getattr(sys, 'frozen', False):
        # In --onedir, PyInstaller puts the main executable in dist/app_name/
        # and often puts the data files inside dist/app_name/_internal/
        base_path = os.path.dirname(sys.executable)
        return os.path.join(base_path, '_internal', relative_path)
    else:
        # When running from source
        base_path = os.path.abspath(".")
        # If running from server directory, we might need to go up one level or not, 
        # but usually main.py is in root.
        # Assuming this utils.py is in server/ and main.py is in root.
        # If called from main.py (root), abspath(".") is root.
        # If relative_path is "server/foo", it works.
        return os.path.join(base_path, relative_path)

def sanitize_name_for_path(name):
    """
    Sanitizes the name by base64 encoding it to avoid issues with non-ASCII characters in file paths.
    """
    # Remove slashes and other dangerous characters before encoding
    name = name.replace("/", "").replace("\\", "").replace("..", "")
    name = name.strip()
    # Encode the name to bytes, then base64 encode it, then decode back to a string
    return base64.urlsafe_b64encode(name.encode('utf-8')).decode('ascii')

def decode_name_from_path(encoded_name):
    """
    Decodes the base64 encoded name back to the original string.
    """
    try:
        return base64.urlsafe_b64decode(encoded_name.encode('ascii')).decode('utf-8')
    except Exception:
        return encoded_name

def augment_image(image_path, num_augmentations=9):
    """
    Generates augmented images from a single image.
    Returns a list of PIL Image objects.
    """
    try:
        img = load_img(image_path) # deepface uses PIL Image
        img = img_to_array(img) # Convert to numpy array
        img = np.expand_dims(img, axis=0) # Add batch dimension

        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.05,
            height_shift_range=0.05,
            zoom_range=0.05,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2]
        )

        augmented_images = []
        i = 0
        for batch in datagen.flow(img, batch_size=1):
            augmented_images.append(array_to_img(batch[0]))
            i += 1
            if i >= num_augmentations:
                break
        return augmented_images
    except Exception as e:
        logging.error(f"Error augmenting image {image_path}: {e}")
        return []
