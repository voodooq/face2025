# -*- coding: utf-8 -*-
import os
import io
import time
import traceback
import base64
import uuid
import pickle
import shutil
import logging
import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO
import sys

# Import shared utilities
from server.utils import setup_logging, resource_path, sanitize_name_for_path, decode_name_from_path, augment_image

# Manually set OpenCV data path for PyInstaller frozen apps
if getattr(sys, 'frozen', False):
    opencv_data_path = os.path.join(os.path.dirname(sys.executable), '_internal', 'cv2', 'data')
    if os.path.exists(opencv_data_path):
        cv2.data.haarcascades = opencv_data_path + os.sep # Ensure trailing separator
        logging.info(f"Set cv2.data.haarcascades to: {cv2.data.haarcascades}")
    else:
        logging.warning(f"WARNING: OpenCV data path not found at {opencv_data_path}")

# Initialize the Flask application
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend requests
socketio = SocketIO(app)

# Define paths using the resource_path helper
DEEPFACE_DB_PATH = resource_path("deepface_db")
EMBEDDINGS_FILE = resource_path(os.path.join("server", "deepface_embeddings.pkl"))
OPENCV_MODEL_FILE = resource_path(os.path.join("server", "opencv_face_model.yml"))
LABEL_MAPPING_FILE = resource_path(os.path.join("server", "label_mapping.pkl"))
ID_TO_LABEL_FILE = resource_path(os.path.join("server", "id_to_label.pkl"))

# Default confidence threshold
DEFAULT_CONFIDENCE_THRESHOLD = 40.0
current_confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD

@app.route('/get_confidence_threshold', methods=['GET'])
def get_confidence_threshold():
    """Get the current confidence threshold."""
    return jsonify({"threshold": current_confidence_threshold})

@app.route('/set_confidence_threshold', methods=['POST'])
def set_confidence_threshold():
    """Set the confidence threshold."""
    global current_confidence_threshold
    data = request.get_json()
    if not data or 'threshold' not in data:
        return jsonify({"error": "No threshold provided"}), 400
    try:
        current_confidence_threshold = float(data['threshold'])
        return jsonify({"success": True, "threshold": current_confidence_threshold})
    except ValueError:
        return jsonify({"error": "Invalid threshold value"}), 400

# Cache for face detection
face_detection_cache = {}

def check_deepface_available():
    """
    Check if the deepface library and its dependencies are installed.
    """
    try:
        from deepface import DeepFace
        # Run a simple function test to ensure it's working
        test_img_path = resource_path("test_temp.jpg")
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        cv2.imwrite(test_img_path, test_img)
        _ = DeepFace.verify(
            img1_path=test_img_path,
            img2_path=test_img_path,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False
        )
        os.remove(test_img_path)
        return True
    except ImportError:
        logging.warning("DeepFace or its dependencies are not installed. Will use OpenCV fallback.")
        return False
    except Exception as e:
        logging.error(f"DeepFace functional test failed with a specific error: {e}. Will use OpenCV fallback.")
        return False

def load_embeddings_db():
    """
    Load pre-calculated embedding vectors from a local pickle file.
    """
    if os.path.exists(EMBEDDINGS_FILE):
        try:
            with open(EMBEDDINGS_FILE, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logging.error(f"Error loading embeddings database: {e}")
            pass
    return {}

def save_embeddings_db(db):
    """
    Save the embedding vectors to a local pickle file.
    """
    try:
        with open(EMBEDDINGS_FILE, "wb") as f:
            pickle.dump(db, f)
    except Exception as e:
        logging.error(f"Error saving embeddings database: {e}")

# Check for DeepFace availability
DEEPFACE_AVAILABLE = check_deepface_available()
embeddings_db = {}
if DEEPFACE_AVAILABLE:
    logging.info("DeepFace is available.")
    from deepface import DeepFace
    
    # Ensure the database folder exists
    if not os.path.exists(DEEPFACE_DB_PATH):
        os.makedirs(DEEPFACE_DB_PATH)
        logging.info("Created DeepFace database folder.")

    embeddings_db = load_embeddings_db()
    if embeddings_db:
        logging.info(f"Loaded {len(embeddings_db)} persons' embedding vectors.")
    else:
        logging.info("No pre-generated embeddings found. Will generate embeddings for the first time.")

else:
    logging.warning("DeepFace is not available. Using OpenCV fallback.")
    # Initialize the OpenCV face recognizer as a fallback
    class OpenCVFaceRecognizer:
        def __init__(self):
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            self.label_ids = {}
            self.id_to_label = {}
            self.load_model()
        
        def load_model(self):
            """Load OpenCV model and label mappings."""
            try:
                if os.path.exists(OPENCV_MODEL_FILE):
                    self.recognizer.read(OPENCV_MODEL_FILE)
                    with open(LABEL_MAPPING_FILE, "rb") as f:
                        self.label_ids = pickle.load(f)
                    with open(ID_TO_LABEL_FILE, "rb") as f:
                        self.id_to_label = pickle.load(f)
                    logging.info("Loaded existing OpenCV model and mappings.")
                    return True
            except Exception as e:
                logging.error(f"Error loading OpenCV model: {e}")
            return False
        
        def detect_faces_with_eyes(self, gray_img):
            """Detect faces that also have eyes for better accuracy."""
            # Use cache to improve performance
            cache_key = f"{gray_img.shape[0]}_{gray_img.shape[1]}_{gray_img.tobytes()[:100]}"
            if cache_key in face_detection_cache:
                return face_detection_cache[cache_key]
            
            faces = self.face_cascade.detectMultiScale(
                gray_img, 
                scaleFactor=1.1, 
                minNeighbors=5,
                minSize=(50, 50)
            )
            
            valid_faces = []
            for (x, y, w, h) in faces:
                roi_gray = gray_img[y:y+h, x:x+w]
                eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
                
                # Only consider faces that have at least one eye detected
                if len(eyes) > 0:
                    valid_faces.append((x, y, w, h))
            
            # Cache the result
            face_detection_cache[cache_key] = valid_faces
            if len(face_detection_cache) > 100:  # Limit cache size
                face_detection_cache.pop(next(iter(face_detection_cache)))
            
            return valid_faces
        
        def recognize_faces(self, image, confidence_threshold=25.0):
            """Recognize faces in an image using OpenCV."""
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.detect_faces_with_eyes(gray)
            
            # Fallback to regular face detection if no faces with eyes are found
            if not faces:
                faces = self.face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5,
                    minSize=(50, 50)
                )
            
            results = []
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (100, 100))
                roi_gray = cv2.equalizeHist(roi_gray)  # Improve contrast
                
                label_id, confidence = self.recognizer.predict(roi_gray)
                
                # Convert OpenCV confidence to a percentage (lower is better in OpenCV)
                confidence_percent = max(0, min(100, 100 - confidence))
                
                name = "Unknown"
                if confidence_percent >= confidence_threshold:
                    name = self.id_to_label.get(label_id, "Unknown")
                
                results.append({
                    "name": name,
                    "confidence": float(confidence_percent),
                    "location": [int(x), int(y), int(w), int(h)]
                })
            
            return results
        
        def add_face(self, image, name):
            """Add a new face to the OpenCV database with better validation."""
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.detect_faces_with_eyes(gray)
            
            # Fallback to regular face detection if no faces with eyes are found
            if not faces:
                faces = self.face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5,
                    minSize=(50, 50)
                )
            
            if len(faces) == 0:
                return False, "No face detected."
            
            # Use the largest face found
            (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (100, 100))
            roi_gray = cv2.equalizeHist(roi_gray)  # Improve contrast
            
            if name not in self.label_ids:
                new_id = max(self.label_ids.values()) + 1 if self.label_ids else 0
                self.label_ids[name] = new_id
                self.id_to_label[new_id] = name
            
            face_data = [roi_gray]
            labels = [self.label_ids[name]]
            
            if os.path.exists(OPENCV_MODEL_FILE):
                self.recognizer.read(OPENCV_MODEL_FILE)
                self.recognizer.update(face_data, np.array(labels))
            else:
                self.recognizer.train(face_data, np.array(labels))
            
            self.recognizer.save(OPENCV_MODEL_FILE)
            with open(LABEL_MAPPING_FILE, "wb") as f:
                pickle.dump(self.label_ids, f)
            with open(ID_TO_LABEL_FILE, "wb") as f:
                pickle.dump(self.id_to_label, f)
            
            return True, f"Successfully added {name} to the database."
        
        def add_faces_batch(self, images, name):
            """Add multiple faces to the OpenCV database in a batch."""
            face_data = []
            labels = []
            
            if name not in self.label_ids:
                new_id = max(self.label_ids.values()) + 1 if self.label_ids else 0
                self.label_ids[name] = new_id
                self.id_to_label[new_id] = name
            
            label_id = self.label_ids[name]
            success_count = 0
            
            for image in images:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = self.detect_faces_with_eyes(gray)
                
                if not faces:
                    continue
                
                # Use the largest face found
                (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (100, 100))
                roi_gray = cv2.equalizeHist(roi_gray)  # Improve contrast
                
                face_data.append(roi_gray)
                labels.append(label_id)
                success_count += 1
            
            if not face_data:
                return False, "No valid faces detected in any of the images."
            
            if os.path.exists(OPENCV_MODEL_FILE):
                self.recognizer.read(OPENCV_MODEL_FILE)
                self.recognizer.update(face_data, np.array(labels))
            else:
                self.recognizer.train(face_data, np.array(labels))
            
            self.recognizer.save(OPENCV_MODEL_FILE)
            with open(LABEL_MAPPING_FILE, "wb") as f:
                pickle.dump(self.label_ids, f)
            with open(ID_TO_LABEL_FILE, "wb") as f:
                pickle.dump(self.id_to_label, f)
            
            return True, f"Successfully added {success_count} faces for {name} to the database."
        
        def retrain_opencv_model(self):
            """Retrain the OpenCV model using only the data of remaining persons."""
            logging.info("Retraining OpenCV model after deletion...")
            faces = []
            labels = []

            # Check if there are any persons left to train
            if not self.label_ids:
                logging.info("No persons left in the database. Clearing model.")
                # Create a new empty recognizer
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.save(OPENCV_MODEL_FILE)
                # The label maps are already saved by the delete_person function
                return

            # Iterate through the source image folders and build a new training set
            for person_name, label_id in self.label_ids.items():
                person_dir = os.path.join(DEEPFACE_DB_PATH, person_name)
                if not os.path.isdir(person_dir):
                    continue

                for image_file in os.listdir(person_dir):
                    image_path = os.path.join(person_dir, image_file)
                    try:
                        pil_image = Image.open(image_path).convert('L')
                        image_np = np.array(pil_image, 'uint8')
                        faces.append(image_np)
                        labels.append(label_id)
                    except Exception as e:
                        logging.error(f"Could not read image {image_path} during retraining: {e}")
            
            if not faces or not labels:
                logging.warning("No valid faces found to retrain the model.")
                # Save an empty model
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.save(OPENCV_MODEL_FILE)
                return

            # Train the recognizer with the new, clean dataset
            self.recognizer.train(faces, np.array(labels))
            self.recognizer.save(OPENCV_MODEL_FILE)
            logging.info(f"OpenCV model retrained successfully with {len(faces)} images for {len(self.label_ids)} persons.")
    
    face_recognizer = OpenCVFaceRecognizer()

def recognize_with_embeddings(image_path, confidence_threshold=40.0):
    """
    Recognize multiple faces in an image using pre-generated embedding vectors.
    Optimized with vectorized numpy operations.
    """
    try:
        from deepface import DeepFace
        
        all_results = []
        
        try:
            # Extract all faces from the image
            extracted_faces = DeepFace.extract_faces(
                img_path=image_path,
                detector_backend="opencv",
                enforce_detection=True
            )
        except Exception:
            # This happens if no faces are detected
            return []

        # Prepare database embeddings for vectorized comparison
        db_embeddings = []
        db_names = []
        
        if embeddings_db:
            # Determine expected embedding length from the first valid entry
            expected_length = None
            for person_name, embeddings_list in embeddings_db.items():
                for embedding_data in embeddings_list:
                    emb = embedding_data.get("embedding")
                    if emb is not None and isinstance(emb, list):
                        expected_length = len(emb)
                        break
                if expected_length is not None:
                    break
            
            if expected_length:
                for person_name, embeddings_list in embeddings_db.items():
                    decoded_name = decode_name_from_path(person_name)
                    for embedding_data in embeddings_list:
                        emb = embedding_data.get("embedding")
                        if emb is not None and isinstance(emb, list) and len(emb) == expected_length:
                            db_embeddings.append(emb)
                            db_names.append(decoded_name)
        
        db_embeddings_matrix = None
        db_embeddings_norm = None
        
        if db_embeddings:
            try:
                db_embeddings_matrix = np.array(db_embeddings)
                # Normalize database embeddings once
                norm_db = np.linalg.norm(db_embeddings_matrix, axis=1, keepdims=True)
                db_embeddings_norm = db_embeddings_matrix / (norm_db + 1e-10)
            except Exception as e:
                logging.error(f"Error preparing database embeddings matrix: {e}")
                db_embeddings_norm = None

        for face_info in extracted_faces:
            face_location = face_info['facial_area']
            face_image_rgb = face_info['face']
            
            # Default to Unknown
            best_name = "未识别"
            confidence_percent = 0.0
            
            # Only compare if we have a valid database matrix
            if db_embeddings_norm is not None:
                # DeepFace.represent expects a BGR numpy array
                face_image_bgr = cv2.cvtColor(face_image_rgb, cv2.COLOR_RGB2BGR)

                try:
                    # Get the embedding for the single cropped face
                    input_embedding_results = DeepFace.represent(
                        img_path=face_image_bgr,
                        model_name="ArcFace",
                        enforce_detection=False,
                        align=True
                    )
                    
                    if input_embedding_results:
                        input_embedding = np.array(input_embedding_results[0]["embedding"])
                        
                        # Check if input embedding matches database dimension
                        if len(input_embedding) == expected_length:
                            # Vectorized Cosine Similarity
                            norm_input = np.linalg.norm(input_embedding)
                            input_embedding_norm = input_embedding / (norm_input + 1e-10)
                            
                            # Calculate dot products
                            similarities = np.dot(db_embeddings_norm, input_embedding_norm)
                            
                            # Find best match
                            best_match_index = np.argmax(similarities)
                            best_similarity = similarities[best_match_index]
                            
                            # Convert to percentage
                            calculated_confidence = max(0, min(100, best_similarity * 100))
                            
                            if calculated_confidence >= confidence_threshold:
                                best_name = db_names[best_match_index]
                                confidence_percent = calculated_confidence
                        else:
                            logging.warning(f"Input embedding length {len(input_embedding)} mismatch with DB {expected_length}")
                            
                except Exception as e:
                    logging.error(f"Error generating embedding for face: {e}")
                    pass

            all_results.append({
                "name": best_name,
                "confidence": float(confidence_percent),
                "location": [int(face_location['x']), int(face_location['y']), int(face_location['w']), int(face_location['h'])]
            })

        return all_results
        
    except Exception as e:
        logging.error(f"Error recognizing with embeddings: {e}")
        traceback.print_exc()
        return []

def process_image_data(image_data):
    """Process base64 image data and return OpenCV image."""
    if image_data.startswith('data:image'):
        image_data = image_data.split(',')[1]
    
    image_data = base64.b64decode(image_data)
    img = Image.open(io.BytesIO(image_data))
    
    # Convert PIL image to OpenCV image, handling RGBA
    if img.mode == 'RGBA':
        img = img.convert('RGB') # Convert RGBA to RGB, discarding alpha channel

    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    
    # Apply image enhancement
    img_cv = cv2.GaussianBlur(img_cv, (3, 3), 0)
    img_cv = cv2.medianBlur(img_cv, 3)
    
    return img_cv

@app.route('/')
@app.route('/index.html')
def index():
    """Serve the main page."""
    try:
        with open(resource_path('index.html'), 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error loading index.html: {e}", 500

@app.route('/edit')
@app.route('/edit.html')
def edit_page():
    """Serve the edit page."""
    try:
        with open(resource_path('edit.html'), 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error loading edit.html: {e}", 500

@app.route('/recognize', methods=['POST'])
def recognize_face():
    """Receive image data and perform face recognition."""
    request_data = request.get_json(silent=True)
    image_data = None
    
    if request_data and 'image_data' in request_data:
        image_data = request_data['image_data']
    else:
        return jsonify({"error": "No image data provided."}), 400
    
    # Get confidence threshold from request or use default
    confidence_threshold = float(request_data.get('confidence_threshold', DEFAULT_CONFIDENCE_THRESHOLD))
    
    temp_path = None
    try:
        img = process_image_data(image_data)

        # Save a temporary image file
        temp_path = resource_path(f"temp_{uuid.uuid4().hex}.jpg")
        cv2.imwrite(temp_path, img)
        
        if DEEPFACE_AVAILABLE:
            if embeddings_db:
                results = recognize_with_embeddings(temp_path, confidence_threshold)
            else:
                # Fallback if DB is empty: just detect faces and mark as Unknown
                try:
                    extracted_faces = DeepFace.extract_faces(
                        img_path=temp_path,
                        detector_backend="opencv",
                        enforce_detection=True
                    )
                    results = []
                    for face_info in extracted_faces:
                        face_location = face_info['facial_area']
                        results.append({
                            "name": "未识别",
                            "confidence": 0,
                            "location": [int(face_location['x']), int(face_location['y']), int(face_location['w']), int(face_location['h'])]
                        })
                except Exception as e:
                    # No faces detected or error
                    results = []
        else:
            # Use OpenCV for face recognition
            results = face_recognizer.recognize_faces(img, confidence_threshold)
        
        return jsonify({"faces": results, "confidence_threshold": confidence_threshold})
    
    except Exception as e:
        return jsonify({"error": f"Error processing request: {str(e)}"}), 500
    finally:
        # Ensure temporary file is deleted
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/update_db', methods=['POST'])
def update_database():
    global embeddings_db
    try:
        name = request.form.get('name')
        if not name:
            return jsonify({"error": "Name is required."}), 400
        
        safe_name = sanitize_name_for_path(name)
        if not safe_name:
            return jsonify({"error": "Invalid name provided."}), 400

        img_data = None
        if 'image' in request.files:
            file = request.files['image']
            img_array = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        elif 'image_data' in request.form:
            img_data_b64 = request.form['image_data']
            img = process_image_data(img_data_b64)
        else:
            return jsonify({"error": "Image or image_data is required."}), 400
        
        if DEEPFACE_AVAILABLE:
            person_path = os.path.join(DEEPFACE_DB_PATH, safe_name)
            if not os.path.exists(person_path):
                os.makedirs(person_path)
            
            original_filename = f"{uuid.uuid4().hex}_original.jpg"
            original_filepath = os.path.join(person_path, original_filename)
            cv2.imwrite(original_filepath, img)

            augmented_images = augment_image(original_filepath, num_augmentations=9)
            
            all_image_paths = [original_filepath]
            for i, aug_img in enumerate(augmented_images):
                aug_filename = f"{uuid.uuid4().hex}_aug_{i}.jpg"
                aug_filepath = os.path.join(person_path, aug_filename)
                aug_img.save(aug_filepath)
                all_image_paths.append(aug_filepath)

            success_count = 0
            error_messages = []
            
            # Update in-memory DB directly
            if safe_name not in embeddings_db:
                embeddings_db[safe_name] = []

            for filepath_to_process in all_image_paths:
                try:
                    embedding = DeepFace.represent(
                        img_path=filepath_to_process,
                        model_name="ArcFace",
                        detector_backend="opencv",
                        enforce_detection=False,
                        align=True
                    )
                    
                    if embedding:
                        embeddings_db[safe_name].append({
                            "embedding": embedding[0]["embedding"],
                            "image_path": filepath_to_process
                        })
                        success_count += 1
                except Exception as e:
                    error_messages.append(f"Error generating embedding for {os.path.basename(filepath_to_process)}: {e}")
            
            save_embeddings_db(embeddings_db)
            
            if success_count > 0:
                return jsonify({
                    "success": True, 
                    "message": f"Successfully added {success_count} images for {name} to the database.",
                    "filepath": original_filepath
                })
            else:
                return jsonify({
                    "success": False, 
                    "message": f"Failed to add any images for {name}. Errors: {error_messages}",
                    "filepath": original_filepath
                }), 500

        else:
            success, message = face_recognizer.add_face(img, name)
            if success:
                return jsonify({"success": True, "message": message})
            else:
                return jsonify({"error": message}), 400

    except Exception as e:
        logging.error(f"Error in update_database: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/update_db_batch', methods=['POST'])
def update_database_batch():
    global embeddings_db
    try:
        name = request.form.get('name')
        if not name:
            return jsonify({"error": "Name is required."}), 400
        
        safe_name = sanitize_name_for_path(name)
        image_data_list = request.form.getlist('image_data_list[]')
        
        if not image_data_list:
            return jsonify({"error": "No images provided."}), 400
            
        success_count = 0
        
        if DEEPFACE_AVAILABLE:
            person_path = os.path.join(DEEPFACE_DB_PATH, safe_name)
            if not os.path.exists(person_path):
                os.makedirs(person_path)
                
            if safe_name not in embeddings_db:
                embeddings_db[safe_name] = []
                
            for img_data_b64 in image_data_list:
                try:
                    img = process_image_data(img_data_b64)
                    filename = f"{uuid.uuid4().hex}.jpg"
                    filepath = os.path.join(person_path, filename)
                    cv2.imwrite(filepath, img)
                    
                    # Generate embedding immediately
                    embedding = DeepFace.represent(
                        img_path=filepath,
                        model_name="ArcFace",
                        detector_backend="opencv",
                        enforce_detection=False,
                        align=True
                    )
                    
                    if embedding:
                        embeddings_db[safe_name].append({
                            "embedding": embedding[0]["embedding"],
                            "image_path": filepath
                        })
                        success_count += 1
                except Exception as e:
                    logging.error(f"Error processing batch image: {e}")
            
            save_embeddings_db(embeddings_db)
            
        else:
            # OpenCV batch add
            images = []
            for img_data_b64 in image_data_list:
                images.append(process_image_data(img_data_b64))
            
            success, message = face_recognizer.add_faces_batch(images, name)
            if success:
                # Extract count from message or just return generic success
                success_count = len(images) 
            else:
                return jsonify({"error": message}), 400

        return jsonify({"success": True, "success_count": success_count, "message": f"Successfully uploaded {success_count} images."})

    except Exception as e:
        logging.error(f"Error in update_database_batch: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/trigger_training', methods=['POST'])
def trigger_training():
    """Endpoint to trigger the background training process."""
    try:
        # Run training in a separate thread/process so it doesn't block the request
        import threading
        from server.training import run_full_training_pipeline
        
        thread = threading.Thread(target=run_full_training_pipeline, args=(socketio,))
        thread.start()
        
        return jsonify({"success": True, "message": "Training started in background."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/reload_embeddings', methods=['POST'])
def reload_embeddings():
    """Reload the embeddings database from disk."""
    global embeddings_db
    try:
        embeddings_db = load_embeddings_db()
        return jsonify({"success": True, "message": f"Reloaded {len(embeddings_db)} persons."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/list_persons', methods=['GET'])
def list_persons():
    """List all registered persons."""
    try:
        if DEEPFACE_AVAILABLE:
            persons = [decode_name_from_path(name) for name in embeddings_db.keys()]
        else:
            persons = list(face_recognizer.label_ids.keys())
        return jsonify({"persons": sorted(persons)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/get_person_images', methods=['GET'])
def get_person_images():
    """Get all images for a specific person."""
    name = request.args.get('name')
    if not name:
        return jsonify({"error": "Name is required"}), 400
        
    try:
        images = []
        safe_name = sanitize_name_for_path(name)
        
        if DEEPFACE_AVAILABLE:
            person_dir = os.path.join(DEEPFACE_DB_PATH, safe_name)
        else:
            # For OpenCV, we might not have the images organized by folder in the same way 
            # if we were only using the model file, but here we assume the folder structure exists.
            person_dir = os.path.join(DEEPFACE_DB_PATH, safe_name)

        if os.path.exists(person_dir):
            for filename in os.listdir(person_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(person_dir, filename)
                    with open(filepath, "rb") as f:
                        img_b64 = base64.b64encode(f.read()).decode('utf-8')
                        images.append({
                            "name": filename,
                            "data": f"data:image/jpeg;base64,{img_b64}"
                        })
        
        return jsonify({"images": images})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/delete_person', methods=['POST'])
def delete_person():
    """Delete a person and their data."""
    global embeddings_db
    try:
        data = request.get_json()
        name = data.get('name')
        if not name:
            return jsonify({"error": "Name is required"}), 400
            
        safe_name = sanitize_name_for_path(name)
        
        # Delete directory
        person_dir = os.path.join(DEEPFACE_DB_PATH, safe_name)
        if os.path.exists(person_dir):
            shutil.rmtree(person_dir)
            
        # Update DB
        if DEEPFACE_AVAILABLE:
            if safe_name in embeddings_db:
                del embeddings_db[safe_name]
                save_embeddings_db(embeddings_db)
        else:
            if name in face_recognizer.label_ids:
                del face_recognizer.label_ids[name]
                # Rebuild id_to_label
                face_recognizer.id_to_label = {v: k for k, v in face_recognizer.label_ids.items()}
                # Retrain model (expensive but necessary for OpenCV LBPH)
                face_recognizer.retrain_opencv_model()
                
                # Save updated mappings
                with open(LABEL_MAPPING_FILE, "wb") as f:
                    pickle.dump(face_recognizer.label_ids, f)
                with open(ID_TO_LABEL_FILE, "wb") as f:
                    pickle.dump(face_recognizer.id_to_label, f)

        return jsonify({"success": True, "message": f"Deleted {name}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/delete_image', methods=['POST'])
def delete_image():
    """Delete a specific image."""
    global embeddings_db
    try:
        data = request.get_json()
        person_name = data.get('person_name')
        image_name = data.get('image_name')
        
        if not person_name or not image_name:
            return jsonify({"error": "Person name and image name are required"}), 400
            
        safe_person_name = sanitize_name_for_path(person_name)
        image_path = os.path.join(DEEPFACE_DB_PATH, safe_person_name, image_name)
        
        if os.path.exists(image_path):
            os.remove(image_path)
            
            # Update embeddings DB
            if DEEPFACE_AVAILABLE and safe_person_name in embeddings_db:
                # Filter out the deleted image
                embeddings_db[safe_person_name] = [
                    entry for entry in embeddings_db[safe_person_name] 
                    if os.path.basename(entry["image_path"]) != image_name
                ]
                save_embeddings_db(embeddings_db)
                
            return jsonify({"success": True, "message": "Image deleted"})
        else:
            return jsonify({"error": "Image not found"}), 404
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok"}), 200

if __name__ == '__main__':
    setup_logging()
    # Start the server
    socketio.run(app, debug=False, port=5000)
