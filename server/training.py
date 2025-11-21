import os
import cv2
import numpy as np
import pickle
import shutil
from PIL import Image
import uuid
import base64
import sys
import logging

# Import shared utilities
from server.utils import setup_logging, resource_path, sanitize_name_for_path, decode_name_from_path, augment_image

# Define paths using the resource_path helper
DEEPFACE_DB_PATH = resource_path("deepface_db")
EMBEDDINGS_FILE = resource_path(os.path.join("server", "deepface_embeddings.pkl"))
KNOWN_FACES_DIR = resource_path("known_faces")

def check_deepface_available():
    """
    检查 DeepFace 是否可用
    """
    try:
        from deepface import DeepFace
        return True
    except ImportError:
        logging.warning("DeepFace 未安装或其依赖项有问题")
        return False

def organize_known_faces(socketio=None):
    """
    组织 known_faces 文件夹中的图片，支持子文件夹结构
    """
    if not os.path.exists(DEEPFACE_DB_PATH):
        os.makedirs(DEEPFACE_DB_PATH)
        logging.info(f"创建了 {DEEPFACE_DB_PATH} 文件夹")
    
    if not os.path.exists(KNOWN_FACES_DIR):
        raise FileNotFoundError(f"{KNOWN_FACES_DIR} 文件夹不存在，请创建并添加人脸图片")
    
    person_folders = [f for f in os.listdir(KNOWN_FACES_DIR) 
                     if os.path.isdir(os.path.join(KNOWN_FACES_DIR, f))]
    
    if not person_folders:
        raise FileNotFoundError(f"{KNOWN_FACES_DIR} 文件夹中没有人员子文件夹，请按照'人名/图片'的结构组织图片")
    
    logging.info("正在组织人脸图片...")
    if socketio:
        socketio.emit('training_progress', {'progress': 1, 'message': '正在组织源文件夹...'}) 

    total_images_processed = 0
    for person_name in person_folders:
        encoded_person_name = sanitize_name_for_path(person_name)
        person_src_dir = os.path.join(KNOWN_FACES_DIR, person_name)
        person_dst_dir = os.path.join(DEEPFACE_DB_PATH, encoded_person_name)
        
        if not os.path.exists(person_dst_dir):
            os.makedirs(person_dst_dir)
        
        # Get existing files in destination to avoid duplicates if possible
        existing_files = set(os.listdir(person_dst_dir))
        
        for image_file in os.listdir(person_src_dir):
            if image_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff")):
                src_path = os.path.join(person_src_dir, image_file)
                
                # Simple check: if we already have enough images, maybe skip? 
                # But for now, let's just copy if it seems new.
                # Since we rename files with UUID, it's hard to know if it's the same file without hashing.
                # For now, we will just copy. In a real incremental system, we'd track source files.
                # Optimization: Check if src_path was already processed (maybe store a manifest).
                # For this version, we'll assume known_faces is the source of truth.
                
                file_ext = os.path.splitext(image_file)[1]
                new_filename = f"{uuid.uuid4().hex}{file_ext}"
                dst_path = os.path.join(person_dst_dir, new_filename)
                try:
                    shutil.copy2(src_path, dst_path)
                    total_images_processed += 1
                except Exception as e:
                    logging.error(f"复制文件 {src_path} 时出错: {e}")
    
    logging.info(f"完成! 已处理 {total_images_processed} 张图片到 {DEEPFACE_DB_PATH} 文件夹中")
    return total_images_processed > 0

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

def generate_deepface_embeddings(socketio=None):
    """
    为 deepface_db 中的所有图像生成特征向量并保存。
    支持增量更新：如果图像已经有特征向量，则跳过。
    """
    from deepface import DeepFace
    logging.info("正在为 DeepFace 生成特征向量数据库...")
    if socketio:
        socketio.emit('training_progress', {'progress': 5, 'message': '开始生成特征向量...'}) 

    # Load existing embeddings
    embeddings_db = load_embeddings_db()
    
    person_folders = [f for f in os.listdir(DEEPFACE_DB_PATH) if os.path.isdir(os.path.join(DEEPFACE_DB_PATH, f))]

    if not person_folders:
        raise FileNotFoundError("数据库文件夹中没有人脸数据。请先组织图片。")

    total_persons = len(person_folders)
    
    # Create a set of processed image paths for fast lookup
    processed_images = set()
    for person_name, data_list in embeddings_db.items():
        for item in data_list:
            processed_images.add(item['image_path'])

    for i, person_name in enumerate(person_folders):
        decoded_person_name = decode_name_from_path(person_name)

        progress = int(5 + ((i / total_persons) * 90)) 
        message = f"正在处理: {decoded_person_name} ({i+1}/{total_persons})"
        logging.info(message)
        if socketio:
            socketio.emit('training_progress', {'progress': progress, 'message': message})

        person_dir = os.path.join(DEEPFACE_DB_PATH, person_name)
        if person_name not in embeddings_db:
            embeddings_db[person_name] = []

        # Get all images in the person's directory
        # We only augment ORIGINAL images (those without '_aug_' in name)
        # But if we already have augmented images on disk from previous runs, we should use them if not processed.
        # Wait, the previous logic generated augmented images on the fly during training?
        # No, `organize_known_faces` copies raw images.
        # `generate_deepface_embeddings` calls `augment_image`, which SAVES augmented images to disk.
        # So we need to be careful not to re-augment already augmented images.
        
        original_image_paths = [
            os.path.join(person_dir, f) 
            for f in os.listdir(person_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png')) and '_aug_' not in f
        ]

        for original_image_path in original_image_paths:
            # Check if this original image has been processed (or its augmentations)
            # If we want to be truly incremental, we should check if we have embeddings for this image.
            # But we also generate augmentations.
            
            # Strategy:
            # 1. Check if original image is in DB. If not, process it.
            # 2. If it is, check if we have its augmentations.
            
            # Simplified Incremental Strategy:
            # Check if original_image_path is in processed_images.
            if original_image_path in processed_images:
                # Assume augmentations are also done if original is done
                continue

            # If not processed, generate augmentations
            augmented_images = augment_image(original_image_path, num_augmentations=9)
            
            all_image_paths = [original_image_path]
            for j, aug_img in enumerate(augmented_images):
                # Use a deterministic name for augmentations based on original filename
                base_name = os.path.splitext(os.path.basename(original_image_path))[0]
                aug_filename = f"{base_name}_aug_{j}.jpg"
                aug_filepath = os.path.join(person_dir, aug_filename)
                
                # Only save if not exists (though augment_image generates new random augmentations, 
                # so maybe we should overwrite if we are re-processing? 
                # But here we are in the 'not processed' block, so we should save.)
                aug_img.save(aug_filepath)
                all_image_paths.append(aug_filepath)

            # Now generate embeddings for all (original + augmented)
            for filepath_to_process in all_image_paths:
                if filepath_to_process in processed_images:
                    continue

                try:
                    embedding_objs = DeepFace.represent(
                        img_path=filepath_to_process,
                        model_name="ArcFace",
                        detector_backend="opencv",
                        enforce_detection=False,
                        align=True
                    )
                    if embedding_objs:
                        embeddings_db[person_name].append({
                            "embedding": embedding_objs[0]["embedding"],
                            "image_path": filepath_to_process
                        })
                        processed_images.add(filepath_to_process)
                        
                except Exception as e:
                    error_message = f"\n处理图像 {os.path.basename(filepath_to_process)} 时出错: {e}"
                    logging.error(error_message)
                    # Don't emit error to UI for every single image failure, just log it
    
    # Clean up DB: remove entries for files that no longer exist
    # (Optional, but good for consistency)
    for person in list(embeddings_db.keys()):
        embeddings_db[person] = [
            entry for entry in embeddings_db[person] 
            if os.path.exists(entry['image_path'])
        ]
        if not embeddings_db[person]:
            del embeddings_db[person]

    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(embeddings_db, f)

def run_full_training_pipeline(socketio=None):
    try:
        if check_deepface_available():
            organize_known_faces(socketio=socketio)
            generate_deepface_embeddings(socketio=socketio)
            final_message = "完成! DeepFace 特征向量数据库已更新。"
            logging.info(final_message)
            if socketio:
                socketio.emit('training_progress', {'progress': 100, 'message': final_message})
                socketio.emit('training_finished', {'message': final_message})
        else:
            raise RuntimeError("DeepFace 未安装，无法执行训练。")

    except Exception as e:
        error_message = f"训练流程失败: {e}"
        logging.error(error_message)
        if socketio:
            socketio.emit('training_error', {'message': error_message})

if __name__ == "__main__":
    setup_logging()
    run_full_training_pipeline()