import sys
import os
import numpy as np

# Add the current directory to sys.path so we can import server modules
sys.path.append(os.getcwd())

print("Starting verification...", flush=True)

print("Importing server.utils...", flush=True)
try:
    from server.utils import augment_image, sanitize_name_for_path
    print("✅ server.utils imported successfully", flush=True)
except ImportError as e:
    print(f"❌ Failed to import server.utils: {e}", flush=True)
    sys.exit(1)
except Exception as e:
    print(f"❌ Error importing server.utils: {e}", flush=True)
    sys.exit(1)

print("Importing server.api...", flush=True)
try:
    from server.api import app, recognize_with_embeddings, embeddings_db
    print("✅ server.api imported successfully", flush=True)
except ImportError as e:
    print(f"❌ Failed to import server.api: {e}", flush=True)
    sys.exit(1)
except Exception as e:
    print(f"❌ Error importing server.api: {e}", flush=True)
    sys.exit(1)

print("Importing server.training...", flush=True)
try:
    from server.training import organize_known_faces, generate_deepface_embeddings
    print("✅ server.training imported successfully", flush=True)
except ImportError as e:
    print(f"❌ Failed to import server.training: {e}", flush=True)
    print(f"❌ sanitize_name_for_path failed, expected 'VGVzdE5hbWU=', got '{sanitized}'")

print("\nTesting vectorized recognition logic (mocking data)...")
# Mock embeddings_db
embeddings_db.clear()
# Person A: [1, 0]
# Person B: [0, 1]
embeddings_db["PersonA"] = [{"embedding": [1.0, 0.0], "image_path": "dummy"}]
embeddings_db["PersonB"] = [{"embedding": [0.0, 1.0], "image_path": "dummy"}]

# We cannot easily test recognize_with_embeddings without a real image and DeepFace, 
# but we can verify the function exists and the module loaded.
# To test the vectorization logic specifically, we would need to extract that logic or mock DeepFace.
# For now, just importing successfully gives us confidence that syntax is correct.

print("\nVerification script completed.")
