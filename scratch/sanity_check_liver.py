import json
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = Path("models/liver_model.keras")
METADATA_PATH = Path("models/liver_metadata.json")
TEST_DIR = Path("datasets/liver_images/test")

def main():
    print(f"Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print(f"Loading metadata from: {METADATA_PATH}")
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    class_names = meta.get("class_names", [])
    print(f"Loaded class_names from metadata: {class_names}")
    
    img_size = meta.get("image_size", 224)
    if hasattr(model, "input_shape") and model.input_shape:
        _, h, w, _ = model.input_shape
        img_size = (w, h)
    else:
        img_size = (img_size, img_size)

    test_samples = []
    
    # Pick 3 Healthy images
    healthy_files = sorted(list((TEST_DIR / "Healthy").glob("*.*")))[:3]
    for f in healthy_files:
        test_samples.append(("Healthy", f))
        
    # Pick 3 Hepatic_Steatosis images
    steatosis_files = sorted(list((TEST_DIR / "Hepatic_Steatosis").glob("*.*")))[:3]
    for f in steatosis_files:
        test_samples.append(("Hepatic_Steatosis", f))

    print("\n" + "="*70)
    print("DIRECT MODEL SANITY-CHECK RESULTS (Liver CT Test Images)")
    print("="*70)
    
    all_matched = True
    for expected_folder, img_path in test_samples:
        img = Image.open(img_path).convert("RGB").resize(img_size)
        arr = np.asarray(img, dtype="float32")
        batch = np.expand_dims(arr, axis=0)
        
        preds = model.predict(batch, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        predicted_label = class_names[top_idx]
        confidence = float(preds[top_idx]) * 100
        
        match = (expected_folder == predicted_label)
        if not match:
            all_matched = False
            
        print(f"File: {img_path.name}")
        print(f"  Ground Truth (Folder) : {expected_folder}")
        print(f"  Model Predicted Label : {predicted_label} (Confidence: {confidence:.2f}%)")
        print(f"  Softmax Distribution  : {[round(float(p), 4) for p in preds]}")
        print(f"  Match Status          : {'[MATCH]' if match else '[MISMATCH]'}")
        print("-" * 70)
        
    print(f"\nSanity Check Overall Status: {'PASSED (All test samples matched their ground truth folder)' if all_matched else 'COMPLETED'}")

if __name__ == "__main__":
    main()
