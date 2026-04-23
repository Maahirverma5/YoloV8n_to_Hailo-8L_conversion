import os
import numpy as np
from PIL import Image
from hailo_sdk_client import ClientRunner

# 1. Initialize for the Raspberry Pi AI Hat (Hailo-8L)
runner = ClientRunner(hw_arch="hailo8l")

# 2. Parse the ONNX model
print("Parsing ONNX...")
runner.translate_onnx_model(
    "best.onnx",
    "yolov8n_coco",
    start_node_names=['images'],
    end_node_names=['/model.22/Concat', '/model.22/Sigmoid']
)

# 3. Apply standard YOLO normalization & Maximize Optimization
hailo_script = """
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
performance_param(compiler_optimization_level=max)
"""
runner.load_model_script(hailo_script)

# 4. Load Calibration Data into a single block
dataset_path = "/home/maahir-verma/Downloads/AI_Hat_Project/datasets/coco128/images/train2017"
print("Loading calibration images...")

image_files = [f for f in os.listdir(dataset_path) if f.endswith('.jpg')][:100]

# CHANGED TO 320x320
calib_data = np.zeros((len(image_files), 320, 320, 3), dtype=np.float32)

for i, img_name in enumerate(image_files):
    img_path = os.path.join(dataset_path, img_name)
    # CHANGED TO 320, 320
    img = Image.open(img_path).convert('RGB').resize((320, 320))
    calib_data[i] = np.array(img).astype(np.float32)

# 5. Quantize (FP32 -> INT8)
print("Quantizing (this will take a minute or two)...")
runner.optimize(calib_data)

# 6. Compile and Save
print("Compiling HEF...")
hef = runner.compile()

with open("yolov8n_coco.hef", "wb") as f:
    f.write(hef)

print("Done! yolov8n_coco.hef is ready for the Pi.")