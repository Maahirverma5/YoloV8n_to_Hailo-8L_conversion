YOLOv8 to Hailo-8L Conversion Pipeline: 
1. Environment Setup

    A python 3.10 venv is mandatory because the Hailo v3.x compilers are strictly locked to Python 3.10.

    Install baseline dependencies:

       pip install ultralytics onnx onnxsim

2. Train the Model

    Train a lightweight YOLOv8 Nano model on the target dataset, I have used the inbuilt COCO128 dataset:

        yolo train model=yolov8n.pt data=coco128.yaml epochs=10 imgsz=640

3. Export to ONNX

    Translate the .pt weights into an ONNX blueprint by:

		yolo export model=runs/detect/train/weights/best.pt format=onnx opset=11 simplify=True imgsz=320

4. Install the Hailo Compiler

   	Download the Dataflow Compiler v3.x for Python 3.10 from the Hailo Developer Zone.

		pip install hailo_dataflow_compiler-3.x.x-cp310-cp310-linux_x86_64.whl

5. Quantize and Compile (.hef)

    Use the hailo_sdk_client to handle translation, INT8 quantization, and compilation.

		from hailo_sdk_client import ClientRunner
		
		runner = ClientRunner(hw_arch="hailo8l")
		
		# 1. Parse ONNX & slice off the unsupported final layer
		runner.translate_onnx_model(
		    "best.onnx", "yolov8n_coco",
		    start_node_names=['images'],
		    end_node_names=['/model.22/Concat', '/model.22/Sigmoid']
		)
		
		# 2. Maximize optimization for silicon mapping
		runner.load_model_script("performance_param(compiler_optimization_level=max)")
		
		# 3. Quantize using calibration image array (calib_data)
		runner.optimize(calib_data)
		
		# 4. Compile into the hardware binary
		with open("yolov8n_coco.hef", "wb") as f:
		    f.write(runner.compile())
