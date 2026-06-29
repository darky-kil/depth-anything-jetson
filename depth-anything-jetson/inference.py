import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import cv2
import time

INPUT_NAME  = 'pixel_values'       
OUTPUT_NAME = 'predicted_depth'   
INPUT_SIZE  = 518

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def load_engine(path):
    with open(path, 'rb') as f:
        return trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())

def preprocess(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    # Normalize with standard ImageNet weights (commonly used for hf community models)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return np.ascontiguousarray(img.transpose(2, 0, 1)[np.newaxis])  # 1x3xHxW

def main():
    engine  = load_engine('depth_anything_v2.engine')
    context = engine.create_execution_context()
    context.set_input_shape(INPUT_NAME, (1, 3, INPUT_SIZE, INPUT_SIZE))

    out_shape = tuple(context.get_tensor_shape(OUTPUT_NAME))
    print(f"Output shape: {out_shape}")

    h_in  = cuda.pagelocked_empty((1, 3, INPUT_SIZE, INPUT_SIZE), np.float32)
    h_out = cuda.pagelocked_empty(out_shape, np.float32)
    d_in  = cuda.mem_alloc(h_in.nbytes)
    d_out = cuda.mem_alloc(h_out.nbytes)
    stream = cuda.Stream()

    context.set_tensor_address(INPUT_NAME,  int(d_in))
    context.set_tensor_address(OUTPUT_NAME, int(d_out))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam 0 not found. Trying /dev/video1...")
        cap = cv2.VideoCapture(1)

    fps_list = []
    
    # NOTE: Set SAVE_VIDEO = True if running over SSH/PuTTY without an external monitor connected to Jetson
    SAVE_VIDEO = True  

    if SAVE_VIDEO:
        out_vid = cv2.VideoWriter('demo1.avi',
                    cv2.VideoWriter_fourcc(*'XVID'), 20, (INPUT_SIZE*2, INPUT_SIZE))
        print("Saving stream directly to demo.avi (Press Ctrl+C to stop later)...")

    print("Running. Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame read failed")
                break

            t0 = time.time()

            np.copyto(h_in, preprocess(frame))
            cuda.memcpy_htod_async(d_in, h_in, stream)
            context.execute_async_v3(stream.handle)
            cuda.memcpy_dtoh_async(h_out, d_out, stream)
            stream.synchronize()

            fps = 1.0 / (time.time() - t0)
            fps_list.append(fps)

            depth = h_out.squeeze()
            depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)

            rgb_vis = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
            display = np.hstack([rgb_vis, depth_color])
            cv2.putText(display, f'TRT FP16  {fps:.1f} FPS', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display, 'Depth Anything V2 - Jetson Orin Nano', (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            if SAVE_VIDEO:
                out_vid.write(display)
            else:
                cv2.imshow('Depth Anything V2', display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    except KeyboardInterrupt:
        print("\nStopping loop via Keyboard Interrupt.")

    cap.release()
    if SAVE_VIDEO:
        out_vid.release()
        print("Saved demo.avi successfully!")
    else:
        cv2.destroyAllWindows()

    if len(fps_list) > 10:
        avg = sum(fps_list[5:]) / len(fps_list[5:])
        print(f"\nAverage Live Inference Process FPS: {avg:.1f}")

if __name__ == '__main__':
    main()
