import sys
import cv2
import numpy as np
import argparse
from pathlib import Path

# --- Compatibility Patch ---
# Reintroduces np.float to prevent legacy ByteTrack from crashing on newer NumPy versions
np.float = float 

# --- Path Setup ---
# Appends the local ByteTrack clone to the system path for importing
current_dir = Path(__file__).resolve().parent
bytetrack_path = current_dir / "ByteTrack"
sys.path.append(str(bytetrack_path))

try:
    from yolox.tracker.byte_tracker import BYTETracker
except ImportError:
    print("Error: Could not import BYTETracker")
    sys.exit(1)

from ultralytics import YOLOv10

class ByteTrackArgs:
    """Mock argument class to pass configuration parameters into ByteTrack."""
    def __init__(self, track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False):
        self.track_thresh = track_thresh  # Threshold for initial high-confidence matching
        self.track_buffer = track_buffer  # Frames to remember a lost track (handles occlusion)
        self.match_thresh = match_thresh  # IoU overlap required for a match
        self.mot20 = mot20                

def main():
    # --- 1. Configuration ---
    VIDEO_PATH = "videoplayback.mp4"
    OUTPUT_PATH = "sample_output.mp4"
    MODEL_PATH = "yolov10/yolov10m.pt" 

    print(f"Loading YOLOv10 from {MODEL_PATH}...")
    detector = YOLOv10(MODEL_PATH)

    # Initialize ByteTrack with parameters optimized for erratic sports motion
    byte_args = ByteTrackArgs(
        track_thresh=0.5, 
        track_buffer=60,  # Increased to survive long pile-ups
        match_thresh=0.4, # Loosened to allow for fast player sprints/cuts
        mot20=False
    )
    # Forced frame_rate prevents the Kalman Filter from over-predicting distance
    tracker = BYTETracker(byte_args, frame_rate=15)

    # --- 2. Video Setup ---
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open video {VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_id = 0
    
    # --- 3. Main Processing Loop ---
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # A. Detection: conf=0.05 catches blurry frames for ByteTrack's second-pass association
        results = detector.predict(frame, conf=0.05, classes=[0], verbose=False)
        
        # Extract raw bounding box tensor from YOLO
        if len(results[0].boxes) > 0:
            detections = results[0].boxes.data.cpu().numpy() 
        else:
            detections = np.empty((0, 5))

        # B. Preprocessing & Formatting (The Bridge)
        # ByteTrack strictly requires an [N, 5] array: [x1, y1, x2, y2, confidence]
        # This step strips the class ID (index 5) from the YOLOv10 output.
        if detections.shape[0] > 0:
            formatted_dets = detections[:, :5]
        else:
            formatted_dets = np.empty((0, 5))

        # C. Temporal Association
        # Pass the formatted boxes into ByteTrack to update player IDs
        online_targets = tracker.update(formatted_dets, [height, width], (height, width))

        # D. Visualization
        for t in online_targets:
            tlwh = t.tlwh       # Top-left x, Top-left y, width, height
            tid = t.track_id    # The persistent player ID
            score = t.score

            # Draw bounding box
            cv2.rectangle(frame, (int(tlwh[0]), int(tlwh[1])), 
                        (int(tlwh[0]+tlwh[2]), int(tlwh[1]+tlwh[3])), (0, 255, 0), 2)

            # Draw ID and confidence score overlay
            cv2.putText(frame, f"ID: {tid} Score: ({score:.2f})", (int(tlwh[0]), int(tlwh[1])-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out.write(frame)

        if frame_id % 10 == 0:
            print(f"Processing frame {frame_id}...")
            
        if frame_id >= 150:
            print("Reached 150 frames. Stopping early to create a small sample.")
            break
        
        frame_id += 1

    # --- 4. Cleanup ---
    cap.release()
    out.release()
    print(f"Done! Output saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()