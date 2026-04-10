# Technical Report – Multi-Object Detection and Persistent ID Tracking in Sports Video

## 1. Objective

The goal of this project is to automatically detect all relevant moving subjects in a real-world sports video and assign each subject a unique, persistent ID that remains as stable as possible over time. The system should robustly handle camera motion, occlusions, scale changes, and visually similar players while producing an annotated output video and machine-readable tracking data (CSV).

## 2. Data / Video

- Sport / event: `<e.g., football match highlight / cricket innings / marathon>`
- Source: Public YouTube video – `<https://youtu.be/QXhV148EryQ?si=xx1yYDWRv-EMGU_v>`

The video was chosen because it contains multiple players moving simultaneously, frequent overlaps and occlusions, and realistic broadcast camera motion, which together provide a challenging but representative test case for multi-object tracking.

## 3. Method

### 3.1 Detection Model – YOLOv8n

For object/subject detection, I used **YOLOv8n**, the nano variant of the Ultralytics YOLOv8 object detector pretrained on the COCO dataset. YOLOv8n is a one-stage convolutional detector that predicts bounding boxes and class probabilities in a single forward pass, making it well suited for video pipelines where speed is important.

Key choices:

- **Model:** `yolov8n.pt` (COCO pretrained).
- **Class:** limited to `person` (class ID 0) to focus on players, referees, and other on-field humans.
- **Thresholds:** confidence ≈ 0.25 and IoU ≈ 0.45 as a balance between recall and precision.

Motivation:

- YOLOv8 provides a robust, well-tested detector with an easy Python API for video processing.
- The nano variant is lightweight, which keeps inference time manageable while still giving high-quality person detections for broadcast sports footage.

### 3.2 Tracking Algorithm – ByteTrack

For identity assignment across frames, I used **ByteTrack** through the Ultralytics tracking interface. The overall strategy is tracking-by-detection: each frame is first processed by the detector, and the tracker associates detections over time to maintain track IDs.

Key aspects of ByteTrack:

- Works directly on per-frame detections and uses both high- and low-confidence detections for more stable association.
- Maintains an internal state per track (position, motion) and reuses detections across frames to keep IDs consistent.
- Integrated into the Ultralytics tracking mode, so it can be enabled simply via a tracker configuration (e.g., `bytetrack.yaml`) while calling `model.track(...)`.

In the implementation:

- Tracking is run with `persist=True` so the tracker keeps memory of objects across frames.
- Track IDs are read from the tracking results (per box) and overlaid in the output video as `ID k`.
- Each tracked box also contributes to a short trajectory trail drawn using the recent centers of that ID.

### 3.3 Implementation Details

- **Language & libraries:** Python, Ultralytics YOLO, OpenCV, NumPy, CSV.
- **Pipeline:**
  1. Read video using OpenCV.
  2. For each frame (or every Nth frame), run `model.track(...)` with YOLOv8n + ByteTrack.
  3. Extract bounding boxes, confidence, class ID, and `track_id` for each detection.
  4. Draw bounding boxes, ID labels, and trajectory trails on the frame.
  5. Write the annotated frame to an output video.
  6. Append one row per detection to a CSV file with frame index, ID, and box geometry.
- **Classes:** filtered to `person` to avoid unnecessary tracking of non-human classes.
- **Frame skipping:** optional `frame_step` parameter to control how many frames to process (e.g., 1 = every frame, 2 = every second frame) to trade off speed vs. temporal resolution.
- **Outputs:**
  - Annotated video (MP4) with boxes + IDs + trails.
  - `tracks.csv` with one row per tracked detection.
  - Sample screenshots from the annotated video for qualitative inspection.

## 4. ID Consistency and Handling Real-World Challenges

### 4.1 ID Consistency Strategy

ID consistency is achieved by combining:

- Frame-wise YOLOv8n detections with reasonably tight thresholds.
- ByteTrack’s association logic that links detections over time based on position and motion.
- Persistent tracking (`persist=True`) so the tracker maintains state across frames.

Each active subject gets a unique integer `track_id`. As long as ByteTrack can continuously associate detections for that subject, the ID remains the same. When a player leaves the frame, the tracker eventually drops that ID; if the player re-enters and is not confidently linked back, a new ID may be assigned.

The pipeline stabilizes IDs further by:

- Ignoring extremely small or low-confidence detections that are likely noise.
- Drawing short trajectory trails, which visually reinforce the continuity of each ID across frames.

### 4.2 Handling Real-World Video Challenges

- **Occlusion and overlap:** When players intersect or partially occlude each other, the tracker may temporarily lose or reassign IDs. Short occlusions are usually handled correctly, but long or complete occlusions can result in new IDs being created.
- **Camera motion (pan/zoom):** YOLOv8n’s robustness plus continuous tracking helps maintain IDs under moderate camera motion. Rapid pans can momentarily degrade detection quality, impacting tracking.
- **Scale changes:** As the broadcast zooms in or out, player sizes change; YOLOv8n’s multi-scale feature maps and ByteTrack’s spatial reasoning still maintain reasonable associations in most cases.
- **Similar-looking subjects:** Players on the same team wear nearly identical uniforms. Because this pipeline does not use appearance embeddings (like DeepSORT re-ID features), there can be ID switches when several similar players cluster together.

## 5. Results

### 5.1 Qualitative Observations

You should customize this section based on what you observed. Example structure:

- For most of the video, each player is assigned a stable ID that follows them as they move across the field.
- During sequences where players are well separated, IDs remain consistent with almost no visible switches.
- In crowded regions (e.g., penalty area, close camera shots), a few ID switches occur when players cross or tightly overlap.
- When players exit and later re-enter the frame, they sometimes receive new IDs, as expected in tracking-by-detection without long-term re-identification.

### 5.2 Evidence

- Annotated video (`annotated_video.mp4`) clearly shows bounding boxes and IDs for each tracked person.
- Screenshots extracted from the annotated video (e.g., several frames at different times) illustrate stable IDs and example failure cases.
- The CSV (`tracks.csv`) provides per-frame data that can be used to inspect trajectories or compute simple statistics (e.g., number of active players over time).

## 6. Challenges and Failure Cases

Main challenges encountered:

1. **Dense player clusters:** When multiple players occupy a small area, bounding boxes overlap heavily. The tracker sometimes swaps IDs between players or temporarily loses one track.
2. **Long occlusions / exits:** Players who disappear behind others or move off-screen for several seconds often come back with a new ID because the tracker cannot confidently maintain their identity over a long gap.
3. **Small / distant players:** When the camera shows a wide view of the entire field, players can become very small in the frame. Detections in these cases are less accurate, leading to occasional missed or flickering boxes.
4. **Non-player persons:** Referees or staff near the field are also detected as `person` and tracked. This is expected given the generic COCO model and is handled as part of the scene.
