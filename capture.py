import cv2
import time
import os
import numpy as np
from ultralytics import YOLO
from dataset_manager import DatasetManager


class PlateCapture:
    """Handles webcam-based plate detection and image capture."""

    def __init__(self, model_path=None):
        """
        Initialize plate capture system.

        Args:
            model_path (str | None): Path to YOLOv8 model file
        """
        self.model_path = model_path or self._find_model_path()
        self.model = self._load_model(self.model_path)
        self.dataset_manager = DatasetManager()
        self.capture_count = 0
        self.cap = None

    def _find_model_path(self):
        """Find an available YOLO model file in the model directory."""
        candidate_files = [
            "yolov8_plate.pt",
            "yolov8n.pt",
            "yolov8s.pt",
            "yolov8m.pt",
            "yolov8l.pt",
            "yolov8x.pt",
        ]

        model_dir = os.path.join("model")
        for candidate in candidate_files:
            candidate_path = os.path.join(model_dir, candidate)
            if os.path.exists(candidate_path):
                print(f"✓ Found model file: {candidate_path}")
                return candidate_path

        if os.path.isdir(model_dir):
            for filename in os.listdir(model_dir):
                if filename.lower().endswith(".pt"):
                    fallback_path = os.path.join(model_dir, filename)
                    print(f"✓ Using fallback model file: {fallback_path}")
                    return fallback_path

        raise FileNotFoundError(
            "Model file not found in the model/ directory. "
            "Place yolov8_plate.pt, yolov8n.pt, or another YOLO .pt model file inside model/."
        )

    def _load_model(self, model_path):
        """Load YOLO model with error handling."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Place a .pt model inside the model/ directory."
            )

        model = YOLO(model_path)
        print(f"✓ Model loaded: {model_path}")
        return model

    def _normalize_bbox(self, x1, y1, x2, y2, frame_width, frame_height):
        """
        Convert pixel coordinates to YOLO normalized format.

        Args:
            x1, y1, x2, y2: Bounding box in pixel coordinates
            frame_width, frame_height: Frame dimensions

        Returns:
            tuple: Normalized (center_x, center_y, width, height)
        """
        center_x = ((x1 + x2) / 2) / frame_width
        center_y = ((y1 + y2) / 2) / frame_height
        width = (x2 - x1) / frame_width
        height = (y2 - y1) / frame_height

        return (center_x, center_y, width, height)

    def _validate_bbox(self, x1, y1, x2, y2):
        """Validate bounding box coordinates."""
        return x2 > x1 and y2 > y1

    def process_captured_image(self, image_bytes, vehicle_number, vehicle_type):
        """
        Process a captured image from st.camera_input() and save to dataset.

        Args:
            image_bytes (bytes): Image data from st.camera_input()
            vehicle_number (str): Vehicle registration number
            vehicle_type (str): Type of vehicle

        Returns:
            dict: Result with detection info and file paths
        """
        import io
        from PIL import Image

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            frame_height, frame_width = frame.shape[:2]

            results = self.model(frame, conf=0.35)

            annotated_frame = frame.copy()
            detections = []
            capture_index = 1

            for result in results:
                boxes = result.boxes

                for box in boxes:
                    try:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        if not self._validate_bbox(x1, y1, x2, y2):
                            continue

                        plate = frame[y1:y2, x1:x2]
                        if plate.size == 0:
                            continue

                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        filenames = self.dataset_manager.generate_filenames(
                            vehicle_number, capture_index
                        )

                        image_path = self.dataset_manager.get_image_path(filenames["image_name"])
                        cv2.imwrite(image_path, frame)

                        plate_path = self.dataset_manager.get_plate_path(filenames["plate_name"])
                        cv2.imwrite(plate_path, plate)

                        bbox_normalized = self._normalize_bbox(x1, y1, x2, y2, frame_width, frame_height)
                        self.dataset_manager.save_yolo_annotation(
                            filenames["label_name"], bbox_normalized, class_id=0
                        )

                        self.dataset_manager.add_record(
                            vehicle_number,
                            vehicle_type,
                            filenames["image_name"],
                            filenames["plate_name"],
                            filenames["label_name"],
                        )

                        detections.append(
                            {
                                "bbox": (x1, y1, x2, y2),
                                "image_name": filenames["image_name"],
                                "plate_name": filenames["plate_name"],
                            }
                        )

                        break

                    except Exception as e:
                        print(f"⚠ Error processing detection: {e}")
                        continue

                if detections:
                    break

            self.capture_count = 1 if detections else 0
            return {
                "success": True,
                "detections": detections,
                "annotated_frame": annotated_frame,
                "capture_count": self.capture_count,
            }

        except Exception as e:
            print(f"❌ Error processing image: {e}")
            return {
                "success": False,
                "error": str(e),
                "capture_count": self.capture_count,
            }

    def capture_plates(
        self,
        vehicle_number,
        vehicle_type,
        total_captures=30,
        use_streamlit=False,
        frame_callback=None,
        status_callback=None,
    ):
        """
        Capture number plate images from webcam.

        Args:
            vehicle_number (str): Vehicle registration number
            vehicle_type (str): Type of vehicle
            total_captures (int): Number of images to capture
            use_streamlit (bool): If True, use callbacks instead of OpenCV windows
            frame_callback (callable): Callback for frame display in Streamlit
            status_callback (callable): Callback for status updates in Streamlit

        Returns:
            bool: True if successful, False otherwise
        """
        self.capture_count = 0
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            print("❌ Error: Cannot open webcam")
            return False

        print("\n" + "=" * 50)
        print("STARTING PLATE CAPTURE")
        print("=" * 50)
        print(f"Vehicle Number: {vehicle_number}")
        print(f"Vehicle Type: {vehicle_type}")
        print(f"Target Captures: {total_captures}")
        print("=" * 50)

        try:
            while self.capture_count < total_captures:
                ret, frame = self.cap.read()

                if not ret:
                    print("⚠ Failed to read frame from webcam")
                    continue

                frame_height, frame_width = frame.shape[:2]

                # Run YOLO detection
                results = self.model(frame, conf=0.35)

                annotated_frame = frame.copy()
                plate_detected = False

                for result in results:
                    boxes = result.boxes

                    for box in boxes:
                        try:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])

                            # Validate bounding box
                            if not self._validate_bbox(x1, y1, x2, y2):
                                continue

                            # Extract plate region
                            plate = frame[y1:y2, x1:x2]

                            if plate.size == 0:
                                continue

                            # Draw bounding box
                            cv2.rectangle(
                                annotated_frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2,
                            )

                            # Save images only once per detection cycle
                            if not plate_detected:
                                self.capture_count += 1

                                # Generate filenames
                                filenames = self.dataset_manager.generate_filenames(
                                    vehicle_number, self.capture_count
                                )

                                # Save original frame
                                image_path = self.dataset_manager.get_image_path(
                                    filenames["image_name"]
                                )
                                cv2.imwrite(image_path, frame)

                                # Save cropped plate
                                plate_path = self.dataset_manager.get_plate_path(
                                    filenames["plate_name"]
                                )
                                cv2.imwrite(plate_path, plate)

                                # Generate YOLO annotation
                                bbox_normalized = self._normalize_bbox(
                                    x1, y1, x2, y2, frame_width, frame_height
                                )
                                self.dataset_manager.save_yolo_annotation(
                                    filenames["label_name"], bbox_normalized, class_id=0
                                )

                                # Add record to CSV
                                self.dataset_manager.add_record(
                                    vehicle_number,
                                    vehicle_type,
                                    filenames["image_name"],
                                    filenames["plate_name"],
                                    filenames["label_name"],
                                )

                                print(
                                    f"✓ Captured Image {self.capture_count}/{total_captures} "
                                    f"(Size: {plate.shape[1]}x{plate.shape[0]})"
                                )

                                plate_detected = True
                                time.sleep(3)
                                break

                        except Exception as e:
                            print(f"⚠ Error processing detection: {e}")
                            continue

                # Display live feed
                display_text = f"Captured: {self.capture_count}/{total_captures}"
                cv2.putText(
                    annotated_frame,
                    display_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                if use_streamlit and frame_callback:
                    try:
                        display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        frame_callback(display_frame)
                    except Exception as e:
                        print(f"⚠ Streamlit frame callback error: {e}")
                else:
                    cv2.imshow("Number Plate Detection - Dataset Collection", annotated_frame)

                    # Exit on ESC key
                    if cv2.waitKey(1) == 27:
                        print("\n⚠ Capture interrupted by user")
                        break

                if use_streamlit and status_callback:
                    status_callback(self.capture_count, total_captures)

            return self.capture_count == total_captures

        except Exception as e:
            print(f"❌ Error during capture: {e}")
            return False

        finally:
            self.cleanup(use_streamlit=use_streamlit)

    def cleanup(self, use_streamlit=False):
        """Release webcam and close windows."""
        if self.cap:
            self.cap.release()
        if not use_streamlit:
            cv2.destroyAllWindows()
        print("\n✓ Webcam released and windows closed")

    def get_dataset_info(self):
        """Get current dataset information."""
        return self.dataset_manager.get_dataset_summary()