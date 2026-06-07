import os
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class DatasetManager:
    """Manages dataset structure, CSV records, and annotation files."""

    def __init__(self, dataset_root="vehicle_dataset"):
        """
        Initialize dataset manager.

        Args:
            dataset_root (str): Root directory for dataset storage
        """
        self.dataset_root = dataset_root
        self.images_dir = os.path.join(dataset_root, "images")
        self.labels_dir = os.path.join(dataset_root, "labels")
        self.plates_dir = os.path.join(dataset_root, "plates")
        self.records_file = os.path.join(dataset_root, "records.csv")

        self.record_id = 0
        self.setup_directories()
        self.initialize_csv()

    def setup_directories(self):
        """Create dataset directory structure if it doesn't exist."""
        directories = [
            self.dataset_root,
            self.images_dir,
            self.labels_dir,
            self.plates_dir,
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"✓ Directory ready: {directory}")

    def initialize_csv(self):
        """Initialize records.csv with headers if it doesn't exist."""
        if not os.path.exists(self.records_file):
            headers = [
                "record_id",
                "vehicle_number",
                "vehicle_type",
                "image_name",
                "plate_image_name",
                "label_file",
                "capture_time",
            ]
            with open(self.records_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
            print(f"✓ CSV initialized: {self.records_file}")
        else:
            with open(self.records_file, "r") as f:
                reader = csv.reader(f)
                rows = list(reader)
                self.record_id = len(rows) - 1

    def get_next_record_id(self):
        """Get the next record ID."""
        self.record_id += 1
        return self.record_id

    def save_yolo_annotation(
        self, label_filename, bbox_coords, class_id=0
    ):
        """
        Save YOLO format annotation file.

        Args:
            label_filename (str): Name of the label file (without path)
            bbox_coords (tuple): Normalized coordinates (center_x, center_y, width, height)
            class_id (int): Class ID (0 for number plate)
        """
        label_path = os.path.join(self.labels_dir, label_filename)
        center_x, center_y, width, height = bbox_coords

        with open(label_path, "w") as f:
            f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")

        return label_path

    def add_record(
        self,
        vehicle_number,
        vehicle_type,
        image_name,
        plate_image_name,
        label_file,
    ):
        """
        Add a new record to records.csv.

        Args:
            vehicle_number (str): Vehicle registration number
            vehicle_type (str): Type of vehicle
            image_name (str): Name of the original frame image
            plate_image_name (str): Name of the cropped plate image
            label_file (str): Name of the YOLO label file
        """
        record_id = self.get_next_record_id()
        capture_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.records_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    record_id,
                    vehicle_number,
                    vehicle_type,
                    image_name,
                    plate_image_name,
                    label_file,
                    capture_time,
                ]
            )

    def get_image_path(self, image_name):
        """Get full path for an image file."""
        return os.path.join(self.images_dir, image_name)

    def get_plate_path(self, plate_name):
        """Get full path for a plate image file."""
        return os.path.join(self.plates_dir, plate_name)

    def get_label_path(self, label_name):
        """Get full path for a label file."""
        return os.path.join(self.labels_dir, label_name)

    def generate_filenames(self, vehicle_number, capture_index):
        """
        Generate standardized filenames for a capture.

        Args:
            vehicle_number (str): Vehicle registration number
            capture_index (int): Capture index (1-30)

        Returns:
            dict: Dictionary with image_name, plate_name, label_name
        """
        clean_vehicle = vehicle_number.replace(" ", "_").upper()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        base_name = f"{clean_vehicle}_{timestamp}_{capture_index:05d}"

        return {
            "image_name": f"{base_name}.jpg",
            "plate_name": f"plate_{base_name}.jpg",
            "label_name": f"{base_name}.txt",
        }

    def create_sample_dataset(self, samples=None, overwrite=False):
        """
        Generate a small sample dataset with placeholder images, plate crops, labels, and records.

        Args:
            samples (list[dict] | None): Optional sample metadata list.
            overwrite (bool): Remove existing dataset files before creating samples.

        Returns:
            list[dict]: Sample record metadata that was created.
        """
        if overwrite:
            self._clear_dataset()
            self.initialize_csv()

        if samples is None:
            samples = [
                {
                    "vehicle_number": "UP32AA0001",
                    "vehicle_type": "Car",
                    "bbox": (180, 300, 460, 370),
                },
                {
                    "vehicle_number": "UP32BB0002",
                    "vehicle_type": "Bike",
                    "bbox": (210, 320, 520, 380),
                },
            ]

        created_records = []
        frame_width = 640
        frame_height = 480
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for idx, sample in enumerate(samples, start=1):
            vehicle_number = sample["vehicle_number"]
            vehicle_type = sample["vehicle_type"]
            x1, y1, x2, y2 = sample["bbox"]

            image_name = f"{vehicle_number}_{timestamp}_{idx:02d}.jpg"
            plate_name = f"plate_{vehicle_number}_{timestamp}_{idx:02d}.jpg"
            label_name = f"{vehicle_number}_{timestamp}_{idx:02d}.txt"

            image = self._create_placeholder_image(frame_width, frame_height, vehicle_number, x1, y1, x2, y2)
            cv2.imwrite(self.get_image_path(image_name), image)

            plate_crop = image[y1:y2, x1:x2]
            cv2.imwrite(self.get_plate_path(plate_name), plate_crop)

            bbox_normalized = self._normalize_bbox(x1, y1, x2, y2, frame_width, frame_height)
            self.save_yolo_annotation(label_name, bbox_normalized, class_id=0)
            self.add_record(vehicle_number, vehicle_type, image_name, plate_name, label_name)

            created_records.append(
                {
                    "record_id": self.record_id,
                    "vehicle_number": vehicle_number,
                    "vehicle_type": vehicle_type,
                    "image_name": image_name,
                    "plate_image_name": plate_name,
                    "label_file": label_name,
                }
            )

        return created_records

    def _create_placeholder_image(self, width, height, vehicle_number, x1, y1, x2, y2):
        """
        Create a placeholder sample image with a simulated number plate rectangle.
        """
        image = 255 - 55 * np.ones((height, width, 3), dtype=np.uint8)
        cv2.rectangle(image, (x1, y1), (x2, y2), (240, 240, 240), -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 2)
        cv2.putText(
            image,
            vehicle_number,
            (x1 + 5, y1 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        return image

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

    def _clear_dataset(self):
        """Remove existing dataset images, plates, labels, and records."""
        for directory in [self.images_dir, self.plates_dir, self.labels_dir]:
            for filename in os.listdir(directory):
                file_path = os.path.join(directory, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

        if os.path.exists(self.records_file):
            os.remove(self.records_file)

        self.record_id = 0

    def get_dataset_summary(self):
        """Get summary statistics of the dataset."""
        image_count = len(os.listdir(self.images_dir)) if os.path.exists(self.images_dir) else 0
        plate_count = len(os.listdir(self.plates_dir)) if os.path.exists(self.plates_dir) else 0
        label_count = len(os.listdir(self.labels_dir)) if os.path.exists(self.labels_dir) else 0

        return {
            "total_images": image_count,
            "total_plates": plate_count,
            "total_labels": label_count,
            "images_dir": self.images_dir,
            "plates_dir": self.plates_dir,
            "labels_dir": self.labels_dir,
            "records_file": self.records_file,
        }
    
























