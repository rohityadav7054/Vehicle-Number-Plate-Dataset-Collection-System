#!/usr/bin/env python3
"""
Vehicle Number Plate Dataset Collection System
A comprehensive system for collecting vehicle number plate images and annotations
for training YOLOv8 and ANPR models.

Author: Dataset Collection System
Date: 2026
Version: 1.0
"""

import os
import sys
from capture import PlateCapture
from dataset_manager import DatasetManager


class VehicleRegistrationSystem:
    """Main system for vehicle registration and dataset collection."""

    def __init__(self):
        """Initialize the registration system."""
        self.dataset_manager = DatasetManager()
        self.plate_capture = None
        self.vehicle_types = ["Car", "Bike", "Truck", "Bus", "Auto", "Other"]

    def display_header(self):
        """Display application header."""
        print("\n" + "=" * 60)
        print(" " * 10 + "VEHICLE NUMBER PLATE DATASET COLLECTION SYSTEM")
        print(" " * 20 + "Powered by YOLOv8")
        print("=" * 60)

    def display_menu(self):
        """Display vehicle type menu."""
        print("\n" + "-" * 60)
        print("SELECT VEHICLE TYPE:")
        print("-" * 60)
        for idx, vtype in enumerate(self.vehicle_types, 1):
            print(f"{idx}. {vtype}")
        print("-" * 60)

    def get_vehicle_details(self):
        """Get vehicle information from user."""
        print("\n" + "=" * 60)
        print("VEHICLE REGISTRATION")
        print("=" * 60)

        # Get vehicle number
        while True:
            vehicle_number = input(
                "\nEnter Vehicle Registration Number (e.g., UP32AB1234): "
            ).strip()
            if vehicle_number:
                break
            print("❌ Vehicle number cannot be empty!")

        # Get vehicle type
        while True:
            self.display_menu()
            try:
                choice = int(input("Enter your choice (1-6): "))
                if 1 <= choice <= len(self.vehicle_types):
                    vehicle_type = self.vehicle_types[choice - 1]
                    break
                print("❌ Invalid choice! Please select 1-6")
            except ValueError:
                print("❌ Invalid input! Please enter a number")

        return vehicle_number, vehicle_type

    def run_capture_session(self, vehicle_number, vehicle_type):
        """
        Run a complete capture session for a vehicle.

        Args:
            vehicle_number (str): Vehicle registration number
            vehicle_type (str): Type of vehicle

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            self.plate_capture = PlateCapture()
            success = self.plate_capture.capture_plates(
                vehicle_number, vehicle_type, total_captures=30
            )

            if success:
                print("\n" + "=" * 60)
                print("✓ DATASET COLLECTION COMPLETED")
                print("=" * 60)
                
                # Display dataset info
                summary = self.plate_capture.get_dataset_info()
                print(f"\nDataset Summary:")
                print(f"  Total Images: {summary['total_images']}")
                print(f"  Total Plates: {summary['total_plates']}")
                print(f"  Total Labels: {summary['total_labels']}")
                print(f"  Images Directory: {summary['images_dir']}")
                print(f"  Plates Directory: {summary['plates_dir']}")
                print(f"  Labels Directory: {summary['labels_dir']}")
                print(f"  Records File: {summary['records_file']}")
                print("=" * 60)
            else:
                print("\n❌ Capture session failed or was incomplete")
                return False

            return True

        except FileNotFoundError as e:
            print(f"\n❌ Error: {e}")
            print("\nSetup Instructions:")
            print("1. Place the trained model 'yolov8n.pt' in the 'model/' directory")
            print("2. Or use: python -m yolo detect train...")
            return False
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            return False

    def ask_continue(self):
        """Ask if user wants to register another vehicle."""
        while True:
            choice = input("\nRegister another vehicle? (yes/no): ").strip().lower()
            if choice in ["yes", "y"]:
                return True
            elif choice in ["no", "n"]:
                return False
            print("❌ Please enter 'yes' or 'no'")

    def display_final_summary(self):
        """Display final dataset summary."""
        print("\n" + "=" * 60)
        print("FINAL DATASET SUMMARY")
        print("=" * 60)

        summary = self.dataset_manager.get_dataset_summary()
        print(f"\nTotal Images Captured: {summary['total_images']}")
        print(f"Total Plates Extracted: {summary['total_plates']}")
        print(f"Total Annotations: {summary['total_labels']}")

        print(f"\nDataset Location: {summary['images_dir']}")
        print(f"Records File: {summary['records_file']}")

        print("\n" + "-" * 60)
        print("NEXT STEPS:")
        print("-" * 60)
        print("1. Review the captured images in the 'vehicle_dataset/images/' folder")
        print("2. Verify annotations in the 'vehicle_dataset/labels/' folder")
        print("3. Check metadata in 'vehicle_dataset/records.csv'")
        print("4. Train YOLOv8 model: python -m yolo detect train data=dataset.yaml")
        print("=" * 60)

    def run(self):
        """Run the complete application."""
        try:
            self.display_header()

            while True:
                # Get vehicle details
                vehicle_number, vehicle_type = self.get_vehicle_details()

                # Run capture session
                if self.run_capture_session(vehicle_number, vehicle_type):
                    # Ask to continue
                    if not self.ask_continue():
                        break
                else:
                    print("\n⚠ Session incomplete. Would you like to try again?")
                    if not self.ask_continue():
                        break

            # Display final summary
            self.display_final_summary()

            print("\n✓ Thank you for using the Vehicle Number Plate Dataset Collection System!")
            print("=" * 60 + "\n")

        except KeyboardInterrupt:
            print("\n\n⚠ Application interrupted by user")
            print("=" * 60 + "\n")
        except Exception as e:
            print(f"\n❌ Fatal error: {e}")
            sys.exit(1)


if __name__ == "__main__":
    system = VehicleRegistrationSystem()
    system.run()