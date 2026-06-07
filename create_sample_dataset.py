from dataset_manager import DatasetManager


if __name__ == "__main__":
    manager = DatasetManager()
    print("Creating a small sample dataset in vehicle_dataset...")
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
    records = manager.create_sample_dataset(samples=samples, overwrite=True)
    print(f"Created {len(records)} sample records.")
    for record in records:
        print(record)
    print("Sample dataset creation complete.")
