import streamlit as st
import pandas as pd
from pathlib import Path
import cv2

from capture import PlateCapture
from dataset_manager import DatasetManager


st.set_page_config(
    page_title="Vehicle Number Plate Dataset Collection",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Vehicle Number Plate Dataset Collection System")
st.markdown(
    """
    Use this interface to collect number plate images for training ANPR and object detection models.
    The application captures full frames and cropped plates, saves YOLO annotations, and tracks every capture in `records.csv`.
    """
)


@st.cache_resource
def get_dataset_manager():
    return DatasetManager()


def render_dataset_summary(manager: DatasetManager):
    summary = manager.get_dataset_summary()
    st.sidebar.header("Dataset Summary")
    st.sidebar.metric("Images", summary["total_images"])
    st.sidebar.metric("Plates", summary["total_plates"])
    st.sidebar.metric("Labels", summary["total_labels"])
    st.sidebar.write("---")
    st.sidebar.write(f"Images: `{summary['images_dir']}`")
    st.sidebar.write(f"Plates: `{summary['plates_dir']}`")
    st.sidebar.write(f"Labels: `{summary['labels_dir']}`")
    st.sidebar.write(f"Records: `{summary['records_file']}`")


def load_recent_records(records_path: str, rows: int = 10):
    if Path(records_path).exists():
        try:
            data = pd.read_csv(records_path)
            return data.tail(rows)
        except Exception as e:
            st.error(f"Failed to load records.csv: {e}")
    return None


def main():
    dataset_manager = get_dataset_manager()
    render_dataset_summary(dataset_manager)

    st.markdown("## Register a Vehicle for Dataset Capture")

    with st.form(key="vehicle_form"):
        vehicle_number = st.text_input("Vehicle Registration Number", help="Example: UP32AB1234")
        vehicle_type = st.selectbox(
            "Vehicle Type",
            ["Car", "Bike", "Truck", "Bus", "Auto", "Other"],
        )
        submit_button = st.form_submit_button("Start Capture Session")

    if submit_button:
        if not vehicle_number.strip():
            st.error("Please enter a valid vehicle registration number.")
        else:
            st.session_state.vehicle_number = vehicle_number
            st.session_state.vehicle_type = vehicle_type
            st.session_state.total_captures = 1
            st.session_state.current_capture = 0
            st.session_state.plate_capture = PlateCapture()

    if hasattr(st.session_state, "plate_capture"):
        st.markdown(f"### Capturing for Vehicle: {st.session_state.vehicle_number}")

        progress = st.progress(0)
        status_text = st.empty()
        detection_results = st.container()

        st.markdown("#### Camera Input (Click to capture from your device's camera)")
        st.info(
            "📷 **Camera Input:** Click the button below to open your device camera. "
            "If your browser asks for permission, allow it so you can capture a photo."
        )

        captured_image = st.camera_input(
            "Take a photo",
            label_visibility="collapsed",
            key="camera_input",
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Process & Save Capture", key="process_button"):
                if captured_image is not None:
                    with st.spinner("Processing image and detecting plates..."):
                        try:
                            result = st.session_state.plate_capture.process_captured_image(
                                captured_image.getvalue(),
                                st.session_state.vehicle_number,
                                st.session_state.vehicle_type,
                            )

                            if result["success"]:
                                st.session_state.current_capture = result["capture_count"]

                                progress.progress(1.0)
                                status_text.markdown(
                                    f"**Captured:** {st.session_state.current_capture} / 1"
                                )

                                if result["detections"]:
                                    with detection_results:
                                        st.success(
                                            f"✓ Plate detected! ({len(result['detections'])} detection(s))"
                                        )
                                        annotated = cv2.cvtColor(
                                            result["annotated_frame"], cv2.COLOR_BGR2RGB
                                        )
                                        st.image(
                                            annotated,
                                            caption="Detection Result with Bounding Box",
                                            width="stretch",
                                        )
                                else:
                                    with detection_results:
                                        st.warning("No plates detected in this image. Please try again.")

                                if st.session_state.current_capture >= 1:
                                    st.success(
                                        f"✓ Dataset collection completed! {st.session_state.current_capture} image captured."
                                    )
                                    st.session_state.plate_capture = None

                            else:
                                st.error(f"Error processing image: {result.get('error', 'Unknown error')}")

                        except FileNotFoundError as error:
                            st.error(str(error))
                        except Exception as error:
                            st.error(f"Unexpected error: {error}")
                else:
                    st.info("Please capture an image first using the camera input above.")

        with col2:
            if st.button("End Session", key="end_button"):
                st.session_state.plate_capture = None
                st.rerun()

        dataset_manager = get_dataset_manager()
        render_dataset_summary(dataset_manager)

    st.markdown("---")
    st.markdown("## Recent Capture Records")
    records_table = load_recent_records(dataset_manager.records_file, rows=15)
    if records_table is not None and not records_table.empty:
        st.dataframe(records_table)
    else:
        st.info("No records available yet. Start a capture session to generate dataset entries.")

    st.markdown("---")
    st.markdown("## Quick Start Instructions")
    st.markdown(
        """
        **How it works:**
        
        1. Place your trained YOLOv8 model in the `model/` directory, for example `yolov8_plate.pt` or `yolov8n.pt`.
        2. Enter your vehicle details and click "Start Capture Session".
        3. Use the camera input to take photos from your device's camera (phone, laptop, tablet, etc.).
        4. After the capture, click "Process & Save Capture" to detect the plate with YOLOv8.
        5. The system will show detection results and save the image to `vehicle_dataset/`.
        6. This session captures a single plate image per vehicle.
        7. Use `records.csv` for metadata tracking and training dataset splits.
        
        **Note:** This app uses your device's camera (not the server's), so you can capture from any device with internet access.
        """
    )


if __name__ == "__main__":
    main()
