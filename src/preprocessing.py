import os
import re
import zipfile
import shutil
import logging
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import config

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(config.OUTPUTS_DIR, "preprocessing.log"), mode="w"),
        logging.StreamHandler()
    ]
)

class VideoPreprocessor:
    def __init__(self, zip_path: str = "C:/Users/nivet/Downloads/archive (2).zip"):
        self.zip_path = zip_path
        self.raw_dir = config.RAW_DATA_DIR
        self.processed_dir = config.PROCESSED_DATA_DIR
        self.classes = config.CLASSES
        self.seq_len = config.SEQUENCE_LENGTH
        self.frame_size = config.FRAME_SIZE

    def extract_dataset(self) -> None:
        """Extracts only the specified 5 classes from the UCF50 zip file."""
        if not os.path.exists(self.zip_path):
            raise FileNotFoundError(f"Source dataset zip file not found at: {self.zip_path}")
        
        # Check if already extracted
        extracted_classes = [c for c in self.classes if os.path.exists(os.path.join(self.raw_dir, c))]
        if len(extracted_classes) == len(self.classes):
            logging.info("Dataset raw videos already extracted. Skipping extraction.")
            return

        logging.info(f"Extracting selected classes {self.classes} from {self.zip_path}...")
        with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
            members = zip_ref.namelist()
            selected_members = []
            
            for m in members:
                parts = m.split('/')
                if len(parts) >= 3 and parts[0] == "UCF50" and parts[1] in self.classes:
                    selected_members.append((m, parts[1], parts[2]))

            logging.info(f"Found {len(selected_members)} matching video files to extract.")
            for zip_member, class_name, file_name in tqdm(selected_members, desc="Extracting raw videos"):
                dest_path = os.path.join(self.raw_dir, class_name, file_name)
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                with zip_ref.open(zip_member) as src, open(dest_path, "wb") as dest:
                    shutil.copyfileobj(src, dest)
        logging.info("Extraction complete.")

    def get_group_split(self, filename: str) -> str:
        """Determines if a UCF50 filename belongs to train, validation, or test.
        
        UCF50 filenames contain group identifiers like '_g01_', '_g02_', etc.
        We perform a group-aware split (no actor/environment leakage):
        - g01 to g17: Train
        - g18 to g21: Validation
        - g22 to g25: Test
        """
        match = re.search(r'_g(\d{2})_', filename)
        if not match:
            # Fallback deterministic split based on hash
            import hashlib
            h = int(hashlib.md5(filename.encode()).hexdigest(), 16)
            val = h % 100
            if val < 70:
                return "train"
            elif val < 85:
                return "validation"
            else:
                return "test"
        
        group_num = int(match.group(1))
        if group_num <= 17:
            return "train"
        elif group_num <= 21:
            return "validation"
        else:
            return "test"

    def process_single_video(self, video_path: str, output_dir: str) -> bool:
        """Extracts frames from a video, resizes them, and saves them to disk."""
        try:
            os.makedirs(output_dir, exist_ok=True)
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames <= 0:
                logging.warning(f"Corrupted video skipped (0 frames): {video_path}")
                return False
            
            # Select sequence indices (equidistantly distributed)
            indices = np.linspace(0, total_frames - 1, self.seq_len, dtype=int)
            indices_set = set(indices)
            
            frames_extracted = {}
            frame_idx = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx in indices_set:
                    # Resize frame
                    resized = cv2.resize(frame, self.frame_size)
                    # Convert BGR to RGB (PyTorch/Streamlit format)
                    rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    frames_extracted[frame_idx] = rgb_frame
                    
                frame_idx += 1
                
            cap.release()
            
            # Write frames in chronological order
            sorted_indices = sorted(list(frames_extracted.keys()))
            if len(sorted_indices) == 0:
                logging.warning(f"Could not read any frames from: {video_path}")
                return False
            
            # If we missed frames due to early termination, pad with the last frame
            frame_list = [frames_extracted[idx] for idx in sorted_indices]
            while len(frame_list) < self.seq_len:
                frame_list.append(frame_list[-1])
                
            for i, frame in enumerate(frame_list):
                frame_path = os.path.join(output_dir, f"frame_{i:04d}.jpg")
                # cv2 expects BGR for imwrite, so convert back
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(frame_path, bgr_frame)
                
            return True
            
        except Exception as e:
            logging.error(f"Error processing video {video_path}: {str(e)}")
            return False

    def run(self) -> None:
        """Main execution flow for extraction, splitting, and processing."""
        self.extract_dataset()
        
        # Find all raw video files
        video_tasks = []
        for class_name in self.classes:
            class_dir = os.path.join(self.raw_dir, class_name)
            if not os.path.exists(class_dir):
                logging.warning(f"Class folder not found: {class_dir}")
                continue
                
            files = [f for f in os.listdir(class_dir) if f.endswith('.avi')]
            for f in files:
                video_path = os.path.join(class_dir, f)
                split = self.get_group_split(f)
                video_basename = os.path.splitext(f)[0]
                
                # Output dir format: dataset/processed/{split}/{class_name}/{video_basename}/
                output_dir = os.path.join(self.processed_dir, split, class_name, video_basename)
                video_tasks.append((video_path, output_dir))
                
        logging.info(f"Total videos identified for preprocessing: {len(video_tasks)}")
        
        # Parallel preprocessing using ThreadPoolExecutor
        success_count = 0
        failed_count = 0
        
        # Max workers optimized for I/O and standard CPU
        max_workers = min(32, os.cpu_count() * 4 if os.cpu_count() else 4)
        logging.info(f"Starting frame extraction with {max_workers} threads...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.process_single_video, v_path, out_dir): v_path 
                for v_path, out_dir in video_tasks
            }
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing frames"):
                v_path = futures[future]
                try:
                    success = future.result()
                    if success:
                        success_count += 1
                    else:
                        failed_count += 1
                except Exception as exc:
                    logging.error(f"Video {v_path} generated an exception: {exc}")
                    failed_count += 1
                    
        logging.info("Preprocessing complete.")
        logging.info(f"Successfully processed: {success_count} videos.")
        logging.info(f"Failed/Skipped: {failed_count} videos.")

if __name__ == "__main__":
    preprocessor = VideoPreprocessor()
    preprocessor.run()
