# Computer Vision & OpenCV Projects

A collection of Python computer vision scripts demonstrating object area measurement, Haar cascade vehicle detection in traffic video, and real-time webcam face counting using OpenCV, NumPy, and dlib.

*(Note: Although hosted under the `Natural-Language-Processing` repository, this directory contains Computer Vision implementations.)*

---

## 📁 Repository Contents

| File | Description | Key Libraries & Techniques |
| :--- | :--- | :--- |
| `calculate the size of objects (OpenCV).py` | Detects shapes/objects in an image, draws bounding boxes, and overlays their calculated pixel area. | `cv2`, `numpy`, Otsu's Thresholding, Contour Detection (`cv2.findContours`) |
| `Car_Detection.py` | Detects moving vehicles in a traffic video feed using a pre-trained Haar cascade classifier and draws bounding boxes around detected cars. | `cv2`, `time`, Haar Cascade (`cv2.CascadeClassifier`) |
| `Face_Count_Detector(OpenCV).py` | Captures live webcam video, detects human faces in real time, and labels each detected face with an incremental count (`FACE NO : 1`, `2`, ...). | `cv2`, `numpy`, `dlib` (`get_frontal_face_detector`) |
| `Cars.mp4` | Sample ~24-second overhead multi-lane highway traffic footage used as input for vehicle detection. | — |

---

## ⚙️ Prerequisites & Installation

1. **Python Version:** Python 3.8+ recommended.
2. **Install Dependencies:**
   *(Note: `cv2.CascadeClassifier` requires OpenCV 4.x; install `opencv-python<5` to ensure compatibility with `Car_Detection.py`.)*

   ```bash
   pip install "opencv-python<5" numpy dlib
   ```

   > **Windows Tip for `dlib`:** If `pip install dlib` fails due to missing C++ build tools, install CMake first (`pip install cmake`) or use a precompiled wheel matching your Python version.

---

## 🚀 Usage

Before running the scripts, update any hardcoded local file paths inside the code to match your project directory (or place the required assets in the same folder and use relative paths).

### 1. Object Size (Area) Calculator
Reads an input image (`OpenCV_Shapes.jpeg`), applies grayscale conversion and inverse Otsu thresholding, finds external contours, and displays the pixel area above each object's bounding box.

```bash
python "calculate the size of objects (OpenCV).py"
```
* **Controls:** Press any key while the image window is focused to close it.

---

### 2. Car Detection in Video
Loads `cars.xml` (Haar cascade classifier) and processes `Cars.mp4` frame by frame, drawing red bounding boxes around detected vehicles.

```bash
python Car_Detection.py
```
* **Required Assets:** `cars.xml` (Haar cascade XML file) and `Cars.mp4`.
* **Behavior & Controls:** Logs `"Car detected!"` upon the first detection, automatically stops 5 seconds after initial detection, or exits immediately when you press `Esc`.

---

### 3. Real-Time Face Count Detector
Opens the default system webcam (`cv2.VideoCapture(0)`), mirrors the feed horizontally, and uses `dlib`'s HOG-based frontal face detector to draw green bounding boxes and number each visible face.

```bash
python "Face_Count_Detector(OpenCV).py"
```
* **Controls:** Press `q` to quit and release the webcam.

---

## 📌 Notes for Portability
Currently, `calculate the size of objects (OpenCV).py` and `Car_Detection.py` reference absolute local paths (e.g., `C:\Users\sunny\OneDrive\Desktop\DriveReady ML\...`). Replace these with relative paths (such as `"OpenCV_Shapes.jpeg"`, `"cars.xml"`, and `"Cars.mp4"`) so anyone cloning the repository can run the scripts out of the box.
````[cite: 1, 2, 3]
