# Real-Time Face Detection & Counting

A lightweight Python computer vision script that captures live video from a webcam, detects human faces in real time, draws bounding boxes around them, and labels each detected face with a sequential count.

## Features

- **Real-Time Detection:** Uses `dlib`'s frontal face detector (HOG + Linear SVM) for accurate face localization.
- **Live Face Counter:** Automatically counts and labels each detected face (`FACE NO : 1`, `FACE NO : 2`, etc.) directly on the video feed.
- **Mirrored Display:** Flips the webcam feed horizontally for a natural mirror-like view.
- **Coordinate Logging:** Prints bounding box coordinates and face count to the terminal in real time.

## Prerequisites

Make sure you have Python 3.7+ installed along with the following dependencies:

- `opencv-python`
- `numpy`
- `dlib`

> **Note for Windows Users:** Installing `dlib` via `pip` requires **CMake** and a C++ compiler (such as Visual Studio Build Tools).

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
   cd your-repo-name
