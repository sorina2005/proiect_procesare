# Automatic License Plate Recognition (ALPR) System

## Project Overview
This project implements an advanced **Automatic License Plate Recognition (ALPR)** system designed for real-time traffic monitoring and vehicle identification. The application processes live video feeds to automatically detect license plates, perform **Optical Character Recognition (OCR)**, and log vehicle data while ensuring zero data redundancy.



## Key Objectives
* **Automated Detection**: Precise identification of license plates within complex and dynamic visual environments.
* **Single Capture Logic**: A specialized mechanism ensuring only one representative image is saved per vehicle to optimize storage and prevent data duplication.
* **Data Correlation**: Mapping high-resolution visual captures to textual information extracted via OCR for searchable logs.
* **Real-time Efficiency**: Balanced optimization between processing latency and detection accuracy on standard hardware architectures.

## Technical Pipeline
The system utilizes a modular Python architecture incorporating established computer vision algorithms and image processing techniques:

### 1. Segmentation and Candidate Identification
The initial stage focuses on isolating geometric shapes that potentially represent license plates:
* **Preprocessing**: Images are converted to grayscale followed by a **Bilateral Filter** to remove noise while preserving critical edge details.
* **Edge Detection**: Implementation of the **Canny** algorithm to identify the structural boundaries of objects.
* **Geometric Filtering**: Contours are analyzed based on area constraints and a specific aspect ratio (between 2.1 and 6.0) to eliminate false positives.



### 2. Perspective Correction (Deskewing)
To handle license plates captured from various angles, the system employs a **Perspective Transform (Homography)**. This mathematical approach maps the four corners of the distorted plate to a standard 2D frontal plane, significantly enhancing the reliability of the OCR engine.

### 3. Syntactic Validation and OCR Implementation
* **Adaptive Binarization**: Separating characters from the background to ensure morphological integrity during the reading process.
* **Text Refinement**: A custom heuristic logic resolves common character ambiguities (e.g., distinguishing '0' from 'O' or '5' from 'S') based on their position within the plate string.
* **Standardization**: Results are validated against official European and Romanian license plate formats using **Regular Expressions (Regex)**.



### 4. Redundancy and Stability Control
To achieve the "single capture" requirement, a stability-based monitoring system is implemented:
* **Cooldown Mechanism**: Prevents the system from logging the same vehicle multiple times within a 10-second window.
* **Hit Validation**: A plate is only committed to the database after its text is confirmed across multiple consecutive frames.

## Performance Benchmarks
Evaluated on an **Intel Iris Xe** hardware configuration:
* **Processing Latency**: Approximately 45ms per frame for detection and 180ms when the OCR engine is active.
* **Accuracy Improvement**: The specialized preprocessing pipeline (deskewing and binarization) provided a **25% increase** in correct recognition rates compared to raw OCR deployments.

## Technical Stack
* **Language**: Python 3.x
* **Core Libraries**: 
    * `OpenCV`: Image processing, Canny detection, and Homography.
    * `EasyOCR`: Optical character recognition engine.
    * `NumPy`: High-performance matrix operations.
    * `Regex`: Pattern matching and syntactic validation.

## Author
* **Ciobanu Sorina**
