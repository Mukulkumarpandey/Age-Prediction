# 🎯 Age Prediction using OpenCV & Deep Learning

This project is a Computer Vision application that detects faces and predicts the **age group** of a person using pre-trained deep learning models.

---

## 🧠 What is Age Prediction?

Age Prediction is a technique in AI where a model analyzes a human face and estimates the **age range** of the person.

Instead of exact age, it predicts ranges like:
- (0–2)
- (4–6)
- (8–12)
- (15–20)
- (25–32)
- (38–43)
- (48–53)
- (60–100)

### 📌 Applications:
- Security & Surveillance  
- Smart Advertising  
- Social Media Filters  
- Audience Analytics  

---

## 🚀 Features

- Face Detection using OpenCV DNN  
- Age Prediction using Caffe Model  
- Image Upload + Webcam Support  
- Streamlit UI  
- Fast and lightweight  

---

## 🛠️ Tech Stack

- Python  
- OpenCV (cv2)  
- NumPy  
- Streamlit  
- Deep Learning (Caffe)  

---

## 📂 Project Structure
    Age-Prediction/
        │── frontend.py
        │── age_net.caffemodel
        │── age_deploy.prototxt
        │── opencv_face_detector.pbtxt
        │── opencv_face_detector_uint8.pb
        │── reqirements.txt


---

## ⚙️ Installation

### 1. Clone repo

    git clone https://github.com/Mukulkumarpandey/age-prediction.git
    cd age-prediction


### 2. Create virtual environment

    python -m venv venv
    venv\Scripts\activate


### 3. Install dependencies

    pip install -r requirements.txt


---

## ▶️ How to Run

    streamlit run frontend.py

    Open browser:

        http://localhost:8501



---

## 🔄 Workflow (Step-by-Step)

1. User uploads image or uses webcam  
2. Image is processed using OpenCV  
3. Face is detected using DNN model  
4. Face region is extracted  
5. Model predicts age group  
6. Result is displayed with bounding box  

---

## 📸 Output

The system detects the face and shows:

- Bounding box around face  
- Predicted age range above the face  

Example:
    Age: 25-32



---

## 📦 Requirements
    
    opencv-python
    numpy
    matplotlib
    streamlit



---

## 🔮 Future Improvements

- Gender Detection  
- Emotion Detection  
- Cloud Deployment  
- Better UI  

---

## 🤝 Contributing

Feel free to contribute to this project.

---

## 📜 License

For educational purposes only.


## Output Preview

![Output](output.png)

    Your Output Image:

    Here is the generated preview 👇

    Age Prediction Output