# Hand Gesture Recognition

A Computer Vision and Machine Learning web application that detects hand landmarks using **MediaPipe Hands** and classifies static hand gestures (`thumbs_up`, `open_palm`, `close_palm`, `peace`).

## Live Demo
- Deployed App: [Add your Streamlit Cloud URL here after deployment]

## Dataset
- **Hand Gesture Landmark Coordinates Dataset** (`hand-gestures.csv`)
- Source: [Zenodo Dataset](https://zenodo.org/records/18108472)

## Project Pipeline
- Exploratory Data Analysis and 21-point hand landmark visualization
- Wrist-relative translation and scale normalization
- Model comparison (`Logistic Regression` baseline vs `Random Forest`, `SVM`, and `MLP`)
- Hyperparameter tuning with `GridSearchCV` and evaluation using **Accuracy**, **Macro F1-Score**, and **Confusion Matrix**
- Interactive Streamlit app with image upload and live camera capture

## Run Locally
1. Clone the repository:
   git clone <your-repo-url>
   cd hand_gesture_project
2. Install dependencies:
   pip install -r requirements.txt
3. Run the Streamlit app:
   streamlit run app.py

## Contributions
- **Solo Developer (Abdallah Omar):** Data exploration, landmark normalization, model training & tuning, MediaPipe integration, Streamlit interface, and deployment.