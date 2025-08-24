-----

## 🚀 Overview

The **AI Fitness Coach** is a web app that acts as your personal trainer. It uses your BMI and fitness goals to create a personalized, 7-day workout plan. When it's time to work out, you can use the built-in pose detection feature, which uses your webcam to give you real-time feedback on your form for certain exercises like push-ups and squats.

-----

## 💻 Tech Stack

This application is built with a simple, monolithic architecture using Python.

### Core Technologies

  * **Streamlit**: The whole app is a single-page Streamlit application. It handles the user interface, session management, and displaying all the content.
  * **MediaPipe**: A powerful computer vision library from Google. It's used for the real-time **pose detection**, identifying key body parts and their positions.
  * **scikit-learn**: A machine learning library that powers the **exercise recommendation engine**. It uses a K-Nearest Neighbors (KNN) model to match exercises to your specific profile.
  * **OpenCV (cv2)**: Used for handling and processing the live video feed from your webcam.

### Other Dependencies

  * `numpy`: A foundational library for numerical operations, used for things like calculating angles between body joints.
  * `pandas`: Helps with data handling and processing, especially for the exercise database.
  * `streamlit-webrtc`: A Streamlit component that allows the app to get a live video stream from your webcam, which is essential for pose detection.
  * `playsound`: (Note: This is mentioned as a placeholder in the code but would be used to provide audio feedback on your form.)

-----

## 🧠 The Recommendation Engine: How the ML Model Works

The heart of the workout recommendation system is the **K-Nearest Neighbors (KNN) Classifier** from the `scikit-learn` library.

### What is KNN?

K-Nearest Neighbors is a very simple but powerful machine learning algorithm. It works on the principle of "similarity." For our app, it decides which exercises you should do based on the exercises that are "most similar" to your user profile.

### How It Works in This App

1.  **Data Preparation**: The app takes all the exercises in its database and turns their features into numerical data points. Your user profile (BMI, goals, difficulty) is also converted into a single numerical data point.
      * **Features for each exercise**: The algorithm uses a combination of numerical values to represent each exercise. This includes the middle value of the BMI range for the exercise, an encoded value for difficulty (`1` for beginner, `2` for intermediate, `3` for advanced), and a series of numbers (a "one-hot encoding") to represent the exercise's goals (e.g., strength, cardio, etc.).
2.  **Finding Neighbors**: When you click "Get Recommendations," the KNN algorithm looks at your profile's data point and calculates the "distance" between it and every single exercise data point in the database. The "distance" here is not a physical distance but a mathematical one, a measure of how similar the data points are.
3.  **The "K" Factor**: The `K` in KNN stands for the number of "neighbors" or exercises to consider. For example, if we set `K=5`, the algorithm finds the 5 exercises that are closest (most similar) to your user profile.
4.  **Making a "Vote"**: The algorithm then looks at these `K` nearest exercises. In a typical KNN classifier, it would "vote" on which category you belong to. In our case, it uses this principle to select the most relevant exercises for your workout plan, effectively classifying them as "suitable" for you.

The model is pre-trained with the hardcoded exercise database. It's a "lazy" learner, which means it doesn't need to learn a complex pattern beforehand; it simply stores the data and uses it to make predictions on the fly, which is perfect for this application.

-----

## ⚙️ Getting Started

### Prerequisites

You'll need to have **Python 3.7** or newer installed on your computer.

### Installation

1.  **Clone the Repository**: If this were a real repository, you would clone it from its source.

2.  **Install the Libraries**: All the necessary libraries can be installed using `pip`. Open your terminal or command prompt and run this command:

    ```sh
    pip install -r requirements.txt
    ```

    (Note: A `requirements.txt` file would be needed, containing the libraries listed above.)

### Running the Application

1.  Make sure you've installed all the required libraries.

2.  Navigate to the directory where the `main.py` file is located.

3.  Run the application using Streamlit with the following command:

    ```sh
    streamlit run main.py
    ```

4.  A new tab should automatically open in your web browser with the app. If not, copy the "Local URL" provided in your terminal and paste it into your browser.