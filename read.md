# Overview

This is an AI-powered fitness coaching application built with Streamlit that combines workout recommendations with real-time pose detection. The system provides personalized exercise suggestions based on user BMI, fitness goals, and difficulty preferences, while using MediaPipe for computer vision-based form analysis during workouts. The application features a comprehensive exercise database with 25+ exercises, machine learning-based recommendations, and real-time pose tracking for 5 key exercises including push-ups and squats.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Single-page Streamlit application** with wide layout configuration
- **Responsive UI components** including sidebar navigation, metric displays, and video streaming interfaces
- **Real-time video streaming** using streamlit-webrtc for pose detection during workouts
- **Session state management** for user data persistence and daily workout generation

## Backend Architecture
- **Monolithic Python application** contained within main.py for simplicity and ease of deployment
- **Exercise recommendation engine** using scikit-learn's KNeighborsClassifier for ML-based workout suggestions
- **Computer vision pipeline** leveraging MediaPipe for real-time pose estimation and form analysis
- **Daily workout generation** system that creates unique 7-day workout plans stored in session state

## Data Management
- **In-memory data storage** using Python dictionaries and lists for exercise database
- **No external database dependency** - all data structures are hardcoded within the application
- **Session-based user profiles** stored in Streamlit's session state for workout tracking and preferences

## Pose Detection System
- **MediaPipe integration** for real-time human pose estimation
- **Exercise-specific pose logic** with dedicated detection functions for 5 core exercises (push-ups, squats, etc.)
- **Form validation algorithms** that analyze joint angles and body positioning to provide feedback
- **Audio feedback system** with placeholder sound files for correct/incorrect form notifications

## Recommendation Algorithm
- **Machine learning approach** using KNeighborsClassifier for intelligent exercise filtering
- **Multi-factor recommendation** based on BMI range, fitness goals, and difficulty level
- **Dynamic daily variations** ensuring users receive different workout recommendations throughout the week
- **Comprehensive exercise database** with 25+ exercises covering various muscle groups and fitness objectives

# External Dependencies

## Core Frameworks
- **Streamlit** - Web application framework and UI components
- **streamlit-webrtc** - Real-time video streaming and WebRTC integration

## Machine Learning & Data Processing
- **scikit-learn** - KNeighborsClassifier for recommendation engine and StandardScaler for data preprocessing
- **pandas** - Data manipulation and analysis for user metrics
- **numpy** - Numerical computing for pose calculations and mathematical operations

## Computer Vision
- **OpenCV (cv2)** - Image processing and computer vision operations
- **MediaPipe** - Google's pose estimation and landmark detection framework

## Media & Audio
- **playsound** - Audio feedback system for form correction notifications
- **base64** - Image encoding for placeholder exercise images

## Deployment Configuration
- **Streamlit configuration** - Dark theme settings via .streamlit/config.toml
- **Audio assets** - Placeholder MP3 files for correct/incorrect form feedback stored in assets/ directory