import streamlit as st
import pandas as pd
import numpy as np
import cv2
import mediapipe as mp
import math
import time
import os
from datetime import datetime, timedelta
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import threading
import queue
import base64
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av

# Configure Streamlit page
st.set_page_config(
    page_title="AI Fitness Coach",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Comprehensive exercise database with muscle groups
EXERCISES_DATABASE = [
    {
        "name": "Push-ups",
        "description": "A fundamental upper body exercise that strengthens chest, shoulders, and triceps. Keep your body in a straight line from head to heels.",
        "bmi_min": 15.0,
        "bmi_max": 35.0,
        "goals": ["strength", "muscle_building"],
        "difficulty": "beginner",
        "muscle_group": "chest",
        "sets": "3-4",
        "reps": "8-15",
        "pose_logic_key": "pushups",
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%232E8B57'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EPush-ups%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Squats",
        "description": "Lower body powerhouse exercise targeting quadriceps, hamstrings, and glutes. Descend until hips are below knees.",
        "bmi_min": 16.0,
        "bmi_max": 40.0,
        "goals": ["strength", "muscle_building", "weight_loss"],
        "difficulty": "beginner",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "10-20",
        "pose_logic_key": "squats",
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%234169E1'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3ESquats%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Plank",
        "description": "Core strengthening exercise that engages multiple muscle groups. Maintain a straight line from shoulders to ankles.",
        "bmi_min": 15.0,
        "bmi_max": 45.0,
        "goals": ["core_strength", "stability"],
        "difficulty": "beginner",
        "muscle_group": "core",
        "sets": "3-4",
        "reps": "30-60 sec",
        "pose_logic_key": "plank",
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23FF6347'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EPlank%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Jumping Jacks",
        "description": "Full-body cardiovascular exercise that improves coordination and burns calories. Jump while spreading legs and raising arms overhead.",
        "bmi_min": 16.0,
        "bmi_max": 35.0,
        "goals": ["cardio", "weight_loss"],
        "difficulty": "beginner",
        "muscle_group": "cardio",
        "sets": "3-4",
        "reps": "20-30",
        "pose_logic_key": "jumping_jacks",
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23FF69B4'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3EJumping Jacks%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Warrior I Pose",
        "description": "Yoga pose that improves balance, flexibility, and strength. Step one foot back and raise arms overhead while maintaining balance.",
        "bmi_min": 15.0,
        "bmi_max": 40.0,
        "goals": ["flexibility", "balance", "mindfulness"],
        "difficulty": "intermediate",
        "muscle_group": "flexibility",
        "sets": "3-4",
        "reps": "30-45 sec",
        "pose_logic_key": "warrior_pose",
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%239370DB'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EWarrior I%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Burpees",
        "description": "High-intensity full-body exercise combining squat, plank, push-up, and jump. Excellent for cardiovascular fitness.",
        "bmi_min": 18.0,
        "bmi_max": 32.0,
        "goals": ["cardio", "weight_loss", "strength"],
        "difficulty": "advanced",
        "muscle_group": "full_body",
        "sets": "3-4",
        "reps": "5-15",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23DC143C'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EBurpees%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Mountain Climbers",
        "description": "Dynamic core and cardio exercise. Start in plank position and alternate bringing knees to chest rapidly.",
        "bmi_min": 17.0,
        "bmi_max": 35.0,
        "goals": ["cardio", "core_strength", "weight_loss"],
        "difficulty": "intermediate",
        "muscle_group": "core",
        "sets": "3-4",
        "reps": "20-30",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23228B22'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3EMountain%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3EClimbers%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Lunges",
        "description": "Single-leg strength exercise targeting quadriceps, hamstrings, and glutes. Step forward and lower hips until both knees are 90 degrees.",
        "bmi_min": 16.0,
        "bmi_max": 38.0,
        "goals": ["strength", "balance", "muscle_building"],
        "difficulty": "beginner",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "10-15 each leg",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23FF8C00'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3ELunges%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Deadlifts",
        "description": "Compound exercise targeting posterior chain muscles. Lift weight from ground to hip level with straight back.",
        "bmi_min": 18.0,
        "bmi_max": 35.0,
        "goals": ["strength", "muscle_building"],
        "difficulty": "intermediate",
        "muscle_group": "back",
        "sets": "3-4",
        "reps": "6-10",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%238B4513'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EDeadlifts%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Pull-ups",
        "description": "Upper body pulling exercise targeting back, biceps, and shoulders. Hang from bar and pull body up until chin clears bar.",
        "bmi_min": 16.0,
        "bmi_max": 30.0,
        "goals": ["strength", "muscle_building"],
        "difficulty": "advanced",
        "muscle_group": "back",
        "sets": "3-4",
        "reps": "5-12",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%234B0082'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EPull-ups%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Bicycle Crunches",
        "description": "Core exercise targeting obliques and rectus abdominis. Alternate bringing opposite elbow to knee in cycling motion.",
        "bmi_min": 15.0,
        "bmi_max": 40.0,
        "goals": ["core_strength", "weight_loss"],
        "difficulty": "beginner",
        "muscle_group": "core",
        "sets": "3-4",
        "reps": "15-25 each side",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%2320B2AA'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3EBicycle%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3ECrunches%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Russian Twists",
        "description": "Rotational core exercise. Sit with knees bent, lean back slightly, and rotate torso from side to side.",
        "bmi_min": 16.0,
        "bmi_max": 42.0,
        "goals": ["core_strength", "flexibility"],
        "difficulty": "intermediate",
        "muscle_group": "core",
        "sets": "3-4",
        "reps": "20-30",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23FF1493'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3ERussian%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3ETwists%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "High Knees",
        "description": "Cardio exercise involving running in place while bringing knees up to hip level. Great for warming up.",
        "bmi_min": 16.0,
        "bmi_max": 38.0,
        "goals": ["cardio", "warm_up"],
        "difficulty": "beginner",
        "muscle_group": "cardio",
        "sets": "3-4",
        "reps": "30 sec",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%2332CD32'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EHigh%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EKnees%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Wall Sits",
        "description": "Isometric leg exercise. Lean back against wall with knees at 90 degrees and hold position.",
        "bmi_min": 17.0,
        "bmi_max": 45.0,
        "goals": ["strength", "endurance"],
        "difficulty": "beginner",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "30-60 sec",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%236A5ACD'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EWall%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3ESits%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Tricep Dips",
        "description": "Upper body exercise targeting triceps. Use chair or bench, lower body by bending arms, then push back up.",
        "bmi_min": 15.0,
        "bmi_max": 35.0,
        "goals": ["strength", "muscle_building"],
        "difficulty": "intermediate",
        "muscle_group": "arms",
        "sets": "3-4",
        "reps": "8-15",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23FF4500'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3ETricep%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EDips%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Calf Raises",
        "description": "Lower leg exercise targeting calf muscles. Rise up on toes, hold briefly, then lower slowly.",
        "bmi_min": 15.0,
        "bmi_max": 50.0,
        "goals": ["strength", "balance"],
        "difficulty": "beginner",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "15-25",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23708090'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3ECalf%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3ERaises%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Side Planks",
        "description": "Core stability exercise targeting obliques. Lie on side and lift body into straight line from head to feet.",
        "bmi_min": 16.0,
        "bmi_max": 40.0,
        "goals": ["core_strength", "stability"],
        "difficulty": "intermediate",
        "muscle_group": "core",
        "sets": "3-4",
        "reps": "20-45 sec each side",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23B22222'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3ESide%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EPlanks%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Step-ups",
        "description": "Lower body exercise using platform or step. Step up with one foot, bring other up, then step down.",
        "bmi_min": 16.0,
        "bmi_max": 40.0,
        "goals": ["strength", "cardio", "balance"],
        "difficulty": "beginner",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "12-20 each leg",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23DAA520'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3EStep-ups%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Pike Push-ups",
        "description": "Shoulder-focused variation of push-ups. Start in downward dog position and lower head toward ground.",
        "bmi_min": 17.0,
        "bmi_max": 32.0,
        "goals": ["strength", "muscle_building"],
        "difficulty": "advanced",
        "muscle_group": "shoulders",
        "sets": "3-4",
        "reps": "6-12",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%238FBC8F'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='14' fill='white' text-anchor='middle' dy='0.3em'%3EPike%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='14' fill='white' text-anchor='middle' dy='0.3em'%3EPush-ups%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Glute Bridges",
        "description": "Lower body exercise targeting glutes and hamstrings. Lie on back and lift hips by squeezing glutes.",
        "bmi_min": 15.0,
        "bmi_max": 45.0,
        "goals": ["strength", "muscle_building"],
        "difficulty": "beginner",
        "muscle_group": "glutes",
        "sets": "3-4",
        "reps": "12-20",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23DDA0DD'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3EGlute%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3EBridges%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Bear Crawls",
        "description": "Full-body movement exercise. Crawl forward on hands and feet while keeping knees slightly off ground.",
        "bmi_min": 17.0,
        "bmi_max": 35.0,
        "goals": ["strength", "cardio", "coordination"],
        "difficulty": "intermediate",
        "muscle_group": "full_body",
        "sets": "3-4",
        "reps": "20-30 steps",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23F0E68C'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='black' text-anchor='middle' dy='0.3em'%3EBear%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='black' text-anchor='middle' dy='0.3em'%3ECrawls%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Superman",
        "description": "Back strengthening exercise. Lie face down and simultaneously lift chest, arms, and legs off ground.",
        "bmi_min": 15.0,
        "bmi_max": 45.0,
        "goals": ["strength", "posture"],
        "difficulty": "beginner",
        "muscle_group": "back",
        "sets": "3-4",
        "reps": "10-15",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23CD853F'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='white' text-anchor='middle' dy='0.3em'%3ESuperman%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Lateral Lunges",
        "description": "Side-to-side leg exercise. Step wide to one side, bend that knee while keeping other leg straight.",
        "bmi_min": 16.0,
        "bmi_max": 38.0,
        "goals": ["strength", "flexibility", "balance"],
        "difficulty": "intermediate",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "10-15 each side",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%2387CEEB'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3ELateral%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='16' fill='white' text-anchor='middle' dy='0.3em'%3ELunges%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Inchworms",
        "description": "Dynamic full-body exercise. Bend forward, walk hands out to plank, walk feet toward hands.",
        "bmi_min": 16.0,
        "bmi_max": 35.0,
        "goals": ["flexibility", "strength", "warm_up"],
        "difficulty": "intermediate",
        "muscle_group": "full_body",
        "sets": "3-4",
        "reps": "8-12",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%2398FB98'/%3E%3Ctext x='150' y='100' font-family='Arial' font-size='20' fill='black' text-anchor='middle' dy='0.3em'%3EInchworms%3C/text%3E%3C/svg%3E"
    },
    {
        "name": "Box Jumps",
        "description": "Explosive lower body exercise. Jump onto stable platform, then step or jump down safely.",
        "bmi_min": 18.0,
        "bmi_max": 32.0,
        "goals": ["power", "cardio", "strength"],
        "difficulty": "advanced",
        "muscle_group": "legs",
        "sets": "3-4",
        "reps": "6-12",
        "pose_logic_key": None,
        "image_url": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='200' viewBox='0 0 300 200'%3E%3Crect width='300' height='200' fill='%23FF6B6B'/%3E%3Ctext x='150' y='95' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EBox%3C/text%3E%3Ctext x='150' y='115' font-family='Arial' font-size='18' fill='white' text-anchor='middle' dy='0.3em'%3EJumps%3C/text%3E%3C/svg%3E"
    }
]

def calculate_bmi(height_cm, weight_kg):
    """Calculate BMI and return category"""
    if height_cm <= 0 or weight_kg <= 0:
        return 0, "Invalid input"
    
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    
    return round(bmi, 1), category

def prepare_ml_data():
    """Prepare data for ML model"""
    # Create feature matrix
    features = []
    labels = []
    
    for i, exercise in enumerate(EXERCISES_DATABASE):
        # Features: [bmi_mid, goal_encoded, difficulty_encoded]
        bmi_mid = (exercise['bmi_min'] + exercise['bmi_max']) / 2
        
        # One-hot encode goals
        goal_features = [0, 0, 0, 0, 0, 0, 0, 0]  # 8 possible goals
        goal_mapping = {
            'strength': 0, 'muscle_building': 1, 'weight_loss': 2, 
            'cardio': 3, 'core_strength': 4, 'flexibility': 5,
            'balance': 6, 'endurance': 7
        }
        
        for goal in exercise['goals']:
            if goal in goal_mapping:
                goal_features[goal_mapping[goal]] = 1
        
        # Difficulty encoding
        difficulty_map = {'beginner': 1, 'intermediate': 2, 'advanced': 3}
        difficulty_encoded = difficulty_map.get(exercise['difficulty'], 1)
        
        features.append([bmi_mid, difficulty_encoded] + goal_features)
        labels.append(i)
    
    return np.array(features), np.array(labels)

# Remove old get_recommendations function - replaced by muscle group system

def get_exercises_by_muscle_group(muscle_group, user_bmi, user_goals, user_difficulty, count=3):
    """Get exercises for a specific muscle group"""
    # Filter exercises by muscle group and user requirements
    suitable_exercises = []
    for i, exercise in enumerate(EXERCISES_DATABASE):
        if (exercise['muscle_group'] == muscle_group and 
            exercise['bmi_min'] <= user_bmi <= exercise['bmi_max']):
            # Check if any user goals match exercise goals
            if any(goal in exercise['goals'] for goal in user_goals):
                # Check difficulty level compatibility
                difficulty_levels = {'beginner': 1, 'intermediate': 2, 'advanced': 3}
                user_level = difficulty_levels[user_difficulty]
                exercise_level = difficulty_levels[exercise['difficulty']]
                
                # Allow exercises at or below user's level
                if exercise_level <= user_level:
                    suitable_exercises.append(i)
    
    # If not enough exercises in this muscle group, add similar ones
    if len(suitable_exercises) < count:
        # Add exercises from related muscle groups or general exercises
        for i, exercise in enumerate(EXERCISES_DATABASE):
            if (i not in suitable_exercises and 
                exercise['bmi_min'] <= user_bmi <= exercise['bmi_max']):
                if any(goal in exercise['goals'] for goal in user_goals):
                    difficulty_levels = {'beginner': 1, 'intermediate': 2, 'advanced': 3}
                    user_level = difficulty_levels[user_difficulty]
                    exercise_level = difficulty_levels[exercise['difficulty']]
                    if exercise_level <= user_level:
                        suitable_exercises.append(i)
    
    # Return the requested number of exercises (or less if not available)
    import random
    random.shuffle(suitable_exercises)
    return suitable_exercises[:count]

def generate_weekly_plan(user_bmi, user_goals, user_difficulty):
    """Generate a 7-day structured workout plan"""
    weekly_plan = []
    
    # Define workout splits based on goals
    if 'strength' in user_goals or 'muscle_building' in user_goals:
        # Strength/Muscle building split
        workout_splits = [
            {'name': 'Chest & Arms Day', 'muscle_groups': ['chest', 'arms'], 'focus': 'Upper Body Push'},
            {'name': 'Back & Core Day', 'muscle_groups': ['back', 'core'], 'focus': 'Upper Body Pull'},
            {'name': 'Leg Day', 'muscle_groups': ['legs', 'glutes'], 'focus': 'Lower Body Power'},
            {'name': 'Shoulders & Core', 'muscle_groups': ['shoulders', 'core'], 'focus': 'Stability & Strength'},
            {'name': 'Full Body Cardio', 'muscle_groups': ['cardio', 'full_body'], 'focus': 'Conditioning'},
            {'name': 'Flexibility Day', 'muscle_groups': ['flexibility', 'core'], 'focus': 'Recovery & Mobility'},
            {'name': 'Active Recovery', 'muscle_groups': ['cardio', 'flexibility'], 'focus': 'Light Movement'}
        ]
    elif 'weight_loss' in user_goals or 'cardio' in user_goals:
        # Cardio/Weight loss split
        workout_splits = [
            {'name': 'HIIT Cardio Day', 'muscle_groups': ['cardio', 'full_body'], 'focus': 'Fat Burning'},
            {'name': 'Lower Body Blast', 'muscle_groups': ['legs', 'glutes'], 'focus': 'Lower Body Strength'},
            {'name': 'Upper Body Circuit', 'muscle_groups': ['chest', 'back', 'arms'], 'focus': 'Upper Body Tone'},
            {'name': 'Core & Cardio', 'muscle_groups': ['core', 'cardio'], 'focus': 'Core Conditioning'},
            {'name': 'Full Body HIIT', 'muscle_groups': ['full_body', 'cardio'], 'focus': 'Total Body Burn'},
            {'name': 'Flexibility & Recovery', 'muscle_groups': ['flexibility', 'core'], 'focus': 'Mobility & Recovery'},
            {'name': 'Active Cardio', 'muscle_groups': ['cardio', 'legs'], 'focus': 'Endurance Building'}
        ]
    else:
        # Balanced fitness split
        workout_splits = [
            {'name': 'Upper Body Strength', 'muscle_groups': ['chest', 'back'], 'focus': 'Upper Body Development'},
            {'name': 'Lower Body Power', 'muscle_groups': ['legs', 'glutes'], 'focus': 'Lower Body Strength'},
            {'name': 'Core & Balance', 'muscle_groups': ['core', 'flexibility'], 'focus': 'Stability Training'},
            {'name': 'Cardio & Conditioning', 'muscle_groups': ['cardio', 'full_body'], 'focus': 'Cardiovascular Health'},
            {'name': 'Full Body Strength', 'muscle_groups': ['chest', 'legs', 'core'], 'focus': 'Total Body Workout'},
            {'name': 'Flexibility & Mobility', 'muscle_groups': ['flexibility', 'core'], 'focus': 'Recovery & Stretching'},
            {'name': 'Active Recovery', 'muscle_groups': ['cardio', 'flexibility'], 'focus': 'Light Activity'}
        ]
    
    # Generate daily workouts
    for day_plan in workout_splits:
        daily_exercises = []
        
        # Get 2-3 exercises from each muscle group in the day
        for muscle_group in day_plan['muscle_groups']:
            exercises = get_exercises_by_muscle_group(muscle_group, user_bmi, user_goals, user_difficulty, count=2)
            daily_exercises.extend(exercises)
        
        # Ensure each day has 3-4 exercises total
        if len(daily_exercises) < 3:
            # Add more general exercises
            additional = get_exercises_by_muscle_group('full_body', user_bmi, user_goals, user_difficulty, count=3-len(daily_exercises))
            daily_exercises.extend(additional)
        
        # Limit to 4 exercises per day max
        daily_exercises = daily_exercises[:4]
        
        weekly_plan.append({
            'name': day_plan['name'],
            'focus': day_plan['focus'],
            'exercises': daily_exercises
        })
    
    return weekly_plan

def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
    
    return angle

class PoseDetector:
    def __init__(self):
        self.pose = mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.rep_count = 0
        self.stage = None
        self.feedback_message = ""
        self.feedback_color = "green"
        self.last_feedback_time = 0
        
    def detect_pushups(self, landmarks):
        """Detect push-up form and count reps"""
        try:
            # Get coordinates
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                           landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
            right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
            
            # Calculate elbow angle
            angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            
            # Calculate body alignment (should be straight line)
            body_angle = calculate_angle(right_shoulder, right_hip, right_ankle)
            
            # Check form
            good_form = True
            if abs(body_angle - 180) > 20:  # Body should be straight
                good_form = False
                self.feedback_message = "Keep your body straight!"
                self.feedback_color = "red"
            
            # Rep counting logic
            if angle > 160:
                if self.stage != "up":
                    self.stage = "up"
            if angle < 90 and self.stage == "up":
                self.stage = "down"
                self.rep_count += 1
                if good_form:
                    self.feedback_message = f"Great push-up! Reps: {self.rep_count}"
                    self.feedback_color = "green"
                    self.play_audio_feedback(True)
                else:
                    self.play_audio_feedback(False)
            
            return good_form
            
        except Exception as e:
            return False
    
    def detect_squats(self, landmarks):
        """Detect squat form and count reps"""
        try:
            # Get coordinates
            left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                       landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            
            # Calculate knee angle
            angle = calculate_angle(left_hip, left_knee, left_ankle)
            
            # Check if hips are below knees (proper squat depth)
            hip_y = left_hip[1]
            knee_y = left_knee[1]
            proper_depth = hip_y > knee_y
            
            # Check form
            good_form = True
            if angle > 120 and self.stage == "down":
                good_form = False
                self.feedback_message = "Go deeper in your squat!"
                self.feedback_color = "red"
            
            # Rep counting logic
            if angle > 160:
                if self.stage != "up":
                    self.stage = "up"
            if angle < 90 and self.stage == "up":
                self.stage = "down"
                self.rep_count += 1
                if good_form and proper_depth:
                    self.feedback_message = f"Perfect squat! Reps: {self.rep_count}"
                    self.feedback_color = "green"
                    self.play_audio_feedback(True)
                else:
                    self.play_audio_feedback(False)
            
            return good_form and proper_depth
            
        except Exception as e:
            return False
    
    def detect_plank(self, landmarks):
        """Detect plank form"""
        try:
            # Get coordinates
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                           landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                       landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            
            # Calculate body alignment
            body_angle = calculate_angle(left_shoulder, left_hip, left_ankle)
            
            # Check form
            good_form = abs(body_angle - 180) < 15  # Body should be straight
            
            if good_form:
                self.feedback_message = "Great plank form! Keep it up!"
                self.feedback_color = "green"
                if time.time() - self.last_feedback_time > 5:  # Positive feedback every 5 seconds
                    self.play_audio_feedback(True)
                    self.last_feedback_time = time.time()
            else:
                self.feedback_message = "Keep your body straight in plank!"
                self.feedback_color = "red"
                self.play_audio_feedback(False)
            
            return good_form
            
        except Exception as e:
            return False
    
    def detect_jumping_jacks(self, landmarks):
        """Detect jumping jacks form and count reps"""
        try:
            # Get arm coordinates
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y
            
            # Get leg coordinates
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x
            
            # Check if arms are raised
            arms_up = left_wrist < left_shoulder
            
            # Check if legs are spread
            leg_spread = abs(left_ankle - right_ankle) > abs(left_hip - right_hip) * 1.5
            
            # Rep counting logic
            if arms_up and leg_spread:
                if self.stage != "open":
                    self.stage = "open"
            elif not arms_up and not leg_spread:
                if self.stage == "open":
                    self.stage = "closed"
                    self.rep_count += 1
                    self.feedback_message = f"Good jumping jack! Reps: {self.rep_count}"
                    self.feedback_color = "green"
                    self.play_audio_feedback(True)
            
            return True
            
        except Exception as e:
            return False
    
    def detect_warrior_pose(self, landmarks):
        """Detect Warrior I yoga pose"""
        try:
            # Get coordinates for balance and arm position
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
            right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y
            
            # Check if arms are raised overhead
            arms_raised = (left_wrist < left_shoulder) and (right_wrist < right_shoulder)
            
            # Get leg positions
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x
            
            # Check stance width
            stance_width = abs(left_ankle - right_ankle)
            proper_stance = stance_width > 0.3  # Relative to image width
            
            good_form = arms_raised and proper_stance
            
            if good_form:
                self.feedback_message = "Beautiful Warrior I pose!"
                self.feedback_color = "green"
                if time.time() - self.last_feedback_time > 3:
                    self.play_audio_feedback(True)
                    self.last_feedback_time = time.time()
            else:
                self.feedback_message = "Raise arms overhead and widen stance"
                self.feedback_color = "red"
                self.play_audio_feedback(False)
            
            return good_form
            
        except Exception as e:
            return False
    
    def play_audio_feedback(self, correct_form):
        """Play audio feedback (placeholder - would use playsound in real implementation)"""
        # In a real implementation, this would use playsound library
        # playsound("assets/correct.mp3" if correct_form else "assets/incorrect.mp3")
        pass

# Initialize session state
if 'weekly_plan' not in st.session_state:
    st.session_state.weekly_plan = None
if 'current_day' not in st.session_state:
    st.session_state.current_day = 0
if 'user_profile' not in st.session_state:
    st.session_state.user_profile = None
if 'workout_active' not in st.session_state:
    st.session_state.workout_active = False
if 'pose_detector' not in st.session_state:
    st.session_state.pose_detector = PoseDetector()

# App header
st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1 style='color: #FF6B6B; font-size: 3rem; margin-bottom: 0.5rem;'>🏋️ Your AI Fitness Coach</h1>
        <p style='font-size: 1.2rem; color: #888;'>Personalized workouts with real-time form correction</p>
    </div>
""", unsafe_allow_html=True)

# Navigation tabs to separate features
tab1, tab2 = st.tabs(["🏋️ Workout Recommendations", "🎯 Pose Detection Practice"])

# Tab 1: Workout Recommendations Only
with tab1:
    if not st.session_state.workout_active:
        col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📝 Your Profile")
        
        # User input form
        with st.form("user_profile_form"):
            height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
            weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70)
            
            goals = st.multiselect(
                "Fitness Goals",
                ["strength", "muscle_building", "weight_loss", "cardio", "core_strength", "flexibility", "balance", "endurance"],
                default=["strength", "weight_loss"]
            )
            
            difficulty = st.selectbox(
                "Difficulty Level",
                ["beginner", "intermediate", "advanced"]
            )
            
            submitted = st.form_submit_button("Get Recommendations", type="primary")
            
            if submitted and goals:
                # Calculate BMI
                bmi, bmi_category = calculate_bmi(height, weight)
                
                # Store user profile
                st.session_state.user_profile = {
                    'height': height,
                    'weight': weight,
                    'bmi': bmi,
                    'bmi_category': bmi_category,
                    'goals': goals,
                    'difficulty': difficulty
                }
                
                # Generate weekly plan
                st.session_state.weekly_plan = generate_weekly_plan(bmi, goals, difficulty)
                st.session_state.current_day = 0
                
                st.rerun()
    
    with col2:
        st.markdown("### 📊 Your Dashboard")
        
        if st.session_state.user_profile:
            profile = st.session_state.user_profile
            
            # BMI Display
            st.metric(
                label="Your BMI",
                value=f"{profile['bmi']}",
                delta=profile['bmi_category']
            )
            
            # Weekly plan display
            if st.session_state.weekly_plan:
                st.markdown("### 📅 Your 7-Day Structured Plan")
                
                days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                
                for i, day in enumerate(days):
                    daily_plan = st.session_state.weekly_plan[i]
                    
                    # Highlight current day
                    if i == st.session_state.current_day:
                        st.markdown(f"**🔥 {day} - TODAY: {daily_plan['name']}**")
                        st.markdown(f"*Focus: {daily_plan['focus']}*")
                        
                        # Display all exercises for today
                        for j, exercise_idx in enumerate(daily_plan['exercises']):
                            if exercise_idx < len(EXERCISES_DATABASE):
                                exercise = EXERCISES_DATABASE[exercise_idx]
                                
                                with st.container():
                                    col1, col2, col3 = st.columns([1, 2, 1])
                                    
                                    with col1:
                                        st.image(exercise['image_url'], width=120)
                                    
                                    with col2:
                                        st.markdown(f"**{j+1}. {exercise['name']}**")
                                        st.markdown(f"{exercise['description'][:80]}...")
                                        st.markdown(f"**Sets:** {exercise['sets']} | **Reps:** {exercise['reps']}")
                                        st.markdown(f"*Target: {exercise['muscle_group'].title()} | {exercise['difficulty'].title()}*")
                                    
                                    with col3:
                                        st.info(f"🎯 **{exercise['muscle_group'].title()}** target")
                                    
                                    st.markdown("---")
                    else:
                        # Collapsed view for other days
                        with st.expander(f"{day} - {daily_plan['name']} ({len(daily_plan['exercises'])} exercises)"):
                            st.markdown(f"**Focus:** {daily_plan['focus']}")
                            
                            for j, exercise_idx in enumerate(daily_plan['exercises']):
                                if exercise_idx < len(EXERCISES_DATABASE):
                                    exercise = EXERCISES_DATABASE[exercise_idx]
                                    col1, col2 = st.columns([1, 3])
                                    
                                    with col1:
                                        st.image(exercise['image_url'], width=80)
                                    
                                    with col2:
                                        st.markdown(f"**{j+1}. {exercise['name']}**")
                                        st.markdown(f"Sets: {exercise['sets']} | Reps: {exercise['reps']}")
                
                # Navigation buttons
                col_prev, col_next = st.columns(2)
                with col_prev:
                    if st.button("← Previous Day") and st.session_state.current_day > 0:
                        st.session_state.current_day -= 1
                        st.rerun()
                
                with col_next:
                    if st.button("Next Day →") and st.session_state.current_day < 6:
                        st.session_state.current_day += 1
                        st.rerun()
            else:
                st.info("👈 Fill out your profile to get personalized recommendations!")
    
# Tab 2: Pose Detection Practice - Completely Separate
with tab2:
    st.markdown("### 🎯 Practice Exercises with AI Form Checking")
    st.markdown("Choose any exercise below to practice with real-time pose detection and form feedback.")
    
    if not st.session_state.workout_active:
        # Filter exercises that have pose detection
        pose_exercises = [i for i, ex in enumerate(EXERCISES_DATABASE) if ex['pose_logic_key']]
        
        if pose_exercises:
            st.markdown("**Available Exercises with Pose Detection:**")
            
            # Display pose detection exercises in a grid
            cols_per_row = 2
            for i in range(0, len(pose_exercises), cols_per_row):
                cols = st.columns(cols_per_row)
                
                for j in range(cols_per_row):
                    if i + j < len(pose_exercises):
                        exercise_idx = pose_exercises[i + j]
                        exercise = EXERCISES_DATABASE[exercise_idx]
                        
                        with cols[j]:
                            st.image(exercise['image_url'], width=200)
                            st.markdown(f"**{exercise['name']}**")
                            st.markdown(f"*Target: {exercise['muscle_group'].title()}*")
                            st.markdown(f"*Difficulty: {exercise['difficulty'].title()}*")
                            st.markdown(f"{exercise['description'][:80]}...")
                            
                            if st.button(f"🎥 Start Practice", key=f"practice_{exercise_idx}", type="primary"):
                                st.session_state.workout_active = True
                                st.session_state.current_exercise = exercise
                                st.session_state.pose_detector = PoseDetector()
                                st.rerun()
        else:
            st.info("No exercises with pose detection available.")
    
    # Pose Detection Session Interface
    if st.session_state.workout_active:
        # Pose detection practice session active
        st.markdown("### 🎯 Live Pose Detection Practice")
        
        current_exercise = st.session_state.current_exercise
        
        # Exercise info header
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(f"## {current_exercise['name']}")
            st.markdown(f"**Target:** {current_exercise['muscle_group'].title()} | **Sets:** {current_exercise['sets']} | **Reps:** {current_exercise['reps']}")
            st.markdown(f"*{current_exercise['description']}*")
        
        with col2:
            st.image(current_exercise['image_url'], width=150)
    
        # Workout controls and stats
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        
        with col1:
            if st.button("🛑 End Session", type="secondary"):
                st.session_state.workout_active = False
                st.rerun()
        
        with col2:
            # Rep counter display
            detector = st.session_state.pose_detector
            st.metric(
                label="Repetitions",
                value=detector.rep_count,
                delta=f"Stage: {detector.stage or 'Ready'}"
            )
        
        with col3:
            # Form quality indicator
            if detector.feedback_color == "green":
                st.metric(label="Form", value="Good ✓", delta="Keep it up!")
            else:
                st.metric(label="Form", value="Check ⚠️", delta="Adjust form")
        
        with col4:
            # Practice time tracker
            st.metric(label="Practice Mode", value="Active", delta="Focus on form")
        
        # Feedback display
        if detector.feedback_message:
            if detector.feedback_color == "green":
                st.success(f"🎆 {detector.feedback_message}")
            else:
                st.error(f"⚠️ {detector.feedback_message}")
    
        # Video processing function
        def video_frame_callback(frame):
            img = frame.to_ndarray(format="bgr24")
            
            # Convert BGR to RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = st.session_state.pose_detector.pose.process(rgb_img)
            
            # Convert back to BGR for display
            img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            
            if results.pose_landmarks:
                # Draw pose landmarks
                mp_drawing.draw_landmarks(
                    img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                
                # Run pose detection logic
                exercise_key = current_exercise['pose_logic_key']
                if exercise_key == 'pushups':
                    st.session_state.pose_detector.detect_pushups(results.pose_landmarks.landmark)
                elif exercise_key == 'squats':
                    st.session_state.pose_detector.detect_squats(results.pose_landmarks.landmark)
                elif exercise_key == 'plank':
                    st.session_state.pose_detector.detect_plank(results.pose_landmarks.landmark)
                elif exercise_key == 'jumping_jacks':
                    st.session_state.pose_detector.detect_jumping_jacks(results.pose_landmarks.landmark)
                elif exercise_key == 'warrior_pose':
                    st.session_state.pose_detector.detect_warrior_pose(results.pose_landmarks.landmark)
        
            else:
                # No pose landmarks detected
                cv2.putText(img, "Position yourself in camera view", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            return av.VideoFrame.from_ndarray(img, format="bgr24")
        
        # Live camera feed for pose detection
        st.markdown("### 🎥 Live Camera Feed")
        webrtc_ctx = webrtc_streamer(
            key="pose-detection-practice",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=video_frame_callback,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        
        if not webrtc_ctx.state.playing:
            st.info("🎥 Click 'START' above to begin pose detection")
        
        # Exercise-specific tips for practice
        st.markdown("### 💡 Form Tips")
        exercise_tips = {
            'pushups': "Keep your body straight, lower until chest nearly touches ground, push back up with control.",
            'squats': "Feet shoulder-width apart, lower hips below knees, keep chest up and weight on heels.",
            'plank': "Hold your body in a straight line from head to heels, engage your core throughout.",
            'jumping_jacks': "Jump while spreading legs and raising arms overhead, return to starting position.",
            'warrior_pose': "Step one foot back, raise arms overhead, hold the pose with strong foundation."
        }
        
        tip = exercise_tips.get(current_exercise['pose_logic_key'], "Follow the exercise description carefully.")
        st.info(f"🎯 {tip}")
        
        st.markdown("**📷 Camera Access Required:** Please allow camera access when prompted to enable pose detection.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>🤖 Powered by AI • 📱 MediaPipe Pose Detection • 💪 Your Personal Fitness Journey</p>
        <p><strong>Recommendations:</strong> Get structured daily workout plans • <strong>Practice:</strong> Perfect your form with AI pose detection</p>
    </div>
""", unsafe_allow_html=True)
