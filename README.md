# GPAlytics – Student Performance Analytics & GPA Prediction Portal

GPAlytics is a machine learning-powered web application that predicts student GPA and provides comprehensive academic performance analytics through a dual-portal dashboard.

This project integrates predictive modeling, clustering, and statistical analysis into a scalable Flask-based system.

---

## 📌 Overview

The system predicts student GPA based on academic and demographic features and provides advanced analytics for performance evaluation.

It includes:

- GPA prediction using Linear Regression
- Student segmentation using K-Means clustering
- Feature importance analysis
- Correlation analysis
- Real-time analytics dashboard
- Downloadable performance reports

The application supports both **Student** and **Admin** portals.

---

## 🎯 Project Objectives

- Predict student GPA using machine learning models
- Perform large-scale performance analysis (100,000+ records)
- Identify key academic success factors
- Segment students into performance categories
- Provide actionable academic insights

---

## 🧠 Machine Learning Techniques Used

### 1. Linear Regression
Used as the primary predictive model for estimating GPA based on:
- Test scores (Math, Reading, Science)
- Study hours
- Attendance rate
- Extracurricular participation
- Internet access
- Demographic features

### 2. K-Means Clustering
Segments students into:
- High Performers
- Average Performers
- Needs Support

### 3. Feature Importance Analysis
Identifies the most influential factors in GPA prediction.

### 4. Correlation Analysis
Analyzes relationships between academic metrics and GPA.

---

## 🏗 System Architecture

### Dual-Portal Design

**Student Portal**
- GPA prediction interface
- Performance tracking

**Admin Portal**
- Analytics dashboard
- Student distribution analysis
- Feature importance visualization
- Cluster analysis
- Correlation heatmaps
- Downloadable reports

### Machine Learning Pipeline

1. Data Preprocessing (Scaling + Encoding)
2. Model Integration (Pre-trained Linear Regression)
3. Analytics Engine (K-Means + Statistical Analysis)
4. Visualization Layer (Charts & Reports)
5. Flask Web Interface

---

## 📊 Dataset Features

The model uses the following attributes:

- Age
- Gender
- TestScore_Math
- TestScore_Reading
- TestScore_Science
- AttendanceRate
- StudyHours
- Extracurricular (Yes/No)
- InternetAccess (Yes/No)
- GPA (Target Variable)

---

## 📂 Project Structure
student-performance-analytics/
│
├── app.py
├── artifacts
├── templates/
├── static/
├── requirements.txt
└── README.md


---

## 🛠 Tech Stack

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- HTML
- CSS

---

## ⚙ How to Run

1. Install dependencies:
pip install -r requirements.txt

2. Run the application:
python app.py

3. Open in your browser:
http://localhost:5000


---

## 🚀 Key Highlights

- Handles 100,000+ student records efficiently
- Real-time GPA prediction
- Interactive analytics dashboard
- Cluster-based performance segmentation
- Professional downloadable reports
- Scalable architecture

---

## 📈 Performance

- Accurate GPA prediction using Linear Regression
- Effective clustering for academic segmentation
- Fast processing and analytics generation
- Optimized for large dataset handling

---

## 👨‍💻 Author

Purvaj Gaonkar  
B.Tech Computer Engineering  
Vidyalankar Institute of Technology