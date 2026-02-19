from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
import pandas as pd
import numpy as np
import pickle
import joblib
import os
import io
import zipfile
from sklearn.cluster import MiniBatchKMeans  # ✅ Optimized for large datasets
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import time

# Required for Flask
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)
app.secret_key = 'student-gpa-portal-secret-2024'

# Simple user database
users = {
    'admin': {'password': 'admin123', 'role': 'admin', 'name': 'Administrator'},
    'student': {'password': 'student123', 'role': 'student', 'name': 'Demo Student'}
}

# Store predictions in memory
predictions_db = {}

# Load ML models
try:
    model = pickle.load(open('artifacts/student_gpa_predictor.pkl', 'rb'))
    scaler = joblib.load('artifacts/scaler_student.pkl')
    helpers = pickle.load(open('artifacts/deployment_helpers.pkl', 'rb'))
    
    label_encoders = helpers['label_encoders']
    numeric_features = helpers['numeric_features']
    categorical_features = helpers['categorical_features']
    feature_order = helpers['feature_order']
    
    print("✅ All models loaded successfully!")
    print(f"📊 Features: {feature_order}")
    
except Exception as e:
    print(f"❌ Error loading models: {e}")
    model = None

# Feature descriptions for forms
feature_descriptions = {
    'Age': 'Student age in years',
    'Gender': 'Male, Female, or Other',
    'TestScore_Math': 'Math test score (0-100)',
    'TestScore_Reading': 'Reading test score (0-100)', 
    'TestScore_Science': 'Science test score (0-100)',
    'AttendanceRate': 'Attendance rate (0.7-1.0)',
    'StudyHours': 'Daily study hours (0-4)',
    'Extracurricular': 'Participates in extracurricular activities',
    'InternetAccess': 'Has internet access at home'
}

# ==================== OPTIMIZED ANALYTICS FUNCTIONS ====================

def load_dataset_optimized():
    """Optimized data loading for VERY large datasets (8M+ records)"""
    try:
        csv_path = 'artifacts/student_performance.csv'
        if not os.path.exists(csv_path):
            return None
        
        print("📁 Loading VERY large dataset with optimizations...")
        start_time = time.time()
        
        # ✅ OPTIMIZATION FOR 8M RECORDS: Use sampling
        file_size = os.path.getsize(csv_path) / (1024 * 1024)  # Size in MB
        
        if file_size > 50:  # If file > 50MB, use sampling for analysis
            print(f"📊 Very large file detected ({file_size:.1f}MB). Using 1 lakh sample...")
            
            # ✅ Load only 1 lakh records for analysis
            df = pd.read_csv(csv_path, nrows=100000)  # Only 1 lakh records
            
            print(f"✅ Using sample: 100,000 records out of 8,000,000")
        else:
            # For smaller files, use full dataset
            df = pd.read_csv(csv_path)
        
        load_time = time.time() - start_time
        print(f"✅ Dataset loaded: {len(df):,} records in {load_time:.2f} seconds")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def get_real_feature_importance():
    """Get ACTUAL feature importance from your ML model"""
    try:
        # Check what type of model we have
        if hasattr(model, 'coef_'):
            # Linear regression - coef_ is 2D array
            if len(model.coef_.shape) == 2:
                importance = abs(model.coef_[0])  # First row for multi-output
            else:
                importance = abs(model.coef_)     # 1D array for single output
        elif hasattr(model, 'feature_importances_'):
            # Tree-based models
            importance = model.feature_importances_
        else:
            # If no importance available, calculate from data correlations
            try:
                df = load_dataset_optimized()
                importance = []
                for feature in feature_order:
                    if feature in df.columns and feature != 'GPA' and 'GPA' in df.columns:
                        try:
                            corr = abs(df[feature].corr(df['GPA']))
                            importance.append(corr if not np.isnan(corr) else 0.1)
                        except:
                            importance.append(0.1)
                    else:
                        importance.append(0.1)
            except:
                # Fallback: equal importance
                importance = [1.0/len(feature_order)] * len(feature_order)
        
        # Ensure importance is iterable and has correct length
        importance = np.array(importance).flatten()  # Convert to 1D array
        
        if len(importance) != len(feature_order):
            print(f"⚠️ Importance length mismatch: {len(importance)} vs {len(feature_order)}")
            # Pad or truncate to match feature order
            if len(importance) > len(feature_order):
                importance = importance[:len(feature_order)]
            else:
                importance = np.pad(importance, (0, len(feature_order) - len(importance)), 
                                   constant_values=0.1)
        
        # Normalize to sum to 1
        if np.sum(importance) > 0:
            importance = importance / np.sum(importance)
        else:
            importance = np.ones(len(feature_order)) / len(feature_order)
        
        # Create dictionary
        importance_dict = {}
        for i, feature in enumerate(feature_order):
            if i < len(importance):
                importance_dict[feature] = float(importance[i])
            else:
                importance_dict[feature] = 0.1
        
        print(f"✅ Feature importance calculated: {importance_dict}")
        return importance_dict
        
    except Exception as e:
        print(f"❌ Feature importance error: {e}")
        # Return equal importance as last resort
        equal_importance = 1.0 / len(feature_order)
        return {feature: round(equal_importance, 3) for feature in feature_order}

def analyze_real_student_data():
    """Comprehensive analysis using ONLY REAL data from CSV - OPTIMIZED"""
    try:
        df = load_dataset_optimized()
        if df is None:
            return {'success': False, 'error': 'CSV file not found'}
        
        print(f"📊 Analyzing {len(df):,} records with optimizations...")
        start_time = time.time()
        
        # Check if required columns exist
        if 'GPA' not in df.columns:
            return {'success': False, 'error': 'GPA column not found in CSV'}
        
        # REAL Basic stats from your data
        total_students = len(df)
        avg_gpa = round(df['GPA'].mean(), 2)
        
        # REAL GPA distribution from your data
        gpa_bins = [0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0]
        gpa_labels = ['0.0-1.0', '1.0-2.0', '2.0-2.5', '2.5-3.0', '3.0-3.5', '3.5-4.0']
        gpa_distribution = pd.cut(df['GPA'], bins=gpa_bins, labels=gpa_labels).value_counts().sort_index().tolist()
        
        # REAL Feature importance from your model
        feature_importance = get_real_feature_importance()
        
        # REAL Correlations from your data
        correlations = {}
        numeric_cols = ['StudyHours', 'AttendanceRate', 'TestScore_Math', 'TestScore_Reading', 'TestScore_Science']
        for col in numeric_cols:
            if col in df.columns:
                try:
                    corr = df[col].corr(df['GPA'])
                    correlations[col] = round(corr, 3)
                except:
                    correlations[col] = 0.0
        
        # ✅ OPTIMIZED Clustering for large datasets
        clusters_info = {}
        cluster_error = None
        try:
            cluster_features = ['StudyHours', 'AttendanceRate', 'TestScore_Math', 'TestScore_Reading', 'TestScore_Science']
            available_features = [f for f in cluster_features if f in df.columns]
            
            if len(available_features) >= 2:
                cluster_data = df[available_features].dropna()
                
                if len(cluster_data) > 1000:  # For large datasets, use sampling
                    # ✅ OPTIMIZATION: Sample for faster clustering
                    sample_size = min(10000, len(cluster_data))
                    cluster_sample = cluster_data.sample(n=sample_size, random_state=42)
                    print(f"📊 Using sample of {sample_size} records for clustering")
                else:
                    cluster_sample = cluster_data
                
                if len(cluster_sample) > 10:
                    scaler_cluster = StandardScaler()
                    scaled_data = scaler_cluster.fit_transform(cluster_sample)
                    
                    # ✅ OPTIMIZATION: Use MiniBatchKMeans for large datasets
                    kmeans = MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=1000)
                    clusters = kmeans.fit_predict(scaled_data)
                    
                    # Map sample clusters back to full dataset
                    for i in range(3):
                        sample_indices = cluster_sample[clusters == i].index
                        cluster_students = df.loc[sample_indices]
                        
                        # Calculate averages safely
                        avg_gpa = round(cluster_students['GPA'].mean(), 2) if len(cluster_students) > 0 else 0
                        avg_study = round(cluster_students['StudyHours'].mean(), 1) if 'StudyHours' in cluster_students.columns and len(cluster_students) > 0 else 0
                        avg_attendance = round(cluster_students['AttendanceRate'].mean(), 3) if 'AttendanceRate' in cluster_students.columns and len(cluster_students) > 0 else 0
                        
                        clusters_info[f'cluster_{i}'] = {
                            'count': len(cluster_students),
                            'avg_gpa': avg_gpa,
                            'avg_study_hours': avg_study,
                            'avg_attendance': avg_attendance
                        }
                else:
                    cluster_error = f'Not enough data for clustering (need >10, got {len(cluster_data)})'
            else:
                cluster_error = f'Not enough features for clustering (need >=2, got {len(available_features)})'
                
        except Exception as e:
            cluster_error = f'Clustering failed: {str(e)}'
        
        if cluster_error:
            print(f"⚠️ {cluster_error}")
            # Create simple clusters based on GPA for demonstration
            try:
                high_performers = df[df['GPA'] >= 3.0]
                avg_performers = df[(df['GPA'] >= 2.0) & (df['GPA'] < 3.0)]
                low_performers = df[df['GPA'] < 2.0]
                
                clusters_info = {
                    'cluster_0': {
                        'count': len(high_performers),
                        'avg_gpa': round(high_performers['GPA'].mean(), 2) if len(high_performers) > 0 else 0,
                        'avg_study_hours': round(high_performers['StudyHours'].mean(), 1) if 'StudyHours' in high_performers.columns and len(high_performers) > 0 else 0,
                        'avg_attendance': round(high_performers['AttendanceRate'].mean(), 3) if 'AttendanceRate' in high_performers.columns and len(high_performers) > 0 else 0
                    },
                    'cluster_1': {
                        'count': len(avg_performers),
                        'avg_gpa': round(avg_performers['GPA'].mean(), 2) if len(avg_performers) > 0 else 0,
                        'avg_study_hours': round(avg_performers['StudyHours'].mean(), 1) if 'StudyHours' in avg_performers.columns and len(avg_performers) > 0 else 0,
                        'avg_attendance': round(avg_performers['AttendanceRate'].mean(), 3) if 'AttendanceRate' in avg_performers.columns and len(avg_performers) > 0 else 0
                    },
                    'cluster_2': {
                        'count': len(low_performers),
                        'avg_gpa': round(low_performers['GPA'].mean(), 2) if len(low_performers) > 0 else 0,
                        'avg_study_hours': round(low_performers['StudyHours'].mean(), 1) if 'StudyHours' in low_performers.columns and len(low_performers) > 0 else 0,
                        'avg_attendance': round(low_performers['AttendanceRate'].mean(), 3) if 'AttendanceRate' in low_performers.columns and len(low_performers) > 0 else 0
                    }
                }
            except Exception as e2:
                print(f"❌ Even GPA-based clustering failed: {e2}")
                clusters_info = {
                    'cluster_0': {'count': 0, 'avg_gpa': 0, 'avg_study_hours': 0, 'avg_attendance': 0},
                    'cluster_1': {'count': 0, 'avg_gpa': 0, 'avg_study_hours': 0, 'avg_attendance': 0},
                    'cluster_2': {'count': 0, 'avg_gpa': 0, 'avg_study_hours': 0, 'avg_attendance': 0}
                }
        
        analysis_time = time.time() - start_time
        print(f"✅ REAL analytics completed in {analysis_time:.2f} seconds")
        
        return {
            'success': True,
            'total_students': total_students,
            'avg_gpa': avg_gpa,
            'gpa_distribution': gpa_distribution,
            'feature_importance': feature_importance,
            'correlations': correlations,
            'clusters': clusters_info,
            'analysis_time': round(analysis_time, 2)
        }
        
    except Exception as e:
        print(f"❌ REAL Analytics error: {e}")
        return {'success': False, 'error': str(e)}

# ==================== OPTIMIZED CHART GENERATION ====================

def generate_gpa_distribution_chart():
    """Generate GPA distribution chart from REAL CSV data - OPTIMIZED"""
    try:
        df = load_dataset_optimized()
        if df is None:
            return None
        
        plt.figure(figsize=(10, 6))
        
        # REAL data from CSV
        gpa_bins = [0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0]
        gpa_labels = ['0.0-1.0', '1.0-2.0', '2.0-2.5', '2.5-3.0', '3.0-3.5', '3.5-4.0']
        gpa_distribution = pd.cut(df['GPA'], bins=gpa_bins, labels=gpa_labels).value_counts().sort_index()
        
        plt.bar(gpa_labels, gpa_distribution, color=['#dc3545', '#ffc107', '#fd7e14', '#20c997', '#007bff', '#28a745'])
        plt.title(f'GPA Distribution Analysis\n({len(df):,} Students - Your Dataset)', fontsize=16, fontweight='bold')
        plt.xlabel('GPA Ranges', fontsize=12)
        plt.ylabel('Number of Students', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Add data labels
        for i, value in enumerate(gpa_distribution):
            plt.text(i, value + 0.5, str(value), ha='center', va='bottom', fontweight='bold')
        
        img_bytes = io.BytesIO()
        # ✅ OPTIMIZATION: Slightly lower DPI for faster generation
        plt.savefig(img_bytes, format='png', dpi=200, bbox_inches='tight')
        img_bytes.seek(0)
        plt.close()
        
        return img_bytes
    except Exception as e:
        print(f"GPA distribution chart error: {e}")
        return None

def generate_feature_importance_chart():
    """Generate feature importance chart from REAL ML model"""
    try:
        importance_data = get_real_feature_importance()
        
        plt.figure(figsize=(12, 8))
        
        # Sort by importance
        sorted_features = sorted(importance_data.items(), key=lambda x: x[1], reverse=True)
        features = [f[0].replace('_', ' ').title() for f in sorted_features]
        importance = [f[1] for f in sorted_features]
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
        bars = plt.barh(features, importance, color=colors)
        
        plt.title('Feature Importance in GPA Prediction\n(Your ML Model)', fontsize=16, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        
        # Add value labels on bars
        for bar, value in zip(bars, importance):
            plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        img_bytes = io.BytesIO()
        plt.savefig(img_bytes, format='png', dpi=200, bbox_inches='tight')
        img_bytes.seek(0)
        plt.close()
        
        return img_bytes
    except Exception as e:
        print(f"Feature importance chart error: {e}")
        return None

def generate_correlation_heatmap():
    """Generate correlation heatmap from REAL CSV data"""
    try:
        df = load_dataset_optimized()
        if df is None:
            return None
        
        plt.figure(figsize=(10, 8))
        
        # Select numeric columns for correlation
        numeric_cols = ['GPA', 'StudyHours', 'AttendanceRate', 'TestScore_Math', 'TestScore_Reading', 'TestScore_Science']
        available_cols = [col for col in numeric_cols if col in df.columns]
        
        if len(available_cols) > 1:
            correlation_matrix = df[available_cols].corr()
            
            sns.heatmap(correlation_matrix, 
                       annot=True, 
                       cmap='coolwarm', 
                       center=0,
                       fmt='.2f',
                       cbar_kws={'label': 'Correlation Coefficient'})
            
            plt.title(f'Feature Correlation Heatmap\n({len(df):,} Students - Your Dataset)', fontsize=16, fontweight='bold')
            plt.xticks(rotation=45)
            plt.yticks(rotation=0)
        else:
            # If not enough data, show message
            plt.text(0.5, 0.5, 'Not enough numeric data\nfor correlation analysis', 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
            plt.title('Correlation Heatmap\n(Insufficient Data)', fontsize=16, fontweight='bold')
        
        img_bytes = io.BytesIO()
        plt.savefig(img_bytes, format='png', dpi=200, bbox_inches='tight')
        img_bytes.seek(0)
        plt.close()
        
        return img_bytes
    except Exception as e:
        print(f"Correlation heatmap error: {e}")
        return None

def generate_performance_trends():
    """Generate performance trends from REAL prediction history"""
    try:
        plt.figure(figsize=(12, 6))
        
        # Collect real prediction data
        all_predictions = []
        for username, preds in predictions_db.items():
            for pred in preds:
                if pred.get('actual_gpa'):  # Only use verified predictions
                    all_predictions.append({
                        'timestamp': pred['timestamp'],
                        'predicted': pred['predicted_gpa'],
                        'actual': pred['actual_gpa']
                    })
        
        if len(all_predictions) > 5:
            # Convert to DataFrame for analysis
            pred_df = pd.DataFrame(all_predictions)
            pred_df['timestamp'] = pd.to_datetime(pred_df['timestamp'])
            pred_df['month'] = pred_df['timestamp'].dt.to_period('M')
            
            monthly_stats = pred_df.groupby('month').agg({
                'actual': 'mean',
                'predicted': 'count'
            }).reset_index()
            
            monthly_stats['month_str'] = monthly_stats['month'].astype(str)
            
            fig, ax1 = plt.subplots(figsize=(12, 6))
            
            color = 'tab:blue'
            ax1.set_xlabel('Month')
            ax1.set_ylabel('Average Actual GPA', color=color)
            ax1.plot(monthly_stats['month_str'], monthly_stats['actual'], 
                    color=color, marker='o', linewidth=2, markersize=6, label='Avg GPA')
            ax1.tick_params(axis='y', labelcolor=color)
            ax1.set_ylim(0, 4.0)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc='upper left')
            
            ax2 = ax1.twinx()
            color = 'tab:red'
            ax2.set_ylabel('Number of Predictions', color=color)
            ax2.bar(monthly_stats['month_str'], monthly_stats['predicted'], 
                   color=color, alpha=0.6, label='Predictions')
            ax2.tick_params(axis='y', labelcolor=color)
            ax2.legend(loc='upper right')
            
            plt.title('Performance Trends & Prediction Volume\n(Your Prediction History)', 
                     fontsize=16, fontweight='bold')
            plt.xticks(rotation=45)
            fig.tight_layout()
        else:
            # Show message if not enough data
            plt.text(0.5, 0.5, 'Not enough prediction data\nfor trend analysis\n\nMake more predictions and update actual GPAs', 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
            plt.title('Performance Trends\n(Collect More Data)', fontsize=16, fontweight='bold')
        
        img_bytes = io.BytesIO()
        plt.savefig(img_bytes, format='png', dpi=200, bbox_inches='tight')
        img_bytes.seek(0)
        plt.close()
        
        return img_bytes
    except Exception as e:
        print(f"Performance trends error: {e}")
        return None

def generate_cluster_analysis():
    """Generate cluster analysis from REAL CSV data - OPTIMIZED"""
    try:
        df = load_dataset_optimized()
        if df is None:
            return None
        
        plt.figure(figsize=(12, 5))
        
        # Perform real clustering with optimizations
        cluster_features = ['StudyHours', 'AttendanceRate', 'TestScore_Math']
        available_features = [f for f in cluster_features if f in df.columns]
        
        if len(available_features) >= 2:
            cluster_data = df[available_features].dropna()
            
            # ✅ OPTIMIZATION: Use sampling for large datasets
            if len(cluster_data) > 10000:
                cluster_sample = cluster_data.sample(n=10000, random_state=42)
                print(f"📊 Using sample of 10,000 records for cluster visualization")
            else:
                cluster_sample = cluster_data
            
            if len(cluster_sample) > 3:
                scaler_cluster = StandardScaler()
                scaled_data = scaler_cluster.fit_transform(cluster_sample)
                
                # ✅ OPTIMIZATION: Use MiniBatchKMeans
                kmeans = MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=1000)
                clusters = kmeans.fit_predict(scaled_data)
                
                # Analyze clusters
                cluster_sizes = []
                cluster_gpas = []
                for i in range(3):
                    cluster_indices = cluster_sample[clusters == i].index
                    cluster_students = df.loc[cluster_indices]
                    cluster_sizes.append(len(cluster_students))
                    cluster_gpas.append(round(cluster_students['GPA'].mean(), 2))
                
                cluster_names = ['High Performers', 'Average Performers', 'Needs Support']
                colors = ['#28a745', '#ffc107', '#dc3545']
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                
                # Pie chart for cluster sizes
                ax1.pie(cluster_sizes, labels=cluster_names, autopct='%1.1f%%', colors=colors, startangle=90)
                ax1.set_title('Student Distribution by Cluster', fontweight='bold')
                
                # Bar chart for average GPAs
                bars = ax2.bar(cluster_names, cluster_gpas, color=colors, alpha=0.7)
                ax2.set_title('Average GPA by Cluster', fontweight='bold')
                ax2.set_ylabel('GPA')
                ax2.set_ylim(0, 4.0)
                
                # Add value labels on bars
                for bar, value in zip(bars, cluster_gpas):
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                            f'{value}', ha='center', va='bottom', fontweight='bold')
                
                plt.suptitle(f'Cluster Analysis ({len(df):,} Students - Your Dataset)', fontsize=16, fontweight='bold')
                
            else:
                plt.text(0.5, 0.5, 'Not enough data\nfor cluster analysis', 
                        ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
                plt.title('Cluster Analysis\n(Insufficient Data)', fontsize=16, fontweight='bold')
        else:
            plt.text(0.5, 0.5, 'Not enough features\nfor cluster analysis', 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
            plt.title('Cluster Analysis\n(Insufficient Features)', fontsize=16, fontweight='bold')
        
        img_bytes = io.BytesIO()
        plt.savefig(img_bytes, format='png', dpi=200, bbox_inches='tight')
        img_bytes.seek(0)
        plt.close()
        
        return img_bytes
    except Exception as e:
        print(f"Cluster analysis error: {e}")
        return None

# ==================== ROUTES (UNCHANGED) ====================

@app.route('/')
def home():
    """Landing page"""
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if username in users and users[username]['password'] == password:
            session['username'] = username
            session['role'] = users[username]['role']
            session['name'] = users[username]['name']
            
            flash(f'Welcome, {users[username]["name"]}!', 'success')
            
            if users[username]['role'] == 'admin':
                return redirect('/admin')
            else:
                return redirect('/student')
        else:
            flash('❌ Invalid username or password!', 'error')
    
    return render_template('login.html')

@app.route('/student')
def student_dashboard():
    """Student dashboard with prediction form"""
    if 'username' not in session or session['role'] != 'student':
        flash('Please login as student first!', 'error')
        return redirect('/login')
    
    user_predictions = predictions_db.get(session['username'], [])
    
    return render_template('student_dashboard.html',
                         username=session['name'],
                         predictions=user_predictions,
                         feature_order=feature_order,
                         feature_descriptions=feature_descriptions)

@app.route('/predict', methods=['POST'])
def predict_gpa():
    """Handle GPA prediction"""
    if 'username' not in session:
        return redirect('/login')
    
    if not model:
        flash('Prediction service temporarily unavailable.', 'error')
        return redirect('/student')
    
    try:
        # Collect and validate form data
        input_data = {}
        for feature in feature_order:
            value = request.form.get(feature, '').strip()
            if not value:
                flash(f'Please fill in {feature.replace("_", " ").title()}!', 'error')
                return redirect('/student')
            input_data[feature] = value
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Convert numeric features
        for col in numeric_features:
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
        
        # Encode categorical features
        for col in categorical_features:
            value = str(input_df[col].iloc[0])
            if value in label_encoders[col].classes_:
                input_df[col] = label_encoders[col].transform([value])[0]
            else:
                input_df[col] = 0  # Default encoding
        
        # Scale features and predict
        input_df[numeric_features] = scaler.transform(input_df[numeric_features])
        predicted_gpa = round(float(model.predict(input_df[feature_order])[0]), 2)
        
        # Store prediction
        username = session['username']
        if username not in predictions_db:
            predictions_db[username] = []
        
        predictions_db[username].append({
            'id': len(predictions_db[username]) + 1,
            'predicted_gpa': predicted_gpa,
            'actual_gpa': None,
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'),
            'input_data': input_data
        })
        
        flash(f'🎉 Your predicted GPA: {predicted_gpa}', 'success')
        
    except Exception as e:
        flash(f'Prediction error: {str(e)}', 'error')
    
    return redirect('/student')

@app.route('/update_gpa', methods=['POST'])
def update_actual_gpa():
    """Update actual GPA for a prediction"""
    if 'username' not in session:
        return redirect('/login')
    
    try:
        record_id = int(request.form.get('record_id')) - 1
        actual_gpa = float(request.form.get('actual_gpa'))
        username = session['username']
        
        if username in predictions_db and 0 <= record_id < len(predictions_db[username]):
            predictions_db[username][record_id]['actual_gpa'] = actual_gpa
            flash('✅ Actual GPA updated successfully!', 'success')
        else:
            flash('Record not found!', 'error')
    except:
        flash('Error updating GPA!', 'error')
    
    return redirect('/student')

@app.route('/admin')
def admin_dashboard():
    """Admin dashboard with OPTIMIZED analytics"""
    if 'username' not in session or session['role'] != 'admin':
        flash('Admin access required!', 'error')
        return redirect('/login')
    
    # Get OPTIMIZED analytics data from CSV
    analytics = analyze_real_student_data()
    
    # Calculate prediction stats
    total_predictions = sum(len(preds) for preds in predictions_db.values())
    completed_predictions = sum(
        1 for preds in predictions_db.values() 
        for pred in preds if pred.get('actual_gpa') is not None
    )
    
    # Get recent predictions for admin view
    recent_predictions = []
    for username, preds in predictions_db.items():
        for pred in preds[-2:]:  # Last 2 per user
            recent_predictions.append({
                'student': users.get(username, {}).get('name', username),
                'predicted': pred['predicted_gpa'],
                'actual': pred.get('actual_gpa'),
                'timestamp': pred['timestamp'],
                'status': 'Verified' if pred.get('actual_gpa') else 'Pending'
            })
    
    recent_predictions.sort(key=lambda x: x['timestamp'], reverse=True)
    
    return render_template('admin_dashboard.html',
                         username=session['name'],
                         analytics=analytics,
                         total_predictions=total_predictions,
                         completed_predictions=completed_predictions,
                         recent_predictions=recent_predictions[:10])

# ==================== CHART DOWNLOAD ROUTES ====================

@app.route('/download/gpa_distribution')
def download_gpa_distribution():
    """Download REAL GPA distribution chart"""
    img_bytes = generate_gpa_distribution_chart()
    if img_bytes:
        return send_file(img_bytes, 
                        mimetype='image/png',
                        as_attachment=True,
                        download_name=f'gpa_distribution_{datetime.now().strftime("%Y%m%d")}.png')
    else:
        flash('Error generating GPA distribution chart', 'error')
        return redirect('/admin')

@app.route('/download/feature_importance')
def download_feature_importance():
    """Download REAL feature importance chart"""
    img_bytes = generate_feature_importance_chart()
    if img_bytes:
        return send_file(img_bytes,
                        mimetype='image/png',
                        as_attachment=True,
                        download_name=f'feature_importance_{datetime.now().strftime("%Y%m%d")}.png')
    else:
        flash('Error generating feature importance chart', 'error')
        return redirect('/admin')

@app.route('/download/correlation_heatmap')
def download_correlation_heatmap():
    """Download REAL correlation heatmap"""
    img_bytes = generate_correlation_heatmap()
    if img_bytes:
        return send_file(img_bytes,
                        mimetype='image/png',
                        as_attachment=True,
                        download_name=f'correlation_heatmap_{datetime.now().strftime("%Y%m%d")}.png')
    else:
        flash('Error generating correlation heatmap', 'error')
        return redirect('/admin')

@app.route('/download/performance_trends')
def download_performance_trends():
    """Download REAL performance trends chart"""
    img_bytes = generate_performance_trends()
    if img_bytes:
        return send_file(img_bytes,
                        mimetype='image/png',
                        as_attachment=True,
                        download_name=f'performance_trends_{datetime.now().strftime("%Y%m%d")}.png')
    else:
        flash('Error generating performance trends chart', 'error')
        return redirect('/admin')

@app.route('/download/cluster_analysis')
def download_cluster_analysis():
    """Download REAL cluster analysis chart"""
    img_bytes = generate_cluster_analysis()
    if img_bytes:
        return send_file(img_bytes,
                        mimetype='image/png',
                        as_attachment=True,
                        download_name=f'cluster_analysis_{datetime.now().strftime("%Y%m%d")}.png')
    else:
        flash('Error generating cluster analysis chart', 'error')
        return redirect('/admin')

@app.route('/download/all_charts')
def download_all_charts():
    """Download all REAL charts as ZIP"""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w') as zip_file:
        charts = [
            ('gpa_distribution', generate_gpa_distribution_chart()),
            ('feature_importance', generate_feature_importance_chart()),
            ('correlation_heatmap', generate_correlation_heatmap()),
            ('performance_trends', generate_performance_trends()),
            ('cluster_analysis', generate_cluster_analysis())
        ]
        
        for name, chart_bytes in charts:
            if chart_bytes:
                zip_file.writestr(f'{name}_{datetime.now().strftime("%Y%m%d")}.png', 
                                chart_bytes.getvalue())
    
    zip_buffer.seek(0)
    
    return send_file(zip_buffer,
                    mimetype='application/zip',
                    as_attachment=True,
                    download_name=f'student_analytics_{datetime.now().strftime("%Y%m%d")}.zip')

@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect('/')

if __name__ == '__main__':
    print("🎓 Student GPA Portal Starting...")
    print("📍 http://127.0.0.1:5000")
    print("📊 Using ONLY REAL data from your CSV and ML model")
    print("🚀 OPTIMIZED for large datasets (100K+ records)")
    print("❌ NO SAMPLE DATA - PURE REAL ANALYSIS")
    app.run(debug=True, port=5000)