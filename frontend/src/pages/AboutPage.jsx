import React from 'react';
import { Info, Code2, Database, Cpu, Heart, CheckCircle2 } from 'lucide-react';
import SVMExplainer from '../components/SVMExplainer';

export default function AboutPage() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Header */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
          <Info size={26} color="var(--primary)" />
          <h1 style={{ fontSize: '1.85rem' }}>About the Heart Disease SVM Project</h1>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
          Academic Project in Machine Learning and Healthcare Predictive Analytics.
        </p>
      </div>

      {/* Project Overview Card */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <Heart size={20} color="var(--accent-red)" />
            Project Objectives & Problem Statement
          </h3>
        </div>
        <p style={{ fontSize: '0.95rem', color: '#334155', lineHeight: 1.6, marginBottom: '1rem' }}>
          Cardiovascular diseases (CVDs) remain the leading cause of global mortality. Early detection of asymptomatic 
          or early-stage coronary artery disease can substantially decrease mortality rates. This project engineers an 
          end-to-end Machine Learning pipeline utilizing <strong>Support Vector Machines (SVM)</strong> to classify 
          and score heart disease risk based on routine clinical observations and stress testing indicators.
        </p>
        
        <div className="grid-2">
          <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
            <h4 style={{ fontSize: '0.95rem', marginBottom: '0.5rem', color: '#0f172a' }}>🎯 Core Academic Objectives:</h4>
            <ul style={{ paddingLeft: '1.25rem', fontSize: '0.85rem', color: '#475569', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
              <li>Implement a leak-free ML preprocessing pipeline using <code>StandardScaler</code> and <code>ColumnTransformer</code>.</li>
              <li>Train a Support Vector Classifier (SVC) and tune hyperparameters using 5-fold cross-validation.</li>
              <li>Evaluate model using academic metrics: Accuracy, Recall, Precision, Specificity, F1-Score, and ROC-AUC.</li>
              <li>Expose a production-style REST API with FastAPI and an interactive clinical dashboard in React.</li>
              <li>Provide an ML experimentation laboratory using Streamlit.</li>
            </ul>
          </div>

          <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
            <h4 style={{ fontSize: '0.95rem', marginBottom: '0.5rem', color: '#0f172a' }}>🛠️ Engineering Principles:</h4>
            <ul style={{ paddingLeft: '1.25rem', fontSize: '0.85rem', color: '#475569', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
              <li><strong>Zero Fake Data:</strong> Trained on the real Cleveland UCI Heart Disease dataset.</li>
              <li><strong>No Hardcoding:</strong> UI dynamically reads actual model evaluation JSON artifacts.</li>
              <li><strong>Separation of Concerns:</strong> Clean decoupled monorepo architecture (FastAPI + React + Streamlit).</li>
              <li><strong>Auditing:</strong> SQLite logging for all prediction requests.</li>
            </ul>
          </div>
        </div>
      </div>

      {/* Tech Stack Matrix */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <Code2 size={20} color="var(--primary)" />
            Technology Stack & Libraries
          </h3>
        </div>

        <div className="grid-3">
          <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
            <h4 style={{ color: 'var(--primary)', fontSize: '0.95rem', marginBottom: '0.5rem' }}>🐍 ML & Core</h4>
            <ul style={{ fontSize: '0.85rem', color: '#475569', paddingLeft: '1.2rem', lineHeight: 1.6 }}>
              <li>Python 3.11</li>
              <li>Scikit-learn (SVC, GridSearchCV)</li>
              <li>Pandas & NumPy</li>
              <li>Joblib (Artifact Serialization)</li>
              <li>Matplotlib & Seaborn</li>
            </ul>
          </div>

          <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
            <h4 style={{ color: 'var(--secondary)', fontSize: '0.95rem', marginBottom: '0.5rem' }}>⚡ Backend & API</h4>
            <ul style={{ fontSize: '0.85rem', color: '#475569', paddingLeft: '1.2rem', lineHeight: 1.6 }}>
              <li>FastAPI</li>
              <li>Uvicorn (ASGI Server)</li>
              <li>Pydantic v2 (Input Validation)</li>
              <li>SQLAlchemy (ORM)</li>
              <li>SQLite Database</li>
            </ul>
          </div>

          <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
            <h4 style={{ color: 'var(--accent-red)', fontSize: '0.95rem', marginBottom: '0.5rem' }}>⚛️ Frontend & UI</h4>
            <ul style={{ fontSize: '0.85rem', color: '#475569', paddingLeft: '1.2rem', lineHeight: 1.6 }}>
              <li>React 18 & Vite</li>
              <li>React Router v6</li>
              <li>Axios HTTP Client</li>
              <li>Recharts (ROC & Bar Charts)</li>
              <li>Streamlit (ML Analytics Lab)</li>
            </ul>
          </div>
        </div>
      </div>

      {/* SVM Explainer Component */}
      <SVMExplainer />
    </div>
  );
}
