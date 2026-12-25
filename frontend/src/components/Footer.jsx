import React from 'react';
import { HeartPulse, Cpu, Terminal } from 'lucide-react';

export default function Footer() {
  return (
    <footer style={{
      background: '#ffffff',
      borderTop: '1px solid var(--border-color)',
      marginTop: 'auto',
      padding: '2rem 1.5rem 1.5rem'
    }}>
      <div style={{
        maxWidth: '1280px',
        margin: '0 auto',
        display: 'flex',
        flexDirection: 'column',
        gap: '1.25rem'
      }}>
        <div style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '1rem'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <HeartPulse size={20} color="var(--primary)" />
            <span style={{ fontWeight: 700, fontSize: '0.95rem' }}>CardioSVM System</span>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>| Machine Learning Predictive Analytics</span>
          </div>

          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <span className="badge badge-primary">SVM (RBF Kernel)</span>
            <span className="badge badge-primary">FastAPI Backend</span>
            <span className="badge badge-primary">React + Vite</span>
            <span className="badge badge-primary">SQLite DB</span>
            <span className="badge badge-primary">Streamlit Lab</span>
          </div>
        </div>

        <div style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontSize: '0.78rem',
          color: 'var(--text-muted)',
          borderTop: '1px solid var(--border-color)',
          paddingTop: '1rem',
          flexWrap: 'wrap',
          gap: '0.5rem'
        }}>
          <div>© 2026 Heart Disease Prediction using SVM. All rights reserved.</div>
          <div>FastAPI Docs: <a href="http://localhost:8000/docs" target="_blank" rel="noreferrer">Swagger UI</a> | <a href="http://localhost:8000/redoc" target="_blank" rel="noreferrer">ReDoc</a></div>
        </div>
      </div>
    </footer>
  );
}
