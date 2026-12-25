import React from 'react';
import { AlertTriangle, CheckCircle2, Cpu, Heart, Activity, ArrowRight } from 'lucide-react';

export default function PredictionResult({ result, onReset }) {
  if (!result) return null;

  const isDisease = result.prediction === 1;
  const riskLevel = result.risk_level || (isDisease ? 'High Risk' : 'Low Risk');
  const confidence = result.confidence_percentage ?? (result.probability ? (result.probability * 100).toFixed(1) : '—');
  const distance = result.distance_to_hyperplane;

  return (
    <div className="card" style={{
      borderTop: `6px solid ${isDisease ? 'var(--accent-red)' : 'var(--accent-green)'}`,
      padding: '2rem 1.75rem',
      animation: 'fadeIn 0.3s ease-in'
    }}>
      {/* Header Banner */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '1rem',
        marginBottom: '1.5rem',
        paddingBottom: '1.25rem',
        borderBottom: '1px solid var(--border-color)'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <div style={{
            width: '54px',
            height: '54px',
            borderRadius: '12px',
            background: isDisease ? 'var(--accent-red-light)' : 'var(--accent-green-light)',
            color: isDisease ? 'var(--accent-red)' : 'var(--accent-green)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
          }}>
            {isDisease ? <AlertTriangle size={30} /> : <CheckCircle2 size={30} />}
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.35rem' }}>
              <span className={`badge ${isDisease ? 'badge-danger' : 'badge-success'}`}>
                {riskLevel} Profile
              </span>
              {result.patient_name && (
                <span className="badge badge-primary" style={{ textTransform: 'none', fontSize: '0.8rem', padding: '0.25rem 0.65rem' }}>
                  👤 Patient: <strong>{result.patient_name}</strong>
                </span>
              )}
            </div>
            <h2 style={{ fontSize: '1.5rem', color: isDisease ? '#991b1b' : '#166534', margin: 0 }}>
              {result.label}
            </h2>
          </div>
        </div>

        {onReset && (
          <button onClick={onReset} className="btn btn-secondary" style={{ fontSize: '0.85rem' }}>
            Test Another Patient
          </button>
        )}
      </div>

      {/* Model Diagnostic Metrics Grid */}
      <div className="grid-3" style={{ marginBottom: '1.5rem' }}>
        <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
          <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            SVM Model Certainty
          </div>
          <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#0f172a', margin: '0.2rem 0' }}>
            {confidence}%
          </div>
          <div style={{
            height: '6px',
            width: '100%',
            background: '#e2e8f0',
            borderRadius: '999px',
            overflow: 'hidden',
            marginTop: '0.4rem'
          }}>
            <div style={{
              height: '100%',
              width: `${confidence}%`,
              background: isDisease ? 'var(--accent-red)' : 'var(--accent-green)',
              borderRadius: '999px'
            }} />
          </div>
        </div>

        <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
          <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Hyperplane Margin Distance
          </div>
          <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#0f172a', margin: '0.2rem 0' }}>
            {distance !== null && distance !== undefined ? `${distance > 0 ? '+' : ''}${distance}` : '—'}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            {distance > 0 ? 'Boundary side: Class 1 (Disease)' : 'Boundary side: Class 0 (Healthy)'}
          </div>
        </div>

        <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
          <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Model Architecture
          </div>
          <div style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--primary)', margin: '0.35rem 0' }}>
            {result.model_type || 'Support Vector Classifier'}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            Kernel: <strong>{result.kernel || 'RBF (Radial Basis)'}</strong>
          </div>
        </div>
      </div>

      {/* Clinical Risk Factors Breakdown */}
      {result.risk_factors_detected && result.risk_factors_detected.length > 0 && (
        <div style={{ marginBottom: '1.5rem' }}>
          <h4 style={{ fontSize: '1rem', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Activity size={18} color="var(--accent-red)" />
            Identified Clinical Risk Factors ({result.risk_factors_detected.length})
          </h4>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            {result.risk_factors_detected.map((rf, idx) => (
              <div key={idx} style={{
                background: '#fff1f2',
                borderLeft: '4px solid var(--accent-red)',
                padding: '0.65rem 1rem',
                borderRadius: '4px',
                fontSize: '0.875rem'
              }}>
                <strong style={{ color: '#9f1239' }}>{rf.factor}:</strong>{' '}
                <span style={{ color: '#881337' }}>{rf.detail}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Input Features Summary Pills */}
      {result.input_features && (
        <div>
          <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '0.5rem', textTransform: 'uppercase' }}>
            Patient Parameters Scored:
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
            {Object.entries(result.input_features).map(([key, val]) => (
              <span key={key} style={{
                background: '#f1f5f9',
                border: '1px solid #e2e8f0',
                borderRadius: '6px',
                padding: '0.2rem 0.6rem',
                fontSize: '0.75rem',
                color: '#334155'
              }}>
                <strong>{key}:</strong> {val}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
