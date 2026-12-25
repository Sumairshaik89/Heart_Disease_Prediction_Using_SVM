import React, { useState, useEffect } from 'react';
import { History, Trash2, RefreshCw, AlertCircle, CheckCircle2, AlertTriangle } from 'lucide-react';
import { api } from '../services/api';

export default function PredictionHistory() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getPredictionHistory(50, 0);
      setHistory(data);
    } catch (err) {
      setError(err.message || 'Error loading prediction history.');
    } finally {
      setLoading(false);
    }
  };

  const handleClear = async () => {
    if (window.confirm('Are you sure you want to clear demonstration prediction history?')) {
      try {
        await api.clearPredictionHistory();
        setHistory([]);
      } catch (err) {
        alert('Failed to clear history: ' + err.message);
      }
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
            <History size={26} color="var(--primary)" />
            <h1 style={{ fontSize: '1.85rem' }}>Prediction Audit & Inference History</h1>
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
            Persistent SQLite database log of clinical predictions with input snapshots and SVM outputs.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '0.5rem' }}>
          <button onClick={fetchHistory} className="btn btn-secondary" style={{ fontSize: '0.85rem' }}>
            <RefreshCw size={16} /> Refresh
          </button>
          {history.length > 0 && (
            <button onClick={handleClear} className="btn btn-danger" style={{ fontSize: '0.85rem' }}>
              <Trash2 size={16} /> Clear History
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="alert-box alert-danger">
          <AlertCircle size={20} />
          <div>{error}</div>
        </div>
      )}

      {/* History Table */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <History size={20} color="var(--primary)" />
            Logged Patient Evaluations ({history.length})
          </h3>
          <span className="badge badge-primary">SQLite Storage</span>
        </div>

        {loading ? (
          <div style={{ textAlign: 'center', padding: '3rem 1rem' }}>
            <RefreshCw size={30} className="spin" color="var(--primary)" />
            <p style={{ marginTop: '0.75rem', color: 'var(--text-muted)' }}>Loading history records...</p>
          </div>
        ) : history.length === 0 ? (
          <div style={{ textAlign: 'center', padding: '3rem 1rem', color: 'var(--text-muted)' }}>
            No prediction records found in the database. Test a patient on the Prediction page to log inferences.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.875rem' }}>
              <thead>
                <tr style={{ borderBottom: '2px solid var(--border-color)', textAlign: 'left', background: '#f8fafc' }}>
                  <th style={{ padding: '0.75rem' }}>ID</th>
                  <th style={{ padding: '0.75rem' }}>Patient Name</th>
                  <th style={{ padding: '0.75rem' }}>Timestamp</th>
                  <th style={{ padding: '0.75rem' }}>Clinical Parameters</th>
                  <th style={{ padding: '0.75rem' }}>Model / Kernel</th>
                  <th style={{ padding: '0.75rem' }}>Prediction Outcome</th>
                  <th style={{ padding: '0.75rem' }}>Certainty</th>
                  <th style={{ padding: '0.75rem' }}>Hyperplane Dist.</th>
                </tr>
              </thead>
              <tbody>
                {history.map((record) => {
                  const isDisease = record.prediction === 1;
                  const inp = record.input_data || {};
                  return (
                    <tr key={record.id} style={{ borderBottom: '1px solid var(--border-color)' }}>
                      <td style={{ padding: '0.75rem', fontWeight: 700 }}>#{record.id}</td>
                      <td style={{ padding: '0.75rem', fontWeight: 600, color: '#0f172a' }}>
                        👤 {record.patient_name || 'Anonymous Patient'}
                      </td>
                      <td style={{ padding: '0.75rem', color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                        {record.timestamp ? new Date(record.timestamp).toLocaleString() : '—'}
                      </td>
                      <td style={{ padding: '0.75rem' }}>
                        <div style={{ fontSize: '0.82rem' }}>
                          <strong>Age:</strong> {inp.age || '—'} ({inp.sex === 1 ? 'M' : 'F'}) | <strong>BP:</strong> {inp.trestbps || '—'} | <strong>Chol:</strong> {inp.chol || '—'}
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                          CP: {inp.cp} | MaxHR: {inp.thalach} | Oldpeak: {inp.oldpeak} | Thal: {inp.thal}
                        </div>
                      </td>
                      <td style={{ padding: '0.75rem', fontSize: '0.8rem' }}>
                        <div>SVM</div>
                        <span style={{ color: 'var(--text-muted)' }}>({record.kernel || 'rbf'})</span>
                      </td>
                      <td style={{ padding: '0.75rem' }}>
                        <span className={`badge ${isDisease ? 'badge-danger' : 'badge-success'}`}>
                          {isDisease ? 'Elevated Risk' : 'Low Risk'}
                        </span>
                      </td>
                      <td style={{ padding: '0.75rem', fontWeight: 700 }}>
                        {record.confidence_percentage ? `${record.confidence_percentage}%` : '—'}
                      </td>
                      <td style={{ padding: '0.75rem', fontFamily: 'monospace' }}>
                        {record.distance_to_hyperplane !== null && record.distance_to_hyperplane !== undefined
                          ? (record.distance_to_hyperplane > 0 ? `+${record.distance_to_hyperplane}` : record.distance_to_hyperplane)
                          : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
