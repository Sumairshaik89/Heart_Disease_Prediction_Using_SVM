import React, { useState, useEffect } from 'react';
import { 
  Cpu, Award, CheckCircle2, TrendingUp, AlertTriangle, 
  HelpCircle, RefreshCw, BarChart2, Layers
} from 'lucide-react';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, 
  Tooltip, ResponsiveContainer, ReferenceLine 
} from 'recharts';
import MetricCard from '../components/MetricCard';
import SVMExplainer from '../components/SVMExplainer';
import { api } from '../services/api';

export default function ModelPerformance() {
  const [metricsData, setMetricsData] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchPerformance = async () => {
    setLoading(true);
    setError(null);
    try {
      const [mRes, infoRes] = await Promise.all([
        api.getModelMetrics(),
        api.getModelInfo()
      ]);
      setMetricsData(mRes);
      setModelInfo(infoRes);
    } catch (err) {
      setError(err.message || 'Error loading model metrics.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchPerformance();
  }, []);

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '4rem 1rem' }}>
        <RefreshCw size={36} className="spin" color="var(--primary)" />
        <p style={{ marginTop: '1rem', color: 'var(--text-muted)' }}>Loading verified SVM performance metrics...</p>
      </div>
    );
  }

  const m = metricsData?.metrics || {};
  const cm = metricsData?.confusion_matrix || {};
  const cr = metricsData?.classification_report || {};
  const rocPoints = metricsData?.roc_curve || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
            <Cpu size={26} color="var(--primary)" />
            <h1 style={{ fontSize: '1.85rem' }}>SVM Model Performance & Academic Validation</h1>
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
            Empirical evaluation results calculated on held-out test data (never seen during training or hyperparameter tuning).
          </p>
        </div>

        <button onClick={fetchPerformance} className="btn btn-secondary" style={{ fontSize: '0.85rem' }}>
          <RefreshCw size={16} /> Refresh Metrics
        </button>
      </div>

      {/* Metrics Row */}
      <div className="grid-4">
        <MetricCard
          title="Test Accuracy"
          value={m.accuracy ? `${(m.accuracy * 100).toFixed(2)}%` : '—'}
          subtitle="Held-out test split (20%)"
          color="primary"
          badge="Verified"
          badgeType="success"
        />
        <MetricCard
          title="Sensitivity / Recall"
          value={m.recall ? `${(m.recall * 100).toFixed(2)}%` : '—'}
          subtitle="True positive detection"
          color="green"
          badge="TP / (TP + FN)"
          badgeType="primary"
        />
        <MetricCard
          title="Specificity (TNR)"
          value={m.specificity ? `${(m.specificity * 100).toFixed(2)}%` : '—'}
          subtitle="True negative detection"
          color="purple"
          badge="TN / (TN + FP)"
          badgeType="primary"
        />
        <MetricCard
          title="F1-Score"
          value={m.f1_score ? `${(m.f1_score * 100).toFixed(2)}%` : '—'}
          subtitle="Harmonic precision/recall"
          color="amber"
          badge="Balanced"
          badgeType="warning"
        />
      </div>

      {/* Confusion Matrix and Classification Report */}
      <div className="grid-2">
        {/* Confusion Matrix */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Layers size={20} color="var(--primary)" />
              Test Confusion Matrix (2x2)
            </h3>
            <span className="badge badge-primary">Total Tested: {cm.total_tested || 0}</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(2, 1fr)',
              gap: '0.75rem',
              textAlign: 'center'
            }}>
              {/* TN */}
              <div style={{
                background: '#ecfdf5',
                border: '2px solid #a7f3d0',
                borderRadius: '8px',
                padding: '1.25rem 1rem'
              }}>
                <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#047857', textTransform: 'uppercase' }}>
                  True Negatives (TN)
                </div>
                <div style={{ fontSize: '2rem', fontWeight: 800, color: '#065f46', margin: '0.25rem 0' }}>
                  {cm.true_negatives ?? 0}
                </div>
                <div style={{ fontSize: '0.75rem', color: '#047857' }}>
                  Correctly identified healthy patients
                </div>
              </div>

              {/* FP */}
              <div style={{
                background: '#fff1f2',
                border: '2px solid #fecdd3',
                borderRadius: '8px',
                padding: '1.25rem 1rem'
              }}>
                <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#be123c', textTransform: 'uppercase' }}>
                  False Positives (FP)
                </div>
                <div style={{ fontSize: '2rem', fontWeight: 800, color: '#9f1239', margin: '0.25rem 0' }}>
                  {cm.false_positives ?? 0}
                </div>
                <div style={{ fontSize: '0.75rem', color: '#be123c' }}>
                  Type I Error (False alarms)
                </div>
              </div>

              {/* FN */}
              <div style={{
                background: '#fff7ed',
                border: '2px solid #fed7aa',
                borderRadius: '8px',
                padding: '1.25rem 1rem'
              }}>
                <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#c2410c', textTransform: 'uppercase' }}>
                  False Negatives (FN)
                </div>
                <div style={{ fontSize: '2rem', fontWeight: 800, color: '#9a3412', margin: '0.25rem 0' }}>
                  {cm.false_negatives ?? 0}
                </div>
                <div style={{ fontSize: '0.75rem', color: '#c2410c' }}>
                  Type II Error (Missed disease)
                </div>
              </div>

              {/* TP */}
              <div style={{
                background: '#eff6ff',
                border: '2px solid #bfdbfe',
                borderRadius: '8px',
                padding: '1.25rem 1rem'
              }}>
                <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#1d4ed8', textTransform: 'uppercase' }}>
                  True Positives (TP)
                </div>
                <div style={{ fontSize: '2rem', fontWeight: 800, color: '#1e40af', margin: '0.25rem 0' }}>
                  {cm.true_positives ?? 0}
                </div>
                <div style={{ fontSize: '0.75rem', color: '#1d4ed8' }}>
                  Correctly detected heart disease
                </div>
              </div>
            </div>

            <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: 1.45 }}>
              <strong>Clinical Interpretation:</strong> In cardiac predictive screening, minimizing 
              <strong> False Negatives (FN = {cm.false_negatives})</strong> is critical because failing to detect coronary disease 
              poses severe patient risk.
            </div>
          </div>
        </div>

        {/* Classification Report Table */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Award size={20} color="var(--secondary)" />
              Per-Class Classification Report
            </h3>
          </div>

          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.875rem' }}>
              <thead>
                <tr style={{ borderBottom: '2px solid var(--border-color)', textAlign: 'left', background: '#f8fafc' }}>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Class</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Precision</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Recall</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>F1-Score</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Support</th>
                </tr>
              </thead>
              <tbody>
                <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
                  <td style={{ padding: '0.65rem 0.75rem', fontWeight: 600 }}>0 (Healthy / Low Risk)</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.class_0_no_disease?.precision * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.class_0_no_disease?.recall * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.class_0_no_disease?.f1_score * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{cr.class_0_no_disease?.support || '—'}</td>
                </tr>
                <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
                  <td style={{ padding: '0.65rem 0.75rem', fontWeight: 600, color: 'var(--accent-red)' }}>1 (Heart Disease)</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.class_1_disease?.precision * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.class_1_disease?.recall * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.class_1_disease?.f1_score * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{cr.class_1_disease?.support || '—'}</td>
                </tr>
                <tr style={{ borderBottom: '1px solid var(--border-color)', background: '#f8fafc', fontWeight: 700 }}>
                  <td style={{ padding: '0.65rem 0.75rem' }}>Macro Average</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.macro_avg?.precision * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.macro_avg?.recall * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.macro_avg?.f1_score * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>—</td>
                </tr>
                <tr style={{ background: '#f8fafc', fontWeight: 700 }}>
                  <td style={{ padding: '0.65rem 0.75rem' }}>Weighted Average</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.weighted_avg?.precision * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.weighted_avg?.recall * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{(cr.weighted_avg?.f1_score * 100 || 0).toFixed(1)}%</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{cm.total_tested || '—'}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* ROC Curve Chart */}
      {rocPoints && rocPoints.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <TrendingUp size={20} color="var(--primary)" />
              Receiver Operating Characteristic (ROC Curve)
            </h3>
            <span className="badge badge-primary">ROC AUC: {m.roc_auc ? (m.roc_auc * 100).toFixed(2) + '%' : 'N/A'}</span>
          </div>

          <div style={{ height: '320px', width: '100%', marginTop: '1rem' }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocPoints} margin={{ top: 10, right: 30, left: 10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis 
                  dataKey="fpr" 
                  type="number" 
                  domain={[0, 1]} 
                  label={{ value: 'False Positive Rate (1 - Specificity)', position: 'insideBottom', offset: -10 }} 
                />
                <YAxis 
                  dataKey="tpr" 
                  type="number" 
                  domain={[0, 1]} 
                  label={{ value: 'True Positive Rate (Sensitivity)', angle: -90, position: 'insideLeft' }} 
                />
                <Tooltip 
                  formatter={(value, name) => [value, name === 'tpr' ? 'Sensitivity (TPR)' : name]}
                  labelFormatter={(label) => `FPR: ${label}`}
                />
                <ReferenceLine stroke="#94a3b8" strokeDasharray="4 4" segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} />
                <Line type="monotone" dataKey="tpr" stroke="#0284c7" strokeWidth={3} dot={{ r: 3 }} name="SVM Model (RBF)" />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.5rem', textAlign: 'center' }}>
            The ROC curve demonstrates classifier discrimination capacity. Higher area under the curve (AUC &gt; 0.85) indicates strong diagnostic separation.
          </div>
        </div>
      )}

      {/* SVM Explainer Component */}
      <SVMExplainer />
    </div>
  );
}
