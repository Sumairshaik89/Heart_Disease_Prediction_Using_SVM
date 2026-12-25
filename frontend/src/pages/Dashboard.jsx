import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { 
  HeartPulse, Activity, Cpu, Database, Award, 
  ArrowRight, ShieldCheck, Zap, Layers, RefreshCw, AlertCircle
} from 'lucide-react';
import MetricCard from '../components/MetricCard';
import SVMExplainer from '../components/SVMExplainer';
import { api } from '../services/api';

export default function Dashboard() {
  const [modelInfo, setModelInfo] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchDashboardData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [mInfo, mMetrics, dInfo, hist] = await Promise.allSettled([
        api.getModelInfo(),
        api.getModelMetrics(),
        api.getDatasetInfo(),
        api.getPredictionHistory(5, 0)
      ]);

      if (mInfo.status === 'fulfilled') setModelInfo(mInfo.value);
      if (mMetrics.status === 'fulfilled') setMetrics(mMetrics.value);
      if (dInfo.status === 'fulfilled') setDatasetInfo(dInfo.value);
      if (hist.status === 'fulfilled') setHistory(hist.value);
    } catch (err) {
      setError(err.message || 'Error loading dashboard data');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDashboardData();
  }, []);

  const accuracy = metrics?.metrics?.accuracy ? `${(metrics.metrics.accuracy * 100).toFixed(1)}%` : '—';
  const recall = metrics?.metrics?.recall ? `${(metrics.metrics.recall * 100).toFixed(1)}%` : '—';
  const precision = metrics?.metrics?.precision ? `${(metrics.metrics.precision * 100).toFixed(1)}%` : '—';
  const f1 = metrics?.metrics?.f1_score ? `${(metrics.metrics.f1_score * 100).toFixed(1)}%` : '—';
  const roc_auc = metrics?.metrics?.roc_auc ? `${(metrics.metrics.roc_auc * 100).toFixed(1)}%` : '—';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Hero Banner */}
      <div style={{
        background: 'linear-gradient(135deg, #0f172a 0%, #1e293b 100%)',
        color: '#ffffff',
        borderRadius: 'var(--radius-lg)',
        padding: '2.5rem 2rem',
        boxShadow: 'var(--shadow-lg)',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: '1.5rem',
        position: 'relative',
        overflow: 'hidden'
      }}>
        <div style={{ maxWidth: '680px', zIndex: 1 }}>
          <div style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.5rem',
            background: 'rgba(2, 132, 199, 0.2)',
            border: '1px solid rgba(56, 189, 248, 0.3)',
            padding: '0.25rem 0.75rem',
            borderRadius: '999px',
            fontSize: '0.8rem',
            fontWeight: 600,
            color: '#38bdf8',
            marginBottom: '1rem'
          }}>
            <Cpu size={14} /> Production-Style SVM Predictive Architecture
          </div>
          <h1 style={{ fontSize: '2.25rem', color: '#ffffff', marginBottom: '0.75rem', lineHeight: 1.2 }}>
            Heart Disease Prediction System using Support Vector Machine
          </h1>
          <p style={{ color: '#94a3b8', fontSize: '1rem', lineHeight: 1.5, marginBottom: '1.5rem' }}>
            A rigorous clinical decision support platform executing leak-free feature scaling, hyperparameter-tuned 
            radial basis function (RBF) SVM classification, and multi-metric performance validation.
          </p>
          <div style={{ display: 'flex', gap: '0.85rem', flexWrap: 'wrap' }}>
            <Link to="/predict" className="btn btn-primary" style={{ padding: '0.75rem 1.5rem' }}>
              <HeartPulse size={18} /> Run Patient Prediction
            </Link>
            <Link to="/model" className="btn btn-secondary" style={{ background: 'rgba(255,255,255,0.1)', color: '#fff', border: '1px solid rgba(255,255,255,0.2)' }}>
              <Cpu size={18} /> Model Performance
            </Link>
            <a 
              href="http://localhost:8501" 
              target="_blank" 
              rel="noreferrer" 
              className="btn btn-secondary" 
              style={{ background: 'rgba(255,255,255,0.05)', color: '#94a3b8', border: '1px solid rgba(255,255,255,0.1)' }}
            >
              Streamlit Analytics Lab ↗
            </a>
          </div>
        </div>

        <div style={{
          background: 'rgba(255, 255, 255, 0.05)',
          border: '1px solid rgba(255, 255, 255, 0.1)',
          borderRadius: 'var(--radius-md)',
          padding: '1.5rem',
          minWidth: '260px'
        }}>
          <div style={{ fontSize: '0.8rem', color: '#94a3b8', textTransform: 'uppercase', marginBottom: '0.5rem' }}>
            SVM Status
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '1rem' }}>
            <div style={{ width: '12px', height: '12px', borderRadius: '50%', background: '#22c55e', boxShadow: '0 0 10px #22c55e' }} />
            <span style={{ fontSize: '1.1rem', fontWeight: 700 }}>Trained & Active</span>
          </div>
          <div style={{ fontSize: '0.85rem', color: '#cbd5e1', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
            <div>Kernel: <strong>{modelInfo?.kernel || 'RBF (Radial Basis)'}</strong></div>
            <div>Features: <strong>{modelInfo?.features_count || 13} Parameters</strong></div>
            <div>Regularization: <strong>C = {modelInfo?.hyperparameters?.C || 1.0}</strong></div>
          </div>
        </div>
      </div>

      {/* Primary Metrics Row */}
      <div className="grid-4">
        <MetricCard
          title="Test Accuracy"
          value={accuracy}
          subtitle="Evaluated on held-out test split"
          icon={Award}
          color="primary"
          badge="Verified"
          badgeType="success"
        />
        <MetricCard
          title="Sensitivity / Recall"
          value={recall}
          subtitle="True Positive Detection Rate"
          icon={HeartPulse}
          color="green"
          badge="Clinical Priority"
          badgeType="primary"
        />
        <MetricCard
          title="F1-Score (Harmonic)"
          value={f1}
          subtitle="Precision-Recall Balance"
          icon={Activity}
          color="amber"
        />
        <MetricCard
          title="Patient Dataset Records"
          value={datasetInfo?.total_records || '303'}
          subtitle={`${datasetInfo?.total_features || 13} verified clinical variables`}
          icon={Database}
          color="purple"
        />
      </div>

      {/* Secondary Detailed Cards */}
      <div className="grid-2">
        {/* Model Architecture Summary */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Cpu size={20} color="var(--primary)" />
              Support Vector Machine Architecture
            </h3>
            <Link to="/model" style={{ fontSize: '0.85rem', fontWeight: 600 }}>
              Full Metrics ↗
            </Link>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <p style={{ fontSize: '0.9rem', color: 'var(--text-muted)' }}>
              The model utilizes a maximum-margin separating hyperplane to distinguish cardiovascular risk profiles.
            </p>

            <div style={{ background: '#f8fafc', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
              <div className="grid-2" style={{ gap: '0.75rem' }}>
                <div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Precision:</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700 }}>{precision}</div>
                </div>
                <div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Specificity (TNR):</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700 }}>
                    {metrics?.metrics?.specificity ? `${(metrics.metrics.specificity * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>ROC AUC Score:</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700 }}>{roc_auc}</div>
                </div>
                <div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Cross-Val F1 (5-Fold):</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700 }}>
                    {metrics?.metrics?.cv_score_mean ? `${(metrics.metrics.cv_score_mean * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.5rem' }}>
              <span className="badge badge-primary">StandardScaler Pipeline</span>
              <span className="badge badge-primary">Stratified Split 80/20</span>
              <span className="badge badge-primary">Convex Optimization</span>
            </div>
          </div>
        </div>

        {/* Recent Inference History Preview */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Activity size={20} color="var(--secondary)" />
              Recent Prediction Audits
            </h3>
            <Link to="/history" style={{ fontSize: '0.85rem', fontWeight: 600 }}>
              View All ({history.length}) ↗
            </Link>
          </div>

          {history && history.length > 0 ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              {history.slice(0, 4).map((item) => {
                const isDis = item.prediction === 1;
                return (
                  <div key={item.id} style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '0.65rem 0.85rem',
                    background: '#f8fafc',
                    borderRadius: '6px',
                    border: '1px solid var(--border-color)',
                    fontSize: '0.85rem'
                  }}>
                    <div>
                      <div style={{ fontWeight: 600, color: isDis ? 'var(--accent-red)' : 'var(--accent-green)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                        <span>👤 {item.patient_name || 'Anonymous Patient'}</span>
                        <span style={{ fontSize: '0.75rem', fontWeight: 500, color: 'var(--text-muted)' }}>— {item.label}</span>
                      </div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                        Age: {item.input_data?.age || '—'} | BP: {item.input_data?.trestbps || '—'} mm Hg | Chol: {item.input_data?.chol || '—'} mg/dl
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <span className={`badge ${isDis ? 'badge-danger' : 'badge-success'}`}>
                        {item.confidence_percentage ? `${item.confidence_percentage}%` : `${item.risk_level}`}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div style={{ padding: '2rem 1rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              No prediction records logged yet. Run a prediction to see history.
            </div>
          )}
        </div>
      </div>

      {/* SVM Academic Explainer Component */}
      <SVMExplainer />
    </div>
  );
}
