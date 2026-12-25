import React, { useState, useEffect } from 'react';
import { Database, BarChart2, Layers, CheckCircle2, RefreshCw, Activity } from 'lucide-react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, 
  Tooltip, ResponsiveContainer, Cell 
} from 'recharts';
import MetricCard from '../components/MetricCard';
import { api } from '../services/api';

export default function DatasetAnalysis() {
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [featureAnalysis, setFeatureAnalysis] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchDatasetData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [dInfo, fAnalysis] = await Promise.all([
        api.getDatasetInfo(),
        api.getFeatureImportance()
      ]);
      setDatasetInfo(dInfo);
      setFeatureAnalysis(fAnalysis);
    } catch (err) {
      setError(err.message || 'Error loading dataset statistics.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDatasetData();
  }, []);

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '4rem 1rem' }}>
        <RefreshCw size={36} className="spin" color="var(--primary)" />
        <p style={{ marginTop: '1rem', color: 'var(--text-muted)' }}>Loading dataset analysis and correlation metrics...</p>
      </div>
    );
  }

  const features = featureAnalysis?.features || [];
  const topFeaturesData = features.slice(0, 8).map((f) => ({
    name: f.label.split('(')[0].trim(),
    correlation: Math.abs(f.target_correlation),
    rawCorr: f.target_correlation
  }));

  const targetDist = datasetInfo?.target_distribution || {};
  const healthyCount = targetDist['0'] || targetDist[0] || 0;
  const diseaseCount = targetDist['1'] || targetDist[1] || 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
            <Database size={26} color="var(--primary)" />
            <h1 style={{ fontSize: '1.85rem' }}>Dataset Distribution & Feature Analysis</h1>
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
            Cleveland Cardiovascular Clinical Benchmark: 13 physiological parameters with zero synthetic records.
          </p>
        </div>

        <button onClick={fetchDatasetData} className="btn btn-secondary" style={{ fontSize: '0.85rem' }}>
          <RefreshCw size={16} /> Refresh Data
        </button>
      </div>

      {/* Dataset Summary Cards */}
      <div className="grid-4">
        <MetricCard
          title="Total Sample Records"
          value={datasetInfo?.total_records || '303'}
          subtitle="Patient observations"
          color="primary"
          icon={Database}
        />
        <MetricCard
          title="Diagnostic Features"
          value={datasetInfo?.total_features || '13'}
          subtitle="5 numerical, 8 categorical"
          color="purple"
          icon={Layers}
        />
        <MetricCard
          title="Healthy Samples (Class 0)"
          value={healthyCount}
          subtitle={`${((healthyCount / (healthyCount + diseaseCount || 1)) * 100).toFixed(1)}% of dataset`}
          color="green"
          icon={CheckCircle2}
        />
        <MetricCard
          title="Disease Samples (Class 1)"
          value={diseaseCount}
          subtitle={`${((diseaseCount / (healthyCount + diseaseCount || 1)) * 100).toFixed(1)}% of dataset`}
          color="red"
          icon={Activity}
        />
      </div>

      {/* Feature Importance Chart */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <BarChart2 size={20} color="var(--primary)" />
            Top Clinical Features Correlated with Heart Disease
          </h3>
          <span className="badge badge-primary">Absolute Pearson Correlation (|r|)</span>
        </div>

        <div style={{ height: '320px', width: '100%', marginTop: '1rem' }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={topFeaturesData} margin={{ top: 10, right: 20, left: 10, bottom: 40 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis 
                dataKey="name" 
                angle={-25} 
                textAnchor="end" 
                interval={0} 
                tick={{ fontSize: 12 }} 
              />
              <YAxis domain={[0, 0.6]} label={{ value: '| Correlation |', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(val, name, item) => [item.payload.rawCorr, 'Correlation with Disease (r)']} />
              <Bar dataKey="correlation" fill="#0284c7" radius={[4, 4, 0, 0]}>
                {topFeaturesData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={index < 3 ? '#0369a1' : '#38bdf8'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Complete Feature Analysis Table */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <Layers size={20} color="var(--secondary)" />
            Comprehensive Clinical Feature Rationale & Statistical Ranking
          </h3>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.875rem' }}>
            <thead>
              <tr style={{ borderBottom: '2px solid var(--border-color)', textAlign: 'left', background: '#f8fafc' }}>
                <th style={{ padding: '0.65rem 0.75rem' }}>Feature</th>
                <th style={{ padding: '0.65rem 0.75rem' }}>Type</th>
                <th style={{ padding: '0.65rem 0.75rem' }}>Correlation (r)</th>
                <th style={{ padding: '0.65rem 0.75rem' }}>ANOVA F-Score</th>
                <th style={{ padding: '0.65rem 0.75rem' }}>Mutual Info</th>
                <th style={{ padding: '0.65rem 0.75rem' }}>Clinical & Pathological Rationale</th>
              </tr>
            </thead>
            <tbody>
              {features.map((feat, idx) => (
                <tr key={feat.name} style={{ borderBottom: '1px solid var(--border-color)', background: idx % 2 === 0 ? '#fff' : '#fafafa' }}>
                  <td style={{ padding: '0.65rem 0.75rem', fontWeight: 600 }}>
                    <div>{feat.label}</div>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>({feat.name})</span>
                  </td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>
                    <span className="badge badge-primary">{feat.type}</span>
                  </td>
                  <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700, color: feat.target_correlation > 0 ? 'var(--accent-red)' : 'var(--primary)' }}>
                    {feat.target_correlation > 0 ? `+${feat.target_correlation}` : feat.target_correlation}
                  </td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{feat.f_score}</td>
                  <td style={{ padding: '0.65rem 0.75rem' }}>{feat.mutual_info}</td>
                  <td style={{ padding: '0.65rem 0.75rem', fontSize: '0.82rem', color: '#475569' }}>
                    {feat.clinical_significance}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
