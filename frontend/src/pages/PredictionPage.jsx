import React, { useState } from 'react';
import { 
  HeartPulse, User, Activity, Stethoscope, 
  FlaskConical, Sparkles, AlertCircle, ArrowRight, RotateCcw
} from 'lucide-react';
import PredictionResult from '../components/PredictionResult';
import { api } from '../services/api';

const PRESET_PATIENTS = {
  healthy: {
    label: 'Healthy Low-Risk Profile',
    data: {
      patient_name: 'Sarah Jenkins',
      age: 42,
      sex: 0,
      cp: 2, // non-anginal
      trestbps: 118,
      chol: 195,
      fbs: 0,
      restecg: 0,
      thalach: 168,
      exang: 0,
      oldpeak: 0.0,
      slope: 0, // upsloping
      ca: 0,
      thal: 1 // normal
    }
  },
  highRisk: {
    label: 'High-Risk Coronary Patient',
    data: {
      patient_name: 'Robert Vance',
      age: 63,
      sex: 1,
      cp: 0, // typical angina
      trestbps: 160,
      chol: 286,
      fbs: 1,
      restecg: 2,
      thalach: 108,
      exang: 1,
      oldpeak: 2.8,
      slope: 2, // downsloping
      ca: 2,
      thal: 3 // reversible defect
    }
  },
  moderate: {
    label: 'Borderline Risk Profile',
    data: {
      patient_name: 'David Miller',
      age: 56,
      sex: 1,
      cp: 1,
      trestbps: 138,
      chol: 245,
      fbs: 0,
      restecg: 1,
      thalach: 142,
      exang: 0,
      oldpeak: 1.2,
      slope: 1,
      ca: 1,
      thal: 2
    }
  }
};

export default function PredictionPage() {
  const [formData, setFormData] = useState(PRESET_PATIENTS.highRisk.data);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleInputChange = (field, value) => {
    setFormData((prev) => ({
      ...prev,
      [field]: field === 'patient_name' ? value : (parseFloat(value) || 0)
    }));
  };

  const loadPreset = (presetKey) => {
    setFormData(PRESET_PATIENTS[presetKey].data);
    setResult(null);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const response = await api.predictHeartDisease(formData);
      setResult(response);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(err.message || 'Prediction failed. Please check backend status.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Page Header */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
          <HeartPulse size={26} color="var(--primary)" />
          <h1 style={{ fontSize: '1.85rem' }}>Heart Disease Clinical Prediction</h1>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
          Enter patient diagnostic observations to compute SVM risk category, decision margin distance, and clinical factors.
        </p>
      </div>

      {/* Preset Profiles Selector for Viva / Demo */}
      <div className="card" style={{ background: '#f8fafc', padding: '1rem 1.25rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.75rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.875rem', fontWeight: 600, color: '#334155' }}>
            <Sparkles size={18} color="var(--primary)" />
            Quick Demo Presets:
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={() => loadPreset('healthy')}
              className="btn btn-secondary"
              style={{ fontSize: '0.8rem', padding: '0.4rem 0.8rem' }}
            >
              🟢 Healthy Profile
            </button>
            <button
              type="button"
              onClick={() => loadPreset('moderate')}
              className="btn btn-secondary"
              style={{ fontSize: '0.8rem', padding: '0.4rem 0.8rem' }}
            >
              🟡 Moderate Risk
            </button>
            <button
              type="button"
              onClick={() => loadPreset('highRisk')}
              className="btn btn-secondary"
              style={{ fontSize: '0.8rem', padding: '0.4rem 0.8rem' }}
            >
              🔴 High Risk Patient
            </button>
          </div>
        </div>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="alert-box alert-danger">
          <AlertCircle size={20} />
          <div>
            <strong>Prediction Error:</strong> {error}
          </div>
        </div>
      )}

      {/* Prediction Result Display */}
      {result && (
        <PredictionResult result={result} onReset={() => setResult(null)} />
      )}

      {/* Patient Input Form */}
      <form onSubmit={handleSubmit}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          
          {/* SECTION 1: Patient Information */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                <User size={20} color="var(--primary)" />
                1. Patient Demographics
              </h3>
            </div>
            <div className="grid-2">
              <div className="form-group" style={{ gridColumn: 'span 2' }}>
                <label className="form-label">
                  Patient Full Name / Record ID
                </label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Robert Vance or PT-8402"
                  className="form-input"
                  value={formData.patient_name || ''}
                  onChange={(e) => handleInputChange('patient_name', e.target.value)}
                />
                <div className="form-hint">Identifier to associate with this clinical inference record</div>
              </div>

              <div className="form-group">
                <label className="form-label">
                  Age <span className="unit">(years)</span>
                </label>
                <input
                  type="number"
                  min="18"
                  max="100"
                  required
                  className="form-input"
                  value={formData.age}
                  onChange={(e) => handleInputChange('age', e.target.value)}
                />
                <div className="form-hint">Patient age in years (Range: 18 - 100)</div>
              </div>

              <div className="form-group">
                <label className="form-label">Biological Sex</label>
                <select
                  className="form-select"
                  value={formData.sex}
                  onChange={(e) => handleInputChange('sex', e.target.value)}
                >
                  <option value={1}>Male (1)</option>
                  <option value={0}>Female (0)</option>
                </select>
                <div className="form-hint">Biological gender assigned at birth</div>
              </div>
            </div>
          </div>

          {/* SECTION 2: Cardiovascular Parameters */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                <Activity size={20} color="var(--secondary)" />
                2. Cardiovascular Parameters
              </h3>
            </div>
            <div className="grid-3">
              <div className="form-group">
                <label className="form-label">
                  Resting Blood Pressure <span className="unit">(mm Hg)</span>
                </label>
                <input
                  type="number"
                  min="80"
                  max="240"
                  required
                  className="form-input"
                  value={formData.trestbps}
                  onChange={(e) => handleInputChange('trestbps', e.target.value)}
                />
                <div className="form-hint">Normal: &lt;120 | Hypertensive: &ge;130</div>
              </div>

              <div className="form-group">
                <label className="form-label">
                  Serum Cholesterol <span className="unit">(mg/dl)</span>
                </label>
                <input
                  type="number"
                  min="100"
                  max="600"
                  required
                  className="form-input"
                  value={formData.chol}
                  onChange={(e) => handleInputChange('chol', e.target.value)}
                />
                <div className="form-hint">Desirable: &lt;200 | Elevated: &ge;240</div>
              </div>

              <div className="form-group">
                <label className="form-label">
                  Max Heart Rate Achieved <span className="unit">(bpm)</span>
                </label>
                <input
                  type="number"
                  min="60"
                  max="220"
                  required
                  className="form-input"
                  value={formData.thalach}
                  onChange={(e) => handleInputChange('thalach', e.target.value)}
                />
                <div className="form-hint">Peak exercise heart rate (thalach)</div>
              </div>

              <div className="form-group">
                <label className="form-label">Fasting Blood Sugar &gt; 120 mg/dl</label>
                <select
                  className="form-select"
                  value={formData.fbs}
                  onChange={(e) => handleInputChange('fbs', e.target.value)}
                >
                  <option value={0}>False (&le; 120 mg/dl)</option>
                  <option value={1}>True (&gt; 120 mg/dl - Diabetic indicator)</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">Resting Electrocardiogram (ECG)</label>
                <select
                  className="form-select"
                  value={formData.restecg}
                  onChange={(e) => handleInputChange('restecg', e.target.value)}
                >
                  <option value={0}>0: Normal</option>
                  <option value={1}>1: ST-T wave abnormality</option>
                  <option value={2}>2: Left ventricular hypertrophy (LVH)</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">Exercise-Induced Angina</label>
                <select
                  className="form-select"
                  value={formData.exang}
                  onChange={(e) => handleInputChange('exang', e.target.value)}
                >
                  <option value={0}>No (0)</option>
                  <option value={1}>Yes (1 - Angina on exertion)</option>
                </select>
              </div>
            </div>
          </div>

          {/* SECTION 3: Clinical & Nuclear Parameters */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                <Stethoscope size={20} color="var(--accent-red)" />
                3. Clinical Symptoms & Stress Test Findings
              </h3>
            </div>
            <div className="grid-2">
              <div className="form-group">
                <label className="form-label">Chest Pain Type (cp)</label>
                <select
                  className="form-select"
                  value={formData.cp}
                  onChange={(e) => handleInputChange('cp', e.target.value)}
                >
                  <option value={0}>0: Typical Angina (Exertional chest pressure)</option>
                  <option value={1}>1: Atypical Angina (Non-exertional pain)</option>
                  <option value={2}>2: Non-anginal Pain (Pleuritic/stabbing)</option>
                  <option value={3}>3: Asymptomatic (Silent ischemia)</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">
                  ST Depression (Oldpeak) <span className="unit">(mm)</span>
                </label>
                <input
                  type="number"
                  step="0.1"
                  min="0.0"
                  max="8.0"
                  required
                  className="form-input"
                  value={formData.oldpeak}
                  onChange={(e) => handleInputChange('oldpeak', e.target.value)}
                />
                <div className="form-hint">Exercise-induced ST depression relative to rest</div>
              </div>

              <div className="form-group">
                <label className="form-label">Slope of Peak Exercise ST</label>
                <select
                  className="form-select"
                  value={formData.slope}
                  onChange={(e) => handleInputChange('slope', e.target.value)}
                >
                  <option value={0}>0: Upsloping (Physiologically normal)</option>
                  <option value={1}>1: Flat (Coronary ischemia concern)</option>
                  <option value={2}>2: Downsloping (High likelihood of stenosis)</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">Major Vessels Colored by Fluoroscopy (ca)</label>
                <select
                  className="form-select"
                  value={formData.ca}
                  onChange={(e) => handleInputChange('ca', e.target.value)}
                >
                  <option value={0}>0 Major Vessels</option>
                  <option value={1}>1 Major Vessel with &gt;50% narrowing</option>
                  <option value={2}>2 Major Vessels with &gt;50% narrowing</option>
                  <option value={3}>3 Major Vessels with &gt;50% narrowing</option>
                </select>
              </div>

              <div className="form-group" style={{ gridColumn: 'span 2' }}>
                <label className="form-label">Thallium Nuclear Stress Scan (thal)</label>
                <select
                  className="form-select"
                  value={formData.thal}
                  onChange={(e) => handleInputChange('thal', e.target.value)}
                >
                  <option value={1}>1: Normal Defect (Normal myocardial perfusion)</option>
                  <option value={2}>2: Fixed Defect (Previous infarct scar / non-viable)</option>
                  <option value={3}>3: Reversible Defect (Active ischemia under stress)</option>
                </select>
                <div className="form-hint">Nuclear scan imaging myocardial blood flow</div>
              </div>
            </div>
          </div>

          {/* Form Actions */}
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '1rem' }}>
            <button
              type="button"
              onClick={() => loadPreset('healthy')}
              className="btn btn-secondary"
            >
              <RotateCcw size={16} /> Reset
            </button>
            <button
              type="submit"
              disabled={loading}
              className="btn btn-primary"
              style={{ padding: '0.85rem 2rem', fontSize: '1.05rem' }}
            >
              {loading ? (
                <>Evaluating SVM Margin...</>
              ) : (
                <>
                  <HeartPulse size={20} /> PREDICT HEART DISEASE RISK
                </>
              )}
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
