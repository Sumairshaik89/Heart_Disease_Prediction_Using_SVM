import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 10000,
});

// Response interceptor for clear error messaging
apiClient.interceptors.response.use(
  (response) => response.data,
  (error) => {
    const errorMsg =
      error.response?.data?.detail ||
      error.message ||
      'Unable to connect to ML Backend Server. Please ensure FastAPI is running on port 8000.';
    return Promise.reject(new Error(errorMsg));
  }
);

export const api = {
  // System Health
  getHealth: () => apiClient.get('/health'),

  // Model & Metrics
  getModelInfo: () => apiClient.get('/model/info'),
  getModelMetrics: () => apiClient.get('/model/metrics'),
  getConfusionMatrix: () => apiClient.get('/evaluation/confusion-matrix'),

  // Dataset & Features
  getDatasetInfo: () => apiClient.get('/dataset/info'),
  getFeatures: () => apiClient.get('/features'),
  getFeatureImportance: () => apiClient.get('/evaluation/feature-importance'),
  getCorrelationMatrix: () => apiClient.get('/evaluation/correlation'),

  // Predictions
  predictHeartDisease: (patientData) => apiClient.post('/predict', patientData),
  predictBatch: (patients) => apiClient.post('/predict/batch', { patients }),
  getPredictionHistory: (limit = 50, offset = 0) =>
    apiClient.get(`/predictions/history?limit=${limit}&offset=${offset}`),
  clearPredictionHistory: () => apiClient.delete('/predictions/history'),
};

export default api;
