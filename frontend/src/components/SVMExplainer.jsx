import React from 'react';
import { Cpu, CheckCircle2, Layers, Compass, Zap, ShieldCheck } from 'lucide-react';

export default function SVMExplainer() {
  const concepts = [
    {
      title: '1. Feature Vectors & Dimensionality',
      icon: Compass,
      desc: 'Each patient is represented as a 13-dimensional feature vector x = [age, trestbps, chol, thalach, oldpeak, ...]. These vectors exist in an n-dimensional Euclidean space.'
    },
    {
      title: '2. Separating Hyperplane',
      icon: Layers,
      desc: 'SVM constructs an optimal decision boundary defined by the linear equation w · x + b = 0, where w is the weight normal vector and b is the bias.'
    },
    {
      title: '3. Margin Maximization',
      icon: Zap,
      desc: 'The geometric distance between the hyperplane and the closest patient samples of either class is the margin (2 / ||w||). SVM solves a convex quadratic optimization problem to maximize this margin.'
    },
    {
      title: '4. Support Vectors',
      icon: CheckCircle2,
      desc: 'Only the subset of critical boundary samples lying exactly on the margin boundaries determine the decision function. Removing non-support points does not alter the boundary.'
    },
    {
      title: '5. Non-Linear Kernel Trick (RBF)',
      icon: Cpu,
      desc: 'When classes are linearly inseparable, the Radial Basis Function (RBF) kernel K(x, x\') = exp(-γ ||x - x\'||²) implicitly maps features into an infinite-dimensional Hilbert space where a linear hyperplane can separate them.'
    },
    {
      title: '6. Regularization (C Parameter)',
      icon: ShieldCheck,
      desc: 'The soft-margin parameter C controls the trade-off between maximizing the margin width and minimizing misclassification penalties on the training dataset.'
    }
  ];

  return (
    <div className="card" style={{ marginTop: '2rem' }}>
      <div className="card-header">
        <h3 className="card-title">
          <Cpu size={22} color="var(--primary)" />
          How Support Vector Machine (SVM) Operates — Academic Breakdown
        </h3>
        <span className="badge badge-primary">Mathematical Foundation</span>
      </div>

      <div className="grid-3">
        {concepts.map((item, idx) => {
          const Icon = item.icon;
          return (
            <div key={idx} style={{
              background: '#f8fafc',
              border: '1px solid var(--border-color)',
              borderRadius: '8px',
              padding: '1.15rem',
              display: 'flex',
              flexDirection: 'column',
              gap: '0.5rem'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <div style={{
                  background: 'var(--primary-light)',
                  color: 'var(--primary)',
                  width: '32px',
                  height: '32px',
                  borderRadius: '6px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  flexShrink: 0
                }}>
                  <Icon size={18} />
                </div>
                <h4 style={{ fontSize: '0.95rem', margin: 0, color: '#0f172a' }}>
                  {item.title}
                </h4>
              </div>
              <p style={{ fontSize: '0.85rem', color: '#475569', lineHeight: 1.45 }}>
                {item.desc}
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
}
