import React, { useState, useEffect } from 'react';
import { NavLink } from 'react-router-dom';
import { HeartPulse, Activity, Cpu, Database, History, Info, CheckCircle2, AlertCircle } from 'lucide-react';
import { api } from '../services/api';

export default function Navbar() {
  const [isHealthy, setIsHealthy] = useState(null);

  useEffect(() => {
    const checkStatus = async () => {
      try {
        const res = await api.getHealth();
        setIsHealthy(res.status === 'healthy' || res.status === 'ready');
      } catch (err) {
        setIsHealthy(false);
      }
    };
    checkStatus();
    const interval = setInterval(checkStatus, 15000);
    return () => clearInterval(interval);
  }, []);

  return (
    <header style={{
      background: '#ffffff',
      borderBottom: '1px solid var(--border-color)',
      position: 'sticky',
      top: 0,
      zIndex: 100,
      boxShadow: '0 1px 3px rgba(0,0,0,0.03)'
    }}>
      <div style={{
        maxWidth: '1280px',
        margin: '0 auto',
        padding: '0.85rem 1.5rem',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '1rem'
      }}>
        {/* Brand */}
        <NavLink to="/" style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', textDecoration: 'none' }}>
          <div style={{
            background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)',
            color: '#fff',
            borderRadius: '10px',
            width: '40px',
            height: '40px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 4px 6px -1px rgba(2, 132, 199, 0.3)'
          }}>
            <HeartPulse size={24} />
          </div>
          <div>
            <div style={{ fontSize: '1.2rem', fontWeight: 800, color: '#0f172a', letterSpacing: '-0.02em', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              Cardio<span style={{ color: 'var(--primary)' }}>SVM</span>
              <span style={{
                fontSize: '0.65rem',
                fontWeight: 700,
                background: '#e0f2fe',
                color: '#0369a1',
                padding: '0.15rem 0.45rem',
                borderRadius: '4px',
                textTransform: 'uppercase'
              }}>Academic</span>
            </div>
            <div style={{ fontSize: '0.75rem', color: '#64748b' }}>
              Heart Disease Predictive Analytics
            </div>
          </div>
        </NavLink>

        {/* Navigation Links */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
          <NavLink
            to="/"
            end
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              padding: '0.5rem 0.85rem',
              borderRadius: '6px',
              fontSize: '0.9rem',
              fontWeight: 600,
              color: isActive ? 'var(--primary)' : '#475569',
              background: isActive ? 'var(--primary-light)' : 'transparent',
              transition: 'all 0.2s'
            })}
          >
            <Activity size={17} /> Dashboard
          </NavLink>

          <NavLink
            to="/predict"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              padding: '0.5rem 0.85rem',
              borderRadius: '6px',
              fontSize: '0.9rem',
              fontWeight: 600,
              color: isActive ? 'var(--primary)' : '#475569',
              background: isActive ? 'var(--primary-light)' : 'transparent',
              transition: 'all 0.2s'
            })}
          >
            <HeartPulse size={17} /> Predict Disease
          </NavLink>

          <NavLink
            to="/model"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              padding: '0.5rem 0.85rem',
              borderRadius: '6px',
              fontSize: '0.9rem',
              fontWeight: 600,
              color: isActive ? 'var(--primary)' : '#475569',
              background: isActive ? 'var(--primary-light)' : 'transparent',
              transition: 'all 0.2s'
            })}
          >
            <Cpu size={17} /> Model Performance
          </NavLink>

          <NavLink
            to="/dataset"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              padding: '0.5rem 0.85rem',
              borderRadius: '6px',
              fontSize: '0.9rem',
              fontWeight: 600,
              color: isActive ? 'var(--primary)' : '#475569',
              background: isActive ? 'var(--primary-light)' : 'transparent',
              transition: 'all 0.2s'
            })}
          >
            <Database size={17} /> Dataset Analysis
          </NavLink>

          <NavLink
            to="/history"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              padding: '0.5rem 0.85rem',
              borderRadius: '6px',
              fontSize: '0.9rem',
              fontWeight: 600,
              color: isActive ? 'var(--primary)' : '#475569',
              background: isActive ? 'var(--primary-light)' : 'transparent',
              transition: 'all 0.2s'
            })}
          >
            <History size={17} /> History
          </NavLink>

          <NavLink
            to="/about"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '0.4rem',
              padding: '0.5rem 0.85rem',
              borderRadius: '6px',
              fontSize: '0.9rem',
              fontWeight: 600,
              color: isActive ? 'var(--primary)' : '#475569',
              background: isActive ? 'var(--primary-light)' : 'transparent',
              transition: 'all 0.2s'
            })}
          >
            <Info size={17} /> About
          </NavLink>
        </nav>

        {/* Live Backend Indicator */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.45rem',
          fontSize: '0.78rem',
          fontWeight: 600,
          padding: '0.35rem 0.75rem',
          borderRadius: '9999px',
          background: isHealthy === true ? '#ecfdf5' : isHealthy === false ? '#fff1f2' : '#f8fafc',
          color: isHealthy === true ? '#059669' : isHealthy === false ? '#e11d48' : '#64748b',
          border: `1px solid ${isHealthy === true ? '#a7f3d0' : isHealthy === false ? '#fecdd3' : '#e2e8f0'}`
        }}>
          {isHealthy === true ? (
            <>
              <CheckCircle2 size={14} color="#059669" />
              <span>FastAPI + SVM Online</span>
            </>
          ) : isHealthy === false ? (
            <>
              <AlertCircle size={14} color="#e11d48" />
              <span>Backend Offline</span>
            </>
          ) : (
            <span>Connecting...</span>
          )}
        </div>
      </div>
    </header>
  );
}
