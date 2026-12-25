import React from 'react';

export default function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  badge,
  badgeType = 'primary',
  color = 'primary',
  tooltip
}) {
  const colorMap = {
    primary: {
      bg: 'var(--primary-light)',
      text: 'var(--primary)',
      border: '#bae6fd'
    },
    green: {
      bg: 'var(--accent-green-light)',
      text: 'var(--accent-green)',
      border: '#bbf7d0'
    },
    red: {
      bg: 'var(--accent-red-light)',
      text: 'var(--accent-red)',
      border: '#fecdd3'
    },
    amber: {
      bg: 'var(--accent-amber-light)',
      text: 'var(--accent-amber)',
      border: '#fde68a'
    },
    purple: {
      bg: '#f3e8ff',
      text: '#9333ea',
      border: '#e9d5ff'
    }
  };

  const theme = colorMap[color] || colorMap.primary;

  return (
    <div className="card" style={{ position: 'relative', overflow: 'hidden' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.75rem' }}>
        <span style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          {title}
        </span>
        {Icon && (
          <div style={{
            background: theme.bg,
            color: theme.text,
            width: '36px',
            height: '36px',
            borderRadius: '8px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
          }}>
            <Icon size={20} />
          </div>
        )}
      </div>

      <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.6rem', marginBottom: '0.35rem' }}>
        <span style={{ fontSize: '1.85rem', fontWeight: 800, color: '#0f172a', letterSpacing: '-0.03em' }}>
          {value ?? '—'}
        </span>
        {badge && (
          <span className={`badge badge-${badgeType}`}>
            {badge}
          </span>
        )}
      </div>

      {subtitle && (
        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          {subtitle}
        </div>
      )}
    </div>
  );
}
