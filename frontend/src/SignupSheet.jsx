import React, { useEffect, useState } from 'react';
import { CheckCircle2, Mail } from 'lucide-react';

export default function SignupSheet({ teams }) {
  const [email, setEmail] = useState('');
  const [name, setName] = useState('');
  const [favoriteTeam, setFavoriteTeam] = useState('');
  const [count, setCount] = useState(0);
  const [status, setStatus] = useState(null); // 'subscribed' | 'already_subscribed' | 'error'
  const [errorMsg, setErrorMsg] = useState('');
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    fetch('/api/subscribers/count')
      .then((r) => r.json())
      .then((d) => setCount(d.subscriber_count || 0))
      .catch(() => {});
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg('');
    setSubmitting(true);
    try {
      const resp = await fetch('/api/signup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email,
          name,
          favorite_team: favoriteTeam,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setStatus('error');
        setErrorMsg(data.detail || 'Could not sign up. Please check your email.');
      } else {
        setStatus(data.status);
        setCount(data.subscriber_count ?? count + 1);
        setEmail('');
        setName('');
      }
    } catch {
      setStatus('error');
      setErrorMsg('Network error. Please try again.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="card signup-card">
      <div className="signup-top">
        <div>
          <div className="section-label" style={{ marginBottom: 4 }}>
            <Mail size={14} /> Free Weekly Picks &amp; Injury Alert Signup
          </div>
          <div className="signup-sub">
            Get MonsterMatchup&apos;s biggest weekly injury swings, weather alerts, and model edges
            every Thursday &amp; Sunday morning.
            {count > 0 ? ` (${count.toLocaleString()} fans signed up)` : ''}
          </div>
        </div>
      </div>

      {status === 'subscribed' || status === 'already_subscribed' ? (
        <div className="signup-success">
          <CheckCircle2 size={18} color="var(--green)" />
          <span>
            {status === 'already_subscribed'
              ? "You're already on the MonsterMatchup list — preferences updated!"
              : "You're in! Watch your inbox for weekly MonsterMatchup score & injury alerts."}
          </span>
        </div>
      ) : (
        <form className="signup-form" onSubmit={handleSubmit}>
          <input
            type="text"
            className="text-input"
            placeholder="First name (optional)"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <input
            type="email"
            className="text-input signup-email"
            placeholder="you@example.com"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
          <select
            value={favoriteTeam}
            onChange={(e) => setFavoriteTeam(e.target.value)}
            aria-label="Favorite NFL team"
          >
            <option value="">Favorite Team (optional)</option>
            {teams.map((t) => (
              <option key={t.code} value={t.code}>
                {t.code} — {t.name}
              </option>
            ))}
          </select>
          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting ? 'Joining...' : 'Join Free'}
          </button>
        </form>
      )}
      {status === 'error' && <div className="signup-error">{errorMsg}</div>}
    </div>
  );
}
