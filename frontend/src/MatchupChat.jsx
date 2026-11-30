import React, { useEffect, useRef, useState } from 'react';
import { MessageSquare, Send } from 'lucide-react';
import { TEAM_COLORS } from './teamColors.js';

export default function MatchupChat({ awayTeam, homeTeam, teams }) {
  const roomId = `${awayTeam}_AT_${homeTeam}`;
  const [messages, setMessages] = useState([]);
  const [connected, setConnected] = useState(false);
  const [username, setUsername] = useState(() => localStorage.getItem('mm_chat_user') || '');
  const [flair, setFlair] = useState(() => localStorage.getItem('mm_chat_flair') || '');
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);

  const wsRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => {
    localStorage.setItem('mm_chat_user', username);
  }, [username]);

  useEffect(() => {
    localStorage.setItem('mm_chat_flair', flair);
  }, [flair]);

  // Load history + open WebSocket whenever matchup room changes
  useEffect(() => {
    let active = true;
    setMessages([]);
    fetch(`/api/chat/${roomId}`)
      .then((r) => r.json())
      .then((data) => {
        if (active && Array.isArray(data.messages)) {
          setMessages(data.messages);
        }
      })
      .catch(console.error);

    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/chat/${roomId}`);
    wsRef.current = ws;

    ws.onopen = () => {
      if (active) setConnected(true);
    };
    ws.onclose = () => {
      if (active) setConnected(false);
    };
    ws.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (parsed.type === 'message' && parsed.data) {
          setMessages((prev) => {
            if (prev.some((m) => m.id === parsed.data.id)) return prev;
            return [...prev.slice(-80), parsed.data];
          });
        }
      } catch {
        // ignore malformed packets
      }
    };

    return () => {
      active = false;
      ws.close();
    };
  }, [roomId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [messages.length]);

  const handleSend = async (e) => {
    e.preventDefault();
    const text = draft.trim();
    if (!text || sending) return;
    const handle = username.trim() || 'NFL Fan';

    setSending(true);
    setDraft('');
    try {
      // Post via REST (broadcasts to all WebSocket listeners + guarantees delivery)
      const resp = await fetch(`/api/chat/${roomId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: handle,
          team_flair: flair,
          message: text,
        }),
      });
      if (resp.ok) {
        const saved = await resp.json();
        setMessages((prev) => (prev.some((m) => m.id === saved.id) ? prev : [...prev, saved]));
      }
    } catch (err) {
      console.error(err);
    } finally {
      setSending(false);
    }
  };

  const formatTime = (iso) => {
    try {
      return new Date(iso).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    } catch {
      return '';
    }
  };

  return (
    <div className="card chat-card">
      <div className="card-head-row">
        <div className="section-label" style={{ marginBottom: 0 }}>
          <MessageSquare size={14} />{' '}
          <span style={{ color: TEAM_COLORS[awayTeam] || 'var(--text)' }}>{awayTeam}</span> @{' '}
          <span style={{ color: TEAM_COLORS[homeTeam] || 'var(--text)' }}>{homeTeam}</span> Live
          Fan Chat
        </div>
        <span className={`live-pill ${connected ? 'on' : ''}`}>
          <span className="live-dot" />
          {connected ? 'Live' : 'Connecting...'}
        </span>
      </div>

      <div className="chat-feed">
        {messages.length === 0 ? (
          <div className="chat-empty">
            No takes yet for {awayTeam} @ {homeTeam}. Drop your score prediction or injury reaction
            below!
          </div>
        ) : (
          messages.map((m) => (
            <div key={m.id} className="chat-msg">
              <div className="chat-msg-head">
                {m.team_flair && (
                  <span
                    className="flair-tag"
                    style={{
                      color: TEAM_COLORS[m.team_flair] || 'var(--accent)',
                      borderColor: TEAM_COLORS[m.team_flair] || 'var(--border)',
                    }}
                  >
                    {m.team_flair}
                  </span>
                )}
                <strong className="chat-user">{m.username}</strong>
                <span className="chat-time">{formatTime(m.created_at)}</span>
              </div>
              <div className="chat-text">{m.message}</div>
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>

      <form className="chat-form" onSubmit={handleSend}>
        <input
          type="text"
          className="text-input chat-name-input"
          placeholder="Your handle"
          maxLength={24}
          value={username}
          onChange={(e) => setUsername(e.target.value)}
        />
        <select
          className="chat-flair-select"
          value={flair}
          onChange={(e) => setFlair(e.target.value)}
          aria-label="Team flair"
        >
          <option value="">No Flair</option>
          <option value={awayTeam}>{awayTeam} Fan</option>
          <option value={homeTeam}>{homeTeam} Fan</option>
          {teams
            .filter((t) => t.code !== awayTeam && t.code !== homeTeam)
            .map((t) => (
              <option key={t.code} value={t.code}>
                {t.code}
              </option>
            ))}
        </select>
        <input
          type="text"
          className="text-input chat-msg-input"
          placeholder={`Talk ${awayTeam} @ ${homeTeam}...`}
          maxLength={280}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
        />
        <button type="submit" className="btn btn-primary" disabled={sending || !draft.trim()}>
          <Send size={13} /> Post
        </button>
      </form>
    </div>
  );
}
