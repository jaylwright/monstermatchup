import React, { useEffect, useState, useCallback } from 'react';
import { CloudSnow, RotateCcw, Sliders, Trophy } from 'lucide-react';
import { TEAM_COLORS } from './teamColors.js';

function BracketGameCard({ game, onPick }) {
  if (!game) return null;
  const rows = [
    {
      team: game.away_team,
      seed: game.away_seed,
      record: game.away_record,
      score: game.away_score,
      prob: game.away_win_prob,
      isWinner: game.winner === game.away_team,
      tag: game.neutral ? '' : 'AWAY',
    },
    {
      team: game.home_team,
      seed: game.home_seed,
      record: game.home_record,
      score: game.home_score,
      prob: game.home_win_prob,
      isWinner: game.winner === game.home_team,
      tag: game.neutral ? '' : 'HOME',
    },
  ];

  return (
    <div className={`po-game-card ${game.is_user_pick ? 'user-picked' : ''}`}>
      <div className="po-game-meta">
        <span>{game.weather_tag}</span>
        {game.is_user_pick && <span className="po-pick-tag">LOCKED PICK</span>}
      </div>
      {rows.map((r) => (
        <button
          key={r.team}
          type="button"
          className={`po-team-row ${r.isWinner ? 'winner' : 'loser'}`}
          onClick={() => onPick(game.id, r.team)}
          title={`Click to pick ${r.team} to advance`}
        >
          <span className="po-seed">#{r.seed}</span>
          <span className="po-team-code" style={{ color: TEAM_COLORS[r.team] || 'var(--text)' }}>
            {r.team}
          </span>
          <span className="po-rec">{r.record}</span>
          <span className="po-prob">{r.prob}%</span>
          <span className="po-score">{r.score}</span>
        </button>
      ))}
    </div>
  );
}

export default function PlayoffSimulator() {
  const [picks, setPicks] = useState({});
  const [homeFieldBoost, setHomeFieldBoost] = useState(0.0);
  const [chaosLevel, setChaosLevel] = useState(1.0);
  const [weatherMode, setWeatherMode] = useState('normal');
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

  const runSim = useCallback(() => {
    setLoading(true);
    fetch('/api/playoffs/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        picks,
        home_field_boost: homeFieldBoost,
        chaos_level: chaosLevel,
        weather_mode: weatherMode,
        n_sims: 1000,
      }),
    })
      .then((r) => r.json())
      .then(setData)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [picks, homeFieldBoost, chaosLevel, weatherMode]);

  useEffect(() => {
    const t = setTimeout(runSim, 100);
    return () => clearTimeout(t);
  }, [runSim]);

  const handlePick = (gameId, team) => {
    setPicks((prev) => {
      const next = { ...prev };
      if (next[gameId] === team) {
        delete next[gameId];
      } else {
        next[gameId] = team;
      }
      return next;
    });
  };

  const resetAll = () => {
    setPicks({});
    setHomeFieldBoost(0.0);
    setChaosLevel(1.0);
    setWeatherMode('normal');
  };

  const chaosLabel =
    chaosLevel <= 0.7 ? 'Chalk (Favorites Dominate)' : chaosLevel >= 1.3 ? 'High Chaos (More Upsets)' : 'Realistic NFL';

  return (
    <div className="po-wrap">
      {/* User-Adjustable Playoff Variables Bar */}
      <div className="card po-controls">
        <div className="card-head-row">
          <div className="section-label" style={{ marginBottom: 0 }}>
            <Sliders size={14} /> Playoff Simulation Variables {loading ? '· Simulating 1,000 Runs...' : ''}
          </div>
          <button className="btn" onClick={resetAll}>
            <RotateCcw size={12} /> Reset Bracket &amp; Variables
          </button>
        </div>

        <div className="po-vars-grid">
          <div className="slider-row">
            <div className="slider-head">
              <span>Playoff Home-Field Boost</span>
              <strong>
                {homeFieldBoost > 0 ? `+${homeFieldBoost.toFixed(1)}` : homeFieldBoost.toFixed(1)} pts
              </strong>
            </div>
            <input
              type="range"
              min="-1.5"
              max="3.0"
              step="0.5"
              value={homeFieldBoost}
              onChange={(e) => setHomeFieldBoost(Number(e.target.value))}
            />
            <span className="po-hint">Extra crowd/home advantage on top of baseline model</span>
          </div>

          <div className="slider-row">
            <div className="slider-head">
              <span>Upset / Chaos Factor</span>
              <strong>{chaosLabel}</strong>
            </div>
            <input
              type="range"
              min="0.5"
              max="1.6"
              step="0.1"
              value={chaosLevel}
              onChange={(e) => setChaosLevel(Number(e.target.value))}
            />
            <span className="po-hint">Controls upset variance in the 1,000-sim odds table</span>
          </div>

          <div className="slider-row">
            <div className="slider-head">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                <CloudSnow size={12} /> January Outdoor Weather
              </span>
            </div>
            <div className="po-weather-btns">
              {[
                { id: 'normal', label: 'Normal Jan' },
                { id: 'winter', label: 'Harsh Winter' },
                { id: 'clear', label: 'Clear / Calm' },
              ].map((w) => (
                <button
                  key={w.id}
                  type="button"
                  className={`btn ${weatherMode === w.id ? 'btn-primary' : ''}`}
                  onClick={() => setWeatherMode(w.id)}
                >
                  {w.label}
                </button>
              ))}
            </div>
            <span className="po-hint">Only affects open-air stadiums (domes &amp; Super Bowl stay indoor)</span>
          </div>
        </div>
      </div>

      {/* Super Bowl Hero Banner */}
      {data?.super_bowl && (
        <div className="card po-sb-hero">
          <div className="section-label" style={{ justifyContent: 'center', marginBottom: 8 }}>
            <Trophy size={15} color="#fbbf24" /> Projected 2026 Super Bowl · Click Any Team Below to Pick Upsets
          </div>
          <div className="po-sb-grid">
            <div style={{ maxWidth: 380, margin: '0 auto', width: '100%' }}>
              <BracketGameCard game={data.super_bowl} onPick={handlePick} />
            </div>
            <div className="po-champ-box">
              <div className="po-champ-label">Projected Champion</div>
              <div
                className="po-champ-name"
                style={{ color: TEAM_COLORS[data.super_bowl.winner] || '#fbbf24' }}
              >
                {data.super_bowl.winner}
              </div>
              <div className="po-hint">
                {Object.keys(picks).length > 0
                  ? `${Object.keys(picks).length} custom upset pick(s) locked`
                  : 'Pure MonsterMatchup v2 Model Projection'}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Interactive AFC & NFC Brackets */}
      {data && (
        <div className="po-confs">
          {[
            { conf: 'AFC', bracket: data.afc },
            { conf: 'NFC', bracket: data.nfc },
          ].map(({ conf, bracket }) => (
            <div key={conf} className="card">
              <div className="card-head-row">
                <div className="section-label" style={{ marginBottom: 0 }}>
                  {conf} Playoff Bracket (Auto Re-Seeds Each Round)
                </div>
                <span className="po-bye-pill">
                  #1 BYE:{' '}
                  <strong style={{ color: TEAM_COLORS[bracket.bye_team.team] || 'var(--text)' }}>
                    {bracket.bye_team.team}
                  </strong>{' '}
                  ({bracket.bye_team.record})
                </span>
              </div>

              <div className="po-rounds-grid">
                <div>
                  <div className="po-round-title">Wild Card</div>
                  <div className="po-col">
                    {bracket.wild_card.map((g) => (
                      <BracketGameCard key={g.id} game={g} onPick={handlePick} />
                    ))}
                  </div>
                </div>
                <div>
                  <div className="po-round-title">Divisional</div>
                  <div className="po-col">
                    {bracket.divisional.map((g) => (
                      <BracketGameCard key={g.id} game={g} onPick={handlePick} />
                    ))}
                  </div>
                </div>
                <div>
                  <div className="po-round-title">{conf} Championship</div>
                  <div className="po-col">
                    <BracketGameCard game={bracket.conference} onPick={handlePick} />
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* 1,000-Sim Super Bowl Odds Table */}
      {data?.odds_table && (
        <div className="card table-wrap">
          <div className="section-label">
            <Trophy size={14} /> 1,000-Simulation Super Bowl &amp; Playoff Round Odds (Live 2026 Standings)
          </div>
          <table>
            <thead>
              <tr>
                <th>Seed</th>
                <th>Team</th>
                <th>Conf</th>
                <th>Record</th>
                <th>Divisional %</th>
                <th>Conf. Champ %</th>
                <th>Make Super Bowl</th>
                <th>Win Super Bowl</th>
              </tr>
            </thead>
            <tbody>
              {data.odds_table.map((row) => (
                <tr key={row.team}>
                  <td>#{row.seed}</td>
                  <td style={{ fontWeight: 800, color: TEAM_COLORS[row.team] || 'var(--text)' }}>
                    {row.team}{' '}
                    <span style={{ color: 'var(--muted)', fontWeight: 500, fontSize: 12 }}>
                      {row.name}
                    </span>
                  </td>
                  <td>{row.conf}</td>
                  <td>{row.record}</td>
                  <td>{row.div_pct}%</td>
                  <td>{row.conf_pct}%</td>
                  <td>{row.sb_pct}%</td>
                  <td>
                    <div className="po-odds-bar-wrap">
                      <div className="po-odds-track">
                        <div
                          className="po-odds-fill"
                          style={{
                            width: `${Math.min(100, row.win_sb_pct * 2.5)}%`,
                            background: TEAM_COLORS[row.team] || 'var(--accent)',
                          }}
                        />
                      </div>
                      <strong style={{ minWidth: 44, textAlign: 'right' }}>{row.win_sb_pct}%</strong>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
