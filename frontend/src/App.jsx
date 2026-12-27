import React, { useEffect, useState, useCallback } from 'react';
import {
  Activity,
  BarChart3,
  CloudSun,
  Dices,
  Download,
  History,
  Megaphone,
  RotateCcw,
  ShieldAlert,
  TrendingUp,
  Trophy,
  Wind,
  Zap,
} from 'lucide-react';
import { downloadMatchupCard } from './shareCard.js';
import { TEAM_COLORS } from './teamColors.js';
import MatchupChat from './MatchupChat.jsx';
import SignupSheet from './SignupSheet.jsx';
import PlayoffSimulator from './PlayoffSimulator.jsx';

const STATUS_CYCLE = {
  Playing: 'Questionable',
  Questionable: 'Out',
  Out: 'Playing',
};

export default function App() {
  const [activeTab, setActiveTab] = useState('predictor');
  const [teams, setTeams] = useState([]);
  const [schedule, setSchedule] = useState({ season: null, week: null, games: [] });
  const [liveWeek, setLiveWeek] = useState(null);
  const [selectedWeek, setSelectedWeek] = useState('');
  const [selectedGameId, setSelectedGameId] = useState(null);
  const [homeTeamSchedule, setHomeTeamSchedule] = useState([]);

  const [awayTeam, setAwayTeam] = useState('KC');
  const [homeTeam, setHomeTeam] = useState('BUF');
  const [vegasMeta, setVegasMeta] = useState({ spread: null, total: null, details: null });

  const [awayRoster, setAwayRoster] = useState([]);
  const [homeRoster, setHomeRoster] = useState([]);
  const [weather, setWeather] = useState({
    stadium: '',
    city: '',
    is_dome: false,
    temp_f: 55,
    wind_mph: 8,
    condition: '',
  });

  const [prediction, setPrediction] = useState(null);
  const [loadingPred, setLoadingPred] = useState(false);
  const [loadingRosters, setLoadingRosters] = useState(false);

  // Time Machine state
  const [historyData, setHistoryData] = useState({ seasons: [], summary: {}, games: [] });
  const [histSeason, setHistSeason] = useState('2026');
  const [histTeam, setHistTeam] = useState('');
  const [modelInfo, setModelInfo] = useState(null);
  const [modalType, setModalType] = useState(null); // 'advertise' | 'privacy' | null
  const [sponsorForm, setSponsorForm] = useState({ name: '', company: '', email: '', message: '' });
  const [sponsorStatus, setSponsorStatus] = useState(null); // 'sent' | 'error' | null
  const [sponsorErr, setSponsorErr] = useState('');

  // Sync active Away/Home team primary colors into CSS variables for bars & accents
  useEffect(() => {
    const root = document.documentElement;
    root.style.setProperty('--away-color', TEAM_COLORS[awayTeam] || '#6366f1');
    root.style.setProperty('--home-color', TEAM_COLORS[homeTeam] || '#22c55e');
  }, [awayTeam, homeTeam]);

  // Initial load: teams, live schedule, model info
  useEffect(() => {
    fetch('/api/teams').then((r) => r.json()).then(setTeams).catch(console.error);
    fetch('/api/model-info').then((r) => r.json()).then(setModelInfo).catch(console.error);
    fetch('/api/schedule')
      .then((r) => r.json())
      .then((data) => {
        setSchedule(data);
        if (data.week) {
          setLiveWeek(data.week);
          setSelectedWeek(String(data.week));
        }
        if (data.games && data.games.length > 0) {
          const g = data.games.find((x) => !x.completed) || data.games[0];
          setSelectedGameId(g.id);
          setAwayTeam(g.away_team);
          setHomeTeam(g.home_team);
          setVegasMeta({
            spread: g.vegas_spread_home,
            total: g.vegas_total,
            details: g.vegas_details,
          });
        }
      })
      .catch(console.error);
  }, []);

  // Load Home team's full Weeks 1-18 schedule whenever homeTeam changes
  useEffect(() => {
    if (!homeTeam) return;
    fetch(`/api/team-schedule/${homeTeam}`)
      .then((r) => r.json())
      .then((data) => setHomeTeamSchedule(data.weeks || []))
      .catch(console.error);
  }, [homeTeam]);

  const handleWeekChange = (wkStr) => {
    setSelectedWeek(wkStr);
    const wk = Number(wkStr);
    if (!wk) return;
    const url = wk === liveWeek ? '/api/schedule' : `/api/schedule/week/${wk}`;
    fetch(url)
      .then((r) => r.json())
      .then((data) => {
        setSchedule(data);
        if (data.games && data.games.length > 0) {
          const g = data.games[0];
          setSelectedGameId(g.id);
          setAwayTeam(g.away_team);
          setHomeTeam(g.home_team);
          setVegasMeta({
            spread: g.vegas_spread_home,
            total: g.vegas_total,
            details: g.vegas_details,
          });
        }
      })
      .catch(console.error);
  };

  const handleTeamSchedulePick = (wkStr) => {
    const wk = Number(wkStr);
    const item = homeTeamSchedule.find((w) => w.week === wk);
    if (!item || item.is_bye) return;
    setSelectedGameId(item.game_id);
    setAwayTeam(item.away_team);
    setHomeTeam(item.home_team);
    setVegasMeta({
      spread: item.vegas_spread_home,
      total: item.vegas_total,
      details: item.vegas_details,
    });
  };

  // Load rosters + live ESPN injuries + home stadium weather whenever teams change
  useEffect(() => {
    if (!awayTeam || !homeTeam) return;
    const ctrl = new AbortController();
    setLoadingRosters(true);
    Promise.all([
      fetch(`/api/roster/${awayTeam}`, { signal: ctrl.signal }).then((r) => r.json()),
      fetch(`/api/roster/${homeTeam}`, { signal: ctrl.signal }).then((r) => r.json()),
    ])
      .then(([awayData, homeData]) => {
        setAwayRoster(awayData.players || []);
        setHomeRoster(homeData.players || []);
        if (homeData.weather) {
          setWeather(homeData.weather);
        }
      })
      .catch((err) => {
        if (err.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoadingRosters(false);
      });
    return () => ctrl.abort();
  }, [awayTeam, homeTeam]);

  // Run prediction whenever teams, roster statuses, or weather change
  const runPrediction = useCallback(() => {
    if (!awayTeam || !homeTeam) return;
    setLoadingPred(true);
    const body = {
      home_team: homeTeam,
      away_team: awayTeam,
      home_out: homeRoster.filter((p) => p.status === 'Out').map((p) => p.player),
      away_out: awayRoster.filter((p) => p.status === 'Out').map((p) => p.player),
      home_questionable: homeRoster.filter((p) => p.status === 'Questionable').map((p) => p.player),
      away_questionable: awayRoster.filter((p) => p.status === 'Questionable').map((p) => p.player),
      is_dome: weather.is_dome,
      temp_f: weather.temp_f,
      wind_mph: weather.wind_mph,
      vegas_spread_home: vegasMeta.spread,
      vegas_total: vegasMeta.total,
    };
    fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
      .then((r) => r.json())
      .then(setPrediction)
      .catch(console.error)
      .finally(() => setLoadingPred(false));
  }, [awayTeam, homeTeam, awayRoster, homeRoster, weather, vegasMeta]);

  useEffect(() => {
    const t = setTimeout(runPrediction, 120);
    return () => clearTimeout(t);
  }, [runPrediction]);

  // Load Past Games Time Machine
  useEffect(() => {
    if (activeTab !== 'history') return;
    const params = new URLSearchParams();
    if (histSeason) params.set('season', histSeason);
    if (histTeam) params.set('team', histTeam);
    params.set('limit', '120');
    fetch(`/api/history?${params.toString()}`)
      .then((r) => r.json())
      .then(setHistoryData)
      .catch(console.error);
  }, [activeTab, histSeason, histTeam]);

  const selectScheduleGame = (g) => {
    setSelectedGameId(g.id);
    setAwayTeam(g.away_team);
    setHomeTeam(g.home_team);
    setVegasMeta({
      spread: g.vegas_spread_home,
      total: g.vegas_total,
      details: g.vegas_details,
    });
  };

  const togglePlayer = (side, playerName) => {
    const updater = (list) =>
      list.map((p) =>
        p.player === playerName ? { ...p, status: STATUS_CYCLE[p.status] || 'Playing' } : p
      );
    if (side === 'home') setHomeRoster(updater);
    else setAwayRoster(updater);
  };

  const setAllHealthy = (side) => {
    const updater = (list) => list.map((p) => ({ ...p, status: 'Playing' }));
    if (side === 'home') setHomeRoster(updater);
    else setAwayRoster(updater);
  };

  const teamNameMap = Object.fromEntries(teams.map((t) => [t.code, t.name]));

  return (
    <div className="app-shell">
      <header className="header">
        <div className="brand">
          <img src="/logo.svg" alt="MonsterMatchup Shield Logo" className="brand-logo" />
          <div>
            <h1>
              Monster<span className="brand-accent">Matchup</span>
              {modelInfo?.evaluation?.test_backtest_2026_ytd?.ridge && (
                <span className="acc-pill">
                  2026 Model: {modelInfo.evaluation.test_backtest_2026_ytd.ridge.winner_accuracy}% Acc
                </span>
              )}
            </h1>
            <p>NFL Score, Injury &amp; Weather Predictor · monstermatchup.com</p>
          </div>
        </div>
        <div className="tabs">
          <button
            className={`tab-btn ${activeTab === 'predictor' ? 'active' : ''}`}
            onClick={() => setActiveTab('predictor')}
          >
            <Zap size={15} /> Matchup Simulator
          </button>
          <button
            className={`tab-btn ${activeTab === 'playoffs' ? 'active' : ''}`}
            onClick={() => setActiveTab('playoffs')}
          >
            <Trophy size={15} /> Playoff Simulator
          </button>
          <button
            className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
            onClick={() => setActiveTab('history')}
          >
            <History size={15} /> Past Games Time Machine
          </button>
        </div>
      </header>

      {activeTab === 'predictor' ? (
        <>
          {/* Live Week Ribbon with Week 1-18 Selector */}
          {schedule.games.length > 0 && (
            <>
              <div className="card-head-row" style={{ marginBottom: 10 }}>
                <div className="section-label" style={{ marginBottom: 0 }}>
                  <Activity size={14} />
                  {schedule.season || 2026} NFL Week {schedule.week} Matchups (Click to Load Injuries &amp; Weather)
                </div>
                <div className="select-group">
                  <span style={{ fontSize: 11, color: 'var(--muted)', fontWeight: 700 }}>WEEK</span>
                  <select
                    value={selectedWeek}
                    onChange={(e) => handleWeekChange(e.target.value)}
                    aria-label="Select NFL Week 1 to 18"
                  >
                    {Array.from({ length: 18 }, (_, i) => i + 1).map((wk) => (
                      <option key={wk} value={wk}>
                        Week {wk}
                        {wk === liveWeek ? ' (Live)' : ''}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="schedule-strip">
                {schedule.games.map((g) => (
                  <button
                    key={g.id}
                    className={`game-chip ${selectedGameId === g.id ? 'selected' : ''}`}
                    onClick={() => selectScheduleGame(g)}
                  >
                    <div className="game-chip-top">
                      <span>{g.status}</span>
                      <span>{g.weather?.is_dome ? 'Dome' : `${Math.round(g.weather?.temp_f ?? 60)}°F`}</span>
                    </div>
                    <div className="game-chip-row">
                      <span style={{ color: TEAM_COLORS[g.away_team] || 'var(--text)' }}>{g.away_team}</span>
                      <span>{g.completed ? g.away_score_live : g.quick_pred_away}</span>
                    </div>
                    <div className="game-chip-row">
                      <span style={{ color: TEAM_COLORS[g.home_team] || 'var(--text)' }}>{g.home_team}</span>
                      <span>{g.completed ? g.home_score_live : g.quick_pred_home}</span>
                    </div>
                  </button>
                ))}
              </div>
            </>
          )}

          {/* Custom Team Selector */}
          <div className="controls-bar">
            <div className="select-group">
              <span style={{ fontSize: 12, color: 'var(--muted)', fontWeight: 700 }}>AWAY</span>
              <select
                value={awayTeam}
                onChange={(e) => {
                  setSelectedGameId(null);
                  setVegasMeta({ spread: null, total: null, details: null });
                  setAwayTeam(e.target.value);
                }}
              >
                {teams.map((t) => (
                  <option key={t.code} value={t.code}>
                    {t.code} — {t.name}
                  </option>
                ))}
              </select>
            </div>
            <span style={{ color: 'var(--muted)', fontWeight: 700 }}>@</span>
            <div className="select-group">
              <span style={{ fontSize: 12, color: 'var(--muted)', fontWeight: 700 }}>HOME</span>
              <select
                value={homeTeam}
                onChange={(e) => {
                  setSelectedGameId(null);
                  setVegasMeta({ spread: null, total: null, details: null });
                  setHomeTeam(e.target.value);
                }}
              >
                {teams.map((t) => (
                  <option key={t.code} value={t.code}>
                    {t.code} — {t.name}
                  </option>
                ))}
              </select>
            </div>
            <button
              className="btn"
              onClick={() => {
                setSelectedGameId(null);
                setAwayTeam(homeTeam);
                setHomeTeam(awayTeam);
              }}
            >
              Swap Home/Away
            </button>
            {homeTeamSchedule.length > 0 && (
              <div className="select-group" style={{ marginLeft: 'auto' }}>
                <span
                  style={{
                    fontSize: 12,
                    color: TEAM_COLORS[homeTeam] || 'var(--muted)',
                    fontWeight: 800,
                  }}
                >
                  {homeTeam} SCHEDULE
                </span>
                <select
                  value=""
                  onChange={(e) => handleTeamSchedulePick(e.target.value)}
                  aria-label={`${homeTeam} Weeks 1 to 18 Schedule`}
                >
                  <option value="">Jump to Week 1–18...</option>
                  {homeTeamSchedule.map((w) => (
                    <option key={w.week} value={w.week} disabled={w.is_bye}>
                      {w.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {/* Scoreboard + Weather */}
          <div className="scoreboard-grid">
            <div className="card">
              <div className="card-head-row">
                <div className="section-label" style={{ marginBottom: 0 }}>
                  <TrendingUp size={14} /> Predicted Final Score {loadingPred ? '· Updating...' : ''}
                </div>
                {prediction && (
                  <button
                    className="btn"
                    onClick={() =>
                      downloadMatchupCard({
                        prediction,
                        weather,
                        awayName: teamNameMap[prediction.away_team],
                        homeName: teamNameMap[prediction.home_team],
                      })
                    }
                  >
                    <Download size={13} /> Share Card (PNG)
                  </button>
                )}
              </div>
              {prediction && (
                <>
                  <div className="score-hero">
                    <div>
                      <div
                        className="team-code"
                        style={{ color: TEAM_COLORS[prediction.away_team] || 'var(--text)' }}
                      >
                        {prediction.away_team}
                      </div>
                      <div
                        className="team-sub"
                        style={{ color: TEAM_COLORS[prediction.away_team] || 'var(--muted)', fontWeight: 600 }}
                      >
                        {teamNameMap[prediction.away_team] || 'Away'}
                      </div>
                      {prediction.qb_matchup?.away && (
                        <div className={`qb-badge ${prediction.qb_matchup.away.is_backup ? 'backup' : ''}`}>
                          {prediction.qb_matchup.away.is_backup ? 'BACKUP QB: ' : 'QB: '}
                          {prediction.qb_matchup.away.active_qb}
                        </div>
                      )}
                      <div className="pred-score">{prediction.predicted_away_score}</div>
                      <div className="score-range">
                        Likely range: {prediction.away_score_range[0]}–{prediction.away_score_range[1]}
                      </div>
                    </div>
                    <div className="vs-pill">AT</div>
                    <div>
                      <div
                        className="team-code"
                        style={{ color: TEAM_COLORS[prediction.home_team] || 'var(--text)' }}
                      >
                        {prediction.home_team}
                      </div>
                      <div
                        className="team-sub"
                        style={{ color: TEAM_COLORS[prediction.home_team] || 'var(--muted)', fontWeight: 600 }}
                      >
                        {teamNameMap[prediction.home_team] || 'Home'}
                      </div>
                      {prediction.qb_matchup?.home && (
                        <div className={`qb-badge ${prediction.qb_matchup.home.is_backup ? 'backup' : ''}`}>
                          {prediction.qb_matchup.home.is_backup ? 'BACKUP QB: ' : 'QB: '}
                          {prediction.qb_matchup.home.active_qb}
                        </div>
                      )}
                      <div className="pred-score">{prediction.predicted_home_score}</div>
                      <div className="score-range">
                        Likely range: {prediction.home_score_range[0]}–{prediction.home_score_range[1]}
                      </div>
                    </div>
                  </div>

                  <div className="win-prob-bar">
                    <div
                      className="win-prob-away"
                      style={{ width: `${prediction.away_win_probability}%` }}
                    />
                    <div
                      className="win-prob-home"
                      style={{ width: `${prediction.home_win_probability}%` }}
                    />
                  </div>
                  <div className="win-prob-labels">
                    <span>
                      {prediction.away_team} {prediction.away_win_probability}%
                    </span>
                    <span>
                      {prediction.home_team} {prediction.home_win_probability}%
                    </span>
                  </div>

                  <div className="meta-pills">
                    <div className="pill">
                      <span>Matchup Spread: </span>
                      <strong>
                        {prediction.home_team}{' '}
                        {prediction.predicted_spread_home > 0
                          ? `+${prediction.predicted_spread_home}`
                          : prediction.predicted_spread_home}
                      </strong>
                    </div>
                    <div className="pill">
                      <span>Projected Total: </span>
                      <strong>{prediction.predicted_total}</strong>
                    </div>
                    {vegasMeta.details && (
                      <div className="pill">
                        <span>Vegas: </span>
                        <strong>
                          {vegasMeta.details} · O/U {vegasMeta.total}
                        </strong>
                      </div>
                    )}
                    {prediction.vegas_comparison?.total_edge != null && (
                      <div className="pill">
                        <span>Total Edge vs Vegas: </span>
                        <strong>
                          {prediction.vegas_comparison.total_edge > 0 ? '+' : ''}
                          {prediction.vegas_comparison.total_edge} pts
                        </strong>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>

            {/* Smart Outdoor Weather Card */}
            <div className="card weather-card">
              <div className="section-label">
                <CloudSun size={14} /> Stadium &amp; Weather Conditions
              </div>
              <div style={{ fontSize: 14, fontWeight: 700 }}>
                {weather.stadium || `${homeTeam} Stadium`}
                {weather.city ? (
                  <span style={{ color: 'var(--muted)', fontWeight: 400 }}> · {weather.city}</span>
                ) : null}
              </div>

              {weather.is_dome ? (
                <div className="dome-banner">
                  <strong>Indoor / Climate-Controlled Stadium</strong>
                  <div style={{ marginTop: 4, fontSize: 12, opacity: 0.9 }}>
                    Weather impact is automatically disabled (70°F, 0 mph wind). Outdoor wind and
                    freezing penalties only activate for open-air stadiums.
                  </div>
                </div>
              ) : (
                <>
                  <div style={{ fontSize: 12, color: 'var(--muted)' }}>
                    Open-air stadium · Live condition: <strong style={{ color: 'var(--text)' }}>{weather.condition || 'Outdoor'}</strong>
                  </div>
                  <div className="slider-row">
                    <div className="slider-head">
                      <span>Temperature</span>
                      <strong>{Math.round(weather.temp_f)}°F {weather.temp_f <= 32 ? '(Freezing)' : ''}</strong>
                    </div>
                    <input
                      type="range"
                      min="5"
                      max="95"
                      value={weather.temp_f}
                      onChange={(e) => setWeather({ ...weather, temp_f: Number(e.target.value) })}
                    />
                  </div>
                  <div className="slider-row">
                    <div className="slider-head">
                      <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                        <Wind size={12} /> Wind Speed
                      </span>
                      <strong>{Math.round(weather.wind_mph)} mph {weather.wind_mph >= 15 ? '(High Wind)' : ''}</strong>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="35"
                      value={weather.wind_mph}
                      onChange={(e) => setWeather({ ...weather, wind_mph: Number(e.target.value) })}
                    />
                  </div>
                  <div style={{ fontSize: 11, color: 'var(--muted)' }}>
                    Wind penalizes pass-heavy offenses more strongly than run-heavy teams.
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Team Stats Comparison + Monte Carlo Score Distribution */}
          {prediction?.team_comparison && prediction?.monte_carlo && (
            <div className="analytics-grid">
              {/* Side-by-Side Team Stats Comparison */}
              <div className="card">
                <div className="section-label">
                  <BarChart3 size={14} /> Head-to-Head Team Stats Comparison
                </div>
                <div className="comp-table">
                  <div className="comp-head">
                    <span style={{ color: TEAM_COLORS[prediction.away_team] || 'var(--text)' }}>
                      {prediction.away_team}
                    </span>
                    <span style={{ textAlign: 'center' }}>Metric (SOS / PBP Adjusted)</span>
                    <span style={{ textAlign: 'right', color: TEAM_COLORS[prediction.home_team] || 'var(--text)' }}>
                      {prediction.home_team}
                    </span>
                  </div>
                  {prediction.team_comparison.map((row) => {
                    const awayBetter = row.higher_better ? row.away > row.home : row.away < row.home;
                    const homeBetter = row.higher_better ? row.home > row.away : row.home < row.away;
                    const fmt = (v) =>
                      row.unit === '%' ? `${v}%` : row.unit === 'pts' ? `${v}` : `${v > 0 && row.key.includes('epa') ? '+' : ''}${v}`;
                    return (
                      <div key={row.key} className="comp-row">
                        <span className={`comp-val away ${awayBetter ? 'edge' : ''}`}>{fmt(row.away)}</span>
                        <span className="comp-label">{row.label}</span>
                        <span className={`comp-val home ${homeBetter ? 'edge' : ''}`}>{fmt(row.home)}</span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Monte Carlo 5,000-Game Score Distribution */}
              <div className="card">
                <div className="section-label">
                  <Dices size={14} /> Monte Carlo Distribution ({prediction.monte_carlo.simulations.toLocaleString()} Sims)
                </div>
                <div className="mc-chart">
                  {prediction.monte_carlo.margin_buckets.map((b) => {
                    const maxP = Math.max(...prediction.monte_carlo.margin_buckets.map((x) => x.prob), 1);
                    const hPct = Math.max(6, (b.prob / maxP) * 100);
                    return (
                      <div key={b.label} className="mc-col">
                        <div className="mc-pct">{b.prob}%</div>
                        <div className={`mc-bar ${b.side}`} style={{ height: `${hPct}%` }} />
                        <div className="mc-label">{b.label}</div>
                      </div>
                    );
                  })}
                </div>
                <div className="meta-pills" style={{ marginTop: 0, paddingTop: 0, borderTop: 'none' }}>
                  <div className="pill">
                    <span>Close Game (≤7 pts): </span>
                    <strong>{prediction.monte_carlo.close_game_prob}%</strong>
                  </div>
                  <div className="pill">
                    <span>Blowout (14+ pts): </span>
                    <strong>{prediction.monte_carlo.blowout_prob}%</strong>
                  </div>
                </div>
                <div className="section-label" style={{ marginTop: 14, marginBottom: 4 }}>
                  Most Likely Realistic Final Scores
                </div>
                <div className="top-scores-list">
                  {prediction.monte_carlo.top_scores.map((s) => (
                    <div key={s.label} className="score-pill">
                      {s.label} <span>{s.prob}%</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* Why This Score? Driver Breakdown */}
          {prediction?.drivers && (
            <div className="drivers-grid">
              {[
                { teamCode: prediction.away_team, label: 'Score Drivers', list: prediction.drivers.away },
                { teamCode: prediction.home_team, label: 'Score Drivers', list: prediction.drivers.home },
              ].map((block) => (
                <div key={block.teamCode} className="card">
                  <div className="section-label">
                    <span style={{ color: TEAM_COLORS[block.teamCode] || 'var(--text)' }}>{block.teamCode}</span>{' '}
                    {block.label} (Pts vs League Avg)
                  </div>
                  {block.list.map((d) => {
                    const pct = Math.min(100, (Math.abs(d.points) / 5) * 100);
                    const cls = d.points > 0.05 ? 'pos-val' : d.points < -0.05 ? 'neg-val' : 'zero-val';
                    const barColor = d.points >= 0 ? 'var(--green)' : 'var(--red)';
                    return (
                      <div key={d.key} className="driver-row">
                        <span style={{ color: 'var(--muted)' }}>{d.label}</span>
                        <div className="driver-bar-track">
                          <div
                            className="driver-bar-fill"
                            style={{ width: `${pct}%`, background: barColor }}
                          />
                        </div>
                        <span className={cls}>
                          {d.points > 0 ? `+${d.points}` : d.points.toFixed(2)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          )}

          {/* Interactive Roster & Injury Simulator */}
          <div className="rosters-grid">
            {[
              { side: 'away', team: awayTeam, roster: awayRoster },
              { side: 'home', team: homeTeam, roster: homeRoster },
            ].map(({ side, team, roster }) => {
              const outCount = roster.filter((p) => p.status === 'Out').length;
              const qCount = roster.filter((p) => p.status === 'Questionable').length;
              return (
                <div key={side} className="card">
                  <div className="roster-header">
                    <div>
                      <div className="section-label" style={{ marginBottom: 2 }}>
                        <ShieldAlert size={14} />{' '}
                        <span style={{ color: TEAM_COLORS[team] || 'var(--text)' }}>{team}</span> Roster ·
                        Click Player to Toggle Status
                        {loadingRosters ? ' (Loading...)' : ''}
                      </div>
                      <div style={{ fontSize: 12, color: 'var(--muted)' }}>
                        {outCount} Out · {qCount} Questionable (Pre-loaded from ESPN Live Injuries)
                      </div>
                    </div>
                    <button className="btn" onClick={() => setAllHealthy(side)}>
                      <RotateCcw size={12} /> All Healthy
                    </button>
                  </div>
                  <div className="roster-list">
                    {roster.map((p) => (
                      <div key={p.player} className={`player-row status-${p.status}`}>
                        <div className="player-info">
                          <div className="player-name">
                            <span className="pos-tag">{p.position}</span>
                            {p.player}
                          </div>
                          <div className="player-meta">
                            Snaps: {p.side === 'OFF' ? `${p.off_snap_pct}% OFF` : `${p.def_snap_pct}% DEF`} ·
                            Impact: {(p.off_impact + p.def_impact).toFixed(2)}
                            {p.espn_status ? ` · ESPN: ${p.espn_status}` : ''}
                          </div>
                        </div>
                        <button
                          className={`status-toggle ${p.status}`}
                          onClick={() => togglePlayer(side, p.player)}
                        >
                          {p.status}
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Live Per-Game Matchup Fan Chat */}
          <MatchupChat awayTeam={awayTeam} homeTeam={homeTeam} teams={teams} />
        </>
      ) : activeTab === 'playoffs' ? (
        <PlayoffSimulator />
      ) : (
        /* Past Games Time Machine Tab */
        <>
          <div className="controls-bar">
            <div className="select-group">
              <span style={{ fontSize: 12, color: 'var(--muted)', fontWeight: 700 }}>SEASON</span>
              <select value={histSeason} onChange={(e) => setHistSeason(e.target.value)}>
                <option value="">All (2024–2026)</option>
                {(historyData.seasons || [2026, 2025, 2024]).map((s) => (
                  <option key={s} value={s}>
                    {s} Season
                  </option>
                ))}
              </select>
            </div>
            <div className="select-group">
              <span style={{ fontSize: 12, color: 'var(--muted)', fontWeight: 700 }}>TEAM</span>
              <select value={histTeam} onChange={(e) => setHistTeam(e.target.value)}>
                <option value="">All Teams</option>
                {teams.map((t) => (
                  <option key={t.code} value={t.code}>
                    {t.code} — {t.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="kpi-row">
            <div className="kpi-card">
              <div className="kpi-label">Out-of-Sample Games</div>
              <div className="kpi-value">{historyData.summary?.games ?? 0}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Winner Accuracy</div>
              <div className="kpi-value">{historyData.summary?.winner_accuracy ?? 0}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Spread Margin MAE</div>
              <div className="kpi-value">{historyData.summary?.margin_mae ?? 0} pts</div>
            </div>
            {modelInfo?.evaluation?.test_backtest_2026_ytd?.ridge && (
              <div className="kpi-card">
                <div className="kpi-label">2026 YTD vs Vegas</div>
                <div className="kpi-value">
                  {modelInfo.evaluation.test_backtest_2026_ytd.ridge.winner_accuracy}%{' '}
                  <span style={{ fontSize: 13, color: 'var(--muted)', fontWeight: 500 }}>
                    (Vegas {modelInfo.evaluation.test_backtest_2026_ytd.vegas_benchmark.winner_accuracy}%)
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="card table-wrap">
            <div className="section-label">
              Strict Pre-Game Out-of-Sample Predictions vs Actual Final Scores
            </div>
            <table>
              <thead>
                <tr>
                  <th>Season / Wk</th>
                  <th>Matchup</th>
                  <th>Matchup Pred</th>
                  <th>Actual Final</th>
                  <th>Vegas Implied</th>
                  <th>Weather</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {(historyData.games || []).map((g) => (
                  <tr key={g.game_id}>
                    <td>
                      {g.season} · Wk {g.week} {g.game_type !== 'REG' ? `(${g.game_type})` : ''}
                    </td>
                    <td style={{ fontWeight: 700 }}>
                      {g.away_team} @ {g.home_team}
                    </td>
                    <td style={{ color: 'var(--accent)', fontWeight: 700 }}>
                      {g.away_team} {g.pred_away} – {g.home_team} {g.pred_home}
                    </td>
                    <td style={{ fontWeight: 700 }}>
                      {g.away_team} {g.actual_away} – {g.home_team} {g.actual_home}
                    </td>
                    <td style={{ color: 'var(--muted)' }}>
                      {g.vegas_away != null ? `${g.vegas_away} – ${g.vegas_home}` : '—'}
                    </td>
                    <td style={{ color: 'var(--muted)' }}>
                      {g.is_dome ? 'Dome' : `${Math.round(g.temp_f)}°F / ${Math.round(g.wind_mph)} mph`}
                    </td>
                    <td>
                      {g.picked_winner === true ? (
                        <span className="badge-hit">Picked Winner</span>
                      ) : g.picked_winner === false ? (
                        <span className="badge-miss">Miss ({g.margin_error} pt err)</span>
                      ) : (
                        <span style={{ color: 'var(--muted)' }}>Tie</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {/* Free Weekly Picks & Injury Alerts Signup Sheet */}
      <SignupSheet teams={teams} />

      {/* Sponsor / Ad-Ready Banner */}
      <div className="sponsor-banner">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <Megaphone size={16} color="var(--accent)" />
          <span>
            <strong>Partner with MonsterMatchup</strong> — Reach engaged NFL fans checking live
            scores, injuries &amp; weather every week.
          </span>
        </div>
        <button className="btn" onClick={() => setModalType('advertise')}>
          Advertise / Sponsor
        </button>
      </div>

      {/* Footer with Attribution & Disclaimer (AdSense / Affiliate Ready) */}
      <footer className="footer">
        <div>
          <strong>MonsterMatchup</strong> (monstermatchup.com) · Historical NFL stats &amp;
          play-by-play via{' '}
          <a href="https://github.com/nflverse" target="_blank" rel="noreferrer">
            nflverse
          </a>{' '}
          · Outdoor stadium weather via{' '}
          <a href="https://open-meteo.com/" target="_blank" rel="noreferrer">
            Open-Meteo
          </a>
        </div>
        <div className="footer-links">
          <button className="link-btn" onClick={() => setModalType('privacy')}>
            Privacy &amp; Disclaimer
          </button>
          <button className="link-btn" onClick={() => setModalType('advertise')}>
            Advertise
          </button>
        </div>
        <div className="footer-note">
          MonsterMatchup is an independent sports analytics tool for informational and entertainment
          purposes only. Not affiliated with the NFL.
        </div>
      </footer>

      {modalType && (
        <div className="modal-backdrop" onClick={() => setModalType(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-head-row" style={{ marginBottom: 12 }}>
              <h3 style={{ margin: 0 }}>
                {modalType === 'advertise'
                  ? 'Advertise & Sponsor MonsterMatchup'
                  : 'Privacy Policy & Entertainment Disclaimer'}
              </h3>
              <button className="btn" onClick={() => setModalType(null)}>
                Close
              </button>
            </div>
            {modalType === 'advertise' ? (
              <div className="modal-body">
                <p>
                  Sponsor MonsterMatchup&apos;s weekly NFL Matchup Simulator, Injury Swing alerts,
                  or Past Games Time Machine. Ideal for fantasy football platforms, NFL podcasts,
                  sports apparel brands, and analytics tools.
                </p>
                <ul>
                  <li>
                    <strong>Header / Ribbon Sponsorship:</strong> &ldquo;Presented by Your Brand&rdquo;
                    across all 16 weekly NFL matchups.
                  </li>
                  <li>
                    <strong>Odds / Pick&apos;em Partner Integration:</strong> Clean callout beside our
                    MonsterMatchup vs. Vegas comparison card.
                  </li>
                </ul>
                <p style={{ marginBottom: 12 }}>
                  Email directly:{' '}
                  <a
                    href="mailto:sponsors@monstermatchup.com?subject=MonsterMatchup%20Sponsorship%20Inquiry"
                    style={{ color: 'var(--accent)', fontWeight: 700, textDecoration: 'none' }}
                  >
                    sponsors@monstermatchup.com
                  </a>{' '}
                  or send a quick inquiry below:
                </p>
                {sponsorStatus === 'sent' ? (
                  <div className="signup-success">
                    Thanks! Your sponsorship inquiry was received—we&apos;ll reply shortly.
                  </div>
                ) : (
                  <form
                    style={{ display: 'flex', flexDirection: 'column', gap: 8 }}
                    onSubmit={async (e) => {
                      e.preventDefault();
                      setSponsorErr('');
                      try {
                        const r = await fetch('/api/sponsor-inquiry', {
                          method: 'POST',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify(sponsorForm),
                        });
                        const d = await r.json();
                        if (!r.ok) {
                          setSponsorStatus('error');
                          setSponsorErr(d.detail || 'Could not send inquiry.');
                        } else {
                          setSponsorStatus('sent');
                          setSponsorForm({ name: '', company: '', email: '', message: '' });
                        }
                      } catch {
                        setSponsorStatus('error');
                        setSponsorErr('Network error. Please email sponsors@monstermatchup.com.');
                      }
                    }}
                  >
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                      <input
                        className="text-input"
                        placeholder="Your name *"
                        required
                        value={sponsorForm.name}
                        onChange={(e) => setSponsorForm({ ...sponsorForm, name: e.target.value })}
                      />
                      <input
                        className="text-input"
                        placeholder="Brand / Company"
                        value={sponsorForm.company}
                        onChange={(e) => setSponsorForm({ ...sponsorForm, company: e.target.value })}
                      />
                    </div>
                    <input
                      type="email"
                      className="text-input"
                      placeholder="Work email *"
                      required
                      value={sponsorForm.email}
                      onChange={(e) => setSponsorForm({ ...sponsorForm, email: e.target.value })}
                    />
                    <textarea
                      className="text-input"
                      rows={3}
                      placeholder="Tell us about your campaign or placement interest *"
                      required
                      value={sponsorForm.message}
                      onChange={(e) => setSponsorForm({ ...sponsorForm, message: e.target.value })}
                    />
                    {sponsorErr && <div className="signup-error">{sponsorErr}</div>}
                    <button type="submit" className="btn btn-primary" style={{ alignSelf: 'flex-start' }}>
                      Send Sponsorship Inquiry
                    </button>
                  </form>
                )}
              </div>
            ) : (
              <div className="modal-body">
                <p>
                  <strong>Entertainment &amp; Analytics Only:</strong> All MonsterMatchup score
                  predictions, win probabilities, and Monte Carlo simulations are statistical
                  estimates for informational and entertainment purposes only and do not constitute
                  betting or financial advice.
                </p>
                <p>
                  <strong>Privacy:</strong> MonsterMatchup does not sell personal data. Standard web
                  analytics and advertising cookies (such as Google AdSense or affiliate links) may
                  be used to keep the site free.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
