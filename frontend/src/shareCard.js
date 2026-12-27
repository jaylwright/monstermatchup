import { TEAM_COLORS } from './teamColors.js';

/**
 * Render a crisp 1200x630 social-media PNG card for any MonsterMatchup prediction
 * using pure HTML5 Canvas (zero external dependencies).
 */
export function downloadMatchupCard({ prediction, weather, awayName, homeName }) {
  if (!prediction) return;
  const awayColor = TEAM_COLORS[prediction.away_team] || '#6366f1';
  const homeColor = TEAM_COLORS[prediction.home_team] || '#22c55e';
  const canvas = document.createElement('canvas');
  canvas.width = 1200;
  canvas.height = 630;
  const ctx = canvas.getContext('2d');

  // Background gradient (Red, White & Blue Pro Broadcast)
  const bg = ctx.createLinearGradient(0, 0, 1200, 630);
  bg.addColorStop(0, '#091533');
  bg.addColorStop(0.5, '#0d1d47');
  bg.addColorStop(1, '#071024');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 1200, 630);

  // Top Red-White-Blue stripe
  const rwb = ctx.createLinearGradient(28, 0, 1172, 0);
  rwb.addColorStop(0, '#dc2626');
  rwb.addColorStop(0.5, '#ffffff');
  rwb.addColorStop(1, '#2563eb');
  ctx.fillStyle = rwb;
  ctx.fillRect(28, 28, 1144, 6);

  // Subtle card border
  ctx.strokeStyle = '#263f73';
  ctx.lineWidth = 3;
  ctx.strokeRect(28, 28, 1144, 574);

  // Header brand
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 34px Inter, Arial, sans-serif';
  ctx.fillText('Monster', 64, 92);
  ctx.fillStyle = '#ef4444';
  ctx.fillText('Matchup', 206, 92);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 18px Inter, Arial, sans-serif';
  ctx.fillText('NFL SCORE, INJURY & WEATHER PREDICTOR  ·  MONSTERMATCHUP.COM', 64, 122);

  // Weather badge top-right
  const weatherTxt = weather?.is_dome
    ? `${weather.stadium || 'Dome'} · Indoor`
    : `${weather?.stadium || 'Outdoor'} · ${Math.round(weather?.temp_f ?? 60)}°F · ${Math.round(weather?.wind_mph ?? 7)} mph wind`;
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '600 18px Inter, Arial, sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText(weatherTxt, 1136, 92);

  // Team codes & scores
  ctx.textAlign = 'center';
  // Away
  ctx.fillStyle = awayColor;
  ctx.font = '800 54px Inter, Arial, sans-serif';
  ctx.fillText(prediction.away_team, 310, 240);
  ctx.fillStyle = awayColor;
  ctx.font = '700 20px Inter, Arial, sans-serif';
  ctx.fillText(awayName || 'Away', 310, 272);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '900 112px Inter, Arial, sans-serif';
  ctx.fillText(String(prediction.predicted_away_score), 310, 392);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 20px Inter, Arial, sans-serif';
  const awayQb = prediction.qb_matchup?.away;
  ctx.fillText(
    awayQb ? `${awayQb.is_backup ? 'BACKUP QB: ' : 'QB: '}${awayQb.active_qb}` : '',
    310,
    434
  );

  // Center AT
  ctx.fillStyle = '#64748b';
  ctx.font = '800 28px Inter, Arial, sans-serif';
  ctx.fillText('AT', 600, 330);

  // Home
  ctx.fillStyle = homeColor;
  ctx.font = '800 54px Inter, Arial, sans-serif';
  ctx.fillText(prediction.home_team, 890, 240);
  ctx.fillStyle = homeColor;
  ctx.font = '700 20px Inter, Arial, sans-serif';
  ctx.fillText(homeName || 'Home', 890, 272);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '900 112px Inter, Arial, sans-serif';
  ctx.fillText(String(prediction.predicted_home_score), 890, 392);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 20px Inter, Arial, sans-serif';
  const homeQb = prediction.qb_matchup?.home;
  ctx.fillText(
    homeQb ? `${homeQb.is_backup ? 'BACKUP QB: ' : 'QB: '}${homeQb.active_qb}` : '',
    890,
    434
  );

  // Win probability bar
  const barX = 120;
  const barY = 476;
  const barW = 960;
  const barH = 18;
  const awayW = (prediction.away_win_probability / 100) * barW;

  ctx.fillStyle = awayColor;
  ctx.fillRect(barX, barY, awayW, barH);
  ctx.fillStyle = homeColor;
  ctx.fillRect(barX + awayW, barY, barW - awayW, barH);

  ctx.textAlign = 'left';
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '700 20px Inter, Arial, sans-serif';
  ctx.fillText(`${prediction.away_team} ${prediction.away_win_probability}% Win Prob`, barX, 524);

  ctx.textAlign = 'right';
  ctx.fillText(`${prediction.home_team} ${prediction.home_win_probability}% Win Prob`, barX + barW, 524);

  // Footer meta
  ctx.textAlign = 'center';
  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 18px Inter, Arial, sans-serif';
  const spreadStr =
    prediction.predicted_spread_home > 0
      ? `+${prediction.predicted_spread_home}`
      : `${prediction.predicted_spread_home}`;
  ctx.fillText(
    `Spread: ${prediction.home_team} ${spreadStr}   ·   Projected Total: ${prediction.predicted_total}   ·   monstermatchup.com`,
    600,
    574
  );

  const link = document.createElement('a');
  link.download = `monstermatchup-${prediction.away_team.toLowerCase()}-at-${prediction.home_team.toLowerCase()}.png`;
  link.href = canvas.toDataURL('image/png');
  link.click();
}
