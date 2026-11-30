# MonsterMatchup (`monstermatchup.com`)

**MonsterMatchup** is a full-stack NFL score, injury, and outdoor weather prediction web app powered by free open-source data (**nflverse** 2020–2026 stats, play-by-play, snap counts, depth charts, and injuries + **ESPN** live matchups/injuries + **Open-Meteo** live outdoor stadium weather).

## Go Live on `monstermatchup.com` (3 Steps)

### Step 1: Push to GitHub
```bash
cd /home/jason/.gemini/antigravity/scratch/matchup
git init
git add .
git commit -m "Launch MonsterMatchup v2.1"
# Create a repo on GitHub (e.g. monstermatchup), then:
git remote add origin https://github.com/<YOUR_USERNAME>/monstermatchup.git
git branch -M main
git push -u origin main
```
*(The `.gitignore` automatically keeps `.venv/`, `node_modules/`, and bulky raw training files out of GitHub, while committing the compact trained model & runtime state files!)*

### Step 2: Deploy on Render (1-Click Docker Blueprint)
1. Go to **https://render.com** → **New +** → **Blueprint**.
2. Connect your `monstermatchup` GitHub repo.
3. Render reads `render.yaml` + `Dockerfile`, builds React + FastAPI into one container, and launches it with free HTTPS.

*(Prefer **Railway**, **Fly.io**, or **Google Cloud Run**? Just point any of them at the `Dockerfile`—it listens on `$PORT`, default `8000`.)*

### Step 3: Connect `monstermatchup.com`
1. In Render → your `monstermatchup` service → **Settings** → **Custom Domains** → add `monstermatchup.com` and `www.monstermatchup.com`.
2. In your domain registrar's DNS settings, add the **A / CNAME** records Render gives you.
3. SSL/HTTPS activates automatically within a few minutes.

---

## Weekly Stat Refresh & Retrain (Every Tuesday)
```bash
cd /home/jason/.gemini/antigravity/scratch/matchup
.venv/bin/python -m backend.pipeline.train && .venv/bin/python -m backend.pipeline.qb_depth
git add backend/models backend/data/*.parquet backend/data/stats_catalog.json
git commit -m "Weekly NFL stats update" && git push
```
Render will auto-redeploy with the fresh weekly stats!
