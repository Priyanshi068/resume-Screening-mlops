"""Clean Blue-and-White Web UI served at GET / for Vercel and FastAPI deployments."""

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Resume Screening & Job Matching System</title>
  <style>
    :root { --primary: #1d4ed8; --dark: #1e3a8a; --bg: #ffffff; --soft: #f0f6ff; --border: #dbeafe; --text: #0f172a; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    header { background: linear-gradient(135deg, var(--dark), #2563eb); color: #fff; padding: 1.8rem 1.5rem; }
    .container { max-width: 1100px; margin: 0 auto; padding: 1.25rem; }
    .hero-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem; max-width: 1100px; margin: 0 auto; }
    .badge { display: inline-block; padding: 0.3rem 0.75rem; border-radius: 999px; background: rgba(255,255,255,0.18); font-size: 0.85rem; font-weight: 600; }
    .tabs { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1.2rem; }
    .tab-btn { border: 1px solid var(--border); background: var(--soft); color: var(--dark); padding: 0.6rem 1rem; border-radius: 8px; cursor: pointer; font-weight: 600; }
    .tab-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
    .panel { display: none; background: #fff; border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem; box-shadow: 0 4px 16px rgba(30,58,138,0.06); }
    .panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; }
    textarea, input[type="text"] { width: 100%; padding: 0.7rem; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 0.95rem; }
    .btn { background: var(--primary); color: #fff; border: none; padding: 0.7rem 1.2rem; border-radius: 8px; cursor: pointer; font-weight: 600; margin-top: 0.6rem; }
    .btn-outline { background: var(--soft); color: var(--dark); border: 1px solid var(--border); }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin: 1rem 0; }
    .metric-card { background: var(--soft); border: 1px solid var(--border); border-radius: 10px; padding: 0.8rem; }
    .metric-val { font-size: 1.4rem; font-weight: 700; color: var(--dark); }
    .pill { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem; margin: 0.15rem; font-weight: 600; }
    .pill-ok { background: #dbeafe; color: #1e40af; }
    .pill-miss { background: #fee2e2; color: #991b1b; }
    table { width: 100%; border-collapse: collapse; margin-top: 1rem; font-size: 0.88rem; }
    th, td { border: 1px solid var(--border); padding: 0.55rem; text-align: left; }
    th { background: var(--soft); color: var(--dark); }
    .chat-box { max-height: 300px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; padding: 0.8rem; background: #f8fafc; margin: 0.8rem 0; }
    .msg-user { text-align: right; margin: 0.4rem 0; }
    .msg-bot { text-align: left; margin: 0.4rem 0; }
    .bubble { display: inline-block; padding: 0.55rem 0.85rem; border-radius: 10px; max-width: 85%; white-space: pre-wrap; }
    .msg-user .bubble { background: var(--primary); color: #fff; }
    .msg-bot .bubble { background: #fff; border: 1px solid var(--border); }
  </style>
</head>
<body>
  <header>
    <div class="hero-top">
      <div>
        <h1 style="margin:0 0 0.3rem 0;">Resume Screening &amp; Job Matching System</h1>
        <div style="color:#dbeafe;">Evidence-Backed NLP • 10-PDF Batch Ranking • Gemini LLM &amp; Fallback • MLOps</div>
      </div>
      <div>
        <span id="status-pill" class="badge">Checking API...</span>
        <a href="/docs" class="badge" style="color:#fff;text-decoration:none;margin-left:0.4rem;">API Docs</a>
      </div>
    </div>
  </header>

  <div class="container">
    <div class="tabs">
      <button class="tab-btn active" onclick="openTab('single', this)">Analyze Resume</button>
      <button class="tab-btn" onclick="openTab('batch', this)">Batch Rank (Up to 10 PDFs)</button>
      <button class="tab-btn" onclick="openTab('chat', this)">AI Help &amp; Support</button>
      <button class="tab-btn" onclick="openTab('mlops', this); loadMetrics();">MLOps &amp; Metrics</button>
    </div>

    <div id="tab-single" class="panel active">
      <button class="btn btn-outline" onclick="loadSample()">Load Sample Resume &amp; JD</button>
      <div class="grid-2" style="margin-top:0.8rem;">
        <div>
          <label><b>Upload Resume PDF</b> (optional)</label><br/>
          <input type="file" id="single-pdf" accept=".pdf" style="margin:0.4rem 0;" /><br/>
          <label><b>Or Paste Resume Text</b></label>
          <textarea id="single-resume" rows="8" placeholder="Paste resume text..."></textarea>
        </div>
        <div>
          <label><b>Job Description</b></label>
          <textarea id="single-jd" rows="10" placeholder="Enter job requirements..."></textarea>
        </div>
      </div>
      <button class="btn" onclick="analyzeSingle()">Analyze Resume</button>
      <div id="single-out"></div>
    </div>

    <div id="tab-batch" class="panel">
      <label><b>Upload up to 10 Resume PDFs</b></label><br/>
      <input type="file" id="batch-pdfs" accept=".pdf" multiple style="margin:0.5rem 0;" />
      <textarea id="batch-jd" rows="6" placeholder="Enter target Job Description..."></textarea>
      <button class="btn" onclick="rankBatch()">Rank Batch</button>
      <div id="batch-out"></div>
    </div>

    <div id="tab-chat" class="panel">
      <div>
        <button class="btn btn-outline" onclick="sendChat('How does Evidence-Backed Scoring work?')">Evidence Scoring?</button>
        <button class="btn btn-outline" onclick="sendChat('How to rank 10 resumes at once?')">Rank 10 Resumes?</button>
        <button class="btn btn-outline" onclick="sendChat('Explain MLOps & Skill Drift in this project')">MLOps &amp; Drift?</button>
        <button class="btn btn-outline" onclick="sendChat('How can I improve my resume match score?')">Improve Score?</button>
      </div>
      <div id="chat-log" class="chat-box"></div>
      <div style="display:flex;gap:0.5rem;">
        <input type="text" id="chat-input" placeholder="Ask about features, MLOps, or your latest result..." />
        <button class="btn" style="margin-top:0;" onclick="sendChat()">Send</button>
      </div>
    </div>

    <div id="tab-mlops" class="panel">
      <div id="mlops-out">Loading metrics...</div>
    </div>
  </div>

  <script>
    let latestContext = null;
    async function init() {
      try {
        const r = await fetch('/health'); const d = await r.json();
        document.getElementById('status-pill').textContent = d.llm_mode + ' (' + d.llm_model_name + ')';
      } catch (e) { document.getElementById('status-pill').textContent = 'API Offline'; }
    }
    function openTab(name, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
    }
    async function loadSample() {
      const d = await (await fetch('/sample')).json();
      document.getElementById('single-resume').value = d.resume_text;
      document.getElementById('single-jd').value = d.job_description;
      document.getElementById('batch-jd').value = d.job_description;
    }
    async function analyzeSingle() {
      const fd = new FormData();
      const fileInput = document.getElementById('single-pdf');
      fd.append('job_description', document.getElementById('single-jd').value);
      fd.append('resume_text', document.getElementById('single-resume').value);
      if (fileInput.files.length) fd.append('file', fileInput.files[0]);
      const resp = await fetch('/analyze', { method: 'POST', body: fd });
      const d = await resp.json();
      if (!resp.ok) { document.getElementById('single-out').innerHTML = '<p style="color:#991b1b;">' + d.detail + '</p>'; return; }
      latestContext = d;
      document.getElementById('single-out').innerHTML = `
        <div class="metrics">
          <div class="metric-card"><div>Overall Match</div><div class="metric-val">${d.match_percentage}%</div></div>
          <div class="metric-card"><div>Evidence Score</div><div class="metric-val">${d.evidence_score}%</div></div>
          <div class="metric-card"><div>Adjacent Score</div><div class="metric-val">${d.adjacent_skill_score}%</div></div>
          <div class="metric-card"><div>Ramp-Up</div><div class="metric-val">${d.onboarding_ramp_up}</div></div>
          <div class="metric-card"><div>Mode</div><div class="metric-val" style="font-size:1rem;">${d.llm_mode}</div></div>
        </div>
        <p><b>Fit Summary:</b> ${d.candidate_fit_summary}</p>
        <p><b>Matched:</b> ${d.matched_skills.map(s=>'<span class="pill pill-ok">'+s+'</span>').join('') || 'None'}</p>
        <p><b>Missing:</b> ${d.missing_skills.map(s=>'<span class="pill pill-miss">'+s+'</span>').join('') || 'None'}</p>
        <p><b>Interview Questions:</b><br/>1. ${d.interview_questions[0] || ''}<br/>2. ${d.interview_questions[1] || ''}</p>`;
    }
    async function rankBatch() {
      const files = document.getElementById('batch-pdfs').files;
      const fd = new FormData();
      fd.append('job_description', document.getElementById('batch-jd').value);
      for (const f of files) fd.append('files', f);
      const resp = await fetch('/rank-batch', { method: 'POST', body: fd });
      const d = await resp.json();
      if (!resp.ok) { document.getElementById('batch-out').innerHTML = '<p style="color:#991b1b;">' + d.detail + '</p>'; return; }
      latestContext = d;
      const rows = d.ranked_candidates.map(r => `<tr><td>#${r.rank}</td><td>${r.candidate_name}</td><td>${r.match_percentage}%</td><td>${r.evidence_score}%</td><td>${r.adjacent_skill_score}%</td><td>${r.keyword_stuffing_flag ? 'Flagged' : 'Clean'}</td><td>${r.top_interview_question}</td></tr>`).join('');
      document.getElementById('batch-out').innerHTML = `<table><tr><th>Rank</th><th>Candidate</th><th>Match %</th><th>Evidence</th><th>Adjacent</th><th>Stuffing</th><th>Top Question</th></tr>${rows}</table>`;
    }
    async function sendChat(preset) {
      const inp = document.getElementById('chat-input');
      const msg = preset || inp.value.trim();
      if (!msg) return;
      if (!preset) inp.value = '';
      const log = document.getElementById('chat-log');
      log.innerHTML += `<div class="msg-user"><span class="bubble">${msg}</span></div>`;
      const resp = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg, history: [], screening_context: latestContext })
      });
      const d = await resp.json();
      log.innerHTML += `<div class="msg-bot"><span class="bubble">${d.reply || d.detail}</span><div style="font-size:0.75rem;color:#64748b;">${d.chat_status || ''} • ${d.latency_ms || 0} ms</div></div>`;
      log.scrollTop = log.scrollHeight;
    }
    async function loadMetrics() {
      const d = await (await fetch('/metrics')).json();
      const m = d.monitoring || {};
      document.getElementById('mlops-out').innerHTML = `
        <div class="metrics">
          <div class="metric-card"><div>Total Screened</div><div class="metric-val">${m.total_predictions || 0}</div></div>
          <div class="metric-card"><div>Avg TF-IDF v1</div><div class="metric-val">${m.avg_baseline_tfidf_v1 || 0}%</div></div>
          <div class="metric-card"><div>Avg LLM v3</div><div class="metric-val">${m.avg_llm_semantic_v3 || 0}%</div></div>
          <div class="metric-card"><div>Drift Events</div><div class="metric-val">${m.drift_events_count || 0}</div></div>
        </div>
        <pre style="background:#f8fafc;padding:0.8rem;border-radius:8px;overflow:auto;">${JSON.stringify(d, null, 2)}</pre>`;
    }
    init();
  </script>
</body>
</html>
"""
