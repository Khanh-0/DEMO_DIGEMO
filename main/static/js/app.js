(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  let checked = null;
  let latestPredictions = [];
  let offlineVideoObjectUrl = null;
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const setStatus = (text, error = false) => { $('offlineStatus').textContent = text; $('offlineStatus').classList.toggle('danger', error); const pill = $('status')?.closest('.status-pill'); if (pill) { pill.classList.toggle('status-error', error); pill.classList.toggle('status-success', !error && /Complete|Checked/.test(text)); pill.classList.toggle('status-busy', !error && !/Complete|Checked|Ready/.test(text)); } $('status').textContent = error ? 'Error' : text; };

  document.querySelectorAll('.mode-tab').forEach(tab => tab.addEventListener('click', () => {
    document.querySelectorAll('.mode-tab').forEach(x => {
      const active = x === tab;
      x.classList.toggle('active', active);
      if (active) x.setAttribute('aria-current', 'page'); else x.removeAttribute('aria-current');
    });
    document.querySelectorAll('.mode-panel').forEach(x => x.classList.toggle('active', x.id === tab.dataset.mode));
    const onlineIntro = $('onlineIntro');
    if (onlineIntro) onlineIntro.classList.toggle('hidden', tab.dataset.mode !== 'online');
  }));

  let onlineJob = null;
  let onlineJobToken = 0;
  let latestOnlineEvents = [];
  let onlineBackendDone = false;
  let onlinePlaybackEnded = false;
  function resetOnlineState() {
    onlineJobToken += 1;
    onlineJob = null;
    onlineBackendDone = false;
    onlinePlaybackEnded = false;
    latestOnlineEvents = [];
    const player = $('onlineVideo');
    player.pause();
    player.removeAttribute('src');
    delete player.dataset.streamingJob;
    player.load();
    renderOnlineEvents([]);
    $('onlineDownload').disabled = true;
  }
  function setPlayerVideoState(player) {
    const stage = player?.closest('.figma-player');
    if (stage) stage.classList.toggle('has-video', Boolean(player?.currentSrc || player?.src));
  }
  function bindPlayerState(player) {
    if (!player) return;
    ['loadedmetadata', 'canplay', 'emptied', 'error'].forEach(eventName => player.addEventListener(eventName, () => setPlayerVideoState(player)));
    setPlayerVideoState(player);
  }
  bindPlayerState($('onlineVideo'));
  bindPlayerState($('offlineVideo'));

  $('onlineFile').addEventListener('change', () => {
    const file = $('onlineFile').files[0]; const drop = $('onlineDrop');
    const title = drop?.querySelector('strong'); const label = drop?.querySelector('label');
    if (drop) drop.classList.toggle('has-file', Boolean(file));
    if (title) title.textContent = file ? file.name : 'Source Video';
    if (label) label.textContent = file ? '↻  Change video' : '↑  Select video';
    $('onlineStart').disabled = !file;
  });
  $('onlineStart').disabled = true;

  $('onlineStart').addEventListener('click', async () => {
    const file = $('onlineFile').files[0];
    if (!file) return setStatus('Please select an online video first.', true);
    const button = $('onlineStart');
    const player = $('onlineVideo');
    resetOnlineState();
    const requestToken = onlineJobToken;
    button.disabled = true;
    setStatus(`Uploading and preparing playback…`);
    const form = new FormData();
    form.append('video', file, file.name);
    form.append('dataset', 'MELD');
    try {
      const response = await fetch('/api/online-stream/upload', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw Error(data.error || 'Online upload failed');
      onlineJob = data.job_id;
      pollOnlineStream(requestToken).catch(error => { setStatus(error.message, true); buttonOnlineDone(); });
    } catch (error) {
      setStatus(error.message, true);
      button.disabled = false;
    }
  });

  async function pollOnlineStream(requestToken = onlineJobToken) {
    if (!onlineJob || requestToken !== onlineJobToken) return;
    const response = await fetch(`/api/online-stream/status/${onlineJob}`);
    const data = await response.json();
    if (!response.ok) throw Error(data.error || 'Unable to read online streaming status');
    if (data.status === 'error') { const detail = data.error || 'Online streaming failed'; const stage = data.stage ? ` [stage=${data.stage}]` : ''; $('onlineStatus').textContent = `${detail}${stage}`; throw Error(`${detail}${stage}`); }
    const player = $('onlineVideo');
    if (data.video_ready && player.dataset.streamingJob !== onlineJob) {
      player.dataset.streamingJob = onlineJob;
      player.src = `/api/online-stream/video/${onlineJob}`;
      player.load();
      player.play().catch(() => setStatus('Playback is ready; press Play if autoplay was blocked.'));
    }
    latestOnlineEvents = data.emotion_events || [];
    renderOnlineEvents(latestOnlineEvents);
    $('onlineDownload').disabled = latestOnlineEvents.length === 0;
    const diag = data.inference_error ? ` · inference error: ${data.inference_error}` : ` · faces ${data.faces_detected || 0} · tracks ${data.tracks_created || 0} · ASD ${(Number(data.asd_max_score || 0)).toFixed(2)} · snapshot ${data.snapshots_created || 0}/${data.snapshots_enqueued || 0} · infer ${data.inference_completed || 0}`;
    const phase = data.status === 'normalizing' ? 'Normalizing video…' : data.status === 'processing' ? 'Loading models and analyzing…' : data.status === 'done' ? 'Analysis complete' : `Online: ${data.status}`;
    setStatus(`${phase}${diag}`);
    if (data.status === 'done') onlineBackendDone = true;
    if (data.status !== 'done' && data.status !== 'error') window.setTimeout(() => pollOnlineStream(requestToken).catch(error => { setStatus(error.message, true); buttonOnlineDone(); }), 500);
    else buttonOnlineDone();
  }

  $('onlineVideo').addEventListener('ended', () => {
    onlinePlaybackEnded = true;
    setStatus(onlineBackendDone ? 'Playback finished · backend done' : 'Playback finished · backend still processing');
  });

  $('onlineDownload').addEventListener('click', () => {
    const rows = [['speaker','start','end','text','emotion','confidence','visual_track','mean_asd'], ...latestOnlineEvents.map(x => [x.speaker,x.start,x.end,x.text,x.emotion,x.confidence,x.visual_track,x.mean_asd])];
    const csv = '\uFEFF' + rows.map(row => row.map(v => `"${String(v ?? '').replaceAll('"','""')}"`).join(',')).join('\r\n') + '\r\n';
    const blobUrl = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
    const link = document.createElement('a'); link.href = blobUrl; link.download = 'online_stream_events.csv'; link.click();
    window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  });

  function buttonOnlineDone() { $('onlineStart').disabled = !$('onlineFile').files[0]; }
  function renderOnlineEvents(items) {
    $('onlineRows').innerHTML = items.map((event, index) => `<tr><td>${esc(event.speaker || '')}</td><td>${Number(event.start || 0).toFixed(2)}s</td><td>${Number(event.end || 0).toFixed(2)}s</td><td>${esc(event.text || '')}</td><td>${esc(event.emotion || '')} ${(Number(event.confidence || 0) * 100).toFixed(1)}%</td><td>Realtime</td></tr>`).join('');
  }

  $('offlineFile').addEventListener('change', () => {
    const file = $('offlineFile').files[0];
    if (offlineVideoObjectUrl) { URL.revokeObjectURL(offlineVideoObjectUrl); offlineVideoObjectUrl = null; }
    $('offlineVideo').removeAttribute('src'); $('offlineVideo').load();
    const drop = $('offlineDrop'); const name = $('offlineFileName'); if (drop) drop.classList.toggle('has-file', Boolean(file)); if (name) name.textContent = file ? file.name : 'No file selected';
    invalidateOfflineCheck(); setStatus(file ? `Selected ${file.name}.Click Process Video to process the video.` : 'No video selected.');
  });

  let offlineRunToken = 0;
  let offlineModelResults = {};
  function invalidateOfflineCheck() {
    checked = null;
    offlineRunToken += 1;
    latestPredictions = [];
    offlineModelResults = {};
    $('offlinePredict').disabled = !$('offlineFile').files[0];
    $('downloadCsv').disabled = true;
  }
  function updateDialogueField() {
    const isMeld = $('dataset').value === 'MELD';
    $('dialogueLabel').textContent = 'MELD Dialogue ID';
    $('dialogueLabel').style.display = isMeld ? 'grid' : 'none';
    $('dialogue').style.display = isMeld ? 'block' : 'none';
    if (!isMeld) $('dialogue').value = '';
  }
  updateDialogueField();
  $('dataset').addEventListener('change', () => { updateDialogueField(); invalidateOfflineCheck(); });

  function renderFullDatasetSummary(data) {
    const labels = MODEL_NAMES.map(model => {
      const item = data.models?.[model] || {};
      const progress = item.dialogues_total ? `${item.dialogues_processed || 0}/${item.dialogues_total}` : item.status || 'Queued';
      const accuracy = item.accuracy != null ? `${(Number(item.accuracy) * 100).toFixed(1)}%` : '—';
      const labelCounts = Object.entries(item.label_counts || {}).map(([label, count]) => `<span>${esc(label)} <strong>${count}</strong></span>`).join('') || '<span>No results</span>';
      return `<div class="full-model-card"><b>${MODEL_LABELS[model]}</b><span>${item.status || 'Queued'} · ${progress}</span><strong>${accuracy}</strong><span>${Number(item.infer_seconds || 0).toFixed(2)}s infer</span><div>${labelCounts}</div>${item.error ? `<em>${esc(item.error)}</em>` : ''}</div>`;
    }).join('');
    $('offlineSummary').innerHTML = `<div class="full-dataset-summary"><h3>${data.status === 'done' ? 'Full Dataset Results' : 'Full Dataset Progress'}</h3><div class="full-model-grid">${labels}</div></div>`;
  }

  $('fullDataset').addEventListener('click', async () => {
    const button = $('fullDataset');
    button.disabled = true; $('offlinePredict').disabled = true; $('downloadCsv').disabled = true;
    $('rows').innerHTML = '<tr><td colspan="10" class="empty-cell">Full Dataset mode does not render individual rows.</td></tr>';
    try {
      const response = await fetch('/api/offline/full-dataset/start', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({dataset:$('dataset').value})});
      const data = await response.json();
      if (!response.ok) throw Error(data.error || 'Unable to start full dataset evaluation');
      setStatus('Full Dataset evaluation started…');
      const poll = async () => {
        const statusResponse = await fetch(`/api/offline/full-dataset/status/${data.job_id}`);
        const status = await statusResponse.json();
        if (!statusResponse.ok) throw Error(status.error || 'Unable to read full dataset status');
        renderFullDatasetSummary(status);
        if (status.status === 'done') { setStatus('Full Dataset evaluation complete'); button.disabled = false; return; }
        window.setTimeout(() => poll().catch(error => { setStatus(error.message, true); button.disabled = false; }), 1000);
      };
      await poll();
    } catch (error) { setStatus(error.message, true); button.disabled = false; }
  });

  $('offlinePredict').addEventListener('click', async () => {
    const file = $('offlineFile').files[0];
    if (!file) return setStatus('Please select a test video.', true);
    const token = ++offlineRunToken;
    $('offlinePredict').disabled = true;
    try {
      const dataset = $('dataset').value;
      const dialogueId = dataset === 'MELD' ? ($('dialogue').value.trim() || null) : null;
      setStatus('Normalizing video…');
      const uploadForm = new FormData(); uploadForm.append('video', file, file.name);
      const uploadResponse = await fetch('/api/offline/upload-video', {method:'POST', body:uploadForm});
      const uploadData = await uploadResponse.json();
      if (!uploadResponse.ok) throw Error(uploadData.error || 'Unable to normalize video');
      $('offlineVideo').src = uploadData.video_url; $('offlineVideo').load(); $('offlineVideo').closest('.figma-player')?.classList.add('has-video');
      setStatus('Matching CSV metadata…');
      const checkResponse = await fetch('/api/offline/check-file', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({dataset, filename:file.name, dialogue_id:dialogueId})});
      const checkData = await checkResponse.json();
      if (!checkResponse.ok) throw Error(checkData.error || 'Unable to match CSV metadata');
      checked = checkData.result;
      setStatus('Running CRG-Net, DiGemo, and DMCER in parallel…');
      const response = await fetch('/api/offline/predict-all', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({dataset:checked.dataset, dialogue_id:checked.dialogue_id})});
      const data = await response.json();
      if (!response.ok) throw Error(data.error || 'Prediction failed');
      if (token !== offlineRunToken) return;
      renderThreeModelResults(checked.rows, data);
      $('downloadCsv').disabled = !Object.keys(data.model_results || {}).length;
      setStatus(`All three models completed · ${checked.dataset} ${checked.dialogue_id}`);
    } catch (error) { if (token === offlineRunToken) setStatus(error.message, true); }
    finally { if (token === offlineRunToken) $('offlinePredict').disabled = false; }
  });

  $('downloadCsv').addEventListener('click', () => {
    const rows = [['model','dataset','dialogue_id','utterance_id','speaker','start','end','text','emotion','confidence'], ...latestPredictions.map(x => [x.model,x.dataset,x.dialogue_id,x.utterance_id,x.speaker,x.start_time,x.end_time,x.text,x.emotion,x.confidence])];
    const csv = '\uFEFF' + rows.map(row => row.map(value => `"${String(value ?? '').replaceAll('"','""')}"`).join(',')).join('\r\n') + '\r\n';
    const blobUrl = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
    const link = document.createElement('a'); link.href = blobUrl; link.download = 'offline_predictions.csv'; link.click();
    window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  });

  const MODEL_NAMES = ['CRG-3', 'DiGemo', 'DMCER'];
  const MODEL_LABELS = {'CRG-3': 'CRG-Net', 'DiGemo': 'DiGemo', 'DMCER': 'DMCER'};
  function renderThreeModelResults(rows, data) {
    offlineModelResults = data.model_results || {};
    latestPredictions = MODEL_NAMES.flatMap(model => offlineModelResults[model] || []);
    const indexed = Object.fromEntries(MODEL_NAMES.map(model => [model, Object.fromEntries((offlineModelResults[model] || []).map(item => [String(item.utterance_id), item]))]));
    const stats = {};
    const predictionCell = (model, row) => {
      const pred = indexed[model][String(row.utterance_id)];
      if (!pred) return `<span class="data-box prediction-box unavailable">${esc((data.model_errors || {})[model] || '—')}</span>`;
      const correct = String(pred.emotion || '').toLowerCase() === String(row.emotion || '').toLowerCase();
      return `<span class="data-box prediction-box ${correct ? 'correct' : 'wrong'}"><span class="prediction-label">${esc(pred.emotion)}</span><span class="prediction-time">${Number(pred.infer_seconds || 0).toFixed(4)}s</span></span>`;
    };
    MODEL_NAMES.forEach(model => {
      const results = offlineModelResults[model] || [];
      const byId = indexed[model];
      let correct = 0;
      const counts = {};
      rows.forEach(row => {
        const pred = byId[String(row.utterance_id)];
        if (!pred) return;
        const label = String(pred.emotion || 'unknown').toLowerCase();
        counts[label] = (counts[label] || 0) + 1;
        if (label === String(row.emotion || '').toLowerCase()) correct += 1;
      });
      stats[model] = {correct, total: results.length, counts};
    });
    $('rows').innerHTML = rows.map((row, index) => `<tr><td><span class="data-box">${index + 1}</span></td><td><span class="data-box">${esc(row.speaker)}</span></td><td><span class="data-box">${Number(row.start).toFixed(2)}s</span></td><td><span class="data-box">${Number(row.end).toFixed(2)}s</span></td><td><span class="compact-text" title="${esc(row.text)}">${esc(row.text)}</span></td><td><span class="data-box">${esc(row.emotion || '—')}</span></td>${MODEL_NAMES.map(model => `<td>${predictionCell(model, row)}</td>`).join('')}<td><button class="check-btn offline-jump" data-time="${Number(row.start)}">View segment</button></td></tr>`).join('');
    document.querySelectorAll('.offline-jump').forEach(button => button.addEventListener('click', () => { const player = $('offlineVideo'); player.currentTime = Number(button.dataset.time); player.play().catch(() => {}); }));
    const timingHtml = MODEL_NAMES.map(model => `<div class="timing-box"><strong>${MODEL_LABELS[model]}</strong><span>${data.model_timings?.[model] != null ? `${Number(data.model_timings[model]).toFixed(4)}s` : 'Error'}</span></div>`).join('');
    const accuracyHtml = MODEL_NAMES.map(model => { const s = stats[model]; const pct = s.total ? s.correct / s.total * 100 : 0; return `<div class="chart-item"><b>${MODEL_LABELS[model]}</b><i><span style="width:${pct}%"></span></i><em>${pct.toFixed(1)}%</em></div>`; }).join('');
    const distributionHtml = MODEL_NAMES.map(model => `<div class="distribution-card"><b>${MODEL_LABELS[model]}</b>${Object.entries(stats[model].counts).sort((a,b) => b[1]-a[1]).map(([label,count]) => `<span>${esc(label)} <strong>${count}</strong></span>`).join('') || '<span>No results</span>'}</div>`).join('');
    $('offlineSummary').innerHTML = `<div class="timing-summary">${timingHtml}</div><section class="analytics"><div class="accuracy-panel"><h3>Accuracy</h3>${accuracyHtml}</div><div class="distribution-panel"><h3>Prediction label counts</h3><div class="distribution-grid">${distributionHtml}</div></div></section>`;
    $('collapseResults').disabled = rows.length <= 3;
  }
  $('collapseResults').addEventListener('click', () => {
    const card = document.querySelector('#offline .result-card');
    const collapsed = card.classList.toggle('collapsed');
    $('collapseResults').textContent = collapsed ? 'Expand Table' : 'Show 3 Rows';
  });

})();