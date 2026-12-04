const express = require('express');
const path = require('path');
const fs = require('fs');
const { exec } = require('child_process');

const app = express();
const PORT = 3073;
const ROOT = __dirname;
const RESULTS_DIR = path.join(ROOT, 'data', 'results');
const INDEXED_DIR = path.join(ROOT, 'data', 'indexed');
const LEDGER_PATH = path.join(process.env.HOME || '/root', '.openclaw', 'corner-suite', 'corner-ledger.json');
const WoC_API = 'https://api.whatsonchain.com/v1/bsv/main';

fs.mkdirSync(RESULTS_DIR, { recursive: true });
fs.mkdirSync(INDEXED_DIR, { recursive: true });

app.use(express.static(path.join(ROOT, 'static')));
app.use('/img', express.static(INDEXED_DIR));
app.use(express.json());

// --- Ledger ---
function loadLedger() {
  try { return JSON.parse(fs.readFileSync(LEDGER_PATH, 'utf8')) }
  catch { return [] }
}

// --- Results ---
function loadAllResults() {
  const results = {};
  if (!fs.existsSync(RESULTS_DIR)) return results;
  for (const f of fs.readdirSync(RESULTS_DIR)) {
    if (f.endsWith('.json') && !f.startsWith('comparison')) {
      const txid = f.slice(0, -5);
      try { results[txid] = JSON.parse(fs.readFileSync(path.join(RESULTS_DIR, f), 'utf8')) }
      catch {}
    }
  }
  return results;
}

// --- Routes ---
app.get('/', (req, res) => {
  res.sendFile(path.join(ROOT, 'dashboard.html'));
});

// Get all indexed results
app.get('/api/results', (req, res) => {
  res.json(loadAllResults());
});

// Get ledger
app.get('/api/ledger', (req, res) => {
  res.json(loadLedger());
});

// Serve onchain image (fetch from WoC, cache locally)
const IMG_CACHE = path.join(ROOT, 'img-cache');
fs.mkdirSync(IMG_CACHE, { recursive: true });

app.get('/api/onchain/:txid', async (req, res) => {
  const { txid } = req.params;
  const cachePath = path.join(IMG_CACHE, txid + '.bin');

  if (fs.existsSync(cachePath)) {
    const buf = fs.readFileSync(cachePath);
    res.set('Content-Type', 'image/jpeg');
    res.set('Cache-Control', 'public, max-age=86400');
    return res.send(buf);
  }

  try {
    const r = await fetch(`${WoC_API}/tx/${txid}/hex`);
    if (!r.ok) return res.status(404).send('Not found');
    const txHex = await r.text();
    const txBuf = Buffer.from(txHex.trim(), 'hex');

    // Parse TX to find CORNER OP_RETURN
    let offset = 4;
    let vinCount = txBuf[offset]; offset++;
    if (vinCount >= 0xfd) {
      if (vinCount === 0xfd) { vinCount = txBuf.readUInt16LE(offset); offset += 2; }
      else if (vinCount === 0xfe) { vinCount = txBuf.readUInt32LE(offset); offset += 4; }
    }
    for (let i = 0; i < vinCount; i++) {
      offset += 36;
      let sl = txBuf[offset]; offset++;
      if (sl >= 0xfd) {
        if (sl === 0xfd) { sl = txBuf.readUInt16LE(offset); offset += 2; }
        else if (sl === 0xfe) { sl = txBuf.readUInt32LE(offset); offset += 4; }
      }
      offset += sl + 4;
    }
    let voutCount = txBuf[offset]; offset++;
    if (voutCount >= 0xfd) {
      if (voutCount === 0xfd) { voutCount = txBuf.readUInt16LE(offset); offset += 2; }
      else if (voutCount === 0xfe) { voutCount = txBuf.readUInt32LE(offset); offset += 4; }
    }
    for (let i = 0; i < voutCount; i++) {
      offset += 8;
      let sl = txBuf[offset]; offset++;
      if (sl >= 0xfd) {
        if (sl === 0xfd) { sl = txBuf.readUInt16LE(offset); offset += 2; }
        else if (sl === 0xfe) { sl = txBuf.readUInt32LE(offset); offset += 4; }
      }
      const script = txBuf.slice(offset, offset + sl);
      offset += sl;

      if (script.length > 2 && script[0] === 0x00 && script[1] === 0x6a) {
        let s = 2;
        const pushes = [];
        while (s < script.length) {
          const op = script[s];
          if (op <= 0x4b) { pushes.push(script.slice(s + 1, s + 1 + op)); s += 1 + op; }
          else if (op === 0x4c) { const ln = script[s + 1]; pushes.push(script.slice(s + 2, s + 2 + ln)); s += 2 + ln; }
          else if (op === 0x4d) { const ln = script.readUInt16LE(s + 1); pushes.push(script.slice(s + 3, s + 3 + ln)); s += 3 + ln; }
          else if (op === 0x4e) { const ln = script.readUInt32LE(s + 1); pushes.push(script.slice(s + 5, s + 5 + ln)); s += 5 + ln; }
          else break;
        }
        if (pushes.length >= 2 && pushes[0].toString() === 'CORNER') {
          const imgBuf = pushes[1];
          fs.writeFileSync(cachePath, imgBuf);
          res.set('Content-Type', 'image/jpeg');
          res.set('Cache-Control', 'public, max-age=86400');
          return res.send(imgBuf);
        }
      }
    }
    res.status(404).send('Image not found');
  } catch (e) {
    res.status(500).send('Error: ' + e.message);
  }
});

// Process a txid
app.post('/api/process/:txid', (req, res) => {
  const { txid } = req.params;
  const resultPath = path.join(RESULTS_DIR, `${txid}.json`);
  if (fs.existsSync(resultPath)) {
    return res.json({ status: 'already_indexed', result: JSON.parse(fs.readFileSync(resultPath, 'utf8')) });
  }

  exec(`python3 pipeline.py ${txid}`, { cwd: ROOT, timeout: 120000 }, (err, stdout, stderr) => {
    if (err) {
      return res.json({ status: 'error', error: err.message, output: stdout });
    }
    if (fs.existsSync(resultPath)) {
      const result = JSON.parse(fs.readFileSync(resultPath, 'utf8'));
      res.json({ status: 'ok', result, output: stdout });
    } else {
      res.json({ status: 'error', output: stdout });
    }
  });
});

// Compare a txid against all indexed
app.get('/api/compare/:txid', (req, res) => {
  const { txid } = req.params;
  const results = loadAllResults();

  if (!results[txid]) {
    return res.json({ error: 'TXID not indexed. Process it first.' });
  }

  const query = results[txid];
  const matches = [];

  for (const [otherTxid, other] of Object.entries(results)) {
    if (otherTxid === txid) continue;
    if (!other.success) continue;

    const entry = { txid: otherTxid, file: other.file || '' };

    // Screen angle
    const qa = query.screen_angle;
    const oa = other.screen_angle;
    if (qa != null && oa != null) {
      const diff = Math.abs(qa - oa) % 90;
      entry.angle_distance = Math.round(Math.min(diff, 90 - diff) * 10) / 10;
      entry.angle_query = qa;
      entry.angle_match = oa;
    }

    // Morphology (art_border region — primary)
    const qm = (query.morph || {}).art_border;
    const om = (other.morph || {}).art_border;
    if (qm && om) {
      const hu_q = qm.hu_moments || [];
      const hu_o = om.hu_moments || [];
      if (hu_q.length === hu_o.length && hu_q.length > 0) {
        let sum = 0;
        for (let i = 0; i < hu_q.length; i++) sum += (hu_q[i] - hu_o[i]) ** 2;
        entry.hu_distance = Math.round(Math.sqrt(sum) * 1000) / 1000;
      }
      entry.stroke_diff = Math.round(Math.abs(qm.stroke_width - om.stroke_width) * 10) / 10;
      entry.density_diff = Math.round(Math.abs(qm.density - om.density) * 1000) / 1000;
    }

    // NCC via Python (art_border crops)
    const queryCrop = path.join(INDEXED_DIR, `${txid}-art_border.png`);
    const otherCrop = path.join(INDEXED_DIR, `${otherTxid}-art_border.png`);

    if (fs.existsSync(queryCrop) && fs.existsSync(otherCrop)) {
      try {
        const script = `
import cv2, numpy as np
a = cv2.imread('${queryCrop}', cv2.IMREAD_GRAYSCALE).astype(np.float64)
b = cv2.imread('${otherCrop}', cv2.IMREAD_GRAYSCALE).astype(np.float64)
if a.shape != b.shape:
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    a = cv2.resize(a, (w, h))
    b = cv2.resize(b, (w, h))
na = (a - a.mean()) / (a.std() + 1e-8)
nb = (b - b.mean()) / (b.std() + 1e-8)
ncc_raw = float(np.mean(na * nb))
best_val = ncc_raw
best_angle = 0.0
for angle in np.arange(-2.0, 2.1, 0.1):
    if angle == 0.0: continue
    M = cv2.getRotationMatrix2D((b.shape[1]/2, b.shape[0]/2), angle, 1.0)
    b_rot = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    nb2 = (b_rot - b_rot.mean()) / (b_rot.std() + 1e-8)
    val = float(np.mean(na * nb2))
    if val > best_val:
        best_val = val
        best_angle = angle
import json
print(json.dumps({'ncc': round(best_val, 3), 'ncc_angle': round(best_angle, 2)}))
`;
        const result = execSyncSafe(`python3 -c '${script.replace(/'/g, "'\\''")}'`, 30000);
        if (result) {
          const nccData = JSON.parse(result);
          entry.ncc = nccData.ncc;
          entry.ncc_angle = nccData.ncc_angle;
        }
      } catch {
        entry.ncc = null;
      }
    } else {
      entry.ncc = null;
    }

    matches.push(entry);
  }

  matches.sort((a, b) => (b.ncc || -1) - (a.ncc || -1));
  res.json({ query: { txid, screen_angle: query.screen_angle, file: query.file }, matches });
});

function execSyncSafe(cmd, timeout) {
  try {
    return require('child_process').execSync(cmd, { timeout, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
}

// Auto-process unprocessed txs on startup
async function autoProcessUnprocessed() {
  const ledger = loadLedger();
  const results = loadAllResults();
  const unprocessed = ledger.filter(e => !results[e.txid]);
  if (unprocessed.length === 0) return;

  console.log(`[auto] ${unprocessed.length} unprocessed tx(s), starting batch...`);
  for (const e of unprocessed) {
    const resultPath = path.join(RESULTS_DIR, `${e.txid}.json`);
    if (fs.existsSync(resultPath)) continue;
    console.log(`[auto] Processing ${e.txid.substring(0, 16)}...`);
    await new Promise((resolve) => {
      exec(`python3 pipeline.py ${e.txid}`, { cwd: ROOT, timeout: 120000 }, (err) => {
        if (!err) console.log(`[auto] ✓ ${e.txid.substring(0, 16)}...`);
        else console.log(`[auto] ✗ ${e.txid.substring(0, 16)}... ${err.message}`);
        resolve();
      });
    });
  }
  console.log('[auto] Batch complete');
}
autoProcessUnprocessed();

app.listen(PORT, () => console.log(`Corner Compare: http://localhost:${PORT}`));
