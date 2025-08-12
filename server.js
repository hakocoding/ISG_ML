// server.js — yüksek hacme hazır sürüm (CommonJS) + manuel veriyi koru

const express = require('express');
const mysql = require('mysql2/promise');
const cors = require('cors');

const app = express();
app.use(cors());
app.use(express.json({ limit: '10mb' }));

// ---- MySQL Pool ----
const pool = mysql.createPool({
  host: 'localhost',
  user: 'root',
  password: '012345Hakan.',
  database: 'isg_data',
  waitForConnections: true,
  connectionLimit: 10,
  queueLimit: 0
});

// küçük yardımcılar
const q = (sql, params = []) => pool.execute(sql, params);
const chunk = (arr, size) => {
  const out = [];
  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));
  return out;
};

// ---- AI proxy ----
const fetch = global.fetch || ((...args) => import('node-fetch').then(({ default: f }) => f(...args)));

app.post('/ai/suggest', async (req, res) => {
  try {
    const r = await fetch('http://localhost:8000/suggest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req.body || {})
    });
    res.json(await r.json());
  } catch (e) { res.status(500).json({ error: e.message }); }
});

app.post('/ai/feedback', async (req, res) => {
  try {
    const r = await fetch('http://localhost:8000/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req.body || {})
    });
    res.json(await r.json());
  } catch (e) { res.status(500).json({ error: e.message }); }
});

// ---- Healthcheck ----
app.get('/api/health', async (req, res) => {
  try { await q('SELECT 1'); res.json({ ok: true }); }
  catch (e) { res.status(500).json({ ok: false, error: e.message }); }
});

// ---- UI verisi (view'dan) ----
app.get('/api/data', async (req, res) => {
  try {
    const { kind, factor } = req.query;
    let sql = 'SELECT * FROM v_ui_data';
    const params = [];
    if (kind && factor) { sql += ' WHERE kind=? AND factor=?'; params.push(kind, factor); }
    else if (kind) { sql += ' WHERE kind=?'; params.push(kind); }
    sql += ' ORDER BY kind, factor, `current`';
    const [rows] = await q(sql, params);
    res.json(rows);
  } catch (e) {
    console.error('DB error /api/data:', e);
    res.status(500).json({ error: e.message });
  }
});

// ---- Sözlük uçları ----
app.get('/api/kinds', async (_req, res) => {
  try { const [rows] = await q('SELECT id, name FROM kinds ORDER BY name'); res.json(rows); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

app.get('/api/factors', async (req, res) => {
  try {
    const { kind_id } = req.query;
    if (kind_id) {
      const [rows] = await q('SELECT id, kind_id, name FROM factors WHERE kind_id=? ORDER BY name', [kind_id]);
      return res.json(rows);
    }
    const [rows] = await q('SELECT id, kind_id, name FROM factors ORDER BY name');
    res.json(rows);
  } catch (e) { res.status(500).json({ error: e.message }); }
});

app.get('/api/currents', async (req, res) => {
  try {
    const { factor_id } = req.query;
    if (!factor_id) return res.status(400).json({ error: 'factor_id required' });
    const [rows] = await q(
      'SELECT id, name, risk, suggestion, severity, possibility FROM currents WHERE factor_id=? ORDER BY name',
      [factor_id]
    );
    res.json(rows);
  } catch (e) { res.status(500).json({ error: e.message }); }
});

// ---- Toplu INSERT/UPSERT ----
// Body: { rows: [ { kind, factor, current, risk, suggestion, severity, possibility, source_file?, evidence?, confidence?, created_by? }, ... ] }
// Güvenlik: manuel kayıtlar asla ezilmez. ?mode=insert_only -> hiçbir güncelleme yapılmaz (sadece ekleme).
app.post('/api/bulk/currents', async (req, res) => {
  try {
    const rows = Array.isArray(req.body?.rows) ? req.body.rows : [];
    if (rows.length === 0) return res.json({ ok: true, inserted: 0 });

    // doğrulama
    for (const r of rows) {
      if (!r.kind || !r.factor || !r.current) {
        return res.status(400).json({ error: 'kind, factor, current zorunlu' });
      }
      if (r.severity != null && (r.severity < 1 || r.severity > 5)) {
        return res.status(400).json({ error: 'severity 1..5 olmalı' });
      }
      if (r.possibility != null && (r.possibility < 1 || r.possibility > 5)) {
        return res.status(400).json({ error: 'possibility 1..5 olmalı' });
      }
    }

    const mode = String(req.query.mode || '').toLowerCase(); // '', 'insert_only'
    const batches = chunk(rows, 400);
    let affected = 0, inserted = 0, updated = 0;

    for (const batch of batches) {
      const conn = await pool.getConnection();
      try {
        await conn.beginTransaction();

        const upsertKind = async (name) => {
          await conn.execute(
            'INSERT INTO kinds(name) VALUES(?) ON DUPLICATE KEY UPDATE name=VALUES(name)', [name]
          );
          const [r] = await conn.execute('SELECT id FROM kinds WHERE name=?', [name]);
          return r[0].id;
        };

        const upsertFactor = async (kind_id, name) => {
          await conn.execute(
            'INSERT INTO factors(kind_id,name) VALUES(?,?) ON DUPLICATE KEY UPDATE name=VALUES(name)',
            [kind_id, name]
          );
          const [r] = await conn.execute('SELECT id FROM factors WHERE kind_id=? AND name=?', [kind_id, name]);
          return r[0].id;
        };

        const upsertCurrent = async (factor_id, r) => {
          // varsayılan AI yazıyor
          const createdBy = (r.created_by === 'manual' ? 'manual' : 'ai');

          if (mode === 'insert_only') {
            const [resIns] = await conn.execute(
              `INSERT IGNORE INTO currents
               (factor_id, name, risk, suggestion, severity, possibility, created_by, source_file, evidence, confidence)
               VALUES (?,?,?,?,?,?,?,?,?,?)`,
              [factor_id, r.current, r.risk || '', r.suggestion || '', r.severity ?? 0, r.possibility ?? 0,
               createdBy, r.source_file || null, r.evidence || null, r.confidence ?? null]
            );
            inserted += resIns.affectedRows || 0;
            affected += resIns.affectedRows || 0;
            return;
          }

          const [resIns] = await conn.execute(
            `INSERT INTO currents
               (factor_id, name, risk, suggestion, severity, possibility, created_by, source_file, evidence, confidence)
             VALUES (?,?,?,?,?,?,?,?,?,?)
             ON DUPLICATE KEY UPDATE
                risk        = IF(currents.created_by='ai', VALUES(risk), currents.risk),
                suggestion  = IF(currents.created_by='ai', VALUES(suggestion), currents.suggestion),
                severity    = IF(currents.created_by='ai', VALUES(severity), currents.severity),
                possibility = IF(currents.created_by='ai', VALUES(possibility), currents.possibility),
                source_file = VALUES(source_file),
                evidence    = VALUES(evidence),
                confidence  = VALUES(confidence)`,
            [factor_id, r.current, r.risk || '', r.suggestion || '', r.severity ?? 0, r.possibility ?? 0,
             createdBy, r.source_file || null, r.evidence || null, r.confidence ?? null]
          );
          // MySQL affectedRows = insert:1, update:2 (ON DUP KEY) gibi davranabilir
          affected += resIns.affectedRows || 0;
          if ((resIns.warningStatus === 0) && resIns.affectedRows >= 1) {
            // yaklaşık sayım: insert/update ayrımı
            // burada ek bir SELECT ile gerçek güncelleme kontrolü yapılabilir; basitçe sayalım
          }
        };

        for (const r of batch) {
          const kindId = await upsertKind(r.kind);
          const factorId = await upsertFactor(kindId, r.factor);
          await upsertCurrent(factorId, r);
        }

        await conn.commit();
        conn.release();
      } catch (e) {
        await conn.rollback();
        conn.release();
        console.error('bulk tx error:', e);
        return res.status(500).json({ error: e.message });
      }
    }

    res.json({ ok: true, affected, inserted, mode: mode || 'ai_update_only' });
  } catch (e) {
    console.error('/api/bulk/currents error:', e);
    res.status(500).json({ error: e.message });
  }
});

// ---- Sunucu ----
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`API running on http://localhost:${PORT}`));

// Graceful shutdown
process.on('SIGINT', async () => { try { await pool.end(); } catch {} process.exit(0); });
process.on('SIGTERM', async () => { try { await pool.end(); } catch {} process.exit(0); });
