"""Colab ve yerel bilgisayar için Flask web uygulaması."""
import json
import math
import os
from pathlib import Path
os.chdir(Path(__file__).parent)
from flask import Flask, request, jsonify
import engine as e

app = Flask(__name__, static_folder='static')
app.json.ensure_ascii = False

@app.get('/')
def home():
    return app.send_static_file('index.html')

@app.get('/api/init')
def initial():
    students = []
    for i in range(min(30, len(e.test_df))):
        row = e.test_df.iloc[i]
        toplam = round(float(row['lgs_toplam_net']), 2)
        students.append({
            'index': i,
            'id': str(row.get('ogrenci_id', i)),
            'total_net': toplam,
            'nets': {d: round(float(row[d + '_net']), 2) for d in e.DERSLER},
            'hours': float(row.haftalik_calisma_saati)
        })
    return jsonify(
        students=students,
        subjects=e.DERS_ADI,
        maximum=e.NET_MAX,
        classification=json.loads(e.sonuc_clf.to_json(orient='records')),
        regression=json.loads(e.sonuc_reg.to_json(orient='records')),
        cv=json.loads(e.sonuc_cv.to_json(orient='records')),
        selected_regressor=e.REG_SECILEN
    )

@app.post('/api/analyze')
def analyze():
    try:
        data = request.get_json()
        idx = int(data['index'])
        if not 0 <= idx < min(30, len(e.test_df)):
            raise ValueError('Öğrenci seçimi geçersiz.')

        raw_target = data.get('target', 'auto')
        if raw_target in (None, 'auto', ''):
            target = None
        else:
            target = float(raw_target)
            if not math.isfinite(target) or not 0 <= target <= 15:
                raise ValueError('Hedef 0–15 saat olmalı.')

        updated = bool(data.get('updated', False))
        row = e.test_df.iloc[[idx]].copy()

        for d, maximum in e.NET_MAX.items():
            eski_net = float(row[d + '_net'].iloc[0])
            val = float(data['nets'][d])
            if not math.isfinite(val) or not 0 <= val <= maximum:
                raise ValueError(f'{e.DERS_ADI[d]} neti 0–{maximum} arasında olmalı.')
            row[d + '_net'] = val

            # Yeni deneme girildiğinde derse ait konu alt sütunlarını da yeni net oranına göre güncelle
            if updated and abs(val - eski_net) > 1e-6:
                oran = (val + 0.5) / (eski_net + 0.5)
                for col in [c for c in row.columns if c.startswith(f'{d}__')]:
                    if row[col].dtype.kind in 'biufc':
                        row[col] = (row[col] * oran).clip(0.0, 1.0)

        row['lgs_toplam_net'] = row[e.NET_KOLONLARI].sum(axis=1)
        report = e.ogrenci_yapay_zeka_koucu(0, target, row, canli_deneme=updated)
        report['observed_support'] = [d for d in e.DERSLER if float(row[d + '_net'].iloc[0]) < e.ZAYIF_ESIGI[d]]
        return jsonify(report)
    except (ValueError, KeyError, TypeError, OverflowError) as ex:
        return jsonify(error=str(ex)), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
