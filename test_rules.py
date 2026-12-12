"""Uji spesifikasi aturan, bukan validasi efektivitas lapangan."""
from pathlib import Path
from dataclasses import replace
import json
import math
import pandas as pd
from rule_engine import RULES, recommend, forward_chain, schedule_context


def run_tests(out):
    cases = [
        ('Kosong, jeda panjang, lampu on', dict(prediction=0, score=.9, schedule='inactive', minutes_to_next=60, light='on', cooling='off'), {'periksa_matikan_lampu'}, {'periksa_matikan_pendingin'}),
        ('Kosong, pendingin on', dict(prediction=0, score=.9, schedule='inactive', light='off', cooling='on'), {'periksa_matikan_pendingin'}, set()),
        ('Jeda singkat', dict(prediction=0, score=.9, schedule='inactive', minutes_to_next=15, light='on', cooling='on'), {'verifikasi_jeda_singkat'}, {'periksa_matikan_lampu', 'periksa_matikan_pendingin'}),
        ('Prediksi terisi', dict(prediction=1, score=.9, schedule='inactive', light='on', cooling='on'), {'pertahankan_layanan'}, {'periksa_matikan_lampu'}),
        ('Konflik jadwal', dict(prediction=0, score=.9, schedule='active', light='on', cooling='on'), {'verifikasi_konflik_jadwal'}, {'periksa_matikan_lampu'}),
        ('Skor rendah', dict(prediction=0, score=.6, schedule='inactive', light='on', cooling='on'), {'verifikasi_prediksi'}, {'periksa_matikan_lampu'}),
        ('Jadwal tidak diketahui', dict(prediction=0, score=.9, light='on', cooling='on'), {'verifikasi_jadwal'}, {'periksa_matikan_lampu'}),
        ('Perangkat tidak diketahui', dict(prediction=0, score=.9, schedule='inactive'), {'verifikasi_perangkat'}, set()),
        ('Perangkat nonaktif', dict(prediction=0, score=.9, schedule='inactive', light='off', cooling='absent'), {'tidak_ada_perangkat_sasaran'}, {'periksa_matikan_lampu'}),
        ('Batas skor 0.80', dict(prediction=0, score=.8, schedule='inactive', minutes_to_next=31, light='on', cooling='off'), {'periksa_matikan_lampu'}, set()),
        ('Batas jeda 30 menit', dict(prediction=0, score=.9, schedule='inactive', minutes_to_next=30, light='on', cooling='off'), {'verifikasi_jeda_singkat'}, {'periksa_matikan_lampu'}),
    ]
    results, covered = [], set()
    for name, kwargs, expected, forbidden in cases:
        result = recommend(**kwargs)
        keys = {r['key'] for r in result['recommendations']}
        covered.update(t['rule'] for t in result['trace'])
        ok = expected <= keys and not forbidden & keys
        results.append({'scenario': name, 'passed': ok, 'actual': ', '.join(sorted(keys))})
    extra = []
    def check(name, condition):
        extra.append({'scenario': name, 'passed': bool(condition), 'actual': str(condition)})
    example = recommend(0, .9, 'inactive', 60, 'on', 'off')
    check('CF rantai R1-R3-R4-R6', math.isclose(example['facts']['periksa_matikan_lampu'], .44064))
    a = forward_chain(example['initial_facts'], RULES)[0]
    b = forward_chain(example['initial_facts'], tuple(reversed(RULES)))[0]
    check('Hasil tidak bergantung urutan aturan', a == b)
    facts, _ = forward_chain(example['facts'])
    check('Inferensi idempoten', facts == example['facts'])
    pending = recommend(0, .9, 'inactive', 60, 'on', 'unknown')
    check('Tindakan ditunda saat perangkat belum lengkap', all(r['status'].startswith('ditunda') for r in pending['recommendations'] if r['key'].startswith('periksa_matikan')))
    for label, kwargs in [('Skor tidak valid', {'prediction': 0, 'score': 1.2}), ('Jeda negatif', {'prediction': 0, 'score': .9, 'minutes_to_next': -1}), ('Status tidak valid', {'prediction': 0, 'score': .9, 'light': 'invalid'})]:
        try:
            recommend(**kwargs)
            check(label, False)
        except ValueError:
            check(label, True)
    rows = [{'room_id': 'SIM-01', 'day_of_week': 0, 'start_time': '08:00', 'end_time': '09:00'}]
    check('Jadwal aktif', schedule_context(rows, 'SIM-01', '2026-12-14T08:30', True)['schedule'] == 'active')
    check('Jadwal selesai tepat waktu', schedule_context(rows, 'SIM-01', '2026-12-14T09:00', True)['schedule'] == 'inactive')
    check('Jadwal belum diverifikasi', schedule_context(rows, 'SIM-01', '2026-12-14T08:30')['schedule'] == 'unknown')
    check('Ruangan tidak tercatat', schedule_context(rows, 'OTHER', '2026-12-14T08:30', True)['schedule'] == 'unknown')
    check('Semua aturan terpicu', covered == {r.id for r in RULES})
    table = pd.DataFrame(results + extra)
    out.mkdir(exist_ok=True, parents=True)
    table.to_csv(out / 'pengujian_aturan.csv', index=False)
    (out / 'contoh_jejak_inferensi.json').write_text(json.dumps(example, indent=2), encoding='utf-8')
    # Sensitivitas bersifat skenario, bukan hasil observasi atau validasi pakar.
    sensitivity = []
    for score in [.75, .85, .95]:
        for threshold in [.7, .8, .9]:
            for delta in [-.1, 0, .1]:
                rules = tuple(replace(r, weight=min(1, max(0, r.weight + delta))) for r in RULES)
                res = recommend(0, score, 'inactive', 60, 'on', 'off', threshold, rules)
                sensitivity.append({'score': score, 'threshold': threshold, 'weight_delta': delta,
                                    'lamp_cf': res['facts'].get('periksa_matikan_lampu', 0),
                                    'verification': res['requires_verification']})
    pd.DataFrame(sensitivity).to_csv(out / 'sensitivitas_cf.csv', index=False)
    print(table.to_string(index=False))
    if not table.passed.all():
        raise AssertionError('Ada pengujian aturan gagal.')
    return table


if __name__ == '__main__':
    run_tests(Path(__file__).resolve().parents[1] / 'hasil_eksperimen')
