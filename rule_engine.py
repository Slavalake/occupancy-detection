"""Forward chaining dengan CF dukungan positif dan jejak inferensi."""
from dataclasses import dataclass
from datetime import datetime
import math


@dataclass(frozen=True)
class Rule:
    id: str
    premises: tuple[str, ...]
    conclusion: str
    weight: float


RULES = (
    Rule('R1', ('prediksi_kosong', 'skor_memadai'), 'indikasi_kosong', .80),
    Rule('R2', ('prediksi_terisi',), 'pertahankan_layanan', .90),
    Rule('R3', ('indikasi_kosong', 'jadwal_tidak_aktif'), 'kandidat_penghematan', .80),
    Rule('R4', ('kandidat_penghematan', 'jeda_panjang'), 'jeda_penggunaan_panjang', .85),
    Rule('R5', ('kandidat_penghematan', 'jeda_singkat'), 'verifikasi_jeda_singkat', .80),
    Rule('R6', ('jeda_penggunaan_panjang', 'lampu_menyala'), 'periksa_matikan_lampu', .90),
    Rule('R7', ('jeda_penggunaan_panjang', 'pendingin_menyala'), 'periksa_matikan_pendingin', .85),
    Rule('R8', ('prediksi_kosong', 'jadwal_aktif'), 'verifikasi_konflik_jadwal', .95),
    Rule('R9', ('skor_rendah',), 'verifikasi_prediksi', .95),
    Rule('R10', ('jadwal_tidak_diketahui',), 'verifikasi_jadwal', .95),
    Rule('R11', ('perangkat_tidak_diketahui',), 'verifikasi_perangkat', .95),
    Rule('R12', ('indikasi_kosong', 'lampu_mati', 'pendingin_nonaktif'), 'tidak_ada_perangkat_sasaran', .85),
)

MESSAGES = {
    'pertahankan_layanan': 'Pertahankan layanan ruangan; jangan mematikan perangkat berdasarkan prediksi ini.',
    'verifikasi_jeda_singkat': 'Jeda kelas singkat. Periksa kebutuhan persiapan kelas sebelum mengubah perangkat.',
    'periksa_matikan_lampu': 'Periksa ruangan; matikan lampu hanya jika benar kosong dan tidak dibutuhkan.',
    'periksa_matikan_pendingin': 'Periksa ruangan; matikan pendingin jika benar kosong dan sesuai prosedur fasilitas.',
    'verifikasi_konflik_jadwal': 'Prediksi kosong bertentangan dengan jadwal aktif. Verifikasi langsung.',
    'verifikasi_prediksi': 'Skor prediksi belum memadai. Periksa keterisian secara langsung.',
    'verifikasi_jadwal': 'Jadwal belum diketahui atau belum diverifikasi. Periksa jadwal terbaru.',
    'verifikasi_perangkat': 'Status perangkat belum lengkap. Periksa lampu dan pendingin.',
    'tidak_ada_perangkat_sasaran': 'Lampu dan pendingin sudah nonaktif atau pendingin tidak tersedia.',
}


def forward_chain(initial, rules=RULES):
    """Fakta dan bobot 0–1. Dukungan dengan kesimpulan sama memakai maksimum.

    Maksimum mencegah penghitungan ganda bukti yang tidak independen. Tidak ada
    kombinasi CF probabilistik; semua bobot merupakan asumsi yang dapat diedit.
    """
    facts = dict(initial)
    for value in facts.values():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('CF fakta harus berada pada interval 0–1.')
    for rule in rules:
        if not math.isfinite(rule.weight) or not 0 <= rule.weight <= 1:
            raise ValueError(f'Bobot {rule.id} harus berada pada interval 0–1.')
    trace = []
    # Basis aturan proyek acyclic. Batas ini mendeteksi perubahan siklik tak terduga.
    for iteration in range(1, len(rules) + 2):
        changed = False
        for rule in rules:
            if not all(p in facts for p in rule.premises):
                continue
            support = min(facts[p] for p in rule.premises) * rule.weight
            if support <= facts.get(rule.conclusion, -1) + 1e-12:
                continue
            facts[rule.conclusion] = support
            trace.append({'iteration': iteration, 'rule': rule.id,
                          'premises': ' AND '.join(rule.premises),
                          'premise_cf': {p: facts[p] for p in rule.premises},
                          'weight': rule.weight, 'conclusion': rule.conclusion,
                          'cf': support})
            changed = True
        if not changed:
            return facts, trace
    raise RuntimeError('Inferensi tidak konvergen. Periksa siklus basis aturan.')


def recommend(prediction, score, schedule='unknown', minutes_to_next=None,
              light='unknown', cooling='unknown', threshold=.80, rules=RULES):
    if prediction not in (0, 1):
        raise ValueError('Prediksi harus 0 atau 1.')
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Skor kelas harus 0–1.')
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Ambang harus 0–1.')
    if schedule not in ('active', 'inactive', 'unknown'):
        raise ValueError('Status jadwal tidak valid.')
    if light not in ('on', 'off', 'unknown') or cooling not in ('on', 'off', 'absent', 'unknown'):
        raise ValueError('Status perangkat tidak valid.')
    if minutes_to_next is not None and (not math.isfinite(minutes_to_next) or minutes_to_next < 0):
        raise ValueError('Jarak kelas berikutnya harus nonnegatif.')
    facts = {'prediksi_kosong' if prediction == 0 else 'prediksi_terisi': score,
             'skor_memadai' if score >= threshold else 'skor_rendah': 1.0}
    facts[{'active': 'jadwal_aktif', 'inactive': 'jadwal_tidak_aktif',
           'unknown': 'jadwal_tidak_diketahui'}[schedule]] = 1.0
    if schedule == 'inactive':
        # None berarti sudah diperiksa: tidak ada lagi kelas hari ini.
        facts['jeda_panjang' if minutes_to_next is None or minutes_to_next > 30 else 'jeda_singkat'] = 1.0
    if light != 'unknown':
        facts['lampu_menyala' if light == 'on' else 'lampu_mati'] = 1.0
    if cooling != 'unknown':
        facts['pendingin_menyala' if cooling == 'on' else 'pendingin_nonaktif'] = 1.0
    if light == 'unknown' or cooling == 'unknown':
        facts['perangkat_tidak_diketahui'] = 1.0
    inferred, trace = forward_chain(facts, rules)
    outputs = [{'key': key, 'message': message, 'cf': inferred[key]}
               for key, message in MESSAGES.items() if key in inferred]
    # R11 dapat aktif bersama indikasi penghematan: tunda tindakan bila data perangkat belum lengkap.
    blocked = any(o['key'] in ('verifikasi_konflik_jadwal', 'verifikasi_prediksi',
                              'verifikasi_jadwal', 'verifikasi_perangkat') for o in outputs)
    for output in outputs:
        output['status'] = ('ditunda: verifikasi dahulu' if blocked and output['key'].startswith('periksa_matikan')
                            else 'rekomendasi')
    outputs.sort(key=lambda o: (not o['key'].startswith('verifikasi'), o['key']))
    return {'initial_facts': facts, 'facts': inferred, 'trace': trace,
            'recommendations': outputs, 'requires_verification': blocked}


def schedule_context(rows, room_id, moment, verified=False):
    """Jadwal mingguan CSV: room_id,day_of_week(0=Senin),start_time,end_time.

    Moment dianggap waktu lokal WITA; tidak mengonversi timestamp UCI.
    verified=True menyatakan jadwal ruangan yang diberikan lengkap dan diperiksa.
    """
    moment = datetime.fromisoformat(moment) if isinstance(moment, str) else moment
    relevant = [r for r in rows if str(r['room_id']) == str(room_id)]
    if not verified or not relevant:
        return {'schedule': 'unknown', 'minutes_to_next': None}
    intervals = []
    for row in relevant:
        day = int(row['day_of_week'])
        if not 0 <= day <= 6:
            raise ValueError('Hari harus 0–6 (Senin–Minggu).')
        start = datetime.strptime(str(row['start_time']), '%H:%M').time()
        end = datetime.strptime(str(row['end_time']), '%H:%M').time()
        if end <= start:
            raise ValueError('Jam selesai harus setelah jam mulai pada hari yang sama.')
        if day == moment.weekday():
            intervals.append((start, end))
    intervals.sort()
    if any(b[0] < a[1] for a, b in zip(intervals, intervals[1:])):
        raise ValueError('Jadwal bertumpuk; verifikasi jadwal terlebih dahulu.')
    now = moment.time()
    if any(start <= now < end for start, end in intervals):
        return {'schedule': 'active', 'minutes_to_next': None}
    future = [datetime.combine(moment.date(), start) for start, _ in intervals if start > now]
    minutes = (min(future) - moment).total_seconds() / 60 if future else None
    return {'schedule': 'inactive', 'minutes_to_next': minutes}
