"""Model/API entegrasyonu, dinamik saat önerisi ve canlı deneme güncelleme testleri."""
import unittest
from app import app, e

class CoachTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.config = self.client.get('/api/init').get_json()

    def test_dynamic_hours_across_students(self):
        hours_set = set()
        for student in self.config['students'][:15]:
            res = self.client.post('/api/analyze', json={
                'index': student['index'], 'target': 'auto', 'nets': student['nets']})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            check = data['plan_kontrol']
            self.assertEqual(check['toplam_ihlal'], 0)
            hours_set.add(check['toplam_calisma_saati'])
        # Farklı netlerdeki öğrencilerde sabit 12 saat yerine farklı çalışma saatleri üretilmeli
        self.assertGreater(len(hours_set), 1)

    def test_exam_update_changes_plan_and_hours(self):
        student = self.config['students'][0]
        low_nets = {'matematik': 3, 'turkce': 5, 'fen': 4, 'inkilap': 3, 'din': 4, 'ingilizce': 3}
        high_nets = {'matematik': 19, 'turkce': 19, 'fen': 19, 'inkilap': 10, 'din': 10, 'ingilizce': 10}
        res_low = self.client.post('/api/analyze', json={
            'index': student['index'], 'target': 'auto', 'nets': low_nets, 'updated': True}).get_json()
        res_high = self.client.post('/api/analyze', json={
            'index': student['index'], 'target': 'auto', 'nets': high_nets, 'updated': True}).get_json()
        self.assertGreater(res_low['plan_kontrol']['toplam_calisma_saati'],
                           res_high['plan_kontrol']['toplam_calisma_saati'])
        self.assertNotEqual(res_low['ders_saatleri'], res_high['ders_saatleri'])

    def test_invalid_inputs(self):
        student = self.config['students'][0]
        base = {'index': 0, 'target': 'auto', 'nets': student['nets']}
        for change in [{'index': 999}, {'target': -1}, {'target': 16},
                       {'nets': {**student['nets'], 'matematik': 21}}]:
            self.assertEqual(self.client.post('/api/analyze', json={**base, **change}).status_code, 400)

    def test_live_app_uses_cv_selected_ridge(self):
        self.assertEqual(e.REG_SECILEN, 'Ridge')
        self.assertEqual(self.config['selected_regressor'], 'Ridge')
        self.assertIn('ridge', type(e.reg_model[-1]).__name__.lower())

    def test_plan_beats_equal_split_baseline(self):
        sonuc = e.esit_dagitim_karsilastirmasi()
        self.assertEqual(sonuc['toplam_ihlal'], 0)
        self.assertGreater(sonuc['plan_zayif_payi'], sonuc['esit_zayif_payi'])

if __name__ == '__main__':
    unittest.main()
