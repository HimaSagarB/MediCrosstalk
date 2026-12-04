"""Local presentation interface for the existing saved-model organ pipeline."""
import argparse
import csv
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import sys
import threading
import traceback
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pipeline'))
import predict_patient as predictor

# Reuse the existing prediction path; models are loaded once, never trained.
predictor.load_organ_models = lru_cache(maxsize=5)(predictor.load_organ_models)
INFERENCE_LOCK = threading.Lock()
OUTPUTS = ROOT / 'pipeline' / 'outputs'
WEB = ROOT / 'web'
# key, display label, unit, sample value, accepted minimum, accepted maximum
GROUPS = [
    ('Demographics & vitals', [
        ('Age', 'Age', 'years', 58, 18, 120),
        ('Sex_1M_2F', 'Sex', '', 1, 1, 2),
        ('Systolic_BP_mmHg', 'Systolic blood pressure', 'mmHg', 145, 40, 300),
        ('Diastolic_BP_mmHg', 'Diastolic blood pressure', 'mmHg', 88, 20, 200),
        ('hs_CRP', 'High-sensitivity CRP', 'mg/L', 3.2, 0, 500),
    ]),
    ('Kidney biomarkers', [
        ('Serum_Creatinine_mg_dL', 'Serum creatinine', 'mg/dL', 1.2, .05, 50),
        ('BUN_mg_dL', 'Blood urea nitrogen', 'mg/dL', 18, 0, 500),
        ('ACR', 'Albumin / creatinine ratio', 'mg/g', 35, 0, 100000),
        ('Urine_Albumin', 'Urine albumin', 'mg/L', 42, 0, 100000),
    ]),
    ('Pancreas biomarkers', [
        ('HbA1c_pct', 'HbA1c', '%', 6.8, 1, 30),
        ('Fasting_Glucose_mg_dL', 'Fasting glucose', 'mg/dL', 115, 10, 1500),
        ('Insulin_Use', 'Insulin therapy', '', 0, 0, 1),
    ]),
    ('Liver biomarkers', [
        ('ALT_U_L', 'ALT', 'U/L', 38, 0, 20000),
        ('AST_U_L', 'AST', 'U/L', 32, 0, 20000),
        ('Liver_Fat_CAP_dB_m', 'Liver fat · CAP', 'dB/m', 275, 0, 600),
        ('Total_Bilirubin_mg_dL', 'Total bilirubin', 'mg/dL', .8, 0, 100),
        ('Platelets_1000_uL', 'Platelet count', '10³/µL', 240, 0, 3000),
        ('Albumin_g_dL', 'Serum albumin', 'g/dL', 4.1, 0, 15),
    ]),
    ('Adipose biomarkers', [
        ('BMI', 'Body mass index', 'kg/m²', 29.5, 5, 150),
        ('Waist_Circumference_cm', 'Waist circumference', 'cm', 98, 20, 350),
    ]),
]
FIELDS = {f[0]: f for _, fields in GROUPS for f in fields}
FIGURES = {
    'shap': ('xai_shap_summary.png', 'Layer 1 · SHAP feature effects'),
    'attribution': ('xai_layer2_feature_attribution.png', 'Layer 2 · gradient attribution'),
    'importance': ('xai_combined_feature_importance.png', 'Combined feature importance'),
    'contribution': ('xai_organ_contribution_waterfall.png', 'Organ contribution'),
}
GLOBAL_FIGURES = {
    'auroc': ('held_out_auroc_comparison.png', 'Held-out AUROC comparison'),
    'correlation': ('cross_organ_disease_correlation_heatmap.png', 'Disease associations across organs'),
    'biomarkers': ('cross_organ_biomarker_correlation_heatmap.png', 'Biomarker correlations'),
}

def csv_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def asset_path(path):
    parts = path.strip('/').split('/')
    if len(parts) != 3 or parts[0] != 'figures':
        return None
    _, organ, kind = parts
    if organ == 'study' and kind in GLOBAL_FIGURES:
        return OUTPUTS / 'figures' / GLOBAL_FIGURES[kind][0]
    if organ in predictor.ORGAN_REGISTRY and kind in FIGURES:
        return OUTPUTS / organ / 'figures' / FIGURES[kind][0]
    return None


def configuration():
    organs = []
    for key, spec in predictor.ORGAN_REGISTRY.items():
        metrics = [r for r in csv_rows(OUTPUTS / key / 'metrics_summary.csv')
                   if r['Stage'] in ('Layer 1 Final Isolated', 'Layer 2 Final Cross-Organ')]
        organs.append({'key': key, 'name': spec['name'], 'endpoint': spec['endpoint'],
                       'metrics': metrics,
                       'figures': [{'url': f'/figures/{key}/{kind}', 'title': title}
                                   for kind, (filename, title) in FIGURES.items()
                                   if (OUTPUTS / key / 'figures' / filename).exists()]})
    return {
        'groups': [{'name': name, 'fields': [dict(zip(
            ('key', 'label', 'unit', 'default', 'min', 'max'), f)) for f in fields]}
                   for name, fields in GROUPS],
        'organs': organs,
        'study_figures': [{'url': f'/figures/study/{kind}', 'title': title}
                         for kind, (filename, title) in GLOBAL_FIGURES.items()
                         if (OUTPUTS / 'figures' / filename).exists()],
    }


def validate_inputs(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get('inputs'), dict):
        raise ValueError('A complete patient input profile is required.')
    raw = payload['inputs']
    result = {}
    for key, field in FIELDS.items():
        if key not in raw or isinstance(raw[key], bool) or raw[key] is None or raw[key] == '':
            raise ValueError(f'{field[1]} is required.')
        try:
            value = float(raw[key])
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f'{field[1]} must be a number.')
        if not math.isfinite(value) or not field[4] <= value <= field[5]:
            raise ValueError(f'{field[1]} must be between {field[4]} and {field[5]}.')
        if key in ('Sex_1M_2F', 'Insulin_Use') and value not in (field[4], field[5]):
            raise ValueError(f'Select a valid value for {field[1]}.')
        result[key] = value
    if result['Systolic_BP_mmHg'] <= result['Diastolic_BP_mmHg']:
        raise ValueError('Systolic pressure must be greater than diastolic pressure.')
    return result


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, data, content_type='application/json; charset=utf-8'):
        if isinstance(data, (dict, list)):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def local_request(self):
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        return self.headers.get('Host') in allowed

    def do_GET(self):
        if not self.local_request():
            return self.send_data(403, {'error': 'Local access only.'})
        path = urlsplit(self.path).path
        if path == '/api/config':
            return self.send_data(200, configuration())
        files = {'/': WEB / 'index.html', '/app.js': WEB / 'app.js', '/style.css': WEB / 'style.css', '/favicon.svg': WEB / 'favicon.svg'}
        file = files.get(path) or asset_path(path)
        if file and file.is_file():
            mime = mimetypes.guess_type(str(file))[0] or 'application/octet-stream'
            return self.send_data(200, file.read_bytes(), mime)
        self.send_data(404, {'error': 'Not found.'})

    def do_POST(self):
        if not self.local_request():
            return self.send_data(403, {'error': 'Local access only.'})
        origin = self.headers.get('Origin')
        allowed = {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
        if origin and origin not in allowed:
            return self.send_data(403, {'error': 'Cross-origin requests are not allowed.'})
        if urlsplit(self.path).path != '/api/predict':
            return self.send_data(404, {'error': 'Not found.'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 32768:
                return self.send_data(413, {'error': 'Invalid request size.'})
            payload = json.loads(self.rfile.read(size))
            inputs = validate_inputs(payload)
        except (ValueError, TypeError, UnicodeDecodeError) as error:
            return self.send_data(400, {'error': str(error)})
        try:
            with INFERENCE_LOCK:
                patient = predictor.preprocess_all_patient_inputs(inputs)
                reports = {key: predictor.evaluate_organ_prediction(key, patient)
                           for key in predictor.ORGAN_REGISTRY}
            self.send_data(200, {'reports': reports, 'inputs': inputs})
        except Exception:
            traceback.print_exc()
            self.send_data(500, {'error': 'Prediction could not complete. Check the server terminal for details.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Local saved-model presentation interface')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Organ Crosstalk interface: http://127.0.0.1:{args.port}', flush=True)
    print('Using saved models. Press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')
    finally:
        server.server_close()
