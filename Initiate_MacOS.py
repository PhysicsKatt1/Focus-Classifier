##### imports #####
import os
import re
import sys
import time
import shutil
import subprocess
import traceback
import warnings
import configparser
from io import StringIO
from pathlib import Path
import xml.etree.ElementTree as ET
import json

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
from PIL import Image

##### config #####
SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRIPT_DIR / 'config.xml'

def read_config():
    if CONFIG_PATH.exists():
        return ET.parse(CONFIG_PATH).getroot()
    return None

_cfg = read_config()
if _cfg is not None and _cfg.find('InputPaths/Path1') is not None:
    BASE = Path(_cfg.find('InputPaths/Path1').text.strip()).expanduser()
else:
    BASE = SCRIPT_DIR

def run_flag_is_true():
    cfg = read_config()
    if cfg is None or cfg.find('Params/Run') is None:
        return True
    return cfg.find('Params/Run').text.strip() == 'True'

BEAM_MAP = {'30000.0V_0.09nA':  '30kV_90pA', 
            '30000.0V_0.041nA': '30kV_41pA', 
            '30000.0V_0.75nA':  '30kV_754pA'}
BEAM_NAMES = list(BEAM_MAP.values())

INPUT_DIR = BASE / 'Inputs'
OUTPUT_DIR = BASE / 'Outputs'
UNMATCHED_DIR = OUTPUT_DIR / 'Unmatched'
ERROR_DIR = OUTPUT_DIR / 'Errors'
RUN_CSV = BASE / 'runData.csv'
FOCAL_ALL_MEANS_CSV = BASE / 'focal_point_all_means.csv'
MODEL_CANDIDATES = [BASE / 'UNet_3_3.keras', BASE / 'UNet_3.3.keras',
                    SCRIPT_DIR / 'UNet_3_3.keras', SCRIPT_DIR / 'UNet_3.3.keras']
STATE_JSON = BASE / 'focus_state.json'

WD_UM = 4030.            
FOCAL_TOL_V = 5.0        
POLL_SECONDS = 1.0
IMG_EXT = ('.tif', '.tiff')

def beam_dir(beam, kind):
    # kind = 'Focused' or 'Defocused'
    return OUTPUT_DIR / beam / kind

for d in [INPUT_DIR, UNMATCHED_DIR, ERROR_DIR]:
    d.mkdir(parents=True, exist_ok=True)
for b in BEAM_NAMES:
    beam_dir(b, 'Focused').mkdir(parents=True, exist_ok=True)
    beam_dir(b, 'Defocused').mkdir(parents=True, exist_ok=True)

##### model #####
def load_model():
    import keras
    import tensorflow as tf

    @keras.saving.register_keras_serializable()
    class Exp_relu(keras.layers.Layer):
        def __init__(self, leak, **kwargs):
            super().__init__(**kwargs)
            self.leak = leak

        def call(self, input):
            return tf.maximum(input * tf.exp(input), self.leak)

        def get_config(self):
            return {'leak': self.leak}

    @keras.saving.register_keras_serializable()
    class Img_shift(keras.layers.Layer):
        def call(self, input):
            return tf.signal.fftshift(input)

    @keras.saving.register_keras_serializable()
    class Inv_img_shift(keras.layers.Layer):
        def call(self, input):
            return tf.signal.ifftshift(input)

    @keras.saving.register_keras_serializable()
    class Patches(keras.layers.Layer):
        def __init__(self, patch_size, resize_x, resize_y, **kwargs):
            super().__init__(**kwargs)
            self.patch_size = patch_size
            self.resize_x = resize_x
            self.resize_y = resize_y

        def call(self, input):
            resized = keras.layers.Resizing(self.resize_x, self.resize_y)(input)
            return keras.ops.image.extract_patches(resized, size=self.patch_size)

        def get_config(self):
            return {'patch_size': self.patch_size, 'resize_x': self.resize_x, 'resize_y': self.resize_y}

    path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if path is None:
        raise FileNotFoundError('Model not found. Looked for: ' + ', '.join(str(p) for p in MODEL_CANDIDATES))
    print(f'Loading model: {path}')
    return keras.models.load_model(str(path), compile=False)

PARENT_ORDER = BEAM_NAMES   # order of the one-hot 'parent' input (ASSUMED: same as BEAM_NAMES)

def classify(model, path, beam):
    import keras
    img_in = next(t for t in model.inputs if len(t.shape) == 4)     # the 'img' input
    batch, img_h, img_w = (img_in.shape[0] or 1), img_in.shape[1], img_in.shape[2]
    x = keras.utils.load_img(str(path), color_mode='grayscale', target_size=(img_h, img_w))
    x = keras.utils.img_to_array(x).astype('float32')
    x = np.repeat(x[None], batch, axis=0)
    parent = np.zeros((batch, len(PARENT_ORDER)), dtype='float32')
    parent[:, PARENT_ORDER.index(beam)] = 1
    try:
        out = model({'img': x, 'parent': parent}, training=False)
    except Exception:
        out = model([x, parent], training=False)
    probs = np.asarray(out)[0]
    return int(np.argmax(probs)), float(probs[0]), float(probs[1])

##### popup window #####
def output(message):
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        messagebox.showinfo("Defocus", message)
        root.destroy()
    except Exception:
        safe = message.replace('\\', '\\\\').replace('"', '\\"')
        subprocess.run(['osascript', '-e', f'display dialog "{safe}" with title "Defocus" buttons {{"OK"}}'])

##### TIFF metadata #####
def _as_text(v):
    if isinstance(v, (tuple, list)):
        v = v[0]
    if isinstance(v, bytes):
        v = v.decode('utf-8', errors='replace')
    return v.strip('\x00').strip()

def read_tiff_meta(path):
    with Image.open(path) as im:
        ini_text = _as_text(im.tag_v2.get(34682))
        xml_text = _as_text(im.tag_v2.get(34683))
    xml_root = ET.fromstring(xml_text.encode('utf-8'))
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read_file(StringIO(ini_text))
    return {'HFW': float(cfg['IBeam']['HFW']),
            'ResolutionX': int(cfg['Image']['ResolutionX']),
            'DwellTime': float(cfg['Scan']['Dwelltime']),
            'Voltage': float(cfg['IBeam']['HV']),
            'Current': float(cfg['IBeam']['BeamCurrent']),
            'L2': float(xml_root.find('Optics/FibL2Voltage').text)}

##### filename parsing #####
def labeled_offset_from_name(name):
    try:
        stem = os.path.splitext(name)[0]
        parts = stem.split('data_')
        stem = parts[1] if len(parts) > 1 else parts[0]
        return float(stem.split('__')[1])
    except Exception:
        return np.nan

def is_focused_name(name):
    toks = os.path.splitext(name)[0].split('__')
    for i in range(len(toks) - 2):
        try:
            if all(float(t) == 0.0 for t in toks[i:i + 3]):
                return True
        except ValueError:
            continue
    return False

def beam_from_name(name):
    for token, beam in BEAM_MAP.items():
        if token in name:
            return beam
    return None

##### focal-point model #####
def predict_dV(dz, mean_slope):
    if not np.isfinite(dz) or not np.isfinite(mean_slope) or mean_slope == 0:
        return np.nan
    return dz / mean_slope

def newest_first(folder):
    files = [f for f in Path(folder).glob('*') if f.suffix.lower() in IMG_EXT and not f.name.startswith('.')]
    return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)

##### running mean of focused L2 per beam condition #####
class FocusState:
    def __init__(self):
        self.paused = {b: False for b in BEAM_NAMES}
        self.L2s = {b: {} for b in BEAM_NAMES}     # filename -> L2
        self.bad = set()
        self._load()
        self.refresh(verbose=True)

    def _load(self):
        if not STATE_JSON.exists():
            return
        try:
            data = json.loads(STATE_JSON.read_text())
            for b in BEAM_NAMES:
                self.L2s[b] = {k: float(v) for k, v in data.get('L2s', {}).get(b, {}).items()}
                self.paused[b] = bool(data.get('paused', {}).get(b, False))
            print(f'Loaded saved state from {STATE_JSON.name}')
        except Exception as e:
            print(f'WARNING: could not read {STATE_JSON.name} ({e}); rebuilding from Focused folders')

    def _save(self):
        tmp = STATE_JSON.with_suffix('.tmp')
        tmp.write_text(json.dumps({'L2s': self.L2s, 'paused': self.paused}))
        tmp.replace(STATE_JSON)

    def refresh(self, verbose=False):
        changed = False
        for b in BEAM_NAMES:
            for f in newest_first(beam_dir(b, 'Focused')):
                if f.name in self.L2s[b] or (b, f.name) in self.bad:
                    continue
                try:
                    self.L2s[b][f.name] = read_tiff_meta(f)['L2']
                    changed = True
                except Exception as e:
                    self.bad.add((b, f.name))
                    print(f'  WARNING: could not read L2 from {f} ({type(e).__name__}: {e})')
            if verbose:
                print(f'  {b}: {self.n[b]} focused images, mean L2 = {self.mean(b):.4f} V')
        if changed:
            self._save()

    @property
    def n(self):
        return {b: len(self.L2s[b]) for b in BEAM_NAMES}

    def mean(self, b):
        v = list(self.L2s[b].values())
        return sum(v) / len(v) if v else np.nan

    def add_focused(self, b, L2, name):
        self.L2s[b][name] = L2
        self.paused[b] = False
        self._save()

    def pause(self, b):
        self.paused[b] = True
        self._save()

##### helpers #####
def file_is_ready(path):
    s1 = path.stat().st_size
    time.sleep(0.5)
    return s1 > 0 and s1 == path.stat().st_size

def move_in(src, dest_dir):
    dest = Path(dest_dir) / src.name
    k = 1
    while dest.exists():               # never overwrite an existing image
        dest = Path(dest_dir) / f'{src.stem}_{k}{src.suffix}'
        k += 1
    shutil.move(str(src), str(dest))
    os.utime(dest, None)               # mtime = arrival time
    return dest

COLUMNS = [
    'timestamp', 'image', 'beam_condition',
    'pred_label', 'prob_focused', 'prob_defocused',
    'saved_folder', 'saved_to',
    'true_label', 'pred_correct',
    'current_A', 'L2_V', 'labeled_offset_V',
    'focal_point_calc_V',               # reference focal L2 = running mean of focused L2 for this beam condition
    'focal_dz_um', 'focal_pred_offset_V', 'focal_pred_magnitude_V',
    'focal_point_pred_V',               # L2 - dV: where the focal-point model says the focus is
    'focal_pred_error_V',               # focal_point_pred_V - focal_point_calc_V
    'focal_close_to_L2',                # |error| <= FOCAL_TOL_V
    'offset_error_V',                   # focal_pred_offset_V - (L2 - focal_point_calc_V), same as the validation script
    'running_mean_paused', 'n_focused', 'note']

def append_row(row):
    df = pd.DataFrame([row]).reindex(columns=COLUMNS)
    if RUN_CSV.exists():
        try:
            old_cols = list(pd.read_csv(RUN_CSV, nrows=0).columns)
        except Exception:
            old_cols = None
        if old_cols != COLUMNS:        
            RUN_CSV.rename(RUN_CSV.with_name(f'runData_old_{time.strftime("%Y%m%d_%H%M%S")}.csv'))
    df.to_csv(RUN_CSV, mode='a', index=False, header=not RUN_CSV.exists())

##### main processing #####
def process_image(path, model, state, mean_slope):
    name = path.name
    beam = beam_from_name(name)
    if beam is None:
        print(f'{name}: no matching beam condition, moved to Unmatched')
        move_in(path, UNMATCHED_DIR)
        return

    meta = read_tiff_meta(path)
    pred, p_foc, p_def = classify(model, path, beam)         # 0 = focused, 1 = defocused
    true_def = 0 if is_focused_name(name) else 1
    labeled_offset = labeled_offset_from_name(name)
    L2 = meta['L2']
    ref = state.mean(beam)                              # reference focal L2 *before* this image
    note = []

    # focal-point estimate (validated first-order Einzel-lens model, dV = dz / mean slope), defocused images only #
    dz = dV = np.nan
    if pred == 1:
        dz = WD_UM * ((ref / L2) ** 2 - 1)              # z = WD*(L2_focus/L2)^2,  dz = z - WD
        dV = predict_dV(dz, mean_slope)

    focal_pred = L2 - dV if np.isfinite(dV) else np.nan
    focal_err = focal_pred - ref if np.isfinite(focal_pred) else np.nan
    focal_close = ('Yes' if abs(focal_err) <= FOCAL_TOL_V else 'No') if np.isfinite(focal_err) else 'N/A'

    # file it, update the running mean #
    kind = 'Defocused' if pred else 'Focused'
    paused_before = state.paused[beam]
    dest = move_in(path, beam_dir(beam, kind))
    if pred == 0:
        state.add_focused(beam, L2, dest.name)
        print(f'{name}: FOCUSED ({beam}), mean L2 = {state.mean(beam):.4f} V (n={state.n[beam]})')
    else:
        state.pause(beam)
        print(f'{name}: DEFOCUSED ({beam}), running mean paused; dV = {dV:.3f} V')

    append_row({
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'image': name, 'beam_condition': beam,
        'pred_label': kind, 'prob_focused': p_foc, 'prob_defocused': p_def,
        'saved_folder': kind, 'saved_to': str(dest.parent.relative_to(BASE)),
        'true_label': 'Defocused' if true_def else 'Focused',
        'pred_correct': 'Yes' if pred == true_def else 'No',
        'current_A': meta['Current'], 'L2_V': L2, 'labeled_offset_V': labeled_offset,
        'focal_point_calc_V': ref,
        'focal_dz_um': dz, 'focal_pred_offset_V': dV,
        'focal_pred_magnitude_V': abs(dV) if np.isfinite(dV) else np.nan,
        'focal_point_pred_V': focal_pred, 'focal_pred_error_V': focal_err, 'focal_close_to_L2': focal_close,
        'offset_error_V': dV - (L2 - ref) if np.isfinite(dV) else np.nan,
        'running_mean_paused': paused_before, 'n_focused': state.n[beam], 'note': '; '.join(note)})

def main():
    model = load_model()
    mean_slope = pd.read_csv(FOCAL_ALL_MEANS_CSV)['dz/dV (um/V)'].iloc[0]
    state = FocusState()
    print(f'Watching {INPUT_DIR}  (Ctrl-C to stop)')

    was_paused = False
    try:
        while True:
            if not run_flag_is_true():
                if not was_paused:
                    print('Paused (Run is not True in config.xml). State is kept; set it back to True to resume.')
                    was_paused = True
                time.sleep(POLL_SECONDS)
                continue
            if was_paused:
                print('Resumed.')
                was_paused = False
            state.refresh()
            pending = sorted(f for f in INPUT_DIR.iterdir()
                             if f.is_file() and f.suffix.lower() in IMG_EXT and not f.name.startswith('.'))
            if not pending:
                time.sleep(POLL_SECONDS)
                continue
            for path in pending:
                try:
                    if not file_is_ready(path):
                        continue
                    process_image(path, model, state, mean_slope)
                except Exception:
                    traceback.print_exc()
                    if path.exists():
                        move_in(path, ERROR_DIR)
    except KeyboardInterrupt:
        print('Stopped.')

if __name__ == "__main__":
    main()

'''
##### plottig for focal point predictive accuracy #####
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

d = pd.read_csv('/mnt/user-data/uploads/runData_f331d7.csv')
n_raw = len(d)
d = d.drop_duplicates(subset='image')                      # duplicate image names
d = d.dropna(subset=['beam_condition'])                    # unmatched rows
d = d[d['pred_correct'] == 'Yes'].copy()                   # classifier false predictions
d['Empirical Offset'] = d['L2_V'] - d['focal_point_calc_V']
d['Predicted dV (V)'] = d['focal_pred_offset_V']
d['Current'] = d['current_A']
d = d.dropna(subset=['Empirical Offset', 'Predicted dV (V)'])

mae = (d['Predicted dV (V)'] - d['Empirical Offset']).abs().mean()

fig, ax = plt.subplots(figsize=(7, 10))
palette = sns.color_palette('cool', n_colors=d['Current'].nunique())

for color, (current, g) in zip(palette, d.groupby('Current')):
    ax.scatter(g['Empirical Offset'], g['Predicted dV (V)'], color=color, s=30, alpha=0.75, label=f'{current} (n={len(g)})')

limits = [min(d['Empirical Offset'].min(), d['Predicted dV (V)'].min()),
          max(d['Empirical Offset'].max(), d['Predicted dV (V)'].max())]

ax.plot(limits, limits, 'k-.', lw=1.5, label='1:1')

ax.set_xlabel('Empirical L2 Offset (V)')
ax.set_ylabel('Predicted dV (V)')
ax.set_title('Predicted vs. Empirical L2 Offset: Full Alignment Workflow')
ax.grid(alpha=0.25)
ax.legend(title=f'Current (N={len(d)})\nMean abs. error = {mae:.2f} V')
ax.set_aspect('equal', adjustable='box')

fig.tight_layout()
fig.savefig('/mnt/user-data/outputs/Predicted_vs_Empirical_dV_f331d7.jpeg', bbox_inches='tight')
plt.close(fig)
print(n_raw, len(d), d.groupby('Current').size().to_dict(), round(mae, 3),
      round((d['Predicted dV (V)'] - d['Empirical Offset']).mean(), 3))
'''