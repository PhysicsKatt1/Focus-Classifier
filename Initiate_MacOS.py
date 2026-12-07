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
FOCAL_FIT_CSV = BASE / 'focal_point_vs_dV_fit_stats.csv'
MODEL_CANDIDATES = [BASE / 'UNet_3_3.keras', BASE / 'UNet_3.3.keras',
                    SCRIPT_DIR / 'UNet_3_3.keras', SCRIPT_DIR / 'UNet_3.3.keras']

WD_UM = 4030.            
FOCAL_TOL_V = 5.0        
DV_SIGN = +1             # convention: dV = DV_SIGN * (L2 - L2_focus)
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
def nearest_fit_row(table, current):
    cur = pd.to_numeric(table['Current'], errors='coerce')
    ok = cur.notna() & (cur > 0)
    cur, table = cur[ok], table[ok]
    idx = np.abs(np.log(cur.to_numpy() / current)).argmin()
    nearest = cur.iloc[idx]
    if max(nearest / current, current / nearest) > 2:
        print(f'  WARNING: beam current {current:.3g} is >2x from nearest fit-table current {nearest:.3g} '
              f'(unit mismatch in the Current column?)')
    return table[np.isclose(cur, nearest)].mean(numeric_only=True)

def inverse_dz_to_dV(dz, m, q):
    # Invert dz = m*dV + q*dV^2, taking the root on the branch through dV = 0. #
    if abs(q) < 1e-12:
        return dz / m
    disc = m**2 + 4 * q * dz
    if disc < 0:                       # dz outside the range the fit can produce: use the vertex
        return -m / (2 * q)
    roots = np.array([(-m + np.sqrt(disc)) / (2 * q), (-m - np.sqrt(disc)) / (2 * q)])
    return float(roots[np.abs(roots).argmin()])

def sign_word(v):
    if v is None or not np.isfinite(v) or v == 0:
        return ''
    return 'positive' if v > 0 else 'negative'

def newest_first(folder):
    files = [f for f in Path(folder).glob('*') if f.suffix.lower() in IMG_EXT and not f.name.startswith('.')]
    return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)

##### running mean of focused L2 per beam condition #####
class FocusState:
    def __init__(self):
        self.n = {b: 0 for b in BEAM_NAMES}
        self.total = {b: 0.0 for b in BEAM_NAMES}
        self.paused = {b: False for b in BEAM_NAMES}
        self.warned_no_ref = {b: False for b in BEAM_NAMES}
        # Rebuild from images already in the Focused folders so the mean survives restarts.
        for b in BEAM_NAMES:
            for f in newest_first(beam_dir(b, 'Focused')):
                try:
                    self.total[b] += read_tiff_meta(f)['L2']
                    self.n[b] += 1
                except Exception:
                    pass

    def mean(self, b):
        return self.total[b] / self.n[b] if self.n[b] else np.nan

    def add_focused(self, b, L2):
        self.n[b] += 1
        self.total[b] += L2
        self.paused[b] = False         # a focused image resumes the mean

    def pause(self, b):
        self.paused[b] = True          # frozen until the next focused image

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
    'focal_dz_um', 'focal_pred_offset_V', 'focal_pred_magnitude_V', 'focal_pred_direction',
    'focal_point_pred_V',               # L2 - dV: where the focal-point model says the focus is
    'focal_pred_error_V',               # focal_point_pred_V - focal_point_calc_V
    'focal_close_to_L2',                # |error| <= FOCAL_TOL_V
    'labeled_direction', 'direction_correct',
    'offset_error_V',                   # focal_pred_offset_V - labeled_offset_V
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
def process_image(path, model, state, focal_table):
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

    # focal-point estimate (first-order Einzel-lens model + fitted dz(dV) from the analysis script) #
    dz = dV = np.nan
    if np.isfinite(ref):
        dz = WD_UM * ((ref / L2) ** 2 - 1)              # z = WD*(L2_focus/L2)^2,  dz = z - WD
        if focal_table is not None:
            fit = nearest_fit_row(focal_table, meta['Current'])
            dV = inverse_dz_to_dV(dz, fit['dz/dV (um/V)'], fit['q (um/V^2)'])
        else:
            note.append('no focal fit csv')
    else:
        note.append('no focused reference yet')

    focal_pred = L2 - DV_SIGN * dV if np.isfinite(dV) else np.nan
    focal_err = focal_pred - ref if np.isfinite(focal_pred) else np.nan
    focal_close = ('Yes' if abs(focal_err) <= FOCAL_TOL_V else 'No') if np.isfinite(focal_err) else 'N/A'

    # direction check: sign of predicted dV vs sign of the offset stated in the image name #
    lab_dir, pred_dir = sign_word(labeled_offset), sign_word(dV)
    if true_def == 1 and lab_dir and pred_dir:
        direction_correct = 'Yes' if lab_dir == pred_dir else 'No'
    else:
        direction_correct = 'N/A'                       

    # file it, update the running mean #
    kind = 'Defocused' if pred else 'Focused'
    paused_before = state.paused[beam]
    dest = move_in(path, beam_dir(beam, kind))
    if pred == 0:
        state.add_focused(beam, L2)
        print(f'{name}: FOCUSED ({beam}), mean L2 = {state.mean(beam):.4f} V (n={state.n[beam]})')
    else:
        state.pause(beam)
        print(f'{name}: DEFOCUSED ({beam}), running mean paused; dV = {dV:.3f} V' if np.isfinite(dV)
              else f'{name}: DEFOCUSED ({beam}), running mean paused')
        if not np.isfinite(ref) and not state.warned_no_ref[beam]:
            state.warned_no_ref[beam] = True
            output(f'{beam}\n{name}\n\nClassified as DEFOCUSED, but there is no focused image yet for this '
                   f'beam condition, so the defocus cannot be quantified.')

    append_row({
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'image': name, 'beam_condition': beam,
        'pred_label': kind, 'prob_focused': p_foc, 'prob_defocused': p_def,
        'saved_folder': kind, 'saved_to': str(dest.parent.relative_to(BASE)),
        'true_label': 'Defocused' if true_def else 'Focused',
        'pred_correct': 'Yes' if pred == true_def else 'No',
        'current_A': meta['Current'], 'L2_V': L2, 'labeled_offset_V': labeled_offset,
        'focal_point_calc_V': ref,
        'focal_dz_um': dz, 'focal_pred_offset_V': dV,
        'focal_pred_magnitude_V': abs(dV) if np.isfinite(dV) else np.nan, 'focal_pred_direction': pred_dir,
        'focal_point_pred_V': focal_pred, 'focal_pred_error_V': focal_err, 'focal_close_to_L2': focal_close,
        'labeled_direction': lab_dir, 'direction_correct': direction_correct,
        'offset_error_V': dV - labeled_offset if np.isfinite(dV) and np.isfinite(labeled_offset) else np.nan,
        'running_mean_paused': paused_before, 'n_focused': state.n[beam], 'note': '; '.join(note)})

def main():
    model = load_model()
    if FOCAL_FIT_CSV.exists():
        focal_table = pd.read_csv(FOCAL_FIT_CSV)
    else:
        focal_table = None
        print(f'WARNING: {FOCAL_FIT_CSV.name} not found in {BASE}; focal-point columns will be blank.')
    state = FocusState()
    print(f'Watching {INPUT_DIR}  (Ctrl-C to stop)')

    try:
        while run_flag_is_true():
            pending = sorted(f for f in INPUT_DIR.iterdir()
                             if f.is_file() and f.suffix.lower() in IMG_EXT and not f.name.startswith('.'))
            if not pending:
                time.sleep(POLL_SECONDS)
                continue
            for path in pending:
                try:
                    if not file_is_ready(path):
                        continue
                    process_image(path, model, state, focal_table)
                except Exception:
                    traceback.print_exc()
                    if path.exists():
                        move_in(path, ERROR_DIR)
    except KeyboardInterrupt:
        print('Stopped.')

if __name__ == "__main__":
    main()