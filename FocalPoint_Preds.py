##### imports #####
import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv2
import os
from tqdm import tqdm 
from PIL import Image
import configparser
from io import StringIO
import pandas as pd
import seaborn as sns
import xml.etree.ElementTree as ET
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

path = r'/Users/trentstarkey/Desktop'
inputs = '/Inputs1 copy'
outputs = '/Offsets_FFTs'

def empirical_offset(metadata):
    metadata = metadata.copy()
    metadata['L2'] = pd.to_numeric(metadata['L2'], errors='coerce')
    metadata['Empirical Offset'] = None

    for _, group in metadata.groupby(['Current']):
        focused = group.loc[group['Labeled Offset'] == 0, 'L2']
        L2_focus = focused.iloc[0]
        metadata.loc[group.index, 'Empirical Offset'] = (group['L2'] - L2_focus)

    return metadata

class PrepareImages():
    def __init__(self, img_path):
        self.img_path = img_path
        self.im = Image.open(self.img_path)

    def extract_metadata(self): 
        metadata_text = self.im.tag_v2.get(34682)
        xml_root = ET.fromstring(self.im.tag_v2.get(34683))
        config = configparser.ConfigParser()
        config.optionxform = str
        config.read_file(StringIO(metadata_text))

        img_filename = os.path.basename(self.img_path)
        im_name = img_filename.removesuffix('.tif').split('data_')

        metadata = {
            'Image': im_name[1] if len(im_name) > 1 else im_name[0],
            'HFW': config['IBeam']['HFW'],
            'ResolutionX': config['Image']['ResolutionX'],
            'ResolutionY': config['Image']['ResolutionY'],
            'DwellTime': config['Scan']['Dwelltime'],
            'Voltage': config['IBeam']['HV'],
            'Current': float(config['IBeam']['BeamCurrent']),
            'L2': xml_root.find('Optics/FibL2Voltage').text}

        return metadata

    def run(self):
            dict_meta = self.extract_metadata()
            metadata = pd.DataFrame([dict_meta])

            metadata['Labeled Offset'] = metadata['Image'].str.split('__').str[1]
            offset = int(metadata['Labeled Offset'].iloc[0].removesuffix('.0'))
            metadata['Labeled Offset'] = offset

            return metadata

class Pred():
    def focal_point(self, wd_um = 4030):
        # First-order weak symmetric Einzel lens: 1/f = C * (L2 / V_beam)^2.
        # C is fixed per Current by requiring f = wd_um at the mean focused L2.
        self.df['L2'] = pd.to_numeric(self.df['L2'], errors='coerce')
        self.df['Voltage'] = pd.to_numeric(self.df['Voltage'], errors='coerce')
        self.df['Focal Point (um)'] = np.nan
        self.df['Focal Point Differential (um)'] = np.nan

        for current, g in self.df.groupby('Current'):
            V_focus = g.loc[g['Labeled Offset'] == 0, 'L2'].mean()
            C = (1 / wd_um) * (g['Voltage'] / V_focus)**2
            self.df.loc[g.index, 'Focal Point (um)'] = 1 / (C * (g['L2'] / g['Voltage'])**2)

        for _, g in self.df.groupby('Current'):
            z_focused = g.loc[g['Labeled Offset'] == 0, 'Focal Point (um)'].iloc[0]
            self.df.loc[g.index, 'Focal Point Differential (um)'] = g['Focal Point (um)'] - z_focused

        return self.df

    def predict_dV(self):
        self.focal_point()

        all_means = pd.read_csv(path + outputs + '/focal_point_all_means.csv')
        mean_slope = all_means['dz/dV (um/V)'].iloc[0]

        self.df['Predicted dV (V)'] = (self.df['Focal Point Differential (um)'] / mean_slope)

        return self.df

    def plot_predicted_dV(self):
        d = self.df.copy()
        d['Empirical Offset'] = pd.to_numeric(d['Empirical Offset'], errors='coerce')
        d['Predicted dV (V)'] = pd.to_numeric(d['Predicted dV (V)'], errors='coerce')
        d = d.dropna(subset=['Empirical Offset', 'Predicted dV (V)'])

        fig, ax = plt.subplots(figsize=(7, 10))
        palette = sns.color_palette('cool', n_colors=d['Current'].nunique())

        for color, (current, g) in zip(palette, d.groupby('Current')):
            ax.scatter(g['Empirical Offset'], g['Predicted dV (V)'], color=color, s=30, alpha=0.75, label=f'{current}')

        limits = [min(d['Empirical Offset'].min(), d['Predicted dV (V)'].min()),
                max(d['Empirical Offset'].max(), d['Predicted dV (V)'].max())]

        ax.plot(limits, limits, 'k-.', lw=1.5, label='1:1')

        ax.set_xlabel('Empirical L2 Offset (V)')
        ax.set_ylabel('Predicted dV (V)')
        ax.set_title('Predicted vs. Empirical L2 Offset')
        ax.grid(alpha=0.25)
        ax.legend(title='Current')
        ax.set_aspect('equal', adjustable='box')

        fig.tight_layout()
        fig.savefig(path + outputs + '/Predicted_vs_Empirical_dV.jpeg', bbox_inches='tight')
        plt.close(fig)

if __name__ == '__main__':
    metadata = []
    for file in os.listdir(path + inputs):
        if '.tif' in file:
            image = PrepareImages(path + inputs + '/' + file)
            metadata.append(image.run())

    metadata = pd.concat(metadata, ignore_index=True)
    metadata = empirical_offset(metadata)

    metadata.to_csv(path + outputs + '/pred_metadata.csv', index=False)

    pred = Pred()
    pred.df = metadata

pred.predict_dV()
pred.df.to_csv(path + outputs + '/pred_metadata.csv', index=False)
pred.plot_predicted_dV()