import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from Dict import groups_dict
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.preprocessing import MinMaxScaler


font1 = FontProperties(family='Times New Roman', size=14, weight='bold')
font2 = FontProperties(family='Times New Roman', size=12)


def macc(SMILES):
    mol = Chem.MolFromSmiles(SMILES)
    if mol is not None:
        fp = MACCSkeys.GenMACCSKeys(mol)
        return fp
    else:
        return None


def count(df, limit):
    cols = []
    for col in df.columns:
        counts = (df[col] == 1).sum()
        if counts < limit:
            cols.append(col)
    return cols


def embedding():
    df = pd.read_excel('Dataset.xlsx')
    df = df.dropna(subset=['SMILES'])
    num_rows = df.shape[0]

    df['Groups'] = None
    df['Groups'] = df['SMILES'].apply(macc)
    df_expanded = df['Groups'].apply(lambda x: pd.Series([int(bit) for bit in x]))
    data = pd.concat([df.drop('Groups', axis=1), df_expanded], axis=1)

    data = data.loc[:, ~ (data == 0).all(axis=0)]
    len = 11
    to_check = data.iloc[:, len:]
    cols = count(to_check, limit=30)
    data = data.drop(cols, axis=1)
    data.rename(columns=groups_dict, inplace=True)
    data.to_csv('Fingerprints.csv', index=False)


def corr_analysis():
    data = pd.read_csv('Fingerprints.csv')
    len = 11
    features = data.iloc[:, len:]

    corr_matrix = features.corr()
    fig = plt.figure(figsize=(15, 15), dpi=100)
    ax = sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', square=True,
                     cbar_kws={'shrink': .75})

    for text in ax.texts:
        text.set_fontproperties(font2)
    plt.xticks(fontproperties=font1, rotation=45, ha='right')
    plt.yticks(fontproperties=font1)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)

    cbar.ax.spines['top'].set_visible(True)
    cbar.ax.spines['bottom'].set_visible(True)
    cbar.ax.spines['left'].set_visible(True)
    cbar.ax.spines['right'].set_visible(True)
    cbar.ax.spines['top'].set_linewidth(1.0)
    cbar.ax.spines['bottom'].set_linewidth(1.0)
    cbar.ax.spines['left'].set_linewidth(1.0)
    cbar.ax.spines['right'].set_linewidth(1.0)
    cbar.ax.spines['top'].set_color('black')
    cbar.ax.spines['bottom'].set_color('black')
    cbar.ax.spines['left'].set_color('black')
    cbar.ax.spines['right'].set_color('black')

    ax.spines['top'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['left'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.spines['top'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['right'].set_linewidth(1.5)
    ax.spines['top'].set_color('black')
    ax.spines['bottom'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.set_position([0, 0.15, 0.76, 0.76])
    plt.show()


if __name__ == '__main__':
    embedding()
    corr_analysis()
