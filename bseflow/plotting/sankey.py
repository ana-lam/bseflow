import os
import pandas as pd
import plotly.graph_objects as go
from bseflow.config import get_sankey_dir


GREEN = "rgba(19, 121, 32, 0.73)"
GREY = "rgba(115, 115, 115, 0.4)"
ORANGE = "rgba(220, 85, 0, 0.4)"

NO_DCO_KEYS = ("WDBeforeMT", "WD1", "WD2", "BoundNoDCOBeforeMT", "BoundNoDCO1", "BoundNoDCO2")

def drake_table(df, factors):
    """
    Filter DataFrame to only keep relevant Drake-like rates.

    Parameters
    ----------
    df : `DataFrame`
        DataFrame with Drake-like rates used in Sankey and elsewhere for a specific model.

    factors : `list`
        Factors we want in the DataFrame.

    Returns
    -------
    df : `DataFrame`
        Filtered DataFrame with only the rates that describe DCO formation + merger.
    """

    # f_initial = fraction removed before the first stage with include_wds=True they are stage outcomes
    initial_factor = 0.0
    if "WD" in df.index.to_list():
        initial_factor += df['wd_factor'].iloc[0]
    if "MR" in df.index.to_list():
        initial_factor += df.loc['MR']['rates']
    if "PISN" in df.index.to_list():
        initial_factor += df.loc['PISN']['rates']
    initial_rates_per_mass = df.loc['ZAMS']['rate_per_mass']

    df = df[df.index.isin(factors)]

    initial_row = pd.DataFrame({"rates": [initial_factor], "rate_per_mass": [initial_rates_per_mass]}, index=['f_initial'])

    df = pd.concat([initial_row, df], ignore_index=False)

    return df


better_labels = {
    "ZAMS" : "ZAMS",
    "StellarMergerBeforeMT" : "Stellar Merger",
    "WDBeforeMT" : "No DCO",
    "MT1" : "Mass Transfer",
    "StellarMerger1" : "Stellar Merger",
    "SN1" : "Supernova",
    "Disbound1" : "Unbound",
    "MT2" : "Mass Transfer",
    "StellarMerger2": "Stellar Merger",
    "SN2" : "Supernova",
    "Disbound2" : "Unbound",
    "DCO" : "DCO Formation",
    "Merges" : r'Merges $< t_H$',
    "NoMerger" : r'Merges $> t_H$'
    }

# node index for each stage key
node_mapping = {
    "ZAMS" : "0",
    "StellarMergerBeforeMT" : "1",
    "WDBeforeMT" : "2",
    "MT1" : "3",
    "StellarMerger1" : "1",
    "WD1": "2",
    "SN1" : "6",
    "Disbound1" : "7",
    "MT2" : "8",
    "StellarMerger2": "1",
    "WD2": "2",
    "SN2" : "11",
    "Disbound2" : "7",
    "DCO" : "13",
    "Merges" : "14",
    "NoMerger" : "15",
    "BoundNoDCOBeforeMT" : "2",
    "BoundNoDCO1" : "2",
    "BoundNoDCO2" : "2",
    }

CE_node_mapping = {
    "ZAMS" : "0",
    "StellarMergerBeforeMT" : "1",
    "WDBeforeMT" : "2",
    "CE1" : "3",
    "SMT1" : "4",
    "StellarMerger1" : "1",
    "WD1": "6",
    "SN1" : "7",
    "Disbound1" : "8",
    "CE2" : "9",
    "SMT2" : "10",
    "StellarMerger2": "1",
    "WD2": "12",
    "SN2" : "13",
    "Disbound2" : "8",
    "DCO" : "15",
    "Merges" : "16",
    "NoMerger" : "17"
    }

fc_node_mapping = {
    "MT1": "0",
    "SN1" : "1",
    "StellarMerger1" : "2",
    "Disbound1" : "3",
    "MT2" : "4",
    "MT2other" : "5",
    "SN2other" : "6",
    "StellarMerger2" : "2",
    "SN2": "7",
    "Disbound2": "3",
    "DCO" : "8",
    "Merges": "9",
    "NoMerger": "10",
    "WD1": "11",
    "WD2": "11",
    "BoundNoDCO1": "11",
    "BoundNoDCO2": "11",
    }

trash_substrings = ['StellarMerger', 'WD', 'Disbound', 'NoMerger', 'BoundNoDCO', 'MR', 'PISN']


def _labels_by_index(mapping, label_dict):
    """One label per node index"""
    n = max(int(v) for v in mapping.values()) + 1
    labels = [""] * n
    for key, idx in mapping.items():
        i = int(idx)
        if labels[i] == "" and key in label_dict:
            labels[i] = label_dict[key].replace(r'$< t_H$', '<t<sub>H</sub>').replace(r'$> t_H$', '>t<sub>H</sub>')
    return labels


def _trash_indices(mapping, substrings):
    return {v for k, v in mapping.items() if any(s in k for s in substrings)}


def sankey_data_transform(df, CEE=False, formation_channel=False, custom_path=None):
    """
    Turn rates DataFrame (calculate_all_rates) into Sankey links.
    """

    df = df.copy()

    # channel plots start at the channel's first stage, which is set to 100%
    if formation_channel:
        norm = df.loc['ZAMS_MT1', df.columns[0]] if 'ZAMS_MT1' in df.index else 0.0
        if not norm > 0:
            norm = df.loc[[k for k in ('SN1_Disbound1', 'SN1_Survive1') if k in df.index], df.columns[0]].sum()

    df = df[~df.index.str.contains("Survive")]

    df['source'] = ""
    df['target'] = ""

    mapping = fc_node_mapping if formation_channel else (CE_node_mapping if CEE else node_mapping)

    for index in df.index:
        if index in ('MR', 'WD', 'PISN', 'ZAMS'):
            continue
        if formation_channel and index.startswith('ZAMS'):
            continue
        source_key, target_key = index.split("_")[:2]
        df.loc[index, 'source'] = mapping[source_key]
        df.loc[index, 'target'] = mapping[target_key]

    subs = trash_substrings + (['other'] if formation_channel else [])
    trash = _trash_indices(mapping, subs)

    df['color'] = [GREY if t in trash else GREEN for t in df['target']]

    if custom_path:
        df['color'] = df['color'].replace(GREEN, ORANGE)
        for phase in custom_path:
            df.loc[phase, 'color'] = GREEN

    if formation_channel:
        # With an MT2 mask (an SN1_MT2other row exists), SN1 -> SN2 without the channel's MT2
        # leaves the channel and is drawn as a separate orange "other" branch. Without an MT2
        # mask (e.g. single/double core) SN1 -> SN2 is part of the channel and goes to SN2.
        if 'SN1_MT2other' in df.index and 'SN1_SN2' in df.index:
            df.rename(index={'SN1_SN2': 'SN1_SN2other'}, inplace=True)
            df.loc['SN1_SN2other', 'target'] = fc_node_mapping['SN2other']
        df.loc[df.index.str.contains("other"), 'color'] = ORANGE

    df['values'] = df[df.columns[0]] * 100

    # drop bookkeeping rows (not links) by name
    df = df[~df.index.isin(['MR', 'WD', 'PISN', 'ZAMS'])]
    df = df[df['source'] != ""]

    if formation_channel:
        df['values'] = df['values'] / (norm * 100) * 100

    return df


def plot_sankey(df, title="", CEE=False, formation_channel=False, save_path=None, save_dir=None, custom_path_labels=None, custom_trash=None, save=True, show=False, return_fig=False):
    """
    Plot a Sankey diagram from a prepared rates DataFrame.

    Parameters
    ----------
    df: DataFrame
        output of sankey_data_transform
    title: str
        Title for the plot.
    CEE: bool
        Whether the rates are calculated with CEE or not, which determines the node mapping and labels.
    formation_channel: bool
        Whether the rates are calculated for specific formation channels, which determines the node mapping and labels.
    save_path: str
        If provided, the path (relative to sankey_dir) to save the plot HTML file.
    save_dir: str
        Directory to save the plot HTML file. If not provided, uses sankey_dir from config
    custom_path_labels: list of str
        If provided, should be a list of 3 strings corresponding to the labels for MT1, MT2, and MT2other in the formation channel plot. If not provided, defaults to "Mass Transfer" for all three.
    custom_trash: list of str
        If provided, should be a list of phases to colour orange in the CEE or non-CEE plot.
    """

    if custom_path_labels is None:
        custom_path_labels = ["Mass Transfer", "Mass Transfer", "Mass Transfer"]

    fc_better_labels = {
        "MT1": f"{custom_path_labels[0]}",
        "SN1" : "Supernova",
        "StellarMerger1" : "Stellar Merger",
        "Disbound1" : "Unbound",
        "MT2" : f"{custom_path_labels[1]}",
        "MT2other" : f"{custom_path_labels[2]}",
        "SN2other" : "Supernova",
        "StellarMerger2" : "Stellar Merger",
        "SN2": "Supernova",
        "Disbound2": "Unbound",
        "DCO" : "DCO Formation",
        "Merges" : r'Merges $< t_H$',
        "NoMerger" : r'Merges $> t_H$',
        "WD1": "No DCO",
        }

    ce_labels = dict(better_labels, CE1="CE", SMT1="Stable MT", CE2="CE", SMT2="Stable MT",
                     WD1="White Dwarf", WD2="White Dwarf", WDBeforeMT="White Dwarf")

    if formation_channel:
        mapping, labels_src = fc_node_mapping, fc_better_labels
    elif CEE:
        mapping, labels_src = CE_node_mapping, ce_labels
    else:
        mapping, labels_src = node_mapping, better_labels

    labels = _labels_by_index(mapping, labels_src)

    trash = _trash_indices(mapping, trash_substrings)
    node_colors = [GREY if str(i) in trash else GREEN for i in range(len(labels))]
    if formation_channel:
        for key in ("MT2other", "SN2other"):
            node_colors[int(fc_node_mapping[key])] = ORANGE

    if custom_trash:
        for phase in custom_trash:
            node_colors[int(mapping[phase])] = ORANGE

    fig = go.Figure(data=[go.Sankey(
    valueformat='.3r',
    node=dict(
        pad=15,
        thickness=20,
        line=dict(color="black", width=.5),
        label=labels,
        color=node_colors,
        hovertemplate='%{label}: %{value}%<extra></extra>'
    ),
    link=dict(
        source=df['source'].astype(int),
        target=df['target'].astype(int),
        value=df['values'],
        color=df['color'],
        hovertemplate='%{source.label} to %{target.label}: %{value}%<extra></extra>'
    ))])

    fig.update_layout(title_text=f'{title}', font=dict(size=20))

    if show:
        fig.show()

    if return_fig:
        return fig

    if save:
        if save_dir is None:
            save_dir = get_sankey_dir()
        os.makedirs(save_dir, exist_ok=True)
        if save_path:
            out_path = os.path.join(save_dir, save_path)
        else:
            out_path = os.path.join(save_dir, f"{df.columns[0].split('_')[0]}.html")
        fig.write_html(out_path)

    return fig