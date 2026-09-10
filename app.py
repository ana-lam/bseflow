"""
bseflow Sankey Dash app for Hugging Face Docker Space

Upload a rates csv or small COMPAS_Output.h5 and view the formation-pathway 
Sankey diagram. Heavy reduction and rates calculation of large .h5 files should
be done locally with `pip install bseflow`.
"""

import base64
import os
import tempfile

import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go

from bseflow.render import render_sankey

H5_MAX_MB = 250 # cap on .h5 uploads
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
PORT = 7860

app = dash.Dash(__name__, title="bseflow Sankey")
server = app.server
server.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

app.layout = html.Div(
    style={"maxWidth": "1000px", "margin": "0 auto", "fontFamily": "system-ui, sans-serif",
           "padding": "1rem"},
    children=[
        html.H2("Formation-pathway Sankey"),
        html.P(
            "Upload a rates CSV or a small COMPAS_Output.h5 "
            f"(\u2264 {H5_MAX_MB} MB). Larger COMPAS_Output.h5 files: reduce locally with "
            "`pip install bseflow` and upload the rates CSV."
        ),
 
        dcc.Upload(
            id="upload",
            children=html.Div(["Drag & drop or ", html.A("select a .csv or .h5 file")]),
            style={
                "width": "100%", "height": "70px", "lineHeight": "70px",
                "borderWidth": "1px", "borderStyle": "dashed", "borderRadius": "8px",
                "textAlign": "center", "marginBottom": "1rem",
            },
            multiple=False,
            max_size=MAX_UPLOAD_BYTES,
        ),
 
        html.Div(
            style={"display": "flex", "gap": "1.5rem", "marginBottom": "1rem",
                   "alignItems": "center", "flexWrap": "wrap"},
            children=[
                dcc.Checklist(
                    id="options",
                    options=[
                        {"label": " Split common envelope / stable MT (CEE)", "value": "CEE"},
                        {"label": " Single formation channel", "value": "FC"},
                    ],
                    value=[],
                ),
                dcc.Input(id="title", type="text", placeholder="Plot title (optional)",
                          style={"padding": "0.4rem", "flex": "1", "minWidth": "180px"}),
            ],
        ),
 
        html.Div(id="status", style={"marginBottom": "0.75rem", "minHeight": "1.2rem"}),
 
        dcc.Loading(
            type="default",
            children=dcc.Graph(id="sankey", style={"height": "600px"},
                               figure=go.Figure()),
        ),
    ],
)

@app.callback(
    Output("sankey", "figure"),
    Output("status", "children"),
    Output("status", "style"),
    Input("upload", "contents"),
    State("upload", "filename"),
    State("options", "value"),
    State("title", "value"),
    prevent_initial_call=True,
)
def update_sankey(contents, filename, options, title):
    err_style = {"marginBottom": "0.75rem", "color": "#b00020"}
    ok_style = {"marginBottom": "0.75rem", "color": "#0a7a2f"}
    blank = go.Figure()
 
    if contents is None or filename is None:
        return blank, "", err_style
 
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".csv", ".h5", ".hdf5"):
        return blank, f"Unsupported file type '{ext}'. Upload a .csv or .h5 file.", err_style
 
    # decode the uploaded bytes
    try:
        _, content_string = contents.split(",", 1)
        decoded = base64.b64decode(content_string)
    except Exception:
        return blank, "Could not read the uploaded file.", err_style
 
    # enforce the .h5 size cap
    size_mb = len(decoded) / (1024 * 1024)
    if ext in (".h5", ".hdf5") and size_mb > H5_MAX_MB:
        msg = (f"This file is {size_mb:.0f} MB, over the {H5_MAX_MB} MB limit for "
               f"in-browser processing. Reduce it locally with `pip install bseflow` "
               f"and upload the resulting rates CSV instead.")
        return blank, msg, err_style
 
    cee = "CEE" in (options or [])
    fc = "FC" in (options or [])
 
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(decoded)
            tmp_path = tmp.name
 
        fig = render_sankey(
            tmp_path,
            title=(title or ""),
            CEE=cee,
            formation_channel=fc,
        )
        note = "" if ext == ".csv" else f"Processed {size_mb:.0f} MB COMPAS output."
        return fig, note, ok_style
 
    except Exception as e:
        hint = ""
        if cee and ext == ".csv":
            hint = " (If this CSV wasn't generated with CEE rates, uncheck the CEE option.)"
        return blank, f"Could not build the Sankey: {e}{hint}", err_style
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
 
 
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)