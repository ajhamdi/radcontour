# Web demo

```bash
pip install "radcontour[demo] @ git+https://github.com/ajhamdi/radcontour"   # or, in a clone: pip install -e ".[demo]"
python demo/app.py                                                          # http://localhost:7860
```

Upload a scan (NIfTI / MHA / NRRD, a zip of a DICOM folder, or the DICOM files), type the targets one per line, choose a
provider or a local server, and press *Segment*. A key typed in the page is used for that run only and never stored.
The bundled examples replay a stored run without a key (from a clone).

To make the demo reachable from other machines on your network: `GRADIO_SERVER_NAME=0.0.0.0 python demo/app.py`.
Do this only on a trusted network; anyone who can reach it can run models with the key entered.
