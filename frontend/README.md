# SurfaceGuard frontend

[Open the deployed app](https://surfaceguard-iitm.streamlit.app/)

This folder contains the Streamlit interface, stylesheet, theme, inference adapter, and three synthetic scratch samples. The sample labels describe the generated image patterns. They are provided to demonstrate the interface.

The hosted app includes the trained ConvNeXt ensemble coefficients, which are stored in the private deployment repository. To run inference locally, place your matching ensemble checkpoint at `frontend/surfaceguard-ensemble.pth` and run the following from the repository root with Python 3.11.

```sh
cd frontend
python -m pip install -r requirements.txt
streamlit run app.py
```

An uploaded image is fitted to the model’s 800 × 128 input without changing its aspect ratio. The overlay maps the prediction onto the oriented image preview. CSV masks use the model grid.
