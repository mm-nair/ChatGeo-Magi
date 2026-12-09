# ChatGeo-Magi

<a href="https://doi.org/10.5281/zenodo.21535623"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21535623.svg" alt="DOI"></a>

ChatGeo-Magi is an AI agent for natural-language access to NOAA/CIRES geomagnetic data, models, and resources. It combines RAG with structured tool calling to answer questions, run API calculations, and generate visualizations. This repository contains the agentic and two-LLM implementations, the evaluation, and the testing website.

## Running ChatGeo-Magi

Requires Python 3.11+, [Ollama](https://ollama.com), and the documents listed in the [corpus manifest](evaluation/benchmarks/public_corpus_manifest.json), placed in `agentic/data/`. Some documents need publisher access. Settings are in [`agentic/config.py`](agentic/config.py). On first run, the Stella embedding model is downloaded and the retrieval index is built.

```bash
ollama pull gpt-oss:20b
pip install -r agentic/requirements.txt
cd agentic
python cgmterm.py
```

Set `CALC_API_KEY` for NOAA calculations and `GEOCODE_API_KEY` for place-name lookup, as environment variables or in an untracked `.env` file. `MAPBOX_API_KEY` is optional and adds base maps to contour plots.

### Web interface

The web interface uses Streamlit's Google sign-in. Create a Google OAuth client with the redirect URI `http://localhost:8501/oauth2callback`, and put its credentials in `agentic/.streamlit/secrets.toml`, which git ignores:

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "a long random string"

[auth.google]
client_id = "your Google OAuth client ID"
client_secret = "your Google OAuth client secret"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

Then, from `agentic/`:

```bash
streamlit run cgmwebsite.py
```

The login page says access is limited to `colorado.edu` and `noaa.gov` accounts. The app does not check the email domain itself, so any such restriction has to come from the Google OAuth client configuration. This was done during demos, but you can easily remove this restriction from the code if testing yourself.

## Evaluation

See [`evaluation/README.md`](evaluation/README.md) for the benchmarks, saved results, and reproduction instructions. To regenerate the publication figures from saved results:

```bash
pip install -r evaluation/requirements.txt
python evaluation/plots.py
```
