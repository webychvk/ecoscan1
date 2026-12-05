# Deploy EcoScan as a website (free Streamlit Community Cloud)

1. Upload the **contents** of this folder to a GitHub repository (the repository root must contain `app.py`, `requirements.txt`, and the `ecoscan/` folder).
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Deploy the app.
5. In the deployed app, open **Manage app → Settings → Secrets** and add one of these, depending on the provider you use:

For Google Gemini:
```toml
GEMINI_API_KEY = "paste-your-Google-AI-Studio-key-here"
```

For OpenAI:
```toml
OPENAI_API_KEY = "paste-your-OpenAI-key-here"
```

6. Save and reboot the app. Share the public `*.streamlit.app` URL.

## Important
- Never commit API keys to GitHub or share them in screenshots.
- Gemini/OpenAI API usage may have costs or rate limits; check your provider's current terms.
- The first deployment may take several minutes.
- This repository uses the existing EcoScan Python analysis package. The website interface is in `app.py`.
