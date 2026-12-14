# Submission steps

1. Extract DataScience_Sentinel.zip. Open a terminal in the DataScience_Sentinel directory.
2. Run `python run.py` and `python -m pytest -q` if you want to reproduce the saved outputs.
3. Upload the supplied MP4 to YouTube. Select Public or Unlisted (accessible without login) depending on course requirements. Replace the Video placeholder in README.md with the actual video URL.
4. On GitHub, create a public empty repository called `DataScience-Sentinel`. Do not initialize with a README if using the commands below.

```bash
git init -b main
git add .
git status
git commit -m "Add skill-driven multi-agent data science assignment"
git remote add origin https://github.com/YOUR_USERNAME/DataScience-Sentinel.git
git push -u origin main
```

The CSV and binary model are ignored by Git, so the public repository contains the source code and outputs while allowing the reviewer to download the dataset and recreate the model. Do not force-add the dataset unless you have checked redistribution permissions. Verify the public repository and video in an incognito browser. Submit the real public GitHub URL and the video URL in Canvas. No URL has been published on your behalf.
