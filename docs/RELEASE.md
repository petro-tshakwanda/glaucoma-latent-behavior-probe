# Updating GitHub and creating the archived release (Zenodo DOI)

Run these once, in order. 🪟 = Windows 11 PowerShell, 🌐 = browser.

## 1. Update the GitHub repository  🪟

```powershell
# one-time tools (skip if installed)
winget install -e --id Git.Git
winget install -e --id GitHub.cli
# reopen PowerShell
gh auth login                                   # GitHub.com > HTTPS > login with browser

# go to your local clone (or clone it first)
cd $HOME\Documents
if (-not (Test-Path glaucoma-latent-behavior-probe)) { gh repo clone petro-tshakwanda/glaucoma-latent-behavior-probe }
cd glaucoma-latent-behavior-probe
git pull

# copy in the new version: extract the delivered glaucoma-latent-behavior-probe.zip somewhere else,
# then mirror it over the clone (keeps the .git folder)
Expand-Archive $HOME\Downloads\glaucoma-latent-behavior-probe.zip -DestinationPath $HOME\Downloads\gp_new -Force
robocopy $HOME\Downloads\gp_new\glaucoma-latent-behavior-probe . /MIR /XD .git .venv data runs
git add -A
git status                                      # review the changes
git commit -m "v1.1.0: Study 2 results, sex re-audit, Study 3 real-data toolkit, comprehensive Colab notebook"
git push origin main
```

`robocopy /MIR` exit codes 0–7 mean success.

## 2. Connect Zenodo (one time)  🌐

1. Sign in at <https://zenodo.org> with **Log in with GitHub**.
2. Open <https://zenodo.org/account/settings/github/>, find `petro-tshakwanda/glaucoma-latent-behavior-probe` and switch it **On**.
   (The repository's `.zenodo.json` supplies title, authors, affiliations, licence and keywords.)

## 3. Create the release  🪟

```powershell
git tag -a v1.1.0 -m "Release accompanying the Diagnostics submission"
git push origin v1.1.0
gh release create v1.1.0 --title "v1.1.0 - Diagnostics submission" --notes "Code, configurations, Study 1 and Study 2 results, Study 3 toolkit and reproduction guides."
```

Within minutes Zenodo archives the release and mints two DOIs: a **version DOI** (this release) and a **concept DOI** (all versions). Find them at <https://zenodo.org/account/settings/github/> → the repository → the release, or on the Zenodo record page.

## 4. Put the DOI everywhere  🪟

Replace `10.5281/zenodo.XXXXXXX` by your **version DOI** in:

```powershell
(Get-Content paper\manuscript.tex) -replace '10\.5281/zenodo\.XXXXXXX', '10.5281/zenodo.1234567' | Set-Content paper\manuscript.tex
(Get-Content CITATION.cff) -replace '10\.5281/zenodo\.XXXXXXX', '10.5281/zenodo.1234567' | Set-Content CITATION.cff
(Get-Content README.md) -replace '10\.5281/zenodo\.XXXXXXX', '10.5281/zenodo.1234567' | Set-Content README.md
git commit -am "Add Zenodo DOI"
git push origin main
```

(Use your real number instead of 1234567.) Recompile the manuscript on Overleaf. A DOI badge for the README is shown on the Zenodo record page (Markdown snippet under "DOI badge").

Optional: tick **Reserve DOI** when creating a Zenodo *upload* manually if you need the DOI before releasing; the GitHub route above does not need it.
