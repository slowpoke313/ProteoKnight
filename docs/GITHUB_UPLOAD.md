# Upload to GitHub (Ubuntu)

1. Extract the source ZIP to a new directory, not the old experiment workspace. Keep the data ZIP separate.
2. Verify source: `python3 scripts/verify.py`. Read `docs/RELEASE_CHECKLIST.md`. Create a new **private**, empty repository named `ProteoKnight` on https://github.com/new (no README, gitignore or license initialization).
3. In terminal:
```bash
cd ~/Desktop/ProteoKnight
sudo apt update
sudo apt install -y git gh
git init -b main
git status --short
git add .
git diff --cached --stat
git diff --cached --name-only
git commit -m "Add ProteoKnight maintained framework and reproducibility artifact"
gh auth login
git remote add origin https://github.com/YOUR_USERNAME/ProteoKnight.git
git remote -v
git push -u origin main
```
Use your GitHub username in the URL. Configure `git config user.name "Your Name"` and `git config user.email "YOUR_EMAIL"` if prompted; GitHub no-reply email is an option. Use browser authentication/HTTPS in `gh auth login`. Never commit credentials.
4. Verify GitHub shows README, directories, and commit. After permission checks and missing-code recovery, create a release/tag. On GitHub: Releases → Draft a new release → create tag `v2.1.0-rc1` (prerelease), target main → attach the data/replay ZIP and original evidence ZIPs as assets. Do not add ZIP files to Git. Keep private until author approval. A complete paper release should follow successful clean-machine verification.
5. For updates: `git add <files>`, `git commit -m "Describe change"`, `git push`. Keep immutable release snapshots; use new tags for revisions.
6. For a fresh clone:
```bash
git clone https://github.com/YOUR_USERNAME/ProteoKnight.git
cd ProteoKnight
python3 scripts/verify.py
```
Download the data ZIP from Releases and follow the README. Do not publish a public link as fully reproducible until the checklist is addressed.
