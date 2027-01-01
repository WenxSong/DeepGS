# Updating the GitHub repository

- Repository: https://github.com/WenxSong/SoilWaDi, default branch `main`
- Earlier names: `DNN_GSR`, then `DeepGS`; both old addresses redirect here

The local project folder is itself the Git repository. Edit, commit and push from that one folder; no separate publication copy is needed. Local materials stay in the same folder and are excluded by `.gitignore`.

## 1. Publish a change

With GitHub Desktop, open the project folder once with **File → Add local repository**. For each update:

1. Click **Fetch origin**, and pull if there are new commits.
2. Edit the files and run the tests with `python -m pytest -q`.
3. Review **Changes**, enter a commit message and click **Commit to main**.
4. Click **Push origin**, then check the CPU tests on the repository's Actions page.

The same steps on the command line, from the project folder:

```bash
git pull --ff-only
python -m pytest -q
git status
git add <changed files>
git commit -m "Describe the change"
git push
```

## 2. Keep local materials local

Git ignores `intermediate/` and the soil-column cases in `data/real/`; see the [directory layout](directory_layout.md). To list what is ignored:

```bash
git status --ignored
```

- Do not use `git add -f` on these paths. It overrides `.gitignore`.
- Do not run `git clean` with `-x` or `-X`. Combined with `-f`, these options permanently delete ignored files, including the local research data.
- Back up these materials separately. GitHub does not hold a copy.

## 3. Publish a release

Earlier versions are on the [releases page](https://github.com/WenxSong/SoilWaDi/releases). For a new version:

1. Update the version number in `src/soilwadi/__init__.py` and `CITATION.cff`; `pyproject.toml` reads it from the package. Commit, push and wait for CI to pass.
2. Move the old packages out of `intermediate/releases/current/`, then build the new ones:

   ```bash
   python -m build --outdir intermediate/releases/current
   ```

3. On GitHub, create a Release with a new version tag and attach the wheel and source package from that folder.
4. Upload the same two files to PyPI, so that `pip install soilwadi` works:

   ```bash
   python -m twine check intermediate/releases/current/*
   python -m twine upload intermediate/releases/current/*
   ```

   Enter `__token__` as the user name and a PyPI API token as the password. Push to GitHub first, because the PyPI page links to the documentation there.

A version number can be used only once on PyPI: an uploaded file cannot be replaced, even after deletion. To rehearse, upload to the separate test site with `--repository testpypi`; it needs its own account and token.

## Repository history

The original DNN_GSR repository was renamed to DeepGS and later to SoilWaDi, which preserved the Git history. The [original code before the update](https://github.com/WenxSong/SoilWaDi/tree/32058cc16ae3493598d7a775f75d8b390eda4c01) remains available.

Links to both old names redirect to the new address, including links in published papers. To keep this working, do not create a new repository called DNN_GSR or DeepGS under the same account. A clone that still uses the old address can be updated with:

```bash
git remote set-url origin https://github.com/WenxSong/SoilWaDi.git
```

Official documentation: [adding a local repository](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-a-repository-from-your-local-computer-to-github-desktop), [pushing changes](https://docs.github.com/en/desktop/making-changes-in-a-branch/pushing-changes-to-github-from-github-desktop), [managing releases](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository).
