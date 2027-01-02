# Updating GitHub and PyPI

The project folder is the Git repository of https://github.com/WenxSong/SoilWaDi, branch `main`. All changes are edited, committed and pushed from this folder. Local materials remain in the same folder and are excluded by `.gitignore`.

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

Go through the [release checklist](release_checklist.md) first. Then:

1. Update the version number in `src/soilwadi/__init__.py` and `CITATION.cff`; `pyproject.toml` reads it from the package. Commit, push and wait for CI to pass.
2. Move the old packages out of `intermediate/releases/current/`, then build the new ones:

   ```bash
   python -m build --outdir intermediate/releases/current
   ```

3. On GitHub, create a [Release](https://github.com/WenxSong/SoilWaDi/releases) with a new version tag and attach the wheel and the source distribution from that folder.
4. Upload the same two files to PyPI, so that `pip install soilwadi` works:

   ```bash
   python -m twine check intermediate/releases/current/*
   python -m twine upload intermediate/releases/current/*
   ```

   Enter `__token__` as the user name and a PyPI API token as the password. Push to GitHub first, because the PyPI page links to the documentation there.

A version number can be used only once on PyPI: an uploaded file cannot be replaced, even after deletion. To rehearse, upload to the separate test site with `--repository testpypi`; it needs its own account and token.

## Repository names

Do not create a new repository called `DNN_GSR` or `DeepGS` under the same account. It would disable the redirection of links in published papers; see the [project history](history.md#names).

Official documentation: [adding a local repository](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-a-repository-from-your-local-computer-to-github-desktop), [pushing changes](https://docs.github.com/en/desktop/making-changes-in-a-branch/pushing-changes-to-github-from-github-desktop), [managing releases](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository).
