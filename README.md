# Project structure

```
my_project/
├── .git/                        # created by git init
├── .vscode/
│   └── settings.json            # contains environment variables for vscode, e.g. file root, interpreter path, ...
├── cache/                       # caching large files (alternatively data/processed/)
├── data/
│   ├── raw/                     # original data, never modify
│   └── processed/
├── src/
│   ├── __init__.py             # usually empty, or exposing key functions
│   └── utils.py                # functions and global variables which are used by multiple scripts; ensures consistency
│   └── eva_anlayze.py          # data processing, BERTopic pipeline, department assignment, diagnostics
│   └── eva_visualize.py        # visualization; no data modification
├── out/                        # outputs from all sources; add number prefixes to outputs if it gets too crowded
├── .env                        # secrets — never commit
├── .gitignore                  # includes all files and directories that shouldn't be committed to git (secrets, large data files)          
├── README.md
└── requirements.in              # requirements file to update
└── requirements.txt             # compiled from requirements.in via pip-compile
    OR environment.yml           # If using anaconda for environment and package management, this replaces the requirements.txt
```


# Setup


```bash
# Make git
git init
git branch -M main
```

# Make .env (for secrets such as API keys)
```bash
touch .env
```

# .gitignore file contents (anything you don't want to push to git)
```
# [FILE] → save as: my_project/.gitignore

# Virtual environment
.venv/
venv/
env/

# Python
__pycache__/
*.py[cod]
*.pyo
*.egg-info/
dist/
build/

# Jupyter
.ipynb_checkpoints/

# Environment variables (secrets)
.env

# Data files (often large — adjust as needed)
data/raw/
data/processed/
*.csv
*.parquet
*.xlsx

# macOS
.DS_Store

# VSCode — remove this line if you want to share settings with your team
# .vscode/
```

# Create virtual environemt
```bash
# Create
python -m venv .venv #.venv is the standard name for a virtual environment but you can choose any name

# Activate
source .venv/bin/activate
```

# Install packages in virtual environment and write to requirements.txt
```bash
pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scikit-learn jupyterlab ipykernel python-dotenv
pip freeze > requirements.txt

# OR install packages from requirements.txt
pip install -r requirements.txt

# OPTIONAL: compile requirements.txt from requirements.in (via pip-tools)
pip install pip-tools
pip-compile requirements.in
```

# Register Jupyter Kernel: makes your environment visible as Jupyter environment
```bash
python -m ipykernel install --user --name=ma-code --display-name "Python (MA Project)"
```

# .settings.json content
```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
  "editor.formatOnSave": true,
  "[python]": {
    "editor.defaultFormatter": "ms-python.black-formatter"
  },
  "jupyter.notebookFileRoot": "${workspaceFolder}",
  "python.analysis.typeCheckingMode": "basic"
}
```

# Git commit
```bash
git add .
git commit -m "Initial project setup"
```

# Push to github
```bash
git remote add origin https://github.com/YOUR_USERNAME/my_project.git
git remote set-url origin git@github.com:USERNAME/REPO.git
git push -u origin main
```
