# YZV405E 2526 Hedgehogs

This project uses [uv](https://docs.astral.sh/uv/) for incredibly fast Python package and project management.

## Getting Started with `uv`

### Installation
You can install `uv` using the standalone installer. **Copy the appropriate command for your operating system and paste it into your terminal or command prompt:**

**macOS and Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

For other methods (like `pip` or Homebrew), check the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

## Working with this Repository

When you first want to work with this repository, follow these steps to get everything running:

### 1. Clone the Repository
Clone the repository to your local machine and navigate into the project directory:
```bash
git clone https://github.com/itu-itis23-tuncs23/YZV405E_2526_Hedgehogs.git
cd YZV405E_2526_Hedgehogs
```

### 2. Synchronize the Environment
Always start by syncing the dependencies. This ensures you have the exact same package versions as everyone else:
```bash
uv sync
```

### 2. Activating the Virtual Environment
While `uv run` is the recommended way to execute scripts without manually activating the environment, you might sometimes want to activate the `.venv` directly (e.g., so your IDE can resolve the packages correctly or if you are doing exploratory work in the terminal):

**macOS/Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```powershell
.venv\Scripts\activate
```

### 3. Running Code
Once synced, you can run the project's scripts using `uv run` to ensure they run inside the isolated environment:
```bash
uv run python path/to/script.py
```

### 4. Adding New Libraries
If you need to install a new package for the project, **do not use `pip install`**. Instead, use `uv add`:
```bash
uv add <package_name>
```
Using `uv add` installs the package and automatically updates `pyproject.toml` and `uv.lock`. 

After adding a new library, **make sure to commit and push both `pyproject.toml` and `uv.lock`** so the rest of the team can simply `uv sync` to get the changes!

## Core Commands Reference

Once `uv` is installed, you can use it to manage dependencies and run code in isolated virtual environments. Here are the most important commands:

#### 1. `uv init`
If you need to initialize a fresh Python project, `uv init` sets up the foundational files (like `pyproject.toml`):
```bash
uv init
```

#### 2. `uv add`
To add a new dependency to the project:
```bash
uv add <package_name>
# Example: uv add requests
```
This automatically updates `pyproject.toml`, creates or updates your `.venv`, and resolves the lockfile (`uv.lock`).

#### 3. `uv sync`
If you just cloned this repository or pulled new changes, you should synchronize your environment to install the exact locked dependencies:
```bash
uv sync
```
This reads your `uv.lock` file and perfectly recreates the environment instantly.

#### 4. `uv run`
To execute scripts or tools inside the project's isolated virtual environment (without manually activating it first):
```bash
uv run python my_script.py
```
Or to run a command like `pytest`:
```bash
uv run pytest
```

#### 5. `uv remove`
To remove a previously installed dependency from the project:
```bash
uv remove <package_name>
# Example: uv remove requests
```
This automatically updates `pyproject.toml`, removes the package from your `.venv`, and updates the lockfile (`uv.lock`).
