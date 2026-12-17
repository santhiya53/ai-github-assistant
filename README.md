# AI GitHub Repository Assistant

An AI-powered GitHub Repository Assistant built using **Python, Streamlit, Google Gemini, and Model Context Protocol (MCP)**.

## Project Overview

The AI GitHub Repository Assistant helps developers explore, understand, and analyze GitHub repositories using natural language.

Instead of manually exploring repository files, reading source code, checking commits, and reviewing issues, users can interact with an AI assistant through a Streamlit dashboard.

Gemini acts as the AI agent, while MCP connects the agent to custom GitHub tools.

## Key Features

- Connect to GitHub repositories.
- Retrieve repository information.
- Explore repository files and directories.
- Read source code from individual files.
- Get AI-powered code explanations.
- Ask questions about repositories using natural language.
- View recent commits.
- Explore GitHub issues.
- Generate repository architecture explanations and reports.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web dashboard |
| Google Gemini | AI agent and natural language understanding |
| Model Context Protocol (MCP) | Communication between AI and external tools |
| FastMCP | Custom MCP server |
| GitHub REST API | Retrieve repository information |
| HTTPX | HTTP requests |
| python-dotenv | Environment variable management |
| Pytest | Automated testing |

## System Architecture

```text
                 USER
                   |
                   v
             STREAMLIT UI
                   |
                   v
              GEMINI AGENT
                   |
                   v
                MCP CLIENT
                   |
                   v
              MCP SERVER
                   |
                   v
             GITHUB REST API
                   |
                   v
             GITHUB REPOSITORY
```

### How It Works

1. The user enters a GitHub repository in the Streamlit application.
2. The Gemini AI agent understands the user's request.
3. Gemini selects the appropriate MCP tool.
4. The MCP client communicates with the custom MCP server.
5. The MCP server executes the required GitHub API request.
6. The retrieved repository information is returned to Gemini.
7. Gemini generates a user-friendly response.
8. The result is displayed in the Streamlit dashboard.

## Implemented MCP Tools

| Tool | Description |
|---|---|
| `get_repo_info` | Retrieves repository metadata. |
| `list_repo_files` | Lists files and directories. |
| `read_file_content` | Reads the contents of a repository file. |
| `get_repo_tree` | Retrieves the repository's recursive file structure. |
| `get_recent_commits` | Retrieves recent commit history. |
| `list_issues` | Retrieves repository issues. |

## Project Structure

```text
ai-github-assistant/
│
├── agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── analysis.py
│   └── prompts.py
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── dashboard.py
│   └── components.py
│
├── mcp_client/
│   ├── __init__.py
│   ├── client.py
│   └── tool_manager.py
│
├── mcp_server/
│   ├── __init__.py
│   ├── server.py
│   ├── github_client.py
│   └── github_tools.py
│
├── tests/
│   ├── test_frontend.py
│   ├── test_gemini_agent.py
│   ├── test_github_mcp.py
│   └── test_mcp_client.py
│
├── .env.example
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/santhiya53/ai-github-assistant.git
```

### 2. Navigate to the project directory

```bash
cd ai-github-assistant
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the root project directory.

Add the following variables:

```env
GITHUB_TOKEN=your_github_token
GEMINI_API_KEY=your_gemini_api_key
```

Replace the example values with your own API credentials.

- GitHub token: https://github.com/settings/personal-access-tokens
- Gemini API key: https://aistudio.google.com/apikey

Never share or upload your actual API keys.

## Run the Application

From the project root directory, execute:

```bash
streamlit run app/main.py
```

The application will open in your browser.

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

Run an individual test file:

```bash
python -m pytest tests/test_gemini_agent.py -v
```

## Security

- API credentials are stored in environment variables.
- `.env` is excluded from Git using `.gitignore`.
- GitHub access is designed for read-only repository operations.
- Repository content is treated as untrusted input.
- Repository code is not automatically executed.

## Project Objective

The main objective is to demonstrate how AI agents can interact with external services through Model Context Protocol.

This project combines AI, MCP, Python, and GitHub API integration to simplify repository exploration and developer productivity.

## Author

**Developed as an AI and MCP learning project.**

GitHub Repository: https://github.com/santhiya53/ai-github-assistant
