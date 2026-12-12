#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Quantum Drug Discovery Platform — One-command setup
# Usage:  chmod +x scripts/setup.sh && ./scripts/setup.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e
RESET="\033[0m"; CYAN="\033[36m"; GREEN="\033[32m"; YELLOW="\033[33m"; RED="\033[31m"
info()  { echo -e "${CYAN}[INFO]${RESET}  $1"; }
ok()    { echo -e "${GREEN}[OK]${RESET}    $1"; }
warn()  { echo -e "${YELLOW}[WARN]${RESET}  $1"; }
die()   { echo -e "${RED}[ERROR]${RESET} $1"; exit 1; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ── 1. Check prerequisites ────────────────────────────────────────────────────
info "Checking prerequisites…"
command -v python3 >/dev/null  || die "Python 3.11+ required"
command -v docker  >/dev/null  || die "Docker required"
command -v node    >/dev/null  || warn "Node.js not found — frontend dev server unavailable"

PYVER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
info "Python version: $PYVER"

# ── 2. Environment file ───────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
  cp .env.example .env
  warn ".env created from template. EDIT .env and add your ANTHROPIC_API_KEY before running."
  warn "  nano .env"
else
  ok ".env already exists"
fi

# ── 3. Python virtual environment ─────────────────────────────────────────────
if [ ! -d "venv" ]; then
  info "Creating Python virtual environment…"
  python3 -m venv venv
fi

info "Activating venv and installing backend dependencies…"
source venv/bin/activate

# Core non-ML deps first (faster install for dev)
pip install --quiet --upgrade pip
pip install --quiet \
  fastapi uvicorn[standard] httpx aiohttp tenacity pydantic pydantic-settings \
  python-dotenv loguru sqlalchemy psycopg2-binary neo4j alembic \
  langchain langchain-anthropic langgraph \
  rdkit pubchempy requests python-docx fpdf2 jinja2 shap

ok "Core dependencies installed"

# Prompt for heavy ML deps
echo ""
read -r -p "Install ML/Quantum deps (torch, torch-geometric, qiskit, pennylane)? [y/N] " INSTALL_ML
if [[ "$INSTALL_ML" =~ ^[Yy]$ ]]; then
  info "Installing ML + Quantum dependencies (this may take 5–15 min)…"
  pip install --quiet torch torch-geometric
  pip install --quiet qiskit qiskit-aer qiskit-algorithms qiskit-nature pennylane pennylane-qiskit
  pip install --quiet deepchem scikit-learn pandas numpy
  ok "ML + Quantum dependencies installed"
fi

# ── 4. Create directories ─────────────────────────────────────────────────────
mkdir -p reports checkpoints
ok "Output directories ready"

# ── 5. Docker services ───────────────────────────────────────────────────────
echo ""
read -r -p "Start Docker services (PostgreSQL, Neo4j, Redis)? [y/N] " START_DOCKER
if [[ "$START_DOCKER" =~ ^[Yy]$ ]]; then
  info "Starting Docker services…"
  docker compose up -d postgres neo4j redis
  info "Waiting for services to be healthy (30s)…"
  sleep 30
  ok "Docker services started"
  info "Neo4j Browser: http://localhost:7474"
  info "PostgreSQL:    localhost:5432"
fi

# ── 6. Frontend dependencies ──────────────────────────────────────────────────
if command -v node >/dev/null && [ -d "frontend" ]; then
  echo ""
  read -r -p "Install frontend dependencies (npm install)? [y/N] " INSTALL_FRONT
  if [[ "$INSTALL_FRONT" =~ ^[Yy]$ ]]; then
    info "Installing frontend dependencies…"
    cd frontend && npm install --silent && cd ..
    ok "Frontend dependencies installed"
  fi
fi

# ── 7. Summary ────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${GREEN}  Setup complete! Next steps:${RESET}"
echo ""
echo -e "  1. Edit ${CYAN}.env${RESET} and add your ANTHROPIC_API_KEY"
echo -e "  2. Start the backend:"
echo -e "     ${CYAN}source venv/bin/activate${RESET}"
echo -e "     ${CYAN}cd backend && uvicorn api.main:app --reload --port 8000${RESET}"
echo -e "  3. Start the frontend:"
echo -e "     ${CYAN}cd frontend && npm run dev${RESET}"
echo -e "  4. Open ${CYAN}http://localhost:3000${RESET}"
echo -e "  5. OR run everything with Docker:"
echo -e "     ${CYAN}docker compose up --build${RESET}"
echo ""
echo -e "  Docs: ${CYAN}http://localhost:8000/docs${RESET}"
echo -e "  Neo4j: ${CYAN}http://localhost:7474${RESET}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
