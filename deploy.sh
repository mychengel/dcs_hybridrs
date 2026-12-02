#!/bin/bash
# =============================================================================
# deploy.sh — Hybrid Recommendation System
# Target: Ubuntu 24.04 + CloudPanel
# Usage : bash deploy.sh
# =============================================================================
set -e

REPO_URL="https://github.com/mychengel/dcs_hybridrs.git"
BRANCH="claude/hybrid-recommendation-system-TuJCW"
APP_DIR="/opt/dcs_hybridrs"
VENV_DIR="/opt/dcs_hybridrs/venv"
SERVICE_NAME="hybridrs"
PORT=8000

CYAN='\033[0;36m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[OK]${NC}   $1"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $1"; }
error()   { echo -e "${RED}[ERR]${NC}  $1"; exit 1; }

echo ""
echo "============================================================"
echo "   Hybrid Recommendation System — Auto Deploy"
echo "   Target: Ubuntu 24.04 + CloudPanel"
echo "============================================================"
echo ""

# ── Cek root ──────────────────────────────────────────────────
[[ $EUID -ne 0 ]] && error "Jalankan sebagai root: sudo bash deploy.sh"

# ── Cek Ubuntu 24.04 ──────────────────────────────────────────
if ! grep -q "24.04" /etc/os-release 2>/dev/null; then
    warn "OS bukan Ubuntu 24.04. Lanjut dengan risiko sendiri."
fi

# ── 1. Update sistem & install git ───────────────────────────
info "Update sistem & install git ..."
apt-get update -qq
apt-get install -y -qq git curl
success "Git terinstall."

# ── 2. Install Python & venv ──────────────────────────────────
info "Install python3-venv & python3-full ..."
apt-get install -y -qq python3-venv python3-full
success "Python tools terinstall."

# ── 3. Clone atau update repo ────────────────────────────────
if [ -d "$APP_DIR/.git" ]; then
    info "Repo sudah ada, pull update ..."
    git -C "$APP_DIR" fetch origin
    git -C "$APP_DIR" checkout "$BRANCH"
    git -C "$APP_DIR" pull origin "$BRANCH"
else
    info "Clone repo ..."
    git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
success "Repo siap di $APP_DIR."

# ── 4. Buat virtual environment ───────────────────────────────
info "Membuat virtual environment di $VENV_DIR ..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
success "Virtual environment aktif."

# ── 5. Install Python dependencies di dalam venv ─────────────
info "Upgrade pip di venv ..."
pip install --quiet --upgrade pip

info "Install PyTorch CPU-only (~200MB) ..."
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu

info "Install dependencies lainnya ..."
pip install --quiet \
    "fastapi>=0.104.0" \
    "uvicorn[standard]>=0.24.0" \
    "pandas>=2.1.0" \
    "numpy>=1.26.0" \
    "scikit-learn>=1.3.0" \
    "pydantic>=2.5.0" \
    "joblib>=1.3.0"
success "Semua dependencies terinstall di venv."

# ── 6. Train model ────────────────────────────────────────────
info "Training model (5-10 menit, harap tunggu) ..."
cd "$APP_DIR"
"$VENV_DIR/bin/python" train.py
success "Model selesai di-train, tersimpan di $APP_DIR/models/"

# ── 7. Buat systemd service (pakai venv) ─────────────────────
info "Membuat systemd service ..."
cat > /etc/systemd/system/${SERVICE_NAME}.service << EOF
[Unit]
Description=Hybrid Recommendation System API
After=network.target

[Service]
WorkingDirectory=${APP_DIR}
ExecStart=${VENV_DIR}/bin/uvicorn api:app --host 127.0.0.1 --port ${PORT} --workers 1
Restart=always
RestartSec=5
User=root
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "$SERVICE_NAME"
systemctl restart "$SERVICE_NAME"
sleep 3

# ── 8. Cek apakah API berjalan ───────────────────────────────
if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null; then
    success "API berjalan di http://127.0.0.1:${PORT}"
else
    error "API gagal berjalan. Cek log: journalctl -u ${SERVICE_NAME} -n 50"
fi

# ── Selesai ───────────────────────────────────────────────────
echo ""
echo "============================================================"
echo -e "${GREEN}  DEPLOY BERHASIL!${NC}"
echo "============================================================"
echo ""
echo "  API internal : http://127.0.0.1:${PORT}"
echo "  Health check : http://127.0.0.1:${PORT}/health"
echo ""
echo "  Langkah selanjutnya (di CloudPanel):"
echo "  1. Add Site → Reverse Proxy"
echo "  2. Domain   : api.mychaelengeldcs.cloud"
echo "  3. Proxy to : http://127.0.0.1:${PORT}"
echo "  4. Enable SSL (Let's Encrypt)"
echo ""
echo "  Perintah berguna:"
echo "  - Cek status  : systemctl status ${SERVICE_NAME}"
echo "  - Lihat log   : journalctl -u ${SERVICE_NAME} -f"
echo "  - Restart API : systemctl restart ${SERVICE_NAME}"
echo "============================================================"
